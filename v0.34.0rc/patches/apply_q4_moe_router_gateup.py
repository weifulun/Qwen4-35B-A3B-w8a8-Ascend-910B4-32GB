#!/usr/bin/env python3
"""MoE-RG: merge the router fp32 gate MatMulV3 with the P1 shared gate_up GEMM.

Motivation (final stack trace, decode-only):
  router MatMulV3 [T,2048]x[256,2048] fp32  = 45/step x 11.5us = 0.519ms/step
  shared gate_up MatMulV2 [T,2048]x[129,2048] = 45/step x 8.0us = 0.327ms/step
Both consume the SAME bf16 hidden_states [T,2048]. Merge into one bf16xbf16
fp32-output MatMulV3 with concatenated weights [385,2048] = [router(256); shared_gate_up(129)]:
  proj = torch.mm(x, W_cat.t(), out_dtype=torch.float32)  -> [T,385] fp32
  router_logits = proj[:, :256]            (non-contiguous; CANN topk inserts a
                                            ~1.8us Slice kernel, still net win)
  shared gate_up = proj[:, 256:385] fp32   -> RNE-bf16 inside the P1 Triton
                                            swiglu_gate kernel (_q4_swiglu_gate_f32_kernel)
Microbench on 108 (profiler kernel duration):
  M=6: router 8.11 + gate_up 5.95 = 14.06us  vs  merged 8.30 + slice 1.80 = 10.10us  (save ~3.96us/call)
  M=1: router 6.98 + gate_up 5.86 = 12.84us  vs  merged 7.44 + slice ~1.8  =  9.24us  (save ~3.6us/call)
  -> ~45 calls/step => expected -0.15..-0.25 ms/step (micro ~-0.18ms; trace-scaled ~-0.22ms)
Numerics (micro check_merge_rg.py, random weights, seeds):
  router fp32 columns: BIT-EXACT vs separate torch.mm fp32 at M=1..384 (all tested)
  topk ids/weights on the non-contiguous router slice: BIT-EXACT vs baseline logits
  shared gate_up RNE-bf16: exact at M=1,2,4,6,33,40,48; tiny 1-ulp diffs at some M
  (e.g. M=12: 2/1548, M=32: 1/4128, M=384: 8-11/49536) - same 1-ulp class as P1's N=129
  tiling; _q4_swiglu_gate_f32_kernel matches npu_swiglu+sigmoid bit-exactly given
  the same bf16-rounded gate_up (M=1/6/48 exact in micro).

Env switch: Q4_MOE_ROUTER_GATEUP=1 (requires P1 applied + Q4_MOE_SHARED_FUSED=1).
- fused_moe.py (AscendMoERunner): lazily build W_cat (1.58MB/layer, +65MB total/rank);
  in _prepare_router_and_milestones compute proj once, pass router slice to routing,
  hand proj + router-column-offset to AscendSharedExperts via `_q4_merged_proj`.
- shared_experts.py (P1 fused path, incremental): skip gate_up F.linear when
  `_q4_merged_proj` is present; new `_q4_swiglu_gate_f32_kernel` reads the fp32 slice
  with RNE-bf16 rounding; gate_mul/down unchanged.
- Fallbacks: if gate/shared/weights don't match (no weight_fp32, non-bf16, bias, ...),
  or P1 unavailable, falls back to the baseline router linear + P1 gate_up path.
- Keeps P1 markers intact (apply_q4_shared_fused --status stays patched=True) and
  does not touch C4/C5/C5b dispatch/markers, qsa/gdn files, or AL/sampling.

Usage: python3 apply_q4_moe_router_gateup.py [--apply|--revert|--status]
Env: Q4_WS (default /vllm-workspace). Requires P1 (apply_q4_shared_fused.py) applied.
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
BASE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe")
SE = os.path.join(BASE, "shared_experts.py")
FM = os.path.join(BASE, "fused_moe.py")
MARK = "[q4-router-gateup]"

# ---------------- shared_experts.py ----------------
SE_OLD1 = """        self._q4_fused_w = None
        self._q4_fused_ready = None
        self._q4_fused_half = 0
"""
SE_NEW1 = """        self._q4_fused_w = None
        self._q4_fused_ready = None
        self._q4_fused_half = 0
        self._q4_merged_proj = None
        self._q4_merged_col0 = 0
"""
SE_OLD2 = """            else:
                if self._q4_fused_available() and isinstance(prepared_execution.gate_up_input, torch.Tensor):
                    # [q4-shared-fused] one GEMM for gate_up (N rows) + expert_gate (1 row)
                    gate_up = torch.nn.functional.linear(prepared_execution.gate_up_input, self._q4_fused_w)
                else:
                    gate_up = self.part1(prepared_execution.gate_up_input)
"""
SE_NEW2 = """            else:
                _q4_pre_proj = self._q4_merged_proj
                if _q4_pre_proj is not None and self._q4_fused_available():
                    # [q4-router-gateup] router+gate_up merged GEMM already ran in the runner
                    gate_up = _q4_pre_proj
                elif self._q4_fused_available() and isinstance(prepared_execution.gate_up_input, torch.Tensor):
                    # [q4-shared-fused] one GEMM for gate_up (N rows) + expert_gate (1 row)
                    gate_up = torch.nn.functional.linear(prepared_execution.gate_up_input, self._q4_fused_w)
                else:
                    gate_up = self.part1(prepared_execution.gate_up_input)
"""
SE_OLD3 = """        fused_proj = submitted_gate_up.gate_up
        if (
            submitted_gate_up.path is SharedExpertMLPPath.LINEAR_WRAPPER
            and self._q4_fused_available()
            and fused_proj.ndim == 2
            and fused_proj.dtype == torch.bfloat16
            and fused_proj.shape[-1] == 2 * self._q4_fused_half + 1
            and fused_proj.stride(1) == 1
        ):
            # [q4-shared-fused] fused swiglu+gate split, then down + gated multiply
            shared_act, gate_sig = self._q4_swiglu_gate_split(fused_proj)
"""
SE_NEW3 = """        fused_proj = submitted_gate_up.gate_up
        _q4_pre_proj = self._q4_merged_proj
        _q4_is_pre = _q4_pre_proj is not None and fused_proj is _q4_pre_proj
        if (
            submitted_gate_up.path is SharedExpertMLPPath.LINEAR_WRAPPER
            and self._q4_fused_available()
            and fused_proj.ndim == 2
            and fused_proj.stride(1) == 1
            and (
                (_q4_is_pre and fused_proj.dtype == torch.float32)
                or (fused_proj.dtype == torch.bfloat16 and fused_proj.shape[-1] == 2 * self._q4_fused_half + 1)
            )
        ):
            # [q4-shared-fused] fused swiglu+gate split, then down + gated multiply
            if _q4_is_pre:
                # [q4-router-gateup] gate_up from merged fp32 GEMM (router columns first)
                shared_act, gate_sig = self._q4_swiglu_gate_split_f32(fused_proj, self._q4_merged_col0)
            else:
                shared_act, gate_sig = self._q4_swiglu_gate_split(fused_proj)
"""
SE_OLD4 = """            _q4_swiglu_gate_kernel[(rows,)](proj, act, gate, proj.stride(0), BLOCK=half)
        return act, gate

    def _q4_gate_mul(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
"""
SE_NEW4 = """            _q4_swiglu_gate_kernel[(rows,)](proj, act, gate, proj.stride(0), BLOCK=half)
        return act, gate

    def _q4_swiglu_gate_split_f32(self, proj: torch.Tensor, col0: int):
        \"\"\"[q4-router-gateup] swiglu+gate split from the fp32 merged GEMM slice.\"\"\"
        rows = proj.shape[0]
        half = self._q4_fused_half
        act = torch.empty((rows, half), dtype=torch.bfloat16, device=proj.device)
        gate = torch.empty((rows, 1), dtype=torch.bfloat16, device=proj.device)
        if rows > 0:
            view = proj[:, col0 : col0 + 2 * half + 1]
            _q4_swiglu_gate_f32_kernel[(rows,)](view, act, gate, view.stride(0), BLOCK=half)
        return act, gate

    def _q4_gate_mul(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
"""
SE_OLD5 = """        g = tl.load(x_ptr + row * stride_row + 2 * BLOCK).to(tl.float32)
        tl.store(gs_ptr + row, _q4_bf16_rne(tl.sigmoid(g)))

    @triton.jit
    def _q4_gate_mul_kernel(x_ptr, gs_ptr, out_ptr, rows, cols, nb, BLOCK: tl.constexpr):
"""
SE_NEW5 = """        g = tl.load(x_ptr + row * stride_row + 2 * BLOCK).to(tl.float32)
        tl.store(gs_ptr + row, _q4_bf16_rne(tl.sigmoid(g)))

    @triton.jit
    def _q4_swiglu_gate_f32_kernel(x_ptr, act_ptr, gs_ptr, stride_row, BLOCK: tl.constexpr):
        # [q4-router-gateup] reads fp32 merged-GEMM slice; RNE-bf16-rounds like the
        # baseline bf16 gate_up output before swiglu / sigmoid.
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        a = _q4_bf16_rne(tl.load(x_ptr + row * stride_row + offs)).to(tl.float32)
        b = _q4_bf16_rne(tl.load(x_ptr + row * stride_row + BLOCK + offs)).to(tl.float32)
        tl.store(act_ptr + row * BLOCK + offs, _q4_bf16_rne((a * tl.sigmoid(a)) * b))
        g = _q4_bf16_rne(tl.load(x_ptr + row * stride_row + 2 * BLOCK)).to(tl.float32)
        tl.store(gs_ptr + row, _q4_bf16_rne(tl.sigmoid(g)))

    @triton.jit
    def _q4_gate_mul_kernel(x_ptr, gs_ptr, out_ptr, rows, cols, nb, BLOCK: tl.constexpr):
"""
SE_OLD6 = """except Exception:  # pragma: no cover
    _q4_swiglu_gate_kernel = None
    _q4_gate_mul_kernel = None
"""
SE_NEW6 = """except Exception:  # pragma: no cover
    _q4_swiglu_gate_kernel = None
    _q4_gate_mul_kernel = None
    _q4_swiglu_gate_f32_kernel = None
"""

# ---------------- fused_moe.py ----------------
FM_OLD1 = """from __future__ import annotations

import torch
import torch.nn.functional as F
"""
FM_NEW1 = """from __future__ import annotations

import os  # [q4-router-gateup]
import torch
import torch.nn.functional as F
"""
FM_OLD1B = """from vllm_ascend.utils import vllm_version_is
"""
FM_NEW1B = """from vllm_ascend.utils import vllm_version_is

_Q4_RG_ARMED_LOGGED = False  # [q4-router-gateup] one-time armed log per process
"""
FM_OLD2 = """        self._plain_tail_add = _plain_tail_add_enabled()
"""
FM_NEW2 = """        self._plain_tail_add = _plain_tail_add_enabled()
        # [q4-router-gateup] static (env) switch: merge router + shared gate_up GEMM
        self._q4_rg_static = shared_experts is not None and os.environ.get("Q4_MOE_ROUTER_GATEUP", "0") == "1"
        self._q4_rg_weight = None
        self._q4_rg_wt = None
        self._q4_rg_n_router = 0
"""
FM_OLD3 = """    def _prepare_router_input(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
"""
FM_NEW3 = """    def _q4_router_gateup_weight(self):
        \"\"\"[q4-router-gateup] lazily build cat([router_weight, shared_merged_gate_up]) -> [385, 2048] bf16.\"\"\"
        if not getattr(self, "_q4_rg_static", False):
            return None
        gate = getattr(self, "gate", None)
        se = getattr(self, "ascend_shared_experts", None)
        if gate is None or se is None or not se._q4_fused_available() or hasattr(gate, "weight_fp32"):
            self._q4_rg_static = False
            return None
        w = self._q4_rg_weight
        if w is None:
            gw = getattr(gate, "weight", None)
            sw = se._q4_fused_w
            try:
                ok = (
                    gw is not None and sw is not None
                    and gw.dtype == torch.bfloat16 and sw.dtype == torch.bfloat16
                    and gw.ndim == 2 and sw.ndim == 2 and gw.shape[1] == sw.shape[1]
                    and getattr(gate, "bias", None) is None
                )
            except Exception:
                ok = False
            if not ok:
                self._q4_rg_static = False
                return None
            w = torch.cat([gw.detach(), sw.detach()], dim=0).contiguous()
            self._q4_rg_weight = w
            self._q4_rg_wt = w.t()
            self._q4_rg_n_router = int(gw.shape[0])
        return w

    def _q4_router_gateup_linear(self, router_input: torch.Tensor):
        \"\"\"[q4-router-gateup] one fp32 MatMulV3 for router logits + shared gate_up.

        Returns (router_logits_view, proj) on success, else (None, None) -> baseline path.
        \"\"\"
        w = self._q4_router_gateup_weight()
        if w is None or router_input is None or router_input.ndim != 2 or router_input.dtype != torch.bfloat16:
            return None, None
        try:
            n_router = self._q4_rg_n_router
            proj = torch.mm(router_input, self._q4_rg_wt, out_dtype=torch.float32)
            global _Q4_RG_ARMED_LOGGED
            if not _Q4_RG_ARMED_LOGGED:
                _Q4_RG_ARMED_LOGGED = True
                print("[q4-router-gateup] armed: W_cat=%dx%d router_cols=%d gate_up_cols=%d" % (
                    int(w.shape[0]), int(w.shape[1]), n_router, int(w.shape[0]) - n_router), flush=True)
            return proj[:, :n_router], proj
        except Exception:
            self._q4_rg_static = False
            return None, None

    def _prepare_router_input(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> torch.Tensor:
"""
FM_OLD4 = """            router_logits = self._apply_router_linear(router_input)
            router_output_ready = maybe_record_event()
"""
FM_NEW4 = """            _q4_rl, _q4_proj = self._q4_router_gateup_linear(router_input)
            if _q4_rl is not None:
                # [q4-router-gateup] router + shared gate_up merged fp32 GEMM
                router_logits = _q4_rl
                self.ascend_shared_experts._q4_merged_proj = _q4_proj
                self.ascend_shared_experts._q4_merged_col0 = int(self.gate.weight.shape[0])
            else:
                self.ascend_shared_experts._q4_merged_proj = None
                router_logits = self._apply_router_linear(router_input)
            router_output_ready = maybe_record_event()
"""
FM_OLD5 = """                shared_out = self.ascend_shared_experts.forward(
                    prepared_shared_input,
                    milestones,
                    defer_output_wait=defer_shared_output_wait,
                    submitted_gate_up=submitted_gate_up,
                )
            return shared_out, routed_out
"""
FM_NEW5 = """                shared_out = self.ascend_shared_experts.forward(
                    prepared_shared_input,
                    milestones,
                    defer_output_wait=defer_shared_output_wait,
                    submitted_gate_up=submitted_gate_up,
                )
            if getattr(self, "_q4_rg_static", False):
                # [q4-router-gateup] clear per-forward handoff
                self.ascend_shared_experts._q4_merged_proj = None
            return shared_out, routed_out
"""

EDITS = ((SE, (("SE1", SE_OLD1, SE_NEW1), ("SE2", SE_OLD2, SE_NEW2), ("SE3", SE_OLD3, SE_NEW3),
               ("SE4", SE_OLD4, SE_NEW4), ("SE5", SE_OLD5, SE_NEW5), ("SE6", SE_OLD6, SE_NEW6))),
         (FM, (("FM1", FM_OLD1, FM_NEW1), ("FM1B", FM_OLD1B, FM_NEW1B), ("FM2", FM_OLD2, FM_NEW2),
               ("FM3", FM_OLD3, FM_NEW3), ("FM4", FM_OLD4, FM_NEW4), ("FM5", FM_OLD5, FM_NEW5))))


def _syntax(src, path):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "%s line %s: %s" % (path, e.lineno, e.msg)


def _patched(srcs):
    se, fm = srcs
    return (MARK in se and "_q4_swiglu_gate_f32_kernel" in se and "_q4_swiglu_gate_split_f32" in se
            and MARK in fm and "_q4_rg_static" in fm and "_q4_router_gateup_linear" in fm and "_Q4_RG_ARMED_LOGGED" in fm and "_q4_rg_wt" in fm
            and "_q4_merged_proj" in fm)


def status():
    srcs = []
    for p in (SE, FM):
        if not os.path.isfile(p):
            print("[q4-router-gateup] MISSING %s" % p)
            return 2
        s = open(p).read()
        ok, err = _syntax(s, p)
        if not ok:
            print("[q4-router-gateup] SYNTAX %s" % err)
            return 4
        srcs.append(s)
    se, fm = srcs
    p = _patched(srcs)
    p1_ok = ("_q4_fused_available" in se and "_q4_swiglu_gate_kernel" in se and "[q4-shared-fused]" in se)
    print("[q4-router-gateup] status: patched=%s p1_markers_ok=%s" % (p, p1_ok))
    return 0 if (p and p1_ok) else 1


def apply():
    srcs = []
    for p in (SE, FM):
        if not os.path.isfile(p):
            print("[q4-router-gateup] MISSING %s" % p)
            return 2
        srcs.append(open(p).read())
    if _patched(srcs):
        print("[q4-router-gateup] already applied")
        return status()
    out = list(srcs)
    for i, (path, edits) in enumerate(EDITS):
        s = out[i]
        for name, old, new in edits:
            if old not in s:
                print("[q4-router-gateup] REFUSE: anchor %s not found in %s" % (name, os.path.basename(path)))
                return 3
            s = s.replace(old, new, 1)
        out[i] = s
    for i, p in enumerate((SE, FM)):
        ok, err = _syntax(out[i], p)
        if not ok:
            print("[q4-router-gateup] REFUSE syntax: %s" % err)
            return 4
    if not _patched(out):
        print("[q4-router-gateup] REFUSE: patch verification failed")
        return 4
    p1_ok = ("_q4_fused_available" in out[0] and "_q4_swiglu_gate_kernel" in out[0] and "[q4-shared-fused]" in out[0])
    if not p1_ok:
        print("[q4-router-gateup] REFUSE: P1 markers would break")
        return 4
    for p, s in ((SE, out[0]), (FM, out[1])):
        bak = p + ".orig_q4rg"
        if not os.path.exists(bak):
            open(bak, "w").write(open(p).read())
        open(p, "w").write(s)
    print("[q4-router-gateup] shared_experts.py + fused_moe.py patched (AST ok); requires P1 applied")
    return status()


def revert():
    srcs = []
    for p in (SE, FM):
        if not os.path.isfile(p):
            print("[q4-router-gateup] MISSING %s" % p)
            return 2
        srcs.append(open(p).read())
    if not _patched(srcs):
        print("[q4-router-gateup] not applied")
        return status()
    out = []
    for i, (path, edits) in enumerate(EDITS):
        s = srcs[i]
        for name, old, new in reversed(edits):
            if new not in s:
                print("[q4-router-gateup] REFUSE revert: %s not found in %s" % (name, os.path.basename(path)))
                return 4
            s = s.replace(new, old, 1)
        out.append(s)
    for i, p in enumerate((SE, FM)):
        ok, err = _syntax(out[i], p)
        if not ok:
            print("[q4-router-gateup] REFUSE revert syntax: %s" % err)
            return 4
    if _patched(out):
        print("[q4-router-gateup] REFUSE revert: still patched")
        return 4
    same = all(os.path.exists(p + ".orig_q4rg") and open(p + ".orig_q4rg").read() == out[i]
               for i, p in enumerate((SE, FM)))
    for p, s in ((SE, out[0]), (FM, out[1])):
        open(p, "w").write(s)
    print("[q4-router-gateup] reverted%s" % (" (byte-identical to backup)" if same else " (surgical; differs from backup!?)"))
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
