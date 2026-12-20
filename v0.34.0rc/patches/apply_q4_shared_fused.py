#!/usr/bin/env python3
"""MoE-P1: fused shared-expert tail (merge shared_expert_gate into gate_up_proj
+ single Triton swiglu/gate kernel + single Triton sigmoid-gate multiply).

Why
---
Qwen4-35B-A3B shared expert (BF16, TP8) runs per MoE layer:
  gate_up_proj [T,2048]x[128,2048] (MatMulV2, ~5.7us micro / 8.1us trace)
  npu_swiglu   [T,128]->[T,64]       (SwiGlu,   ~2.9us / 3.3us)
  down_proj    [T,64]x[2048,64]      (MatMulV2, ~3.7us / 7.1us)
  expert_gate  [T,2048]x[1,2048]     (MatMulV2, ~4.8us / 4.8us)
  sigmoid(gate)*down                  (Sigmoid 1.3us + Mul 3.3us / 1.4+6.0us)

Measured (opt108/opt2/moe/micro/mb_shared2.py, profiler kernel durations):
  current chain 21.8us/layer (micro) / 30.6us/layer (109 trace)
  fused chain:  gate_up [T,129] 5.88 + _q4_swiglu_gate_kernel 2.36
              + down 3.67 + _q4_gate_mul_kernel 1.90 = 13.8us/layer
  => -7.9us/layer (micro equivalent), ~-0.32..-0.45 ms/step E2E

Design (env Q4_MOE_SHARED_FUSED=1, default off):
  * Lazily (first forward, after weights are loaded) build
      merged_gate_up = cat([gate_up_proj.weight (N,H), expert_gate.weight (1,H)], 0)
    (adds one extra bf16 row to gate_up_proj; output column -1 is the gate logit).
    Only for the unquantized BF16 LINEAR_WRAPPER shared-expert path, no LoRA,
    no bias, no fine-grained-TP custom linear, no multistream, no NZ format.
  * gate_up = F.linear(x, merged_gate_up) -> [T, N+1]
  * _q4_swiglu_gate_kernel: reads [T, N+1] (stride N+1), writes swiglu [T,N/2]
    and sigmoid(gate) [T,1] in one Triton kernel. Uses explicit bit-level
    RTNE bf16 rounding (Triton's implicit bf16 cast truncates ties; torch
    aclnn cast is RTNE) so the output is bit-identical to the baseline chain.
  * down_proj -> [T,H]; _q4_gate_mul_kernel multiplies by sigmoid(gate) (RNE).
  * Reads the last column of the merged GEMM as gate; no separate expert_gate
    MatMulV2 / npu_swiglu / Sigmoid / Mul kernels.

Numeric equivalence (micro, opt108/opt2/moe/micro/test_rne_chain.py):
  - Decode M=6 (and M=1 draft): bit-exact for every op (gate_up/gate/swiglu/
    gate_sig/mul) -- chain exact=True.
  - M=42: gate_up 1/5376 element differs 1 bf16 ulp (MatMulV2 N=129 vs N=128
    tiling); rest exact. M=2048: 40/262144 elements 1 ulp. gate column exact
    at every M. (Same 1-ulp class as C6 HC Triton; validated by GSM8K/AL.)

Usage:
  python3 apply_q4_shared_fused.py [--apply|--revert|--status]
Env: Q4_WS (default /vllm-workspace)
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "shared_experts.py")
BAK = FILE + ".orig_q4sharedfused"
MARK = "[q4-shared-fused]"

IMPORT_ANCHOR = "from dataclasses import dataclass\n"
IMPORT_NEW = "import os  # [q4-shared-fused]\nfrom dataclasses import dataclass\n"

INIT_ANCHOR = """        self.quant_type = quant_type
        self.lora_context = None
"""
INIT_NEW = """        self.quant_type = quant_type
        self.lora_context = None
        # [q4-shared-fused] lazily resolved shared-expert fused tail
        self._q4_fused_w = None
        self._q4_fused_ready = None
        self._q4_fused_half = 0
"""

ENQ_ANCHOR = """            else:
                gate_up = self.part1(prepared_execution.gate_up_input)
"""
ENQ_NEW = """            else:
                if self._q4_fused_available() and isinstance(prepared_execution.gate_up_input, torch.Tensor):
                    # [q4-shared-fused] one GEMM for gate_up (N rows) + expert_gate (1 row)
                    gate_up = torch.nn.functional.linear(prepared_execution.gate_up_input, self._q4_fused_w)
                else:
                    gate_up = self.part1(prepared_execution.gate_up_input)
"""

FIN_ANCHOR = """        if submitted_gate_up.path is SharedExpertMLPPath.W8A8_MXFP_LINEAR:
            down_input = self._prepare_w8a8_mxfp_down_input(submitted_gate_up.gate_up)
        else:
            shared_act = self.apply_activation(submitted_gate_up.gate_up)
            down_input = self._prepare_linear_input_for_overlap(self.layer.down_proj, shared_act)
        self._wait_for_routed_stage(
            milestones,
            milestones.routed_combine_start,
            "routed_combine_start",
        )
        return self.part2(submitted_gate_up.hidden_states, down_input)
"""
FIN_NEW = """        fused_proj = submitted_gate_up.gate_up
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
            down_input = self._prepare_linear_input_for_overlap(self.layer.down_proj, shared_act)
            self._wait_for_routed_stage(
                milestones,
                milestones.routed_combine_start,
                "routed_combine_start",
            )
            shared_out, _ = self.layer.down_proj(down_input)
            return self._q4_gate_mul(shared_out, gate_sig)
        if submitted_gate_up.path is SharedExpertMLPPath.W8A8_MXFP_LINEAR:
            down_input = self._prepare_w8a8_mxfp_down_input(submitted_gate_up.gate_up)
        else:
            shared_act = self.apply_activation(submitted_gate_up.gate_up)
            down_input = self._prepare_linear_input_for_overlap(self.layer.down_proj, shared_act)
        self._wait_for_routed_stage(
            milestones,
            milestones.routed_combine_start,
            "routed_combine_start",
        )
        return self.part2(submitted_gate_up.hidden_states, down_input)
"""

PART1_ANCHOR = """    def part1(
        self,
        hidden_states: LinearInput,
    ):
"""
METHODS = '''    # [q4-shared-fused] begin
    def _q4_fused_available(self) -> bool:
        """Whether the fused shared-expert tail is armed for this layer."""
        if self._q4_fused_ready is None:
            self._q4_resolve_fused()
        return bool(self._q4_fused_ready)

    def _q4_resolve_fused(self) -> None:
        ok = False
        try:
            if (
                os.environ.get("Q4_MOE_SHARED_FUSED", "0") == "1"
                and _q4_swiglu_gate_kernel is not None
                and _q4_gate_mul_kernel is not None
                and not self.multistream_overlap
                and self.lora_context is None
                and self.swiglu_limit == 0.0
                and float(self.swiglu_alpha) == 1.0
                and float(self.swiglu_beta) == 0.0
                and self._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
            ):
                from vllm.model_executor.layers.activation import SiluAndMul
                from vllm_ascend.utils import is_internal_npu_format

                gate = getattr(self.layer, "expert_gate", None)
                gu = getattr(self.layer, "gate_up_proj", None)
                gw = getattr(gate, "weight", None)
                gw_up = getattr(gu, "weight", None)
                if (
                    isinstance(self.layer.act_fn, SiluAndMul)
                    and gw is not None
                    and gw_up is not None
                    and gw.dtype == torch.bfloat16
                    and gw_up.dtype == torch.bfloat16
                    and gw.ndim == 2
                    and gw_up.ndim == 2
                    and gw.shape[0] == 1
                    and gw_up.shape[0] >= 32
                    and gw_up.shape[0] % 2 == 0
                    and gw.shape[1] == gw_up.shape[1]
                    and int(gw_up.shape[0]) // 2 >= 16
                    and (int(gw_up.shape[0]) // 2 & (int(gw_up.shape[0]) // 2 - 1)) == 0
                    and gw_up.shape[1] == self.hidden_size
                    and getattr(gate, "bias", None) is None
                    and getattr(gu, "bias", None) is None
                    and getattr(gu, "custom_op", None) is None
                    and not is_internal_npu_format(gw)
                    and not is_internal_npu_format(gw_up)
                ):
                    merged = torch.cat([gw_up.detach(), gw.detach()], dim=0).contiguous()
                    self._q4_fused_w = merged
                    self._q4_fused_half = int(gw_up.shape[0]) // 2
                    logger.info_once(
                        "[q4-shared-fused] armed: gate_up %d rows + expert_gate 1 row (half=%d)",
                        int(merged.shape[0]), self._q4_fused_half,
                    )
                    ok = True
        except Exception:
            ok = False
        if not ok:
            self._q4_fused_w = None
            self._q4_fused_half = 0
        self._q4_fused_ready = ok

    def _q4_swiglu_gate_split(self, proj: torch.Tensor):
        rows = proj.shape[0]
        half = self._q4_fused_half
        act = torch.empty((rows, half), dtype=torch.bfloat16, device=proj.device)
        gate = torch.empty((rows, 1), dtype=torch.bfloat16, device=proj.device)
        if rows > 0:
            _q4_swiglu_gate_kernel[(rows,)](proj, act, gate, proj.stride(0), BLOCK=half)
        return act, gate

    def _q4_gate_mul(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        rows, cols = x.shape
        out = torch.empty_like(x)
        if rows > 0 and cols > 0:
            block = 1024
            nb = (cols + block - 1) // block
            _q4_gate_mul_kernel[(rows * nb,)](x, gate, out, rows, cols, nb, BLOCK=block)
        return out
    # [q4-shared-fused] end

'''

APPENDIX = '''
# [q4-shared-fused] begin
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_bf16_rne(v):
        bits = v.to(tl.uint32, bitcast=True)
        lsb = (bits >> 16) & 1
        bits = (bits + 0x7FFF + lsb) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

    @triton.jit
    def _q4_swiglu_gate_kernel(x_ptr, act_ptr, gs_ptr, stride_row, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        a = tl.load(x_ptr + row * stride_row + offs).to(tl.float32)
        b = tl.load(x_ptr + row * stride_row + BLOCK + offs).to(tl.float32)
        tl.store(act_ptr + row * BLOCK + offs, _q4_bf16_rne((a * tl.sigmoid(a)) * b))
        g = tl.load(x_ptr + row * stride_row + 2 * BLOCK).to(tl.float32)
        tl.store(gs_ptr + row, _q4_bf16_rne(tl.sigmoid(g)))

    @triton.jit
    def _q4_gate_mul_kernel(x_ptr, gs_ptr, out_ptr, rows, cols, nb, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        row = pid // nb
        cb = pid % nb
        offs = cb * BLOCK + tl.arange(0, BLOCK)
        m = offs < cols
        g = tl.load(gs_ptr + row).to(tl.float32)
        x = tl.load(x_ptr + row * cols + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * cols + offs, _q4_bf16_rne(x * g), mask=m)
except Exception:  # pragma: no cover
    _q4_swiglu_gate_kernel = None
    _q4_gate_mul_kernel = None
# [q4-shared-fused] end
'''


def _patched(src):
    return (
        MARK in src
        and "_q4_swiglu_gate_kernel" in src
        and "_q4_fused_available" in src
        and "Q4_MOE_SHARED_FUSED" in src
    )


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[q4-shared-fused] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[q4-shared-fused] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[q4-shared-fused] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[q4-shared-fused] already applied")
        return status()
    for name, anchor in (("IMPORT", IMPORT_ANCHOR), ("INIT", INIT_ANCHOR), ("ENQ", ENQ_ANCHOR),
                         ("FIN", FIN_ANCHOR), ("PART1", PART1_ANCHOR)):
        if anchor not in src:
            print("[q4-shared-fused] REFUSE: anchor %s not found" % name)
            return 3
    if not os.path.exists(BAK):
        open(BAK, "w").write(src)
    out = src
    out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    out = out.replace(INIT_ANCHOR, INIT_NEW, 1)
    out = out.replace(ENQ_ANCHOR, ENQ_NEW, 1)
    out = out.replace(FIN_ANCHOR, FIN_NEW, 1)
    out = out.replace(PART1_ANCHOR, METHODS + PART1_ANCHOR, 1)
    if not out.endswith("\n"):
        out += "\n"
    out += APPENDIX
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[q4-shared-fused] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[q4-shared-fused] shared_experts.py: fused shared-expert tail patched (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        print("[q4-shared-fused] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if not _patched(src):
        print("[q4-shared-fused] not applied")
        return status()
    out = src
    out = out.replace(IMPORT_NEW, IMPORT_ANCHOR, 1)
    out = out.replace(INIT_NEW, INIT_ANCHOR, 1)
    out = out.replace(ENQ_NEW, ENQ_ANCHOR, 1)
    out = out.replace(FIN_NEW, FIN_ANCHOR, 1)
    out = out.replace(METHODS + PART1_ANCHOR, PART1_ANCHOR, 1)
    if APPENDIX in out:
        out = out.replace(APPENDIX, "", 1)
    ok, err = _syntax_ok(out)
    if not ok or _patched(out):
        print("[q4-shared-fused] REFUSE revert: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    if os.path.exists(BAK) and open(BAK).read() == out:
        open(FILE, "w").write(out)
        print("[q4-shared-fused] reverted (byte-identical to backup)")
        return 0
    open(FILE, "w").write(out)
    print("[q4-shared-fused] reverted (surgical; differs from backup!?)")
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
