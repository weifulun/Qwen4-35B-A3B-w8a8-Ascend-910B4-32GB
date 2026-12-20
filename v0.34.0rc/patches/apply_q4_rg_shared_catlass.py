#!/usr/bin/env python3
"""Q4 RG + shared-expert down CATLASS GEMM fast path (env-gated `Q4_RG_SHARED_CATLASS=1`, default off).

Patches two vllm-ascend files (byte-clean: backups kept; --revert restores pristine):
  1. `vllm_ascend/ops/fused_moe/gate_linear.py`
       AscendGateLinear.forward Tier-4 (bf16 x bf16 -> fp32 via torch.mm(out_dtype=fp32))
       is routed through the custom op `q4_rg_gate_gemm` (catlass NT32 fp32-out on the
       385->416 zero-padded weight) and sliced back to [rows,385]; env off -> original mm.
       Appended block imports `/workspace/deploy/rg_shared_custom/rg_shared_custom.py`,
       registers the ops and wraps UnquantizedLinearMethod.process_weights_after_loading
       to build `layer._q4_gate_w_pad` once (416 rows, 385 real + 31 zero).
  2. `vllm_ascend/ops/fused_moe/shared_experts.py`
       AscendSharedExperts.part2: when down_input is a bf16 tensor and env on, the
       shared-expert down_proj (x[rows,64] @ W[2048,64]^T -> [rows,2048]) goes through
       the custom op `q4_sm_down_gemm` (catlass NT256 bd8); env off / non-tensor down
       input (W8A8 tuples) / unsupported shapes -> original `self.layer.down_proj(...)`.

108 microbench (device1, graph N=64 distinct weights, events/10N, hot N=8):
  RG        torch.mm(out_dtype=fp32) cold 8.27us -> catlass 4.36us (0.53x; vs trace 12.03 = 0.36x)
            BIT-EXACT vs torch.mm (max_abs=0, neq=0; rows=1 & 6), both equal fp32-ref 6e-8/2e-7
  shared_dn F.linear cold 3.40us -> catlass 2.38us (0.70x); BIT-EXACT vs F.linear (max_abs=0)
  NPUGraph capture+replay of both ops: bit-equal.  est: RG -0.16ms + shared_dn -0.042ms ~= -0.20ms/step.

Usage: python3 apply_q4_rg_shared_catlass.py [--apply|--revert|--status|--check]
Env: Q4_WS (default /vllm-workspace), Q4_RG_SHARED_DIR (default /workspace/deploy/rg_shared_custom)
"""
import ast
import hashlib
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
GATE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "gate_linear.py")
SHARED = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "shared_experts.py")
FUSED = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "fused_moe.py")
ASSET_DIR = os.environ.get("Q4_RG_SHARED_DIR", "/workspace/deploy/rg_shared_custom")
BAK = ".orig_q4rgshared"
TAG_G = "q4-rg-shared-catlass"
TAG_S = "q4-shared-down-catlass"
BEGIN_G = "# [%s] begin" % TAG_G
END_G = "# [%s] end" % TAG_G
BEGIN_S = "# [%s] begin" % TAG_S
END_S = "# [%s] end" % TAG_S
TAG_F = "q4-rg-proj-catlass"
BEGIN_F = "# [%s] begin" % TAG_F
END_F = "# [%s] end" % TAG_F

GATE_ANCHOR = '''        if (
            self.weight.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
            and self.bias is None
        ):
            output = torch.mm(x, self.weight.t(), out_dtype=torch.float32)
            return output if not self.return_bias else (output, None)
'''

GATE_PATCHED = '''        if (
            self.weight.dtype == torch.bfloat16
            and x.dtype == torch.bfloat16
            and self.out_dtype == torch.float32
            and self.bias is None
        ):
            if _Q4_RG_SHARED_ON:
                _q4_wp = getattr(self, "_q4_gate_w_pad", None)
                _q4_out = _q4_rg_gate_gemm(x, self.weight, _q4_wp)
                _q4_out = _q4_out[:, :self.weight.shape[0]]
                return _q4_out if not self.return_bias else (_q4_out, None)
            output = torch.mm(x, self.weight.t(), out_dtype=torch.float32)
            return output if not self.return_bias else (output, None)
'''

SHARED_ANCHOR = '''    def part2(
        self,
        hidden_states: torch.Tensor,
        down_input: LinearInput,
    ):
        shared_out, _ = self.layer.down_proj(down_input)  # type: ignore
        return self._apply_output_gate(hidden_states, shared_out)
'''

SHARED_PATCHED = '''    def part2(
        self,
        hidden_states: torch.Tensor,
        down_input: LinearInput,
    ):
        if (
            _Q4_RG_SHARED_ON
            and isinstance(down_input, torch.Tensor)
            and down_input.dtype == torch.bfloat16
            and getattr(self.layer.down_proj, "bias", None) is None
            and hasattr(self.layer.down_proj, "weight")
        ):
            shared_out = _q4_sm_down_gemm(down_input, self.layer.down_proj.weight)
        else:
            shared_out, _ = self.layer.down_proj(down_input)  # type: ignore
        return self._apply_output_gate(hidden_states, shared_out)
'''

# v4 stack (109/110, Q4_MOE_SHARED_FUSED=1) active call site: fused-tail inside _finish_linear_wrapped_mlp
FUSED_ANCHOR = '''            shared_out, _ = self.layer.down_proj(down_input)
            return self._q4_gate_mul(shared_out, gate_sig)
'''

FUSED_PATCHED = '''            if (
                _Q4_RG_SHARED_ON
                and isinstance(down_input, torch.Tensor)
                and down_input.dtype == torch.bfloat16
                and getattr(self.layer.down_proj, "bias", None) is None
                and hasattr(self.layer.down_proj, "weight")
            ):
                shared_out = _q4_sm_down_gemm(down_input, self.layer.down_proj.weight)
            else:
                shared_out, _ = self.layer.down_proj(down_input)  # type: ignore
            return self._q4_gate_mul(shared_out, gate_sig)
'''

# v4 stack merged router+shared-gate_up proj (apply_q4_moe_router_gateup, Q4_MOE_ROUTER_GATEUP=1) call site
PROJ_ANCHOR = '''            proj = torch.mm(router_input, self._q4_rg_wt, out_dtype=torch.float32)
'''

PROJ_PATCHED = '''            if (
                _Q4_RG_SHARED_ON
                and _q4_rg_proj_gemm is not None
                and router_input.ndim == 2
                and router_input.dtype == torch.bfloat16
                and int(w.shape[0]) == 385
                and int(w.shape[1]) == 2048
            ):
                proj = _q4_rg_proj_gemm(router_input, w)
                proj = proj[:, :w.shape[0]]
            else:
                proj = torch.mm(router_input, self._q4_rg_wt, out_dtype=torch.float32)
'''

BLOCK_F = '''# [q4-rg-proj-catlass] begin
try:
    import os as _q4rgp_os
    import sys as _q4rgp_sys
    _q4rgp_dir = _q4rgp_os.environ.get("Q4_RG_SHARED_DIR", "/workspace/deploy/rg_shared_custom")
    if _q4rgp_dir not in _q4rgp_sys.path:
        _q4rgp_sys.path.insert(0, _q4rgp_dir)
    import rg_shared_custom as _q4rgp_mod
    _Q4_RG_SHARED_ON = bool(_q4rgp_mod.ENABLED)
    _q4_rg_proj_gemm = _q4rgp_mod.rg_proj_gemm
    if _Q4_RG_SHARED_ON:
        print("[q4-rg-proj-catlass] wrapper installed (env Q4_RG_SHARED_CATLASS=1)", flush=True)
except Exception as _q4rgp_e:
    _Q4_RG_SHARED_ON = False
    _q4_rg_proj_gemm = None
    print("[q4-rg-proj-catlass] import failed: %s: %s" % (type(_q4rgp_e).__name__, str(_q4rgp_e)[:200]), flush=True)
# [q4-rg-proj-catlass] end
'''

BLOCK_G = '''# [q4-rg-shared-catlass] begin
try:
    import os as _q4rs_os
    import sys as _q4rs_sys
    _q4rs_dir = _q4rs_os.environ.get("Q4_RG_SHARED_DIR", "/workspace/deploy/rg_shared_custom")
    if _q4rs_dir not in _q4rs_sys.path:
        _q4rs_sys.path.insert(0, _q4rs_dir)
    import rg_shared_custom as _q4rs_mod
    _Q4_RG_SHARED_ON = bool(_q4rs_mod.ENABLED)
    _q4_rg_gate_gemm = _q4rs_mod.rg_gate_gemm
    _q4_sm_down_gemm = _q4rs_mod.sm_down_gemm
    _q4rs_mod.install_pad_wrap(globals())
    if _Q4_RG_SHARED_ON:
        print("[q4-rg-shared-catlass] wrapper installed (env Q4_RG_SHARED_CATLASS=1)", flush=True)
except Exception as _q4rs_e:
    _Q4_RG_SHARED_ON = False
    print("[q4-rg-shared-catlass] import failed: %s: %s" % (type(_q4rs_e).__name__, str(_q4rs_e)[:200]), flush=True)
# [q4-rg-shared-catlass] end
'''

BLOCK_S = '''# [q4-shared-down-catlass] begin
try:
    import os as _q4sd_os
    import sys as _q4sd_sys
    _q4sd_dir = _q4sd_os.environ.get("Q4_RG_SHARED_DIR", "/workspace/deploy/rg_shared_custom")
    if _q4sd_dir not in _q4sd_sys.path:
        _q4sd_sys.path.insert(0, _q4sd_dir)
    import rg_shared_custom as _q4sd_mod
    _Q4_RG_SHARED_ON = bool(_q4sd_mod.ENABLED)
    _q4_sm_down_gemm = _q4sd_mod.sm_down_gemm
    if _Q4_RG_SHARED_ON:
        print("[q4-shared-down-catlass] wrapper installed (env Q4_RG_SHARED_CATLASS=1)", flush=True)
except Exception as _q4sd_e:
    _Q4_RG_SHARED_ON = False
    print("[q4-shared-down-catlass] import failed: %s: %s" % (type(_q4sd_e).__name__, str(_q4sd_e)[:200]), flush=True)
# [q4-shared-down-catlass] end
'''


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16] if os.path.isfile(path) else "missing"


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def _strip_block(src, begin, end):
    if begin in src and end in src and src.count(begin) == 1:
        head, _, tail = src.partition("\n" + begin)
        _, _, rest = tail.partition(end)
        src = head + rest
    return src


def status():
    for p in (GATE, SHARED, FUSED):
        if not os.path.isfile(p):
            print("[rg-shared] MISSING %s" % p)
            continue
        src = open(p).read()
        patched = (GATE_PATCHED in src or SHARED_PATCHED in src or FUSED_PATCHED in src
                   or PROJ_PATCHED in src or BEGIN_G in src or BEGIN_S in src or BEGIN_F in src)
        print("[rg-shared] %-16s sha=%s patched=%s backup=%s"
              % (os.path.basename(p), _sha(p), patched, _sha(p + BAK)))
    for f in ("rg_shared_custom.py", "hc_sm_gemm_ops.so"):
        fp = os.path.join(ASSET_DIR, f)
        print("[rg-shared] asset %-24s sha=%s exists=%s" % (f, _sha(fp), os.path.isfile(fp)))
    return 0


def apply():
    specs = (
        (GATE, [(GATE_ANCHOR, GATE_PATCHED, True)], BLOCK_G, BEGIN_G, END_G),
        (SHARED, [(FUSED_ANCHOR, FUSED_PATCHED, False), (SHARED_ANCHOR, SHARED_PATCHED, False)], BLOCK_S, BEGIN_S, END_S),
        (FUSED, [(PROJ_ANCHOR, PROJ_PATCHED, False)], BLOCK_F, BEGIN_F, END_F),
    )
    for p, reps, block, begin, end in specs:
        if not os.path.isfile(p):
            print("[rg-shared] MISSING %s" % p)
            return 2
        if not os.path.exists(p + BAK):
            open(p + BAK, "w").write(open(p).read())
        src = open(p + BAK).read()  # always rebuild from pristine backup -> idempotent
        out = src
        hits = 0
        for anchor, patched, required in reps:
            if patched in out:
                hits += 1
                continue
            if anchor in out:
                out = out.replace(anchor, patched, 1)
                hits += 1
            elif required:
                print("[rg-shared] ANCHOR MISSING in %s" % os.path.basename(p))
                return 3
            else:
                print("[rg-shared] note: optional anchor not present in %s (skip)" % os.path.basename(p))
        if hits == 0:
            print("[rg-shared] no anchor matched in %s" % os.path.basename(p))
            return 3
        out = _strip_block(out, begin, end)
        out = out.rstrip("\n") + "\n" + block
        ok, err = _syntax_ok(out)
        if not ok:
            print("[rg-shared] REFUSE syntax in %s: %s" % (os.path.basename(p), err))
            return 4
        open(p, "w").write(out)
        print("[rg-shared] patched %s (%d site(s); AST ok)" % (os.path.basename(p), hits))
    return status()


def revert():
    n = 0
    for p in (GATE, SHARED, FUSED):
        if os.path.isfile(p + BAK):
            open(p, "w").write(open(p + BAK).read())
            os.remove(p + BAK)
            n += 1
            print("[rg-shared] reverted %s from backup (byte-clean)" % os.path.basename(p))
        else:
            print("[rg-shared] no backup for %s" % os.path.basename(p))
    return 0 if n else 1


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
