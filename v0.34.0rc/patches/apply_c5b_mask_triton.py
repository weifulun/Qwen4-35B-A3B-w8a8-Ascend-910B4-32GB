#!/usr/bin/env python3
"""C5b: fuse the C5 EP expert mask + weight multiply into one Triton kernel.

C5 (`apply_fast_expert_mask.py`) replaced the `expert_map[topk_ids]` gather
with 5 small elementwise ops per MoE layer:
  GreaterEqual + Less + LogicalAnd + Cast(bool->bf16) + Mul
which the C3+C4+C5 re-profile measured at ~+0.42ms/step (GE 0.139, LT 0.135,
AND/Cast/Mul remainder).  C5b replaces them with a single Triton kernel that
loads topk_weights/topk_ids once, keeps entries with lo <= id < hi and writes
`out = w * keep`:

  env Q4_FAST_EXPERT_MASK=2  -> use the fused Triton kernel (C5b)
  env Q4_FAST_EXPERT_MASK=1  -> keep the C5 torch range-comparison path
  env Q4_FAST_EXPERT_MASK=0  -> original expert_map gather path

Semantics identical to `topk_weights * (topk_ids>=lo & topk_ids<hi)` (NaN
weights aside; none in practice).  Requires C5 already applied
(`[fast-emask]` marker).  Only modifies the AllGather dispatch block and
appends the kernel/helper at module end.

Usage: python3 apply_c5b_mask_triton.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "token_dispatcher.py")
BAK = ".orig_c5b"
MARK = "[fast-emask-triton]"

OLD = """            if os.environ.get("Q4_FAST_EXPERT_MASK", "0") == "1":
                # [fast-emask] linear EP placement: expert_map is -1 outside the
                # contiguous local range, so the gather+IndexCheck reduces to two
                # integer comparisons (bit-identical mask, no aclnnIndex).
                mask = (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)
            else:
                mask = expert_map[topk_ids] != -1
            topk_weights = topk_weights * mask
"""

NEW = """            _emask_mode = os.environ.get("Q4_FAST_EXPERT_MASK", "0")
            if _emask_mode == "2" and _q4_fused_expert_mask_mul is not None:
                # [fast-emask-triton] one fused kernel: range mask + weight multiply
                topk_weights = _q4_fused_expert_mask_mul(
                    topk_weights, topk_ids, first_expert_idx, last_expert_idx
                )
            elif _emask_mode == "1":
                # [fast-emask] linear EP placement: expert_map is -1 outside the
                # contiguous local range, so the gather+IndexCheck reduces to two
                # integer comparisons (bit-identical mask, no aclnnIndex).
                mask = (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)
                topk_weights = topk_weights * mask
            else:
                mask = expert_map[topk_ids] != -1
                topk_weights = topk_weights * mask
"""

APPENDIX = """
# [fast-emask-triton] begin
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_emask_mul_kernel(w_ptr, id_ptr, out_ptr, lo, hi, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        ids = tl.load(id_ptr + offs, mask=m, other=0)
        w = tl.load(w_ptr + offs, mask=m, other=0.0)
        keep = (ids >= lo) & (ids < hi)
        tl.store(out_ptr + offs, tl.where(keep, w, 0.0), mask=m)

    def _q4_fused_expert_mask_mul(topk_weights, topk_ids, lo, hi):
        if not topk_weights.is_contiguous():
            topk_weights = topk_weights.contiguous()
        if not topk_ids.is_contiguous():
            topk_ids = topk_ids.contiguous()
        out = torch.empty_like(topk_weights)
        n = topk_weights.numel()
        grid = (triton.cdiv(n, 256),)
        _q4_emask_mul_kernel[grid](topk_weights, topk_ids, out, lo, hi, n, BLOCK=256)
        return out
except Exception:  # pragma: no cover - fall back to C5 torch path
    _q4_fused_expert_mask_mul = None
# [fast-emask-triton] end
"""


def _patched(src):
    return NEW in src and MARK in src and "_q4_emask_mul_kernel" in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[c5b] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    c5 = "[fast-emask]" in src
    print("[c5b] status: patched=%s c5_present=%s syntax_ok=%s %s" % (
        _patched(src), c5, ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[c5b] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[c5b] already applied")
        return status()
    if "[fast-emask]" not in src or OLD not in src:
        print("[c5b] PRECONDITION MISSING: C5 range-mask block not found (apply C5 first)")
        return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(OLD, NEW, 1)
    if not out.endswith("\n"):
        out += "\n"
    out += APPENDIX
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[c5b] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[c5b] token_dispatcher.py: fused Triton expert-mask kernel (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    changed = 0
    if NEW in src:
        src = src.replace(NEW, OLD, 1)
        changed = 1
    idx = src.find("\n# [fast-emask-triton] begin")
    if idx >= 0:
        end = src.find("# [fast-emask-triton] end", idx)
        if end >= 0:
            end += len("# [fast-emask-triton] end")
            src = src[:idx] + src[end:]
            changed = 1
    if changed:
        src = src.rstrip("\n") + "\n"
        open(FILE, "w").write(src)
        return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[c5b] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
