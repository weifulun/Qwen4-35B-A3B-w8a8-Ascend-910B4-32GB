#!/usr/bin/env python3
"""opt2-genopt G1: draft-only weight-only int8 LM head (W8A16, NOT R3's W8A8 dynamic).

Why
---
The MTP drafter calls the LM head 5x/step (1 draft-prefill graph + 4 draft-decode
graph steps, M=1) and the target calls it 1x/step (M=6). vLLM's
`share_target_lm_head` replaces the drafter's lm_head with the target's bf16
module, so all 6 calls read the same bf16 shard weight [31040, 2048] =
121.3 MiB/rank from HBM (127.2 MB) -- bigger than the 910B4's 96 MB L2, so the
effective bf16 F.linear bandwidth is only ~0.75 TB/s (M=1 170.5us, M=6 175.7us
on 108; 2026-12-19 108 microbench).

A **weight-only int8** copy (per-output-channel symmetric antiquant scale, bf16
activations, NO activation quantization) is 63.5 MB/rank: it fits the 96 MB L2.
`torch_npu.npu_weight_quant_batchmatmul(x_bf16, w_i8.t() non-contiguous [K,N]
view, scale[N] bf16, None,None,None,None)` measured on 108:
  M=1 40.9us warm / ~114us cold (after a 127 MB bf16 read evicts L2); M=6 44.8us warm.
isolated 5xM1 + 1xM6 step = 250-260us vs bf16 1030-1035us (upper bound -0.77ms/step;
real context has draft-forward/target L2 interference -> expected -0.35..-0.65ms/step).

This is NOT the rejected R3 `W8A8 dynamic` path (npu_dynamic_quant + npu_quant_matmul
= 240-250us, slower than bf16). Here activations stay bf16 and only weights are
int8; the fixed overhead is amortized over the 31040x2048 shard and the weight
fits L2. Accuracy on synthetic logits (W~N(0,0.02) bf16, x~N(0,1)): mean_abs 0.0052,
max_abs 0.031 at logit_std 0.88; deterministic; argmax flips only near ties.

Safety boundary: **draft only**. The target lm_head stays bf16 (W8A8 output-quality
contract unchanged; GSM8K/GPQA target logits untouched). Only draft proposals may
change on near ties -> only acceptance length (AL) can move.

Patch (idempotent, surgical, AST-checked, default off via env):
  1. vllm-ascend/vllm_ascend/models/qwen4_exp/mtp.py
     - add `_Q4WeightOnlyInt8HeadMethod` (quant_method.apply -> npu_weight_quant_batchmatmul)
     - add `_maybe_quantize_draft_lm_head(model)`; called from
       AscendQwen4ExpMTP.process_weights_after_loading (after prepare_model_textgr_weights)
       builds per-channel int8 copy, replaces lm_head.quant_method, releases bf16 weight,
       sets model.has_own_int8_lm_head = True.
  2. vllm/vllm/v1/worker/gpu/spec_decode/eagle/utils.py
     - `share_target_lm_head`: skip sharing when `getattr(draft_model,
       "has_own_int8_lm_head", False)` (1-line guard).
Env: Q4_DRAFT_LMHEAD_WO8=1 (default 0 -> inert), Q4_WS (default /vllm-workspace).
Usage: python3 apply_draft_lmhead_wo8.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
MTP = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "mtp.py")
UTILS = os.path.join(WS, "vllm", "vllm", "v1", "worker", "gpu", "spec_decode", "eagle", "utils.py")
ENV_NAME = "Q4_DRAFT_LMHEAD_WO8"
MARK = "[draft-lmhead-wo8]"

# ---------------- mtp.py anchors ----------------
IMPORT_ANCHOR = "import regex as re\nimport torch\n"
IMPORT_NEW = "import os  # [draft-lmhead-wo8]\nimport regex as re\nimport torch\n"
CLASS_ANCHOR = "\nclass AscendQwen4ExpMTP(upstream_mtp.Qwen4ExpMTP):\n"
CALL_ANCHOR = "        prepare_model_textgr_weights(self)\n"

HELPER = '''

# [draft-lmhead-wo8] Weight-only int8 (W8A16) copy of the MTP drafter's LM head.
# Target lm_head stays bf16 (W8A8 output-quality contract); only draft proposals / AL can move.
class _Q4WeightOnlyInt8HeadMethod:
    """quant_method.apply(layer, x, bias) -> bf16 logits via npu_weight_quant_batchmatmul.

    Per-output-channel symmetric int8 weights (63.5MB/rank for shard 31040x2048, fits
    the 96MB L2) with bf16 activations (no activation quantization). Weight is passed
    as the non-contiguous [K, N] transpose view of the contiguous int8 [N, K] tensor,
    which is the fast layout for npu_weight_quant_batchmatmul.
    """

    def __init__(self, weight_i8: torch.Tensor, scale: torch.Tensor, out_dim: int) -> None:
        self.weight_i8 = weight_i8          # [N, K] int8 contiguous (kept alive)
        self.weight_kn = weight_i8.t()      # [K, N] non-contiguous view
        self.scale = scale                  # [N] bf16 per-output-channel antiquant scale
        self.out_dim = out_dim

    def apply(self, layer, x, bias=None):
        import torch_npu

        if bias is not None:
            raise NotImplementedError("draft wo8 lm_head does not support bias")
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        if not flat.is_contiguous():
            flat = flat.contiguous()
        out = torch_npu.npu_weight_quant_batchmatmul(
            flat, self.weight_kn, self.scale, None, None, None, None
        )
        return out.reshape(*orig_shape[:-1], self.out_dim)


def _draft_lmhead_wo8_enabled() -> bool:
    return os.environ.get("Q4_DRAFT_LMHEAD_WO8", "0") == "1"


def _maybe_quantize_draft_lm_head(model) -> None:
    """Called from AscendQwen4ExpMTP.process_weights_after_loading (once, load time)."""
    if not _draft_lmhead_wo8_enabled():
        return
    from vllm.logger import logger

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None or not isinstance(lm_head, torch.nn.Module):
        return
    config = getattr(model, "config", None)
    if config is not None and getattr(config, "tie_word_embeddings", False):
        logger.warning_once("[draft-lmhead-wo8] skipped: tied word embeddings")
        return
    if getattr(lm_head, "quant_method", None) is not None and hasattr(
        lm_head.quant_method, "weight_kn"
    ):
        model.has_own_int8_lm_head = True
        return
    weight = getattr(lm_head, "weight", None)
    if weight is None or weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        return
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or cols <= 0:
        return
    w = weight.detach()
    wf = w.float()
    amax = wf.abs().amax(dim=1).clamp_min(1e-8)
    scale = (amax / 127.0).to(torch.bfloat16).flatten().contiguous()
    w_i8 = torch.round(wf / scale.float().unsqueeze(1)).clamp(-127, 127).to(torch.int8).contiguous()
    lm_head.quant_method = _Q4WeightOnlyInt8HeadMethod(w_i8, scale, rows)
    # keep the int8 tensors alive on the module and release the bf16 weight
    lm_head._q4_wo8_weight_i8 = w_i8
    lm_head._q4_wo8_scale = scale
    lm_head.weight = None
    model.has_own_int8_lm_head = True
    logger.info_once(
        "[draft-lmhead-wo8] draft lm_head -> weight-only int8 per-channel, shard=%dx%d",
        rows,
        cols,
    )
'''

CALL_NEW = CALL_ANCHOR + "        _maybe_quantize_draft_lm_head(self)\n"

# ---------------- eagle/utils.py anchor ----------------
SHARE_OLD = """    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not (
        can_share
        and target_lm_head is not None
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
"""
SHARE_NEW = """    draft_lm_head = getattr(draft_model, "lm_head", None)
    if not (
        can_share
        and not getattr(draft_model, "has_own_int8_lm_head", False)  # [draft-lmhead-wo8]
        and target_lm_head is not None
        and _should_share(draft_model, "has_own_lm_head", draft_lm_head, target_lm_head)
    ):
"""


def _parse(src):
    try:
        return ast.parse(src), None
    except SyntaxError as e:
        return None, e


def _has_mtp_helper(tree):
    return any(
        isinstance(n, ast.FunctionDef) and n.name == "_maybe_quantize_draft_lm_head"
        for n in tree.body
    )


def _mtp_calls_helper(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.ClassDef) and n.name == "AscendQwen4ExpMTP":
            for item in n.body:
                if isinstance(item, ast.FunctionDef) and item.name == "process_weights_after_loading":
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                            if sub.func.id == "_maybe_quantize_draft_lm_head":
                                return True
    return False


def _mtp_patched(src):
    tree, err = _parse(src)
    if tree is None:
        return False, "syntax: line %s %s" % (err.lineno, err.msg)
    ok = _has_mtp_helper(tree) and _mtp_calls_helper(tree) and ("class _Q4WeightOnlyInt8HeadMethod" in src)
    return ok, ""


def _utils_patched(src):
    tree, err = _parse(src)
    if tree is None:
        return False, "syntax: line %s %s" % (err.lineno, err.msg)
    ok = SHARE_NEW in src and SHARE_OLD not in src
    return ok, ""


def status():
    rc = 0
    all_ok = True
    for path, checker, tag in ((MTP, _mtp_patched, "mtp.py"), (UTILS, _utils_patched, "eagle/utils.py")):
        if not os.path.isfile(path):
            print("[wo8] MISSING %s" % path)
            rc = 2
            all_ok = False
            continue
        ok, msg = checker(open(path).read())
        print("[wo8] %-14s patched=%s %s (env %s=%s)" % (tag, ok, msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
        if not ok:
            rc = 1
            all_ok = False
    print("[wo8] status: patched=%s (env %s=%s)" % (all_ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return rc


def apply():
    # --- mtp.py ---
    if not os.path.isfile(MTP):
        print("[wo8] MISSING %s" % MTP)
        return 2
    src = open(MTP).read()
    ok, msg = _mtp_patched(src)
    if ok:
        print("[wo8] mtp.py already patched")
    else:
        if msg:
            print("[wo8] mtp.py REFUSE %s" % msg)
            return 4
        if not os.path.exists(MTP + ".orig_draftlmheadwo8"):
            open(MTP + ".orig_draftlmheadwo8", "w").write(src)
        if src.count(CLASS_ANCHOR) != 1 or src.count(CALL_ANCHOR) != 1:
            print("[wo8] mtp.py anchor count class=%d call=%d" % (src.count(CLASS_ANCHOR), src.count(CALL_ANCHOR)))
            return 3
        if IMPORT_ANCHOR not in src:
            print("[wo8] mtp.py import anchor missing")
            return 3
        out = src.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
        out = out.replace(CLASS_ANCHOR, HELPER + CLASS_ANCHOR, 1)
        out = out.replace(CALL_ANCHOR, CALL_NEW, 1)
        tree, err = _parse(out)
        if tree is None:
            print("[wo8] mtp.py REFUSE syntax line %s: %s" % (err.lineno, err.msg))
            return 4
        if not (_has_mtp_helper(tree) and _mtp_calls_helper(tree)):
            print("[wo8] mtp.py REFUSE AST check failed")
            return 4
        open(MTP, "w").write(out)
        print("[wo8] mtp.py patched (inert until %s=1)" % ENV_NAME)

    # --- eagle/utils.py ---
    if not os.path.isfile(UTILS):
        print("[wo8] MISSING %s" % UTILS)
        return 2
    src = open(UTILS).read()
    ok, msg = _utils_patched(src)
    if ok:
        print("[wo8] eagle/utils.py already patched")
    else:
        if msg:
            print("[wo8] eagle/utils.py REFUSE %s" % msg)
            return 4
        if not os.path.exists(UTILS + ".orig_draftlmheadwo8"):
            open(UTILS + ".orig_draftlmheadwo8", "w").write(src)
        if src.count(SHARE_OLD) != 1:
            print("[wo8] eagle/utils.py share anchor count=%d" % src.count(SHARE_OLD))
            return 3
        out = src.replace(SHARE_OLD, SHARE_NEW, 1)
        tree, err = _parse(out)
        if tree is None:
            print("[wo8] eagle/utils.py REFUSE syntax line %s: %s" % (err.lineno, err.msg))
            return 4
        open(UTILS, "w").write(out)
        print("[wo8] eagle/utils.py patched")
    return status()


def revert():
    n = 0
    if os.path.isfile(MTP):
        src = open(MTP).read()
        if HELPER in src or CALL_NEW in src or IMPORT_NEW in src:
            src = src.replace(HELPER, "", 1)
            src = src.replace(CALL_NEW, CALL_ANCHOR, 1)
            src = src.replace(IMPORT_NEW, IMPORT_ANCHOR, 1)
            open(MTP, "w").write(src)
            n += 1
        elif os.path.exists(MTP + ".orig_draftlmheadwo8"):
            open(MTP, "w").write(open(MTP + ".orig_draftlmheadwo8").read())
            n += 1
    if os.path.isfile(UTILS):
        src = open(UTILS).read()
        if SHARE_NEW in src:
            open(UTILS, "w").write(src.replace(SHARE_NEW, SHARE_OLD, 1))
            n += 1
        elif os.path.exists(UTILS + ".orig_draftlmheadwo8"):
            open(UTILS, "w").write(open(UTILS + ".orig_draftlmheadwo8").read())
            n += 1
    return n


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[wo8] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
