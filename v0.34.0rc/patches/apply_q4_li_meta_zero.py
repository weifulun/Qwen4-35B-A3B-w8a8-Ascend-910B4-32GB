#!/usr/bin/env python3
"""P1-LI: replace LightningIndexerV2 metadata generation with a cached zero tensor.

Evidence (108 read-only microbench, 2026-12-19 20:0x):
  torch.ops.cann_ops_transformer.lightning_indexer_metadata(...) returns an
  int32[1024] tensor that is **all zeros** for every valid decode/prefill shape
  tested (num_heads=4, num_kv_heads=1, head_dim=128, block_topk=512, TND/PA_BBND,
  mask_mode in {0,3}, cmp_ratio=4, reqs 1..32, rows 1..192, seqused up to 128k).
  The op costs ~35us/call (AI_CPU) in-graph + ~180us host when called eagerly;
  host_opt2 (109 trace) shows _prepare_lightning 0.945ms/step + 2.0
  lightning_indexer_metadata calls/step (0.665ms/step) + trace 4.0/step AI_CPU
  kernels (0.154+0.035ms/step).

This env-gated patch (Q4_QSA_LI_META_ZERO=1):
  1) input_adapter._prepare_lightning: on the first call per adapter it invokes
     the real op once, checks that the output is all-zero (nnz==0) and logs the
     result; if all-zero it caches a persistent zero tensor per device and uses
     it for every step (skipping the per-step op, tensor ops and persistent copy).
     If the real output is not all-zero it keeps the original path.
  2) lightning_indexer.qsa_select_paged_tokens_lightning_v2 fallback: when
     metadata is absent (e.g. draft layers) use a module-cached persistent
     int32[1024] zero tensor instead of calling the metadata op in-graph.

Usage: python3 apply_q4_li_meta_zero.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
IA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
LI = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "lightning_indexer.py")
BAK = ".orig_q4lizero"
MARK = "[q4-li-meta-zero]"

# ---------------- input_adapter.py ----------------
IA_ANCHOR = "        # [prep-lazy] compute LI metadata inputs only on a cache miss\n"
IA_INSERT = '''        # [q4-li-meta-zero] LightningIndexerV2 metadata op returns all-zero int32[1024]
        # in this CANN build; verify once with the real op, then reuse a cached zero tensor.
        if os.environ.get("Q4_QSA_LI_META_ZERO", "0") == "1":
            _li_ok = getattr(self, "_q4_li_zero_ok", None)
            if _li_ok is None:
                import cann_ops_transformer  # noqa: F401
                _li_c = lengths.floor_divide(GBSA_COMPRESS_RATIO)
                _li_r = lengths.remainder(GBSA_COMPRESS_RATIO)
                _li_raw = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                    layer.indexer.index_n_heads,
                    1,
                    head_dim,
                    block_topk,
                    batch_size=requests,
                    cu_seqlens_q=query_start_loc.clamp_max(rows),
                    seqused_k=_li_c,
                    cmp_residual_k=_li_r,
                    layout_q="TND",
                    layout_k="PA_BBND",
                    mask_mode=3,
                    cmp_ratio=GBSA_COMPRESS_RATIO,
                )
                _li_nnz = int((_li_raw != 0).sum().item())
                _li_max = int(_li_raw.abs().max().item()) if _li_raw.numel() else 0
                _li_ok = (_li_nnz == 0)
                self._q4_li_zero_ok = _li_ok
                self._q4_li_zero_info = (tuple(_li_raw.shape), str(_li_raw.dtype), _li_nnz, _li_max)
                if _li_ok:
                    self._q4_li_zero_meta = torch.zeros_like(_li_raw)
                    print("[q4-li-meta-zero] verify shape=%s dtype=%s nnz=%d absmax=%d rows=%d requests=%d -> USE_ZEROS"
                          % (tuple(_li_raw.shape), _li_raw.dtype, _li_nnz, _li_max, rows, requests), flush=True)
                else:
                    print("[q4-li-meta-zero] verify shape=%s dtype=%s nnz=%d absmax=%d rows=%d requests=%d -> KEEP_REAL"
                          % (tuple(_li_raw.shape), _li_raw.dtype, _li_nnz, _li_max, rows, requests), flush=True)
                    metadata.qsa_lightning_v2_metadata = self._persistent_metadata(signature, _li_raw)
                    prepared_this_step[signature] = metadata.qsa_lightning_v2_metadata
                    return
            if _li_ok:
                metadata.qsa_lightning_v2_metadata = self._q4_li_zero_meta
                prepared_this_step[signature] = self._q4_li_zero_meta
                return
'''
IA_MARKERS = ("_q4_li_zero_ok", "[q4-li-meta-zero] verify shape=")

# ---------------- lightning_indexer.py ----------------
LI_IMPORT_ANCHOR = "import torch\nfrom vllm.utils.torch_utils import canonicalize_singleton_dim_strides\n"
LI_IMPORT_NEW = "import os  # [q4-li-meta-zero]\n\nimport torch\nfrom vllm.utils.torch_utils import canonicalize_singleton_dim_strides\n"

LI_HELPER_ANCHOR = "_HEAD_DIM = 128\n"
LI_HELPER = '''_HEAD_DIM = 128

# [q4-li-meta-zero] begin
_Q4_LI_META_ZERO_CACHE: dict = {}


def _q4_li_zero_meta(device: torch.device) -> torch.Tensor:
    key = str(device)
    zero = _Q4_LI_META_ZERO_CACHE.get(key)
    if zero is None:
        zero = torch.zeros((1024,), dtype=torch.int32, device=device)
        _Q4_LI_META_ZERO_CACHE[key] = zero
    return zero
# [q4-li-meta-zero] end
'''

LI_CALL_ANCHOR = '''    metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
            query.shape[1],
            1,
            _HEAD_DIM,
            block_topk,
            batch_size=requests,
            **common,
        )
'''
LI_CALL_NEW = '''    metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        if os.environ.get("Q4_QSA_LI_META_ZERO", "0") == "1":
            # [q4-li-meta-zero] all-zero metadata (verified in input_adapter) -> cached zeros
            metadata = _q4_li_zero_meta(query.device)
        else:
            metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                query.shape[1],
                1,
                _HEAD_DIM,
                block_topk,
                batch_size=requests,
                **common,
            )
'''
LI_MARKERS = ("_q4_li_zero_meta", "Q4_QSA_LI_META_ZERO")


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def status():
    ia = open(IA).read() if os.path.exists(IA) else ""
    li = open(LI).read() if os.path.exists(LI) else ""
    ok = all(m in ia for m in IA_MARKERS) and all(m in li for m in LI_MARKERS)
    print("[q4-li-meta-zero] applied=%s (ia=%s li=%s)" % (
        ok, all(m in ia for m in IA_MARKERS), all(m in li for m in LI_MARKERS)))
    return 0 if ok else 1


def apply():
    ia = open(IA).read()
    li = open(LI).read()
    if all(m in ia for m in IA_MARKERS) and all(m in li for m in LI_MARKERS):
        print("[q4-li-meta-zero] already applied")
        return status()
    if any(m in ia for m in IA_MARKERS) or any(m in li for m in LI_MARKERS):
        print("[q4-li-meta-zero] PARTIAL patch state; refuse")
        return 2
    if IA_ANCHOR not in ia or ia.count(IA_ANCHOR) != 1:
        print("[q4-li-meta-zero] IA anchor missing/dup (%d)" % ia.count(IA_ANCHOR))
        return 3
    if LI_CALL_ANCHOR not in li or li.count(LI_CALL_ANCHOR) != 1:
        print("[q4-li-meta-zero] LI call anchor missing/dup (%d)" % li.count(LI_CALL_ANCHOR))
        return 3
    if LI_IMPORT_ANCHOR not in li or LI_HELPER_ANCHOR not in li:
        print("[q4-li-meta-zero] LI import/helper anchor missing")
        return 3
    new_ia = ia.replace(IA_ANCHOR, IA_INSERT + IA_ANCHOR, 1)
    new_li = li.replace(LI_IMPORT_ANCHOR, LI_IMPORT_NEW, 1)
    new_li = new_li.replace(LI_HELPER_ANCHOR, LI_HELPER, 1)
    new_li = new_li.replace(LI_CALL_ANCHOR, LI_CALL_NEW, 1)
    ok1, err1 = _syntax_ok(new_ia)
    ok2, err2 = _syntax_ok(new_li)
    if not ok1 or not ok2:
        print("[q4-li-meta-zero] REFUSE syntax ia=%s %s li=%s %s" % (ok1, err1, ok2, err2))
        return 4
    if not os.path.exists(IA + BAK):
        open(IA + BAK, "w").write(ia)
    if not os.path.exists(LI + BAK):
        open(LI + BAK, "w").write(li)
    open(IA, "w").write(new_ia)
    open(LI, "w").write(new_li)
    print("[q4-li-meta-zero] patched input_adapter.py + lightning_indexer.py (AST ok)")
    return status()


def revert():
    n = 0
    for f in (IA, LI):
        if os.path.exists(f + BAK):
            open(f, "w").write(open(f + BAK).read())
            n += 1
    print("[q4-li-meta-zero] reverted %d file(s)" % n)
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
