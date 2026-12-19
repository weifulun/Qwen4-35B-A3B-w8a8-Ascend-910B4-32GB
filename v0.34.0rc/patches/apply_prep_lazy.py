#!/usr/bin/env python3
"""C7: make QSA per-layer metadata prep compute tensor inputs only on cache misses.

Why
---
`Qwen4ExpPreparedInputAdapter.prepare_attention_metadata` loops over every QSA
layer and calls `_prepare_lightning` + `_prepare_gbsa`.  Both dedupe generated
metadata via `prepared_this_step[signature]`, but they compute the per-layer
input tensors **before** the cache-hit check:

  _prepare_lightning: lengths.floor_divide(4), lengths.remainder(4),
                      query_start_loc.clamp_max(rows)      (3 NPU ops/call)
  _prepare_gbsa:      token_to_req.to(int64), positions.add(1).clamp_min(0),
                      seq_lens[token_to_req], torch.minimum(...).to(int32),
                      floor_divide, clamp_max               (~8 NPU ops/call)

The v0.34 C3+C4+C5 re-profile (109) shows 9.92 `_prepare_gbsa` calls/step
(5.39ms/step inclusive, 1.64ms exclusive) and 10 `_prepare_lightning` calls
(2.72ms/step inclusive, 0.56ms exclusive), with only ~5 metadata generations
per step (so ~half the calls are cache hits that still pay all these small
op dispatches; `floor_divide` 1.01ms/step, `clamp_max` 0.57ms/step exclusive).

This patch moves the input-tensor computation after the cache-hit early
return, so hits skip the whole chain.  Misses execute exactly the same ops on
the same inputs -> bit-identical metadata.  No env gate; revert with
`--revert`.

Usage: python3 apply_prep_lazy.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
BAK = ".orig_preplazy"
MARK = "[prep-lazy]"

LI_OLD = """        compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
        residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
        common = dict(
            cu_seqlens_q=query_start_loc.clamp_max(rows),
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        head_dim = int(layer.indexer.index_head_dim)
"""

LI_NEW = """        head_dim = int(layer.indexer.index_head_dim)
"""

LI_INSERT_ANCHOR = """        if prepared is not None:
            metadata.qsa_lightning_v2_metadata = prepared
            return
        import cann_ops_transformer  # noqa: F401
"""
LI_INSERT = """        if prepared is not None:
            metadata.qsa_lightning_v2_metadata = prepared
            return
        # [prep-lazy] compute LI metadata inputs only on a cache miss
        compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
        residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
        common = dict(
            cu_seqlens_q=query_start_loc.clamp_max(rows),
            seqused_k=compressed_lengths,
            cmp_residual_k=residual_lengths,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=GBSA_COMPRESS_RATIO,
        )
        import cann_ops_transformer  # noqa: F401
"""

GB_OLD = """        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        positions = raw.logical_positions[:rows]
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        counts = counts.clamp_max(max_groups)
        num_kv_heads = int(layer.num_kv_heads)
"""

GB_NEW = """        positions = raw.logical_positions[:rows]
        max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
        num_kv_heads = int(layer.num_kv_heads)
"""

GB_INSERT_ANCHOR = """        if prepared is not None:
            main.qsa_gbsa_metadata = prepared
            return
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
"""
GB_INSERT = """        if prepared is not None:
            main.qsa_gbsa_metadata = prepared
            return
        # [prep-lazy] compute GBSA counts only on a cache miss
        token_to_req = raw.token_to_req[:rows].to(torch.int64)
        # Match both Python indexing and the Triton preparation kernel: a
        # negative request index addresses from the end, so graph-padding -1
        # rows use the final request rather than request zero.
        visible = torch.minimum(
            positions.add(1).clamp_min(0),
            raw.seq_lens[token_to_req],
        ).to(torch.int32)
        counts = visible.floor_divide(GBSA_COMPRESS_RATIO).clamp_max(max_groups)
        sparse_count = counts.unsqueeze(0).expand(num_kv_heads, -1).contiguous()
"""


def _patched(src):
    return LI_NEW in src and GB_NEW in src and MARK in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[prep-lazy] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[prep-lazy] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[prep-lazy] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    if _patched(src):
        print("[prep-lazy] already applied")
        return status()
    if LI_OLD not in src or GB_OLD not in src:
        print("[prep-lazy] ANCHOR MISSING (li=%s gb=%s)" % (LI_OLD in src, GB_OLD in src))
        return 3
    out = src.replace(LI_OLD, LI_NEW, 1).replace(GB_OLD, GB_NEW, 1)
    if LI_INSERT_ANCHOR not in out or GB_INSERT_ANCHOR not in out:
        print("[prep-lazy] INSERT ANCHOR MISSING (li=%s gb=%s)" % (
            LI_INSERT_ANCHOR in out, GB_INSERT_ANCHOR in out))
        return 3
    out = out.replace(LI_INSERT_ANCHOR, LI_INSERT, 1).replace(GB_INSERT_ANCHOR, GB_INSERT, 1)
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[prep-lazy] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[prep-lazy] input_adapter.py: lazy per-layer metadata inputs (AST ok)")
    return status()


def revert():
    """Restore from .orig_preplazy (only this script modifies input_adapter.py)."""
    if not os.path.exists(FILE + BAK):
        return 0
    open(FILE, "w").write(open(FILE + BAK).read())
    return 1


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[prep-lazy] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
