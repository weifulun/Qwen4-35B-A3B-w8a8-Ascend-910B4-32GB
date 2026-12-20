#!/usr/bin/env python3
"""P1-GBSA: template+idx9 GBSA metadata for decode FULL graphs (replaces per-step AI_CPU metadata op).

Validated on 108 (read-only direct-call, 2026-12-19 20:5x, scripts/gdnqsa_gbsa_tpl_validate3.py,
gdnqsa_gbsa_idx9_debug.py, gdnqsa_gbsa_kernel_test.py):
  generic_block_sparse_attention_metadata() output is int32[1024] = template(geometry, rows)
  + one varying element idx9, for rows >= 3 (rows==1 also matches; rows==2 special) and
  block_shape [1,4]. Formula (bit-exact vs real op across geometries, rows 3..1024, visible
  patterns incl zeros / prefix-hit / multi-request / clamped large):
    idx9 = num_kv_heads * sum_i max( min(sparse_count_i, max_groups) + (seqused_i % 4 != 0), 1 )
  where adapter's sparse_count_i = min(visible_i // 4, max_groups) and
  visible_i = min(max(pos_i+1, 0), seq_lens[token_to_req_i]).
  sparse_idx values irrelevant; sparse_count values only affect idx9; max_seqlen_kv irrelevant.

This env-gated patch (Q4_QSA_GBSA_META_TPL=1), decode FULL-graph only
(full_graph=True, rows>=3, rows<=256, GBSA_COMPRESS_RATIO==4, Q4_FAST_GBSA_CNT==1):
  - one-time per (geometry, rows): call real metadata op with dummy visible to get template
    tensor (persistent, cached on adapter);
  - every step: launch the existing Triton counts kernel with WRITE_META=True, which also
    writes template[9] = idx9 computed from the live positions/token_to_req/seq_lens;
  - skip the eager AI_CPU metadata op (~190us host), sparse_idx zeros alloc (24KB),
    cu_q build, expand/contiguous and _persistent_metadata copy.
Other cases (rows<=2, rows>256, prefill/non-full_graph, ratio!=4, Q4_FAST_GBSA_CNT!=1) use
the original path unchanged.

Usage: python3 apply_q4_gbsa_meta_tpl.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
IA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
BAK = ".orig_q4gbsatpl"
MARK = "[q4-gbsa-meta-tpl]"

# 1) template branch inserted before the counts computation (after prepared_this_step cache hit)
IA_ANCHOR = "        # [prep-lazy] compute GBSA counts only on a cache miss\n"
IA_INSERT = '''        # [q4-gbsa-meta-tpl] template + idx9 for decode FULL graphs (rows 3..256, ratio 4)
        if (os.environ.get("Q4_QSA_GBSA_META_TPL", "0") == "1"
                and full_graph and rows >= 3 and rows <= 256
                and GBSA_COMPRESS_RATIO == 4
                and os.environ.get("Q4_FAST_GBSA_CNT", "0") == "1"):
            _tpl_cache = getattr(self, "_q4_gbsa_tpl_cache", None)
            if _tpl_cache is None:
                _tpl_cache = {}
                self._q4_gbsa_tpl_cache = _tpl_cache
            _tkey = (int(layer.num_heads), num_kv_heads, int(layer.head_dim), max_groups, rows)
            template = _tpl_cache.get(_tkey)
            if template is None:
                _dv = torch.full((rows,), 4, dtype=torch.int32, device=positions.device)
                _dsc = torch.ones((num_kv_heads, rows), dtype=torch.int32, device=positions.device)
                _dsi = torch.zeros((num_kv_heads, rows, max_groups), dtype=torch.int32, device=positions.device)
                _dcq = self._gbsa_cu_q.get(rows)
                if _dcq is None:
                    _dcq = torch.arange(rows + 1, dtype=torch.int64, device=positions.device)
                    self._gbsa_cu_q[rows] = _dcq
                template = generic_block_sparse_attention_metadata(
                    _dsi,
                    _dsc,
                    int(layer.num_heads),
                    num_kv_heads,
                    int(layer.head_dim),
                    [1, GBSA_COMPRESS_RATIO],
                    max_seqlen_q=1,
                    max_seqlen_kv=int(main.block_table.shape[1] * GBSA_PAGE_SIZE),
                    cu_seqlens_q=_dcq,
                    seqused_kv=_dv,
                    layout_q="TND",
                    layout_kv="PA_BBND",
                    layout_sparse_pattern=4,
                    mask_mode=1,
                    quant_mode=0,
                    softmax_precision=0,
                    residual_block_mode=1,
                    is_consistent_topk=False,
                )
                _tpl_cache[_tkey] = template
                print("[q4-gbsa-meta-tpl] built template shape=%s rows=%d heads=%d kv=%d hd=%d mg=%d"
                      % (tuple(template.shape), rows, int(layer.num_heads), num_kv_heads,
                         int(layer.head_dim), max_groups), flush=True)
            if _q4_gbsa_meta_tpl_kernel is not None:
                _q4_gbsa_meta_tpl_kernel[(1,)](
                    positions,
                    raw.token_to_req[:rows],
                    raw.seq_lens,
                    template,
                    rows,
                    requests,
                    max_groups,
                    num_kv_heads,
                    GBSA_RATIO=GBSA_COMPRESS_RATIO,
                    BLOCK=256,
                )
                main.qsa_gbsa_metadata = template
                prepared_this_step[signature] = template
                return
'''

# 2) add dedicated template idx9 kernel at the end of the file (leaves C15 kernel & anchors intact)
APPENDIX_ANCHOR = "except Exception:  # pragma: no cover\n    _q4_gbsa_counts_kernel = None\n# [gbsa-cnt] end\n"
APPENDIX_ADD = '''
# [q4-gbsa-meta-tpl] begin
try:
    @triton.jit
    def _q4_gbsa_meta_tpl_kernel(
        pos_ptr,
        t2r_ptr,
        seqlens_ptr,
        meta_ptr,
        rows,
        requests,
        max_groups,
        kv_heads,
        GBSA_RATIO: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        mask = offs < rows
        pos = tl.load(pos_ptr + offs, mask=mask, other=0).to(tl.int64)
        t2r = tl.load(t2r_ptr + offs, mask=mask, other=0).to(tl.int64)
        req = tl.where(t2r < 0, t2r + requests, t2r)
        req = tl.maximum(tl.minimum(req, requests - 1), 0)
        seq = tl.load(seqlens_ptr + req, mask=mask, other=0).to(tl.int64)
        vis = tl.minimum(tl.maximum(pos + 1, 0), seq)
        cnt = tl.minimum(vis // GBSA_RATIO, max_groups)
        cnt_meta = cnt + tl.where((vis % GBSA_RATIO) != 0, 1, 0)
        cnt_meta = tl.maximum(cnt_meta, 1)
        total = tl.sum(tl.where(mask, cnt_meta, 0))
        tl.store(meta_ptr + 9, (total * kv_heads).to(tl.int32))
except Exception:  # pragma: no cover
    _q4_gbsa_meta_tpl_kernel = None
# [q4-gbsa-meta-tpl] end
'''
MARKERS = ("_q4_gbsa_tpl_cache", "_q4_gbsa_meta_tpl_kernel", "[q4-gbsa-meta-tpl] built template")


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def status():
    src = open(IA).read() if os.path.exists(IA) else ""
    ok = all(m in src for m in MARKERS)
    print("[q4-gbsa-meta-tpl] applied=%s" % ok)
    return 0 if ok else 1


def apply():
    src = open(IA).read()
    if all(m in src for m in MARKERS):
        print("[q4-gbsa-meta-tpl] already applied")
        return status()
    if any(m in src for m in MARKERS):
        print("[q4-gbsa-meta-tpl] PARTIAL patch state; refuse")
        return 2
    for name, old, n in (("IA_ANCHOR", IA_ANCHOR, 1), ("APPENDIX", APPENDIX_ANCHOR, 1)):
        if src.count(old) != n:
            print("[q4-gbsa-meta-tpl] anchor %s missing/dup (%d)" % (name, src.count(old)))
            return 3
    out = src.replace(IA_ANCHOR, IA_INSERT + IA_ANCHOR, 1)
    out = out.replace(APPENDIX_ANCHOR, APPENDIX_ANCHOR + APPENDIX_ADD, 1)
    ok, err = _syntax_ok(out)
    if not ok:
        print("[q4-gbsa-meta-tpl] REFUSE syntax %s" % err)
        return 4
    if not os.path.exists(IA + BAK):
        open(IA + BAK, "w").write(src)
    open(IA, "w").write(out)
    print("[q4-gbsa-meta-tpl] patched input_adapter.py (AST ok)")
    return status()


def revert():
    if os.path.exists(IA + BAK):
        open(IA, "w").write(open(IA + BAK).read())
        print("[q4-gbsa-meta-tpl] reverted input_adapter.py")
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
