#!/usr/bin/env python3
"""QSA target rows>=3 GBSA metadata template idx9 kernel fast path (env-gated by existing
Q4_QSA_GBSA_META_TPL=1; no new env switch / no start.sh change).

Evidence (108 read-only microbench, tpl_kernel_mb.py):
  - current `_q4_gbsa_meta_tpl_kernel` (int64, BLOCK=256, grid=(1,)): graph 63.3us/call,
    trace 63.4us/step, AIV scalar_time 61.8us (98% scalar-bound);
  - int32 domain + BLOCK=16 (rows=6) + shift/and: graph 1.9us/call (33x) -> saves ~61us/step.
  - rows 3..256 keep exactness: int32 domain is exact (positions <= 1M, counts <= 512,
    total <= 256*513 = 131328, *kv_heads <= 262656). BLOCK = max(16, next_pow2(rows)).
  - bit-exact vs original kernel formula (idx9) for rows=3..256 shapes.

Usage: python3 apply_q4_gbsa_meta_tpl_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
IA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
BAK = ".orig_q4gbsatplfast"
MARK = "[q4-gbsa-meta-tpl-fast]"

LAUNCH_OLD = '''            if _q4_gbsa_meta_tpl_kernel is not None:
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
'''
LAUNCH_NEW = '''            if _q4_gbsa_meta_tpl_kernel is not None:
                # [q4-gbsa-meta-tpl-fast] minimal BLOCK (rows 3..256 -> 16..256)
                _q4_tpl_block = max(16, 1 << (int(rows) - 1).bit_length())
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
                    BLOCK=_q4_tpl_block,
                )
'''

KERNEL_OLD = '''    def _q4_gbsa_meta_tpl_kernel(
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
'''
KERNEL_NEW = '''    def _q4_gbsa_meta_tpl_kernel(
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
        # [q4-gbsa-meta-tpl-fast] int32 domain exact for rows<=256, groups<=512,
        # positions <= max_model_len (1M); total*kv_heads <= 262656.
        pos = tl.load(pos_ptr + offs, mask=mask, other=0).to(tl.int32)
        t2r = tl.load(t2r_ptr + offs, mask=mask, other=0).to(tl.int32)
        req = tl.where(t2r < 0, t2r + requests, t2r)
        req = tl.maximum(tl.minimum(req, requests - 1), 0)
        seq = tl.load(seqlens_ptr + req, mask=mask, other=0).to(tl.int32)
        vis = tl.minimum(tl.maximum(pos + 1, 0), seq)
        cnt = tl.minimum(vis // GBSA_RATIO, max_groups)
        cnt_meta = cnt + ((vis % GBSA_RATIO) != 0).to(tl.int32)
        cnt_meta = tl.maximum(cnt_meta, 1)
        total = tl.sum(tl.where(mask, cnt_meta, 0))
        tl.store(meta_ptr + 9, total * kv_heads)
'''


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, "%s (line %s)" % (e.msg, e.lineno)


def status():
    src = open(IA).read() if os.path.exists(IA) else ""
    ok = (MARK in src) and ("BLOCK=_q4_tpl_block" in src)
    # preserve gdnqsa GBSA v2 markers
    v2 = all(m in src for m in ("_q4_gbsa_tpl_cache", "_q4_gbsa_meta_tpl_kernel", "[q4-gbsa-meta-tpl] built template"))
    print("[q4-gbsa-meta-tpl-fast] applied=%s gbsa_v2_markers=%s" % (ok, v2))
    return 0 if (ok and v2) else 1


def apply():
    src = open(IA).read()
    if (MARK in src) and ("BLOCK=_q4_tpl_block" in src):
        print("[q4-gbsa-meta-tpl-fast] already applied")
        return status()
    if MARK in src or "BLOCK=_q4_tpl_block" in src:
        print("[q4-gbsa-meta-tpl-fast] PARTIAL state; refuse")
        return 2
    for name, old in (("LAUNCH", LAUNCH_OLD), ("KERNEL", KERNEL_OLD)):
        if src.count(old) != 1:
            print("[q4-gbsa-meta-tpl-fast] anchor %s missing/dup (%d)" % (name, src.count(old)))
            return 3
    out = src.replace(LAUNCH_OLD, LAUNCH_NEW, 1).replace(KERNEL_OLD, KERNEL_NEW, 1)
    ok, err = _syntax_ok(out)
    if not ok:
        print("[q4-gbsa-meta-tpl-fast] REFUSE syntax %s" % err)
        return 4
    if not os.path.exists(IA + BAK):
        open(IA + BAK, "w").write(src)
    open(IA, "w").write(out)
    print("[q4-gbsa-meta-tpl-fast] patched input_adapter.py (AST ok)")
    return status()


def revert():
    if os.path.exists(IA + BAK):
        open(IA, "w").write(open(IA + BAK).read())
        print("[q4-gbsa-meta-tpl-fast] reverted input_adapter.py")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
