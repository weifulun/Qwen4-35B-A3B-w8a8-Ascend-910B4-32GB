#!/usr/bin/env python3
"""QSA draft rows=1 GBSA metadata LUT (env Q4_QSA_GBSA_META_LUT=1).

Problem: in capacity state the draft (MTP) decode graph builds a GBSA metadata tensor per
forward with the AI_CPU op `generic_block_sparse_attention_metadata` (rows=1):
trace 4 calls/step x 53.6us (0.216ms/step); microbench real in-graph 38.0us/call (0.152ms/step).

Finding (109 read-only validation, 2026-12-19): for rows=1 the 1024-int32 metadata is a pure
function of (sparse_block_count, seqused_kv % 4) for fixed geometry (nh=2, kv=1, hd=256,
block_shape=[1,4], mg=512):
  - template+idx9 (used for rows>=3) does NOT hold for rows=1 (11..65 fields vary, a per-group
    schedule array); validated with actual geometry.
  - But a 2052x1024 LUT (idx = clamp(sc,0,512)*4 + (vis & 3)) reproduces the real op
    bit-exact: 80/80 random (sc, vis) incl clamped vis up to 1<<20, random sparse_idx,
    max_seqlen_kv 2176 vs 174848; GBSA output bit-equal (eager and graph-captured).
  - Build: 2052 real-op calls with reused buffers ~1.0s once per worker at model_state init
    (outside graph capture). Per-forward: 1 Triton copy kernel (1024 int32 from LUT row into a
    persistent metadata buffer), captured in the draft graph, ~1.1us device/call.

Patch (idempotent, env gated):
  1. vllm_ascend/ops/gbsa.py: import os; hook at top of generic_block_sparse_attention_metadata
     (tries rows=1 LUT, returns None otherwise); appendix with copy kernel + LUT cache +
     prebuild helper + eligibility gate. Other rows/shapes/ops unchanged.
  2. vllm_ascend/models/qwen4_exp/model_state.py: prebuild LUT right after the input adapter is
     created (outside graph capture) when env is set.
  3. start.sh: apply hook line + export Q4_QSA_GBSA_META_LUT=1.
P1b does NOT touch ops/gbsa.py or model_state.py; apply_ngram_fast is idempotent (already
applied -> no restore), so the hook survives reboot; the start.sh hook re-applies if needed.

Usage: python3 apply_q4_gbsa_meta_lut.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
GBSA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "gbsa.py")
MSTATE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "model_state.py")
DEP = os.environ.get("Q4_DEPLOY_DIR", "/workspace/deploy")
if not os.path.isdir(DEP):
    DEP = "/data/qwen4-034-deploy"
START = os.path.join(DEP, "start.sh")
BAK = ".orig_q4gbsalut"
MARK = "[q4-gbsa-meta-lut]"

GBSA_IMPORT_OLD = "from enum import IntEnum\n\nimport torch\n"
GBSA_IMPORT_NEW = "import os\n\nfrom enum import IntEnum\n\nimport torch\n"

GBSA_WRAPPER_OLD = '''    """Build the per-invocation metadata required by GBSA."""
    return _gbsa_metadata_op()(
'''
GBSA_WRAPPER_NEW = '''    """Build the per-invocation metadata required by GBSA."""
    # [q4-gbsa-meta-lut] rows=1 LUT path (env Q4_QSA_GBSA_META_LUT=1)
    if os.environ.get("Q4_QSA_GBSA_META_LUT", "0") == "1":
        _lut_out = _q4_rows1_meta_lut_try(
            sparse_block_idx,
            sparse_block_count,
            num_heads_q=num_heads_q,
            num_heads_kv=num_heads_kv,
            head_dim=head_dim,
            block_shape=block_shape,
            cu_seqlens_q=cu_seqlens_q,
            seqused_kv=seqused_kv,
            max_seqlen_q=max_seqlen_q,
            layout_q=layout_q,
            layout_kv=layout_kv,
            layout_sparse_pattern=layout_sparse_pattern,
            mask_mode=int(mask_mode),
            quant_mode=int(quant_mode),
            softmax_precision=int(softmax_precision),
            residual_block_mode=int(residual_block_mode),
            is_consistent_topk=bool(is_consistent_topk),
        )
        if _lut_out is not None:
            return _lut_out
    return _gbsa_metadata_op()(
'''

GBSA_APP_OLD = '''__all__ = [
    "GBSAMaskMode",
    "GBSAQuantMode",
    "generic_block_sparse_attention",
    "generic_block_sparse_attention_metadata",
]
'''
GBSA_APP_NEW = GBSA_APP_OLD + '''
# [q4-gbsa-meta-lut] begin
# rows=1 GBSA metadata is a pure function of (sparse_block_count, seqused_kv % 4) for the
# fixed Qwen4 geometry (verified bit-exact vs the real CANN op; see module docstring).
_META_LUT_ROWS = 2052
_META_LUT_TOTAL = 1024
_META_LUT_SC_MAX = 512
_META_LUT_CACHE = {}
_META_LUT_MISS_WARNED = False

try:
    from vllm.triton_utils import tl as _lut_tl, triton as _lut_triton

    @_lut_triton.jit
    def _q4_gbsa_meta_lut_copy_kernel(
        sc_ptr,
        vis_ptr,
        lut_ptr,
        meta_ptr,
        LUT_ROWS: _lut_tl.constexpr,
        BLOCK: _lut_tl.constexpr,
        SC_MAX: _lut_tl.constexpr,
    ):
        sc = _lut_tl.load(sc_ptr).to(_lut_tl.int32)
        vis = _lut_tl.load(vis_ptr).to(_lut_tl.int32)
        sc = _lut_tl.maximum(_lut_tl.minimum(sc, SC_MAX), 0)
        idx = sc * 4 + (vis & 3)
        idx = _lut_tl.minimum(_lut_tl.maximum(idx, 0), LUT_ROWS - 1)
        offs = _lut_tl.arange(0, BLOCK)
        vals = _lut_tl.load(lut_ptr + idx.to(_lut_tl.int64) * BLOCK + offs, mask=offs < BLOCK, other=0)
        _lut_tl.store(meta_ptr + offs, vals, mask=offs < BLOCK)
except Exception:  # pragma: no cover
    _q4_gbsa_meta_lut_copy_kernel = None


def _q4_rows1_meta_lut_build(num_heads_q, num_heads_kv, head_dim, max_groups, block_shape, device):
    import time as _time

    op = _gbsa_metadata_op()
    si = torch.zeros((num_heads_kv, 1, max_groups), dtype=torch.int32, device=device)
    sc = torch.zeros((num_heads_kv, 1), dtype=torch.int32, device=device)
    vis = torch.zeros(1, dtype=torch.int32, device=device)
    cq = torch.tensor([0, 1], dtype=torch.int64, device=device)
    lut = torch.empty((_META_LUT_ROWS, _META_LUT_TOTAL), dtype=torch.int32, device=device)
    t0 = _time.time()
    for idx in range(_META_LUT_ROWS):
        s = idx // 4
        r = idx % 4
        sc.fill_(s)
        vis.fill_(s * 4 + r)
        m = op(
            si,
            sc,
            num_heads_q,
            num_heads_kv,
            head_dim,
            list(block_shape),
            cu_seqlens_q=cq,
            seqused_kv=vis,
            layout_q="TND",
            layout_kv="PA_BBND",
            layout_sparse_pattern=4,
            mask_mode=1,
            quant_mode=0,
            softmax_precision=0,
            residual_block_mode=1,
            is_consistent_topk=False,
            max_seqlen_q=1,
            max_seqlen_kv=2176,
        )
        lut[idx].copy_(m)
    torch.npu.synchronize()
    return lut, _time.time() - t0


def _q4_rows1_meta_lut_ensure(num_heads_q, num_heads_kv, head_dim, max_groups, block_shape, device):
    if _q4_gbsa_meta_lut_copy_kernel is None:
        return None
    key = (
        int(num_heads_q),
        int(num_heads_kv),
        int(head_dim),
        int(max_groups),
        tuple(int(x) for x in block_shape),
        str(device),
    )
    cached = _META_LUT_CACHE.get(key)
    if cached is None:
        lut, dt = _q4_rows1_meta_lut_build(
            int(num_heads_q), int(num_heads_kv), int(head_dim), int(max_groups), block_shape, device
        )
        meta = torch.empty(_META_LUT_TOTAL, dtype=torch.int32, device=device)
        cached = (lut, meta)
        _META_LUT_CACHE[key] = cached
        print(
            "[q4-gbsa-meta-lut] built rows=1 LUT %dx%d heads=%d kv=%d hd=%d mg=%d in %.2fs"
            % (_META_LUT_ROWS, _META_LUT_TOTAL, key[0], key[1], key[2], key[3], dt),
            flush=True,
        )
    return cached


def prebuild_rows1_meta_lut_for_layers(model):
    """Warm the rows=1 metadata LUT outside graph capture (env gated caller)."""
    seen = set()
    for module in model.modules():
        if module.__class__.__name__ != "AscendQwen4ExpQSAAttention":
            continue
        try:
            nh = int(module.num_heads)
            kv = int(module.num_kv_heads)
            hd = int(module.head_dim)
            mg = int(module.indexer.token_topk // module.indexer.compress_ratio)
            device = module.q_norm.weight.device
            if (nh, kv, hd, mg) in seen:
                continue
            seen.add((nh, kv, hd, mg))
            _q4_rows1_meta_lut_ensure(nh, kv, hd, mg, [1, 4], device)
        except Exception as exc:  # pragma: no cover
            print("[q4-gbsa-meta-lut] prebuild layer skipped: %r" % (exc,), flush=True)


def _q4_rows1_meta_lut_try(
    sparse_block_idx,
    sparse_block_count,
    *,
    num_heads_q,
    num_heads_kv,
    head_dim,
    block_shape,
    cu_seqlens_q,
    seqused_kv,
    max_seqlen_q,
    layout_q,
    layout_kv,
    layout_sparse_pattern,
    mask_mode,
    quant_mode,
    softmax_precision,
    residual_block_mode,
    is_consistent_topk,
):
    # Strict contract gate: anything outside falls back to the real CANN op unchanged.
    if int(num_heads_kv) != 1 or int(head_dim) != 256:
        return None
    if list(block_shape) != [1, 4] or int(layout_sparse_pattern) != 4:
        return None
    if int(mask_mode) != 1 or int(quant_mode) != 0 or int(softmax_precision) != 0:
        return None
    if int(residual_block_mode) != 1 or is_consistent_topk:
        return None
    if layout_q != "TND" or layout_kv != "PA_BBND" or int(max_seqlen_q) != 1:
        return None
    if seqused_kv is None or cu_seqlens_q is None:
        return None
    if tuple(sparse_block_idx.shape) != (1, 1, 512) or tuple(sparse_block_count.shape) != (1, 1):
        return None
    if tuple(seqused_kv.shape) != (1,) or tuple(cu_seqlens_q.shape) != (2,):
        return None
    if sparse_block_idx.dtype != torch.int32 or sparse_block_count.dtype != torch.int32:
        return None
    if seqused_kv.dtype != torch.int32 or sparse_block_idx.device.type != "npu":
        return None
    # Only use a LUT that was prebuilt outside graph capture (never build here).
    key = (int(num_heads_q), 1, 256, 512, (1, 4), str(sparse_block_idx.device))
    cached = _META_LUT_CACHE.get(key)
    if cached is None:
        global _META_LUT_MISS_WARNED
        if not _META_LUT_MISS_WARNED:
            _META_LUT_MISS_WARNED = True
            print("[q4-gbsa-meta-lut] rows=1 eligible but LUT missing -> fallback real op", flush=True)
        return None
    lut, meta = cached
    _q4_gbsa_meta_lut_copy_kernel[(1,)](
        sparse_block_count,
        seqused_kv,
        lut,
        meta,
        LUT_ROWS=_META_LUT_ROWS,
        BLOCK=_META_LUT_TOTAL,
        SC_MAX=_META_LUT_SC_MAX,
        num_warps=1,
    )
    return meta
# [q4-gbsa-meta-lut] end
'''

MSTATE_OLD = "        self.qsa_prepared_input_adapter = Qwen4ExpPreparedInputAdapter(model)\n"
MSTATE_NEW = MSTATE_OLD + '''        # [q4-gbsa-meta-lut] prebuild rows=1 GBSA metadata LUT before graph capture
        if os.environ.get("Q4_QSA_GBSA_META_LUT", "0") == "1":
            try:
                from vllm_ascend.ops.gbsa import prebuild_rows1_meta_lut_for_layers

                prebuild_rows1_meta_lut_for_layers(model)
            except Exception as _q4_lut_exc:  # pragma: no cover
                print("[q4-gbsa-meta-lut] prebuild failed: %r" % (_q4_lut_exc,), flush=True)
'''

START_HOOK_OLD = 'python3 /workspace/deploy/apply_q4_gbsa_meta_tpl.py --apply 2>/dev/null || echo "[gbsa-meta-tpl] skipped"\n'
START_HOOK_NEW = START_HOOK_OLD + 'python3 /workspace/deploy/apply_q4_gbsa_meta_lut.py --apply 2>/dev/null || echo "[gbsa-meta-lut] skipped"\n'
START_EXPORT_OLD = "export Q4_QSA_LI_META_ZERO=1\n"
START_EXPORT_NEW = START_EXPORT_OLD + "export Q4_QSA_GBSA_META_LUT=1\n"

MARKERS = ("_q4_rows1_meta_lut_try", "_q4_gbsa_meta_lut_copy_kernel", "[q4-gbsa-meta-lut] built rows=1 LUT")


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, "%s (line %s)" % (e.msg, e.lineno)


def status():
    ok = True
    for path, mlist in ((GBSA, MARKERS), (MSTATE, ("[q4-gbsa-meta-lut] prebuild rows=1 GBSA metadata LUT",))):
        src = open(path).read() if os.path.exists(path) else ""
        good = all(m in src for m in mlist)
        print("[q4-gbsa-meta-lut] %s applied=%s" % (os.path.basename(path), good))
        ok = ok and good
    s = open(START).read() if os.path.exists(START) else ""
    hook = "apply_q4_gbsa_meta_lut.py --apply" in s
    env = "export Q4_QSA_GBSA_META_LUT=1" in s
    print("[q4-gbsa-meta-lut] start.sh hook=%s env=%s" % (hook, env))
    ok = ok and hook and env
    print("[q4-gbsa-meta-lut] applied=%s" % ok)
    return 0 if ok else 1


def _apply_start():
    s = open(START).read()
    if "apply_q4_gbsa_meta_lut.py --apply" not in s:
        if s.count(START_HOOK_OLD) != 1:
            print("[q4-gbsa-meta-lut] start.sh hook anchor missing/dup (%d)" % s.count(START_HOOK_OLD))
            return False
        s = s.replace(START_HOOK_OLD, START_HOOK_NEW, 1)
    if "export Q4_QSA_GBSA_META_LUT=1" not in s:
        if s.count(START_EXPORT_OLD) != 1:
            print("[q4-gbsa-meta-lut] start.sh export anchor missing/dup (%d)" % s.count(START_EXPORT_OLD))
            return False
        s = s.replace(START_EXPORT_OLD, START_EXPORT_NEW, 1)
    open(START, "w").write(s)
    return True


def apply():
    gsrc = open(GBSA).read()
    msrc = open(MSTATE).read()
    if all(m in gsrc for m in MARKERS) and "[q4-gbsa-meta-lut] prebuild rows=1 GBSA metadata LUT" in msrc:
        if not _apply_start():
            return 5
        print("[q4-gbsa-meta-lut] already applied")
        return status()
    for name, src, old in (("GBSA_IMPORT", gsrc, GBSA_IMPORT_OLD), ("GBSA_WRAPPER", gsrc, GBSA_WRAPPER_OLD),
                           ("GBSA_APPENDIX", gsrc, GBSA_APP_OLD), ("MSTATE", msrc, MSTATE_OLD)):
        if src.count(old) != 1:
            print("[q4-gbsa-meta-lut] anchor %s missing/dup (%d)" % (name, src.count(old)))
            return 3
    s0 = open(START).read()
    if "apply_q4_gbsa_meta_lut.py --apply" not in s0 and s0.count(START_HOOK_OLD) != 1:
        print("[q4-gbsa-meta-lut] start.sh hook anchor missing/dup (%d)" % s0.count(START_HOOK_OLD))
        return 5
    if "export Q4_QSA_GBSA_META_LUT=1" not in s0 and s0.count(START_EXPORT_OLD) != 1:
        print("[q4-gbsa-meta-lut] start.sh export anchor missing/dup (%d)" % s0.count(START_EXPORT_OLD))
        return 5
    gout = gsrc.replace(GBSA_IMPORT_OLD, GBSA_IMPORT_NEW, 1)
    gout = gout.replace(GBSA_WRAPPER_OLD, GBSA_WRAPPER_NEW, 1)
    gout = gout.replace(GBSA_APP_OLD, GBSA_APP_NEW, 1)
    mout = msrc.replace(MSTATE_OLD, MSTATE_NEW, 1)
    for name, out in (("gbsa.py", gout), ("model_state.py", mout)):
        ok, err = _syntax_ok(out)
        if not ok:
            print("[q4-gbsa-meta-lut] REFUSE syntax %s: %s" % (name, err))
            return 4
    if not os.path.exists(GBSA + BAK):
        open(GBSA + BAK, "w").write(gsrc)
    if not os.path.exists(MSTATE + BAK):
        open(MSTATE + BAK, "w").write(msrc)
    open(GBSA, "w").write(gout)
    open(MSTATE, "w").write(mout)
    if not _apply_start():
        return 5
    print("[q4-gbsa-meta-lut] patched gbsa.py + model_state.py + start.sh (AST ok)")
    return status()


def revert():
    for path in (GBSA, MSTATE):
        bak = path + BAK
        if os.path.exists(bak):
            open(path, "w").write(open(bak).read())
            print("[q4-gbsa-meta-lut] reverted %s" % os.path.basename(path))
    s = open(START).read()
    s = s.replace('python3 /workspace/deploy/apply_q4_gbsa_meta_lut.py --apply 2>/dev/null || echo "[gbsa-meta-lut] skipped"\n', "")
    s = s.replace("export Q4_QSA_GBSA_META_LUT=1\n", "")
    open(START, "w").write(s)
    print("[q4-gbsa-meta-lut] cleaned start.sh hook/env")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
