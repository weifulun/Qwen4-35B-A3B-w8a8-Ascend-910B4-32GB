#!/usr/bin/env python3
"""QSA DVA decode dense-attention replacement for GBSA (env Q4_QSA_DVA_DENSE_ATTN=1).

Round2 (aim 230 tok/s): in the capacity DVA path `_run_dva_decode_span` compacts selected QSA KV
blocks into scratch pages (`kv_gather_decode`) with identity sparse_block_idx (block_shape [1,4],
residual_block_mode=1) and visible_lens = validCnt*4 + tailRem (<= 2051). The CANN
`generic_block_sparse_attention` call that follows is therefore plain dense softmax attention over
the row's scratch prefix (rows independent, kv_heads=1, q_heads=2, head_dim=256, scale=1/16).
Trace: GBSA 0.506 ms/step (target 10x31.4us, draft 4x40.1us, draft-prefill 1x30.3us). A two-kernel
Triton split-KV implementation (part + combine) runs ~17.7us (rows6 sc128), ~10.4us (rows1 sc128),
~9.6us (rows6 sc32) and writes the caller's output in place (also removing `output.copy_(result)`).

Patch (idempotent, env gated, fallback preserved):
  1. NEW vllm_ascend/ops/triton/qwen4_exp/dva_dense_attn.py (P1b-safe new file; Triton kernels +
     persistent per-rows part/ml scratch cache).
  2. /opt/qsa_dva/qsa_dva_plugin.py: `_run_dva_decode_span`, after kv_gather_decode / s_idx
     expansion and before `cu_q = scratch.cu_q[: T + 1]`: when env Q4_QSA_DVA_DENSE_ATTN=1 and the
     contract holds (q [T,2,256] bf16, kv_heads=1, sppr=17, page_size=128, T<=max_rows,
     visible_lens int32), run the dense kernel and return output[:T] directly; else original GBSA.
  3. start.sh: apply hook line after the GBSA LUT hook + export Q4_QSA_DVA_DENSE_ATTN=1.

Numerics (108 validation vs CANN GBSA, 50+ cases rows 6/1/12/24, sc 0..512, tails 0..3, mixed
per-row): exact at sc 0/1, maxdiff <= 0.002 (~1-2 bf16 ulp) for sc >= 16; graph replay == eager.
Non-bit-exact -> full gates required (GSM50, needle 131K, safety, conc16, AL8, bench/acc8).
Revert: python3 apply_q4_dva_dense_attn.py --revert  (restores plugin backup, removes module,
cleans start.sh hook/env); then clear torch_compile_cache + docker restart.
Usage: python3 apply_q4_dva_dense_attn.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
MODULE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "triton", "qwen4_exp", "dva_dense_attn.py")
PLUGIN = os.environ.get("Q4_DVA_PLUGIN", "/opt/qsa_dva/qsa_dva_plugin.py")
DEP = os.environ.get("Q4_DEPLOY_DIR", "/workspace/deploy")
if not os.path.isdir(DEP):
    DEP = "/data/qwen4-034-deploy"
START = os.path.join(DEP, "start.sh")
BAK = ".orig_q4dvadenseattn"
MARK = "[q4-dva-dense-attn]"
MODULE_MARK = "[q4-dva-dense-attn]"

MODULE_SRC = '# [q4-dva-dense-attn] DVA decode dense attention (env Q4_QSA_DVA_DENSE_ATTN=1, default off).\n#\n# In the capacity DVA path, `_run_dva_decode_span` runs `kv_gather_decode` first: it compacts the\n# selected QSA KV blocks (4 tokens each) for every query row into the row\'s scratch pages and writes\n# identity sparse_block_idx (0..validCnt-1, block_shape [1,4], residual_block_mode=1) plus\n# visible_lens = validCnt*4 + tailRem (<= 512*4+3 = 2051). The subsequent CANN\n# `generic_block_sparse_attention` call therefore computes, per query row, plain softmax attention\n# over the first `visible_lens[row]` contiguous scratch tokens (kv_heads=1, q_heads=2, head_dim=256,\n# softmax_scale=1/16); rows are independent (cu_seqlens_q = arange(T+1), max_seqlen_q=1, mask_mode=1).\n# This module implements that exact dense-prefix attention with two Triton kernels (split-KV part +\n# combine), writing directly into the caller\'s output buffer so the plugin\'s `output.copy_(result)`\n# is also avoided. It is not bit-identical to the CANN GBSA kernel (bf16 round-trip: ~1-2 ulp).\nimport torch\n\nfrom vllm.triton_utils import tl, triton\n\n_H = 2\n_D = 256\n_BN = 64\n_NG = 12\n_MAXCH = 34  # ceil(17 * 128 / 64)\n\n_PARTS = {}\n\n\n@triton.jit\ndef _q4_dva_dense_part_kernel(\n    q_ptr, k_ptr, v_ptr, n_ptr, part_ptr, ml_ptr,\n    stride_qt, stride_qh, stride_qd,\n    stride_kt, stride_ktk, stride_ktd,\n    stride_vt, stride_vtk, stride_vtd,\n    H: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr,\n    MAXCH: tl.constexpr, NG: tl.constexpr, SCALE: tl.constexpr,\n):\n    row = tl.program_id(0)\n    head = tl.program_id(1)\n    g = tl.program_id(2)\n    n = tl.load(n_ptr + row).to(tl.int32)\n    nch = (n + BN - 1) // BN\n    dims = tl.arange(0, BD)\n    offs = tl.arange(0, BN)\n    kbase = k_ptr + row * stride_kt\n    vbase = v_ptr + row * stride_vt\n    for c in tl.range(g, nch, NG):\n        idx = c * BN + offs\n        mask = idx < n\n        base = (row * H + head) * MAXCH + c\n        q = tl.load(q_ptr + row * stride_qt + head * stride_qh + dims * stride_qd,\n                    mask=dims < D, other=0.0).to(tl.float32)\n        kc = tl.load(kbase + idx[:, None] * stride_ktk + dims[None, :] * stride_ktd,\n                     mask=mask[:, None] & (dims[None, :] < D), other=0.0).to(tl.float32)\n        s = tl.where(mask, tl.sum(kc * q[None, :], axis=1) * SCALE, -float("inf"))\n        m = tl.max(s, axis=0)\n        p = tl.exp(s - m)\n        l = tl.sum(p, axis=0)\n        vc = tl.load(vbase + idx[:, None] * stride_vtk + dims[None, :] * stride_vtd,\n                     mask=mask[:, None] & (dims[None, :] < D), other=0.0).to(tl.float32)\n        # Match the CANN cube kernel\'s bf16 P -> fp32 PV accumulation (bit-exact at small n, 1-2 ulp else).\n        pc = p.to(tl.bfloat16).to(tl.float32)\n        acc = tl.sum(pc[:, None] * vc, axis=0)\n        tl.store(part_ptr + base * BD + dims, acc, mask=dims < D)\n        tl.store(ml_ptr + base * 2 + 0, m)\n        tl.store(ml_ptr + base * 2 + 1, l)\n\n\n@triton.jit\ndef _q4_dva_dense_comb_kernel(\n    part_ptr, ml_ptr, out_ptr, n_ptr,\n    stride_ot, stride_oh, stride_od,\n    H: tl.constexpr, D: tl.constexpr, BN: tl.constexpr, BD: tl.constexpr, MAXCH: tl.constexpr,\n):\n    row = tl.program_id(0)\n    head = tl.program_id(1)\n    n = tl.load(n_ptr + row).to(tl.int32)\n    nch = (n + BN - 1) // BN\n    dims = tl.arange(0, BD)\n    acc = tl.zeros((BD,), tl.float32)\n    mm = -float("inf")\n    ll = 0.0\n    for c in tl.range(0, nch):\n        base = (row * H + head) * MAXCH + c\n        mc = tl.load(ml_ptr + base * 2 + 0)\n        lc = tl.load(ml_ptr + base * 2 + 1)\n        use = tl.where(lc > 0.0, mc, -float("inf"))\n        mn = tl.maximum(mm, use)\n        alpha = tl.exp(mm - mn)\n        beta = tl.exp(use - mn)\n        pv = tl.load(part_ptr + base * BD + dims, mask=dims < D, other=0.0)\n        acc = acc * alpha + pv * beta\n        ll = ll * alpha + lc * beta\n        mm = mn\n    o = tl.where(ll > 0.0, acc / ll, 0.0)\n    tl.store(out_ptr + row * stride_ot + head * stride_oh + dims * stride_od,\n             o.to(tl.bfloat16), mask=dims < D)\n\n\ndef _q4_dva_dense_scratch(rows: int, device):\n    key = (rows, device)\n    buf = _PARTS.get(key)\n    if buf is None:\n        part = torch.empty((rows, _H, _MAXCH, _D), dtype=torch.float32, device=device)\n        ml = torch.empty((rows, _H, _MAXCH, 2), dtype=torch.float32, device=device)\n        buf = (part, ml)\n        _PARTS[key] = buf\n    return buf\n\n\ndef dva_dense_attention(query, sc_k, sc_v, sc_vis, output, sppr: int = 17, page_size: int = 128):\n    """DVA decode dense-prefix attention (replaces GBSA scratch call; writes output in place)."""\n    rows = int(query.shape[0])\n    tok_per_row = int(sppr) * int(page_size)\n    k2 = sc_k.view(rows, tok_per_row, _D)\n    v2 = sc_v.view(rows, tok_per_row, _D)\n    part, ml = _q4_dva_dense_scratch(rows, query.device)\n    _q4_dva_dense_part_kernel[(rows, _H, _NG)](\n        query, k2, v2, sc_vis, part, ml,\n        query.stride(0), query.stride(1), query.stride(2),\n        k2.stride(0), k2.stride(1), k2.stride(2),\n        v2.stride(0), v2.stride(1), v2.stride(2),\n        H=_H, D=_D, BN=_BN, BD=_D, MAXCH=_MAXCH, NG=_NG, SCALE=_D ** -0.5,\n        num_warps=4,\n    )\n    _q4_dva_dense_comb_kernel[(rows, _H)](\n        part, ml, output, sc_vis,\n        output.stride(0), output.stride(1), output.stride(2),\n        H=_H, D=_D, BN=_BN, BD=_D, MAXCH=_MAXCH, num_warps=1,\n    )\n    return output\n'

PLUGIN_OLD = """            else:
                s_idx = sc_sidx
                s_cnt = sc_scnt
            cu_q = scratch.cu_q[: T + 1]
"""

PLUGIN_NEW = """            else:
                s_idx = sc_sidx
                s_cnt = sc_scnt
            # [q4-dva-dense-attn] DVA decode dense attention path (env Q4_QSA_DVA_DENSE_ATTN=1)
            if os.environ.get("Q4_QSA_DVA_DENSE_ATTN", "0") == "1":
                _use_dense = False
                try:
                    from vllm_ascend.ops.triton.qwen4_exp.dva_dense_attn import dva_dense_attention
                    _use_dense = (
                        int(query.shape[1]) == 2
                        and int(query.shape[-1]) == 256
                        and int(info.num_kv_heads) == 1
                        and int(scratch.sppr) == 17
                        and int(scratch.page_size) == 128
                        and int(scratch.max_rows) >= T
                        and query.dtype == torch.bfloat16
                        and sc_vis.dtype == torch.int32
                        and sc_k.is_contiguous()
                        and sc_v.is_contiguous()
                    )
                except Exception:
                    _use_dense = False
                if _use_dense:
                    _seen = globals().setdefault("_Q4_DENSE_ATTN_SEEN", set())
                    if T not in _seen:
                        _seen.add(T)
                        print("[q4-dva-dense-attn] dense path engaged rows=%d" % T)
                    dva_dense_attention(query, sc_k, sc_v, sc_vis, output, int(scratch.sppr), int(scratch.page_size))
                    return output
            cu_q = scratch.cu_q[: T + 1]
"""

START_HOOK_OLD = 'apply_q4_gbsa_meta_lut.py --apply 2>/dev/null || echo "[gbsa-meta-lut] skipped"\n'
START_HOOK_NEW = START_HOOK_OLD + 'python3 /workspace/deploy/apply_q4_dva_dense_attn.py --apply 2>/dev/null || echo "[q4-dva-dense-attn] skipped"\n'
START_EXPORT_OLD = "export Q4_QSA_GBSA_META_LUT=1\n"
START_EXPORT_NEW = START_EXPORT_OLD + "export Q4_QSA_DVA_DENSE_ATTN=1\n"
HOOK_LINE = 'python3 /workspace/deploy/apply_q4_dva_dense_attn.py --apply 2>/dev/null || echo "[q4-dva-dense-attn] skipped"\n'
EXPORT_LINE = "export Q4_QSA_DVA_DENSE_ATTN=1\n"


def _syntax_ok(text, name):
    try:
        ast.parse(text)
        return True
    except SyntaxError as exc:
        print("[q4-dva-dense-attn] %s syntax error: %r" % (name, exc))
        return False


def _read(path):
    return open(path).read() if os.path.exists(path) else ""


def status():
    mod = _read(MODULE)
    print("[q4-dva-dense-attn] module exists=%s valid=%s" % (bool(mod), MODULE_MARK in mod))
    p = _read(PLUGIN)
    print("[q4-dva-dense-attn] plugin applied=%s anchor=%d bak=%s" % (MARK in p, p.count(PLUGIN_OLD), os.path.exists(PLUGIN + BAK)))
    s = _read(START)
    print("[q4-dva-dense-attn] start.sh hook=%s env=%s" % ("apply_q4_dva_dense_attn.py --apply" in s, EXPORT_LINE.strip() in s))


def _apply_start():
    s = _read(START)
    if not os.path.exists(START):
        print("[q4-dva-dense-attn] start.sh missing: %s" % START)
        return False
    if HOOK_LINE not in s:
        if s.count(START_HOOK_OLD) != 1:
            print("[q4-dva-dense-attn] start.sh hook anchor missing/dup (%d)" % s.count(START_HOOK_OLD))
            return False
        s = s.replace(START_HOOK_OLD, START_HOOK_NEW)
    if EXPORT_LINE not in s:
        if s.count(START_EXPORT_OLD) != 1:
            print("[q4-dva-dense-attn] start.sh export anchor missing/dup (%d)" % s.count(START_EXPORT_OLD))
            return False
        s = s.replace(START_EXPORT_OLD, START_EXPORT_NEW)
    st = os.stat(START)
    open(START, "w").write(s)
    os.chmod(START, st.st_mode)
    return True


def apply():
    if not os.path.exists(PLUGIN):
        print("[q4-dva-dense-attn] plugin not found: %s" % PLUGIN)
        return 1
    psrc = _read(PLUGIN)
    if MARK not in psrc:
        if psrc.count(PLUGIN_OLD) != 1:
            print("[q4-dva-dense-attn] plugin anchor missing/dup (%d)" % psrc.count(PLUGIN_OLD))
            return 1
        psrc_new = psrc.replace(PLUGIN_OLD, PLUGIN_NEW)
        if not _syntax_ok(psrc_new, "qsa_dva_plugin.py"):
            return 1
        if not os.path.exists(PLUGIN + BAK):
            open(PLUGIN + BAK, "w").write(psrc)
    else:
        psrc_new = psrc
    os.makedirs(os.path.dirname(MODULE), exist_ok=True)
    old = _read(MODULE)
    if old and MODULE_MARK not in old:
        print("[q4-dva-dense-attn] refusing to overwrite foreign module: %s" % MODULE)
        return 1
    open(MODULE, "w").write(MODULE_SRC)
    open(PLUGIN, "w").write(psrc_new)
    if not _apply_start():
        return 1
    print("[q4-dva-dense-attn] applied module + plugin + start.sh (AST ok)")
    return 0


def revert():
    if os.path.exists(PLUGIN + BAK):
        open(PLUGIN, "w").write(open(PLUGIN + BAK).read())
        print("[q4-dva-dense-attn] reverted plugin from backup")
    else:
        p = _read(PLUGIN)
        if MARK in p:
            open(PLUGIN, "w").write(p.replace(PLUGIN_NEW, PLUGIN_OLD))
            print("[q4-dva-dense-attn] reverted plugin by inverse patch")
    m = _read(MODULE)
    if m and MODULE_MARK in m:
        os.remove(MODULE)
        print("[q4-dva-dense-attn] removed module")
    s = _read(START)
    if HOOK_LINE in s or EXPORT_LINE in s:
        s = s.replace(HOOK_LINE, "").replace(EXPORT_LINE, "")
        open(START, "w").write(s)
        print("[q4-dva-dense-attn] cleaned start.sh hook/env")
    try:
        import py_compile
        py_compile.compile(PLUGIN, doraise=True)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--status"
    if mode == "--apply":
        sys.exit(apply())
    elif mode == "--revert":
        sys.exit(revert())
    else:
        status()
