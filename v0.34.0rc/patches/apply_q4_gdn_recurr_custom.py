#!/usr/bin/env python3
"""Install the Qwen4-specialized GDN recurrent decode AscendC kernel dispatcher.

Appends an env-gated wrapper binding to `vllm-ascend/vllm_ascend/attention/gdn.py`
(append-only, C17 anchors untouched):
    if Q4_GDN_RECURR_CUSTOM=1:
        recurrent_gated_delta_rule = gdn_recurr_custom.make_custom_recurrent(
            recurrent_gated_delta_rule)
The custom AscendC op (gdn_recurr_ops.so, built from src/gdn_recurr_ext on
CANN 9.3.0.P257 / ascend910b4) mirrors fla_npu RecurrentGatedDeltaRule arch22
arithmetic bit-exactly (0 bf16 ulp out+state) and row-chunks the Dv=128 state
rows to use up to 40 AIV cores. Host launcher auto-tiling:
    B*Nv<=8, avgL>1  -> chunks=4 (16/32 blocks, R=32, pipelined token loop)
    B*Nv 9..20       -> chunks=2 (24..40 blocks, R=64)
    avgL<=1          -> chunks=2 if B*Nv<=8 else fallback
    B*Nv>20          -> fallback to fla_npu (c8/c16/c32 verify batches unchanged)
Everything else (non-fused path, odd strides/dtypes, B limit) falls back to the
original fla_npu op. Requires /workspace/deploy/gdn_recurr_custom/ assets
(gdn_recurr_custom.py + gdn_recurr_ops.so).

Usage: python3 apply_q4_gdn_recurr_custom.py [--apply|--revert|--status]
"""
import ast
import hashlib
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn.py")
ASSET_DIR = os.environ.get("Q4_GDN_RECURR_DIR", "/workspace/deploy/gdn_recurr_custom")
BAK = ".orig_q4gdnncur"
TAG = "q4-gdn-recurr-custom"
BEGIN = "# [%s] begin" % TAG
END = "# [%s] end" % TAG

BLOCK = '''# [q4-gdn-recurr-custom] begin
# opt2 cannop-gdn: Qwen4-specialized GDN recurrent decode AscendC kernel (row-chunk
# over Dv=128 state rows, mirrors fla_npu arch22 arithmetic bit-exactly, host
# auto-tiling + fallback in gdn_recurr_ops.so). Env-gated, default off.
try:
    import os as _q4gr_os
    if _q4gr_os.environ.get("Q4_GDN_RECURR_CUSTOM", "0") == "1":
        import sys as _q4gr_sys
        _q4gr_dir = _q4gr_os.environ.get("Q4_GDN_RECURR_DIR", "/workspace/deploy/gdn_recurr_custom")
        if _q4gr_dir not in _q4gr_sys.path:
            _q4gr_sys.path.insert(0, _q4gr_dir)
        import gdn_recurr_custom as _q4gr_mod
        recurrent_gated_delta_rule = _q4gr_mod.make_custom_recurrent(recurrent_gated_delta_rule)
        print("[q4-gdn-recurr] custom recurrent wrapper installed (env Q4_GDN_RECURR_CUSTOM=1)", flush=True)
except Exception as _q4gr_e:  # pragma: no cover
    print("[q4-gdn-recurr] install failed, fallback to fla_npu: %s: %s" % (type(_q4gr_e).__name__, str(_q4gr_e)[:200]), flush=True)
# [q4-gdn-recurr-custom] end
'''

MARKERS = (BEGIN, "import gdn_recurr_custom", "make_custom_recurrent(recurrent_gated_delta_rule)", END)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _assets_ok():
    p1 = os.path.join(ASSET_DIR, "gdn_recurr_custom.py")
    p2 = os.path.join(ASSET_DIR, "gdn_recurr_ops.so")
    return os.path.isfile(p1) and os.path.isfile(p2), (p1, p2)


def _syntax_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def status():
    src = open(FILE).read() if os.path.exists(FILE) else ""
    applied = all(m in src for m in MARKERS)
    aok, paths = _assets_ok()
    print("[%s] applied=%s assets=%s gdn_sha=%s" % (TAG, applied, aok, _sha(src)[:16]))
    if not aok:
        print("[%s] missing assets: %s" % (TAG, [p for p in paths if not os.path.isfile(p)]))
    return 0 if (applied and aok) else 1


def apply():
    src = open(FILE).read()
    if all(m in src for m in MARKERS):
        print("[%s] already applied" % TAG)
        return status()
    if any(m in src for m in MARKERS):
        print("[%s] PARTIAL state; refuse" % TAG)
        return 2
    if not _assets_ok()[0]:
        print("[%s] assets missing in %s; refuse" % (TAG, ASSET_DIR))
        return 3
    out = src
    if not out.endswith("\n"):
        out += "\n"
    out += "\n" + BLOCK
    ok, err = _syntax_ok(out)
    if not ok:
        print("[%s] REFUSE syntax %s" % (TAG, err))
        return 4
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    open(FILE, "w").write(out)
    print("[%s] appended wrapper (AST ok)" % TAG)
    return status()


def revert():
    src = open(FILE).read()
    if BEGIN in src and END in src and src.count(BEGIN) == 1:
        head, _, tail = src.partition("\n" + BEGIN)
        _, _, rest = tail.partition(END)
        out = head + rest
        if out.endswith("\n\n") and not rest.strip():
            out = out.rstrip("\n") + "\n"
        ok, err = _syntax_ok(out)
        if not ok:
            print("[%s] REFUSE revert syntax %s" % (TAG, err))
            return 4
        open(FILE, "w").write(out)
        print("[%s] reverted (marker removed)" % TAG)
        return 0
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        print("[%s] reverted from backup" % TAG)
        return 0
    print("[%s] nothing to revert" % TAG)
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
