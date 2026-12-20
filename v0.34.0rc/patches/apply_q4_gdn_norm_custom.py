#!/usr/bin/env python3
"""C1: GDN post-norm custom AscendC gated-RMSNorm (env Q4_GDN_NORM_CUSTOM=1).

Replaces gdn.py Part 3's flatten + RMSNormGated Triton call with the registered
custom op `torch.ops.vllm.q4_gdn_gated_norm_out`, which reads x [T,H,D] and the
strided z [T,H,D] (C17 merged row stride 1544) directly and writes contiguous
[T,H*D] (no z flatten copy; 1 AIV task per token instead of 1 Triton program).
Unsupported contracts / env off -> exact original Triton path inside the op.

Usage: python3 apply_q4_gdn_norm_custom.py [--apply|--revert|--status]
"""
import ast, os, sys
WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn.py")
ASSET_DIR = os.environ.get("Q4_GDN_NORM_DIR", "/workspace/deploy/gdn_norm_custom")
BAK = ".orig_q4gdnnorm"
TAG = "q4-gdn-norm-custom"
BEGIN = "# [%s] begin" % TAG
END = "# [%s] end" % TAG

ANCHOR = """        z_shape_og = z.shape
        # Reshape input data into 2D tensor
        core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
        z = z.reshape(-1, z.shape[-1])
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(z_shape_og)
        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
"""
PATCHED = """        if _Q4_GDN_NORM_CUSTOM_ON:
            _q4_norm_bias = getattr(self.norm, "bias", None)
            _q4_norm_act = getattr(self.norm, "activation", "swish")
            _q4_norm_gs = getattr(self.norm, "group_size", None)
            core_attn_out = _q4_gdn_gated_norm_out(
                core_attn_out, z, self.norm.weight,
                _q4_norm_bias if _q4_norm_bias is not None else self.norm.weight,
                float(self.norm.eps),
                bool(getattr(self.norm, "norm_before_gate", True)),
                -1 if _q4_norm_gs is None else int(_q4_norm_gs),
                1 if _q4_norm_act == "sigmoid" else 0,
                1 if _q4_norm_bias is not None else 0, 1,
            )
        else:
            z_shape_og = z.shape
            # Reshape input data into 2D tensor
            core_attn_out = core_attn_out.reshape(-1, core_attn_out.shape[-1])
            z = z.reshape(-1, z.shape[-1])
            core_attn_out = self.norm(core_attn_out, z)
            core_attn_out = core_attn_out.reshape(z_shape_og)
            core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
"""
BLOCK = '''# [q4-gdn-norm-custom] begin
# opt2 cannop-gdn C1: GDN post-norm custom AscendC gated-RMSNorm (env Q4_GDN_NORM_CUSTOM=1).
try:
    import os as _q4nc_os
    import sys as _q4nc_sys
    _q4nc_dir = _q4nc_os.environ.get("Q4_GDN_NORM_DIR", "/workspace/deploy/gdn_norm_custom")
    if _q4nc_dir not in _q4nc_sys.path:
        _q4nc_sys.path.insert(0, _q4nc_dir)
    import gdn_norm_custom as _q4nc_mod
    _Q4_GDN_NORM_CUSTOM_ON = bool(_q4nc_mod.ENABLED)
    _q4_gdn_gated_norm_out = _q4nc_mod.norm_out
    if _Q4_GDN_NORM_CUSTOM_ON:
        print("[q4-gdn-norm-custom] wrapper installed (env Q4_GDN_NORM_CUSTOM=1)", flush=True)
except Exception as _q4nc_e:  # pragma: no cover
    _Q4_GDN_NORM_CUSTOM_ON = False
    print("[q4-gdn-norm-custom] import failed, disabled: %s: %s" % (type(_q4nc_e).__name__, str(_q4nc_e)[:200]), flush=True)
# [q4-gdn-norm-custom] end
'''
MARKERS = (BEGIN, "import gdn_norm_custom", "_Q4_GDN_NORM_CUSTOM_ON = bool", END)

def _syntax_ok(t):
    try:
        ast.parse(t); return True, ""
    except SyntaxError as e:
        return False, str(e)

def _assets_ok():
    missing = []
    for f in ("gdn_norm_custom.py", "gdn_norm_ops.so"):
        p = os.path.join(ASSET_DIR, f)
        if not os.path.isfile(p): missing.append(p)
    return (not missing), missing

def status():
    src = open(FILE).read() if os.path.exists(FILE) else ""
    applied = all(m in src for m in MARKERS) and PATCHED in src
    aok, missing = _assets_ok()
    import hashlib
    print("[%s] applied=%s assets=%s gdn_sha=%s" % (TAG, applied, aok, hashlib.sha256(src.encode()).hexdigest()[:16]))
    if missing: print("[%s] missing: %s" % (TAG, missing))
    return 0 if (applied and aok) else 1

def apply():
    src = open(FILE).read()
    if all(m in src for m in MARKERS) and PATCHED in src:
        print("[%s] already applied" % TAG); return status()
    if any(m in src for m in MARKERS) or PATCHED in src:
        print("[%s] PARTIAL state; refuse" % TAG); return 2
    if not _assets_ok()[0]:
        print("[%s] assets missing: %s; refuse" % (TAG, _assets_ok()[1])); return 3
    if src.count(ANCHOR) != 1:
        print("[%s] norm anchor missing/dup (%d); refuse" % (TAG, src.count(ANCHOR))); return 3
    out = src.replace(ANCHOR, PATCHED, 1)
    if not out.endswith("\n"): out += "\n"
    out += "\n" + BLOCK
    ok, err = _syntax_ok(out)
    if not ok:
        print("[%s] REFUSE syntax %s" % (TAG, err)); return 4
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    open(FILE, "w").write(out)
    print("[%s] patched Part-3 norm + appended registration block (AST ok)" % TAG)
    return status()

def revert():
    src = open(FILE).read()
    if not all(m in src for m in MARKERS) and PATCHED not in src:
        print("[%s] not applied" % TAG); return 0
    out = src
    if BEGIN in out and END in out and out.count(BEGIN) == 1:
        head, _, tail = out.partition("\n" + BEGIN)
        _, _, rest = tail.partition(END)
        out = head + rest
    if PATCHED in out:
        out = out.replace(PATCHED, ANCHOR, 1)
    out = out.rstrip("\n") + "\n"
    ok, err = _syntax_ok(out)
    if not ok:
        print("[%s] REFUSE revert syntax %s" % (TAG, err)); return 4
    open(FILE, "w").write(out)
    print("[%s] reverted" % TAG); return 0

if __name__ == "__main__":
    if "--revert" in sys.argv: sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv: sys.exit(status())
    sys.exit(apply())
