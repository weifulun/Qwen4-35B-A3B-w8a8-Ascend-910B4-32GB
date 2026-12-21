#!/usr/bin/env python3
"""Round-10 P0-3: HC GEMV bs>=4 (rows 8..64) -> bf16 CATLASS M-tile GEMV via opaque ops.

Patches vllm/models/qwen4_exp/amd/hyperconnection.py (v4 stack, base sha 20f8ce74):
  * in the `if _hc_catlass is not None:` branch: `_hc_catlass.catlass_down(xn, w)` ->
    `torch.ops.vllm.q4_hc_catlass_down2(xn, w)` and `_hc_catlass.catlass_up(lr, w)` ->
    `torch.ops.vllm.q4_hc_catlass_up2(lr, w)` (both mix() and combine_and_mix()).
    Dispatch happens inside the op impl (rows 1/4/6 -> candB; rows<=64 -> MT kernel; else F.linear).
  * appended block imports /workspace/deploy/hc_bs4/hc_bs4_custom.py and sets the candB module.
env Q4_HC_BS4: default 1 (on); =0 -> op impl behaves exactly like candB/F.linear baseline.

Usage: python3 apply_q4_hc_bs4_gemv.py [--apply|--revert|--status]
Env: Q4_WS (default /vllm-workspace), Q4_HC_BS4_DIR (default /workspace/deploy/hc_bs4)
"""
import ast
import hashlib
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "amd", "hyperconnection.py")
ASSET_DIR = os.environ.get("Q4_HC_BS4_DIR", "/workspace/deploy/hc_bs4")
BAK = ".orig_q4hcbs4"
TAG = "q4-hc-bs4"
BEGIN = "# [%s] begin" % TAG
END = "# [%s] end" % TAG

ANCHOR_DOWN = "            down_and_injection = _hc_catlass.catlass_down(xn, _hc_w_down)\n"
PATCH_DOWN = "            down_and_injection = torch.ops.vllm.q4_hc_catlass_down2(xn, _hc_w_down)\n"
ANCHOR_UP = "            gate = _hc_catlass.catlass_up(lowrank, self.input_mix_weight_up.weight)\n"
PATCH_UP = "            gate = torch.ops.vllm.q4_hc_catlass_up2(lowrank, self.input_mix_weight_up.weight)\n"

BLOCK = '''# [q4-hc-bs4] begin
try:
    import os as _q4b4_os
    import sys as _q4b4_sys
    _q4b4_dir = _q4b4_os.environ.get("Q4_HC_BS4_DIR", "/workspace/deploy/hc_bs4")
    if _q4b4_dir not in _q4b4_sys.path:
        _q4b4_sys.path.insert(0, _q4b4_dir)
    import hc_bs4_custom as _q4b4_mod
    _q4b4_mod.set_catlass(_hc_catlass)
    _Q4_HC_BS4_ON = bool(_q4b4_mod.ENABLED)
    if _Q4_HC_BS4_ON:
        print("[q4-hc-bs4] wrapper installed (env Q4_HC_BS4=1)", flush=True)
except Exception as _q4b4_e:
    _Q4_HC_BS4_ON = False
    print("[q4-hc-bs4] import failed: %s: %s" % (type(_q4b4_e).__name__, str(_q4b4_e)[:200]), flush=True)
# [q4-hc-bs4] end
'''


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16] if os.path.isfile(p) else "missing"


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def _strip_block(src):
    if BEGIN in src and END in src and src.count(BEGIN) == 1:
        head, _, tail = src.partition("\n" + BEGIN)
        _, _, rest = tail.partition(END)
        src = head + rest
    return src


def status():
    if not os.path.isfile(FILE):
        print("[q4-hc-bs4] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    print("[q4-hc-bs4] hyperconnection.py sha=%s patched_down=%d patched_up=%d orig_down=%d orig_up=%d backup=%s block=%s"
          % (_sha(FILE), src.count(PATCH_DOWN), src.count(PATCH_UP), src.count(ANCHOR_DOWN), src.count(ANCHOR_UP),
             _sha(FILE + BAK), BEGIN in src))
    for f in ("hc_bs4_custom.py", "hc_bs4_ops.so"):
        fp = os.path.join(ASSET_DIR, f)
        print("[q4-hc-bs4] asset %-20s sha=%s exists=%s" % (f, _sha(fp), os.path.isfile(fp)))
    return 0


def apply():
    if not os.path.isfile(FILE):
        print("[q4-hc-bs4] MISSING %s" % FILE)
        return 2
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(open(FILE).read())
    src = open(FILE + BAK).read()
    if src.count(ANCHOR_DOWN) != 2 or src.count(ANCHOR_UP) != 2:
        print("[q4-hc-bs4] ANCHOR COUNT MISMATCH down=%d up=%d" % (src.count(ANCHOR_DOWN), src.count(ANCHOR_UP)))
        return 3
    out = src.replace(ANCHOR_DOWN, PATCH_DOWN).replace(ANCHOR_UP, PATCH_UP)
    out = _strip_block(out)
    out = out.rstrip("\n") + "\n" + BLOCK
    ok, err = _syntax_ok(out)
    if not ok:
        print("[q4-hc-bs4] REFUSE syntax: %s" % err)
        return 4
    open(FILE, "w").write(out)
    print("[q4-hc-bs4] patched hyperconnection.py (2 down + 2 up call sites + appended block) AST ok")
    return status()


def revert():
    if os.path.isfile(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        os.remove(FILE + BAK)
        print("[q4-hc-bs4] reverted hyperconnection.py from backup (byte-clean)")
        return 0
    print("[q4-hc-bs4] no backup found")
    return 1


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
