#!/usr/bin/env python3
"""opt2 hcopt candidate A: adaptive HC gate_mix BLOCK_SIZE (Triton, bit-exact).

What it does
------------
On Ascend 910B4 the `_hc_gate_mix_kernel` grid is (rows, cdiv(group_dim, BLOCK_SIZE)).
With BLOCK_SIZE=512 the M=6 decode case launches 24 tiny programs and measures
~2.9us; BLOCK_SIZE=1024 launches 12 programs and measures ~2.3us (-0.6us/call,
bit-exact); for rows>=64 BLOCK_SIZE=2048 is best (M=192: 16.9 -> 11.1us) while
single-row decode stays fastest at 512. The row-block path (rows >= profile
min_rows) is left untouched.

Gate: env Q4_HC_GMIX_BS=0 disables the adaptive tile (restores 512 everywhere).

Idempotent; surgical revert; AST-checked on every apply/status.
Usage: python3 apply_hc_gatemix_bs.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
HC = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "triton", "qwen4_exp", "hc.py")
BAK = ".pre_gmixbs"
MARK = "[hc-gmix-bs]"

IMPORT_ANCHOR = "from __future__ import annotations\n\nimport torch\n"
IMPORT_NEW = "from __future__ import annotations\n\nimport os  # [hc-gmix-bs]\nimport torch\n"

OLD = (
    "    block_size = _HC_GATE_MIX_BLOCK_SIZE\n"
    "    profile = get_current_hardware_profile()\n"
)
NEW = (
    "    profile = get_current_hardware_profile()\n"
    "    # [hc-gmix-bs] adaptive inner tile (benchmark: M=6 2.9->2.3us, M=192 16.9->11.1us, bit-exact).\n"
    "    # Q4_HC_GMIX_BS=0 disables. Row-block path (rows >= min_rows) keeps the original 512 tile.\n"
    "    block_size = _HC_GATE_MIX_BLOCK_SIZE\n"
    '    if os.environ.get("Q4_HC_GMIX_BS", "1") != "0" and (\n'
    "        rows < profile.qwen4exp_hc_gate_mix_row_block_min_rows\n"
    "    ):\n"
    "        if rows <= 1:\n"
    "            block_size = _HC_GATE_MIX_BLOCK_SIZE\n"
    "        elif rows >= 64:\n"
    "            block_size = 2048\n"
    "        else:\n"
    "            block_size = 1024\n"
)


def _ast_check(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print("[hc-gmix-bs] SYNTAX_ERROR line %s: %s" % (e.lineno, e.msg))
        return False, False
    gate = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_hc_gate_mix":
            dump = ast.dump(node)
            if "Q4_HC_GMIX_BS" in dump and "block_size" in dump:
                gate = True
    return True, gate


def status():
    if not os.path.isfile(HC):
        print("[hc-gmix-bs] MISSING %s" % HC)
        return 2
    src = open(HC).read()
    syn, gate = _ast_check(src)
    live = MARK in src
    print("[hc-gmix-bs] status: marker=%s gate=%s syntax_ok=%s" % (live, gate, syn))
    return 0 if (live and gate and syn) else 1


def _revert():
    if not os.path.isfile(HC):
        return 0
    src = open(HC).read()
    changed = 0
    if NEW in src:
        src = src.replace(NEW, OLD, 1)
        changed = 1
    if "import os  # [hc-gmix-bs]\n" in src:
        src = src.replace("import os  # [hc-gmix-bs]\n", "", 1)
        changed = 1
    if changed:
        open(HC, "w").write(src)
        return 1
    if os.path.exists(HC + BAK):
        open(HC, "w").write(open(HC + BAK).read())
        return 1
    return 0


def apply():
    if not os.path.isfile(HC):
        print("[hc-gmix-bs] MISSING %s" % HC)
        return 2
    src = open(HC).read()
    if not os.path.exists(HC + BAK):
        open(HC + BAK, "w").write(src)
    if MARK in src:
        print("[hc-gmix-bs] already applied")
        return status()
    if src.count(OLD) != 1:
        print("[hc-gmix-bs] ANCHOR MISSING/AMBIGUOUS (matches=%d)" % src.count(OLD))
        return 3
    out = src.replace(OLD, NEW, 1)
    if "import os  # [hc-gmix-bs]" not in out:
        if IMPORT_ANCHOR not in out:
            print("[hc-gmix-bs] IMPORT ANCHOR MISSING")
            return 3
        out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    syn, gate = _ast_check(out)
    if not syn or not gate:
        print("[hc-gmix-bs] REFUSE: AST check failed (syntax_ok=%s gate=%s)" % (syn, gate))
        return 4
    open(HC, "w").write(out)
    print("[hc-gmix-bs] hc.py: adaptive gate_mix BLOCK_SIZE applied (AST ok)")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[hc-gmix-bs] reverted %d file(s)" % _revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
