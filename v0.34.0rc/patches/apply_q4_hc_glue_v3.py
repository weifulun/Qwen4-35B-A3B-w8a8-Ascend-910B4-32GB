#!/usr/bin/env python3
"""R12 HC glue v3: combine_norm rows>=17 -> ROWS_PER_PROGRAM=3 (rp3; bitwise eq; -1.27us@24 / -0.81us@48).
Applies on top of the deployed v2 patched hc.py (sha 93c059ea41736a0c). --apply/--revert/--status.
Revert restores the exact v2 file (93c059ea; keeps glue v2) via backup .orig_hcgluev3.
"""
import hashlib, os, shutil, sys

FILE = os.environ.get("Q4_WS", "") + "/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py"
if not os.environ.get("Q4_WS"):
    FILE = "/vllm-workspace/vllm-ascend/vllm_ascend/ops/triton/qwen4_exp/hc.py"
BAK = FILE + ".orig_hcgluev3"
BASE_SHA = "93c059ea41736a0c"
PATCH_SHA = "47aadee9745726e4"
OLD = '''        if os.environ.get("Q4_HC_GLUE_OPT", "1") != "0" and rows >= 8:
            # [hc-glue-opt] 2 rows per program (weight reused across the 2 rows; bitwise identical).
            rp = 2'''
NEW = '''        if os.environ.get("Q4_HC_GLUE_OPT", "1") != "0" and rows >= 8:
            # [hc-glue-v3] rows>=17: 3 rows per program (108 in-graph: -1.27us@24 / -0.81us@48, bitwise eq);
            # rows 8..16 keep rp2.
            rp = 3 if rows >= 17 else 2'''

def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "--status"
    if not os.path.isfile(FILE):
        print("missing", FILE); return 2
    cur = sha(FILE)
    if mode == "--apply":
        if not os.path.isfile(BAK):
            shutil.copy2(FILE, BAK)
        if cur != BASE_SHA:
            print("unexpected current sha=%s (want v2 base %s); backup=%s" % (cur, BASE_SHA, os.path.isfile(BAK))); return 1
        src = open(FILE).read()
        if OLD not in src:
            print("anchor not found"); return 1
        out = src.replace(OLD, NEW, 1)
        import ast
        ast.parse(out)
        open(FILE, "w").write(out)
        print("[q4-hc-glue-v3] patched hc.py sha=%s backup=%s" % (sha(FILE), os.path.isfile(BAK)))
        return 0
    if mode == "--revert":
        if not os.path.isfile(BAK):
            print("no backup"); return 1
        shutil.copy2(BAK, FILE)
        print("[q4-hc-glue-v3] reverted hc.py sha=%s" % sha(FILE)); return 0
    print("[q4-hc-glue-v3] hc.py sha=%s v3=%s backup=%s" % (cur, "rp = 3 if rows >= 17" in open(FILE).read(), os.path.isfile(BAK)))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
