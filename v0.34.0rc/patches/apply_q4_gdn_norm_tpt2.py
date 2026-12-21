#!/usr/bin/env python3
"""Round-10 GDN micro: C1 norm kernel auto tokens_per_task=2 (launcher-only change; kernel unchanged).

Effect: T>=8 -> tpT=2 (rows=8 path already existed & validated); T<8 stays tpT=1.
108: bit-exact neq=0 vs old (T=1/6/8/24/48/192); real: c1 unchanged; c4 norm 3.99->2.72us/layer;
c8 5.02->3.53us/layer (50-call graph) -> est c4 -0.033~-0.04ms, c8 -0.045~-0.07ms/step.
Usage: apply_q4_gdn_norm_tpt2.py [--apply|--status|--revert]
"""
import argparse, os, shutil, sys
D = "/workspace/deploy/gdn_norm_custom"
SO = D + "/gdn_norm_ops.so"
NEW = D + "/gdn_norm_ops_tpt2.so"
BAK = SO + ".pre_tpt2"
OLD_SHA = "c9c4558e9589c1aa548f81d4553efc62479fc76a8c486d54739e072b089a265b"  # deploy base (informational)

def sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    if not a.apply and not a.status and not a.revert:
        ap.print_help(); sys.exit(1)
    if a.status:
        if not os.path.isfile(SO):
            print("[q4-gdn-norm-tpt2] SO missing"); sys.exit(1)
        s = sha(SO); cur = sha(NEW) if os.path.isfile(NEW) else None
        patched = bool(cur and s == cur)
        print("[q4-gdn-norm-tpt2] so_sha=%s new_sha=%s bak=%s patched=%s" % (s[:16], (cur or "?")[:16], os.path.exists(BAK), patched))
        print("[q4-gdn-norm-tpt2] status: %s" % ("applied=True" if patched else "applied=False"))
        sys.exit(0 if patched else 1)
    if a.apply:
        if not os.path.isfile(NEW):
            print("[q4-gdn-norm-tpt2] new so missing: " + NEW); sys.exit(2)
        if os.path.isfile(BAK) and sha(BAK) == sha(NEW) and sha(SO) == sha(NEW):
            print("[q4-gdn-norm-tpt2] already applied"); sys.exit(0)
        if sha(SO) == sha(NEW):
            print("[q4-gdn-norm-tpt2] already applied"); sys.exit(0)
        shutil.copy2(SO, BAK)
        shutil.copy2(NEW, SO)
        print("[q4-gdn-norm-tpt2] applied: %s -> %s (backup %s)" % (sha(BAK)[:16], sha(SO)[:16], os.path.basename(BAK)))
        sys.exit(0)
    if a.revert:
        if not os.path.isfile(BAK):
            print("[q4-gdn-norm-tpt2] backup missing; refuse"); sys.exit(3)
        shutil.copy2(BAK, SO); os.remove(BAK)
        print("[q4-gdn-norm-tpt2] reverted: so_sha=%s" % sha(SO)[:16])
        sys.exit(0)

if __name__ == "__main__":
    main()
