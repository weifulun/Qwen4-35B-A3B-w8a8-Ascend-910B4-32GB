#!/usr/bin/env python3
"""Round-13 B (lead-approved small step): GDN recurrent proto1k kernel + host auto-tiling
(c4 ch2 / c8 headTasks<=40 -> ch1 / c16,c32 headTasks>40 -> ch2 / c1 ch4 unchanged).

Replaces /workspace/deploy/gdn_recurr_custom/gdn_recurr_ops.so with staged gdn_recurr_ops_protoB.so
(backup .orig_protoB). No start.sh/model.env/env/wrapper changes; restart loads new so.
Usage: apply_q4_gdn_recurr_protoB.py [--apply|--status|--revert]
"""
import argparse, hashlib, os, shutil, sys
D = "/workspace/deploy/gdn_recurr_custom"
SO = D + "/gdn_recurr_ops.so"
NEW = D + "/gdn_recurr_ops_protoB.so"
BAK = SO + ".orig_protoB"

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true"); ap.add_argument("--status", action="store_true"); ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    if not (a.apply or a.status or a.revert): ap.print_help(); sys.exit(1)
    if not os.path.isfile(SO): print("[q4-gdn-recurr-protoB] target missing: " + SO); sys.exit(2)
    if a.status:
        cur = sha(SO); new = sha(NEW) if os.path.isfile(NEW) else None
        print("[q4-gdn-recurr-protoB] so_sha=%s new_sha=%s bak=%s patched=%s" % (cur[:16], (new or "?")[:16], os.path.exists(BAK), bool(new and cur == new)))
        print("[q4-gdn-recurr-protoB] status: %s" % ("applied=True" if (new and cur == new) else "applied=False"))
        sys.exit(0 if (new and cur == new) else 1)
    if a.apply:
        if not os.path.isfile(NEW): print("[q4-gdn-recurr-protoB] new so missing: " + NEW); sys.exit(2)
        if sha(SO) == sha(NEW): print("[q4-gdn-recurr-protoB] already applied"); sys.exit(0)
        if os.path.isfile(BAK) and sha(BAK) != sha(SO):
            print("[q4-gdn-recurr-protoB] stale backup differs from current; refuse"); sys.exit(4)
        if not os.path.isfile(BAK): shutil.copy2(SO, BAK)
        shutil.copy2(NEW, SO)
        print("[q4-gdn-recurr-protoB] applied: %s -> %s (backup %s)" % (sha(BAK)[:16], sha(SO)[:16], os.path.basename(BAK))); sys.exit(0)
    if a.revert:
        if not os.path.isfile(BAK):
            if os.path.isfile(NEW) and sha(SO) == sha(NEW):
                print("[q4-gdn-recurr-protoB] applied but backup missing; refuse"); sys.exit(5)
            print("[q4-gdn-recurr-protoB] not applied and no backup; nothing to do"); sys.exit(0)
        shutil.copy2(BAK, SO); os.remove(BAK)
        print("[q4-gdn-recurr-protoB] reverted: so_sha=%s" % sha(SO)[:16]); sys.exit(0)

if __name__ == "__main__":
    main()
