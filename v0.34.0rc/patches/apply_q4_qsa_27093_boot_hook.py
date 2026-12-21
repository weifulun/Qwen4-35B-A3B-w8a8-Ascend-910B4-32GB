#!/usr/bin/env python3
"""Round-11 #27093 boot hook: apply_p1b_v034.py --apply RESTORES qsa.py (vllm_ascend/models/qwen4_exp/qsa.py) from .orig_p1 on
every boot -> wipes the #27093 qsa.py (num_reqs) patch at restart (rms file untouched -> half-applied state, gate always False).
Insert a hook right AFTER the P1b line in start.sh so each boot re-applies #27093 (idempotent; v2 completes half-apply).
Usage: --apply | --revert | --status ; env Q4_START_PATH override.
"""
import hashlib, os, shutil, sys
START=os.environ.get("Q4_START_PATH", "/workspace/deploy/start.sh" if os.path.isfile("/workspace/deploy/start.sh") else "/data/qwen4-034-deploy/start.sh")
TAG="q4-qsa-27093-boot-hook"; HOOK='python3 /workspace/deploy/apply_q4_qsa_27093_rmsnorm_gate.py --apply 2>/dev/null || echo "[q4-qsa-27093-rms] skipped"\n'
ANCHOR='python3 /workspace/deploy/apply_p1b_v034.py --apply 2>/dev/null || echo "[hotpatch] p1b skipped"\n'
def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
def applied(): return "apply_q4_qsa_27093_rmsnorm_gate.py" in open(START).read()
def status(): print(f"[{TAG}] applied={applied()} start={sha(START)[:16]}")
def apply():
    s=open(START).read()
    if applied(): print(f"[{TAG}] already applied start={sha(START)[:16]}"); return 0
    if s.count(ANCHOR)!=1: print(f"[{TAG}] REFUSE start anchor count={s.count(ANCHOR)}", flush=True); raise SystemExit(2)
    b=START+".pre_qsa_27093_hook"
    if not os.path.isfile(b): shutil.copy2(START,b)
    s=s.replace(ANCHOR, ANCHOR+HOOK, 1)
    open(START,"w").write(s); print(f"[{TAG}] hook added after P1b -> start={sha(START)[:16]}", flush=True); return 0
def revert():
    s=open(START).read()
    if not applied(): print(f"[{TAG}] not applied start={sha(START)[:16]}"); return 0
    if s.count(HOOK)!=1: print(f"[{TAG}] REFUSE hook count={s.count(HOOK)}", flush=True); raise SystemExit(2)
    b=START+".pre_qsa_27093_hook"
    if os.path.isfile(b):
        shutil.copy2(b,START)
    else:
        open(START,"w").write(s.replace(HOOK,"",1))
    print(f"[{TAG}] reverted start={sha(START)[:16]}", flush=True); return 0
def main():
    act="status"
    for a in sys.argv[1:]:
        if a in ("--apply","--revert","--status"): act=a[2:]
        else: raise SystemExit("unknown arg "+a)
    return {"apply":apply,"revert":revert,"status":status}[act]()
if __name__=="__main__": sys.exit(main())
