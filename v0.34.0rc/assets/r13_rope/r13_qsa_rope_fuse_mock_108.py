#!/usr/bin/env python3
import hashlib, os, shutil, subprocess, sys, tempfile
SHA=lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest() if os.path.isfile(p) else None; F=[]
def check(n,c,d=""):
    print(("PASS " if c else "FAIL ")+n+(" | "+str(d) if d else ""))
    if not c: F.append(n)
def find(*c):
    for p in c:
        if os.path.isfile(p): return p
    return None
TMP=tempfile.mkdtemp(); WS=os.path.join(TMP,"ws"); DEP=os.path.join(TMP,"deploy"); os.makedirs(DEP)
rel="vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py"; dst=os.path.join(WS,rel); os.makedirs(os.path.dirname(dst),exist_ok=True)
bp=find("round13/qsa_model_base.py","qsa_model_base.py",os.path.join(os.path.dirname(os.path.abspath(__file__)),"round13","qsa_model_base.py"),os.path.join(os.path.dirname(os.path.abspath(__file__)),"qsa_model_base.py"))
if bp is None: raise SystemExit("base not found")
shutil.copy2(bp,dst); start_dst=os.path.join(DEP,"start.sh")
open(start_dst,"w").write("#!/bin/bash\npython3 /workspace/deploy/apply_p1b_v034.py --apply\npython3 /workspace/deploy/apply_q4_qsa_27093_rmsnorm_gate.py --apply\npython3 /workspace/deploy/apply_q4_no_fill.py --apply\nexec vllm serve --foo\n"); start_base=SHA(start_dst)
env=dict(os.environ,Q4_WS=WS,Q4_DEPLOY_DIR=DEP)
def run(*a): return subprocess.run([sys.executable,"scripts/apply_q4_qsa_rope_fuse.py",*a],env=env,capture_output=True,text=True)
base=SHA(dst); check("base 2f59b3c4", base[:8]=="2f59b3c4")
r=run("--apply"); check("apply rc=0", r.returncode==0, (r.stdout+r.stderr)[-200:])
check("apply -> new sha d18a5ead", SHA(dst)[:8]=="d18a5ead", SHA(dst)[:12])
st=open(start_dst).read(); check("hook last: after other qsa hooks & before exec", st.index("apply_p1b_v034")<st.index("apply_q4_qsa_27093")<st.index("apply_q4_no_fill")<st.index("apply_q4_qsa_rope_fuse")<st.index("exec vllm serve"), st.count("apply_q4_qsa_rope_fuse.py --apply"))
r2=run("--apply"); check("idempotent & no duplicate hook", r2.returncode==0 and "already applied" in r2.stdout and open(start_dst).read().count("apply_q4_qsa_rope_fuse.py --apply")==1)
src=open(dst).read()
check("anchors: kernel+helper+env+branch+old path", all(x in src for x in ["@triton.jit\ndef _q4_qsa_rope_compute_kernel(","def _q4_qsa_rope_compute(tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor)","Q4_QSA_ROPE_FUSE","_q4_qsa_rope_fuse()","return _q4_qsa_rope_compute(tensor, cos, sin)","rotary = tensor[..., :rotary_dim]","return torch.cat((rotated, tensor[..., rotary_dim:]), dim=-1)"]))
try:
    import py_compile; py_compile.compile(dst,doraise=True); check("patched compiles", True)
except Exception as e: check("patched compiles", False, str(e)[:100])
# v4.1 migration: simulate old-format hook at L48 + qsa already new -> --apply moves hook to last
oldh=open(start_dst).read().replace("exec vllm serve --foo","python3 /workspace/deploy/apply_q4_qsa_rope_fuse.py --apply 2>/dev/null || echo \"[qsa-rope-fuse] skipped\"\nexec vllm serve --foo")
# put old hook at line 2 (after P1b) like v3 did
ls=oldh.splitlines(keepends=True); ls.insert(2,"python3 /workspace/deploy/apply_q4_qsa_rope_fuse.py --apply 2>/dev/null || echo \"[qsa-rope-fuse] skipped\"\n")
oldh="".join([l for l in ls if "exec vllm serve" not in l or True])
# strip the duplicate pre-exec appended one: keep only the inserted one at line2
ls=oldh.splitlines(keepends=True); out=[]; seen=False
for l in ls:
    if "apply_q4_qsa_rope_fuse.py --apply" in l:
        if not seen: out.append(l); seen=True
        continue
    out.append(l)
oldh="".join(out)
open(start_dst,"w").write(oldh)
rmig=run("--apply"); st2=open(start_dst).read()
check("v4.1 migrate: stale hook removed & new hook last before exec (1 line)", rmig.returncode==0 and st2.count("apply_q4_qsa_rope_fuse.py --apply")==1 and st2.index("apply_q4_qsa_27093")<st2.index("apply_q4_qsa_rope_fuse")<st2.index("exec vllm serve") and "2>/dev/null" not in st2, (rmig.stdout)[-160:])
r4=run("--revert"); check("revert byte-clean (file+start.sh)", r4.returncode==0 and SHA(dst)==base and SHA(start_dst)==start_base, (r4.stdout+r4.stderr)[-200:])
r5=run("--revert"); check("revert idempotent", r5.returncode==0)
print("RESULT:","ALL_OK" if not F else "FAIL "+str(F)); sys.exit(1 if F else 0)
