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
bp=find("round13/qsa_model_v6_base.py","qsa_model_v6_base.py",os.path.join(os.path.dirname(os.path.abspath(__file__)),"round13","qsa_model_v6_base.py"),os.path.join(os.path.dirname(os.path.abspath(__file__)),"qsa_model_v6_base.py"))
if bp is None: raise SystemExit("base not found")
shutil.copy2(bp,dst); start_dst=os.path.join(DEP,"start.sh")
open(start_dst,"w").write("#!/bin/bash\npython3 /workspace/deploy/apply_p1b_v034.py --apply\npython3 /workspace/deploy/apply_q4_qsa_27093_rmsnorm_gate.py --apply\npython3 /workspace/deploy/apply_q4_qsa_rope_fuse.py --apply || echo \"[qsa-rope-fuse] skipped\"\nexec vllm serve --foo\n"); start_base=SHA(start_dst)
env=dict(os.environ,Q4_WS=WS,Q4_DEPLOY_DIR=DEP)
def run(*a): return subprocess.run([sys.executable,"scripts/apply_q4_qsa_rope_full.py",*a],env=env,capture_output=True,text=True)
base=SHA(dst); check("base d18a5ead", base[:8]=="d18a5ead")
r=run("--apply"); check("apply rc=0", r.returncode==0, (r.stdout+r.stderr)[-240:])
check("apply -> new sha 78428db8", SHA(dst)[:8]=="78428db8", SHA(dst)[:12])
st=open(start_dst).read()
check("full hook inserted after rope-fuse hook & before exec (last)", st.index("apply_q4_qsa_rope_fuse")<st.index("apply_q4_qsa_rope_full")<st.index("exec vllm serve"))
r2=run("--apply"); check("idempotent & 1 hook line", r2.returncode==0 and "already applied" in r2.stdout and open(start_dst).read().count("apply_q4_qsa_rope_full.py --apply")==1)
src=open(dst).read()
check("anchors: full kernel+try+env+branch+old path", all(x in src for x in ["@triton.jit\ndef _q4_qsa_rope_full_kernel(","def _q4_qsa_rope_full_try(tensor, cache, positions, sections, interleaved)","Q4_QSA_ROPE_FULL","_q4_qsa_rope_full()","return _q4_full","safe_positions = positions.clamp(0, cache.shape[0] - 1).contiguous()","_q4_qsa_rope_compute_kernel"]))
try:
    import py_compile; py_compile.compile(dst,doraise=True); check("patched compiles", True)
except Exception as e: check("patched compiles", False, str(e)[:100])
r4=run("--revert"); check("revert byte-clean (file+start.sh)", r4.returncode==0 and SHA(dst)==base and SHA(start_dst)==start_base, (r4.stdout+r4.stderr)[-200:])
r5=run("--revert"); check("revert idempotent", r5.returncode==0)
print("RESULT:","ALL_OK" if not F else "FAIL "+str(F)); sys.exit(1 if F else 0)
