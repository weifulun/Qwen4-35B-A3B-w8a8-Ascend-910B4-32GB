#!/usr/bin/env python3
import hashlib, os, shutil, subprocess, sys, tempfile
SHA=lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest() if os.path.isfile(p) else None; F=[]
def check(n,c,d=""):
    print(("PASS " if c else "FAIL ")+n+(" | "+str(d) if d else ""))
    if not c: F.append(n)
TMP=tempfile.mkdtemp(); WS=os.path.join(TMP,"ws")
files=[("vllm/vllm/v1/worker/gpu/cudagraph_utils.py","round13/vllm_cudagraph_utils_base.py","e2f3ad9e","cbbacea8"),
       ("vllm/vllm/v1/worker/gpu/model_runner.py","round13/vllm_model_runner_base.py","25d555c2","4c43a390"),
       ("vllm-ascend/vllm_ascend/models/qwen4_exp/lightning_indexer.py","round13/li_base_108.py","4a513539","7c98a41b")]
for rel,src,bs,ns in files:
    dst=os.path.join(WS,rel); os.makedirs(os.path.dirname(dst),exist_ok=True); shutil.copy2(src,dst)
env=dict(os.environ,Q4_WS=WS)
def run(*a): return subprocess.run([sys.executable,"scripts/apply_q4_qsa_r13_short_bucket_v3.py",*a],env=env,capture_output=True,text=True)
base={rel:SHA(os.path.join(WS,rel)) for rel,src,bs,ns in files}
check("bases e2f3ad9e/25d555c2/4a513539", all(base[rel][:8]==bs for rel,src,bs,ns in files))
r=run("--apply"); check("apply rc=0", r.returncode==0, (r.stdout+r.stderr)[-200:])
cur={rel:SHA(os.path.join(WS,rel)) for rel,src,bs,ns in files}
check("apply -> new shas cbbacea8/4c43a390/7c98a41b", all(cur[rel][:8]==ns for rel,src,bs,ns in files), str({os.path.basename(k):v[:8] for k,v in cur.items()}))
r2=run("--apply"); check("idempotent", r2.returncode==0 and "already applied" in r2.stdout)
cu=open(os.path.join(WS,"vllm/vllm/v1/worker/gpu/cudagraph_utils.py")).read()
mr=open(os.path.join(WS,"vllm/vllm/v1/worker/gpu/model_runner.py")).read()
li=open(os.path.join(WS,"vllm-ascend/vllm_ascend/models/qwen4_exp/lightning_indexer.py")).read()
check("cu: bucket field/dispatch/append + get_forward_context import + additional_kwargs set INSIDE with + no _EXTRA_CTX", all(x in cu for x in ["    bucket: int = 0\n","if desc.bucket == 0 and _is_compatible(","replace(d, bucket=1)","get_forward_context, set_forward_context","additional_kwargs[\"q4_short_bucket\"] = int(getattr(desc, \"bucket\", 0))"]) and "from vllm_ascend.ascend_forward_context import _EXTRA_CTX" not in cu and "_q4_extra" not in cu)
check("cu: set is inside with set_forward_context (after is_padding=is_padding))", cu.index("additional_kwargs[\"q4_short_bucket\"]")>cu.index("is_padding=is_padding,"))
check("mr: bucket compute/in graphs/diag present; no _EXTRA_CTX", all(x in mr for x in ["[q4-li-bucket] short-fold decode bucket","_q4_mx <= 2051","in getattr(self.cudagraph_manager, \"graphs\", {})","[q4-li-short-bucket] dispatch num_tokens=%d bucket=%d ub=%s"]) and "_EXTRA_CTX" not in mr and "_q4_extra" not in mr)
check("li: custom op + gate reads vllm ForwardContext.additional_kwargs (no _EXTRA_CTX)", all(x in li for x in ["direct_register_custom_op as _q4_direct_register_custom_op","eager_bypass_custom_op as _q4_eager_bypass_custom_op","op_name=\"q4_qsa_select\"","get_forward_context","additional_kwargs","_q4_ak.get(\"q4_short_bucket\", 0)","[q4-li-short-bucket] engaged rows=%d block_topk=%d (bucket=1 short)","[q4-li-short-bucket] gate skip rows=%d bucket=%s"]) and "from vllm_ascend.ascend_forward_context import _EXTRA_CTX" not in li and "_q4_extra" not in li)
r4=run("--revert"); c4={rel:SHA(os.path.join(WS,rel)) for rel,src,bs,ns in files}
check("revert byte-clean -> bases", r4.returncode==0 and all(c4[rel]==base[rel] for rel,src,bs,ns in files), (r4.stdout+r4.stderr)[-160:])
print("RESULT:","ALL_OK" if not F else "FAIL "+str(F)); sys.exit(1 if F else 0)
