#!/usr/bin/env python3
import hashlib, os, shutil, subprocess, sys, tempfile
SHA=lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest() if os.path.isfile(p) else None; F=[]
def check(n,c,d=""):
    print(("PASS " if c else "FAIL ")+n+(" | "+str(d) if d else ""))
    if not c: F.append(n)
TMP=tempfile.mkdtemp(); WS=os.path.join(TMP,"ws"); rel="vllm/vllm/v1/attention/backends/short_conv_attn.py"
dst=os.path.join(WS,rel); os.makedirs(os.path.dirname(dst),exist_ok=True); shutil.copy2("round13/short_conv_attn_base.py",dst)
env=dict(os.environ,Q4_WS=WS)
def run(*a): return subprocess.run([sys.executable,"scripts/apply_q4_ple_fast_build.py",*a],env=env,capture_output=True,text=True)
base=SHA(dst)
check("base ef532ce2", base[:8]=="ef532ce2")
r=run("--apply"); check("apply rc=0", r.returncode==0, (r.stdout+r.stderr)[-200:])
check("apply -> new sha", SHA(dst)[:8]=="c0cb0345", SHA(dst)[:12])
r2=run("--apply"); check("idempotent", r2.returncode==0 and "already applied" in r2.stdout)
src=open(dst).read()
check("anchors: placeholder + H2D skip + persistent conditional + CPU-int fill + env", all(x in src for x in ["def _q4_ple_mask_placeholder(device) -> torch.Tensor:","spec_sequence_masks = _q4_ple_mask_placeholder(query_start_loc.device)","if not _q4_ple_fast_build():","fill_(\n                    int(num_spec_decode_tokens)","Q4_PLE_FAST_BUILD"]))
check("anchors: share-align attr + aligned branch + fallback mGbt + env", all(x in src for x in ["self.mamba_aligned_state_indices: torch.Tensor | None = None","def _q4_ple_share_align() -> bool:","block_table_tensor = _q4_aligned","mamba_get_block_table_tensor(","Q4_PLE_SHARE_ALIGN"]))
check("old H2D async branch still present under elif", "elif query_start_loc.device.type == \"cpu\":\n            spec_sequence_masks = spec_sequence_masks_cpu\n        else:\n            spec_sequence_masks = async_tensor_h2d(" in src)
r4=run("--revert"); check("revert byte-clean", r4.returncode==0 and SHA(dst)==base, (r4.stdout+r4.stderr)[-160:])
r5=run("--revert"); check("revert idempotent", r5.returncode==0 and "already base" in r5.stdout)
print("RESULT:","ALL_OK" if not F else "FAIL "+str(F)); sys.exit(1 if F else 0)
