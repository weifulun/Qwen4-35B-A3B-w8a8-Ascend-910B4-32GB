#!/usr/bin/env python3
"""Eq micro for Q4_QSA_ROPE_FULL (run INSIDE container: docker exec $C python3 /workspace/deploy/round13/r13_qsa_rope_full_eq_108.py).
Old pure torch chain (env Q4_QSA_ROPE_FULL=0 + Q4_QSA_ROPE_FUSE=0) vs full single-kernel (gather+mrope+rotate)
across rows 1..96, H1/2, 1D/3D mrope (interleaved False/True, non-contiguous transposed positions), negative/out-of-range
positions (clamp), cache fp32 fallback, non-neox fallback, T=512 fallback; reports bitwise/ulp + diag full_calls/full_err."""
import os, torch, torch_npu
from vllm_ascend.models.qwen4_exp import qsa as q
torch.manual_seed(0)
F=[]
def bf16_ulp(v):
    v=v.float().abs(); e=torch.floor(torch.log2(torch.clamp(v,min=2.0**-126))); return torch.pow(2.0,e-7)
def cmp(tag,a,b,need_exact=False):
    ai=a.float(); bi=b.float(); d=(ai-bi).abs(); ulp=bf16_ulp(a if a.abs().sum()>=b.abs().sum() else b); ratio=d/ulp
    bad=int((ratio>1.0001).sum()); bit=bool(torch.equal(a,b)); md=float(d.max()); ok=bit if need_exact else (bad==0)
    print("rope-full-eq %s dtype=%s/%s contig=%s/%s bitwise=%s bad_gt1ulp=%d maxdiff=%.6f max_ulp=%.3f -> %s"%(tag,a.dtype,b.dtype,a.is_contiguous(),b.is_contiguous(),bit,bad,md,float(ratio.max()),"OK" if ok else "FAIL"))
    if not ok: F.append(tag)
class RE: pass
def make_re(cache, interleaved=False, neox=True):
    r=RE(); r.rotary_dim=64; r.is_neox_style=neox; r.mrope_section=[16,8,8]; r.mrope_interleaved=interleaved
    r._match_cos_sin_cache_dtype=lambda t: cache; return r
def run_pair(re, positions, x, exact=False):
    os.environ["Q4_QSA_ROPE_FULL"]="0"; os.environ["Q4_QSA_ROPE_FUSE"]="0"
    old=q.apply_qsa_rope(re,positions,x).clone()
    os.environ["Q4_QSA_ROPE_FULL"]="1"; os.environ["Q4_QSA_ROPE_FUSE"]="1"
    new=q.apply_qsa_rope(re,positions,x)
    return old,new
for (T,H) in [(1,2),(4,1),(4,2),(6,2),(16,2),(24,2),(32,2),(48,2),(96,2),(6,1),(16,1),(48,1),(96,1)]:
    cache=(torch.randn(1024,64,dtype=torch.float32,device="npu")*1.5).to(torch.bfloat16)
    pos1=torch.randint(0,1024,(T,),dtype=torch.int64,device="npu")
    pos3=torch.randint(0,1024,(3,T),dtype=torch.int64,device="npu")
    pos3t=torch.randint(0,1024,(T,3),dtype=torch.int64,device="npu").transpose(0,1)  # non-contiguous [3,T]
    x=torch.randn(T,H,256,dtype=torch.bfloat16,device="npu")
    for inter in (False,True):
        re=make_re(cache,interleaved=inter)
        o,n=run_pair(re,pos1,x); cmp("T=%d H=%d 1d inter=%s"%(T,H,inter),o,n)
        o,n=run_pair(re,pos3,x); cmp("T=%d H=%d 3d inter=%s"%(T,H,inter),o,n)
        o,n=run_pair(re,pos3t,x); cmp("T=%d H=%d 3d-transposed inter=%s"%(T,H,inter),o,n)
    # clamp test: negative / out-of-range positions
    pos_neg=torch.tensor([-5,0,2048,1023,7,99999,3,4,5,6,7,8][:T],dtype=torch.int64,device="npu") if T<=12 else torch.randint(-10,3000,(T,),dtype=torch.int64,device="npu")
    re=make_re(cache,interleaved=False); o,n=run_pair(re,pos_neg,x); cmp("T=%d H=%d clamp-positions"%(T,H),o,n)
    # non-neox fallback (old path both) exact
    re0=make_re(cache,neox=False); o,n=run_pair(re0,pos1,x); cmp("T=%d H=%d non-neox fallback"%(T,H),o,n,need_exact=True)
# cache fp32 fallback (cache dtype != tensor): exact old path
T,H=8,2; cachef=torch.randn(1024,64,device="npu"); pos1=torch.randint(0,1024,(T,),dtype=torch.int64,device="npu"); x=torch.randn(T,H,256,dtype=torch.bfloat16,device="npu"); re=make_re(cachef)
o,n=run_pair(re,pos1,x); cmp("T=8 H=2 fp32-cache fallback",o,n,need_exact=True)
# T=512 fallback (T>256): exact old path
T,H=512,2; cache=(torch.randn(1024,64,device="npu")*1.5).to(torch.bfloat16); pos1=torch.randint(0,1024,(T,),dtype=torch.int64,device="npu"); x=torch.randn(T,H,256,dtype=torch.bfloat16,device="npu"); re=make_re(cache)
o,n=run_pair(re,pos1,x); cmp("T=512 H=2 fallback(>256)",o,n,need_exact=True)
print("ROPE_FULL_DIAG full_calls=%s full_err=%r"%(getattr(q,"_Q4_ROPE_FULL_CALLS",None),getattr(q,"_Q4_ROPE_FULL_ERR",None)))
print("ROPE_FULL_EQ_RESULT:","ALL_OK" if not F else "FAIL "+str(F)); raise SystemExit(1 if F else 0)
