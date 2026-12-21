#!/usr/bin/env python3
"""Round-10 route-A host v3 (fixes v2 11->1 miss: per-layer attn_metadata made scope=id(attn_metadata) unique per layer).
v3: lightning_indexer.py module-level singleton _Q4LiPrepStepCache + STEP-GEN scope (_Q4_LPS_GEN bumped & cache cleared in
input_adapter.prepare_attention_metadata; per-layer metadata objects independent). Per-call HIT/MISS prints + per-step
summary (Q4_QSA_ROUTEA_LOG=1 default when on; window proof hits=10/11). Dynamo-safe: no __import__; only li+ia; module bools.
env: Q4_QSA_ROUTE_A_HOST=1 (or Q4_QSA_LI_PREP_SHARE=1); default 0=orig. Touched: lightning_indexer.py + input_adapter.py.
Usage: apply_q4_qsa_route_a_host_v3.py --apply|--revert|--status (env Q4_LI_PATH/Q4_IA_PATH/Q4_ROUTEA_BAK_DIR)
"""
import hashlib, os, shutil, sys
LI = os.environ.get("Q4_LI_PATH", "/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/lightning_indexer.py")
IA = os.environ.get("Q4_IA_PATH", "/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/input_adapter.py")
BAK_DIR = os.environ.get("Q4_ROUTEA_BAK_DIR", "/workspace/deploy/cannopqsa_backup/route_a_host_v3")
TAG = "q4-qsa-route-a-host-v3"; MARK = "[q4-route-a-host-v3]"
FILES = ((LI, "lightning_indexer.orig_v3.py"), (IA, "input_adapter.orig_v3.py"))
LI_HELPER = '''# [q4-route-a-host-v3] step-scoped Liv2 prep input sharing (module singleton + step-gen; per-layer metadata independent; Dynamo-safe)
import os as _q4_ra_os

_Q4_ROUTEA_LPS_ON = (
    _q4_ra_os.environ.get("Q4_QSA_LI_PREP_SHARE", "0") == "1"
    or _q4_ra_os.environ.get("Q4_QSA_ROUTE_A_HOST", "0") == "1"
)
_Q4_ROUTEA_LOG = _Q4_ROUTEA_LPS_ON and _q4_ra_os.environ.get("Q4_QSA_ROUTEA_LOG", "1") == "1"
_Q4_LPS_GEN = 0
_Q4_LPS_CACHE = None


class _Q4LiPrepStepCache:
    """Step-gen scoped cache for prepare_qsa_lightning_v2_inputs (v3: scope=step gen, NOT per-layer attn_metadata id)."""

    def __init__(self):
        self._entries = {}
        self.calls = 0
        self.hits = 0
        self.misses = 0
        self.scope = None

    @staticmethod
    def make_key(scope, query, lengths, qsl, compress_ratio):
        return (
            scope,
            tuple(query.shape),
            str(query.dtype),
            str(query.device),
            int(compress_ratio),
            int(lengths.data_ptr()), int(lengths._version), str(lengths.dtype), tuple(lengths.shape),
            int(qsl.data_ptr()), int(qsl._version), str(qsl.dtype), tuple(qsl.shape),
        )

    def get(self, scope, query, lengths, qsl, compress_ratio):
        self.calls += 1
        if self.scope != scope:
            self._entries.clear()
            self.scope = scope
        key = self.make_key(scope, query, lengths, qsl, compress_ratio)
        ent = self._entries.get(key)
        if ent is not None:
            self.hits += 1
            if _Q4_ROUTEA_LOG:
                print("[q4-route-a-host] li_prep call#%d HIT hits=%d misses=%d gen=%s" % (self.calls, self.hits, self.misses, scope))
            return ent
        out = prepare_qsa_lightning_v2_inputs(query, lengths, qsl, compress_ratio)
        self.misses += 1
        self._entries[key] = out
        if _Q4_ROUTEA_LOG:
            print("[q4-route-a-host] li_prep call#%d MISS hits=%d misses=%d gen=%s" % (self.calls, self.hits, self.misses, scope))
        return out

    def clear(self):
        self._entries.clear()

    def log_summary(self, gen):
        if _Q4_ROUTEA_LOG:
            print("[q4-route-a-host] li_prep summary gen=%s calls=%d hits=%d misses=%d" % (gen, self.calls, self.hits, self.misses))


'''
IA_HELPER = '''# [q4-route-a-host-v3] module-level env bool + step-gen bump (no __import__; not Dynamo-traced)
import os as _q4_ra_os

_Q4_ROUTEA_LPS_ON = (
    _q4_ra_os.environ.get("Q4_QSA_LI_PREP_SHARE", "0") == "1"
    or _q4_ra_os.environ.get("Q4_QSA_ROUTE_A_HOST", "0") == "1"
)


'''
def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
def applied(): return all(MARK in open(p).read() for p,_ in FILES)
def status(): print(f"[{TAG}] applied={applied()} env ROUTE_A={os.environ.get('Q4_QSA_ROUTE_A_HOST','<0>')} LI_SHARE={os.environ.get('Q4_QSA_LI_PREP_SHARE','<0>')} li={sha(LI)[:16]} ia={sha(IA)[:16]}")
def apply():
    if applied():
        print(f"[{TAG}] already applied li={sha(LI)[:16]} ia={sha(IA)[:16]}"); return 0
    os.makedirs(BAK_DIR, exist_ok=True)
    for path,bak in FILES:
        b=os.path.join(BAK_DIR,bak)
        if not os.path.isfile(b): shutil.copy2(path,b)
    li=open(LI).read()
    if MARK not in li:
        fn_anchor="def qsa_select_paged_tokens_lightning_v2(\n"
        if li.count(fn_anchor)!=1: raise SystemExit(f"[{TAG}] REFUSE li fn anchor count={li.count(fn_anchor)}")
        call_old=("    lengths = attn_metadata.seq_lens[:requests]\n"
                  "    weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(\n"
                  "        query, lengths, attn_metadata.query_start_loc, compress_ratio\n"
                  "    )\n")
        if li.count(call_old)!=1: raise SystemExit(f"[{TAG}] REFUSE li call anchor count={li.count(call_old)}")
        call_new=("    lengths = attn_metadata.seq_lens[:requests]\n"
                  "    if _Q4_ROUTEA_LPS_ON:\n"
                  "        _q4_lps_cache = globals().get(\"_Q4_LPS_CACHE\")\n"
                  "        if _q4_lps_cache is None:\n"
                  "            _q4_lps_cache = _Q4LiPrepStepCache()\n"
                  "            globals()[\"_Q4_LPS_CACHE\"] = _q4_lps_cache\n"
                  "        weights, cu_query, compressed_lengths, residual_lengths = _q4_lps_cache.get(\n"
                  "            int(_Q4_LPS_GEN), query, lengths, attn_metadata.query_start_loc, compress_ratio\n"
                  "        )\n"
                  "    else:\n"
                  "        weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(\n"
                  "            query, lengths, attn_metadata.query_start_loc, compress_ratio\n"
                  "        )\n")
        li=li.replace(fn_anchor, LI_HELPER+fn_anchor,1).replace(call_old,call_new,1)
        if "__import__(" in LI_HELPER: raise SystemExit(f"[{TAG}] REFUSE __import__ in li helper")
        compile(li,LI,"exec"); open(LI,"w").write(li); print(f"[{TAG}] li -> {sha(LI)[:16]}")
    ia=open(IA).read()
    if MARK not in ia:
        h_anchor="def _tensor_storage_signature(tensor: torch.Tensor) -> tuple[object, ...]:\n"
        if ia.count(h_anchor)!=1: raise SystemExit(f"[{TAG}] REFUSE ia helper anchor count={ia.count(h_anchor)}")
        a_old=("        \"\"\"Attach QSA schedules to model metadata before graph replay.\"\"\"\n"
               "        prepared_this_step: dict[tuple[object, ...], torch.Tensor] = {}\n")
        if ia.count(a_old)!=1: raise SystemExit(f"[{TAG}] REFUSE ia clear anchor count={ia.count(a_old)}")
        a_new=("        \"\"\"Attach QSA schedules to model metadata before graph replay.\"\"\"\n"
               "        # [q4-route-a-host-v3] bump step-gen & clear LI prep singleton (per-layer metadata independent)\n"
               "        if _Q4_ROUTEA_LPS_ON:\n"
               "            try:\n"
               "                from vllm_ascend.models.qwen4_exp import lightning_indexer as _q4_li_mod\n"
               "                _q4_li_mod._Q4_LPS_GEN = int(getattr(_q4_li_mod, \"_Q4_LPS_GEN\", 0)) + 1\n"
               "                _q4_c = getattr(_q4_li_mod, \"_Q4_LPS_CACHE\", None)\n"
               "                if _q4_c is not None:\n"
               "                    _q4_c.log_summary(_q4_li_mod._Q4_LPS_GEN)\n"
               "                    _q4_c.clear()\n"
               "            except Exception:\n"
               "                pass\n"
               "        prepared_this_step: dict[tuple[object, ...], torch.Tensor] = {}\n")
        ia=ia.replace(h_anchor, IA_HELPER+h_anchor,1).replace(a_old,a_new,1)
        compile(ia,IA,"exec"); open(IA,"w").write(ia); print(f"[{TAG}] ia -> {sha(IA)[:16]}")
    print(f"[{TAG}] NEXT arm: export Q4_QSA_ROUTE_A_HOST=1 (+ Q4_QSA_ROUTEA_LOG=1 default) + clear cache restart; window grep '[q4-route-a-host] li_prep'")
    return 0
def revert():
    for path,bak in FILES:
        b=os.path.join(BAK_DIR,bak)
        if os.path.isfile(b): shutil.copy2(b,path)
    print(f"[{TAG}] reverted li={sha(LI)[:16]} ia={sha(IA)[:16]}"); return 0
def main():
    act="status"
    for a in sys.argv[1:]:
        if a in ("--apply","--revert","--status"): act=a[2:]
        else: raise SystemExit("unknown arg "+a)
    {"apply":apply,"revert":revert,"status":status}[act](); return 0
if __name__=="__main__": sys.exit(main())
