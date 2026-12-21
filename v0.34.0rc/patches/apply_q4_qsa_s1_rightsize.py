#!/usr/bin/env python3
"""Round-9K S1 right-size (env-gated Q4_QSA_S1_RIGHTSIZE=1; default 0=orig).
Plugin qsa_dva_plugin.py:
  S1a gdn_hbm_blocks(): 700 (env Q4_QSA_S1_GDN_BLOCKS; c32 typical 21/req*32=672; worst-case 24/req*32=768 -> use 768 if prefix-hit; see audit)
  S1b ple_hbm_blocks(): 256 (env Q4_QSA_S1_PLE_BLOCKS; 1 manager max 8/req*32=256 exact)
  S1c max_scratch_rows(): 192 (env Q4_QSA_S1_SCRATCH_ROWS) + scratch MB override 496 (env Q4_QSA_S1_SCRATCH_MB)
       -> 640->496MiB (-0.141GiB) NOT 384: 384 requires rows<=142, but c32 verify rows=32*6=192 needs rows>=192.
  S1d r4 right-size: NOT in this apply (needs scheduler raw-group block-id remap; circular_qsa_slot_mapping uses block_table[:,0]
       physical block id; modulo collides; M/H, defer/P2).
Usage: python3 apply_q4_qsa_s1_rightsize.py --apply|--revert|--status
"""
import hashlib, os, shutil, sys
TARGET = os.environ.get("Q4_DVA_PLUGIN_PATH", "/opt/qsa_dva/qsa_dva_plugin.py")
CONN = os.environ.get("Q4_OFFLOAD_CONNECTOR_PATH", "/vllm-workspace/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py")
BAK_DIR = os.environ.get("Q4_S1_BAK_DIR", "/workspace/deploy/cannopqsa_backup/s1_rightsize")
TAG = "q4-qsa-s1-rightsize"; MARK = "[q4-qsa-s1-rightsize]"
CMARK = "[q4-qsa-s1-connector]"
CONN_HELPER = '# [q4-qsa-s1-connector] source-level pool sizes for offload connector (mirror plugin getters; S1/S1e; explicit env override)\ndef _q4_s1_conn_num_blocks(kind: str) -> int:\n    try:\n        import sys as _sys\n        _qp = _sys.modules.get("qsa_dva_plugin")\n        if _qp is not None:\n            _fn = {"l1": "hbm_l1_blocks", "gdn": "gdn_hbm_blocks", "ple": "ple_hbm_blocks"}[kind]\n            if hasattr(_qp, _fn):\n                return max(0, int(getattr(_qp, _fn)()))\n    except Exception:\n        pass\n    try:\n        if kind in ("gdn", "ple"):\n            if os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1":\n                if kind == "gdn":\n                    return max(0, int(os.environ.get("Q4_QSA_S1_GDN_BLOCKS", "768")))\n                return max(0, int(os.environ.get("Q4_QSA_S1_PLE_BLOCKS", "288")))\n            if kind == "gdn":\n                return max(0, int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "0") or 0))\n            return max(0, int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "0") or 0))\n        raw = os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0").strip().lower()\n        if os.environ.get("Q4_QSA_S1E_AUTO_L1", "0") == "1":\n            if raw and raw != "auto":\n                return max(0, int(raw))\n            s1 = os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1"\n            gdn = int(os.environ.get("Q4_QSA_S1_GDN_BLOCKS", "768")) if s1 else int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "864"))\n            ple = int(os.environ.get("Q4_QSA_S1_PLE_BLOCKS", "288")) if s1 else int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "512"))\n            scr = int(os.environ.get("Q4_QSA_S1_SCRATCH_MB", "448")) if s1 else int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", "640"))\n            reclaim = (864 - gdn) * 10 * 147456 + (512 - ple) * 229376 + (640 - scr) * 1024 * 1024\n            return 800 + max(0, int(reclaim) // 9229176)\n        if not raw or raw == "auto":\n            return 0\n        return max(0, int(raw))\n    except Exception:\n        return 0\n\n\n'
CONN_ANCHOR = 'def _c_layer_effective_num_blocks(layer_spec, layer_cache, num_blocks: int) -> int:\n'
CONN_EDITS = [('            n = int(os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0") or 0)\n', '            n = _q4_s1_conn_num_blocks("l1")\n'), ('            n = int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "0") or 0)\n', '            n = _q4_s1_conn_num_blocks("gdn")\n'), ('        n = int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "0") or 0)\n', '        n = _q4_s1_conn_num_blocks("ple")\n')]
CFG = os.environ.get("Q4_KV_OFFLOAD_CONFIG_PATH", "/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py")
CFG_ANCHOR = 'def _c_group_l1_block_limit(group: "KVCacheGroupSpec") -> int | None:\n'
CFG_EDIT_OLD = '        n = int(os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0") or 0)\n'
CFG_EDIT_NEW = '        n = _q4_s1_conn_num_blocks("l1")\n'


def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
def applied(): return MARK in open(TARGET).read() and CMARK in open(CONN).read() and CMARK in open(CFG).read()
def conn_apply():
    c = open(CONN).read()
    if CMARK in c: return
    if c.count(CONN_ANCHOR) != 1: raise SystemExit(f"[{TAG}] REFUSE connector anchor count={c.count(CONN_ANCHOR)}")
    for old, new in CONN_EDITS:
        if c.count(old) != 1: raise SystemExit(f"[{TAG}] REFUSE connector edit count={c.count(old)}: {old.strip()[:40]}")
        c = c.replace(old, new, 1)
    c = c.replace(CONN_ANCHOR, CONN_HELPER + CONN_ANCHOR, 1)
    compile(c, CONN, "exec"); open(CONN, "w").write(c); print(f"[{TAG}] connector -> {sha(CONN)[:16]}")


def cfg_apply():
    c = open(CFG).read()
    if CMARK in c: return
    if c.count(CFG_ANCHOR) != 1: raise SystemExit(f"[{TAG}] REFUSE cfg anchor count={c.count(CFG_ANCHOR)}")
    if c.count(CFG_EDIT_OLD) != 1: raise SystemExit(f"[{TAG}] REFUSE cfg edit count={c.count(CFG_EDIT_OLD)}")
    c = c.replace(CFG_EDIT_OLD, CFG_EDIT_NEW, 1).replace(CFG_ANCHOR, CONN_HELPER + CFG_ANCHOR, 1)
    compile(c, CFG, "exec"); open(CFG, "w").write(c); print(f"[{TAG}] config -> {sha(CFG)[:16]}")
def status():
    print(f"[{TAG}] applied={applied()} sha={sha(TARGET)[:16]} S1={os.environ.get('Q4_QSA_S1_RIGHTSIZE','<0>')} "
          f"GDN={os.environ.get('Q4_QSA_S1_GDN_BLOCKS','768')} PLE={os.environ.get('Q4_QSA_S1_PLE_BLOCKS','288')} "
          f"SCR_ROWS={os.environ.get('Q4_QSA_S1_SCRATCH_ROWS','192')} SCR_MB={os.environ.get('Q4_QSA_S1_SCRATCH_MB','448')}")
def apply():
    if applied():
        print(f"[{TAG}] already applied sha={sha(TARGET)[:16]}"); return 0
    os.makedirs(BAK_DIR, exist_ok=True); b=os.path.join(BAK_DIR,"qsa_dva_plugin.orig_s1_rightsize.py")
    if not os.path.isfile(b): shutil.copy2(TARGET,b)
    cb=os.path.join(BAK_DIR,"offloading_connector.orig_s1_rightsize.py")
    if not os.path.isfile(cb): shutil.copy2(CONN,cb)
    cfgb=os.path.join(BAK_DIR,"offloading_config.orig_s1_rightsize.py")
    if not os.path.isfile(cfgb): shutil.copy2(CFG,cfgb)
    s=open(TARGET).read()
    old_gdn='''def gdn_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "384"))
'''
    new_gdn='''def gdn_hbm_blocks() -> int:
    # [q4-qsa-s1-rightsize] S1a: GDN 864->768 SAFE (worst 24/req*32=768; typical 21/req*32=672 margin 96; aggressive env override 704)
    if os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1":
        return int(os.environ.get("Q4_QSA_S1_GDN_BLOCKS", "768"))
    return int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "384"))
'''
    old_ple='''def ple_hbm_blocks() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "1024"))
'''
    new_ple='''def ple_hbm_blocks() -> int:
    # [q4-qsa-s1-rightsize] S1b: PLE 512->288 SAFE (max 8/req*32=256 + align prefix-cached margin; aggressive env override 256)
    if os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1":
        return int(os.environ.get("Q4_QSA_S1_PLE_BLOCKS", "288"))
    return int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "1024"))
'''
    old_rows='''def max_scratch_rows() -> int:
    return int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_ROWS", "256"))
'''
    new_rows='''def max_scratch_rows() -> int:
    # [q4-qsa-s1-rightsize] S1c: scratch rows 256->192 (c32 verify rows=192); with MB 496
    if os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1":
        return int(os.environ.get("Q4_QSA_S1_SCRATCH_ROWS", "192"))
    return int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_ROWS", "256"))


def _q4_s1_scratch_mb(default_mb: int) -> int:
    # [q4-qsa-s1-rightsize] S1c: 640->448 MiB (rows 192 -> scratch ~408MiB; 384 unsafe)
    if os.environ.get("Q4_QSA_S1_RIGHTSIZE", "0") == "1":
        return int(os.environ.get("Q4_QSA_S1_SCRATCH_MB", "448"))
    return int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", str(default_mb)))
'''
    old_scr='int(os.environ.get("QWEN4_QSA_DVA_SCRATCH_MB", str(default_scratch_mb))) * 1024 * 1024'
    new_scr='_q4_s1_scratch_mb(default_scratch_mb) * 1024 * 1024'
    for name,old,new,cnt in (("gdn",old_gdn,new_gdn,1),("ple",old_ple,new_ple,1),("rows",old_rows,new_rows,1),("scr",old_scr,new_scr,2)):
        c=s.count(old)
        if c!=cnt: raise SystemExit(f"[{TAG}] REFUSE {name} anchor count={c} != {cnt}")
    s=s.replace(old_gdn,new_gdn,1).replace(old_ple,new_ple,1).replace(old_rows,new_rows,1).replace(old_scr,new_scr)
    compile(s,TARGET,"exec"); open(TARGET,"w").write(s)
    print(f"[{TAG}] plugin -> {sha(TARGET)[:16]}")
    conn_apply()
    cfg_apply()
    print(f"[{TAG}] NEXT arm: start export Q4_QSA_S1_RIGHTSIZE=1 (+ clear cache restart); default GDN=768/PLE=288/ROWS=192/MB=448 (SAFE; aggressive env GDN704/PLE256)")
    return 0
def revert():
    b=os.path.join(BAK_DIR,"qsa_dva_plugin.orig_s1_rightsize.py")
    if os.path.isfile(b): shutil.copy2(b,TARGET)
    cb=os.path.join(BAK_DIR,"offloading_connector.orig_s1_rightsize.py")
    if os.path.isfile(cb): shutil.copy2(cb,CONN)
    cfgb=os.path.join(BAK_DIR,"offloading_config.orig_s1_rightsize.py")
    if os.path.isfile(cfgb): shutil.copy2(cfgb,CFG)
    print(f"[{TAG}] reverted sha={sha(TARGET)[:16]} conn={sha(CONN)[:16]}"); return 0
def main():
    act="status"
    for a in sys.argv[1:]:
        if a in ("--apply","--revert","--status"): act=a[2:]
        else: raise SystemExit("unknown arg "+a)
    {"apply":apply,"revert":revert,"status":status}[act](); return 0
if __name__=="__main__": sys.exit(main())
