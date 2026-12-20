#!/usr/bin/env python3
"""C Phase-1 patch (plugin): DVA offload hooks; run inside container: --apply/--revert/--status.

Target: /opt/qsa_dva/qsa_dva_plugin.py (container writable layer; imported by vllm-ascend patch init).
"""
import hashlib, json, os, shutil, sys, time
PLUGIN = os.environ.get("Q4_KVOFF_PLUGIN_PATH", "/opt/qsa_dva/qsa_dva_plugin.py")
BAK_DIR = os.environ.get("Q4_KVOFF_BAK_DIR", "/workspace/deploy/cannop_dva_backup/kvoff_c")
STATUS = os.environ.get("Q4_KVOFF_STATUS", "/workspace/deploy/kvoff_c_plugin_status.json")
TAG = "cannop-dva-kvoff-c-plugin"
MARKER = "qsa_dva_l1_free_reservable"
ORIG_SHA = '92fe0e8eb2af5c28842fefd75511f8345fec9d494057f94267e7161676ed3058'
EDITS = [
    ('def is_enabled() -> bool:\n    return os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") == "1"\n', 'def is_enabled() -> bool:\n    return os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") == "1"\n\n\n# [q4-kvoff-c-dva] native KV-offload CPU-tier hooks (L1-only tier for DVA17).\n_Q4_KV_OFFLOAD_C_STATE: dict = {"qsa_pool": None, "l1_blocks": 0}\n\n\ndef qsa_dva_l1_blocks() -> int:\n    """Number of QSA manager blocks resident in L1 HBM (offload-eligible device blocks)."""\n    if not is_enabled():\n        return 0\n    try:\n        return max(0, int(os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0") or 0))\n    except Exception:\n        return 0\n\n\ndef qsa_dva_l1_free_reservable() -> int:\n    """Currently allocatable free QSA blocks with block_id < L1 limit.\n\n    DVA\'s coordinator already wraps the QSA pool free queue with TieredFreeBlockQueue,\n    which hands out L1 blocks first; the offload scheduler caps load hits to this count,\n    so every newly allocated hit block is an L1 block (bf16 QSA main, offload-safe).\n    """\n    pool = _Q4_KV_OFFLOAD_C_STATE.get("qsa_pool")\n    if pool is None:\n        return 0\n    fq = getattr(pool, "free_block_queue", None)\n    if fq is None:\n        return 0\n    l1 = getattr(fq, "l1", None)\n    if l1 is not None and hasattr(l1, "num_free_blocks"):\n        return int(l1.num_free_blocks)\n    cut = int(_Q4_KV_OFFLOAD_C_STATE.get("l1_blocks", 0) or 0)\n    try:\n        return sum(1 for b in fq.get_all_free_blocks() if b.block_id < cut)\n    except Exception:\n        return 0\n\n\ndef qsa_dva_reserve_l1(n: int):\n    """Bookkeeping no-op: TieredFreeBlockQueue allocates L1 first after the scheduler caps\n    load hits by qsa_dva_l1_free_reservable(); no per-id reservation is required."""\n    return ()\n\n\ndef qsa_dva_release_l1(ids) -> None:\n    return None\n\n\ndef mark_offload_load_request(req_id) -> None:\n    _Q4_KV_OFFLOAD_C_STATE.setdefault("load_reqs", set()).add(req_id)\n\n\ndef unmark_offload_load_request(req_id) -> None:\n    s = _Q4_KV_OFFLOAD_C_STATE.get("load_reqs")\n    if s is not None:\n        s.discard(req_id)\n'),
    ('        eff_l1 = min(hbm_l1_blocks(), bp.num_gpu_blocks)\n', '        eff_l1 = min(hbm_l1_blocks(), bp.num_gpu_blocks)\n        # [q4-kvoff-c-dva] publish QSA pool + L1 tier size for offload load gating\n        _Q4_KV_OFFLOAD_C_STATE["qsa_pool"] = bp\n        _Q4_KV_OFFLOAD_C_STATE["l1_blocks"] = eff_l1\n'),
]


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def do_status():
    p = PLUGIN
    print(f"[{TAG}] plugin applied={applied()} sha={sha_file(p)[:16] if os.path.isfile(p) else '-'} base={ORIG_SHA[:16]}")
    if os.path.isfile(STATUS):
        try:
            print(f"[{TAG}] status={json.load(open(STATUS))}")
        except Exception:
            pass
    return 0


def applied():
    return os.path.isfile(PLUGIN) and MARKER in open(PLUGIN).read()


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    p = PLUGIN
    s = open(p).read()
    if applied():
        print(f"[{TAG}] plugin already applied sha={sha_file(p)[:16]}")
        return 0
    h = sha_file(p)
    if h != ORIG_SHA:
        raise SystemExit(f"[{TAG}] REFUSE: plugin sha {h[:16]} != baseline {ORIG_SHA[:16]}")
    bkp = os.path.join(BAK_DIR, "qsa_dva_plugin.py.orig.py")
    if os.path.isfile(bkp):
        if sha_file(bkp) != ORIG_SHA:
            raise SystemExit(f"[{TAG}] REFUSE: backup {bkp} sha mismatch")
    else:
        shutil.copy2(p, bkp)
        print(f"[{TAG}] backup {bkp} ({h[:16]})")
    ns = s
    for old, new in EDITS:
        c = ns.count(old)
        if c != 1:
            raise SystemExit(f"[{TAG}] patch failed: anchor count={c}: {old[:60]!r}")
        ns = ns.replace(old, new)
    compile(ns, p, "exec")
    open(p, "w").write(ns)
    nh = sha_file(p)
    with open(STATUS, "w") as fh:
        json.dump({"applied": True, "orig": ORIG_SHA, "new": nh, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1, sort_keys=True)
    print(f"[{TAG}] patched qsa_dva_plugin.py {h[:16]} -> {nh[:16]}")
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_revert():
    p = PLUGIN
    bkp = os.path.join(BAK_DIR, "qsa_dva_plugin.py.orig.py")
    if not os.path.isfile(bkp):
        if applied():
            raise SystemExit(f"[{TAG}] REFUSE: backup missing {bkp}")
        print(f"[{TAG}] plugin already baseline")
        return 0
    shutil.copy2(bkp, p)
    with open(STATUS, "w") as fh:
        json.dump({"applied": False, "restored": sha_file(p), "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1, sort_keys=True)
    print(f"[{TAG}] reverted qsa_dva_plugin.py -> {sha_file(p)[:16]}")
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")
    return 0


def main():
    act = "status"
    for a in sys.argv[1:]:
        if a in ("--apply", "--revert", "--status"):
            act = a[2:]
        else:
            raise SystemExit("unknown arg " + a)
    return {"apply": do_apply, "revert": do_revert, "status": do_status}[act]()


if __name__ == "__main__":
    sys.exit(main())
