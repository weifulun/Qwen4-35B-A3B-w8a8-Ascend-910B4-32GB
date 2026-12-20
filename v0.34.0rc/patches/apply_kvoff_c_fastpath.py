#!/usr/bin/env python3
"""Round-6 A1: env-gated fast path for QSA/PLE layerwise connector hooks.
Target: vllm_ascend/attention/utils.py (base sha bb3f09c30f23cee4...).
OffloadingConnector's wait_for_layer_load/save_kv_layer are no-ops and it has
no on_kv_cache_written, so skip the per-layer connector branch when an
OffloadingConnector (or AscendOffloadingConnector) is active.
Env: Q4_KV_OFFLOAD_C_FASTPATH=1 (default; 0 restores old path).
Run inside container: python3 apply_kvoff_c_fastpath.py --apply|--revert|--status
"""
import hashlib, json, os, shutil, sys, time
TARGET = os.environ.get("Q4_KVOFF_C_UTILS_TARGET",
    "/vllm-workspace/vllm-ascend/vllm_ascend/attention/utils.py")
BAK_DIR = os.environ.get("Q4_KVOFF_C_BAK_DIR", "/workspace/deploy/cannopqsa_backup/kvoff_c_fastpath")
TAG = "q4-kvoff-c-fastpath-hooks"
MARKER = "_q4_kvoff_c_skip_layer_hooks"
ORIG_SHA = "bb3f09c30f23cee4f3e69f9245bdf2715d83743fdb667cff6fa61d9d867e379e"
HELPER = '''# [q4-kvoff-c-fastpath-hooks] Skip layerwise connector hooks for non-layerwise
# connectors (native OffloadingConnector/AscendOffloadingConnector): their
# wait_for_layer_load/save_kv_layer are no-ops and on_kv_cache_written is
# absent, so the per-layer branch only adds host overhead when offloading
# metadata is present.  Env-gated for clean A/B (Q4_KV_OFFLOAD_C_FASTPATH=0
# restores the old path exactly).
_q4_kvoff_c_skip_layer_hooks_cache: bool | None = None


def _q4_kvoff_c_skip_layer_hooks() -> bool:
    global _q4_kvoff_c_skip_layer_hooks_cache
    if os.environ.get("Q4_KV_OFFLOAD_C_FASTPATH", "1") != "1":
        return False
    if _q4_kvoff_c_skip_layer_hooks_cache is not None:
        return _q4_kvoff_c_skip_layer_hooks_cache
    if not has_kv_transfer_group():
        return False
    try:
        connector = get_kv_transfer_group()
    except Exception:
        return False
    if connector is None:
        return False
    mro_names = [cls.__name__ for cls in connector.__class__.__mro__]
    if "OffloadingConnector" not in mro_names:
        return False
    if getattr(connector, "supports_layerwise_kv_hooks", False) is True:
        return False
    if getattr(connector, "sub_connectors", ()):
        return False
    _q4_kvoff_c_skip_layer_hooks_cache = True
    return True


'''
PAIRS = [
("def wait_for_kv_layer_from_connector(layer_name: str):\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n",
 "def wait_for_kv_layer_from_connector(layer_name: str):\n    if _q4_kvoff_c_skip_layer_hooks():\n        return\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n"),
("def maybe_save_kv_layer_to_connector(\n    layer_name: str,\n    kv_cache_layer: list[torch.Tensor],\n):\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n",
 "def maybe_save_kv_layer_to_connector(\n    layer_name: str,\n    kv_cache_layer: list[torch.Tensor],\n):\n    if _q4_kvoff_c_skip_layer_hooks():\n        return\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n"),
('    notification at scatter time. Other connectors can omit the hook.\n    """\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n',
 '    notification at scatter time. Other connectors can omit the hook.\n    """\n    if _q4_kvoff_c_skip_layer_hooks():\n        return\n    if not has_kv_transfer_group() or not is_v1_kv_transfer_group():\n'),
]


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def applied():
    return MARKER in open(TARGET).read()


def do_status():
    print(f"[{TAG}] applied={applied()} sha={sha_file(TARGET)[:16]} base={ORIG_SHA[:16]}")
    return 0


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    s = open(TARGET).read()
    if applied():
        print(f"[{TAG}] already applied sha={sha_file(TARGET)[:16]}")
        return 0
    h = sha_file(TARGET)
    if h != ORIG_SHA:
        raise SystemExit(f"[{TAG}] REFUSE: sha {h[:16]} != expected {ORIG_SHA[:16]}")
    bkp = os.path.join(BAK_DIR, "utils.py.orig")
    if os.path.isfile(bkp) and sha_file(bkp) != ORIG_SHA:
        raise SystemExit(f"[{TAG}] REFUSE: backup mismatch")
    if not os.path.isfile(bkp):
        shutil.copy2(TARGET, bkp)
        print(f"[{TAG}] backup {bkp}")
    ns = s.replace("import enum\n", "import enum\nimport os\n", 1)
    anchor = "def wait_for_kv_layer_from_connector(layer_name: str):\n"
    if ns.count(anchor) != 1:
        raise SystemExit(f"[{TAG}] anchor count={ns.count(anchor)}")
    ns = ns.replace(anchor, HELPER + anchor, 1)
    for old, new in PAIRS:
        if ns.count(old) != 1:
            raise SystemExit(f"[{TAG}] edit anchor count={ns.count(old)} for {old[:40]!r}")
        ns = ns.replace(old, new, 1)
    compile(ns, TARGET, "exec")
    open(TARGET, "w").write(ns)
    print(f"[{TAG}] patched {h[:16]} -> {sha_file(TARGET)[:16]}")
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_revert():
    bkp = os.path.join(BAK_DIR, "utils.py.orig")
    if not os.path.isfile(bkp):
        if applied():
            raise SystemExit(f"[{TAG}] REFUSE: backup missing {bkp}")
        print(f"[{TAG}] already baseline")
        return 0
    shutil.copy2(bkp, TARGET)
    print(f"[{TAG}] reverted utils.py -> {sha_file(TARGET)[:16]}")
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
