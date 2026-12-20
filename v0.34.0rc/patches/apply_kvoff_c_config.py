#!/usr/bin/env python3
"""C Phase-1 patch (config); run inside container: --apply/--revert/--status."""
import hashlib, json, os, shutil, sys, time
ROOT = os.environ.get("Q4_KVOFF_ROOT", "/vllm-workspace")
BAK_DIR = os.environ.get("Q4_KVOFF_BAK_DIR", "/workspace/deploy/cannop_dva_backup/kvoff_c")
STATUS = os.environ.get("Q4_KVOFF_STATUS", "/workspace/deploy/kvoff_c_config_status.json")
TAG = "cannop-dva-kvoff-c-config"
FILES = [{'rel': 'vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py', 'orig_sha': '96476948a7a6533bd130dcd84692adf6d2b1ce3fbb638b989bc0e1993b6fd2af', 'marker': '_c_group_l1_block_limit', 'edits': [('from typing import TYPE_CHECKING\n', 'import os\nfrom typing import TYPE_CHECKING\n'), ('    spec = group.kv_cache_spec\n    if isinstance(spec, UniformTypeKVCacheSpecs):\n        return spec.page_size_bytes\n    return spec.page_size_bytes * len(group.layer_names)\n', '    spec = group.kv_cache_spec\n    if isinstance(spec, UniformTypeKVCacheSpecs):\n        return spec.page_size_bytes\n    return spec.page_size_bytes * len(group.layer_names)\n\n\ndef _c_group_l1_block_limit(group: "KVCacheGroupSpec") -> int | None:\n    """[q4-kvoff-c-dva] DVA17 L1-only tier limit for the QSA main attention group.\n\n    Only L1 blocks (block ids < QWEN4_QSA_DVA_HBM_BLOCKS) have device-resident bf16 QSA main\n    KV; L2 blocks live in the host DVA slab and must not be offloaded/loaded via the CPU tier.\n    Other groups (compressed full slab, GDN/PLE pools) return None (no restriction).\n    """\n    if os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") != "1":\n        return None\n    if os.environ.get("Q4_KV_OFFLOAD_C_L1_LIMIT", "1") != "1":\n        return None\n    if any(name.endswith(".attn") for name in group.layer_names):\n        n = int(os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0") or 0)\n        return n if n > 0 else None\n    return None\n'), ('            layer_names=tuple(group.layer_names),\n            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(\n                next(iter(iter_layer_specs(group.kv_cache_spec))),\n                tokens_per_block * blocks_per_chunk,\n            ),\n        )\n', '            layer_names=tuple(group.layer_names),\n            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(\n                next(iter(iter_layer_specs(group.kv_cache_spec))),\n                tokens_per_block * blocks_per_chunk,\n            ),\n            l1_block_limit=_c_group_l1_block_limit(group),\n        )\n'), ('    worker_kv_bytes_per_block = 0\n    if (\n        kv_cache_config.hisparse_host_num_blocks is None\n        and kv_cache_config.num_blocks > 0\n        and kv_cache_config.kv_cache_tensors\n    ):\n        # Scratch filtering must preserve the scheduler/worker allocation stride.\n        # Every KVCacheTensor describes placement within the same backing allocation,\n        # so its size is the total, not a per-tensor share.\n        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size\n        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks\n    elif kv_cache_config.num_blocks > 0:\n        worker_kv_bytes_per_block = sum(\n            _group_kv_bytes_per_block(group) for _, group in selected_groups\n        )\n\n', '    worker_kv_bytes_per_block = 0\n    # [q4-kvoff-f3-refs-v3] hybrid layouts: chunk bytes must equal the bytes canonical refs copy per\n    # block.  Scheduler kv_cache_config flattens UniformTypeKVCacheSpecs to the first member spec\n    # (QSA main FullAttentionSpec), so per-layer specs cannot distinguish QSA_COMPRESSED (real page\n    # 49152) from QSA main (786432) after flattening.  Use kv_cache_tensors[t].block_stride (the\n    # exact per-block store size for attention roles: r0=786432, r5=49152, private=page) for\n    # attention-like layers, and unpadded MambaSpec pages for Mamba layers (groups are uniform in\n    # spec).  Identical result on scheduler (flattened) and worker (Uniform) configs.\n    import os as _f3v3_os\n    from dataclasses import replace as _f3v3_replace\n    _f3v3_hybrid = any(\n        isinstance(group.kv_cache_spec, (MambaSpec, UniformTypeKVCacheSpecs))\n        for _, group in selected_groups\n    )\n    _f3v3_on = _f3v3_hybrid and _f3v3_os.environ.get("Q4_KV_OFFLOAD_F3_REFS", "1") == "1"\n    if (\n        kv_cache_config.hisparse_host_num_blocks is None\n        and kv_cache_config.num_blocks > 0\n        and kv_cache_config.kv_cache_tensors\n        and not _f3v3_on\n    ):\n        # Scratch filtering must preserve the scheduler/worker allocation stride.\n        # Every KVCacheTensor describes placement within the same backing allocation,\n        # so its size is the total, not a per-tensor share.\n        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size\n        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks\n    elif kv_cache_config.num_blocks > 0:\n        _f3v3_spec_by_layer = {}\n        for _f3v3_gid, _f3v3_group in selected_groups:\n            _f3v3_spec_by_layer_set = _f3v3_group.layer_names\n            for _f3v3_ln in _f3v3_spec_by_layer_set:\n                _f3v3_spec_by_layer[_f3v3_ln] = _f3v3_group.kv_cache_spec\n        _f3v3_stride_by_layer = {}\n        for _f3v3_t in kv_cache_config.kv_cache_tensors:\n            _f3v3_bs = int(getattr(_f3v3_t, "block_stride", 0) or 0)\n            if _f3v3_bs <= 0:\n                continue\n            for _f3v3_ln in getattr(_f3v3_t, "layers", ()):  # KVCacheTensor.layers\n                if _f3v3_ln in _f3v3_spec_by_layer and _f3v3_ln not in _f3v3_stride_by_layer:\n                    _f3v3_stride_by_layer[_f3v3_ln] = _f3v3_bs\n        _f3v3_total = 0\n        _f3v3_seen: set = set()\n        # [q4-kvoff-c-worker-kv-v2] iterate the registered kv_cache_tensors\' layer lists (the\n        # layers the connector actually builds canonical refs for), deduped by layer name.\n        # Attention-like: tensor block_stride is the exact per-block copy size (r0=786432,\n        # r5=49152, private=page).  Mamba: unpadded spec page (== refs sum, validated by the\n        # connector).  This avoids counting unregistered/duplicated group members (extra\n        # GDN/PLE-like layers that are not in the worker\'s canonical refs).\n        for _f3v3_t in kv_cache_config.kv_cache_tensors:\n            _f3v3_bs_t = int(getattr(_f3v3_t, "block_stride", 0) or 0)\n            for _f3v3_ln in getattr(_f3v3_t, "layers", ()):\n                if _f3v3_ln in _f3v3_seen or _f3v3_ln not in _f3v3_spec_by_layer:\n                    continue\n                _f3v3_seen.add(_f3v3_ln)\n                _f3v3_gs = _f3v3_spec_by_layer[_f3v3_ln]\n                if isinstance(_f3v3_gs, UniformTypeKVCacheSpecs):\n                    _f3v3_ls = _f3v3_gs.kv_cache_specs.get(_f3v3_ln, _f3v3_gs.first_spec)\n                else:\n                    _f3v3_ls = _f3v3_gs\n                if isinstance(_f3v3_ls, MambaSpec):\n                    _f3v3_pad = getattr(_f3v3_ls, "page_size_padded", None)\n                    _f3v3_total += (\n                        _f3v3_replace(_f3v3_ls, page_size_padded=None).page_size_bytes\n                        if _f3v3_pad is not None\n                        else _f3v3_ls.page_size_bytes\n                    )\n                    continue\n                _f3v3_bs = int(getattr(_f3v3_t, "block_stride", 0) or 0) or _f3v3_stride_by_layer.get(_f3v3_ln, 0)\n                if _f3v3_bs > 0:\n                    _f3v3_total += _f3v3_bs\n                elif isinstance(_f3v3_ls, AttentionSpec):\n                    _f3v3_total += _f3v3_ls.unpadded_page_size_bytes\n                else:\n                    _f3v3_total += getattr(\n                        _f3v3_ls, "unpadded_page_size_bytes", _f3v3_ls.page_size_bytes\n                    )\n        worker_kv_bytes_per_block = _f3v3_total\n\n')]}, {'rel': 'vllm/vllm/v1/kv_offload/config.py', 'orig_sha': '34512152db4b97318d29f50c0b3627a7fb03fef6e03db921b6834810704653ba', 'marker': 'l1_block_limit: int | None = None', 'edits': [('    # Chunks of this group the tier keeps for one request, or None when\n    # attention reaches back without a bound (a full layer).\n    sliding_window_size_in_chunks: int | None = None\n', "    # Chunks of this group the tier keeps for one request, or None when\n    # attention reaches back without a bound (a full layer).\n    sliding_window_size_in_chunks: int | None = None\n    # [q4-kvoff-c-dva] DVA17 L1-only tier: attention group's block ids must be\n    # < this limit for offload store (source) and load (dst); None = no restriction.\n    l1_block_limit: int | None = None\n")]}]


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def pth(f):
    return os.path.join(ROOT, f["rel"])


def applied(f):
    p = pth(f)
    return os.path.isfile(p) and f["marker"] in open(p).read()


def do_status():
    for f in FILES:
        p = pth(f)
        print(f"[{TAG}] {f['rel'].split('/')[-1]} applied={applied(f)} sha={sha_file(p)[:16] if os.path.isfile(p) else '-'} base={f['orig_sha'][:16]}")
    if os.path.isfile(STATUS):
        try:
            print(f"[{TAG}] status={json.load(open(STATUS))}")
        except Exception:
            pass
    return 0


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    all_applied = all(applied(f) for f in FILES)
    for f in FILES:
        p = pth(f)
        s = open(p).read()
        if applied(f):
            print(f"[{TAG}] {f['rel'].split('/')[-1]} already applied")
            continue
        h = sha_file(p)
        if h != f["orig_sha"]:
            raise SystemExit(f"[{TAG}] REFUSE {f['rel']}: sha {h[:16]} != baseline {f['orig_sha'][:16]}")
        bkp = os.path.join(BAK_DIR, f["rel"].replace("/", "__") + ".orig.py")
        if os.path.isfile(bkp):
            if sha_file(bkp) != f["orig_sha"]:
                raise SystemExit(f"[{TAG}] REFUSE: backup {bkp} sha mismatch")
        else:
            shutil.copy2(p, bkp)
            print(f"[{TAG}] backup {bkp} ({h[:16]})")
        ns = s
        for old, nnew in f["edits"]:
            c = ns.count(old)
            if c != 1:
                raise SystemExit(f"[{TAG}] patch failed {f['rel']}: anchor count={c}: {old[:60]!r}")
            ns = ns.replace(old, nnew)
        compile(ns, p, "exec")
        open(p, "w").write(ns)
        print(f"[{TAG}] patched {os.path.basename(f['rel'])} {h[:16]} -> {sha_file(p)[:16]}")
    with open(STATUS, "w") as fh:
        json.dump({"applied": all(applied(f) for f in FILES),
                   "shas": {f["rel"]: sha_file(pth(f)) for f in FILES},
                   "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1, sort_keys=True)
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_revert():
    for f in FILES:
        p = pth(f)
        bkp = os.path.join(BAK_DIR, f["rel"].replace("/", "__") + ".orig.py")
        if not os.path.isfile(bkp):
            if applied(f):
                raise SystemExit(f"[{TAG}] REFUSE: backup missing {bkp}")
            print(f"[{TAG}] {f['rel'].split('/')[-1]} already baseline")
            continue
        shutil.copy2(bkp, p)
        print(f"[{TAG}] reverted {os.path.basename(f['rel'])} -> {sha_file(p)[:16]}")
    with open(STATUS, "w") as fh:
        json.dump({"applied": False,
                   "shas": {f["rel"]: sha_file(pth(f)) for f in FILES},
                   "ts": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1, sort_keys=True)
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
