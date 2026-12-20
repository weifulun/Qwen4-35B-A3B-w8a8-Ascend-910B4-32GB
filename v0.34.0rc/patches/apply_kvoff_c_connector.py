#!/usr/bin/env python3
"""C Phase-1 patch (connector); run inside container: --apply/--revert/--status."""
import hashlib, json, os, shutil, sys, time
ROOT = os.environ.get("Q4_KVOFF_ROOT", "/vllm-workspace")
BAK_DIR = os.environ.get("Q4_KVOFF_BAK_DIR", "/workspace/deploy/cannop_dva_backup/kvoff_c")
STATUS = os.environ.get("Q4_KVOFF_STATUS", "/workspace/deploy/kvoff_c_connector_status.json")
TAG = "cannop-dva-kvoff-c-connector"
FILES = [
    dict(rel='vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/offloading_connector.py', orig_sha='c52577dfdfa922291fea669d82970c2d15d24510e334c896691d6c1973fc3da7', marker='n_eff = _c_layer_effective_num_blocks', edits=[
        ('import math\nfrom collections.abc import Sequence\n', 'import math\nimport os\nfrom collections.abc import Sequence\n'),
        ('class AscendOffloadingConnectorWorker(OffloadingConnectorWorker):', 'def _c_dva_offload_enabled() -> bool:\n    return os.environ.get("QWEN4_QSA_DVA_OFFLOAD", "0") == "1"\n\n\ndef _c_layer_effective_num_blocks(layer_spec, layer_cache, num_blocks: int) -> int:\n    """[q4-kvoff-c-dva] DVA17 tier-aware manager-block count per layer.\n\n    With DVA offload enabled, QSA main attention lives only in L1 HBM\n    (QWEN4_QSA_DVA_HBM_BLOCKS blocks; the L2 blocks are host-dva slab, not a\n    device tensor), compressed QSA uses the full device slab (num_blocks), and\n    GDN/PLE mamba pools have their own block counts.  Non-DVA runs return\n    num_blocks unchanged.\n    """\n    if not _c_dva_offload_enabled():\n        return num_blocks\n    if isinstance(layer_spec, AttentionSpec):\n        if isinstance(layer_cache, (tuple, list)):\n            n = int(os.environ.get("QWEN4_QSA_DVA_HBM_BLOCKS", "0") or 0)\n            return n if n > 0 else num_blocks\n        return num_blocks\n    if isinstance(layer_spec, MambaSpec) and isinstance(layer_cache, list):\n        if len(layer_cache) >= 2:\n            n = int(os.environ.get("QWEN4_QSA_DVA_GDN_BLOCKS", "0") or 0)\n            return n if n > 0 else num_blocks\n        n = int(os.environ.get("QWEN4_QSA_DVA_PLE_BLOCKS", "0") or 0)\n        return n if n > 0 else num_blocks\n    return num_blocks\n\n\nclass AscendOffloadingConnectorWorker(OffloadingConnectorWorker):'),
        ('                layer_spec = per_layer_specs.get(layer_name, group_spec)\n                layer_cache = kv_caches[layer_name]\n\n                if isinstance(layer_spec, AttentionSpec):\n', '                layer_spec = per_layer_specs.get(layer_name, group_spec)\n                layer_cache = kv_caches[layer_name]\n                n_eff = _c_layer_effective_num_blocks(layer_spec, layer_cache, num_blocks)\n\n                if isinstance(layer_spec, AttentionSpec):\n'),
        ('                    if isinstance(layer_cache, torch.Tensor):\n                        page_size_bytes = layer_spec.page_size_bytes\n                        element_size = layer_cache.element_size()\n                        block_stride_bytes = (\n                            layer_cache.stride(0) * element_size\n                            if layer_is_packed.get(layer_name, False)\n                            else page_size_bytes\n                        )\n                        raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(\n                            layer_cache.untyped_storage()\n                        )\n                        view = torch.as_strided(\n                            raw,\n                            (num_blocks, page_size_bytes),\n                            (block_stride_bytes, 1),\n                            layer_cache.storage_offset() * element_size,\n                        )\n                        add_view(\n                            layer_name,\n                            view,\n                            layer_spec.unpadded_page_size_bytes,\n                            mappings.get(layer_name),\n                        )\n', '                    if isinstance(layer_cache, torch.Tensor):\n                        page_size_bytes = layer_spec.page_size_bytes\n                        element_size = layer_cache.element_size()\n                        raw = torch.empty(0, dtype=torch.int8, device=layer_cache.device).set_(\n                            layer_cache.untyped_storage()\n                        )\n                        _c_off = layer_cache.storage_offset() * element_size\n                        _c_stride0 = layer_cache.stride(0) * element_size\n                        _c_nbytes = layer_cache.untyped_storage().nbytes()\n                        if _c_stride0 > 0 and _c_stride0 < page_size_bytes:\n                            # [q4-kvoff-c-coalesce] kernel-page-major single tensor (e.g. QSA_COMPRESSED:\n                            # dim0 = num_blocks*kernel_pages, row = one kernel page): coalesce sequential\n                            # unpadded kernel pages into one manager-page view.  page_size_bytes can be\n                            # padded to the main page (composite), so use unpadded_page_size_bytes.\n                            _c_page = layer_spec.unpadded_page_size_bytes\n                            if _c_page % _c_stride0:\n                                raise ValueError(\n                                    f"{layer_name}: manager page {_c_page} is not a multiple of "\n                                    f"kernel-page stride {_c_stride0}"\n                                )\n                            _c_factor = _c_page // _c_stride0\n                            if layer_cache.shape[0] < n_eff * _c_factor:\n                                raise ValueError(\n                                    "KV cache tensor has too few physical blocks: "\n                                    f"shape={tuple(layer_cache.shape)}, num_blocks={n_eff}, "\n                                    f"physical_blocks_per_manager_block={_c_factor}"\n                                )\n                            if not layer_cache[0].is_contiguous():\n                                raise ValueError(\n                                    f"{layer_name}: kernel page is not contiguous; cannot coalesce manager view"\n                                )\n                            if _c_off + n_eff * _c_page > _c_nbytes:\n                                raise ValueError(\n                                    f"{layer_name}: manager view exceeds storage: offset={_c_off}, "\n                                    f"num_blocks={n_eff}, page={_c_page}, storage={_c_nbytes}"\n                                )\n                            block_stride_bytes = _c_page\n                            page_size_bytes = _c_page\n                        else:\n                            block_stride_bytes = (\n                                _c_stride0\n                                if layer_is_packed.get(layer_name, False)\n                                else page_size_bytes\n                            )\n                            if _c_off + n_eff * block_stride_bytes > _c_nbytes:\n                                raise ValueError(\n                                    f"{layer_name}: block view exceeds storage: offset={_c_off}, "\n                                    f"num_blocks={n_eff}, stride={block_stride_bytes}, storage={_c_nbytes}"\n                                )\n                        view = torch.as_strided(\n                            raw,\n                            (n_eff, page_size_bytes),\n                            (block_stride_bytes, 1),\n                            _c_off,\n                        )\n                        add_view(\n                            layer_name,\n                            view,\n                            layer_spec.unpadded_page_size_bytes,\n                            mappings.get(layer_name),\n                        )\n'),
        ('                        views = _canonicalize_split_cache(\n                            layer_cache,\n                            num_blocks,\n                            layer_spec.unpadded_page_size_bytes,\n                        )\n', '                        views = _canonicalize_split_cache(\n                            layer_cache,\n                            n_eff,\n                            layer_spec.unpadded_page_size_bytes,\n                        )\n'),
        ('                    for view, copy_size_bytes in _canonicalize_split_cache(\n                        layer_cache,\n                        num_blocks,\n                        unpadded_page_size_bytes,\n                    ):\n', '                    for view, copy_size_bytes in _canonicalize_split_cache(\n                        layer_cache,\n                        n_eff,\n                        unpadded_page_size_bytes,\n                    ):\n'),
    ]),
]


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
