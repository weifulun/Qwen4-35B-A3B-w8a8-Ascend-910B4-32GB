#!/usr/bin/env python3
"""Optional clean-up: strip the one-shot [q4-kvoff-c-debug] block from offloading/config.py
(current 58b9401e, keeps F3 raw-Mamba fix). --apply -> clean sha; --revert -> 58b9401e."""
import hashlib, os, shutil, sys
TARGET = os.environ.get("Q4_KVOFF_TARGET", "/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py")
BAK_DIR = os.environ.get("Q4_KVOFF_BAK_DIR", "/workspace/deploy/cannop_dva_backup/kvoff_c")
BASENAME = "config.py"
TAG = "cannop-dva-kvoff-c-config-clean"
MARKER = "q4-kvoff-c-debug"
ORIG_SHA = '58b9401e677bc54987e0dca22e3ebe4767f7507e5a17fe818b4e1331847f8be9'
CLEAN_SHA = '2a7261c10181a360c9f805b7166a45006f5dbe2b3a6637b2ef95133af471131f'
OLD = '        # [q4-kvoff-c-debug] one-shot breakdown (debug only; no behavior change)\n        try:\n            import logging as _q4dbg_logging\n            import sys as _q4dbg_sys0\n            print("[q4-kvoff-c-debug] ENTER pid=%s" % __import__("os").getpid(), file=_q4dbg_sys0.stderr, flush=True)\n            _q4dbg_lines = []\n            _q4dbg_worker_like = any(\n                isinstance(_g.kv_cache_spec, UniformTypeKVCacheSpecs)\n                for _, _g in selected_groups\n            )\n            _q4dbg_lines.append(\n                f"state={\'worker/Uniform\' if _q4dbg_worker_like else \'scheduler/flat\'} "\n                f"num_blocks={kv_cache_config.num_blocks} selected_groups={len(selected_groups)} "\n                f"selected_layers={len(_f3v3_spec_by_layer)} tensors={len(kv_cache_config.kv_cache_tensors)} "\n                f"total={_f3v3_total}"\n            )\n            _q4dbg_lines.append(\n                "groups=" + "; ".join(\n                    f"{gid}:{type(g.kv_cache_spec).__name__}[{len(g.layer_names)}]:"\n                    + ",".join(g.layer_names[:2]) + ("..." if len(g.layer_names) > 2 else "")\n                    for gid, g in [(gid, g) for gid, g in selected_groups]\n                )\n            )\n            _q4dbg_added = 0\n            _q4dbg_seen_cnt = 0\n            _q4dbg_seen = set()\n            for _t in kv_cache_config.kv_cache_tensors:\n                _bs = int(getattr(_t, "block_stride", 0) or 0)\n                _tlays = list(getattr(_t, "layers", ()))\n                _q4dbg_lines.append(\n                    f"tensor stride={_bs} n_layers={len(_tlays)} layers=" + ",".join(_tlays)\n                )\n                for _ln in _tlays:\n                    if _ln in _q4dbg_seen:\n                        _q4dbg_lines.append(f"  layer {_ln} SKIP(dup)")\n                        continue\n                    if _ln not in _f3v3_spec_by_layer:\n                        _q4dbg_lines.append(f"  layer {_ln} SKIP(not-selected)")\n                        continue\n                    _q4dbg_seen_cnt += 1\n                    _q4dbg_seen.add(_ln)\n                    _gs = _f3v3_spec_by_layer[_ln]\n                    if isinstance(_gs, UniformTypeKVCacheSpecs):\n                        _ls = _gs.kv_cache_specs.get(_ln, _gs.first_spec)\n                        _gsk = "Uniform"\n                    else:\n                        _ls = _gs\n                        _gsk = "flat"\n                    if isinstance(_ls, MambaSpec):\n                        _pad = getattr(_ls, "page_size_padded", None)\n                        _val = (\n                            _f3v3_replace(_ls, page_size_padded=None).page_size_bytes\n                            if _pad is not None else _ls.page_size_bytes\n                        )\n                        _kind = f"MAMBA_SPEC(pad={_pad})"\n                    else:\n                        _b = _bs or _f3v3_stride_by_layer.get(_ln, 0)\n                        if _b > 0:\n                            _val = _b\n                            _kind = "ATTN_STRIDE"\n                        elif isinstance(_ls, AttentionSpec):\n                            _val = _ls.unpadded_page_size_bytes\n                            _kind = "ATTN_UNPADDED"\n                        else:\n                            _val = getattr(_ls, "unpadded_page_size_bytes", _ls.page_size_bytes)\n                            _kind = "ELSE"\n                    _q4dbg_added += _val\n                    _q4dbg_lines.append(\n                        f"  layer {_ln} group_spec={_gsk}/{type(_gs).__name__} "\n                        f"layer_spec={type(_ls).__name__} kind={_kind} "\n                        f"page={getattr(_ls,\'page_size_bytes\',None)} "\n                        f"unpadded={getattr(_ls,\'unpadded_page_size_bytes\',None)} "\n                        f"add={_val} running={_q4dbg_added}"\n                    )\n            _q4dbg_lines.append(f"sum_added={_q4dbg_added} seen={_q4dbg_seen_cnt} total={_f3v3_total}")\n            _q4dbg_text = "[q4-kvoff-c-debug] pid=%s\\n%s" % (\n                __import__("os").getpid(), "\\n".join(_q4dbg_lines)\n            )\n            try:\n                _q4dbg_logging.getLogger("vllm.kv_offload_c_debug").warning(\n                    "[q4-kvoff-c-debug] pid=%s\\n%s", __import__("os").getpid(), "\\n".join(_q4dbg_lines)\n                )\n            except Exception:\n                pass\n            try:\n                import sys as _q4dbg_sys\n                print(_q4dbg_text, file=_q4dbg_sys.stderr, flush=True)\n            except Exception:\n                pass\n        except Exception:\n            try:\n                import traceback as _q4dbg_tb\n                import sys as _q4dbg_sys2\n                print("[q4-kvoff-c-debug] DEBUG-ERROR " + _q4dbg_tb.format_exc(), file=_q4dbg_sys2.stderr, flush=True)\n            except Exception:\n                pass\n'
NEW = ''

def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def applied():
    return ("q4-kvoff-c-debug" not in open(TARGET).read()) and (sha_file(TARGET) == CLEAN_SHA)

def do_status():
    print(f"[{TAG}] applied={applied()} sha={sha_file(TARGET)[:16]} orig={ORIG_SHA[:16]} clean={CLEAN_SHA[:16]}")
    return 0

def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    s = open(TARGET).read()
    if applied():
        print(f"[{TAG}] already clean sha={sha_file(TARGET)[:16]}")
        return 0
    h = sha_file(TARGET)
    if h != ORIG_SHA:
        raise SystemExit(f"[{TAG}] REFUSE sha {h[:16]} != expected {ORIG_SHA[:16]}")
    bkp = os.path.join(BAK_DIR, BASENAME + ".orig_clean.py")
    if os.path.isfile(bkp):
        if sha_file(bkp) != ORIG_SHA:
            raise SystemExit(f"[{TAG}] REFUSE backup {bkp} mismatch")
    else:
        shutil.copy2(TARGET, bkp)
        print(f"[{TAG}] backup {bkp} ({h[:16]})")
    if s.count(OLD) != 1:
        raise SystemExit(f"[{TAG}] patch failed anchor count={s.count(OLD)}")
    ns = s.replace(OLD, NEW)
    compile(ns, TARGET, "exec")
    open(TARGET, "w").write(ns)
    nh = sha_file(TARGET)
    print(f"[{TAG}] patched {h[:16]} -> {nh[:16]} (expect clean {CLEAN_SHA[:16]})")
    if nh != CLEAN_SHA:
        raise SystemExit(f"[{TAG}] clean sha mismatch {nh[:16]} != {CLEAN_SHA[:16]}")
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")
    return 0

def do_revert():
    bkp = os.path.join(BAK_DIR, BASENAME + ".orig_clean.py")
    if not os.path.isfile(bkp):
        if applied():
            raise SystemExit(f"[{TAG}] REFUSE backup missing {bkp}")
        print(f"[{TAG}] already baseline")
        return 0
    shutil.copy2(bkp, TARGET)
    print(f"[{TAG}] reverted {BASENAME} -> {sha_file(TARGET)[:16]}")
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
