#!/usr/bin/env python3
"""opt2 cannop-dva: DVA prefill union-batch L1-probe hoist (TTFT host-only, plugin-only).

Problem (TTFT prefill host, 109/110):
  _run_dva_union_batch() re-computes two device->host probes on EVERY QSA layer:
      max_sl    = int(prepared.seq_lens.max().item())
      all_l1    = int(block_table[:, :used_cols].max().item()) < info.hbm_phys_pages
  prepared (QSAUnionPreparedBatch) is built once per prefill step in
  prepare_qsa_union_batches() and shared by all 10 QSA layers, so layers 2..10 repeat the
  identical two D2H syncs (20 syncs per prefill instead of 2).  The `.item()` waits block the
  host until pending device work completes, serializing host/device across layers.

Patch (this file, /opt/qsa_dva/qsa_dva_plugin.py only; no upstream / C++ / op / graph change):
  * add `_q4_dva_union_l1_flags(info, prepared)` caching (max_sl, used_cols, all_l1) by
    prepared object identity + DVA L1 geometry (bounded dict, 16 entries);
  * in `_run_dva_union_batch` use the hoisted tuple when `Q4_DVA_UNION_HOIST` != "0"
    (default ON once patched; set Q4_DVA_UNION_HOIST=0 to fall back to the legacy inline code);
  * legacy inline expressions are kept as the else-branch (exact same formula).

No ops ownership / graph / semantics change -> P0a (splitting-ops)禁区 untouched.
Backups: /opt/qsa_dva/backup_cannop_dva/qsa_dva_plugin.orig_hoist.py (+ mirror)
Status:   /opt/qsa_dva/backup_cannop_dva/status_hoist.json
Restart (infra2): rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8
(container must NOT be recreated).

Usage: python3 apply_q4_dva_union_hoist.py [--apply|--revert|--status]
"""
import glob
import hashlib
import json
import os
import shutil
import sys
import time

TAG = "cannop-dva-union-hoist"
ROOT = os.environ.get("Q4_DVA_ROOT", "/opt/qsa_dva")
PLUGIN = os.path.join(ROOT, "qsa_dva_plugin.py")
BAK_DIR = os.path.join(ROOT, "backup_cannop_dva")
BAK = os.path.join(BAK_DIR, "qsa_dva_plugin.orig_hoist.py")
WS_BAK = os.environ.get("Q4_DVA_WS_BAK", "/workspace/deploy/cannop_dva_backup")
STATUS_JSON = os.path.join(BAK_DIR, "status_hoist.json")
MARKER = "[q4-dva-union-hoist]"
HELPER_NAME = "_q4_dva_union_l1_flags"
MARKER2 = "[q4-dva-union-skipzero]"
HELPER2_NAME = "_q4_dva_plan_covers_rows"

HELPER_BLOCK = '''# [q4-dva-union-hoist] hoist the per-layer union-batch L1 probes to once per prepared batch.
_Q4_DVA_UNION_L1_CACHE: dict[tuple[object, ...], tuple[object, int, int, bool]] = {}


def _q4_dva_union_l1_flags(info: Any, prepared: Any) -> tuple[int, int, bool]:
    """Return (max_seq_len, used_cols, all_l1) for one prepared union batch.

    ``prepared`` (QSAUnionPreparedBatch) is built once per prefill step and shared by every
    QSA layer, so the two device->host reads (seq_lens.max / block_table.max) are identical for
    layers 2..10; cache them by prepared object identity + the shared L1 page count so only the
    first QSA layer of a step performs the two D2H syncs.  NOTE: dva_base is per-layer
    (host_dva_base + layer_idx * layer_dva_bytes) and must NOT be part of the key.
    """
    key = (id(prepared), int(info.hbm_phys_pages))
    ent = _Q4_DVA_UNION_L1_CACHE.get(key)
    if ent is not None and ent[0] is prepared:
        return ent[1], ent[2], ent[3]
    max_sl = int(prepared.seq_lens.max().item()) if prepared.seq_lens.numel() > 0 else 0
    used_cols = max(1, min(int(prepared.block_table.shape[1]), (max_sl + 127) // 128))
    all_l1 = int(prepared.block_table[:, :used_cols].max().item()) < int(info.hbm_phys_pages)
    if len(_Q4_DVA_UNION_L1_CACHE) >= 16:
        _Q4_DVA_UNION_L1_CACHE.clear()
    _Q4_DVA_UNION_L1_CACHE[key] = (prepared, max_sl, used_cols, all_l1)
    return max_sl, used_cols, all_l1


'''

HELPER2_BLOCK = '''# [q4-dva-union-skipzero] pure-python coverage check: every row is written by a decode span or union batch.
def _q4_dva_plan_covers_rows(plan: Any, num_tokens: int) -> bool:
    cover = sum(e - s for s, e in plan.decode_spans)
    cover += sum(b.query_end - b.query_start for b in plan.union_batches)
    return cover == num_tokens


'''
OLD_DISPATCH_BLOCK = """        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
"""
NEW_DISPATCH_BLOCK = """        num_tokens = attn_metadata.num_actual_tokens
        _q4_plan = getattr(attn_metadata, "qsa_request_plan", None)
        if _q4_plan is not None and os.environ.get("Q4_DVA_SKIP_ZERO", "1") == "1" and _q4_dva_plan_covers_rows(_q4_plan, num_tokens):
            # [q4-dva-union-skipzero] all rows are written by decode spans + union batches -> zero_() is dead work
            pass
        else:
            output.zero_()
        if num_tokens == 0:
            return output
"""
ANCHOR_HELPER = "def _install_qsa_impl_patch() -> None:\n"
OLD_BLOCK = """        if l1_is_bf16(info.kv_mode) and info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
            max_sl = int(prepared.seq_lens.max().item()) if prepared.seq_lens.numel() > 0 else 0
            used_cols = max(1, min(int(prepared.block_table.shape[1]), (max_sl + 127) // 128))
            bt_used = prepared.block_table[:, :used_cols]
            if int(bt_used.max().item()) < info.hbm_phys_pages:
"""
NEW_BLOCK = """        if l1_is_bf16(info.kv_mode) and info.hbm_phys_pages > 0 and info.hbm_k is not None and info.hbm_v is not None:
            if os.environ.get("Q4_DVA_UNION_HOIST", "1") == "1":
                # [q4-dva-union-hoist] one D2H probe pair per prepared batch (shared by all QSA layers)
                max_sl, used_cols, union_all_l1 = _q4_dva_union_l1_flags(info, prepared)
            else:
                max_sl = int(prepared.seq_lens.max().item()) if prepared.seq_lens.numel() > 0 else 0
                used_cols = max(1, min(int(prepared.block_table.shape[1]), (max_sl + 127) // 128))
                union_all_l1 = int(prepared.block_table[:, :used_cols].max().item()) < info.hbm_phys_pages
            bt_used = prepared.block_table[:, :used_cols]
            if union_all_l1:
"""


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    with open(p, "rb") as f:
        return sha_bytes(f.read())


def rep_once(s, old, new, tag):
    n = s.count(old)
    if n != 1:
        raise SystemExit(f"[{TAG}] patch failed ({tag}): expected 1 match, got {n}")
    return s.replace(old, new)


def patched_text(orig):
    if MARKER in orig and MARKER2 in orig:
        return orig
    if MARKER in orig or MARKER2 in orig or HELPER_NAME in orig or HELPER2_NAME in orig:
        raise SystemExit(f"[{TAG}] REFUSE: partial hoist/skipzero patch present; revert first")
    s = rep_once(orig, ANCHOR_HELPER, HELPER_BLOCK + HELPER2_BLOCK + ANCHOR_HELPER, "helper-anchor")
    s = rep_once(s, OLD_BLOCK, NEW_BLOCK, "union-l1-block")
    s = rep_once(s, OLD_DISPATCH_BLOCK, NEW_DISPATCH_BLOCK, "dispatch-zero-block")
    return s


def applied_state():
    if not os.path.isfile(PLUGIN):
        return False, "missing"
    txt = open(PLUGIN).read()
    has_marker = MARKER in txt and MARKER2 in txt
    has_helper = ("def " + HELPER_NAME + "(") in txt and ("def " + HELPER2_NAME + "(") in txt
    return has_marker and has_helper, sha_file(PLUGIN)


def do_status():
    applied, psha = applied_state()
    orig = sha_file(BAK) if os.path.isfile(BAK) else "missing"
    st = {}
    if os.path.isfile(STATUS_JSON):
        try:
            st = json.load(open(STATUS_JSON))
        except Exception:
            st = {}
    print(f"[{TAG}] applied={applied} plugin_sha={psha[:16]} orig_sha={orig[:16]} "
          f"env_default={'ON (Q4_DVA_UNION_HOIST=0 to disable)' if applied else 'legacy'} "
          f"ts={st.get('ts', '?')}")
    return 0


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    applied, psha = applied_state()
    if applied:
        print(f"[{TAG}] already applied plugin_sha={psha[:16]}")
        return 0
    orig_txt = open(PLUGIN).read()
    orig_sha = sha_bytes(orig_txt.encode())
    if os.path.isfile(BAK):
        if sha_file(BAK) != orig_sha:
            raise SystemExit(f"[{TAG}] REFUSE: plugin differs from existing backup {sha_file(BAK)[:16]} "
                             f"(current {orig_sha[:16]}); reconcile before applying")
    else:
        shutil.copy2(PLUGIN, BAK)
        try:
            os.makedirs(WS_BAK, exist_ok=True)
            shutil.copy2(BAK, os.path.join(WS_BAK, os.path.basename(BAK)))
        except Exception as e:
            print(f"[{TAG}] WARN mirror backup failed: {e}")
        print(f"[{TAG}] backup written: {BAK} ({orig_sha[:16]})")
    new_txt = patched_text(orig_txt)
    try:
        compile(new_txt, PLUGIN, "exec")
    except SyntaxError as e:
        raise SystemExit(f"[{TAG}] REFUSE: patched plugin fails to compile: {e}")
    if MARKER not in new_txt or ("def " + HELPER_NAME + "(") not in new_txt or MARKER2 not in new_txt or ("def " + HELPER2_NAME + "(") not in new_txt:
        raise SystemExit(f"[{TAG}] REFUSE: marker/helper missing after patch")
    open(PLUGIN, "w").write(new_txt)
    new_sha = sha_file(PLUGIN)
    write_status(dict(applied=True, orig_sha=orig_sha, new_sha=new_sha, env_gate="Q4_DVA_UNION_HOIST default 1",
                      ts=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(f"[{TAG}] applied=True (T3: hoist+skipzero) plugin {orig_sha[:16]} -> {new_sha[:16]}")
    print(f"[{TAG}] env: Q4_DVA_UNION_HOIST default 1, Q4_DVA_SKIP_ZERO default 1 (set 0 to disable a part without reverting)")
    print(f"[{TAG}] NEXT (infra2/lead): rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache "
          "&& docker restart qwen4-35b-a3b-w8a8")
    return 0


def do_revert():
    applied, psha = applied_state()
    if not os.path.isfile(BAK):
        if not applied:
            print(f"[{TAG}] already baseline & no backup; nothing to revert")
            return 0
        raise SystemExit(f"[{TAG}] REFUSE: applied but backup missing: {BAK}")
    if not applied and psha == sha_file(BAK):
        print(f"[{TAG}] already baseline plugin_sha={psha[:16]}")
        return 0
    shutil.copy2(BAK, PLUGIN)
    if MARKER in open(PLUGIN).read():
        raise SystemExit(f"[{TAG}] REFUSE: restored plugin still has marker")
    restored = sha_file(PLUGIN)
    write_status(dict(applied=False, restored_sha=restored, orig_sha=sha_file(BAK),
                      ts=time.strftime("%Y-%m-%d %H:%M:%S")))
    print(f"[{TAG}] reverted plugin -> {restored[:16]}")
    print(f"[{TAG}] NEXT (infra2/lead): rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache "
          "&& docker restart qwen4-35b-a3b-w8a8")
    return 0


def write_status(d):
    with open(STATUS_JSON, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    try:
        os.makedirs(WS_BAK, exist_ok=True)
        shutil.copy2(STATUS_JSON, os.path.join(WS_BAK, os.path.basename(STATUS_JSON)))
    except Exception:
        pass


def main():
    act = "status"
    for a in sys.argv[1:]:
        if a in ("--apply", "--revert", "--status"):
            act = a[2:]
        else:
            raise SystemExit("unknown arg " + a)
    if act == "apply":
        return do_apply()
    if act == "revert":
        return do_revert()
    return do_status()


if __name__ == "__main__":
    sys.exit(main())
