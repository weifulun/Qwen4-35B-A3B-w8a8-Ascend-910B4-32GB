#!/usr/bin/env python3
"""Round-8 #26204 + #24626 DVA union prefill pair (env-gated, default 0 = original behavior).
  Q4_UNION_META_CACHE=1 : build ONE capacity GBSA metadata per union-batch geometry (upstream #26204 formula:
      capacity=min(8*(candidate_slots+1), max(1,(max_kv+3)//4)); capacity_idx empty (kh,groups,capacity);
      counts filled capacity) and pass prepared_metadata= to gbsa_union._run_union_gbsa (patch adds param).
  Q4_UNION_SPARSE_GEN=1 : single-request union inputs via CANN cann_ops_nn.union_sparse_gen
      (indices=compact[:, :-3], counts=full(1,rows,slots), fixed-q/kv: max_q=rows, max_kv=max_sl,
       block_shape=(1,4), union_size=8, mask_type=1, residual_block_mode=1, is_input_idx_sorted=False).
      Multi-request / non-union paths fall back to build_qsa_union_inputs_from_compact.
Targets: DVA plugin + vllm_ascend/models/qwen4_exp/gbsa_union.py.  A4-compatible anchors (apply before/after A4 both ok).
Usage: python3 apply_q4_dva_union_meta_reuse.py --apply|--revert|--status
"""
import hashlib, os, shutil, sys
PLUGIN = os.environ.get("Q4_KVOFF_PLUGIN_PATH", "/opt/qsa_dva/qsa_dva_plugin.py")
GBSA_UNION = os.environ.get("Q4_GBSA_UNION_PATH", "/vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/gbsa_union.py")
BAK_DIR = os.environ.get("Q4_DVA_UNION_BAK_DIR", "/workspace/deploy/cannopqsa_backup/union_meta_reuse")
TAG = "q4-dva-union-meta-reuse"
MARK_META = "Q4_UNION_META_CACHE"; MARK_SG = "Q4_UNION_SPARSE_GEN"
A4_ANCHOR = "# [q4-dva-union-hoist] hoist the per-layer union-batch L1 probes to once per prepared batch.\n"
HELPERS = '''# [q4-dva-union-meta-reuse] Round-8: #26204 capacity metadata cache + #24626 CANN union_sparse_gen (default off).
# Round-11 v2: module-level pair bool (no __import__/runtime os.environ in traced prefill path); module-level cann_ops_nn try-import (None -> fallback);
# meta gate limited to single-request&USG-available (_q4_pair_single) -> multi-req all-L1 stays old metadata (no width4104/cap454 mismatch).
_Q4_UNION_PAIR_ON = (os.environ.get("Q4_UNION_META_CACHE", "0") == "1" and os.environ.get("Q4_UNION_SPARSE_GEN", "0") == "1")
_Q4_UNION_PAIR_LOG = os.environ.get("Q4_UNION_PAIR_LOG", "1") == "1"
try:
    import cann_ops_nn as _Q4_CANN_OPS_NN
except Exception:
    _Q4_CANN_OPS_NN = None
_Q4_DVA_UNION_META_CACHE: dict[tuple[object, ...], tuple[object, object]] = {}
_Q4_DVA_UNION_PAIR_LOGGED = False


def _q4_dva_union_gbsa_meta(union_ops: Any, info: Any, prepared: Any, query: torch.Tensor, bt_used: torch.Tensor, batch: Any, max_sl: int, candidate_slots: int):
    """One capacity GBSA metadata per union-batch geometry (upstream #26204)."""
    q_starts = tuple(getattr(batch, "query_starts", (0, int(query.shape[0]))))
    q_lengths = [int(q_starts[i + 1] - q_starts[i]) for i in range(len(q_starts) - 1)]
    if not q_lengths:
        q_lengths = [int(query.shape[0])]
    groups = max(1, sum((w + 7) // 8 for w in q_lengths))
    capacity = max(1, min(8 * (int(candidate_slots) + 1), max(1, (int(max_sl) + 3) // 4)))
    q_heads = int(query.shape[1]); kv_heads = int(info.num_kv_heads); head_dim = int(query.shape[-1])
    key = (
        id(prepared), tuple(q_starts),
        int(candidate_slots), groups, capacity, q_heads, kv_heads, head_dim,
        int(prepared.max_query_length), int(bt_used.shape[1]), int(prepared.block_table.shape[1]),
    )
    ent = _Q4_DVA_UNION_META_CACHE.get(key)
    # Strong reference in the entry + `is` check: a reused id/ptr for a different prepared batch never hits.
    if ent is not None and ent[0] is prepared:
        return ent[1]
    dev = query.device
    cap_idx = torch.empty((kv_heads, groups, capacity), dtype=torch.int32, device=dev)
    cap_counts = torch.full((kv_heads, groups), capacity, dtype=torch.int32, device=dev)
    common = dict(
        cu_seqlens_q=prepared.cu_q,
        seqused_kv=prepared.seq_lens,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_sparse_pattern=4,
        mask_mode=3,
        quant_mode=0,
        softmax_precision=0,
        win_left=-1,
        win_right=-1,
        residual_block_mode=0,
        is_consistent_topk=False,
    )
    meta = union_ops.generic_block_sparse_attention_metadata(
        cap_idx, cap_counts, q_heads, kv_heads, head_dim, [8, 4],
        max_seqlen_q=int(prepared.max_query_length),
        max_seqlen_kv=int(bt_used.shape[1]) * 128,
        **common,
    )
    global _Q4_DVA_UNION_PAIR_LOGGED
    if _Q4_UNION_PAIR_LOG and not _Q4_DVA_UNION_PAIR_LOGGED:
        _Q4_DVA_UNION_PAIR_LOGGED = True
        print("[q4-dva-union-meta-reuse] pair on rows=%d groups=%d capacity=%d used_cols=%d" % (
            int(query.shape[0]), groups, capacity, int(bt_used.shape[1])), flush=True)
    if len(_Q4_DVA_UNION_META_CACHE) >= 16:
        _Q4_DVA_UNION_META_CACHE.clear()
    _Q4_DVA_UNION_META_CACHE[key] = (prepared, meta)
    return meta


def _q4_cann_union_inputs_single(compact_batch: torch.Tensor, max_kv_len: int):
    """#24626: CANN union_sparse_gen for a single-request fixed-Q/fixed-KV union batch (upstream call contract)."""
    cann_ops_nn = _Q4_CANN_OPS_NN
    rows = int(compact_batch.shape[0])
    slots = int(compact_batch.shape[1]) - 3
    indices = compact_batch[:, :-3].contiguous().unsqueeze(0)
    counts = torch.full((1, rows), slots, dtype=torch.int32, device=compact_batch.device)
    return cann_ops_nn.union_sparse_gen(
        indices, counts,
        cu_sqlen_q=None, cu_sqlen_kv=None, seq_used_q=None, seq_used_kv=None,
        max_q_seqlen=rows, max_kv_seqlen=int(max_kv_len),
        block_shape=(1, 4), union_size=8, mask_type=1, residual_block_mode=1,
        is_input_idx_sorted=False,
    )


'''

def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()

def applied():
    s = open(PLUGIN).read(); g = open(GBSA_UNION).read()
    return MARK_META in s and MARK_SG in s and "prepared_metadata" in g

def status():
    print(f"[{TAG}] applied={applied()} plugin={sha(PLUGIN)[:16]} gbsa_union={sha(GBSA_UNION)[:16]} "
          f"env META_CACHE={os.environ.get(MARK_META,'<default=0>')} SPARSE_GEN={os.environ.get(MARK_SG,'<default=0>')}")

def apply():
    if applied():
        print(f"[{TAG}] already applied plugin={sha(PLUGIN)[:16]} gbsa_union={sha(GBSA_UNION)[:16]}")
        return 0
    s = open(PLUGIN).read()
    if MARK_META not in s:
        if s.count(A4_ANCHOR) != 1:
            raise SystemExit(f"[{TAG}] REFUSE plugin T3/A4 anchor count={s.count(A4_ANCHOR)}")
        u_old = ("        u_idx, u_cnt, u_exact = build_qsa_union_inputs_from_compact(\n"
                 "            compact_batch, prepared.visible_lengths, prepared.group_row_map\n"
                 "        )\n")
        if s.count(u_old) != 1:
            raise SystemExit(f"[{TAG}] REFUSE plugin union build anchor count={s.count(u_old)}")
        u_new = ("        _q4_pair_single = (\n"
                 "            _Q4_UNION_PAIR_ON and len(batch.query_starts) == 2 and _Q4_CANN_OPS_NN is not None\n"
                 "        )\n"
                 "        if _q4_pair_single:\n"
                 "            _q4_sg_max_sl = int(_q4_dva_union_l1_flags(info, prepared)[0])\n"
                 "            u_idx, u_cnt, u_exact = _q4_cann_union_inputs_single(compact_batch, _q4_sg_max_sl)\n"
                 "        else:\n"
                 "            u_idx, u_cnt, u_exact = build_qsa_union_inputs_from_compact(\n"
                 "                compact_batch, prepared.visible_lengths, prepared.group_row_map\n"
                 "            )\n")
        a_old = ("            if union_all_l1:\n"
                 "                _run_union_gbsa(\n")
        if s.count(a_old) != 1:
            raise SystemExit(f"[{TAG}] REFUSE plugin union_all_l1 anchor count={s.count(a_old)}")
        a_new = ("            if union_all_l1:\n"
                 "                _q4_union_meta = (\n"
                 "                    _q4_dva_union_gbsa_meta(union_ops, info, prepared, query_batch, bt_used, batch, max_sl, int(compact_batch.shape[1]) - 3)\n"
                 "                    if _q4_pair_single\n"
                 "                    else None\n"
                 "                )\n"
                 "                _run_union_gbsa(\n")
        call_old = ("                    output_batch,\n"
                    "                    max_query_length=prepared.max_query_length,\n"
                    "                )\n")
        if s.count(call_old) != 1:
            raise SystemExit(f"[{TAG}] REFUSE plugin all_l1 call-tail anchor count={s.count(call_old)}")
        call_new = ("                    output_batch,\n"
                    "                    max_query_length=prepared.max_query_length,\n"
                    "                    prepared_metadata=_q4_union_meta,\n"
                    "                )\n")
        os.makedirs(BAK_DIR, exist_ok=True)
        bp = os.path.join(BAK_DIR, "qsa_dva_plugin.orig_union_meta_reuse.py")
        if not os.path.isfile(bp): shutil.copy2(PLUGIN, bp)
        s = s.replace(A4_ANCHOR, HELPERS + A4_ANCHOR, 1)
        s = s.replace(u_old, u_new, 1)
        s = s.replace(a_old, a_new, 1)
        s = s.replace(call_old, call_new, 1)
        compile(s, PLUGIN, "exec"); open(PLUGIN,"w").write(s)
        print(f"[{TAG}] plugin -> {sha(PLUGIN)[:16]}")
    g = open(GBSA_UNION).read()
    if "prepared_metadata" not in g:
        sig_old = ("    output: torch.Tensor,\n"
                   "    *,\n"
                   "    max_query_length: int,\n"
                   ") -> torch.Tensor:\n"
                   "    \"\"\"Use the same native attention contract for single and packed requests.\"\"\"\n")
        if g.count(sig_old) != 1:
            raise SystemExit(f"[{TAG}] REFUSE gbsa_union signature anchor count={g.count(sig_old)}")
        sig_new = ("    output: torch.Tensor,\n"
                   "    *,\n"
                   "    max_query_length: int,\n"
                   "    prepared_metadata=None,  # [q4-dva-union-meta-reuse] #26204 capacity metadata\n"
                   ") -> torch.Tensor:\n"
                   "    \"\"\"Use the same native attention contract for single and packed requests.\"\"\"\n")
        md_old = ("    shape = [UNION_SIZE, BLOCK_Y]\n"
                  "    metadata = union_ops.generic_block_sparse_attention_metadata(\n"
                  "        union_idx,\n"
                  "        union_count,\n"
                  "        q_heads,\n"
                  "        kv_heads,\n"
                  "        query.shape[-1],\n"
                  "        shape,\n"
                  "        max_seqlen_q=max_query_length,\n"
                  "        max_seqlen_kv=block_table.shape[1] * GBSA_PAGE_SIZE,\n"
                  "        **common,\n"
                  "    )\n")
        if g.count(md_old) != 1:
            raise SystemExit(f"[{TAG}] REFUSE gbsa_union metadata anchor count={g.count(md_old)}")
        md_new = ("    shape = [UNION_SIZE, BLOCK_Y]\n"
                  "    metadata = prepared_metadata  # [q4-dva-union-meta-reuse] #26204\n"
                  "    if metadata is None:\n"
                  "        metadata = union_ops.generic_block_sparse_attention_metadata(\n"
                  "            union_idx,\n"
                  "            union_count,\n"
                  "            q_heads,\n"
                  "            kv_heads,\n"
                  "            query.shape[-1],\n"
                  "            shape,\n"
                  "            max_seqlen_q=max_query_length,\n"
                  "            max_seqlen_kv=block_table.shape[1] * GBSA_PAGE_SIZE,\n"
                  "            **common,\n"
                  "        )\n")
        os.makedirs(BAK_DIR, exist_ok=True)
        bg = os.path.join(BAK_DIR, "gbsa_union.orig_union_meta_reuse.py")
        if not os.path.isfile(bg): shutil.copy2(GBSA_UNION, bg)
        g = g.replace(sig_old, sig_new, 1).replace(md_old, md_new, 1)
        compile(g, GBSA_UNION, "exec"); open(GBSA_UNION,"w").write(g)
        print(f"[{TAG}] gbsa_union -> {sha(GBSA_UNION)[:16]}")
    print(f"[{TAG}] NEXT arm: start export Q4_UNION_META_CACHE=1 Q4_UNION_SPARSE_GEN=1 + clear cache restart")

def revert():
    bp = os.path.join(BAK_DIR, "qsa_dva_plugin.orig_union_meta_reuse.py")
    bg = os.path.join(BAK_DIR, "gbsa_union.orig_union_meta_reuse.py")
    if os.path.isfile(bp): shutil.copy2(bp, PLUGIN)
    if os.path.isfile(bg): shutil.copy2(bg, GBSA_UNION)
    print(f"[{TAG}] reverted plugin={sha(PLUGIN)[:16]} gbsa_union={sha(GBSA_UNION)[:16]}")

def main():
    act="status"
    for a in sys.argv[1:]:
        if a in ("--apply","--revert","--status"): act=a[2:]
        else: raise SystemExit("unknown arg "+a)
    {"apply":apply,"revert":revert,"status":status}[act](); return 0
if __name__=="__main__": sys.exit(main())
