#!/usr/bin/env python3
"""Q4 KV-offload C: L1-cap must be applied BEFORE lookup, not after.

Root cause of `AssertionError: Chunk ... not found in cache` (manager._prepare_load):
  The L1-only gate capped `num_hit_tokens` in `_cap_and_reserve_l1`, i.e. AFTER
  `_lookup` had already confirmed a hit boundary of 42 chunks.  Sliding-window
  groups (GDN/PLE MambaSpec, sliding_window_size_in_chunks=1, requires_cow_source)
  are confirmed by `_sliding_window_lookup`, which scans from the right and checks
  only the last state chunk at the *lookup* boundary (chunk 41).  With
  `prefix_cache_retention_interval=0` only that prompt-end boundary state is ever
  stored (chunk 41); chunks 0..40 have no Mamba state keys in the CPU cache.
  When the post-lookup cap trimmed the boundary (free L1 <= 42 -> take 41 chunks),
  `update_state_after_alloc` asked `prepare_load` for the Mamba state at the new
  boundary (chunk 40, key group_idx=2..5) which never existed ->
  AssertionError -> EngineDeadError.  (The old dst assertion used to mask this;
  the 1-block margin fix made dst valid and exposed the Mamba state key.)

Fix (minimal, no extra sync/copy, no extra lookups):
  Compute the L1 free budget BEFORE `_lookup` and pass it as the lookup token cap
  (`max_num_new_tokens`).  Then `_lookup_complete_chunks` scans full-attention
  groups only up to that boundary and sliding-window groups confirm their state
  window AT that boundary.  If the capped boundary has no Mamba state (sparse
  retention), lookup returns 0 and the request simply recomputes (same fallback as
  the existing free=0 path).  The 1-block slack lives inside this pre-lookup
  budget (`free - 1`): the shared QSA pool also serves the non-offloaded QSA_RAW
  CircularBuffer group (group 0), whose `_claim_ring_block` takes 1 block before
  the QSA-main (group 1) external hit blocks.  A lead experiment with `free`
  (no slack) reproduced the dst assertion (block 1999 >= 800), so the slack is
  required.  The earlier independent `_cap_and_reserve_l1` margin clamp was
  reverted per user/lead and is NOT part of the final fix (lookup itself is
  capped instead).

Usage:
  python3 apply_q4_kvoff_c_l1_lookup_cap_fix.py --apply    # inside container
  python3 apply_q4_kvoff_c_l1_lookup_cap_fix.py --status
  python3 apply_q4_kvoff_c_l1_lookup_cap_fix.py --revert
"""
import argparse
import sys

PATH = ("/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/"
        "offloading/scheduler.py")

OLD_HELPER_ANCHOR = (
    "    # [q4-kvoff-c-scheduler] L1-only offload helpers\n"
    "    def _l1_group_config(self):\n"
    "        for gc in self.config.kv_group_configs:\n"
    "            if getattr(gc, \"l1_block_limit\", None):\n"
    "                return gc\n"
    "        return None\n"
)
NEW_HELPER_ANCHOR = OLD_HELPER_ANCHOR + (
    "\n"
    "    def _l1_hit_cap_tokens(self) -> int | None:\n"
    "        \"\"\"[q4-kvoff-c-l1-lookup-cap] Max external-hit tokens whose load dst\n"
    "        fits in L1 (None when the L1-only gate is inactive).\n"
    "\n"
    "        Applied to the lookup itself (not after it) so sliding-window/Mamba\n"
    "        groups confirm their state chunk at the capped boundary.  Keeps the\n"
    "        1-block slack: a free snapshot can be 1 short of what the QSA hit\n"
    "        allocation actually gets.\n"
    "        \"\"\"\n"
    "        qcfg = self._l1_group_config()\n"
    "        if qcfg is None or os.environ.get(\"Q4_KV_OFFLOAD_C_L1_LOAD\", \"1\") == \"0\":\n"
    "            return None\n"
    "        free_fn = getattr(self, \"_l1_free_fn\", None)\n"
    "        reserve_fn = getattr(self, \"_l1_reserve_fn\", None)\n"
    "        if free_fn is None:\n"
    "            free_fn = _dva_plugin_api(\"qsa_dva_l1_free_reservable\")\n"
    "            if free_fn is not None:\n"
    "                self._l1_free_fn = free_fn\n"
    "        if reserve_fn is None:\n"
    "            reserve_fn = (\n"
    "                _dva_plugin_api(\"qsa_dva_reserve_l1\")\n"
    "                or _dva_plugin_api(\"reserve_l1\")\n"
    "            )\n"
    "            if reserve_fn is not None:\n"
    "                self._l1_reserve_fn = reserve_fn\n"
    "        if free_fn is None or reserve_fn is None:\n"
    "            if not getattr(self, \"_l1_gate_warned\", False):\n"
    "                logger.warning(\n"
    "                    \"KV offload C: L1 reservation API missing; disabling DVA \"\n"
    "                    \"offload hits\"\n"
    "                )\n"
    "                self._l1_gate_warned = True\n"
    "            return 0\n"
    "        try:\n"
    "            free = int(free_fn())\n"
    "        except Exception:\n"
    "            free = 0\n"
    "        blocks_per_chunk = int(self.config.blocks_per_chunk)\n"
    "        tokens_per_chunk = int(qcfg.tokens_per_chunk)\n"
    "        cap_chunks = max(0, free - 1) // blocks_per_chunk\n"
    "        return cap_chunks * tokens_per_chunk\n"
)

OLD_LOOKUP_CALL = (
    "            lookup_start = time.monotonic()\n"
    "            num_hit_tokens = self._lookup(req_status, max_num_new_tokens)\n"
    "            self._connector_stats.observe_histogram(\n"
)
NEW_LOOKUP_CALL = (
    "            lookup_start = time.monotonic()\n"
    "            # [q4-kvoff-c-l1-lookup-cap] Cap the lookup at the L1 free budget\n"
    "            # BEFORE lookup.  Capping after lookup changed the hit boundary\n"
    "            # without re-confirming sliding-window/Mamba state chunks at the\n"
    "            # new boundary: under retention_interval=0 only the prompt-end\n"
    "            # boundary state exists, so a trimmed boundary asked prepare_load\n"
    "            # for a chunk that was never stored -> 'Chunk not found in cache'.\n"
    "            _l1_cap_tokens = self._l1_hit_cap_tokens()\n"
    "            if _l1_cap_tokens is not None:\n"
    "                if max_num_new_tokens is None:\n"
    "                    max_num_new_tokens = _l1_cap_tokens\n"
    "                else:\n"
    "                    max_num_new_tokens = min(max_num_new_tokens, _l1_cap_tokens)\n"
    "            num_hit_tokens = self._lookup(req_status, max_num_new_tokens)\n"
    "            self._connector_stats.observe_histogram(\n"
)

PAIRS = [
    (OLD_HELPER_ANCHOR, NEW_HELPER_ANCHOR),
    (OLD_LOOKUP_CALL, NEW_LOOKUP_CALL),
]
MARKER = "q4-kvoff-c-l1-lookup-cap"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    s = open(PATH).read()
    applied = MARKER in s

    if a.apply:
        if applied:
            print("already applied")
            return
        for old, new in PAIRS:
            if s.count(old) != 1:
                print("anchor count != 1:", old[:60].replace("\n", "\\n"))
                sys.exit(3)
            s = s.replace(old, new, 1)
        open(PATH, "w").write(s)
        print("applied OK")
    elif a.revert:
        if not applied:
            print("not applied")
            return
        for old, new in PAIRS:
            if s.count(new) != 1:
                print("revert anchor count != 1:", new[:60].replace("\n", "\\n"))
                sys.exit(3)
            s = s.replace(new, old, 1)
        open(PATH, "w").write(s)
        print("reverted OK")
    else:
        print("status:", "applied" if applied else "not applied")


if __name__ == "__main__":
    main()
