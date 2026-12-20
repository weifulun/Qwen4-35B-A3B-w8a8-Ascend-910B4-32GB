#!/usr/bin/env python3
"""Option C Phase 1 scheduler patch: DVA17 + L1-only native KV offload.

Applies to vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:
  1) compound block keys (group_idx, block_id) for all scheduler-internal maps
     and fence lists (DVA pools restart ids at 0: QSA 0..7501, GDN 0..863, PLE 0..511);
  2) store tier filter: chunks whose QSA-main block id >= GroupOffloadConfig.l1_block_limit
     are skipped in aligned-boundary / partial-tail / normal store jobs;
  3) load gating: get_num_new_matched_tokens caps complete-chunk hits by
     qsa_dva_plugin.qsa_dva_l1_free_reservable(), calls reserve_l1(n), records
     req_status.l1_reserved_ids (+ optional mark_offload_load_request), drops
     partial-tail hits; update_state_after_alloc validates dst QSA block_id < limit;
     request_finished / load failure / reset release reservations.

Env gates: Q4_KV_OFFLOAD_C_L1_STORE=0 disables store filter; Q4_KV_OFFLOAD_C_L1_LOAD=0
disables load scanning/gating.  If GroupOffloadConfig has no l1_block_limit (or it is
None) all paths behave like upstream (only internal block keys are compound tuples).

Usage: python3 apply_kvoff_c_scheduler.py [--apply|--revert|--status] [--target PATH]
"""
import argparse
import ast
import hashlib
import os
import shutil
import sys

DEFAULT_TARGET = "/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
MARK = "[q4-kvoff-c-scheduler]"
BAK = ".orig_kvoff_c_scheduler"

OPS = []


def op(old, new, name):
    OPS.append((old, new, name))


op("import time\n", "import time\nimport os\nimport sys\n", "imports")

op(
"logger = init_logger(__name__)\n",
'''logger = init_logger(__name__)

# [q4-kvoff-c-scheduler] Option C (DVA17 + L1-only native offload) helpers
def _blk_key(group_idx: int, block_id: int) -> tuple[int, int]:
    """Compound scheduler key: DVA pools restart block ids at 0 per group."""
    return (int(group_idx), int(block_id))


def _find_dva_plugin():
    """Locate the already-loaded qsa_dva_plugin module instance.

    EngineCore may load the plugin under an alias/loader path, so importing by
    name can create a second instance whose _Q4_KV_OFFLOAD_C_STATE has no pool.
    Prefer the loaded module whose __file__ ends with /qsa_dva_plugin.py (or
    whose short module name is qsa_dva_plugin); fall back to a real import.
    """
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            f = str(getattr(mod, "__file__", "") or "")
            short = str(getattr(mod, "__name__", "") or "").split(".")[-1]
            if (f.endswith("/qsa_dva_plugin.py") or short == "qsa_dva_plugin") and (
                hasattr(mod, "qsa_dva_l1_free_reservable")
                or hasattr(mod, "qsa_dva_reserve_l1")
            ):
                return mod
        except Exception:
            continue
    try:
        p = "/opt/qsa_dva"
        if p not in sys.path:
            sys.path.insert(0, p)
        import qsa_dva_plugin as mod  # type: ignore[no-redef]
        return mod
    except Exception:
        return None


def _dva_plugin_api(name: str):
    """Resolve an optional qsa_dva_plugin callable (None when unavailable)."""
    try:
        mod = _find_dva_plugin()
        return getattr(mod, name, None) if mod is not None else None
    except Exception:
        return None
''',
"helpers",
)

op(
'''    # Store source blocks fenced after the request finishes.
    deferred_fence_block_ids: list[int] | None = None
    # Store source blocks fenced when the transfer is created.
    fenced_block_ids: list[int] | None = None
''',
'''    # Store source blocks fenced after the request finishes.
    # [q4-kvoff-c-scheduler] each entry is (group_idx, block_id)
    deferred_fence_block_ids: list[tuple[int, int]] | None = None
    # Store source blocks fenced when the transfer is created.
    fenced_block_ids: list[tuple[int, int]] | None = None
''',
"transfer-job-status",
)

op(
'''    # A load for this request failed; all its later lookups, including after
    # preemption, skip the offloaded cache so a faulting load is not retried.
    load_failed: bool = False
''',
'''    # A load for this request failed; all its later lookups, including after
    # preemption, skip the offloaded cache so a faulting load is not retried.
    load_failed: bool = False
    # [q4-kvoff-c-scheduler] L1 block ids reserved for a pending offload load.
    l1_reserved_ids: tuple[int, ...] = ()
    # True while a reservation/mark is held (reserve_l1 may be count-only/no-op and
    # return an empty tuple; TieredFreeBlockQueue allocates L1 blocks first).
    l1_reservation_active: bool = False
''',
"req-state-field",
)

op(
'''        # GPU block IDs allocated in the current engine step
        self._current_batch_allocated_block_ids: set[int] = set()
''',
'''        # GPU block IDs allocated in the current engine step
        # [q4-kvoff-c-scheduler] compound keys (group_idx, block_id)
        self._current_batch_allocated_block_ids: set[tuple[int, int]] = set()
''',
"batch-alloc-type",
)

op(
'''        # Populated only for finished requests (running-request blocks are
        # protected by their ref_cnt) and for sliding window blocks (which can
        # be freed before a request finishes).
        self._block_id_to_pending_jobs: dict[int, set[int]] = {}
''',
'''        # Populated only for finished requests (running-request blocks are
        # protected by their ref_cnt) and for sliding window blocks (which can
        # be freed before a request finishes).
        # [q4-kvoff-c-scheduler] compound keys (group_idx, block_id)
        self._block_id_to_pending_jobs: dict[tuple[int, int], set[int]] = {}
''',
"pending-dict-type",
)

op(
'''        for group_blocks in blocks.blocks:
            self._current_batch_allocated_block_ids.update(
                block.block_id for block in group_blocks if block.block_id != 0
            )
''',
'''        # [q4-kvoff-c-scheduler] compound keys per group
        for _grp_idx, group_blocks in enumerate(blocks.blocks):
            self._current_batch_allocated_block_ids.update(
                _blk_key(_grp_idx, block.block_id)
                for block in group_blocks
                if block.block_id != 0
            )
''',
"alloc-tracking",
)

HELPER_METHODS = '''    # [q4-kvoff-c-scheduler] L1-only offload helpers
    def _l1_group_config(self):
        for gc in self.config.kv_group_configs:
            if getattr(gc, "l1_block_limit", None):
                return gc
        return None

    def _l1_chunk_store_allowed(self, group_config, group_state, abs_chunk_idx, blocks_per_chunk):
        limit = getattr(group_config, "l1_block_limit", None)
        if not limit or os.environ.get("Q4_KV_OFFLOAD_C_L1_STORE", "1") == "0":
            return True
        base = abs_chunk_idx * blocks_per_chunk
        ids = group_state.block_ids
        if base + blocks_per_chunk > len(ids):
            return False
        return all(ids[base + b] < int(limit) for b in range(blocks_per_chunk))

    def _validate_l1_load_dst(self, group_config, group_blocks, load_start_gpu_block_idx, num_gpu_blocks, req_id):
        limit = getattr(group_config, "l1_block_limit", None)
        if not limit or os.environ.get("Q4_KV_OFFLOAD_C_L1_LOAD", "1") == "0":
            return
        for block in group_blocks[load_start_gpu_block_idx:num_gpu_blocks]:
            if block.block_id >= int(limit):
                raise RuntimeError(
                    "KV offload C: QSA offload load dst block_id "
                    f"{block.block_id} >= L1 limit {limit} (req={req_id})"
                )

    def _release_l1_reservation(self, req_status) -> None:
        if req_status is None:
            return
        ids = getattr(req_status, "l1_reserved_ids", ()) or ()
        active = bool(getattr(req_status, "l1_reservation_active", False)) or bool(ids)
        if not ids and not active:
            return
        req_status.l1_reserved_ids = ()
        req_status.l1_reservation_active = False
        fn = _dva_plugin_api("qsa_dva_release_l1") or _dva_plugin_api("release_l1")
        if fn is not None:
            try:
                fn(ids if ids else ())
            except Exception:
                logger.warning("KV offload C: release_l1 failed", exc_info=True)
        unmark = _dva_plugin_api("unmark_offload_load_request")
        if unmark is not None:
            try:
                req_id = getattr(getattr(req_status, "req", None), "request_id", None)
                if req_id is not None:
                    unmark(req_id)
            except Exception:
                pass

    def _cap_and_reserve_l1(self, req_status, num_hit_tokens):
        if req_status is None:
            return num_hit_tokens
        # Release any prior reservation/mark first (also on 0/None/disabled paths).
        self._release_l1_reservation(req_status)
        if num_hit_tokens is None or num_hit_tokens <= 0:
            return num_hit_tokens
        qcfg = self._l1_group_config()
        if qcfg is None or os.environ.get("Q4_KV_OFFLOAD_C_L1_LOAD", "1") == "0":
            return num_hit_tokens
        tokens_per_chunk = int(qcfg.tokens_per_chunk)
        blocks_per_chunk = int(self.config.blocks_per_chunk)
        complete = int(num_hit_tokens)
        if getattr(req_status, "partial_tail_boundary", None) is not None:
            req_status.partial_tail_boundary = None
            complete = (complete // tokens_per_chunk) * tokens_per_chunk
        if complete <= 0:
            return 0
        want_chunks = complete // tokens_per_chunk
        want_blocks = want_chunks * blocks_per_chunk
        free_fn = _dva_plugin_api("qsa_dva_l1_free_reservable")
        reserve_fn = _dva_plugin_api("qsa_dva_reserve_l1") or _dva_plugin_api("reserve_l1")
        if free_fn is None or reserve_fn is None:
            if not getattr(self, "_l1_gate_warned", False):
                logger.warning(
                    "KV offload C: L1 reservation API missing; disabling DVA offload hits"
                )
                self._l1_gate_warned = True
            return 0
        try:
            free = int(free_fn())
        except Exception:
            free = 0
        take_chunks = min(want_chunks, max(0, free) // blocks_per_chunk)
        if take_chunks <= 0:
            return 0
        try:
            _res = reserve_fn(take_chunks * blocks_per_chunk)
        except Exception:
            logger.warning("KV offload C: reserve_l1 failed", exc_info=True)
            _res = None
        ids = tuple(int(x) for x in (_res or ()))
        rel_fn = _dva_plugin_api("qsa_dva_release_l1") or _dva_plugin_api("release_l1")
        if ids:
            # Reservation returned explicit L1 block ids: honor their count.
            actual_chunks = min(take_chunks, len(ids) // blocks_per_chunk)
            if actual_chunks <= 0:
                if rel_fn is not None:
                    try:
                        rel_fn(ids)
                    except Exception:
                        pass
                return 0
            keep = actual_chunks * blocks_per_chunk
            if len(ids) > keep:
                extra = ids[keep:]
                if rel_fn is not None:
                    try:
                        rel_fn(extra)
                    except Exception:
                        pass
                ids = ids[:keep]
        elif _res is not None:
            # Count-only / bookkeeping reservation (plugin reserve_l1 returns ()):
            # DVA TieredFreeBlockQueue allocates L1 blocks first, so the next
            # h*blocks_per_chunk QSA allocations are guaranteed L1.  The dst
            # check in update_state_after_alloc remains the fallback.
            actual_chunks = take_chunks
        else:
            return 0
        req_status.l1_reserved_ids = ids
        req_status.l1_reservation_active = True
        mark = _dva_plugin_api("mark_offload_load_request")
        if mark is not None:
            try:
                req_id = getattr(getattr(req_status, "req", None), "request_id", None)
                if req_id is not None:
                    mark(req_id)
            except Exception:
                pass
        return actual_chunks * tokens_per_chunk

'''
op(
'''    # True for EAGLE/MTP draft-model attention groups. Connectors using legacy
    # hashes exclude their trailing chunk from store and load scheduling.
    is_eagle_group: bool = False
''',
'''    # True for EAGLE/MTP draft-model attention groups. Connectors using legacy
    # hashes exclude their trailing chunk from store and load scheduling.
    is_eagle_group: bool = False
    # [q4-kvoff-c-scheduler] QSA-main L1 block limit for L1-only offload (None = unlimited)
    l1_block_limit: int | None = None
''',
"group-offload-config-field",
)

op(
'''                    is_eagle_group=group_id in eagle_groups,
                    requires_cow_source=(
                        isinstance(kv_spec, MambaSpec)
                        and kv_spec.mamba_cache_mode == "align"
                    ),
                )
''',
'''                    is_eagle_group=group_id in eagle_groups,
                    # [q4-kvoff-c-scheduler] carry offloading-config l1_block_limit
                    l1_block_limit=getattr(group, "l1_block_limit", None),
                    requires_cow_source=(
                        isinstance(kv_spec, MambaSpec)
                        and kv_spec.mamba_cache_mode == "align"
                    ),
                )
''',
"group-offload-config-copy",
)

op(
"    def _calc_num_offloadable_tokens(\n",
HELPER_METHODS + "    def _calc_num_offloadable_tokens(\n",
"helper-methods",
)

op(
"        req_status.update_num_hit_chunks(num_computed_tokens + (num_hit_tokens or 0))\n",
'''        if num_hit_tokens is not None:
            num_hit_tokens = self._cap_and_reserve_l1(req_status, num_hit_tokens)
        req_status.update_num_hit_chunks(num_computed_tokens + (num_hit_tokens or 0))
''',
"lookup-cap",
)

op(
'''            assert num_locally_computed_tokens % tokens_per_block == 0
            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx

            if group_config.sliding_window_size_in_chunks is not None:
''',
'''            assert num_locally_computed_tokens % tokens_per_block == 0
            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx

            # [q4-kvoff-c-scheduler] L1-only: load dst QSA blocks must be L1 (<limit)
            try:
                self._validate_l1_load_dst(
                    group_config,
                    group_blocks,
                    load_start_gpu_block_idx,
                    num_gpu_blocks,
                    request.request_id,
                )
            except RuntimeError:
                self._release_l1_reservation(req_status)
                raise

            if group_config.sliding_window_size_in_chunks is not None:
''',
"dst-validation",
)

op(
'''                for group_config in self.config.kv_group_configs:
                    new_blocks = block_id_groups[group_config.group_idx]
                    for bid in new_blocks:
                        if bid != 0:
                            self._current_batch_allocated_block_ids.add(bid)
''',
'''                for group_config in self.config.kv_group_configs:
                    new_blocks = block_id_groups[group_config.group_idx]
                    for bid in new_blocks:
                        if bid != 0:
                            self._current_batch_allocated_block_ids.add(
                                _blk_key(group_config.group_idx, bid)
                            )
''',
"update-req-new-blocks",
)

op(
'''        for copy in scheduler_output.kv_cache_block_copies or ():
            self._current_batch_allocated_block_ids.add(copy.dst_block_id)
''',
'''        for copy in scheduler_output.kv_cache_block_copies or ():
            # [q4-kvoff-c-scheduler] KVCacheBlockCopy carries no group index; mark every
            # group so flush detection stays conservative under DVA duplicate pool ids.
            for _grp_idx in range(len(self.config.kv_group_configs)):
                self._current_batch_allocated_block_ids.add(
                    _blk_key(_grp_idx, copy.dst_block_id)
                )
''',
"update-req-copies",
)

op(
'''                    for j in range(start, end):
                        if (
                            group_state.block_ids[j]
                            in self._current_batch_allocated_block_ids
                        ):
                            group_state.block_ids[j] = 0
''',
'''                    for j in range(start, end):
                        if _blk_key(grp_idx, group_state.block_ids[j]) in (
                            self._current_batch_allocated_block_ids
                        ):
                            group_state.block_ids[j] = 0
''',
"sliding-zero",
)

op(
'''                group_config = self.config.kv_group_configs[config_idx]
                if (
                    block_id == 0
                    or boundary > max_boundary
''',
'''                group_config = self.config.kv_group_configs[config_idx]
                # [q4-kvoff-c-scheduler] L1-only store tier filter
                _l1_lim = getattr(group_config, "l1_block_limit", None)
                if (
                    _l1_lim
                    and os.environ.get("Q4_KV_OFFLOAD_C_L1_STORE", "1") != "0"
                    and block_id >= int(_l1_lim)
                ):
                    continue
                if (
                    block_id == 0
                    or boundary > max_boundary
''',
"aligned-tier-filter",
)

op(
'''                job_id = self._generate_job_id()
                req_status.transfer_jobs.add(job_id)
                self._block_id_to_pending_jobs.setdefault(block_id, set()).add(job_id)
                self._jobs[job_id] = TransferJobStatus(
                    req_id=req_id,
                    pending_count=self.config.num_workers,
                    keys=(key,),
                    is_store=True,
                    fenced_block_ids=[block_id],
                )
''',
'''                job_id = self._generate_job_id()
                req_status.transfer_jobs.add(job_id)
                _fkey = _blk_key(group_idx, block_id)
                self._block_id_to_pending_jobs.setdefault(_fkey, set()).add(job_id)
                self._jobs[job_id] = TransferJobStatus(
                    req_id=req_id,
                    pending_count=self.config.num_workers,
                    keys=(key,),
                    is_store=True,
                    fenced_block_ids=[_fkey],
                )
''',
"aligned-pending-keys",
)

op(
'''            assert all(block_id != 0 for block_id in block_ids)

            store_output = self.manager.prepare_store(keys, req_status.req_context)
''',
'''            assert all(block_id != 0 for block_id in block_ids)

            # [q4-kvoff-c-scheduler] L1-only store tier filter (skip partial-tail store
            # when any participating group's block id is outside L1).
            if any(
                getattr(group_config, "l1_block_limit", None)
                and os.environ.get("Q4_KV_OFFLOAD_C_L1_STORE", "1") != "0"
                and block_ids[group_config.group_idx]
                >= int(group_config.l1_block_limit)
                for group_config in self.config.kv_group_configs
            ):
                continue

            store_output = self.manager.prepare_store(keys, req_status.req_context)
''',
"partial-tier-filter",
)

op(
'''            source_blocks = [block_ids[group_idx] for group_idx in accepted_groups]

            job_id = self._generate_job_id()
            req_status.transfer_jobs.add(job_id)
            for block_id in source_blocks:
                self._block_id_to_pending_jobs.setdefault(block_id, set()).add(job_id)
            self._jobs[job_id] = TransferJobStatus(
                req_id=req_id,
                pending_count=self.config.num_workers,
                keys=tuple(dict.fromkeys(store_output.keys_to_store)),
                is_store=True,
                fenced_block_ids=source_blocks,
            )
''',
'''            source_blocks = [block_ids[group_idx] for group_idx in accepted_groups]
            source_block_keys = [
                _blk_key(group_idx, block_ids[group_idx])
                for group_idx in accepted_groups
            ]

            job_id = self._generate_job_id()
            req_status.transfer_jobs.add(job_id)
            for _fkey in source_block_keys:
                self._block_id_to_pending_jobs.setdefault(_fkey, set()).add(job_id)
            self._jobs[job_id] = TransferJobStatus(
                req_id=req_id,
                pending_count=self.config.num_workers,
                keys=tuple(dict.fromkeys(store_output.keys_to_store)),
                is_store=True,
                fenced_block_ids=source_block_keys,
            )
''',
"partial-pending-keys",
)

op(
'''                    abs_chunk_idx = start_chunk_idx + key_idx
                    if (
                        reconsider_final_swa_tail
''',
'''                    abs_chunk_idx = start_chunk_idx + key_idx
                    # [q4-kvoff-c-scheduler] L1-only store tier filter
                    if not self._l1_chunk_store_allowed(
                        group_config, group_state, abs_chunk_idx, blocks_per_chunk
                    ):
                        continue
                    if (
                        reconsider_final_swa_tail
''',
"store-chunk-filter",
)

op(
'''                        if is_sliding_window:
                            fenced_block_ids.append(block_id)
                        else:
                            deferred_fence_block_ids.append(block_id)
''',
'''                        _blk = _blk_key(group_config.group_idx, block_id)
                        if is_sliding_window:
                            fenced_block_ids.append(_blk)
                        else:
                            deferred_fence_block_ids.append(_blk)
''',
"store-fence-pairs",
)

op(
'''                    req_status.load_failed = True
                self.manager.complete_load(job_status.keys, req_status.req_context)
''',
'''                    req_status.load_failed = True
                    self._release_l1_reservation(req_status)
                self.manager.complete_load(job_status.keys, req_status.req_context)
''',
"load-fail-release",
)

op(
'''        for job_id in req_status.transfer_jobs:
            job_status = self._jobs[job_id]
            for bid in job_status.deferred_fence_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        return False, None
''',
'''        for job_id in req_status.transfer_jobs:
            job_status = self._jobs[job_id]
            for bid in job_status.deferred_fence_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        # [q4-kvoff-c-scheduler] release L1 reservation held for this request
        self._release_l1_reservation(req_status)
        return False, None
''',
"request-finished-release",
)

op(
'''    def _reset_cache(self) -> None:
        # Flush all in-flight jobs
''',
'''    def _reset_cache(self) -> None:
        # [q4-kvoff-c-scheduler] release reservations for all tracked requests
        for _rs in self._req_status.values():
            self._release_l1_reservation(_rs)
        # Flush all in-flight jobs
''',
"reset-release",
)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None


def apply_text(src):
    if MARK in src:
        return src, False
    out = src
    for old, new, name in OPS:
        n = out.count(old)
        if n != 1:
            raise RuntimeError(f"[{name}] anchor count={n} (need 1)")
        out = out.replace(old, new, 1)
    ast.parse(out)
    compile(out, "scheduler.py", "exec")
    return out, True


def revert_text(src):
    if MARK not in src:
        return src, False
    out = src
    for old, new, name in reversed(OPS):
        n = out.count(new)
        if n != 1:
            raise RuntimeError(f"[revert {name}] anchor count={n} (need 1)")
        out = out.replace(new, old, 1)
    if MARK in out:
        raise RuntimeError("marker remains after revert")
    ast.parse(out)
    return out, True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--target", default=os.environ.get("Q4_KVOFF_SCHED_TARGET", DEFAULT_TARGET))
    a = ap.parse_args()
    t = a.target
    b = t + BAK
    src = open(t).read() if os.path.exists(t) else None
    if a.status or not (a.apply or a.revert):
        print(f"[q4-kvoff-c-scheduler] target={t}")
        print(f"[q4-kvoff-c-scheduler] applied={src is not None and MARK in src} sha={sha(t)} backup={os.path.exists(b)} backup_sha={sha(b)}")
        print(f"[q4-kvoff-c-scheduler] env STORE={os.environ.get('Q4_KV_OFFLOAD_C_L1_STORE','<default=1>')} LOAD={os.environ.get('Q4_KV_OFFLOAD_C_L1_LOAD','<default=1>')}")
        return 0
    if a.apply:
        if src is None:
            print("ERROR target missing"); return 2
        if MARK in src:
            print(f"[q4-kvoff-c-scheduler] already applied sha={sha(t)}"); return 0
        if os.path.exists(b):
            if sha(b) != sha(t):
                print(f"[q4-kvoff-c-scheduler] PARTIAL backup exists but target unpatched: {b}"); return 3
            os.unlink(b)
        try:
            out, changed = apply_text(src)
        except Exception as e:
            print(f"[q4-kvoff-c-scheduler] apply failed: {e}"); return 4
        shutil.copy2(t, b)
        open(t, "w").write(out)
        print(f"[q4-kvoff-c-scheduler] applied=True sha={sha(t)} backup={b}")
        return 0
    if a.revert:
        if os.path.exists(b):
            shutil.copy2(b, t)
            print(f"[q4-kvoff-c-scheduler] reverted from backup sha={sha(t)}"); return 0
        if src and MARK in src:
            try:
                out, _ = revert_text(src)
            except Exception as e:
                print(f"[q4-kvoff-c-scheduler] revert failed: {e}"); return 5
            open(t, "w").write(out)
            print(f"[q4-kvoff-c-scheduler] reverted by reverse-patch sha={sha(t)}"); return 0
        print("not applied"); return 0


if __name__ == "__main__":
    sys.exit(main())
