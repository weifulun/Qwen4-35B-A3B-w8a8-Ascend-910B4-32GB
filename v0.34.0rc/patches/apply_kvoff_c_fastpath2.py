#!/usr/bin/env python3
"""Round-6 A2/A3: env-gated no-work fast paths on top of C state.
A2 (worker): vllm/v1/worker/gpu/kv_connector.py ActiveKVConnector pre/post/finalize
   skip connector calls when OffloadingConnector metadata is empty and the worker
   has no pending jobs/transfers (acc 44-tok prompts: zero offload work every step).
A3 (scheduler): offloading/scheduler.py _build_connector_meta skips _update_req_states /
   _build_store_jobs / _build_partial_tail_store_jobs / manager.on_schedule_end when the
   step has no new/finished/preempted reqs, no new blocks/CoW/handoffs, no pending jobs.
Env: Q4_KV_OFFLOAD_C_FASTPATH=1 (default; 0 restores old path).
Run inside container: python3 apply_kvoff_c_fastpath2.py --apply|--revert|--status
"""
import hashlib, os, shutil, sys
GPU = os.environ.get("Q4_FASTPATH2_GPU", "/vllm-workspace/vllm/vllm/v1/worker/gpu/kv_connector.py")
SCH = os.environ.get("Q4_FASTPATH2_SCH", "/vllm-workspace/vllm/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py")
BAK_DIR = os.environ.get("Q4_FASTPATH2_BAK", "/workspace/deploy/cannopqsa_backup/kvoff_c_fastpath2")
TAG = "q4-kvoff-c-fastpath2"
SKIP_SCH = os.environ.get("Q4_FASTPATH2_SKIP_SCHED", "0") == "1"
MARKER = "_q4_kvoff_c_worker_empty"
GPU_ORIG = "bb70716b5ed291af5e54e2ffa9ca4b549d51e92355fa65f3f88253c9500daeb4"
SCH_ORIG = "ba682a100e1a40b0a2e363fe4d1277ad74ed1ef9342c5f52d2f34ada426b344c"

GPU_HELPER = '''    def _q4_kvoff_c_worker_empty(self, metadata) -> bool:
        """True when an OffloadingConnector step has no load/store/flush work and
        no pending worker jobs/transfers. Env-gated fast path (default on)."""
        try:
            if __import__("os").environ.get("Q4_KV_OFFLOAD_C_FASTPATH", "1") != "1":
                return False
            conn = self.kv_connector
            mro = [c.__name__ for c in conn.__class__.__mro__]
            if "OffloadingConnector" not in mro:
                return False
            if metadata is None or not hasattr(metadata, "load_jobs"):
                return False
            if getattr(metadata, "load_jobs", None) or getattr(metadata, "store_jobs", None) or getattr(metadata, "jobs_to_flush", None):
                return False
            w = getattr(conn, "connector_worker", None)
            if w is None:
                return False
            if getattr(w, "_load_jobs", None) or getattr(w, "_unsubmitted_store_jobs", None):
                return False
            if getattr(getattr(w, "_connector_worker_meta", None), "completed_jobs", None):
                return False
            if getattr(w, "_failed_recving", None):
                return False
            ww = getattr(w, "worker", None)
            if ww is None:
                return False
            sh = getattr(ww, "_store_handler", None)
            lh = getattr(ww, "_load_handler", None)
            if sh is None or lh is None:
                return False
            if getattr(sh, "_transfers", None) or getattr(lh, "_transfers", None):
                return False
            return True
        except Exception:
            return False

'''

SCH_HELPER = '''    def _q4_kvoff_c_no_work_step(self, scheduler_output: SchedulerOutput) -> bool:
        """True when this scheduler step has no offload-relevant work (env-gated)."""
        if __import__("os").environ.get("Q4_KV_OFFLOAD_C_FASTPATH", "1") != "1":
            return False
        if self._reset_fence or self._block_id_to_pending_jobs:
            return False
        if self._current_batch_load_jobs or self._current_batch_sync_loads or self._current_batch_jobs_to_flush:
            return False
        if scheduler_output.scheduled_new_reqs or scheduler_output.finished_req_ids or scheduler_output.preempted_req_ids:
            return False
        if scheduler_output.kv_cache_block_copies or getattr(scheduler_output, "new_block_ids_to_zero", None):
            return False
        bstate = getattr(scheduler_output, "kv_connector_block_state", None)
        if bstate is not None and getattr(bstate, "boundary_state_offloads", None):
            return False
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            for groups in cached.new_block_ids:
                if groups and any(groups):
                    return False
        return True

'''

GPU_PAIRS = [
("""        self._pending_load_kwargs: dict[str, Any] | None = None
        self._disabled = False

    def pre_forward(
""",
"""        self._pending_load_kwargs: dict[str, Any] | None = None
        self._disabled = False

""" + GPU_HELPER + """    def pre_forward(
"""),
("""        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
""",
"""        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        if self._q4_kvoff_c_worker_empty(kv_connector_metadata):
            self.kv_connector.bind_connector_metadata(kv_connector_metadata)
            self._pending_load_kwargs = None
            return
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
"""),
("""        if self._disabled:
            return None

        if self._pending_load_kwargs is not None:
""",
"""        if self._disabled:
            return None

        if self._pending_load_kwargs is None and self._q4_kvoff_c_worker_empty(
            getattr(self.kv_connector, "_connector_metadata", None)
        ):
            if not defer_finalize:
                self.kv_connector.clear_connector_metadata()
            return KVConnectorOutput()

        if self._pending_load_kwargs is not None:
"""),
("""    def finalize_step(self) -> None:
        if self._disabled:
            return
        self.kv_connector.wait_for_save()
        self.kv_connector.clear_connector_metadata()
""",
"""    def finalize_step(self) -> None:
        if self._disabled:
            return
        if self._q4_kvoff_c_worker_empty(getattr(self.kv_connector, "_connector_metadata", None)):
            self.kv_connector.clear_connector_metadata()
            return
        self.kv_connector.wait_for_save()
        self.kv_connector.clear_connector_metadata()
"""),
]

SCH_PAIR = [
("""    def _build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # Every step reaches here, including the empty steps a held fence
""",
SCH_HELPER + """    def _build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        if self._q4_kvoff_c_no_work_step(scheduler_output):
            self._current_batch_load_jobs = {}
            self._current_batch_sync_loads = set()
            self._current_batch_sync_load_bytes = 0
            self._current_batch_jobs_to_flush = set()
            self._current_batch_allocated_block_ids = set()
            return OffloadingConnectorMetadata({}, {}, set())
        # Every step reaches here, including the empty steps a held fence
"""),
]


def sha_file(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _files():
    items = [(GPU, GPU_ORIG, GPU_PAIRS, "gpu_kv_connector.py")]
    if not SKIP_SCH:
        items.append((SCH, SCH_ORIG, SCH_PAIR, "scheduler.py"))
    return items


def applied_all():
    return all(MARKER in open(p).read() for p, *_ in _files())


def do_status():
    print(f"[{TAG}] applied={applied_all()} skip_sched={SKIP_SCH} gpu={sha_file(GPU)[:16]} sched={sha_file(SCH)[:16]}")


def do_apply():
    os.makedirs(BAK_DIR, exist_ok=True)
    for p, orig, pairs, name in _files():
        s = open(p).read()
        if MARKER in s:
            print(f"[{TAG}] {name} already applied sha={sha_file(p)[:16]}")
            continue
        h = sha_file(p)
        if h != orig:
            raise SystemExit(f"[{TAG}] REFUSE {name}: sha {h[:16]} != expected {orig[:16]}")
        bkp = os.path.join(BAK_DIR, name + ".orig")
        if os.path.isfile(bkp) and sha_file(bkp) != orig:
            raise SystemExit(f"[{TAG}] REFUSE: backup mismatch {bkp}")
        if not os.path.isfile(bkp):
            shutil.copy2(p, bkp)
        for old, new in pairs:
            if s.count(old) != 1:
                raise SystemExit(f"[{TAG}] edit anchor count={s.count(old)} in {name}: {old[:50]!r}")
            s = s.replace(old, new, 1)
        compile(s, p, "exec")
        open(p, "w").write(s)
        print(f"[{TAG}] {name} {h[:16]} -> {sha_file(p)[:16]}")
    print(f"[{TAG}] NEXT: rm -rf /data/qwen4-034-deploy/cache/vllm/torch_compile_cache && docker restart qwen4-35b-a3b-w8a8")


def do_revert():
    for p, orig, pairs, name in _files():
        bkp = os.path.join(BAK_DIR, name + ".orig")
        if not os.path.isfile(bkp):
            if MARKER in open(p).read():
                raise SystemExit(f"[{TAG}] REFUSE: backup missing {bkp}")
            continue
        shutil.copy2(bkp, p)
        print(f"[{TAG}] reverted {name} -> {sha_file(p)[:16]}")


def main():
    act = "status"
    for a in sys.argv[1:]:
        if a in ("--apply", "--revert", "--status"):
            act = a[2:]
        else:
            raise SystemExit("unknown arg " + a)
    {"apply": do_apply, "revert": do_revert, "status": do_status}[act]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
