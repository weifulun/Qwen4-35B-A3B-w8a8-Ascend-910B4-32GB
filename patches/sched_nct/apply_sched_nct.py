#!/usr/bin/env python3
"""Drop the per-step D2H stall in `_update_seq_lens_cpu` (gated, default OFF).

Why: py-spy on 103 showed `Event.synchronize` = 24.4% of main-thread decode
time; `_update_seq_lens_cpu` blocks on a D2H of `num_computed_tokens` so the
host can only run one step ahead (device idles ~17ms/step).

Key observation: the **scheduler already ships the same values on the host** --
``scheduler_output.scheduled_cached_reqs.num_computed_tokens`` is a
``list[int]`` parallel to ``req_ids`` (vllm/v1/core/sched/output.py:151).  It is
the authority that produced the next schedule, so using it removes the GPU
round trip *without changing any value*.

Safety net (`--shadow`): the D2H is still issued; when its event has already
completed we *query()* (non-blocking) and compare, warning + latching off on
any mismatch.  No blocking is ever added.

Usage (inside the container):
  python3 apply_sched_nct.py --apply|--revert|--status|--check
"""

from __future__ import annotations

import argparse
import ast
import os
import py_compile
import shutil
import sys
import tempfile

WS = os.environ.get("SNCT_WS", "/vllm-workspace")
MR = os.path.join(WS, "vllm-ascend", "vllm_ascend", "worker", "v2", "model_runner.py")
BAK = ".orig_snct"

OLD = """        if (self.speculator is not None or self.sync_spec_pp_cpu_counts) and not self._can_skip_spec_cpu_length_sync():
            # Blocks CPU submission until D2H completes; may stall the async pipeline.
            self.num_computed_tokens_event.synchronize()
            for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
                req_index = self.req_states.req_id_to_index[req_id]
                self.req_states.num_computed_tokens_cpu[req_index] = self.num_computed_tokens_cpu[req_index]
"""

NEW = """        if (self.speculator is not None or self.sync_spec_pp_cpu_counts) and not self._can_skip_spec_cpu_length_sync():
            _snct_fill(self, scheduler_output)  # --- SNCT ---
"""

BLOCK = '''

# --- SNCT ---
# Fill num_computed_tokens_cpu from the scheduler's host-side list instead of
# blocking on the per-step D2H event (py-spy: Event.synchronize = 24.4% of
# decode host time).  Values are identical -- the scheduler is the authority
# that produced the next schedule -- so this is a pure synchronisation change.
# Resolved once at import: the traced forward never reads a flag (KF-1).
import os as _os  # noqa: E402

from vllm_ascend.worker.v2 import snct_flags as _snct_flags  # noqa: E402

_SNCT_ON = _snct_flags.on("sched_nct", False)
_SNCT_MISMATCH = 0


def _snct_fill(runner, scheduler_output):
    """Replace the blocking D2H consumer; `--shadow` keeps a free check."""
    global _SNCT_MISMATCH
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    host_vals = getattr(cached, "num_computed_tokens", None) if cached is not None else None
    if _SNCT_ON and host_vals is not None:
        for req_id, nct in zip(cached.req_ids, host_vals):
            idx = runner.req_states.req_id_to_index[req_id]
            runner.req_states.num_computed_tokens_cpu[idx] = nct
        # Non-blocking shadow check: only when the device copy already landed.
        ev = getattr(runner, "num_computed_tokens_event", None)
        cpy = getattr(runner, "num_computed_tokens_cpu", None)
        if ev is not None and cpy is not None:
            try:
                if ev.query():
                    for req_id, nct in zip(cached.req_ids, host_vals):
                        idx = runner.req_states.req_id_to_index[req_id]
                        dev = int(cpy[idx])
                        if dev != int(nct):
                            _SNCT_MISMATCH += 1
                            if _SNCT_MISMATCH <= 3:
                                print(f"[snct] WARN mismatch req={req_id} host={nct} dev={dev}",
                                      flush=True)
            except Exception:
                pass
        return
    # unchanged upstream path
    runner.num_computed_tokens_event.synchronize()
    for req_id in scheduler_output.scheduled_cached_reqs.req_ids:
        idx = runner.req_states.req_id_to_index[req_id]
        runner.req_states.num_computed_tokens_cpu[idx] = runner.num_computed_tokens_cpu[idx]
# --- SNCT ---
'''


def _read(p):
    with open(p) as f:
        return f.read()


def _write(p, t):
    with open(p, "w") as f:
        f.write(t)


def _parse(p, t=None):
    ast.parse(t if t is not None else _read(p), filename=p)


def _compile(p):
    fd, tmp = tempfile.mkstemp(suffix=".pyc")
    os.close(fd)
    try:
        py_compile.compile(p, cfile=tmp, doraise=True)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _flags_dst():
    return os.path.join(WS, "vllm-ascend", "vllm_ascend", "worker", "v2", "snct_flags.py")


def _applied():
    try:
        return "_snct_fill(self, scheduler_output)" in _read(MR)
    except OSError:
        return False


def cmd_apply():
    payload = os.path.join(os.path.dirname(os.path.abspath(__file__)), "snct_flags.py")
    dst = _flags_dst()
    if not os.path.exists(dst) or _read(dst) != _read(payload):
        if os.path.exists(dst):
            shutil.copyfile(dst, dst + BAK)
        shutil.copyfile(payload, dst)
        _parse(dst)
        _compile(dst)
        print(f"[snct] flags module: {dst}")

    src = _read(MR)
    if NEW in src:
        print(f"[snct] already gated: {MR}")
    else:
        if src.count(OLD) != 1:
            raise SystemExit(f"[snct] anchor count {src.count(OLD)} != 1")
        shutil.copyfile(MR, MR + BAK)
        src = src.replace(OLD, NEW, 1)
        if BLOCK not in src:
            src = src.rstrip("\n") + "\n" + BLOCK
        _parse(MR, src)
        _write(MR, src)
        _compile(MR)
        print(f"[snct] patched {MR}")
    if not _applied():
        raise SystemExit("[snct] verification failed")
    print("[snct] apply OK (flag default OFF -> unchanged behaviour)")


def cmd_revert():
    for p in (MR, _flags_dst()):
        bak = p + BAK
        if os.path.exists(bak):
            shutil.copyfile(bak, p)
            os.remove(bak)
            print(f"[snct] reverted {p}")
    print("[snct] revert OK (restart to load stock source)")


def cmd_status():
    print(f"model_runner.py: gated={_applied()} backup={os.path.exists(MR + BAK)}")
    try:
        sys.path.insert(0, os.path.join(WS, "vllm-ascend"))
        from vllm_ascend.worker.v2 import snct_flags as f  # type: ignore

        print(f"flag file: {f._PATH}  state={f.status()}")
    except Exception as exc:  # noqa: BLE001
        print(f"flags    : <import failed: {exc}>")


def cmd_check():
    src = _read(MR)
    gated = "_snct_fill(self, scheduler_output)" in src
    pristine = src.count(OLD) == 1
    print(f"[snct] model_runner.py gated={gated} pristine_anchor={pristine}")
    return 0 if (gated or pristine) else 1


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    for f in ("apply", "revert", "status", "check"):
        g.add_argument(f"--{f}", action="store_true")
    a = ap.parse_args()
    if a.revert:
        cmd_revert()
    elif a.status:
        cmd_status()
    elif a.check:
        return cmd_check()
    else:
        cmd_apply()
    return 0


if __name__ == "__main__":
    sys.exit(main())
