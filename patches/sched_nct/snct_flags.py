"""Flag for using the scheduler's host-side num_computed_tokens (no D2H sync).

Resolved ONCE at import (KF-1 safety: the traced forward never reads a flag).

  sched_nct   True -> fill num_computed_tokens_cpu from
               scheduler_output.scheduled_cached_reqs.num_computed_tokens
               (already a Python list on the host) instead of blocking on the
               per-step D2H event.
"""

import json
import os
import time

_PATH = os.environ.get("SNCT_FLAGS", "/workspace/deploy/snct_flags.json")
_CHECK_S = 0.2
_state = {}
_mtime = None
_next_check = 0.0


def _refresh():
    global _mtime, _next_check, _state
    now = time.monotonic()
    if now < _next_check:
        return
    _next_check = now + _CHECK_S
    try:
        mtime = os.stat(_PATH).st_mtime_ns
    except OSError:
        if _mtime is not None:
            _mtime, _state = None, {}
        return
    if mtime == _mtime:
        return
    _mtime = mtime
    try:
        with open(_PATH) as f:
            loaded = json.load(f)
        _state = loaded if isinstance(loaded, dict) else {}
    except Exception:
        _state = {}


def on(name, default=False):
    _refresh()
    return bool(_state.get(name, default))


def status():
    _refresh()
    return dict(_state)


try:
    _refresh()
except Exception:  # noqa: BLE001
    pass
