#!/usr/bin/env python3
"""apply_q4_quiet_logs.py — silence custom `[q4-...` debug prints in non-debug runs.

Installs a tiny `sitecustomize.py` into the active Python site-packages that
drops `print()` calls whose *first argument* is a string starting with `[q4-`
unless `Q4_DEBUG_LOG=1` (also accepts true/on/yes, case-insensitive) is set.
Everything else (native vllm / vllm-ascend logs) is untouched.

Usage (inside the qwen4 container or host python):
  python3 apply_q4_quiet_logs.py --apply
  python3 apply_q4_quiet_logs.py --revert
  python3 apply_q4_quiet_logs.py --status
"""
import argparse
import os
import site
import sys

MARKER = "# q4-quiet-logs"

SITECUSTOMIZE_BODY = '''# q4-quiet-logs v2
# Hide custom deployment debug prints/logs ("[q4-...") unless Q4_DEBUG_LOG=1.
# Deployment tools that probe state with `--status` keep their full output.
import builtins as _q4_builtins
import os as _q4_os
import sys as _q4_sys

if _q4_os.environ.get("Q4_DEBUG_LOG", "0").strip().lower() not in (
    "1", "true", "on", "yes",
) and "--status" not in _q4_sys.argv:
    _q4_print = _q4_builtins.print

    def _q4_quiet_print(*args, **kwargs):
        if args and isinstance(args[0], str) and args[0].startswith("[q4-"):
            return None
        return _q4_print(*args, **kwargs)

    _q4_builtins.print = _q4_quiet_print

    try:
        import logging as _q4_logging
        _q4_orig_handle = _q4_logging.Logger.handle

        def _q4_quiet_handle(self, record):
            try:
                _q4_msg = record.getMessage()
            except Exception:
                _q4_msg = None
            if isinstance(_q4_msg, str) and _q4_msg.startswith("[q4-"):
                return None
            return _q4_orig_handle(self, record)

        _q4_logging.Logger.handle = _q4_quiet_handle
    except Exception:
        pass
'''


def _site_path():
    cands = []
    try:
        cands.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        u = site.getusersitepackages()
        if u:
            cands.append(u)
    except Exception:
        pass
    for p in cands:
        if p and os.path.isdir(p):
            return os.path.join(p, "sitecustomize.py")
    raise SystemExit("no site-packages dir found")


def _status(path):
    if not os.path.exists(path):
        print("STATUS: absent (%s)" % path)
        return 0
    try:
        with open(path, "r") as f:
            s = f.read()
    except Exception as e:
        print("STATUS: unreadable (%s): %r" % (path, e))
        return 2
    if MARKER in s:
        print("STATUS: installed (%s, %d bytes)" % (path, len(s)))
        return 0
    print("STATUS: FOREIGN sitecustomize present (%s, %d bytes) — not ours"
          % (path, len(s)))
    return 2


def _apply(path):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                s = f.read()
        except Exception as e:
            print("REFUSE: cannot read existing %s: %r" % (path, e))
            return 2
        if MARKER not in s:
            print("REFUSE: foreign sitecustomize exists at %s; not overwriting" % path)
            return 2
    with open(path, "w") as f:
        f.write(SITECUSTOMIZE_BODY)
    print("applied: %s" % path)
    return 0


def _revert(path):
    if not os.path.exists(path):
        print("not applied (absent)")
        return 0
    try:
        with open(path, "r") as f:
            s = f.read()
    except Exception as e:
        print("REFUSE: cannot read %s: %r" % (path, e))
        return 2
    if MARKER not in s:
        print("not applied (foreign sitecustomize; leaving untouched)")
        return 0
    os.remove(path)
    print("reverted: %s removed" % path)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    path = _site_path()
    if a.apply:
        return _apply(path)
    if a.revert:
        return _revert(path)
    if a.status:
        return _status(path)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
