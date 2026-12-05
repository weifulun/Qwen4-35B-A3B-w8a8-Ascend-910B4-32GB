#!/usr/bin/env python3
"""Unlock use_local_argmax_reduction for the Qwen4 MTP draft head.

Why: vLLM's speculator rejects local-argmax reduction unless the draft model
exposes ``get_top_tokens()``.  AscendQwen4ExpMTP does not, so the check
(``speculator.py:418`` hasattr) fails even though the base Qwen4ExpMTP already
carries ``logits_processor`` + ``lm_head`` (``qwen4_exp/amd/mtp.py:407-417``).
``LocalArgmaxMixin.get_top_tokens`` only needs those two attributes, so the
capability can be attached at import time without touching numerics.

Idempotent: appends a marker block once, then verifies.
"""
import os
import sys

WS = os.environ.get("AMX_WS", "/vllm-workspace")
TARGET = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "mtp.py")
MARK = "# [argmax-patch] local-argmax reduction for the MTP draft head"

BLOCK = '''


# [argmax-patch] local-argmax reduction for the MTP draft head
try:
    from vllm.model_executor.models.interfaces import LocalArgmaxMixin as _AMX_LAM

    def _amx_get_top_tokens(self, hidden_states, spec_step_idx=None, **_kwargs):
        """Vocab-parallel argmax (O(batch*2*tp) comms) instead of full logits."""
        return _AMX_LAM.get_top_tokens(self, hidden_states)

    AscendQwen4ExpMTP.get_top_tokens = _amx_get_top_tokens
except Exception as _amx_exc:  # pragma: no cover - keep the service bootable
    import logging as _amx_logging

    _amx_logging.getLogger(__name__).warning(
        "[argmax-patch] failed to attach get_top_tokens: %s", _amx_exc)
'''


def main() -> int:
    if not os.path.isfile(TARGET):
        print("[argmax] target missing: %s" % TARGET)
        return 2
    src = open(TARGET).read()
    if MARK in src:
        print("[argmax] already patched: %s" % TARGET)
    else:
        open(TARGET + ".orig_amx", "w").write(src)
        open(TARGET, "a").write(BLOCK)
        print("[argmax] patched %s (+%d chars)" % (TARGET, len(BLOCK)))
    check = open(TARGET).read()
    ok = MARK in check
    print("[argmax] marker_present=%s backup=%s" % (ok, os.path.exists(TARGET + ".orig_amx")))
    return 0 if ok else 1


def revert() -> int:
    bak = TARGET + ".orig_amx"
    if os.path.isfile(bak):
        open(TARGET, "w").write(open(bak).read())
        print("[argmax] reverted from %s" % bak)
        return 0
    print("[argmax] no backup; nothing to revert")
    return 1


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    sys.exit(main())
