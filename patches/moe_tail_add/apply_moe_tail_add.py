# SPDX-License-Identifier: Apache-2.0
"""#22969 / MOE_TAIL_ADD -- MoE tail combine: ``_foreach_add`` -> plain add.

Upstream: vllm-project/vllm-ascend commit ``97af565d5`` (PR #22969, 2026-11-26)

Why
---
MoE layers with both shared and routed experts merge the two activations once
per layer at the end of the block. v0.32 performs that combine with

    result = torch._foreach_add([shared_output], [fused_output])[0]

``_foreach_add`` exists to amortise dispatch over a *list* of tensors. With a
one-element list there is nothing to amortise, yet on NPU the multi-tensor path
still launches a dedicated ``ForeachAddList`` kernel per call (~18.65 us on our
910B4 profile, independent of tensor size). Replacing it with
``shared_output + fused_output`` is the same bf16 elementwise add, same operand
order, hence **bit-identical**, while ``aclnnAdd`` costs only ~3.96 us in the
same profile.

The multi-tensor form is not arbitrary: the **superkernel** generation path only
accepts this combine through ``torch._foreach_add``; a plain ``aclnnAdd``
disconnects that graph. So upstream keeps foreach when
``ascend_compilation_config.enable_super_kernel`` is set, and uses the plain add
otherwise. Static kernel does *not* need the multi-tensor form, so it does not
force foreach.

This node has superkernel **and** static kernel disabled (both were falsified
here: static/super kernel drops acceptance ~30%), so we always take the plain
add when the gate is on.

What it touches (inside the container, under ``$MTA_WS`` = /vllm-workspace):

    vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py
        1 import + 1 helper + 1 cached attribute + 1 call site + 1 method

Exact upstream shape, adapted to a *runtime gate* (upstream has no flag; it
derives the mode from config at ``__init__``). We keep the same two guarantees
upstream cared about:
  * the mode is resolved **once** in ``AscendMoERunner.__init__`` and cached on
    the instance, so the hot path never re-reads config -> no mid-run graph
    recompilation;
  * with the flag OFF the original ``torch._foreach_add`` line is used verbatim.

Every modified file is backed up once as ``<file>.orig_mta`` before the first
write. ``--apply`` is idempotent; ``--revert`` restores the backup byte for byte.

Runtime gate (default OFF):

    /workspace/deploy/mta_flags.json   {"moe_tail_plain_add": false}

    python3 apply_moe_tail_add.py --on
    python3 apply_moe_tail_add.py --off

Usage (inside the ``qwen38-flash-next`` container):
    python3 /workspace/deploy/moe_tail_add/apply_moe_tail_add.py --apply
    python3 .../apply_moe_tail_add.py --revert
    python3 .../apply_moe_tail_add.py --status
    python3 .../apply_moe_tail_add.py --check     # dry run, verify anchors
    python3 .../apply_moe_tail_add.py --on|--off  # flip runtime gate
Set ``MTA_WS`` to a sandbox root to exercise the patch offline.
"""

import argparse
import filecmp
import json
import os
import py_compile
import shutil
import sys

WS = os.environ.get("MTA_WS", "/vllm-workspace")
ROOT = os.path.join(WS, "vllm-ascend", "vllm_ascend")
FM_FILE = os.path.join(ROOT, "ops", "fused_moe", "fused_moe.py")
FLAGS = os.environ.get("MTA_FLAGS", "/workspace/deploy/mta_flags.json")

MARK = "# --- MTA ---"
BAK = ".orig_mta"

# ---------------------------------------------------------------- anchors ---
# Anchor 1: the import block. Insert our import right after the existing
# vllm_ascend.ascend_forward_context import (mirrors upstream's placement).
IMPORT_ANCHOR = "from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType\n"
IMPORT_BLOCK = (
    "# --- MTA ---\n"
    + "import json  # noqa: E402  (MTA gate)\n"
    + "from vllm_ascend.ascend_config import get_ascend_config as _mta_get_ascend_config\n"
    + "# --- MTA ---\n"
    + IMPORT_ANCHOR
)

# Anchor 2: insert the mode resolver + class attribute before the class body.
CLASS_ANCHOR = "class AscendMoERunner(MoERunner):  # type: ignore[no-redef]\n"
HELPER_BLOCK = '''# --- MTA ---
# Gate file path is resolved at patch time so the runtime never guesses.
MTA_FLAGS_PATH = "@@FLAGS@@"
_MTA_STATE = {"on": None}


def _mta_enabled() -> bool:
    """True when mta_flags.json asks for the plain tensor add in the MoE tail.

    Read once per process; the per-runner decision is cached in
    ``AscendMoERunner.__init__`` so the hot path never touches this.
    """
    st = _MTA_STATE["on"]
    if st is None:
        try:
            with open(MTA_FLAGS_PATH, "r", encoding="utf-8") as _f:
                st = bool(json.load(_f).get("moe_tail_plain_add", False))
        except Exception:  # noqa: BLE001 - missing/bad flag file means OFF
            st = False
        _MTA_STATE["on"] = st
    return st


def _plain_tail_add_enabled() -> bool:
    """Whether the MoE tail combine may use a plain tensor add.

    ``torch._foreach_add`` is required while the superkernel is in use: the
    superkernel generation path only accepts the combine through the
    multi-tensor op, and a plain ``aclnnAdd`` disconnects the graph. Static
    kernel does not impose that requirement. Outside the superkernel both forms
    are bit-identical elementwise adds, and the plain one avoids one op launch
    per MoE layer.

    Gated on top of upstream's rule: our flag must also be ON.
    """
    if not _mta_enabled():
        return False
    try:
        compilation_config = _mta_get_ascend_config().ascend_compilation_config
    except RuntimeError:
        # Runners built outside ``init_ascend_config`` keep the graph-safe
        # default.
        return False
    return not compilation_config.enable_super_kernel
# --- MTA ---


'''
CLASS_BLOCK = CLASS_ANCHOR + '''    # --- MTA ---
    # Keeps the graph-safe path for instances built without ``__init__``;
    # ``__init__`` overrides it with the mode resolved from the config.
    _plain_tail_add: bool = False
    # --- MTA ---

'''

# Anchor 3: cache the resolved mode once, right after hidden_size is set.
INIT_ANCHOR = "        self.hidden_size = moe_config.hidden_dim\n"
INIT_BLOCK = INIT_ANCHOR + '''        # --- MTA ---
        # Resolved once so the hot path never reads the config (upstream #22969).
        self._plain_tail_add = _plain_tail_add_enabled()
        # --- MTA ---
'''

# Anchor 4: the combine call site.
CALL_ORIG = "            result = torch._foreach_add([shared_output], [fused_output])[0]\n"
CALL_PATCHED = "            result = self._combine_shared_and_routed_output(shared_output, fused_output)  # --- MTA ---\n"

# Anchor 5: append the method right before ``is_internal_router``.
METHOD_ANCHOR = "    @property\n    def is_internal_router(self) -> bool:\n"
METHOD_BLOCK = '''    # --- MTA ---
    def _combine_shared_and_routed_output(
        self,
        shared_output: torch.Tensor,
        fused_output: torch.Tensor,
    ) -> torch.Tensor:
        """Sum the shared and routed MoE outputs.

        Both branches are the same bf16 elementwise add and produce identical
        results; they only differ in the kernel that performs it. The plain add
        is used unless a graph mode requires the multi-tensor form, which is
        decided once in ``__init__``. Upstream #22969.
        """
        if self._plain_tail_add:
            return shared_output + fused_output
        return torch._foreach_add([shared_output], [fused_output])[0]
    # --- MTA ---

'''
METHOD_PATCHED = METHOD_BLOCK + METHOD_ANCHOR


def _read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def _write(p, s):
    tmp = p + ".mta.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(s)
    os.replace(tmp, p)


def _count(s, needle):
    return s.count(needle)


def check(src=None):
    """Dry run: verify every anchor is uniquely present."""
    s = src if src is not None else _read(FM_FILE)
    problems = []
    if MARK in s:
        return ["already patched (marker present) -- use --status/--revert"], s
    for name, needle in (
        ("import", IMPORT_ANCHOR),
        ("class", CLASS_ANCHOR),
        ("init", INIT_ANCHOR),
        ("call", CALL_ORIG),
        ("method", METHOD_ANCHOR),
    ):
        n = _count(s, needle)
        if n != 1:
            problems.append(f"anchor '{name}' found {n} times (need exactly 1)")
    return problems, s


def apply():
    if not os.path.isfile(FM_FILE):
        print(f"[MTA] target missing: {FM_FILE}")
        return 1
    problems, s = check()
    if problems:
        # Already patched (e.g. hook replay on a container restart): that is the
        # desired end state, so report it and only verify integrity.
        if len(problems) == 1 and problems[0].startswith("already patched"):
            keep = s.count("torch._foreach_add([shared_output], [fused_output])[0]")
            print(f"[MTA] idempotent: already applied (foreach-fallback occurrences={keep})")
            if keep != 1:
                print("[MTA] INTEGRITY FAIL: foreach fallback not exactly once")
                return 4
            return status()
        for p in problems:
            print(f"[MTA] ANCHOR FAIL: {p}")
        return 2

    bak = FM_FILE + BAK
    if not os.path.isfile(bak):
        shutil.copy2(FM_FILE, bak)
        print(f"[MTA] backup -> {bak}")

    orig = s
    s = s.replace(IMPORT_ANCHOR, IMPORT_BLOCK, 1)
    s = s.replace(CLASS_ANCHOR, HELPER_BLOCK.replace("@@FLAGS@@", FLAGS) + CLASS_BLOCK, 1)
    s = s.replace(INIT_ANCHOR, INIT_BLOCK, 1)
    s = s.replace(CALL_ORIG, CALL_PATCHED, 1)
    s = s.replace(METHOD_ANCHOR, METHOD_PATCHED, 1)

    # Post-write self-check: the patched module must still parse, and the
    # original foreach statement must survive exactly once inside the method.
    try:
        compile(s, FM_FILE, "exec")
    except SyntaxError as e:
        print(f"[MTA] ABORT syntax error after patch: {e}")
        return 3
    if s.count("torch._foreach_add([shared_output], [fused_output])[0]") != 1:
        print("[MTA] ABORT: foreach fallback not preserved exactly once")
        return 4

    if s == orig:
        print("[MTA] no change (anchors not applied)")
        return 5
    _write(FM_FILE, s)
    py_compile.compile(FM_FILE, doraise=False)
    print(f"[MTA] applied to {FM_FILE} (+{len(s) - len(orig)} chars)")
    if not os.path.isfile(FLAGS):
        os.makedirs(os.path.dirname(FLAGS), exist_ok=True)
        with open(FLAGS, "w", encoding="utf-8") as f:
            json.dump({"moe_tail_plain_add": False}, f)
            f.write("\n")
        print(f"[MTA] created gate file (OFF): {FLAGS}")
    return status()


def revert():
    bak = FM_FILE + BAK
    if not os.path.isfile(bak):
        print(f"[MTA] no backup at {bak}; nothing to revert")
        return 0
    shutil.copy2(bak, FM_FILE)
    ok = filecmp.cmp(bak, FM_FILE, shallow=False)
    print(f"[MTA] reverted from {bak} (byte-identical={ok})")
    return 0 if ok else 1


def status():
    s = _read(FM_FILE) if os.path.isfile(FM_FILE) else ""
    patched = MARK in s
    gate = None
    if os.path.isfile(FLAGS):
        try:
            gate = bool(json.loads(_read(FLAGS)).get("moe_tail_plain_add", False))
        except Exception:  # noqa: BLE001
            gate = "BAD"
    eff = "PLAIN(npu add)" if (patched and gate is True) else "FOREACH(baseline)"
    print(f"[MTA] file={FM_FILE}")
    print(f"[MTA] payload_present={patched}  gate={gate}  -> effective={eff}")
    print(f"[MTA] foreach-fallback occurrences={s.count('torch._foreach_add([shared_output], [fused_output])[0]')}")
    return 0


def set_gate(on):
    os.makedirs(os.path.dirname(FLAGS), exist_ok=True)
    cur = {}
    if os.path.isfile(FLAGS):
        try:
            cur = json.loads(_read(FLAGS))
        except Exception:  # noqa: BLE001
            cur = {}
    cur["moe_tail_plain_add"] = bool(on)
    with open(FLAGS, "w", encoding="utf-8") as f:
        json.dump(cur, f)
        f.write("\n")
    print(f"[MTA] gate -> {bool(on)}  ({FLAGS})")
    return status()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--on", action="store_true")
    ap.add_argument("--off", action="store_true")
    a = ap.parse_args(argv)
    if a.apply:
        return apply()
    if a.revert:
        return revert()
    if a.check:
        problems, _ = check()
        print("[MTA] check:", "OK" if not problems else problems)
        return 0 if not problems else 2
    if a.on:
        return set_gate(True)
    if a.off:
        return set_gate(False)
    return status()


if __name__ == "__main__":
    sys.exit(main())
