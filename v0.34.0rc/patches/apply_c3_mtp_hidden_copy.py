#!/usr/bin/env python3
"""C3 patch (idempotent): make the MTP hidden handoff copy an opaque custom op.

Root cause (109 v0.34 trace, opt108/node109/C3C4_REPORT.md):
  vllm/models/qwen4_exp/amd/model.py line 608 does
      self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)
  inside the torch.compile'd target forward. `_mtp_hidden_buffer` is a
  [16384, 8192] graph input; AOTAutograd/Inductor functionalizes the slice
  write into slice_scatter (clone of the whole 256MiB buffer + copy-back),
  costing two full-buffer TensorMoves per decode step (~1.64ms/step).

This patch wraps the prefix copy in a vLLM custom op declaring
mutates_args=["buffer"], so the compile graph keeps it as an opaque side
effect and only copies the first n rows (6 x 8192 in decode, 96KiB).

Usage:
  python3 apply_c3_mtp_hidden_copy.py [--apply]   # default action
  python3 apply_c3_mtp_hidden_copy.py --status
  python3 apply_c3_mtp_hidden_copy.py --revert

Env:
  Q4_VLLM_WS   vllm workspace inside the container (default /vllm-workspace)

Exit codes: 0 ok, 1 not applied / mismatch, 2 error.
"""
import argparse
import ast
import os
import re
import sys

WS = os.environ.get("Q4_VLLM_WS", "/vllm-workspace")
MODEL = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "amd", "model.py")
BAK = MODEL + ".orig_c3"
MARK = "# [c3-mtp-hidden-copy]"

OLD_BLOCK = (
    "            num_tokens = multi_hidden.shape[0]\n"
    "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)"
)
NEW_BLOCK = (
    "            # [c3-mtp-hidden-copy] opaque op avoids full-buffer slice_scatter clones\n"
    "            torch.ops.vllm.q4_mtp_hidden_copy(self._mtp_hidden_buffer, multi_hidden)"
)
NEW_BLOCK_RE = re.compile(
    r"^            # \[c3-mtp-hidden-copy\] opaque op avoids full-buffer slice_scatter clones\n"
    r"            torch\.ops\.vllm\.q4_mtp_hidden_copy\(self\._mtp_hidden_buffer, multi_hidden\)$",
    re.M,
)

HELPER = '''# [c3-mtp-hidden-copy] begin
from vllm.utils.torch_utils import direct_register_custom_op as _c3_direct_register_custom_op


def _c3_mtp_hidden_copy(buffer: torch.Tensor, src: torch.Tensor) -> None:
    """In-place prefix copy for the MTP hidden handoff buffer.

    Registered as an opaque mutating op so torch.compile/AOTAutograd does not
    functionalize buffer[:n].copy_(src) into a full-buffer slice_scatter
    (which cloned the whole [16384, 8192] buffer twice per decode step).
    """
    n = src.shape[0]
    buffer[:n].copy_(src)


def _c3_mtp_hidden_copy_fake(buffer: torch.Tensor, src: torch.Tensor) -> None:
    return None


_c3_direct_register_custom_op(
    op_name="q4_mtp_hidden_copy",
    op_func=_c3_mtp_hidden_copy,
    mutates_args=["buffer"],
    fake_impl=_c3_mtp_hidden_copy_fake,
)
# [c3-mtp-hidden-copy] end


'''

ANCHOR = "import torch\nfrom torch import nn\n"


def _read(path=MODEL):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def is_applied(src):
    return MARK in src and OLD_BLOCK not in src and NEW_BLOCK_RE.search(src) is not None


def status(src=None):
    if src is None:
        src = _read()
    applied = is_applied(src)
    helper = HELPER.strip() in src
    old_line = "self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)" in src
    ok, err = _syntax_ok(src)
    print("[c3] applied=%s helper=%s old_slice_copy=%s syntax_ok=%s %s"
          % (applied, helper, old_line, ok, err))
    return 0 if applied and ok else 1


def apply():
    src = _read()
    if is_applied(src):
        print("[c3] already applied")
        return status(src)
    # Restore pristine from backup first when re-applying after an earlier edit.
    if os.path.exists(BAK):
        with open(BAK, "r", encoding="utf-8") as f:
            src0 = f.read()
        if not is_applied(src0):
            src = src0
            print("[c3] restored pristine from %s before re-apply" % BAK)
    if MARK in src and OLD_BLOCK not in src:
        # Partially/fully patched without a matching backup: treat as applied.
        ok, err = _syntax_ok(src)
        print("[c3] marker present but block does not match pristine; applied=%s syntax_ok=%s %s"
              % (NEW_BLOCK_RE.search(src) is not None, ok, err))
        return 0 if ok else 1

    if src.count(OLD_BLOCK) != 1:
        print("[c3] ERROR: expected exactly one target block, found %d" % src.count(OLD_BLOCK))
        return 2
    if src.count(ANCHOR) != 1:
        print("[c3] ERROR: import anchor not found exactly once (count=%d)" % src.count(ANCHOR))
        return 2
    if MARK in src:
        print("[c3] ERROR: marker present before apply; refusing to double-patch")
        return 2

    if not os.path.exists(BAK):
        with open(BAK, "w", encoding="utf-8") as f:
            f.write(src)
        print("[c3] backup -> %s" % BAK)

    new = src.replace(ANCHOR, ANCHOR + "\n" + HELPER, 1)
    new = new.replace(OLD_BLOCK, NEW_BLOCK, 1)
    ok, err = _syntax_ok(new)
    if not ok:
        print("[c3] ERROR: syntax check failed after patch: %s" % err)
        return 2
    with open(MODEL, "w", encoding="utf-8") as f:
        f.write(new)
    print("[c3] patched %s" % MODEL)
    return status(new)


def revert():
    if not os.path.exists(BAK):
        print("[c3] no backup %s; nothing to revert" % BAK)
        return 1
    with open(BAK, "r", encoding="utf-8") as f:
        src = f.read()
    ok, err = _syntax_ok(src)
    if not ok:
        print("[c3] WARNING: backup syntax error: %s" % err)
    with open(MODEL, "w", encoding="utf-8") as f:
        f.write(src)
    print("[c3] reverted %s from %s" % (MODEL, BAK))
    return 0


def main():
    ap = argparse.ArgumentParser(description="C3 MTP hidden buffer copy custom-op patch")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="apply (default)")
    g.add_argument("--revert", action="store_true", help="restore .orig_c3 backup")
    g.add_argument("--status", "--check", action="store_true", help="print state only")
    args = ap.parse_args()
    try:
        if args.status:
            return status()
        if args.revert:
            return revert()
        return apply()
    except FileNotFoundError as e:
        print("[c3] ERROR: file not found: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
