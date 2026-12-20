#!/usr/bin/env python3
"""opt2-genopt G2: enable vLLM's Triton greedy_argmax path on Ascend NPU.

Why
---
`vllm/v1/worker/gpu/sample/greedy_argmax.py::greedy_argmax` has a 2-kernel Triton
implementation (`_argmax_partial` + `_argmax_finish`, BLOCK=4096 splits=61 for
vocab 248320) that treats NaN as -inf and breaks ties to the first index, but its
guard requires `logits.is_cuda` -- which is False for NPU tensors, so the MTP
drafter's 5x/step greedy sampling falls back to the torch chain
`masked_fill(isnan, -inf).argmax(-1)` = NotEqual + MaskedFill + ArgMaxV2 (+Cast).

108 read-only microbench (2026-12-19 20:14, NPUGraph slope, [1,248320] bf16):
  torch fallback 47.4us -> Triton path **5.66us** (-41.7us/call; 5 calls/step
  => -0.21ms/step device upper bound); correctness exact on randn / NaN / all-zero
  tie / partial tie / M=6 (all eq=True; NaN->-inf, ties->first index).

Patch (idempotent, surgical, AST-checked, inert unless env=1):
  vllm/vllm/v1/worker/gpu/sample/greedy_argmax.py
    - `import os` + module constant `_Q4_GREEDY_ARGMAX_NPU`
    - guard: allow `logits.device.type == "npu"` when env is on
Env: Q4_GREEDY_ARGMAX_NPU=1 (default 0); Q4_WS (default /vllm-workspace).
Usage: python3 apply_greedy_argmax_npu.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm", "vllm", "v1", "worker", "gpu", "sample", "greedy_argmax.py")
ENV_NAME = "Q4_GREEDY_ARGMAX_NPU"
MARK = "[greedy-argmax-npu]"

IMPORT_OLD = "import torch\n\nfrom vllm.triton_utils import tl, triton\n"
IMPORT_NEW = """import os  # [greedy-argmax-npu]

import torch

from vllm.triton_utils import tl, triton

# [greedy-argmax-npu] allow the Triton 2-kernel argmax path on Ascend NPU (inert by default)
_Q4_GREEDY_ARGMAX_NPU = os.environ.get("Q4_GREEDY_ARGMAX_NPU", "0") == "1"
"""

COND_OLD = """    if (
        not logits.is_cuda
        or logits.dtype not in (torch.bfloat16, torch.float32)
"""
COND_NEW = """    if (
        not (
            logits.is_cuda
            or (logits.device.type == "npu" and _Q4_GREEDY_ARGMAX_NPU)  # [greedy-argmax-npu]
        )
        or logits.dtype not in (torch.bfloat16, torch.float32)
"""


def _parse(src):
    try:
        return ast.parse(src), None
    except SyntaxError as e:
        return None, e


def _patched_check(src):
    tree, err = _parse(src)
    if tree is None:
        return False, "syntax: line %s %s" % (err.lineno, err.msg)
    ok = (IMPORT_NEW in src and COND_NEW in src and COND_OLD not in src
          and "def greedy_argmax(" in src and "_argmax_partial" in src)
    return ok, ""


def status():
    if not os.path.isfile(FILE):
        print("[ganpu] MISSING %s" % FILE)
        return 2
    ok, msg = _patched_check(open(FILE).read())
    print("[ganpu] greedy_argmax.py %s %s (env %s=%s)" % ("patched=True" if ok else "patched=False", msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    print("[ganpu] status: patched=%s (env %s=%s)" % (ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return 0 if ok else 1


def apply():
    if not os.path.isfile(FILE):
        print("[ganpu] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, msg = _patched_check(src)
    if ok:
        print("[ganpu] greedy_argmax.py already patched")
        return status()
    if msg:
        print("[ganpu] REFUSE %s" % msg)
        return 4
    if src.count(IMPORT_OLD) != 1 or src.count(COND_OLD) != 1:
        print("[ganpu] anchor count import=%d cond=%d" % (src.count(IMPORT_OLD), src.count(COND_OLD)))
        return 3
    if not os.path.exists(FILE + ".orig_greedyargmaxnpu"):
        open(FILE + ".orig_greedyargmaxnpu", "w").write(src)
    out = src.replace(IMPORT_OLD, IMPORT_NEW, 1).replace(COND_OLD, COND_NEW, 1)
    tree, err = _parse(out)
    if tree is None:
        print("[ganpu] REFUSE syntax line %s: %s" % (err.lineno, err.msg))
        return 4
    ok2, msg2 = _patched_check(out)
    if not ok2:
        print("[ganpu] REFUSE check failed: %s" % msg2)
        return 4
    open(FILE, "w").write(out)
    print("[ganpu] greedy_argmax.py patched (inert until %s=1)" % ENV_NAME)
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if IMPORT_NEW in src or COND_NEW in src:
        out = src.replace(IMPORT_NEW, IMPORT_OLD, 1).replace(COND_NEW, COND_OLD, 1)
        open(FILE, "w").write(out)
        return 1
    if os.path.exists(FILE + ".orig_greedyargmaxnpu"):
        open(FILE, "w").write(open(FILE + ".orig_greedyargmaxnpu").read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[ganpu] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
