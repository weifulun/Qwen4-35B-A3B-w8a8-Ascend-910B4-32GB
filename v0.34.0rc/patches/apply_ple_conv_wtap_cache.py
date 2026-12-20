#!/usr/bin/env python3
"""opt2-genopt G3 (small, safe): cache the PLE short-conv weights_by_tap transpose.

Why
---
`vllm_ascend/ops/triton_ple.py` runs `weights_by_tap = conv_weights.transpose(0, 1).contiguous()`
on EVERY PLE short-conv call (ple_conv_spec / ple_conv_prefill / ple_conv_decode).
conv_weights is `self.conv1d.weight.squeeze(1)` = static [8192, 4] bf16 (64KB), so the
[8192,4] -> [4,8192] copy (trace: `aclnnInplaceCopy_Transpose` 17.5us, 1/step, captured
into the target decode graph) is redundant after the first forward: cache it keyed by
the source tensor identity (data_ptr + shape + dtype + device + stride) and keep a
reference so the storage cannot be reused while cached.

Only one PLE layer exists (ple_layer_ids=[2]); the transpose is 1 call/step in the
target graph. Gain is small (trace 17.5us; real ~4-8us => ~0.005-0.01ms/step) but it is
zero-risk and removes a kernel from the decode graph (cache is populated by the warmup /
profile forward before graph capture, so the captured graph no longer records it).

Patch (idempotent, surgical, AST-checked, inert unless env=1):
  vllm-ascend/vllm_ascend/ops/triton_ple.py
    - add `_q4_wtap_contiguous(conv_weights)` cache helper (import os + dict)
    - replace the 3 `weights_by_tap = conv_weights.transpose(0, 1).contiguous()`
      with `weights_by_tap = _q4_wtap_contiguous(conv_weights)`
Env: Q4_PLE_WTAP_CACHE=1 (default 0); Q4_WS (default /vllm-workspace).
Usage: python3 apply_ple_conv_wtap_cache.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "triton_ple.py")
ENV_NAME = "Q4_PLE_WTAP_CACHE"
MARK = "[ple-wtap-cache]"
OLD_LINE = "    weights_by_tap = conv_weights.transpose(0, 1).contiguous()\n"
NEW_LINE = "    weights_by_tap = _q4_wtap_contiguous(conv_weights)  # [ple-wtap-cache]\n"

HELPER = '''

# [ple-wtap-cache] cache the static PLE short-conv weight transpose ([C,K] -> [K,C]).
_Q4_WTAP_CACHE = {}
_Q4_WTAP_CACHE_ENABLED = os.environ.get("Q4_PLE_WTAP_CACHE", "0") == "1"


def _q4_wtap_contiguous(conv_weights: torch.Tensor) -> torch.Tensor:
    if not _Q4_WTAP_CACHE_ENABLED:
        return conv_weights.transpose(0, 1).contiguous()
    key = (
        conv_weights.data_ptr(),
        tuple(conv_weights.shape),
        conv_weights.dtype,
        str(conv_weights.device),
        tuple(conv_weights.stride()),
    )
    hit = _Q4_WTAP_CACHE.get(key)
    if hit is not None:
        return hit[1]
    out = conv_weights.transpose(0, 1).contiguous()
    if len(_Q4_WTAP_CACHE) > 8:
        _Q4_WTAP_CACHE.clear()
    # keep the source tensor alive so its data_ptr cannot be reused while cached
    _Q4_WTAP_CACHE[key] = (conv_weights, out)
    return out
'''

IMPORT_ANCHOR = "from vllm.triton_utils import tl, triton\n"
IMPORT_NEW = "import os  # [ple-wtap-cache]\n\nfrom vllm.triton_utils import tl, triton\n"

# insert helper after the imports block: after the last import line
INSERT_ANCHOR = "from vllm.v1.attention.backends.utils import NULL_BLOCK_ID\n"
INSERT_NEW = INSERT_ANCHOR + HELPER


def _parse(src):
    try:
        return ast.parse(src), None
    except SyntaxError as e:
        return None, e


def _check(src):
    tree, err = _parse(src)
    if tree is None:
        return False, "syntax: line %s %s" % (err.lineno, err.msg)
    ok = (HELPER in src and src.count(NEW_LINE) == 3 and OLD_LINE not in src
          and "_q4_wtap_contiguous" in src)
    return ok, ""


def status():
    if not os.path.isfile(FILE):
        print("[plewt] MISSING %s" % FILE)
        return 2
    ok, msg = _check(open(FILE).read())
    print("[plewt] triton_ple.py patched=%s %s (env %s=%s)" % (ok, msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    print("[plewt] status: patched=%s (env %s=%s)" % (ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return 0 if ok else 1


def apply():
    if not os.path.isfile(FILE):
        print("[plewt] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, msg = _check(src)
    if ok:
        print("[plewt] triton_ple.py already patched")
        return status()
    if msg:
        print("[plewt] REFUSE %s" % msg)
        return 4
    n = src.count(OLD_LINE)
    if n != 3:
        print("[plewt] transpose anchor count=%d (expect 3)" % n)
        return 3
    if src.count(IMPORT_ANCHOR) != 1 or src.count(INSERT_ANCHOR) != 1:
        print("[plewt] import anchor count=%d/%d" % (src.count(IMPORT_ANCHOR), src.count(INSERT_ANCHOR)))
        return 3
    if "import torch\n" not in src:
        print("[plewt] torch import missing")
        return 3
    out = src.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    out = out.replace(INSERT_ANCHOR, INSERT_NEW, 1)
    out = out.replace(OLD_LINE, NEW_LINE)
    tree, err = _parse(out)
    if tree is None:
        print("[plewt] REFUSE syntax line %s: %s" % (err.lineno, err.msg))
        return 4
    ok2, msg2 = _check(out)
    if not ok2:
        print("[plewt] REFUSE check failed: %s" % msg2)
        return 4
    if not os.path.exists(FILE + ".orig_plewtapcache"):
        open(FILE + ".orig_plewtapcache", "w").write(src)
    open(FILE, "w").write(out)
    print("[plewt] triton_ple.py patched (inert until %s=1)" % ENV_NAME)
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if HELPER in src or NEW_LINE in src or IMPORT_NEW in src:
        out = src.replace(HELPER, "", 1).replace(IMPORT_NEW, IMPORT_ANCHOR, 1)
        out = out.replace(NEW_LINE, OLD_LINE)
        open(FILE, "w").write(out)
        return 1
    if os.path.exists(FILE + ".orig_plewtapcache"):
        open(FILE, "w").write(open(FILE + ".orig_plewtapcache").read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[plewt] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
