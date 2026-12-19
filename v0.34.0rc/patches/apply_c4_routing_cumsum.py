#!/usr/bin/env python3
"""C4-A patch (idempotent): source MoE group_list directly in cumsum mode.

Root cause (109 v0.34 trace, opt108/node109/C3C4_REPORT.md):
  token_dispatcher.py asks npu_moe_init_routing for group_list in count mode
  (expert_tokens_num_type=1, group_list_type=1). The fused W8A8 GMM1 op accepts
  only cumulative group_list, so every MoE layer (40/step) runs
  moe_utils.cumsum_group_list(group_list, 1, 0) -> torch.Tensor.cumsum, which
  lands on an AI_CPU Cumsum kernel: 35.1us x 40 = 1.39ms/step.

npu_moe_init_routing supports expert_tokens_num_type=0 = cumsum mode directly
(docs: 0=cumsum, 1=count, 2=key_value). Then cumsum_group_list(0, 0) returns
group_list unchanged and all 40 Cumsum kernels disappear.

This patch changes two spots in token_dispatcher.py:
  expert_tokens_num_type=1 -> 0
  group_list_type = 1      -> 0
It does NOT patch anything else. Validate first with microbench_c3c4.py
(type0 output must equal type1.to(int64).cumsum(0) with active_expert_range).

Usage:
  python3 apply_c4_routing_cumsum.py [--apply]
  python3 apply_c4_routing_cumsum.py --status
  python3 apply_c4_routing_cumsum.py --revert

Env:
  Q4_VLLM_WS   vllm workspace inside the container (default /vllm-workspace)
"""
import argparse
import ast
import os
import re
import sys

WS = os.environ.get("Q4_VLLM_WS", "/vllm-workspace")
TD = os.path.join(
    WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "token_dispatcher.py"
)
BAK = TD + ".orig_c4a"
MARK = "[c4-routing-cumsum]"

RE_TYPE = re.compile(r"^(?P<indent>\s*)expert_tokens_num_type=1,\s*$", re.M)
RE_TYPE_NEW = re.compile(
    r"^(?P<indent>\s*)expert_tokens_num_type=0,  # \[c4-routing-cumsum\].*$", re.M
)
RE_GLT = re.compile(
    r"^(?P<indent>\s*)group_list_type = 1(?P<tail>\s*#.*count.*)$", re.M
)
RE_GLT_NEW = re.compile(
    r"^(?P<indent>\s*)group_list_type = 0  # \[c4-routing-cumsum\].*$", re.M
)


def _read(path=TD):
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
    return (
        MARK in src
        and RE_TYPE.search(src) is None
        and RE_GLT.search(src) is None
        and RE_TYPE_NEW.search(src) is not None
        and RE_GLT_NEW.search(src) is not None
    )


def status(src=None):
    if src is None:
        src = _read()
    applied = is_applied(src)
    ok, err = _syntax_ok(src)
    print("[c4a] applied=%s type_count_lines=%d glt_count_lines=%d syntax_ok=%s %s"
          % (applied, len(RE_TYPE.findall(src)), len(RE_GLT.findall(src)), ok, err))
    return 0 if applied and ok else 1


def apply():
    src = _read()
    if is_applied(src):
        print("[c4a] already applied")
        return status(src)
    if os.path.exists(BAK):
        with open(BAK, "r", encoding="utf-8") as f:
            src0 = f.read()
        if not is_applied(src0):
            src = src0
            print("[c4a] restored pristine from %s before re-apply" % BAK)
    if MARK in src and not is_applied(src):
        print("[c4a] ERROR: marker present in unexpected state; refusing to patch")
        return 2
    if len(RE_TYPE.findall(src)) != 1:
        print("[c4a] ERROR: expected exactly 1 `expert_tokens_num_type=1,` line, found %d"
              % len(RE_TYPE.findall(src)))
        return 2
    if len(RE_GLT.findall(src)) != 1:
        print("[c4a] ERROR: expected exactly 1 `group_list_type = 1  # count` line, found %d"
              % len(RE_GLT.findall(src)))
        return 2

    if not os.path.exists(BAK):
        with open(BAK, "w", encoding="utf-8") as f:
            f.write(src)
        print("[c4a] backup -> %s" % BAK)

    new = RE_TYPE.sub(
        r"\g<indent>expert_tokens_num_type=0,  # [c4-routing-cumsum] cumsum mode (was 1=count)",
        src,
        count=1,
    )
    new = RE_GLT.sub(
        r"\g<indent>group_list_type = 0  # [c4-routing-cumsum] cumsum mode (was 1=count)",
        new,
        count=1,
    )
    ok, err = _syntax_ok(new)
    if not ok:
        print("[c4a] ERROR: syntax check failed after patch: %s" % err)
        return 2
    with open(TD, "w", encoding="utf-8") as f:
        f.write(new)
    print("[c4a] patched %s" % TD)
    return status(new)


def revert():
    if not os.path.exists(BAK):
        print("[c4a] no backup %s; nothing to revert" % BAK)
        return 1
    with open(BAK, "r", encoding="utf-8") as f:
        src = f.read()
    ok, err = _syntax_ok(src)
    if not ok:
        print("[c4a] WARNING: backup syntax error: %s" % err)
    with open(TD, "w", encoding="utf-8") as f:
        f.write(src)
    print("[c4a] reverted %s from %s" % (TD, BAK))
    return 0


def main():
    ap = argparse.ArgumentParser(description="C4-A routing cumsum-mode patch")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--apply", action="store_true", help="apply (default)")
    g.add_argument("--revert", action="store_true", help="restore .orig_c4a backup")
    g.add_argument("--status", "--check", action="store_true", help="print state only")
    args = ap.parse_args()
    try:
        if args.status:
            return status()
        if args.revert:
            return revert()
        return apply()
    except FileNotFoundError as e:
        print("[c4a] ERROR: file not found: %s" % e)
        return 2


if __name__ == "__main__":
    sys.exit(main())
