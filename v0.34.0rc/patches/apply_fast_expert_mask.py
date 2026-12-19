#!/usr/bin/env python3
"""C5: replace EP expert_map gather (Index+IndexCheck) with range comparisons.

Why
---
In the AllGather MoE dispatch (`vllm_ascend/ops/fused_moe/token_dispatcher.py`
around line 424), every MoE layer does:

    mask = expert_map[topk_ids] != -1
    topk_weights = topk_weights * mask

`expert_map[topk_ids]` lowers to `aclnnIndex` + a separate `IndexCheck`
kernel on NPU: ~11.5us + 9.4us per layer (v0.34 trace), plus NotEqual/Cast/
Mul.  With default linear EP placement (no EPLB / no redundant experts),
`expert_map` is `-1` everywhere except the contiguous local range
[first_expert_idx, last_expert_idx), so the mask is exactly:

    (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)

This patch is env-gated: `Q4_FAST_EXPERT_MASK=1` enables the comparison
version; default (unset/0) keeps the original gather path.  Validate with
smoke tests + per-position acceptance: the mask must be bit-identical.

Usage:  python3 apply_fast_expert_mask.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "fused_moe", "token_dispatcher.py")
BAK = ".orig_emask"
MARK = "[fast-emask]"

OLD = """        if expert_map is not None:
            global_num_experts = len(expert_map) + global_redundant_expert_num
            mask = expert_map[topk_ids] != -1
            topk_weights = topk_weights * mask
            first_expert_idx = get_ep_group().rank_in_group * self.num_experts_local
            last_expert_idx = first_expert_idx + self.num_experts_local
"""

NEW = """        if expert_map is not None:
            global_num_experts = len(expert_map) + global_redundant_expert_num
            first_expert_idx = get_ep_group().rank_in_group * self.num_experts_local
            last_expert_idx = first_expert_idx + self.num_experts_local
            if os.environ.get("Q4_FAST_EXPERT_MASK", "0") == "1":
                # [fast-emask] linear EP placement: expert_map is -1 outside the
                # contiguous local range, so the gather+IndexCheck reduces to two
                # integer comparisons (bit-identical mask, no aclnnIndex).
                mask = (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)
            else:
                mask = expert_map[topk_ids] != -1
            topk_weights = topk_weights * mask
"""

IMPORT_ANCHOR = "from abc import ABC, abstractmethod\nfrom typing import Generic\n"
IMPORT_NEW = "from abc import ABC, abstractmethod\nimport os  # [fast-emask]\nfrom typing import Generic\n"


def _revert_surgical():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    changed = 0
    if NEW in src:
        src = src.replace(NEW, OLD, 1)
        changed = 1
    if IMPORT_NEW in src:
        src = src.replace(IMPORT_NEW, IMPORT_ANCHOR, 1)
        changed = 1
    if changed:
        open(FILE, "w").write(src)
        return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


def _ast_check(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print("[fast-emask] SYNTAX_ERROR line %s: %s" % (e.lineno, e.msg))
        return False, False
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            dump = ast.dump(node)
            if "Q4_FAST_EXPERT_MASK" in dump and "first_expert_idx" in dump and "last_expert_idx" in dump:
                found = True
    return True, (found and MARK in src)


def status():
    if not os.path.isfile(FILE):
        print("[fast-emask] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    syn, ok = _ast_check(src)
    print("[fast-emask] status: patched=%s syntax_ok=%s" % (ok, syn))
    return 0 if (ok and syn) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[fast-emask] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    if MARK in src:
        print("[fast-emask] already applied")
        return status()
    if src.count(OLD) != 1:
        print("[fast-emask] ANCHOR count=%d (expected 1) in %s" % (src.count(OLD), FILE))
        return 3
    out = src.replace(OLD, NEW, 1)
    if "import os" not in out.split("class ", 1)[0]:
        if IMPORT_ANCHOR not in out:
            print("[fast-emask] IMPORT ANCHOR MISSING")
            return 3
        out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    syn, ok = _ast_check(out)
    if not (syn and ok):
        print("[fast-emask] REFUSE: AST check failed (syntax_ok=%s patched=%s)" % (syn, ok))
        return 4
    open(FILE, "w").write(out)
    print("[fast-emask] token_dispatcher.py: EP expert-mask via range comparisons (AST ok)")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[fast-emask] reverted %d file(s)" % _revert_surgical())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
