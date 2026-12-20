#!/usr/bin/env python3
"""H3a: fast mc2_mask update in set_additional_forward_context (env-gated).

Problem (non-profiled py-spy on 108 + 108 microbench, 2026-12-20 00:52-01:10):
  * py-spy wall sampling (20Hz, 18s, 7 code512 requests, worker main thread 359
    samples): the *exclusive* leaf at platform.py:952/953
    (`mc2_mask[:num_actual_tokens] = True; mc2_mask[num_actual_tokens:] = False`)
    is 5.3% of main-thread wall (~1.4 ms/step), i.e. real (not profiler-inflated).
  * 108 microbench (NPU torch.bool tensor, container): the current pattern
    `reserved[:P]; m[:A]=True; m[A:]=False` costs **87-110 us/call** (dispatch-bound,
    independent of P 8..4096); `reserved[:P]` view alone 4.9us; a single
    `view.copy_(cached_bool_template)` costs **35-38 us/call**; skipping an
    unchanged (P,A) entirely costs only the 4.9us view lookup.
  * set_additional_forward_context is called ~3x/step (target + draft graph replays).
    Consecutive replays often repeat the same (padded_num_tokens, num_actual_tokens).

Fix (strictly same semantics, same storage/pointer):
  * keep writing into `_reserved_mc2_mask[:padded]` (so graph-captured pointers and
    view semantics are unchanged); replace the 2 Python slice-assignments with one
    `view.copy_(template)` where `template` is a cached bool tensor of length
    `padded` with `[True]*actual + [False]*(padded-actual)`.
  * if the last write for this reserved buffer already wrote exactly the same
    (padded, actual), skip the copy completely (content already correct; only these
    two call sites write _reserved_mc2_mask and both go through this helper).
Env gate `Q4_MC2_MASK_FAST=1` (start.sh export); without it the helper executes the
original 3 lines verbatim.

Patched files (container):
  vllm_ascend/ascend_forward_context.py  (+ helper appended; call site at ~L223)
  vllm_ascend/platform.py                (call site at ~L949, lazy import of helper)
Both files sha on 109/110: platform c037d714..., ascend_forward_context 8dee42c5...
(108 platform differs 66faea3f, anchors identical).

Usage (inside container): python3 apply_q4_mc2_mask_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
P1 = os.path.join(WS, "vllm-ascend", "vllm_ascend", "platform.py")
P2 = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ascend_forward_context.py")
BAK1 = P1 + ".orig_q4mc2mask"
BAK2 = P2 + ".orig_q4mc2mask"

A1 = (
    "            reserved_mc2_mask = get_mc2_mask()\n"
    "            if reserved_mc2_mask is not None:\n"
    "                mc2_mask = reserved_mc2_mask[:padded_num_tokens]\n"
    "                mc2_mask[:num_actual_tokens] = True\n"
    "                mc2_mask[num_actual_tokens:] = False\n"
)
R1 = (
    "            reserved_mc2_mask = get_mc2_mask()\n"
    "            if reserved_mc2_mask is not None:\n"
    "                # [q4-mc2-mask-fast] one cached-copy instead of 2 python slice-assigns\n"
    "                from vllm_ascend.ascend_forward_context import q4_update_mc2_mask as _q4_upd_mc2\n"
    "                mc2_mask = _q4_upd_mc2(reserved_mc2_mask, padded_num_tokens, num_actual_tokens)\n"
)

A2 = (
    "            reserved_mc2_mask = get_mc2_mask()\n"
    "            if reserved_mc2_mask is not None:\n"
    "                mc2_mask = reserved_mc2_mask[: forward_context.padded_num_tokens]\n"
    "                mc2_mask[:num_actual_tokens] = True\n"
    "                mc2_mask[num_actual_tokens:] = False\n"
    "                forward_context.mc2_mask = mc2_mask\n"
)
R2 = (
    "            reserved_mc2_mask = get_mc2_mask()\n"
    "            if reserved_mc2_mask is not None:\n"
    "                # [q4-mc2-mask-fast] one cached-copy instead of 2 python slice-assigns\n"
    "                mc2_mask = q4_update_mc2_mask(reserved_mc2_mask, forward_context.padded_num_tokens, num_actual_tokens)\n"
    "                forward_context.mc2_mask = mc2_mask\n"
)

HELPER = '''# [q4-mc2-mask-fast] begin
try:
    import os as _q4_mc2_os

    _Q4_MC2_MASK_VIEWS = {}
    _Q4_MC2_MASK_TPL = {}
    _Q4_MC2_MASK_LAST = {}
    _Q4_MC2_LOG = {"logged": False, "hit": 0, "miss": 0}

    def q4_update_mc2_mask(reserved, padded_num_tokens, num_actual_tokens):
        padded = int(padded_num_tokens)
        actual = int(num_actual_tokens)
        if _q4_mc2_os.environ.get("Q4_MC2_MASK_FAST", "0") != "1":
            mask = reserved[:padded]
            mask[:actual] = True
            mask[actual:] = False
            return mask
        if not _Q4_MC2_LOG["logged"]:
            _Q4_MC2_LOG["logged"] = True
            print("[q4-mc2-mask-fast] active: first call padded=%d actual=%d device=%s" % (padded, actual, reserved.device), flush=True)
        rid = id(reserved)
        vkey = (rid, padded)
        ventry = _Q4_MC2_MASK_VIEWS.get(vkey)
        if ventry is None or ventry[0] is not reserved:
            if len(_Q4_MC2_MASK_VIEWS) > 256:
                _Q4_MC2_MASK_VIEWS.clear()
            ventry = (reserved, reserved[:padded])
            _Q4_MC2_MASK_VIEWS[vkey] = ventry
        view = ventry[1]
        last = _Q4_MC2_MASK_LAST.get(rid)
        if last is not None and last[0] is reserved and last[1] == padded and last[2] == actual:
            _Q4_MC2_LOG["hit"] += 1
            return view
        tkey = (rid, padded, actual)
        tentry = _Q4_MC2_MASK_TPL.get(tkey)
        if tentry is None or tentry[0] is not reserved:
            if len(_Q4_MC2_MASK_TPL) > 512:
                _Q4_MC2_MASK_TPL.clear()
            tpl = torch.empty(padded, dtype=torch.bool, device=reserved.device)
            if actual > 0:
                tpl[:actual] = True
            if actual < padded:
                tpl[actual:] = False
            tentry = (reserved, tpl)
            _Q4_MC2_MASK_TPL[tkey] = tentry
        view.copy_(tentry[1])
        _Q4_MC2_LOG["miss"] += 1
        _Q4_MC2_MASK_LAST[rid] = (reserved, padded, actual)
        return view
except Exception as _q4_mc2_e:  # pragma: no cover
    print("[q4-mc2-mask-fast] install failed: %s: %s" % (type(_q4_mc2_e).__name__, str(_q4_mc2_e)[:200]), flush=True)
# [q4-mc2-mask-fast] end
'''

MARKERS = ("[q4-mc2-mask-fast]", "q4_update_mc2_mask", "_Q4_MC2_MASK_TPL")


def _ast_ok(text, name):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, "%s: %s" % (name, e)


def status():
    ok = True
    for p in (P1, P2):
        src = open(p).read() if os.path.exists(p) else ""
        has = all(m in src for m in ("[q4-mc2-mask-fast]", "q4_update_mc2_mask"))
        print("[q4-mc2-mask-fast] %s applied=%s" % (os.path.basename(p), has))
        ok = ok and has
    return 0 if ok else 1


def apply():
    s1 = open(P1).read()
    s2 = open(P2).read()
    if "[q4-mc2-mask-fast]" in s1 and "[q4-mc2-mask-fast]" in s2:
        print("[q4-mc2-mask-fast] already applied")
        return status()
    if "[q4-mc2-mask-fast]" in s1 or "[q4-mc2-mask-fast]" in s2:
        print("[q4-mc2-mask-fast] PARTIAL state; refuse")
        return 2
    if s1.count(A1) != 1:
        print("[q4-mc2-mask-fast] platform anchor count=%d (need 1)" % s1.count(A1))
        return 3
    if s2.count(A2) != 1:
        print("[q4-mc2-mask-fast] ascend_forward_context anchor count=%d (need 1)" % s2.count(A2))
        return 3
    n1 = s1.replace(A1, R1, 1)
    n2 = s2.replace(A2, R2, 1) + "\n" + HELPER
    for txt, nm in ((n1, "platform.py"), (n2, "ascend_forward_context.py")):
        ok, err = _ast_ok(txt, nm)
        if not ok:
            print("[q4-mc2-mask-fast] REFUSE syntax:", err)
            return 4
    if not os.path.exists(BAK1):
        open(BAK1, "w").write(s1)
    if not os.path.exists(BAK2):
        open(BAK2, "w").write(s2)
    open(P1, "w").write(n1)
    open(P2, "w").write(n2)
    print("[q4-mc2-mask-fast] patched platform.py + ascend_forward_context.py (AST ok)")
    return status()


def revert():
    done = False
    if os.path.exists(BAK1):
        open(P1, "w").write(open(BAK1).read()); done = True
    if os.path.exists(BAK2):
        open(P2, "w").write(open(BAK2).read()); done = True
    print("[q4-mc2-mask-fast] reverted=%s" % done)
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
