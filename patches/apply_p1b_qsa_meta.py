#!/usr/bin/env python3
"""P1b: restore upstream single-kernel QSA metadata builder, safely.

Difference from P1: P1 replaced the PDL call line with a *comment*, leaving
``if launch_pdl:`` with an empty body -> SyntaxError "expected an indented
block".  P1b replaces the call with ``pass`` at the same indentation, so the
block stays non-empty.  Idempotent; always re-applies from the pristine
``*.orig_p1`` backup so it also repairs a container already broken by P1.
"""
import ast
import os
import sys

WS = os.environ.get("P1_WS", "/vllm-workspace")
CACHE = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "common", "qsa_cache.py")
QSA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "qsa.py")
PDL = "tl.extra.cuda.gdc_launch_dependents()"
MARK = "[p1b-ascend]"
BAK = ".orig_p1"
OLD_ASSIGN = "qsa_cache.build_qsa_metadata = qsa_cache._build_qsa_metadata_torch"
NEW_ASSIGN = (
    "# [p1b-ascend] use upstream single-kernel builder (PDL neutralised)\n"
    "qsa_cache.build_qsa_metadata = qsa_cache.build_qsa_metadata_triton"
)


def _restore():
    n = 0
    for p in (CACHE, QSA):
        b = p + BAK
        if os.path.exists(b):
            open(p, "w").write(open(b).read())
            n += 1
    return n


def apply():
    if _restore():
        print("[p1b] restored pristine sources from %s backup" % BAK)
    for p in (CACHE, QSA):
        if not os.path.isfile(p):
            print("[p1b] MISSING %s" % p)
            return 2
        if not os.path.exists(p + BAK):
            open(p + BAK, "w").write(open(p).read())

    out, hits = [], 0
    for line in open(CACHE).read().splitlines():
        if PDL in line:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + "pass  # " + MARK + " PDL neutralised (launch_pdl always False on NPU)")
            hits += 1
        else:
            out.append(line)
    open(CACHE, "w").write("\n".join(out) + "\n")
    print("[p1b] qsa_cache.py: %d PDL call(s) -> pass" % hits)

    src = open(QSA).read()
    if OLD_ASSIGN in src:
        open(QSA, "w").write(src.replace(OLD_ASSIGN, NEW_ASSIGN, 1))
        print("[p1b] qsa.py: repointed to build_qsa_metadata_triton")
    elif "build_qsa_metadata_triton" in src:
        print("[p1b] qsa.py: already repointed")
    else:
        print("[p1b] qsa.py: ASSIGN ANCHOR MISSING")
        return 3
    return status()


def status():
    cs, qs = open(CACHE).read(), open(QSA).read()
    live = sum(1 for l in cs.splitlines() if PDL in l)
    triton = ("build_qsa_metadata_triton" in qs) and (OLD_ASSIGN not in qs)
    syn_ok = True
    for p in (CACHE, QSA):
        try:
            ast.parse(open(p).read())
        except SyntaxError as e:
            syn_ok = False
            print("[p1b] SYNTAX_ERROR %s line %s: %s" % (p, e.lineno, e.msg))
    print("[p1b] status: live_pdl_calls=%d triton_builder=%s syntax_ok=%s" % (live, triton, syn_ok))
    return 0 if (live == 0 and triton and syn_ok) else 1


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[p1b] reverted %d file(s) from %s" % (_restore(), BAK))
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
