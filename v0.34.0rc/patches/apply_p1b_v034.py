#!/usr/bin/env python3
"""P1b (v0.34 port): restore upstream single-kernel Triton QSA metadata builder
by neutralising the CUDA-PDL intrinsics so the kernel compiles on Ascend.

v0.34 layout:
  - indexer kernel : /vllm-workspace/vllm/vllm/models/qwen4_exp/common/qsa_indexer.py
  - ascend selector: /vllm-workspace/vllm-ascend/vllm_ascend/models/qwen4_exp/qsa.py
Original v0.32 patch: github-repo/patches/apply_p1b_qsa_meta.py (104: single-stream +8~12%).
Idempotent; --revert restores *.orig_p1 backups; --status prints state.
"""
import ast
import os
import sys

WS = os.environ.get("P1_WS", "/vllm-workspace")
IDX = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "common", "qsa_indexer.py")
QSA = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "qsa.py")
PDLS = ("tl.extra.cuda.gdc_launch_dependents()", "tl.extra.cuda.gdc_wait()")
MARK = "[p1b-ascend]"
BAK = ".orig_p1"
OLD_ASSIGN = "qsa_indexer.build_qsa_metadata = qsa_indexer._build_qsa_metadata_torch"
NEW_ASSIGN = (
    "# [p1b-ascend] use upstream single-kernel builder (PDL neutralised)\n"
    "qsa_indexer.build_qsa_metadata = qsa_indexer.build_qsa_metadata_triton"
)


def _restore():
    n = 0
    for p in (IDX, QSA):
        b = p + BAK
        if os.path.exists(b):
            open(p, "w").write(open(b).read())
            n += 1
    return n


def apply():
    if _restore():
        print("[p1b] restored pristine sources from %s backup" % BAK)
    for p in (IDX, QSA):
        if not os.path.isfile(p):
            print("[p1b] MISSING %s" % p)
            return 2
        if not os.path.exists(p + BAK):
            open(p + BAK, "w").write(open(p).read())

    out, hits = [], 0
    for line in open(IDX).read().splitlines():
        if any(x in line for x in PDLS):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + "pass  # " + MARK + " PDL neutralised (launch_pdl always False on NPU)")
            hits += 1
        else:
            out.append(line)
    open(IDX, "w").write("\n".join(out) + "\n")
    print("[p1b] qsa_indexer.py: %d PDL call(s) -> pass" % hits)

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
    isrc, qsrc = open(IDX).read(), open(QSA).read()
    live = sum(1 for l in isrc.splitlines() if any(x in l for x in PDLS))
    triton = ("build_qsa_metadata_triton" in qsrc) and (OLD_ASSIGN not in qsrc)
    syn_ok = True
    for p in (IDX, QSA):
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
