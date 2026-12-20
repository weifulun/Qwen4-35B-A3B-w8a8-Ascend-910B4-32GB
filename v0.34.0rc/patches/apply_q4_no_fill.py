#!/usr/bin/env python3
"""Skip the redundant QSA [T,2051] out.fill_(-1) fill (env Q4_QSA_NO_FILL=1, round2).

`qsa_select_paged_tokens_lightning_v2` fills the whole 2051-column INT32 buffer with -1 before
calling LightningIndexerV2; `pack_qsa_group_indices_npu` then writes every one of the first
packed_width = block_topk + compress_ratio - 1 = 515 columns (groups + tail, invalid -> -1), and
all downstream consumers slice `selected_indices[:, :packed_width]` (qsa.py:561-562 ->
attention_dispatch/gbsa/gbsa_union/DVA plugin compact_indices). The remaining 1536 columns are
never read. 108 check (nofill_proto): pack output on a garbage-prefilled buffer == output on a
-1-prefilled buffer bit-exact for positions/empty/invalid rows (all 515 columns overwritten).

Trace: Fill(-1) 15/step ~0.040ms + 15 kernel rows (~0.018 tax) -> expected -0.04~-0.05ms/step,
numerically bit-exact (no values consumed by attention change).

Patch (idempotent, env gated, fallback preserved):
  1. vllm_ascend/models/qwen4_exp/lightning_indexer.py (not P1b-reset): import os; the
     `out.fill_(-1)` call is skipped when Q4_QSA_NO_FILL=1 (else unchanged); one-time log
     `[q4-qsa-nofill] fill(-1) skipped rows=N`.
  2. start.sh: apply hook line after apply_p1b_v034.py --apply + export Q4_QSA_NO_FILL=1 after the
     GBSA LUT export.
Usage: python3 apply_q4_no_fill.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
IDX = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "lightning_indexer.py")
DEP = os.environ.get("Q4_DEPLOY_DIR", "/workspace/deploy")
if not os.path.isdir(DEP):
    DEP = "/data/qwen4-034-deploy"
START = os.path.join(DEP, "start.sh")
BAK = ".orig_q4nofill"
MARK = "[q4-qsa-nofill]"
IMPORT_MARK = "import os  # [q4-qsa-nofill]\n"
IMPORT_ANCHOR = "import torch\n"
IMPORT_ADD = "import torch\n" + IMPORT_MARK

OLD = """    out.fill_(-1)
    if not rows:
        return out
"""

NEW = """    # [q4-qsa-nofill] pack_qsa_group_indices_npu overwrites all packed_width columns; downstream
    # only reads selected_indices[:, :packed_width], so the full [T,2051] -1 fill is redundant.
    if os.environ.get("Q4_QSA_NO_FILL", "0") == "1":
        _seen = globals().setdefault("_Q4_NO_FILL_SEEN", set())
        if rows not in _seen:
            _seen.add(rows)
            print("[q4-qsa-nofill] fill(-1) skipped rows=%d" % rows)
    else:
        out.fill_(-1)
    if not rows:
        return out
"""

P1B_LINE = 'python3 /workspace/deploy/apply_p1b_v034.py --apply 2>/dev/null || echo "[hotpatch] p1b skipped"\n'
HOOK_LINE = 'python3 /workspace/deploy/apply_q4_no_fill.py --apply 2>/dev/null || echo "[q4-qsa-nofill] skipped"\n'
EXPORT_ANCHOR = "export Q4_QSA_GBSA_META_LUT=1\n"
EXPORT_LINE = "export Q4_QSA_NO_FILL=1\n"


def _read(path):
    return open(path).read() if os.path.exists(path) else ""


def status():
    s = _read(IDX)
    print("[q4-qsa-nofill] lightning_indexer applied=%s anchor=%d bak=%s" % (MARK in s, s.count(OLD), os.path.exists(IDX + BAK)))
    st = _read(START)
    print("[q4-qsa-nofill] start.sh hook=%s env=%s" % (HOOK_LINE.strip() in st, EXPORT_LINE.strip() in st))
    return 0


def _apply_start():
    s = _read(START)
    if not os.path.exists(START):
        return False
    if HOOK_LINE not in s:
        if s.count(P1B_LINE) != 1:
            print("[q4-qsa-nofill] start.sh P1b anchor missing/dup (%d)" % s.count(P1B_LINE))
            return False
        s = s.replace(P1B_LINE, P1B_LINE + HOOK_LINE)
    if EXPORT_LINE not in s:
        if s.count(EXPORT_ANCHOR) != 1:
            print("[q4-qsa-nofill] start.sh export anchor missing/dup (%d)" % s.count(EXPORT_ANCHOR))
            return False
        s = s.replace(EXPORT_ANCHOR, EXPORT_ANCHOR + EXPORT_LINE)
    st = os.stat(START)
    open(START, "w").write(s)
    os.chmod(START, st.st_mode)
    return True


def apply():
    s = _read(IDX)
    if not s:
        print("[q4-qsa-nofill] lightning_indexer.py missing: %s" % IDX)
        return 1
    if MARK not in s:
        if s.count(OLD) != 1:
            print("[q4-qsa-nofill] anchor missing/dup (%d)" % s.count(OLD))
            return 1
        if IMPORT_MARK not in s:
            if s.count(IMPORT_ANCHOR) != 1:
                print("[q4-qsa-nofill] import anchor missing/dup (%d)" % s.count(IMPORT_ANCHOR))
                return 1
            s = s.replace(IMPORT_ANCHOR, IMPORT_ADD, 1)
        out = s.replace(OLD, NEW, 1)
        try:
            ast.parse(out)
        except SyntaxError as exc:
            print("[q4-qsa-nofill] REFUSE syntax error: %r" % exc)
            return 1
        if not os.path.exists(IDX + BAK):
            open(IDX + BAK, "w").write(_read(IDX))
        open(IDX, "w").write(out)
    if not _apply_start():
        return 1
    print("[q4-qsa-nofill] applied lightning_indexer.py + start.sh (AST ok)")
    return 0


def revert():
    s = _read(IDX)
    if MARK in s:
        ns = s.replace(NEW, OLD, 1).replace(IMPORT_MARK, "", 1)
        open(IDX, "w").write(ns)
        print("[q4-qsa-nofill] reverted lightning_indexer.py (surgical)")
    st = _read(START)
    if HOOK_LINE in st or EXPORT_LINE in st:
        st = st.replace(HOOK_LINE, "").replace(EXPORT_LINE, "")
        open(START, "w").write(st)
        print("[q4-qsa-nofill] cleaned start.sh hook/env")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--status"
    if mode == "--apply":
        sys.exit(apply())
    elif mode == "--revert":
        sys.exit(revert())
    else:
        status()
