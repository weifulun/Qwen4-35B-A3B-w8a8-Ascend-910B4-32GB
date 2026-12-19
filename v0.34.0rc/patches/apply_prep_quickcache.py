#!/usr/bin/env python3
"""C7b: step-local quick cache for repeated QSA metadata objects.

The C3+C4+C5 re-profile shows `_tensor_storage_signature` is called 49.8
times/step (0.68ms/step exclusive Python) inside `_prepare_lightning` (10
calls) and `_prepare_gbsa` (9.92 calls).  But only ~5 metadata generations per
step happen, i.e. half the calls receive the *same* metadata object (and same
layer geometry) as an earlier layer in the same step; for those, the
signature is recomputed identically and then hits `prepared_this_step`.

This patch adds a cheap first-level cache in `prepare_attention_metadata`
keyed by `(id(metadata_object), layer geometry...)` (fresh every step, so ids
cannot be reused across steps while objects are alive).  On a hit it directly
reuses the prepared metadata tensor and skips signature construction and all
other work.  If two metadata objects differ in content they have different
ids -> each still computed separately, so semantics are identical to the
existing `_tensor_storage_signature` dedupe.

Usage: python3 apply_prep_quickcache.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "input_adapter.py")
BAK = ".orig_prepqc"
MARK = "[prep-qc]"

OLD1 = """        prepared_this_step: dict[tuple[object, ...], torch.Tensor] = {}
        for layer in self._layers:
"""
NEW1 = """        prepared_this_step: dict[tuple[object, ...], torch.Tensor] = {}
        # [prep-qc] step-local quick cache keyed by metadata object identity
        quick_li: dict[tuple[object, ...], torch.Tensor] = {}
        quick_gb: dict[tuple[object, ...], torch.Tensor] = {}
        for layer in self._layers:
"""

OLD2 = """            self._prepare_lightning(
                layer,
                compressed,
                prepared_this_step=prepared_this_step,
            )
"""
NEW2 = """            _lk = (
                id(compressed),
                int(layer.indexer.index_n_heads),
                int(layer.indexer.index_head_dim),
                int(layer.indexer.token_topk // layer.indexer.compress_ratio),
                int(layer.indexer.compress_ratio),
            )
            _cached_l = quick_li.get(_lk)
            if _cached_l is None:
                self._prepare_lightning(
                    layer,
                    compressed,
                    prepared_this_step=prepared_this_step,
                )
                quick_li[_lk] = compressed.qsa_lightning_v2_metadata
            else:
                compressed.qsa_lightning_v2_metadata = _cached_l
"""

OLD3 = """            if getattr(main, "qsa_request_plan", None) is None:
                self._prepare_gbsa(
                    layer,
                    main,
                    raw,
                    full_graph=full_graph,
                    prepared_this_step=prepared_this_step,
                )
"""
NEW3 = """            if getattr(main, "qsa_request_plan", None) is None:
                _gk = (
                    id(main),
                    id(raw),
                    int(layer.num_heads),
                    int(layer.num_kv_heads),
                    int(layer.head_dim),
                    int(layer.indexer.token_topk // layer.indexer.compress_ratio),
                    int(main.block_table.shape[1]),
                    full_graph,
                )
                _cached_g = quick_gb.get(_gk)
                if _cached_g is None:
                    self._prepare_gbsa(
                        layer,
                        main,
                        raw,
                        full_graph=full_graph,
                        prepared_this_step=prepared_this_step,
                    )
                    quick_gb[_gk] = main.qsa_gbsa_metadata
                else:
                    main.qsa_gbsa_metadata = _cached_g
"""


def _patched(src):
    return MARK in src and NEW1 in src and NEW2 in src and NEW3 in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[prep-qc] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[prep-qc] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[prep-qc] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[prep-qc] already applied")
        return status()
    if OLD1 not in src or OLD2 not in src or OLD3 not in src:
        print("[prep-qc] ANCHOR MISSING (1=%s 2=%s 3=%s)" % (
            OLD1 in src, OLD2 in src, OLD3 in src))
        return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(OLD1, NEW1, 1).replace(OLD2, NEW2, 1).replace(OLD3, NEW3, 1)
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[prep-qc] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[prep-qc] input_adapter.py: step-local quick cache for LI/GBSA metadata (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if _patched(src):
        out = src.replace(NEW1, OLD1, 1).replace(NEW2, OLD2, 1).replace(NEW3, OLD3, 1)
        if _syntax_ok(out)[0]:
            open(FILE, "w").write(out)
            return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[prep-qc] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
