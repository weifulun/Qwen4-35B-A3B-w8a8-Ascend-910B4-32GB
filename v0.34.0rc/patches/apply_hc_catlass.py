#!/usr/bin/env python3
"""opt2 hcopt candidate B: CATLASS bf16 GEMV fast path for decode-sized HC boundaries.

What it does
------------
Patches vllm/models/qwen4_exp/amd/hyperconnection.py so GatedResidual.mix and
GatedResidual.combine_and_mix use the CATLASS BlockMmad GEMV kernels
(`hc_catlass.catlass_down` / `catlass_up`, shipped in /workspace/deploy/hc_catlass)
whenever rows in {1,4,6} (decode: target verify rows=6 / draft rows=1,4) and the weight
is ND contiguous bf16. Prefill rows and any unsupported dtype/layout fall
back to the original vLLM Linear path.

Env: Q4_HC_CATLASS=0 disables the fast path (falls back to vLLM linear);
     Q4_HC_CATLASS_DIR overrides the module dir (default /workspace/deploy/hc_catlass).

Idempotent; surgical revert; AST-checked on every apply/status.
Usage: python3 apply_hc_catlass.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
HYPER = os.path.join(WS, "vllm", "vllm", "models", "qwen4_exp", "amd", "hyperconnection.py")
BAK = ".pre_hccatlass"
MARK = "[hc-catlass]"

IMPORT_ANCHOR = """from .ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
)
"""
IMPORT_NEW = IMPORT_ANCHOR + """# [hc-catlass] optional CATLASS bf16 GEMV fast path for decode-sized (rows 1/4/6) HC boundaries.
import os as _hc_os  # [hc-catlass]
_hc_catlass = None
if _hc_os.environ.get("Q4_HC_CATLASS", "1") != "0":
    try:
        import sys as _hc_sys
        _hc_dir = _hc_os.environ.get("Q4_HC_CATLASS_DIR", "/workspace/deploy/hc_catlass")
        if _hc_dir not in _hc_sys.path:
            _hc_sys.path.insert(0, _hc_dir)
        import hc_catlass as _hc_catlass
    except Exception as _hc_exc:  # pragma: no cover - fall back to vLLM linear
        from vllm.logger import logger as _hc_logger
        _hc_logger.warning_once("HC CATLASS GEMV unavailable; falling back to linear: %s", _hc_exc)
        _hc_catlass = None
"""

OLD = """        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)
"""
NEW = """        # [hc-catlass] optional CATLASS bf16 GEMV fast path (decode rows 1/4/6); the custom op
        # falls back to F.linear internally for prefill/other shapes, so no shape branch is traced.
        if _hc_catlass is not None:
            _hc_w_down = (
                self.input_mix_weight_down_block_inject.weight
                if self.use_combine
                else self.input_mix_weight_down.weight
            )
            down_and_injection = _hc_catlass.catlass_down(xn, _hc_w_down)
            if self.use_combine:
                split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
                lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
            else:
                lowrank = down_and_injection
                injection = None
        elif self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        if _hc_catlass is not None:
            gate = _hc_catlass.catlass_up(lowrank, self.input_mix_weight_up.weight)
        else:
            gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)
"""


def _ast_check(src):
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print("[hc-catlass] SYNTAX_ERROR line %s: %s" % (e.lineno, e.msg))
        return False, False
    uses = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "GatedResidual":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("mix", "combine_and_mix"):
                    dump = ast.dump(item)
                    if "catlass_down" in dump and "catlass_up" in dump and "_hc_catlass" in dump:
                        uses += 1
    ok = uses == 2 and "_hc_catlass = None" in src
    return True, ok


def status():
    if not os.path.isfile(HYPER):
        print("[hc-catlass] MISSING %s" % HYPER)
        return 2
    src = open(HYPER).read()
    syn, ok = _ast_check(src)
    live = MARK in src
    print("[hc-catlass] status: marker=%s patched=%s syntax_ok=%s" % (live, ok, syn))
    return 0 if (live and ok and syn) else 1


def _revert():
    if not os.path.isfile(HYPER):
        return 0
    src = open(HYPER).read()
    changed = 0
    if NEW in src:
        src = src.replace(NEW, OLD)
        changed = 1
    if IMPORT_NEW in src:
        src = src.replace(IMPORT_NEW, IMPORT_ANCHOR, 1)
        changed = 1
    if changed:
        open(HYPER, "w").write(src)
        return 1
    if os.path.exists(HYPER + BAK):
        open(HYPER, "w").write(open(HYPER + BAK).read())
        return 1
    return 0


def apply():
    if not os.path.isfile(HYPER):
        print("[hc-catlass] MISSING %s" % HYPER)
        return 2
    src = open(HYPER).read()
    if not os.path.exists(HYPER + BAK):
        open(HYPER + BAK, "w").write(src)
    if MARK in src:
        print("[hc-catlass] already applied")
        return status()
    if src.count(OLD) != 2:
        print("[hc-catlass] ANCHOR MISSING/AMBIGUOUS (matches=%d)" % src.count(OLD))
        return 3
    if IMPORT_ANCHOR not in src:
        print("[hc-catlass] IMPORT ANCHOR MISSING")
        return 3
    out = src.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    out = out.replace(OLD, NEW)
    syn, ok = _ast_check(out)
    if not syn or not ok:
        print("[hc-catlass] REFUSE: AST check failed (syntax_ok=%s patched=%s)" % (syn, ok))
        return 4
    open(HYPER, "w").write(out)
    print("[hc-catlass] hyperconnection.py: CATLASS GEMV fast path applied (AST ok)")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[hc-catlass] reverted %d file(s)" % _revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
