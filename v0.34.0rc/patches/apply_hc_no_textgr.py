#!/usr/bin/env python3
"""Env-gate the CANN TextGatedResidual HC op so decode can use the triton chain.

What it does
------------
v0.34's ``qwen4_exp/hc_fused.py`` prefers the CANN fused
``text_gated_residual`` op for every HyperConnection boundary.  On 109 with
decode ``M=6`` that op measured **46 us/call** in the v0.34 profiler trace
(96 calls/step = 4.4 ms/step, 18% of step time), plus a separate
``_hc_combine_final_kernel`` (6.7 us).  The upstream GatedResidual path (which
``q4exp/model.py`` already wires to the Ascend triton kernels
``grouped_gemma_rmsnorm`` / ``hc_silu`` / ``hc_gate_mix`` / ``hc_combine`` /
``hc_combine_norm``) measured ~18 us per boundary on this stack in the v0.32
microbench.  This patch only adds an env gate; with ``Q4_HC_TEXTGR=0`` the
module falls back to ``super().mix()``/``super().combine_and_mix()`` and
``prepare_textgr_weights()`` returns early (weights keep normal NZ layout).

Activate: add ``export Q4_HC_TEXTGR=0`` to the container env (start.sh) or
``Q4_HC_TEXTGR=0`` in model.env + export; restart; clear compile cache.
Revert: ``--revert`` removes the gate (env var then has no effect).

Idempotent; surgical revert; AST-checked on every apply/status.
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
HC = os.path.join(WS, "vllm-ascend", "vllm_ascend", "models", "qwen4_exp", "hc_fused.py")
BAK = ".orig_notg"
MARK = "[hc-notg]"

OLD_LINE = '        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True))\n'
NEW_LINE = (
    '        # [hc-notg] env-gated switch: Q4_HC_TEXTGR=0 disables the CANN fused op and\n'
    '        # falls back to the upstream GatedResidual path wired to vllm_ascend triton HC kernels.\n'
    '        self._textgr_enabled = bool(getattr(self.config, "hc_per_branch_norm", True)) '
    'and os.environ.get("Q4_HC_TEXTGR", "1") != "0"\n'
)
IMPORT_ANCHOR = "import torch\nfrom vllm.logger import logger\n"
IMPORT_NEW = "import os  # [hc-notg]\nimport torch\nfrom vllm.logger import logger\n"


def _revert_surgical():
    if not os.path.isfile(HC):
        return 0
    src = open(HC).read()
    changed = 0
    if NEW_LINE in src:
        src = src.replace(NEW_LINE, OLD_LINE, 1)
        changed = 1
    if "import os  # [hc-notg]\n" in src:
        src = src.replace("import os  # [hc-notg]\n", "", 1)
        changed = 1
    if changed:
        open(HC, "w").write(src)
        return 1
    if os.path.exists(HC + BAK):
        open(HC, "w").write(open(HC + BAK).read())
        return 1
    return 0


def _ast_check(src):
    """Return (syntax_ok, gate_ok) after parsing."""
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        print("[hc-notg] SYNTAX_ERROR line %s: %s" % (e.lineno, e.msg))
        return False, False
    gate = False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "AscendTextGatedResidual":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    dump = ast.dump(item)
                    if "Q4_HC_TEXTGR" in dump and "_textgr_enabled" in dump:
                        gate = True
    return True, gate


def status():
    if not os.path.isfile(HC):
        print("[hc-notg] MISSING %s" % HC)
        return 2
    src = open(HC).read()
    syn, gate = _ast_check(src)
    live = MARK in src
    print("[hc-notg] status: marker=%s gate=%s syntax_ok=%s" % (live, gate, syn))
    return 0 if (live and gate and syn) else 1


def apply():
    if not os.path.isfile(HC):
        print("[hc-notg] MISSING %s" % HC)
        return 2
    src = open(HC).read()
    if not os.path.exists(HC + BAK):
        open(HC + BAK, "w").write(src)
    if MARK in src:
        print("[hc-notg] already applied")
        return status()
    if OLD_LINE not in src:
        print("[hc-notg] ANCHOR MISSING: _textgr_enabled assignment not found")
        return 3
    if src.count(OLD_LINE) != 1:
        print("[hc-notg] ANCHOR AMBIGUOUS (%d matches)" % src.count(OLD_LINE))
        return 3
    out = src.replace(OLD_LINE, NEW_LINE, 1)
    if "import os" not in out.split("class ", 1)[0]:
        if IMPORT_ANCHOR not in out:
            print("[hc-notg] IMPORT ANCHOR MISSING")
            return 3
        out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    syn, gate = _ast_check(out)
    if not syn or not gate:
        print("[hc-notg] REFUSE: AST check failed (syntax_ok=%s gate=%s)" % (syn, gate))
        return 4
    open(HC, "w").write(out)
    print("[hc-notg] hc_fused.py: added Q4_HC_TEXTGR env gate (AST ok)")
    return status()


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[hc-notg] reverted %d file(s)" % _revert_surgical())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
