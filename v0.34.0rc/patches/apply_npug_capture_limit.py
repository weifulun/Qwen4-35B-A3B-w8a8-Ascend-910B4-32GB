#!/usr/bin/env python3
"""C20: raise torch_npu npugraph_ex capture_limit (default 64 -> 512).

Why: npugraph_ex's AclGraph wrapper counts captured graph keys per compiled FX
graph; when it reaches CompilerConfig.capture_limit (default 64) it logs a
warning and sets `_fallback_to_eager=True` permanently (acl_graph.py:1104-1113),
so subsequent unseen shapes run eager (C19 FULL_AND_PIECEWISE prefill piecewise
captures: 50 prefill token sizes + draft/decode shapes can exceed 64 -> 106-148
token prompts become 0.62-0.66s after a few requests).

vllm-ascend builds the npugraph_ex options dict in
`vllm_ascend/compilation/compiler_interface.py::_configure_backend`; options are
set with setattr on the flat CompilerConfig, so adding `"capture_limit"` there
raises the limit.  Env `Q4_NPUG_CAPTURE_LIMIT` overrides (default 512).

Usage: python3 apply_npug_capture_limit.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "compilation", "compiler_interface.py")
BAK = ".orig_npugcap"
MARK = "[q4-npug-cap]"

OLD = '''        options: dict[str, Any] = {
            "force_eager": True,
            "inplace_pass": False,
            "clone_input": False,
            "clone_output": False,
        }
'''

NEW = '''        options: dict[str, Any] = {
            "force_eager": True,
            "inplace_pass": False,
            "clone_input": False,
            "clone_output": False,
            # [q4-npug-cap] npugraph_ex capture_limit 默认 64，达限后永久 fallback eager；
            # C19 FULL_AND_PIECEWISE 的 prefill/decode/draft 捕获形状数可能超过 64。
            "capture_limit": int(os.environ.get("Q4_NPUG_CAPTURE_LIMIT", "512")),
        }
'''


def _patched(src):
    return MARK in src and NEW in src


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[q4-npug-cap] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[q4-npug-cap] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[q4-npug-cap] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[q4-npug-cap] already applied")
        return status()
    if OLD not in src:
        print("[q4-npug-cap] PRECONDITION MISSING: options dict anchor not found")
        return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(OLD, NEW, 1)
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[q4-npug-cap] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[q4-npug-cap] compiler_interface.py: npugraph_ex capture_limit=512 (env Q4_NPUG_CAPTURE_LIMIT) AST ok")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if _patched(src):
        out = src.replace(NEW, OLD, 1)
        if _syntax_ok(out)[0]:
            open(FILE, "w").write(out)
            return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[q4-npug-cap] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
