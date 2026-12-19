#!/usr/bin/env python3
"""C10: step-local identity cache for GDN host metadata helpers.

Qwen4's GDN layers use `AscendGDNFusedAttentionBackend`, which owns two
builders (AscendGDNAttentionMetadataBuilder + AscendGDNHostMetadataBuilder).
Both build from the *same* `common_attn_metadata` object in one step, so
`_remove_spec_graph_padding_queries` (0.52ms/step profiled) and
`_get_decode_layout_key` (0.27ms/step) run twice on identical inputs.

This patch memoizes both by **object identity** (strong refs prevent id reuse;
fresh inputs next step produce a miss), env-gated by `Q4_GDN_META_CACHE=1`.
`_materialize_cached_spec_decode` is NOT cached (each builder has its own
graph-owned buffers).  Semantics identical: same inputs -> same
result object (returned via shallow `replace` copy, which downstream treats
as read-only host metadata).

Usage: python3 apply_gdn_meta_cache.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn_attn_builder.py")
BAK = ".orig_gdnmc"
MARK = "[gdn-mc]"

IMPORT_ANCHOR = "import torch\nfrom vllm.config import VllmConfig, get_current_vllm_config_or_none\n"
IMPORT_NEW = "import os  # [gdn-mc]\nimport torch\nfrom vllm.config import VllmConfig, get_current_vllm_config_or_none\n"

PAD_DEF_OLD = "def _remove_spec_graph_padding_queries(\n"
PAD_DEF_NEW = "def _remove_spec_graph_padding_queries_uncached(\n"

PAD_ANCHOR = "def _treat_single_token_prefills_with_state_as_decodes(\n"
PAD_WRAPPER = '''_GDN_PAD_CACHE: dict = {}
_GDN_LAYOUT_CACHE: dict = {}


def _remove_spec_graph_padding_queries(common_attn_metadata, num_decode_draft_tokens_cpu, *, num_actual_reqs=None):
    # [gdn-mc] identity cache shared by the two fused GDN builders within a step
    if os.environ.get("Q4_GDN_META_CACHE", "0") == "1":
        c = _GDN_PAD_CACHE
        if (
            c.get("obj") is common_attn_metadata
            and c.get("draft") is num_decode_draft_tokens_cpu
            and c.get("actual") == num_actual_reqs
        ):
            return c["res"]
        res = _remove_spec_graph_padding_queries_uncached(
            common_attn_metadata, num_decode_draft_tokens_cpu, num_actual_reqs=num_actual_reqs
        )
        c.update(obj=common_attn_metadata, draft=num_decode_draft_tokens_cpu, actual=num_actual_reqs, res=res)
        return res
    return _remove_spec_graph_padding_queries_uncached(
        common_attn_metadata, num_decode_draft_tokens_cpu, num_actual_reqs=num_actual_reqs
    )


'''

LAYOUT_DEF_OLD = "    def _get_decode_layout_key(\n"
LAYOUT_DEF_NEW = "    def _get_decode_layout_key_uncached(\n"

LAYOUT_ANCHOR = "    def build(  # type: ignore[override]\n"
LAYOUT_WRAPPER = '''    def _get_decode_layout_key(self, common, draft_tokens, accepted_tokens, num_actual_reqs):
        # [gdn-mc] identity cache shared by the two fused GDN builders within a step
        if os.environ.get("Q4_GDN_META_CACHE", "0") == "1":
            c = _GDN_LAYOUT_CACHE
            if (
                c.get("common") is common
                and c.get("draft") is draft_tokens
                and c.get("acc") is accepted_tokens
                and c.get("actual") == num_actual_reqs
                and c.get("num_spec") == self.num_spec
            ):
                return c["res"]
            res = self._get_decode_layout_key_uncached(common, draft_tokens, accepted_tokens, num_actual_reqs)
            c.update(
                common=common,
                draft=draft_tokens,
                acc=accepted_tokens,
                actual=num_actual_reqs,
                num_spec=self.num_spec,
                res=res,
            )
            return res
        return self._get_decode_layout_key_uncached(common, draft_tokens, accepted_tokens, num_actual_reqs)

'''



def _patched(src):
    return (MARK in src and PAD_WRAPPER in src and LAYOUT_WRAPPER in src
            and "def _remove_spec_graph_padding_queries_uncached(" in src
            and "def _get_decode_layout_key_uncached(" in src)


def _syntax_ok(src):
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as e:
        return False, "line %s: %s" % (e.lineno, e.msg)


def status():
    if not os.path.isfile(FILE):
        print("[gdn-mc] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, err = _syntax_ok(src)
    print("[gdn-mc] status: patched=%s syntax_ok=%s %s" % (_patched(src), ok, err))
    return 0 if (_patched(src) and ok) else 1


def apply():
    if not os.path.isfile(FILE):
        print("[gdn-mc] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    if _patched(src):
        print("[gdn-mc] already applied")
        return status()
    if PAD_DEF_OLD not in src or LAYOUT_DEF_OLD not in src:
        print("[gdn-mc] ANCHOR MISSING (pad=%s layout=%s)" % (PAD_DEF_OLD in src, LAYOUT_DEF_OLD in src))
        return 3
    if PAD_ANCHOR not in src or LAYOUT_ANCHOR not in src:
        print("[gdn-mc] INSERT ANCHOR MISSING (pad=%s layout=%s)" % (PAD_ANCHOR in src, LAYOUT_ANCHOR in src))
        return 3
    if not os.path.exists(FILE + BAK):
        open(FILE + BAK, "w").write(src)
    out = src.replace(PAD_DEF_OLD, PAD_DEF_NEW, 1).replace(LAYOUT_DEF_OLD, LAYOUT_DEF_NEW, 1)
    out = out.replace(PAD_ANCHOR, PAD_WRAPPER + PAD_ANCHOR, 1)
    out = out.replace(LAYOUT_ANCHOR, LAYOUT_WRAPPER + LAYOUT_ANCHOR, 1)
    if "import os  # [gdn-mc]" not in out:
        if IMPORT_ANCHOR not in out:
            print("[gdn-mc] IMPORT ANCHOR MISSING")
            return 3
        out = out.replace(IMPORT_ANCHOR, IMPORT_NEW, 1)
    ok, err = _syntax_ok(out)
    if not ok or not _patched(out):
        print("[gdn-mc] REFUSE: syntax_ok=%s patched=%s %s" % (ok, _patched(out), err))
        return 4
    open(FILE, "w").write(out)
    print("[gdn-mc] gdn_attn_builder.py: identity cache for GDN metadata helpers (AST ok)")
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    changed = 0
    if PAD_WRAPPER in src or LAYOUT_WRAPPER in src:
        out = src.replace(PAD_WRAPPER, "", 1).replace(LAYOUT_WRAPPER, "", 1)
        out = out.replace(PAD_DEF_NEW, PAD_DEF_OLD, 1).replace(LAYOUT_DEF_NEW, LAYOUT_DEF_OLD, 1)
        out = out.replace("import os  # [gdn-mc]\n", "", 1)
        if _syntax_ok(out)[0]:
            open(FILE, "w").write(out)
            return 1
    if os.path.exists(FILE + BAK):
        open(FILE, "w").write(open(FILE + BAK).read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[gdn-mc] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
