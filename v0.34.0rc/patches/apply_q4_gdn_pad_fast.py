#!/usr/bin/env python3
"""H5a: pure-Python fast path for gdn `_remove_spec_graph_padding_queries_uncached`.

Evidence (108 microbench, 2026-12-20 01:50-01:58, NPU tensors for qsl/seq_lens):
  * current `_remove_spec_graph_padding_queries_uncached`:
        G=1 (no padding, early return)      57.8 us/call
        G=32 (padding suffix, suffix cuts)  148.6 us/call
    (dominated by torch.any(...).item() x2 / torch.nonzero / torch.all on CPU tensors
     + cpu clone; real, non-profiled)
  * pure-Python list variant (same result verified):
        G=1  12.8 us/call  (4.5x faster)
        G=32 58.0 us/call  (2.6x faster)
  * called 3x/step (per graph replay) -> expected **-0.13 ms/step (G=1) .. -0.30 ms/step (G=32)**
  * `_get_decode_layout_key_uncached` measured 26.8 (G=1) / 30.6 us (G=32); its python
    variant was slower (34/38 us) -> NOT changed here.

Patch (env gate Q4_GDN_PAD_FAST=1; unset -> original body verbatim):
  * prepend branch at top of `_remove_spec_graph_padding_queries_uncached` in
    vllm_ascend/attention/gdn_attn_builder.py calling appended helper
    `_q4_remove_spec_graph_padding_queries_fast` (module end).
  * helper semantics identical: returns common unchanged when no draft tokens /
    no non-negative draft / no inactive rows; raises the same ValueError for
    non-suffix padding; clones qsl_cpu and (only when num_actual_reqs != first_inactive)
    clones the device qsl; replaces query_start_loc_cpu/query_start_loc/num_actual_tokens.

Usage (inside container): python3 apply_q4_gdn_pad_fast.py [--apply|--revert|--status]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "attention", "gdn_attn_builder.py")
BAK = FILE + ".orig_q4gdnpadfast"

ANCHOR = (
    "def _remove_spec_graph_padding_queries_uncached(\n"
    "    common_attn_metadata: CommonAttentionMetadata,\n"
    "    num_decode_draft_tokens_cpu: torch.Tensor | None,\n"
    "    *,\n"
    "    num_actual_reqs: int | None = None,\n"
    ") -> CommonAttentionMetadata:\n"
    '    """Remove inactive FIA graph rows from the GDN-local query view.\n'
    "\n"
    "    FIA represents every padded graph request with a full K+1 query span.\n"
    "    Those rows must be zero-length for the target's recurrent GDN state update.\n"
    "    The shared MLA metadata remains unchanged.\n"
    '    """\n'
    "    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound\n"
)

REPLACEMENT = (
    "def _remove_spec_graph_padding_queries_uncached(\n"
    "    common_attn_metadata: CommonAttentionMetadata,\n"
    "    num_decode_draft_tokens_cpu: torch.Tensor | None,\n"
    "    *,\n"
    "    num_actual_reqs: int | None = None,\n"
    ") -> CommonAttentionMetadata:\n"
    '    """Remove inactive FIA graph rows from the GDN-local query view.\n'
    "\n"
    "    FIA represents every padded graph request with a full K+1 query span.\n"
    "    Those rows must be zero-length for the target's recurrent GDN state update.\n"
    "    The shared MLA metadata remains unchanged.\n"
    '    """\n'
    '    # [q4-gdn-pad-fast] python list path avoids 2x torch.any().item() + nonzero + all\n'
    '    if os.environ.get("Q4_GDN_PAD_FAST", "0") == "1":\n'
    "        return _q4_remove_spec_graph_padding_queries_fast(\n"
    "            common_attn_metadata, num_decode_draft_tokens_cpu, num_actual_reqs=num_actual_reqs\n"
    "        )\n"
    "    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound\n"
)

HELPER = '''# [q4-gdn-pad-fast] begin
_Q4_GDN_PAD_FAST_LOGGED = [False]


def _q4_remove_spec_graph_padding_queries_fast(
    common_attn_metadata: CommonAttentionMetadata,
    num_decode_draft_tokens_cpu: torch.Tensor | None,
    *,
    num_actual_reqs: int | None = None,
) -> CommonAttentionMetadata:
    if not _Q4_GDN_PAD_FAST_LOGGED[0]:
        _Q4_GDN_PAD_FAST_LOGGED[0] = True
        print("[q4-gdn-pad-fast] active: num_reqs=%d num_actual_reqs=%s" % (common_attn_metadata.num_reqs, num_actual_reqs), flush=True)
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    if seq_lens is None or num_decode_draft_tokens_cpu is None:
        return common_attn_metadata
    num_reqs = common_attn_metadata.num_reqs
    draft_tokens = num_decode_draft_tokens_cpu[:num_reqs]
    if draft_tokens.numel() != num_reqs:
        return common_attn_metadata
    dt = draft_tokens.tolist()
    if not any(c >= 0 for c in dt):
        return common_attn_metadata
    sl = seq_lens[:num_reqs].tolist()
    inactive = [(sl[i] == 0 and dt[i] < 0) for i in range(num_reqs)]
    if not any(inactive):
        return common_attn_metadata
    first_inactive = inactive.index(True)
    if not all(inactive[first_inactive:]):
        raise ValueError("GDN speculative graph padding must be a request suffix")
    query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu.clone()
    query_start_loc_cpu[first_inactive + 1 :] = query_start_loc_cpu[first_inactive]
    # Adaptive verification can redistribute the CPU's even split on device.
    # Remove only padding; copying CPU boundaries would undo that allocation.
    query_start_loc = common_attn_metadata.query_start_loc
    if num_actual_reqs != first_inactive:
        query_start_loc = query_start_loc.clone()
        query_start_loc[first_inactive + 1 :] = query_start_loc[first_inactive]
    return common_attn_metadata.replace(
        query_start_loc_cpu=query_start_loc_cpu,
        query_start_loc=query_start_loc,
        num_actual_tokens=int(query_start_loc_cpu[-1]),
    )
# [q4-gdn-pad-fast] end
'''

MARKERS = ("[q4-gdn-pad-fast]", "_q4_remove_spec_graph_padding_queries_fast")


def _ast_ok(text):
    try:
        ast.parse(text)
        return True, ""
    except SyntaxError as e:
        return False, str(e)


def status():
    src = open(FILE).read() if os.path.exists(FILE) else ""
    ok = all(m in src for m in MARKERS)
    print("[q4-gdn-pad-fast] applied=%s" % ok)
    return 0 if ok else 1


def apply():
    src = open(FILE).read()
    if all(m in src for m in MARKERS):
        print("[q4-gdn-pad-fast] already applied")
        return status()
    if any(m in src for m in MARKERS):
        print("[q4-gdn-pad-fast] PARTIAL state; refuse")
        return 2
    if src.count(ANCHOR) != 1:
        print("[q4-gdn-pad-fast] anchor count=%d (need 1)" % src.count(ANCHOR))
        return 3
    out = src.replace(ANCHOR, REPLACEMENT, 1) + "\n" + HELPER
    ok, err = _ast_ok(out)
    if not ok:
        print("[q4-gdn-pad-fast] REFUSE syntax:", err)
        return 4
    if not os.path.exists(BAK):
        open(BAK, "w").write(src)
    open(FILE, "w").write(out)
    print("[q4-gdn-pad-fast] patched gdn_attn_builder.py (AST ok)")
    return status()


def revert():
    if os.path.exists(BAK):
        open(FILE, "w").write(open(BAK).read())
        print("[q4-gdn-pad-fast] reverted gdn_attn_builder.py")
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        sys.exit(revert())
    if "--check" in sys.argv or "--status" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
