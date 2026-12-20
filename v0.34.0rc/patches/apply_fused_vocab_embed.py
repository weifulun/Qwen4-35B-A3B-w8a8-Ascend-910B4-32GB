#!/usr/bin/env python3
"""opt2-genopt G4: fused Triton vocab-parallel embedding (mask chain + gather + masked_fill -> 1 kernel).

Why
---
`AscendVocabParallelEmbedding._forward_standard` (vllm-ascend/ops/vocab_parallel_embedding.py)
runs the upstream Python mask chain on every embedding:
  _mask_input_for_vocab_range: (>=, <, &, *, -, *, ~) + `.long()`  (host: 0.654ms/step profiled
  in final host profile `vocab_parallel_embedding.py(307)`, 140 calls = 1/step)
  -> quant_method.embedding (aclnnEmbedding_GatherV2, ~3.3us target / 8.1us draft)
  -> output.masked_fill_(input_mask.unsqueeze(-1), 0) (MaskedFill 8.7us target / 2.3us draft)
  -> all_reduce over TP.
For the target (eager, prepare_inputs_embeds, T=6) and the MTP drafter (captured, 4x T=1 + 1x prefill
T=6 per step) this is ~25-39us device + ~0.65ms/step profiled host for 1 target call.

A single Triton kernel per call does mask+shifted-gather+zero-fill; all_reduce is kept identical
(zeros outside this rank's shard sum to the exact full embedding across TP ranks).

108 read-only microbench (2026-12-20 01:13, NPUGraph slope + host enqueue):
  mask chain + embedding + masked_fill: slope 20.76us (T=1) / 21.88us (T=6); host_us 287-300
  fused Triton kernel (per-token grid): slope ~0.2us; host_us 107-108
  correctness: 8-shard sum vs F.embedding bit_equal=True (max_abs 0); shard boundary/out-of-range
  exact; int32 ids == int64 ids; T=1/T=6 exact. Estimated total: ~-0.11ms device (6 calls/step)
  + ~-0.15..-0.25ms target host (profiled 0.654 -> 1 Triton launch).

Patch (idempotent, surgical, AST-checked, env-gated default off):
  vllm-ascend/vllm_ascend/ops/vocab_parallel_embedding.py
    - module-level `import os` + `from vllm.triton_utils import tl, triton` + Triton kernel
      `_q4_fused_vocab_embed_kernel` + helper `_q4_fused_vocab_embed(layer, input_)`
    - `_forward_standard`: if fused is not None -> all_reduce(fused) as before; else original path.
Env: Q4_FUSED_VOCAB_EMBED=1 (default 0 -> inert), Q4_WS (default /vllm-workspace).
Usage: python3 apply_fused_vocab_embed.py [--apply|--revert|--status|--check]
"""
import ast
import os
import sys

WS = os.environ.get("Q4_WS", "/vllm-workspace")
FILE = os.path.join(WS, "vllm-ascend", "vllm_ascend", "ops", "vocab_parallel_embedding.py")
ENV_NAME = "Q4_FUSED_VOCAB_EMBED"
MARK = "[fused-vocab-embed]"

INSERT_ANCHOR = "\n\nclass VocabParallelMode(Enum):\n"

HELPER = '''

# [fused-vocab-embed] single Triton kernel: vocab-range mask + shifted gather + zero-fill
import os as _q4_os  # [fused-vocab-embed]
from vllm.triton_utils import tl as _q4_tl, triton as _q4_triton  # [fused-vocab-embed]

_Q4_FUSED_VOCAB_EMBED_ENABLED = _q4_os.environ.get("Q4_FUSED_VOCAB_EMBED", "0") == "1"


@_q4_triton.jit
def _q4_fused_vocab_embed_kernel(
    ids_ptr,
    w_ptr,
    out_ptr,
    org_start,
    org_end,
    H: _q4_tl.constexpr,
    BLOCK_H: _q4_tl.constexpr,
):
    t = _q4_tl.program_id(0)
    idv = _q4_tl.load(ids_ptr + t).to(_q4_tl.int64)
    valid = (idv >= org_start) & (idv < org_end)
    local = _q4_tl.where(valid, idv - org_start, 0)
    h = _q4_tl.arange(0, BLOCK_H)
    m = valid & (h < H)
    vals = _q4_tl.load(w_ptr + local * H + h, mask=m, other=0.0)
    _q4_tl.store(out_ptr + t * H + h, vals, mask=(h < H))


def _q4_fused_vocab_embed(layer, input_):
    """[fused-vocab-embed] Return fused embedding output (pre-all_reduce) or None to fallback."""
    if not _Q4_FUSED_VOCAB_EMBED_ENABLED:
        return None
    if getattr(layer, "tp_size", 1) <= 1:
        return None
    si = getattr(layer, "shard_indices", None)
    if si is None:
        return None
    if si.added_vocab_start_index != si.added_vocab_end_index:
        return None
    if not isinstance(getattr(layer, "quant_method", None), UnquantizedEmbeddingMethod):
        return None
    w = getattr(layer, "weight", None)
    if w is None or w.ndim != 2 or w.dtype not in (torch.bfloat16, torch.float16):
        return None
    if not w.is_contiguous():
        return None
    if input_.device.type != "npu" or input_.dtype not in (torch.int32, torch.int64):
        return None
    if input_.numel() == 0 or not input_.is_contiguous():
        return None
    h_dim = int(w.shape[1])
    if h_dim <= 0 or h_dim > 8192:
        return None
    n = int(input_.numel())
    out = torch.empty((n, h_dim), dtype=w.dtype, device=w.device)
    _q4_fused_vocab_embed_kernel[(n,)](
        input_.reshape(-1),
        w,
        out,
        int(si.org_vocab_start_index),
        int(si.org_vocab_end_index),
        H=h_dim,
        BLOCK_H=_q4_triton.next_power_of_2(h_dim),
        num_warps=4,
    )
    if input_.ndim > 1:
        out = out.view(*input_.shape, h_dim)
    return out
'''

FWD_OLD = """    def _forward_standard(self, input_):
        if self.tp_size > 1:
            # Build the mask.
            masked_input, input_mask = self._mask_input_for_vocab_range(
"""
FWD_NEW = """    def _forward_standard(self, input_):
        # [fused-vocab-embed] one Triton kernel replaces mask chain + gather + masked_fill
        fused = _q4_fused_vocab_embed(self, input_) if self.tp_size > 1 else None
        if fused is not None:
            reduce_group = self.output_reduce_group
            if reduce_group is None or reduce_group.world_size == 1:
                return fused
            return torch.ops.vllm.all_reduce(fused, reduce_group.unique_name)
        if self.tp_size > 1:
            # Build the mask.
            masked_input, input_mask = self._mask_input_for_vocab_range(
"""


def _parse(src):
    try:
        return ast.parse(src), None
    except SyntaxError as e:
        return None, e


def _check(src):
    tree, err = _parse(src)
    if tree is None:
        return False, "syntax: line %s %s" % (err.lineno, err.msg)
    ok = (HELPER in src and FWD_NEW in src and FWD_OLD not in src
          and "_q4_fused_vocab_embed_kernel" in src
          and "def _forward_standard(self, input_):" in src)
    return ok, ""


def status():
    if not os.path.isfile(FILE):
        print("[fvembed] MISSING %s" % FILE)
        return 2
    ok, msg = _check(open(FILE).read())
    print("[fvembed] vocab_parallel_embedding.py patched=%s %s (env %s=%s)" % (ok, msg, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    print("[fvembed] status: patched=%s (env %s=%s)" % (ok, ENV_NAME, os.environ.get(ENV_NAME, "0")))
    return 0 if ok else 1


def apply():
    if not os.path.isfile(FILE):
        print("[fvembed] MISSING %s" % FILE)
        return 2
    src = open(FILE).read()
    ok, msg = _check(src)
    if ok:
        print("[fvembed] already patched")
        return status()
    if msg:
        print("[fvembed] REFUSE %s" % msg)
        return 4
    if src.count(INSERT_ANCHOR) != 1 or src.count(FWD_OLD) != 1:
        print("[fvembed] anchor count insert=%d fwd=%d" % (src.count(INSERT_ANCHOR), src.count(FWD_OLD)))
        return 3
    if "UnquantizedEmbeddingMethod" not in src or "torch.ops.vllm.all_reduce" not in src:
        print("[fvembed] prerequisite symbols missing")
        return 3
    out = src.replace(INSERT_ANCHOR, "\n" + HELPER + INSERT_ANCHOR, 1).replace(FWD_OLD, FWD_NEW, 1)
    tree, err = _parse(out)
    if tree is None:
        print("[fvembed] REFUSE syntax line %s: %s" % (err.lineno, err.msg))
        return 4
    ok2, msg2 = _check(out)
    if not ok2:
        print("[fvembed] REFUSE check failed: %s" % msg2)
        return 4
    if not os.path.exists(FILE + ".orig_fusedvembed"):
        open(FILE + ".orig_fusedvembed", "w").write(src)
    open(FILE, "w").write(out)
    print("[fvembed] vocab_parallel_embedding.py patched (inert until %s=1)" % ENV_NAME)
    return status()


def revert():
    if not os.path.isfile(FILE):
        return 0
    src = open(FILE).read()
    if HELPER in src or FWD_NEW in src:
        out = src.replace("\n" + HELPER, "", 1).replace(FWD_NEW, FWD_OLD, 1)
        open(FILE, "w").write(out)
        return 1
    if os.path.exists(FILE + ".orig_fusedvembed"):
        open(FILE, "w").write(open(FILE + ".orig_fusedvembed").read())
        return 1
    return 0


if __name__ == "__main__":
    if "--revert" in sys.argv:
        print("[fvembed] reverted %d file(s)" % revert())
        sys.exit(0)
    if "--status" in sys.argv or "--check" in sys.argv:
        sys.exit(status())
    sys.exit(apply())
