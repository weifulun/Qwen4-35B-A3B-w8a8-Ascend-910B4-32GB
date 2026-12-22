# SPDX-License-Identifier: Apache-2.0
"""Round-13 M4' v2: fused unpermute(combine-gather)+shared gate/add kernel (TP-partial; env Q4_M4_FUSED_GATHER=1).
Branchless gather, BLOCK_N=2048 (micro best), kernel handles int32/int64 idx (no host cast)."""
import os
import torch
from vllm.triton_utils import tl, triton


class Q4M4GatherPayload:
    __slots__ = ("permuted", "idx", "probs", "restore_shape")

    def __init__(self, permuted, idx, probs, restore_shape):
        self.permuted = permuted
        self.idx = idx
        self.probs = probs
        self.restore_shape = restore_shape

    def __repr__(self):
        return "Q4M4GatherPayload(permuted=%s, idx=%s, probs=%s)" % (
            tuple(self.permuted.shape), tuple(self.idx.shape), tuple(self.probs.shape))


def q4_m4_gather_enabled() -> bool:
    return os.environ.get("Q4_M4_FUSED_GATHER", "0") == "1"


_DIAG_PRINTED = False


def q4_m4_diag_once(msg: str) -> None:
    global _DIAG_PRINTED
    if not _DIAG_PRINTED:
        _DIAG_PRINTED = True
        print("[q4-m4diag] " + msg, flush=True)


@triton.jit(do_not_specialize=["hidden", "xr"])
def _q4_m4_unperm_gate_kernel(
    perm_ptr, idx_ptr, probs_ptr, shared_ptr, gate_ptr, out_ptr,
    hidden, xr,
    perm_s0, probs_s0, shared_s0, gate_s0, out_s0,
    TOPK: tl.constexpr, BLOCK_N: tl.constexpr, GATE_IS_SIGMOID: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    m = c < hidden
    s = tl.load(shared_ptr + r * shared_s0 + c, m, 0).to(tl.float32)
    g = tl.load(gate_ptr + r * gate_s0).to(tl.float32)
    if GATE_IS_SIGMOID:
        scale = g.to(gate_ptr.dtype.element_ty).to(tl.float32)
    else:
        scale = tl.sigmoid(g).to(gate_ptr.dtype.element_ty).to(tl.float32)
    gated = (s * scale).to(shared_ptr.dtype.element_ty).to(tl.float32)
    acc = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        ix = tl.abs(tl.load(idx_ptr + r * TOPK + k)).to(tl.int32)
        w = tl.load(probs_ptr + r * probs_s0 + k).to(tl.float32)
        valid = ix < xr
        ix_safe = tl.where(valid, ix, 0)
        w_eff = tl.where(valid, w, 0.0)
        pv = tl.load(perm_ptr + ix_safe.to(tl.int64) * perm_s0 + c, m, 0).to(tl.float32)
        acc += pv * w_eff
    routed = acc.to(shared_ptr.dtype.element_ty).to(tl.float32)
    out = (gated + routed).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + r * out_s0 + c, out, m)


def q4_m4_unpermute_gate_add(shared, gate, payload, gate_is_sigmoid=True):
    perm = payload.permuted
    idx = payload.idx
    if idx.dim() != 1:
        idx = idx.reshape(-1)
    probs = payload.probs
    rows = shared.shape[0]
    hidden = shared.shape[1]
    topk = probs.shape[1]
    q4_m4_diag_once(
        "fused rows=%d hidden=%d topk=%d idx_dtype=%s idx_contig=%s perm_contig=%s perm_s0=%d "
        "shared_contig=%s shared_s0=%d gate_shape=%s gate_dtype=%s gate_s0=%d gate_is_sigmoid=%s"
        % (rows, hidden, topk, str(idx.dtype), bool(idx.is_contiguous()), bool(perm.is_contiguous()),
           int(perm.stride(0)), bool(shared.is_contiguous()), int(shared.stride(0)),
           tuple(gate.shape), str(gate.dtype), int(gate.stride(0)), bool(gate_is_sigmoid)))
    out = torch.empty_like(shared)
    BN = 2048
    grid = (rows, triton.cdiv(hidden, BN))
    _q4_m4_unperm_gate_kernel[grid](
        perm, idx, probs, shared, gate, out,
        hidden, perm.shape[0],
        perm.stride(0), probs.stride(0), shared.stride(0), gate.stride(0), out.stride(0),
        TOPK=topk, BLOCK_N=BN, GATE_IS_SIGMOID=bool(gate_is_sigmoid),
    )
    return out
