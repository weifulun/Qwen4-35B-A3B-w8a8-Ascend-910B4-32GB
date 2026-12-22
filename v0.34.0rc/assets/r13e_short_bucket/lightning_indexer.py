# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
"""CANN Torch LightningIndexerV2 adapter for Qwen3.8 QSA."""

from __future__ import annotations

from typing import Protocol

import os  # [q4-li-meta-zero]

import torch
import os  # [q4-qsa-nofill]
from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

from vllm_ascend.ops.triton.qwen4_exp.lightning_v2_prepare import prepare_qsa_lightning_v2_inputs
from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu

_HEAD_DIM = 128

# [q4-li-meta-zero] begin
_Q4_LI_META_ZERO_CACHE: dict = {}


def _q4_li_zero_meta(device: torch.device) -> torch.Tensor:
    key = str(device)
    zero = _Q4_LI_META_ZERO_CACHE.get(key)
    if zero is None:
        zero = torch.zeros((1024,), dtype=torch.int32, device=device)
        _Q4_LI_META_ZERO_CACHE[key] = zero
    return zero
# [q4-li-meta-zero] end




# [q4-li-short-bucket] Round-13 D2: short branch only inside bucket=1 FULL decode graphs
# (capture-time bucket from _EXTRA_CTX.q4_short_bucket; executed host-side inside custom op impl).
try:
    import triton as _q4_li_triton
    import triton.language as _q4_li_tl
except Exception:  # pragma: no cover
    _q4_li_triton = None
    _q4_li_tl = None


if _q4_li_triton is not None:
    @_q4_li_triton.jit
    def _q4_li_short_groups_kernel(
        logical_pos_ptr,
        groups_ptr,
        block_topk: _q4_li_tl.constexpr,
        compress_ratio: _q4_li_tl.constexpr,
        BLOCK: _q4_li_tl.constexpr,
    ):
        row = _q4_li_tl.program_id(0)
        pos = _q4_li_tl.load(logical_pos_ptr + row).to(_q4_li_tl.int32)
        vb = _q4_li_tl.minimum((pos + 1) // compress_ratio, block_topk)
        cols = _q4_li_tl.arange(0, BLOCK)
        val = _q4_li_tl.where(cols < vb, cols, -1)
        _q4_li_tl.store(groups_ptr + row * block_topk + cols, val, mask=cols < block_topk)


def _q4_li_short_gate_bucket() -> bool:
    if os.environ.get("Q4_QSA_LI_SHORT_BUCKETS", "1") != "1":
        return False
    try:
        from vllm.forward_context import get_forward_context
        _q4_fc = get_forward_context()
        _q4_ak = getattr(_q4_fc, "additional_kwargs", None)
        if _q4_ak is None:
            return False
        return int(_q4_ak.get("q4_short_bucket", 0)) == 1
    except Exception:
        return False


class QSAIndexerMetadataProtocol(Protocol):
    """Metadata fields consumed by the Ascend sparse QSA implementation."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    token_to_req: torch.Tensor
    logical_positions: torch.Tensor
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor


# [q4-route-a-host-v3] step-scoped Liv2 prep input sharing (module singleton + step-gen; per-layer metadata independent; Dynamo-safe)
import os as _q4_ra_os

_Q4_ROUTEA_LPS_ON = (
    _q4_ra_os.environ.get("Q4_QSA_LI_PREP_SHARE", "0") == "1"
    or _q4_ra_os.environ.get("Q4_QSA_ROUTE_A_HOST", "0") == "1"
)
_Q4_ROUTEA_LOG = _Q4_ROUTEA_LPS_ON and _q4_ra_os.environ.get("Q4_QSA_ROUTEA_LOG", "1") == "1"
_Q4_LPS_GEN = 0
_Q4_LPS_CACHE = None


class _Q4LiPrepStepCache:
    """Step-gen scoped cache for prepare_qsa_lightning_v2_inputs (v3: scope=step gen, NOT per-layer attn_metadata id)."""

    def __init__(self):
        self._entries = {}
        self.calls = 0
        self.hits = 0
        self.misses = 0
        self.scope = None

    @staticmethod
    def make_key(scope, query, lengths, qsl, compress_ratio):
        return (
            scope,
            tuple(query.shape),
            str(query.dtype),
            str(query.device),
            int(compress_ratio),
            int(lengths.data_ptr()), int(lengths._version), str(lengths.dtype), tuple(lengths.shape),
            int(qsl.data_ptr()), int(qsl._version), str(qsl.dtype), tuple(qsl.shape),
        )

    def get(self, scope, query, lengths, qsl, compress_ratio):
        self.calls += 1
        if self.scope != scope:
            self._entries.clear()
            self.scope = scope
        key = self.make_key(scope, query, lengths, qsl, compress_ratio)
        ent = self._entries.get(key)
        if ent is not None:
            self.hits += 1
            if _Q4_ROUTEA_LOG:
                print("[q4-route-a-host] li_prep call#%d HIT hits=%d misses=%d gen=%s" % (self.calls, self.hits, self.misses, scope))
            return ent
        out = prepare_qsa_lightning_v2_inputs(query, lengths, qsl, compress_ratio)
        self.misses += 1
        self._entries[key] = out
        if _Q4_ROUTEA_LOG:
            print("[q4-route-a-host] li_prep call#%d MISS hits=%d misses=%d gen=%s" % (self.calls, self.hits, self.misses, scope))
        return out

    def clear(self):
        self._entries.clear()

    def log_summary(self, gen):
        if _Q4_ROUTEA_LOG:
            print("[q4-route-a-host] li_prep summary gen=%s calls=%d hits=%d misses=%d" % (gen, self.calls, self.hits, self.misses))


def _qsa_select_host(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Select QSA groups with native request-batched LightningIndexerV2.

    Preserve the original request batch and page table.
    The QSA producer must provide packed, contiguous query suffixes: local row i
    of request r has logical position seq_lens[r] - query_len[r] + i. The upstream
    QSA builder establishes this relationship. Request boundaries start at zero
    and their final live boundary equals the number of live query rows. Positions
    and token_to_req must describe those same rows; arbitrary reordering is not
    supported. These are value-level preconditions, not host tensor reads here.

    Keep padded request capacity and derive the active ranges from device
    query boundaries. Clamp boundaries to the supplied query rows so padded
    requests have zero query length when the caller trims the query tensor.
    Generate the Liv2 schedule from the same boundaries used by the kernel.

    Preserve the caller's INT32 output buffer and fill unused entries with -1.
    For Qwen3.8 (token_topk=2048, compress_ratio=4), each 2051-column row
    stores 512 logical group IDs and up to three original-token tail IDs
    in its first 515 columns.
    Later MTP steps must continue to reuse the buffer without invoking selection.
    """
    # CANN checks even singleton-axis strides strictly. Cache views may have
    # an arbitrary stride on the size-one head axis; normalize metadata only,
    # preserving storage, storage offset and the physical stride between pages.
    compressed_key_cache = canonicalize_singleton_dim_strides(compressed_key_cache)
    # Request counts and packing buffers follow the QSA builder contract.
    # Leave operator input and tiling validation to the upstream implementation.
    rows = query.shape[0]
    requests = attn_metadata.seq_lens.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=query.device)
    # [q4-qsa-nofill] pack_qsa_group_indices_npu overwrites all packed_width columns; downstream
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

    # Register CANN Torch operators lazily in the executing worker.
    if os.environ.get("Q4_QSA_LI_SHORT_FAST", "1") == "1":
        block_topk = token_topk // compress_ratio
        _gate_ok = _q4_li_short_gate_bucket()
        if not _gate_ok:
            _skip_seen = globals().setdefault("_Q4_LI_SHORT_SKIP", set())
            if rows not in _skip_seen:
                _skip_seen.add(rows)
                print("[q4-li-short-bucket] gate skip rows=%d bucket=%s" % (rows, _gate_ok))
        if _gate_ok:
            groups = torch.empty((rows, block_topk), dtype=torch.int32, device=query.device)
            _seen = globals().setdefault("_Q4_LI_SHORT_SEEN", set())
            if rows not in _seen:
                _seen.add(rows)
                print("[q4-li-short-bucket] engaged rows=%d block_topk=%d (bucket=1 short)" % (rows, block_topk))
            _block = _q4_li_triton.next_power_of_2(block_topk)
            _q4_li_short_groups_kernel[(rows,)](
                attn_metadata.logical_positions[:rows], groups,
                block_topk, compress_ratio, _block,
            )
            packed_width = block_topk + compress_ratio - 1
            pack_qsa_group_indices_npu(
                groups,
                attn_metadata.logical_positions[:rows],
                attn_metadata.seq_lens[:requests],
                attn_metadata.token_to_req[:rows],
                compress_ratio,
                token_topk,
                out[:rows, :packed_width],
            )
            return out

    import cann_ops_transformer  # noqa: F401

    # Metadata uses original-token lengths. Only request-sized arrays are
    # materialized; there is no token-wise length or page-table gather.
    lengths = attn_metadata.seq_lens[:requests]
    if _Q4_ROUTEA_LPS_ON:
        _q4_lps_cache = globals().get("_Q4_LPS_CACHE")
        if _q4_lps_cache is None:
            _q4_lps_cache = _Q4LiPrepStepCache()
            globals()["_Q4_LPS_CACHE"] = _q4_lps_cache
        weights, cu_query, compressed_lengths, residual_lengths = _q4_lps_cache.get(
            int(_Q4_LPS_GEN), query, lengths, attn_metadata.query_start_loc, compress_ratio
        )
    else:
        weights, cu_query, compressed_lengths, residual_lengths = prepare_qsa_lightning_v2_inputs(
            query, lengths, attn_metadata.query_start_loc, compress_ratio
        )
    common = dict(
        cu_seqlens_q=cu_query,
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
    )
    block_topk = token_topk // compress_ratio
    # MRV2 prepares one schedule outside the layer loop. A caller that trims
    # the query further must regenerate it for the new boundary instead.
    metadata = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    if metadata is None or rows != attn_metadata.num_actual_tokens:
        if os.environ.get("Q4_QSA_LI_META_ZERO", "0") == "1":
            # [q4-li-meta-zero] all-zero metadata (verified in input_adapter) -> cached zeros
            metadata = _q4_li_zero_meta(query.device)
        else:
            metadata = torch.ops.cann_ops_transformer.lightning_indexer_metadata(
                query.shape[1],
                1,
                _HEAD_DIM,
                block_topk,
                batch_size=requests,
                **common,
            )
    groups, _ = torch.ops.cann_ops_transformer.lightning_indexer(
        query,
        compressed_key_cache,
        weights,
        block_topk,
        block_table=attn_metadata.block_table[:requests],
        metadata=metadata,
        return_value=0,
        **common,
    )
    packed_width = block_topk + compress_ratio - 1
    pack_qsa_group_indices_npu(
        groups.squeeze(1),
        attn_metadata.logical_positions[:rows],
        lengths,
        attn_metadata.token_to_req[:rows],
        compress_ratio,
        token_topk,
        out[:rows, :packed_width],
    )
    return out


# [q4-li-custom-op] Round-13: qsa_select as an opaque custom op so the short/CANN
# Python branch runs at ACLGraph capture / eager execution (not inside Dynamo FX:
# vllm TorchCompileWithNoGuardsWrapper compiles fullgraph=True dynamic=False with
# guards skipped, so a host bucket value alone cannot recompile).
from vllm.utils.torch_utils import (  # noqa: E402
    direct_register_custom_op as _q4_direct_register_custom_op,
    eager_bypass_custom_op as _q4_eager_bypass_custom_op,
)


class _Q4QsaSelectShim:
    __slots__ = (
        "seq_lens", "query_start_loc", "block_table", "logical_positions",
        "token_to_req", "qsa_lightning_v2_metadata", "num_actual_tokens",
    )

    def __init__(self, seq_lens, query_start_loc, block_table, logical_positions,
                 token_to_req, qsa_lightning_v2_metadata, num_actual_tokens):
        self.seq_lens = seq_lens
        self.query_start_loc = query_start_loc
        self.block_table = block_table
        self.logical_positions = logical_positions
        self.token_to_req = token_to_req
        self.qsa_lightning_v2_metadata = qsa_lightning_v2_metadata
        self.num_actual_tokens = num_actual_tokens


def _q4_qsa_select_impl(query: torch.Tensor, compressed_key_cache: torch.Tensor, seq_lens: torch.Tensor,
                        query_start_loc: torch.Tensor, block_table: torch.Tensor,
                        logical_positions: torch.Tensor, token_to_req: torch.Tensor,
                        meta_tensor: torch.Tensor, out: torch.Tensor,
                        token_topk: int, compress_ratio: int, num_actual_tokens: int,
                        has_metadata: bool) -> torch.Tensor:
    md = _Q4QsaSelectShim(
        seq_lens, query_start_loc, block_table, logical_positions, token_to_req,
        (meta_tensor if has_metadata else None), num_actual_tokens,
    )
    return _qsa_select_host(query, compressed_key_cache, md, token_topk, compress_ratio, out)


def _q4_qsa_select_fake(query: torch.Tensor, compressed_key_cache: torch.Tensor, seq_lens: torch.Tensor,
                        query_start_loc: torch.Tensor, block_table: torch.Tensor,
                        logical_positions: torch.Tensor, token_to_req: torch.Tensor,
                        meta_tensor: torch.Tensor, out: torch.Tensor,
                        token_topk: int, compress_ratio: int, num_actual_tokens: int,
                        has_metadata: bool) -> torch.Tensor:
    return torch.empty_like(out)


_q4_direct_register_custom_op(
    op_name="q4_qsa_select",
    op_func=_q4_qsa_select_impl,
    mutates_args=["out"],
    fake_impl=_q4_qsa_select_fake,
    dispatch_key="PrivateUse1",
)
_q4_qsa_select_op = _q4_eager_bypass_custom_op("q4_qsa_select", _q4_qsa_select_impl)


def qsa_select_paged_tokens_lightning_v2(
    query: torch.Tensor,
    compressed_key_cache: torch.Tensor,
    attn_metadata: QSAIndexerMetadataProtocol,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Host wrapper: Dynamo sees one opaque custom op; eager/capture run the impl."""
    rows = query.shape[0]
    if out is None:
        out = torch.empty(
            (rows, token_topk + compress_ratio - 1), dtype=torch.int32, device=query.device
        )
    meta = getattr(attn_metadata, "qsa_lightning_v2_metadata", None)
    has_metadata = meta is not None
    meta_tensor = meta if has_metadata else torch.zeros(1, dtype=torch.int32, device=query.device)
    return _q4_qsa_select_op(
        query,
        compressed_key_cache,
        attn_metadata.seq_lens,
        attn_metadata.query_start_loc,
        attn_metadata.block_table,
        attn_metadata.logical_positions,
        attn_metadata.token_to_req,
        meta_tensor,
        out,
        int(token_topk),
        int(compress_ratio),
        int(attn_metadata.num_actual_tokens),
        bool(has_metadata),
    )
