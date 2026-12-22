# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend V2 model-runner state for Qwen4Exp."""

from __future__ import annotations

import os  # [q4-ngram-fast]
from typing import Any

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.qwen4_exp.amd.model_state import Qwen4ExpModelState
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache

from vllm_ascend.models.qwen4_exp.input_adapter import (
    Qwen4ExpPreparedInputAdapter,
)
from vllm_ascend.worker.v2.model_states.mamba_hybrid import (
    AscendMambaHybridModelState,
)


class AscendQwen4ExpModelState(Qwen4ExpModelState, AscendMambaHybridModelState):
    """Qwen4Exp state with Ascend attention metadata construction.

    Method resolution order keeps the upstream PLE n-gram buffers and input
    preparation from :class:`Qwen4ExpModelState`, while ``prepare_attn``
    resolves to :class:`AscendMambaHybridModelState`, which builds Ascend
    attention metadata and stores it on the state for FULL aclgraph replay
    (``update_full_graph_params`` reads ``model_state.attn_metadata``).
    """

    _skip_spec_cpu_length_sync: bool
    ngram_context: torch.Tensor
    ple_query_start_loc: torch.Tensor

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.qsa_prepared_input_adapter = Qwen4ExpPreparedInputAdapter(model)
        # [q4-gbsa-meta-lut] prebuild rows=1 GBSA metadata LUT before graph capture
        if os.environ.get("Q4_QSA_GBSA_META_LUT", "0") == "1":
            try:
                from vllm_ascend.ops.gbsa import prebuild_rows1_meta_lut_for_layers

                prebuild_rows1_meta_lut_for_layers(model)
            except Exception as _q4_lut_exc:  # pragma: no cover
                print("[q4-gbsa-meta-lut] prebuild failed: %r" % (_q4_lut_exc,), flush=True)
        if self.uses_ngram_embedding and vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # DualChunkSwap can put two segments of each request on one rank.
            capacity = 2 * self.max_num_reqs
            self.ngram_context = self.ngram_context.new_full(
                (capacity, self.ngram_context_len), self.ngram_eos_token_id
            )
            self.ple_query_start_loc = self.ple_query_start_loc.new_zeros(capacity + 1)

    def prepare_inputs(self, input_batch: Any, req_states: Any) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        # Qwen4Exp's RoPE state expands text positions to the three MRoPE axes.
        # Prepare the same tensor passed to model.forward; using the raw 1-D
        # scheduler positions makes the prepared shape miss and silently falls
        # back to a replay-unsafe gather inside the captured QSA forward.
        positions = model_inputs.get("positions", input_batch.positions)
        self.qsa_prepared_input_adapter.prepare_positions(positions, input_batch.num_tokens_after_padding)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        positions = model_inputs.get("positions")
        if positions is not None:
            self.qsa_prepared_input_adapter.prepare_positions(positions, num_tokens)
        return model_inputs

    def prepare_attn(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        metadata = super().prepare_attn(*args, **kwargs)
        cudagraph_mode = kwargs.get("cudagraph_mode")
        if cudagraph_mode is None and len(args) > 1:
            cudagraph_mode = args[1]
        self.qsa_prepared_input_adapter.prepare_attention_metadata(
            metadata,
            full_graph=cudagraph_mode == CUDAGraphMode.FULL,
        )
        return metadata

    def _uses_global_mamba_pcp(self) -> bool:
        return True

    def _prepare_ngram_context(self, input_batch, req_states):
        # [q4-ngram-fast] fused triton path for the common single-rank decode case
        if (
            os.environ.get("Q4_FAST_NGRAM", "0") == "1"
            and getattr(self, "uses_ngram_embedding", False)
            and input_batch.pcp is None
            and not getattr(input_batch, "is_dummy", False)
        ):
            fast = _q4_ngram_context_fast(self, input_batch, req_states)
            if fast is not None:
                return fast
        if input_batch.pcp is None or getattr(input_batch, "is_dummy", False):
            return super()._prepare_ngram_context(input_batch, req_states)
        num_reqs = input_batch.num_reqs
        context = self.ngram_context[: input_batch.num_reqs_after_padding]
        context.fill_(self.ngram_eos_token_id)
        if num_reqs:
            # Each local segment starts at its own position in the request.
            starts = input_batch.seq_lens[:num_reqs] - input_batch.query_start_loc[: num_reqs + 1].diff()
            indices = starts.long().unsqueeze(1) + self.ngram_context_offsets
            requests = input_batch.idx_mapping[:num_reqs].long().unsqueeze(1)
            history = req_states.all_token_ids.gpu[requests, indices.clamp_min(0)]
            context[:num_reqs].copy_(torch.where(indices >= 0, history, self.ngram_eos_token_id))
        return context

    def initialize_spec_cpu_length_sync(self, runner: Any) -> None:
        """Bind length consumers once, after target and draft KV initialization."""
        from vllm_ascend.models.qwen4_exp.cpu_length_sync import can_skip_qwen_cpu_length_sync

        self._skip_spec_cpu_length_sync = False
        if not can_skip_qwen_cpu_length_sync(runner):
            return
        stream = getattr(runner, "num_computed_tokens_stream", None)
        if stream is None or not callable(getattr(stream, "synchronize", None)):
            return
        # Retire any profiling/previous-initialization copy before dropping
        # both its producer and consumer. This runs once, never per token.
        stream.synchronize()
        self._skip_spec_cpu_length_sync = True

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Keep the D2H producer and consumer on the same stable decision."""
        return getattr(self, "_skip_spec_cpu_length_sync", False) is True


__all__ = ["AscendQwen4ExpModelState"]


# [q4-ngram-fast] begin
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _q4_ngram_ctx_kernel(
        ctx_ptr,
        ids_ptr,
        idx_ptr,
        ncomp_ptr,
        eos,
        n_reqs,
        L: tl.constexpr,
        stride_ids_req,
        stride_ids_tok,
        stride_idx,
        stride_ncomp,
    ):
        pid = tl.program_id(0)
        if pid < n_reqs:
            req = tl.load(idx_ptr + pid * stride_idx).to(tl.int64)
            ce = tl.load(ncomp_ptr + req * stride_ncomp).to(tl.int64)
            for j in tl.static_range(L):
                t = ce - L + j
                if t >= 0:
                    val = tl.load(ids_ptr + req * stride_ids_req + t * stride_ids_tok)
                else:
                    val = eos
                tl.store(ctx_ptr + pid * L + j, val)
        else:
            for j in tl.static_range(L):
                tl.store(ctx_ptr + pid * L + j, eos)
except Exception:  # pragma: no cover
    _q4_ngram_ctx_kernel = None


def _q4_ngram_context_fast(state, input_batch, req_states):
    if _q4_ngram_ctx_kernel is None:
        return None
    try:
        ctx = state.ngram_context
        if ctx is None or ctx.dtype != torch.int32 or ctx.dim() != 2 or ctx.stride(1) != 1:
            return None
        max_reqs = int(ctx.shape[0])
        L = int(ctx.shape[1])
        if L <= 0 or L > 8:
            return None
        num_reqs = int(input_batch.num_reqs)
        if num_reqs < 0 or num_reqs > max_reqs:
            return None
        idx_mapping = input_batch.idx_mapping
        ncomp = req_states.num_computed_tokens.gpu
        all_ids = req_states.all_token_ids.gpu
        if idx_mapping is None or ncomp is None or all_ids is None:
            return None
        if idx_mapping.numel() < num_reqs or int(idx_mapping.stride(-1)) != 1:
            return None
        if (
            idx_mapping.device.type != "npu"
            or ncomp.device.type != "npu"
            or all_ids.device.type != "npu"
        ):
            if not getattr(state, "_q4_ngram_fast_warned", False):
                state._q4_ngram_fast_warned = True
                print(
                    "[q4-ngram-fast] fallback: devices idx=%s ncomp=%s ids=%s"
                    % (idx_mapping.device, ncomp.device, all_ids.device),
                    flush=True,
                )
            return None
        if all_ids.dim() != 2 or int(all_ids.stride(1)) != 1 or int(ncomp.dim()) != 1:
            return None
        if int(all_ids.shape[0]) < 1:
            return None
        _q4_ngram_ctx_kernel[(max_reqs,)](
            ctx,
            all_ids,
            idx_mapping,
            ncomp,
            int(state.ngram_eos_token_id),
            num_reqs,
            L=L,
            stride_ids_req=int(all_ids.stride(0)),
            stride_ids_tok=int(all_ids.stride(1)),
            stride_idx=int(idx_mapping.stride(0)),
            stride_ncomp=int(ncomp.stride(0)),
        )
        return ctx
    except Exception as exc:  # pragma: no cover
        if not getattr(state, "_q4_ngram_fast_warned", False):
            state._q4_ngram_fast_warned = True
            print("[q4-ngram-fast] fallback: %s: %s" % (type(exc).__name__, exc), flush=True)
        return None
# [q4-ngram-fast] end
