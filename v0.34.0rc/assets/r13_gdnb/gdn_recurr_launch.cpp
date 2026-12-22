#include <algorithm>
#include <cstdint>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "gdn_recurr_kernels.h"

namespace {

constexpr uint32_t kMaxBlocks = 40;
constexpr int64_t kHeadDim = 128;

static inline bool head_contig_3d(const at::Tensor &t, int64_t head_dim)
{
    if (t.dim() != 3 || t.size(2) != head_dim) return false;
    if (t.stride(2) != 1 || t.stride(1) != head_dim) return false;
    if (t.stride(0) < head_dim) return false;
    const uint64_t gap = static_cast<uint64_t>(t.stride(0) - head_dim) * 2ULL;
    return gap <= 0xFFFFFFFFULL;
}

// Returns out [T, Nv, 128] bf16 on success; nullopt when the call does not
// match the fused decode contract (caller falls back to the fla_npu op).
c10::optional<at::Tensor> gdn_recurr_forward(
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value,
    const at::Tensor &state, const at::Tensor &beta, const at::Tensor &gate,
    const at::Tensor &lengths, const at::Tensor &indices,
    const c10::optional<at::Tensor> &accepted,
    const at::Tensor &a_log, const at::Tensor &dt_bias,
    double scale, int64_t forced_chunks)
{
    if (query.scalar_type() != at::kBFloat16 || key.scalar_type() != at::kBFloat16 ||
        value.scalar_type() != at::kBFloat16 || beta.scalar_type() != at::kBFloat16 ||
        gate.scalar_type() != at::kBFloat16 || state.scalar_type() != at::kBFloat16) {
        return c10::nullopt;
    }
    if (a_log.scalar_type() != at::kFloat || dt_bias.scalar_type() != at::kFloat) {
        return c10::nullopt;
    }
    if (lengths.scalar_type() != at::kInt || indices.scalar_type() != at::kInt) {
        return c10::nullopt;
    }
    if (!head_contig_3d(query, kHeadDim) || !head_contig_3d(key, kHeadDim) ||
        !head_contig_3d(value, kHeadDim)) {
        return c10::nullopt;
    }
    const int64_t T = query.size(0);
    const int64_t Nk = query.size(1);
    const int64_t Nv = value.size(1);
    if (T <= 0 || Nk <= 0 || Nv <= 0 || Nv > 8 || (Nv % Nk) != 0) return c10::nullopt;
    if (key.size(0) != T || key.size(1) != Nk || value.size(0) != T) return c10::nullopt;
    if (beta.dim() != 2 || gate.dim() != 2 || beta.size(0) != T || beta.size(1) != Nv ||
        gate.size(0) != T || gate.size(1) != Nv) {
        return c10::nullopt;
    }
    if (beta.stride(1) != 1 || gate.stride(1) != 1) return c10::nullopt;
    if (beta.stride(0) < Nv || gate.stride(0) < Nv) return c10::nullopt;
    {
        const uint64_t bGap = static_cast<uint64_t>(beta.stride(0) - Nv) * 2ULL;
        const uint64_t gGap = static_cast<uint64_t>(gate.stride(0) - Nv) * 2ULL;
        if (bGap > 0xFFFFFFFFULL || gGap > 0xFFFFFFFFULL) return c10::nullopt;
        if (static_cast<uint64_t>(beta.stride(0)) > (1ULL << 40) ||
            static_cast<uint64_t>(gate.stride(0)) > (1ULL << 40)) return c10::nullopt;
    }
    if (state.dim() != 4 || state.size(1) != Nv || state.size(2) != kHeadDim ||
        state.size(3) != kHeadDim) {
        return c10::nullopt;
    }
    if (state.stride(3) != 1 || state.stride(2) < kHeadDim || state.stride(0) <= 0 ||
        state.stride(1) <= 0) {
        return c10::nullopt;
    }
    {
        const uint64_t gap2 = static_cast<uint64_t>(state.stride(2) - kHeadDim) * 2ULL;
        if (gap2 > 0xFFFFFFFFULL) return c10::nullopt;
        const uint64_t st0 = static_cast<uint64_t>(state.stride(0));
        const uint64_t st1 = static_cast<uint64_t>(state.stride(1));
        if (st0 > (1ULL << 40) || st1 > (1ULL << 40)) return c10::nullopt;
    }
    if (lengths.dim() != 1 || !lengths.is_contiguous() || lengths.numel() < 2) return c10::nullopt;
    const int64_t B = lengths.numel() - 1;
    if (indices.dim() != 1 || !indices.is_contiguous() || indices.numel() != T) return c10::nullopt;
    if (a_log.numel() < Nv || !a_log.is_contiguous() || dt_bias.numel() < Nv ||
        !dt_bias.is_contiguous()) {
        return c10::nullopt;
    }
    uint32_t hasAccepted = 0;
    if (accepted.has_value()) {
        const at::Tensor &acc = *accepted;
        if (acc.scalar_type() != at::kInt || acc.dim() != 1 || !acc.is_contiguous() ||
            acc.numel() != B) {
            return c10::nullopt;
        }
        hasAccepted = 1;
    }

    uint32_t chunks = 1;
    if (forced_chunks > 0) {
        if (forced_chunks == 1 || forced_chunks == 2 || forced_chunks == 4 || forced_chunks == 8) {
            chunks = static_cast<uint32_t>(forced_chunks);
        } else {
            return c10::nullopt;
        }
    } else {
        // Auto tiling (measured on 108, T=6/B=1 + B=3..8 sweeps):
        //   B=1/2, L>1 : chunks=4 (16/32 blocks, R=32, pipelined token loop)
        //   B=3..5, L>1: chunks=2 (24..40 blocks, R=64)
        //   avgL<=1 (draft / plain decode): chunks=2 for B*Nv<=8, else fallback
        //   B*Nv>20 (c8/c16/c32 verify batches): fallback to fla_npu (no regression)
        const uint64_t headTasks = static_cast<uint64_t>(B) * static_cast<uint64_t>(Nv);
        const int64_t avgL = T / B;
        if (avgL <= 1) {
            if (headTasks <= 8) chunks = 2;
            else return c10::nullopt;
        } else if (headTasks <= 8) {
            chunks = 4;
        } else if (headTasks <= 20) {
            chunks = 2;
        } else if (headTasks <= 40) {
            chunks = 1;   // [q4-B] c8 verify (B=8,Nv=4 -> 32): custom ch1 29.51us vs CANN fallback 30.14us
        } else {
            chunks = 2;   // [q4-B] c16/c32 (headTasks 64/128): ch2 85.4us (T192) vs ref 96.6us; T96 51.6us eq
        }
    }
    const uint32_t rowsPerChunk = static_cast<uint32_t>(kHeadDim) / chunks;
    const uint64_t headTasks = static_cast<uint64_t>(B) * static_cast<uint64_t>(Nv);
    const uint64_t totalTasks = headTasks * chunks;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<uint64_t>(kMaxBlocks, totalTasks));

    auto out = at::empty({T, Nv, kHeadDim}, value.options());
    if (!out.is_contiguous()) return c10::nullopt;

    void *q_ptr = query.data_ptr();
    void *k_ptr = key.data_ptr();
    void *v_ptr = value.data_ptr();
    void *state_ptr = state.data_ptr();
    void *beta_ptr = beta.data_ptr();
    void *gate_ptr = gate.data_ptr();
    void *len_ptr = lengths.data_ptr();
    void *idx_ptr = indices.data_ptr();
    void *acc_ptr = accepted.has_value() ? accepted->data_ptr() : beta.data_ptr();
    void *alog_ptr = a_log.data_ptr();
    void *bias_ptr = dt_bias.data_ptr();
    void *out_ptr = out.data_ptr();
    const uint64_t qStride0 = static_cast<uint64_t>(query.stride(0));
    const uint64_t kStride0 = static_cast<uint64_t>(key.stride(0));
    const uint64_t vStride0 = static_cast<uint64_t>(value.stride(0));
    const uint64_t oStride0 = static_cast<uint64_t>(out.stride(0));
    const uint64_t st0 = static_cast<uint64_t>(state.stride(0));
    const uint64_t st1 = static_cast<uint64_t>(state.stride(1));
    const uint64_t st2 = static_cast<uint64_t>(state.stride(2));
    const uint64_t bStride0 = static_cast<uint64_t>(beta.stride(0));
    const uint64_t gStride0 = static_cast<uint64_t>(gate.stride(0));
    const uint64_t stateSlots = static_cast<uint64_t>(state.size(0));
    const uint64_t totalTokens = static_cast<uint64_t>(T);
    const uint64_t valueHeads = static_cast<uint64_t>(Nv);
    const uint64_t keyHeads = static_cast<uint64_t>(Nk);
    const uint64_t batchSize = static_cast<uint64_t>(B);
    const float scale_f = static_cast<float>(scale);

    const int dev_idx = query.device().index();
    c10_npu::OptionalNPUGuard guard(query.device());
    void *npu_stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);

    auto cb = [=]() -> int {
        LaunchQ4GdnRecurr(q_ptr, k_ptr, v_ptr, state_ptr, beta_ptr, gate_ptr,
                          len_ptr, idx_ptr, acc_ptr, alog_ptr, bias_ptr, out_ptr,
                          qStride0, kStride0, vStride0, oStride0,
                          st0, st1, st2, bStride0, gStride0,
                          totalTokens, valueHeads, keyHeads,
                          batchSize, stateSlots, chunks, rowsPerChunk,
                          hasAccepted, scale_f, blockDim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("q4_gdn_recurr_decode", cb);
    return out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gdn_recurr_forward", &gdn_recurr_forward,
          py::arg("query"), py::arg("key"), py::arg("value"), py::arg("state"),
          py::arg("beta"), py::arg("gate"), py::arg("lengths"), py::arg("indices"),
          py::arg("accepted"), py::arg("a_log"), py::arg("dt_bias"),
          py::arg("scale"), py::arg("chunks") = -1);
}
