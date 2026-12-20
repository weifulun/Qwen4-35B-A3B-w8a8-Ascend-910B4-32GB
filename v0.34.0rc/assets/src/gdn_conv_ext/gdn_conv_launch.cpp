#include <algorithm>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "gdn_conv_kernels.h"

namespace {
constexpr uint32_t kMaxBlocks = 40;

static inline bool fits_u32_gap(int64_t stride, int64_t width)
{
    const uint64_t gap = static_cast<uint64_t>(stride - width) * 2ULL;
    return stride >= width && gap <= 0xFFFFFFFFULL && stride <= (1LL << 40);
}

// Returns out (written in place) on success; nullopt when contract not met.
c10::optional<at::Tensor> gdn_conv_update_forward(
    const at::Tensor &x, const at::Tensor &state, const at::Tensor &weight,
    const at::Tensor &bias, const at::Tensor &idx, const at::Tensor &acc,
    const at::Tensor &qsl, const at::Tensor &out,
    int64_t max_query_len, int64_t silu, int64_t block_d)
{
    if (x.scalar_type() != at::kBFloat16 || state.scalar_type() != at::kBFloat16 ||
        weight.scalar_type() != at::kBFloat16 || bias.scalar_type() != at::kBFloat16 ||
        out.scalar_type() != at::kBFloat16) return c10::nullopt;
    if (idx.scalar_type() != at::kInt || acc.scalar_type() != at::kInt ||
        qsl.scalar_type() != at::kInt) return c10::nullopt;
    if (idx.dim() != 1 || acc.dim() != 1 || qsl.dim() != 1) return c10::nullopt;
    if (!idx.is_contiguous() || !acc.is_contiguous() || !qsl.is_contiguous()) return c10::nullopt;
    const int64_t nreq = idx.size(0);
    if (nreq <= 0 || acc.size(0) != nreq || qsl.size(0) != nreq + 1) return c10::nullopt;
    if (x.dim() != 2 || x.size(1) != 1024 || x.stride(1) != 1) return c10::nullopt;
    if (out.dim() != 2 || out.size(0) != x.size(0) || out.size(1) != 1024 || out.stride(1) != 1)
        return c10::nullopt;
    if (!fits_u32_gap(x.stride(0), 1024) || !fits_u32_gap(out.stride(0), 1024))
        return c10::nullopt;
    if (weight.dim() != 2 || weight.size(0) != 4 || weight.size(1) != 1024 ||
        weight.stride(1) != 1 || !fits_u32_gap(weight.stride(0), 1024))
        return c10::nullopt;
    if (bias.dim() != 1 || bias.size(0) != 1024 || bias.stride(0) != 1) return c10::nullopt;
    if (state.dim() != 3 || state.size(1) != 8 || state.size(2) != 1024 ||
        state.stride(2) != 1 || state.stride(1) < 1024 || state.stride(0) <= 0 ||
        !fits_u32_gap(state.stride(1), 1024)) return c10::nullopt;
    if (state.stride(0) > (1LL << 40)) return c10::nullopt;
    if (max_query_len <= 0 || max_query_len > 6) return c10::nullopt;
    int64_t bd = block_d;
    if (bd <= 0) bd = (nreq <= 4) ? 256 : 512;
    if (bd != 128 && bd != 256 && bd != 512) return c10::nullopt;
    if (1024 % bd != 0) return c10::nullopt;
    const uint32_t nchunks = static_cast<uint32_t>(1024 / bd);
    const uint32_t blockDim = static_cast<uint32_t>(
        std::min<int64_t>(kMaxBlocks, nreq * static_cast<int64_t>(nchunks)));

    void *xp = x.data_ptr();
    void *stp = state.data_ptr();
    void *wp = weight.data_ptr();
    void *bp = bias.data_ptr();
    void *idxp = idx.data_ptr();
    void *accp = acc.data_ptr();
    void *qslp = qsl.data_ptr();
    void *op = out.data_ptr();
    const uint64_t xS0 = static_cast<uint64_t>(x.stride(0));
    const uint64_t outS0 = static_cast<uint64_t>(out.stride(0));
    const uint64_t stS0 = static_cast<uint64_t>(state.stride(0));
    const uint64_t stS1 = static_cast<uint64_t>(state.stride(1));
    const uint64_t wS0 = static_cast<uint64_t>(weight.stride(0));
    const uint32_t silu_u = silu ? 1U : 0U;
    const uint32_t bd_u = static_cast<uint32_t>(bd);
    const uint32_t nreq_u = static_cast<uint32_t>(nreq);
    const uint32_t maxq_u = static_cast<uint32_t>(max_query_len);
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
    auto cb = [=]() -> int {
        LaunchQ4GdnConvUpdate(xp, stp, wp, bp, idxp, accp, qslp, op,
                              1024U, nreq_u, maxq_u, xS0, outS0, stS0, stS1, wS0,
                              silu_u, bd_u, blockDim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("q4_gdn_conv_update", cb);
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gdn_conv_update_forward", &gdn_conv_update_forward,
          py::arg("x"), py::arg("state"), py::arg("weight"), py::arg("bias"),
          py::arg("idx"), py::arg("acc"), py::arg("qsl"), py::arg("out"),
          py::arg("max_query_len"), py::arg("silu") = 1, py::arg("block_d") = -1);
}
