#include <algorithm>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "gdn_norm_kernels.h"

namespace {
constexpr uint32_t kMaxBlocks = 40;
constexpr int64_t kD = 128;

c10::optional<at::Tensor> gdn_gated_norm_forward(
    const at::Tensor &x, const at::Tensor &z, const at::Tensor &weight,
    double eps, int64_t silu, int64_t tokens_per_task)
{
    if (x.scalar_type() != at::kBFloat16 || z.scalar_type() != at::kBFloat16 ||
        weight.scalar_type() != at::kBFloat16) return c10::nullopt;
    if (x.dim() != 3 || z.dim() != 3) return c10::nullopt;
    const int64_t T = x.size(0), H = x.size(1);
    if (x.size(2) != kD || z.size(0) != T || z.size(1) != H || z.size(2) != kD) return c10::nullopt;
    if (T <= 0 || H <= 0 || H > 8) return c10::nullopt;
    if (!x.is_contiguous()) return c10::nullopt;
    if (z.stride(2) != 1 || z.stride(1) != kD || z.stride(0) < H * kD) return c10::nullopt;
    if (weight.dim() != 1 || weight.size(0) != kD || !weight.is_contiguous()) return c10::nullopt;
    const uint64_t gap = static_cast<uint64_t>(z.stride(0) - H * kD) * 2ULL;
    if (gap > 0xFFFFFFFFULL) return c10::nullopt;
    int64_t tpT = tokens_per_task;
    if (tpT <= 0) tpT = (T >= 8) ? 2 : 1;  // [r10] auto group tokens (<=20 tasks/1 wave); rows<=8 path already exists
    if (tpT > 2) tpT = 2;
    if (tpT * H > 8) tpT = 1;
    const int64_t tasks = (T + tpT - 1) / tpT;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(kMaxBlocks, tasks));
    auto out = at::empty({T, H * kD}, x.options());
    void *xp = x.data_ptr();
    void *zp = z.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    const uint64_t zs0 = static_cast<uint64_t>(z.stride(0));
    const float eps_f = static_cast<float>(eps);
    const uint32_t silu_u = silu ? 1U : 0U;
    const uint32_t tpT_u = static_cast<uint32_t>(tpT);
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = c10_npu::getCurrentNPUStream(dev_idx).stream(false);
    auto cb = [=]() -> int {
        LaunchQ4GdnGatedNorm(xp, zp, wp, op, static_cast<uint32_t>(T), static_cast<uint32_t>(H),
                             zs0, eps_f, silu_u, tpT_u, blockDim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("q4_gdn_gated_norm", cb);
    return out;
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("gdn_gated_norm_forward", &gdn_gated_norm_forward,
          py::arg("x"), py::arg("z"), py::arg("weight"), py::arg("eps"),
          py::arg("silu") = 1, py::arg("tokens_per_task") = 1);
}
