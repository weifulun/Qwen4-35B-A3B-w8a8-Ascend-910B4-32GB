#include <algorithm>
#include <torch/extension.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "hc_catlass_kernels.h"

namespace {

constexpr int64_t kMaxCatlassRows = 16;

static void check_common(const at::Tensor &x, const at::Tensor &weight)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16,
                "hc_catlass expects bf16 tensors");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "hc_catlass expects contiguous tensors");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "hc_catlass expects 2D tensors");
    TORCH_CHECK(x.size(0) > 0 && x.size(0) <= kMaxCatlassRows, "hc_catlass rows must be 1..16");
    TORCH_CHECK(weight.size(1) == x.size(1), "hc_catlass K mismatch");
    TORCH_CHECK(x.size(1) > 0, "hc_catlass empty K");
}

static at::Tensor hc_catlass_down(const at::Tensor &x, const at::Tensor &weight)
{
    check_common(x, weight);
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(k % 1024 == 0, "hc_catlass_down K must be multiple of 1024");
    TORCH_CHECK(n % 16 == 0, "hc_catlass_down N must be multiple of 16");
    TORCH_CHECK(n <= 2048, "hc_catlass_down N too large");
    // BlockMmad writes only actualShape.m()==rows rows (verified with guard rows), so exact-size
    // output avoids per-capture memory bloat (rows are decode shapes 1/4/6).
    at::Tensor out_buf = at::empty({rows, n}, x.options());
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out_buf.data_ptr();
    uint32_t bdim = static_cast<uint32_t>(std::min<int64_t>(20, n / 16));
    auto cb = [=]() -> int {
        LaunchHcCatlassDown(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                            static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_catlass_down", cb);
    return out_buf;
}

static at::Tensor hc_catlass_up(const at::Tensor &x, const at::Tensor &weight)
{
    check_common(x, weight);
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(k == 256, "hc_catlass_up K must be 256");
    TORCH_CHECK(n % 256 == 0, "hc_catlass_up N must be multiple of 256");
    at::Tensor out_buf = at::empty({rows, n}, x.options());
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out_buf.data_ptr();
    uint32_t bdim = static_cast<uint32_t>(std::min<int64_t>(16, n / 256));
    auto cb = [=]() -> int {
        LaunchHcCatlassUp(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                          static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_catlass_up", cb);
    return out_buf;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("catlass_down", &hc_catlass_down, "HC CATLASS bf16 down GEMV (decode rows<=16)",
          py::arg("x"), py::arg("weight"));
    m.def("catlass_up", &hc_catlass_up, "HC CATLASS bf16 up GEMV (decode rows<=16)",
          py::arg("x"), py::arg("weight"));
}
