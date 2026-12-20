#include <algorithm>
#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "probe_kernels.h"
#include "hc_aiv_kernels.h"

namespace {

static void *cur_stream_for_dummy(int dev_idx)
{
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    return stream.stream(false);
}

static void *cur_stream_for(const at::Tensor &t, int dev_idx)
{
    (void)t;
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    return stream.stream(false);
}

void py_stream(const at::Tensor &src, at::Tensor &out, int64_t chunk_elems, int64_t block_dim)
{
    TORCH_CHECK(src.scalar_type() == at::kBFloat16 && src.is_contiguous(), "stream expects contiguous bf16 src");
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "stream expects contiguous bf16 out");
    const uint32_t total = static_cast<uint32_t>(src.numel());
    TORCH_CHECK(chunk_elems > 0 && chunk_elems * 2 <= 160 * 1024, "bad chunk_elems");
    const int dev_idx = src.device().index();
    c10_npu::OptionalNPUGuard guard(src.device());
    void *npu_stream = cur_stream_for(src, dev_idx);
    void *sp = src.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchProbeStream(sp, op, total, static_cast<uint32_t>(chunk_elems),
                          static_cast<uint32_t>(block_dim), npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("probe_stream", cb);
}

void py_sync(at::Tensor &out, int64_t nsync, int64_t block_dim)
{
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.is_contiguous(), "sync expects contiguous fp32 out");
    const int dev_idx = out.device().index();
    c10_npu::OptionalNPUGuard guard(out.device());
    void *npu_stream = cur_stream_for(out, dev_idx);
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchProbeSync(op, static_cast<uint32_t>(nsync), static_cast<uint32_t>(block_dim), npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("probe_sync", cb);
}

void py_vec(const at::Tensor &in_bf, at::Tensor &out_f, int64_t reps, int64_t op, int64_t block_dim)
{
    TORCH_CHECK(in_bf.scalar_type() == at::kBFloat16 && in_bf.is_contiguous(), "vec expects contiguous bf16 in");
    TORCH_CHECK(out_f.scalar_type() == at::kFloat && out_f.is_contiguous(), "vec expects contiguous fp32 out");
    const uint32_t n = static_cast<uint32_t>(in_bf.numel());
    TORCH_CHECK(out_f.numel() == in_bf.numel(), "vec size mismatch");
    TORCH_CHECK(n > 0 && n <= 16384, "vec n must be <=16384");
    const int dev_idx = in_bf.device().index();
    c10_npu::OptionalNPUGuard guard(in_bf.device());
    void *npu_stream = cur_stream_for(in_bf, dev_idx);
    void *ip = in_bf.data_ptr();
    void *op_ptr = out_f.data_ptr();
    auto cb = [=]() -> int {
        LaunchProbeVec(ip, op_ptr, n, static_cast<uint32_t>(reps),
                       static_cast<uint32_t>(op), static_cast<uint32_t>(block_dim), npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("probe_vec", cb);
}

void py_empty(int64_t kind, int64_t block_dim)
{
    const int dev_idx = 0;
    c10_npu::OptionalNPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);
    auto cb = [=]() -> int {
        if (kind == 0) {
            LaunchProbeEmptyAiv(static_cast<uint32_t>(block_dim), npu_stream);
        } else if (kind == 1) {
            LaunchProbeEmptyAic(static_cast<uint32_t>(block_dim), npu_stream);
        } else {
            LaunchProbeEmptyMix(static_cast<uint32_t>(block_dim), npu_stream);
        }
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("probe_empty", cb);
}

void py_mix_sync(int64_t nsync, int64_t kind)
{
    const int dev_idx = 0;
    c10_npu::OptionalNPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
    auto stream = c10_npu::getCurrentNPUStream(dev_idx);
    void *npu_stream = stream.stream(false);
    auto cb = [=]() -> int {
        LaunchProbeMixSync(static_cast<uint32_t>(nsync), static_cast<uint32_t>(kind), 20U, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("probe_mix_sync", cb);
}


void py_hc_aiv_cn(const at::Tensor &residual, const at::Tensor &block_out,
                  const c10::optional<at::Tensor> &injection, const at::Tensor &weight,
                  at::Tensor &combined, at::Tensor &normalized,
                  double eps, int64_t hc_count, int64_t block_dim)
{
    TORCH_CHECK(residual.scalar_type() == at::kBFloat16 && block_out.scalar_type() == at::kBFloat16 &&
                weight.scalar_type() == at::kBFloat16 && combined.scalar_type() == at::kBFloat16 &&
                normalized.scalar_type() == at::kBFloat16, "hc_aiv_cn expects bf16");
    TORCH_CHECK(residual.is_contiguous() && block_out.is_contiguous() && weight.is_contiguous() &&
                combined.is_contiguous() && normalized.is_contiguous(), "hc_aiv_cn expects contiguous");
    const uint32_t rows = static_cast<uint32_t>(residual.size(0));
    const uint32_t dim = static_cast<uint32_t>(residual.size(1));
    const uint32_t hc = static_cast<uint32_t>(hc_count);
    TORCH_CHECK(dim % hc == 0, "dim must divide by hc_count");
    const uint32_t group_dim = dim / hc;
    TORCH_CHECK(group_dim == 2048, "prototype requires group_dim=2048");
    TORCH_CHECK(block_out.size(0) == residual.size(0) && block_out.size(1) == group_dim, "block_out shape");
    TORCH_CHECK(combined.sizes() == residual.sizes() && normalized.sizes() == residual.sizes(), "out shape");
    const bool has_inj = injection.has_value();
    if (has_inj) {
        const at::Tensor &inj = *injection;
        TORCH_CHECK(inj.scalar_type() == at::kBFloat16 && inj.is_contiguous() && inj.dim() == 2 &&
                    inj.size(0) == residual.size(0) && inj.size(1) == hc, "injection shape");
    }
    const int64_t wnumel = weight.numel();
    TORCH_CHECK(wnumel == static_cast<int64_t>(group_dim) || wnumel == static_cast<int64_t>(dim), "weight numel");
    const uint32_t weight_shared = (wnumel == static_cast<int64_t>(group_dim)) ? 1U : 0U;
    TORCH_CHECK(rows > 0, "rows>0");
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim) : 24U;
    const int dev_idx = residual.device().index();
    c10_npu::OptionalNPUGuard guard(residual.device());
    void *npu_stream = cur_stream_for(residual, dev_idx);
    void *rp = residual.data_ptr();
    void *bp = block_out.data_ptr();
    void *ip = has_inj ? injection->data_ptr() : residual.data_ptr();
    void *wp = weight.data_ptr();
    void *cp = combined.data_ptr();
    void *np = normalized.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcAivCn(rp, bp, ip, wp, cp, np, rows, dim, group_dim, hc, has_inj ? 1U : 0U,
                      weight_shared, static_cast<float>(eps), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_aiv_cn", cb);
}

void py_hc_aiv_gm(const at::Tensor &x, const at::Tensor &gate, at::Tensor &out,
                  int64_t hc_count, int64_t tile, int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && gate.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "hc_aiv_gm expects bf16");
    TORCH_CHECK(x.is_contiguous() && gate.is_contiguous() && out.is_contiguous(), "hc_aiv_gm contiguous");
    TORCH_CHECK(x.dim() == 2 && x.sizes() == gate.sizes(), "shape");
    const uint32_t rows = static_cast<uint32_t>(x.size(0));
    const uint32_t dim = static_cast<uint32_t>(x.size(1));
    const uint32_t hc = static_cast<uint32_t>(hc_count);
    const uint32_t group_dim = dim / hc;
    TORCH_CHECK(group_dim == 2048, "prototype requires group_dim=2048");
    TORCH_CHECK(tile == 512 || tile == 1024, "tile 512/1024");
    TORCH_CHECK(out.size(0) == rows && out.size(1) == group_dim, "out shape");
    const uint32_t num_tiles = group_dim / static_cast<uint32_t>(tile);
    const uint32_t tasks = rows * num_tiles;
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim) : std::min<uint32_t>(40U, tasks);
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *gp = gate.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcAivGm(xp, gp, op, rows, dim, group_dim, hc, static_cast<uint32_t>(tile), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_aiv_gm", cb);
}

void py_hc_aiv_silu(const at::Tensor &x, at::Tensor &out, int64_t hc_count, int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16, "hc_aiv_silu bf16");
    TORCH_CHECK(x.is_contiguous() && out.is_contiguous() && x.dim() == 2 && x.sizes() == out.sizes(), "silu");
    TORCH_CHECK(x.size(1) <= 256, "silu dim<=256");
    const uint32_t rows = static_cast<uint32_t>(x.size(0));
    const uint32_t dim = static_cast<uint32_t>(x.size(1));
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim) : std::min<uint32_t>(40U, rows);
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcAivSilu(xp, op, rows, dim, static_cast<uint32_t>(hc_count), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_aiv_silu", cb);
}


void py_hc_mix_down_only(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                         int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "hc_mix_down_only expects bf16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2, "2D");
    TORCH_CHECK(weight.size(1) == x.size(1), "K mismatch");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(rows > 0 && rows <= 16, "rows 1..16");
    TORCH_CHECK(k % 1024 == 0 && n % 16 == 0 && n <= 2048, "shape constraints");
    TORCH_CHECK(out.size(0) == rows && out.size(1) == n, "out shape");
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(20, n / 16));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcMixDownOnly(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                            static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_mix_down_only", cb);
}


void py_hc_mix11_empty(int64_t block_dim)
{
    const int dev_idx = 0;
    c10_npu::OptionalNPUGuard guard(c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
    void *npu_stream = cur_stream_for_dummy(dev_idx);
    uint32_t bd = static_cast<uint32_t>(block_dim);
    auto cb = [=]() -> int { LaunchHcMix11Empty(bd, npu_stream); return 0; };
    at_npu::native::OpCommand::RunOpApiV2("hc_mix11_empty", cb);
}

void py_hc_mix11_down_only(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                           int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bf16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight.size(1) == x.size(1), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(20, n / 16));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcMix11DownOnly(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                              static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_mix11_down_only", cb);
}


void py_hc_gemv_down_variant(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                             int64_t variant, int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bf16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight.size(1) == x.size(1), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(20, n / 16));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcGemvDownVariant(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                                static_cast<uint32_t>(n), static_cast<uint32_t>(variant),
                                bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_gemv_down_variant", cb);
}


void py_hc_gemv_up_variant(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                           int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bf16");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight.size(1) == x.size(1), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(16, n / 256));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcGemvUpVariant(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                              static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_gemv_up_variant", cb);
}


void py_hc_gemv_down_nz(const at::Tensor &x, const at::Tensor &weight_packed, at::Tensor &out,
                        int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight_packed.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bf16");
    TORCH_CHECK(x.is_contiguous() && weight_packed.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && out.size(0) == x.size(0), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = out.size(1);
    TORCH_CHECK(n % 16 == 0 && k % 16 == 0 && weight_packed.numel() == k * n, "nz shape");
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(20, n / 16));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight_packed.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcGemvDownNZ(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                           static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_gemv_down_nz", cb);
}

void py_hc_gemv_up_nz(const at::Tensor &x, const at::Tensor &weight_packed, at::Tensor &out,
                      int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight_packed.scalar_type() == at::kBFloat16 &&
                out.scalar_type() == at::kBFloat16, "bf16");
    TORCH_CHECK(x.is_contiguous() && weight_packed.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && out.dim() == 2 && out.size(0) == x.size(0), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = out.size(1);
    TORCH_CHECK(n % 256 == 0 && k % 16 == 0 && weight_packed.numel() == k * n, "nz shape");
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(16, n / 256));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight_packed.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcGemvUpNZ(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                         static_cast<uint32_t>(n), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_gemv_up_nz", cb);
}


void py_hc_sm_gemm(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                   int64_t variant, int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16, "bf16 in");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight.size(1) == x.size(1), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(out.size(0) == rows && out.size(1) == n, "out shape");
    const bool f32 = (variant == 0 || variant == 1);
    TORCH_CHECK(out.scalar_type() == (f32 ? at::kFloat : at::kBFloat16), "out dtype vs variant");
    const uint32_t nt = (variant == 1 || variant == 3 || variant == 5 || variant == 7) ? 32U
                        : (variant == 6 ? 128U : (variant == 7 ? 256U : 16U));
    const uint32_t ntile = (variant == 7) ? 256U : nt;
    const int64_t tiles = (n + ntile - 1) / ntile;
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(20, tiles));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcSmGemm(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                       static_cast<uint32_t>(n), static_cast<uint32_t>(variant), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_sm_gemm", cb);
}


void py_hc_int8_gemm(const at::Tensor &x, const at::Tensor &weight, at::Tensor &out,
                     int64_t is_up, int64_t block_dim)
{
    TORCH_CHECK(x.scalar_type() == at::kChar && weight.scalar_type() == at::kChar &&
                out.scalar_type() == at::kInt, "int8 in / int32 out");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous() && out.is_contiguous(), "contiguous");
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && weight.size(1) == x.size(1), "shape");
    const int64_t rows = x.size(0);
    const int64_t k = x.size(1);
    const int64_t n = weight.size(0);
    TORCH_CHECK(out.size(0) == rows && out.size(1) == n, "out shape");
    const int64_t nt = is_up ? 256 : 32;
    const int64_t tiles = (n + nt - 1) / nt;
    const uint32_t bdim = (block_dim > 0) ? static_cast<uint32_t>(block_dim)
                                          : static_cast<uint32_t>(std::min<int64_t>(is_up ? 16 : 20, tiles));
    const int dev_idx = x.device().index();
    c10_npu::OptionalNPUGuard guard(x.device());
    void *npu_stream = cur_stream_for(x, dev_idx);
    void *xp = x.data_ptr();
    void *wp = weight.data_ptr();
    void *op = out.data_ptr();
    auto cb = [=]() -> int {
        LaunchHcInt8Gemm(xp, wp, op, static_cast<uint32_t>(rows), static_cast<uint32_t>(k),
                         static_cast<uint32_t>(n), static_cast<uint32_t>(is_up ? 1 : 0), bdim, npu_stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("hc_int8_gemm", cb);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("stream", &py_stream, "MTE2 stream bandwidth probe", py::arg("src"), py::arg("out"),
          py::arg("chunk_elems") = 8192, py::arg("block_dim") = 40);
    m.def("sync", &py_sync, "SyncAll<true> cost probe", py::arg("out"), py::arg("nsync") = 4,
          py::arg("block_dim") = 40);
    m.def("vec", &py_vec, "vector throughput probe", py::arg("in_bf"), py::arg("out_f"),
          py::arg("reps") = 16, py::arg("op") = 0, py::arg("block_dim") = 1);
    m.def("empty", &py_empty, "empty kernel dispatch probe", py::arg("kind") = 0, py::arg("block_dim") = 40);
    m.def("mix_sync", &py_mix_sync, "MIX sync probe kind 0=false 1=true 2=pair 3=aiv2aic",
          py::arg("nsync") = 1, py::arg("kind") = 0);
    m.def("hc_aiv_cn", &py_hc_aiv_cn, "AscendC HC combine_norm prototype",
          py::arg("residual"), py::arg("block_out"), py::arg("injection"), py::arg("weight"),
          py::arg("combined"), py::arg("normalized"), py::arg("eps"), py::arg("hc_count") = 4,
          py::arg("block_dim") = 0);
    m.def("hc_aiv_gm", &py_hc_aiv_gm, "AscendC HC gate_mix prototype",
          py::arg("x"), py::arg("gate"), py::arg("out"), py::arg("hc_count") = 4,
          py::arg("tile") = 1024, py::arg("block_dim") = 0);
    m.def("hc_aiv_silu", &py_hc_aiv_silu, "AscendC HC silu prototype",
          py::arg("x"), py::arg("out"), py::arg("hc_count") = 4, py::arg("block_dim") = 0);
    m.def("hc_mix_down_only", &py_hc_mix_down_only, "MIX catlass down with idle AIV (dispatch test)",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("block_dim") = 0);
    m.def("hc_mix11_empty", &py_hc_mix11_empty, "MIX 1:1 empty", py::arg("block_dim") = 17);
    m.def("hc_mix11_down_only", &py_hc_mix11_down_only, "MIX 1:1 catlass down idle AIV",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("block_dim") = 0);
    m.def("hc_gemv_down_variant", &py_hc_gemv_down_variant, "AIC gemv down tiling variants (0=k1024,1=k2048,2=k4096)",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("variant") = 0, py::arg("block_dim") = 0);
    m.def("hc_gemv_up_variant", &py_hc_gemv_up_variant, "AIC gemv up variant (runtime block_dim)",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("block_dim") = 0);
    m.def("hc_gemv_down_nz", &py_hc_gemv_down_nz, "AIC gemv down with pre-NZ packed weight",
          py::arg("x"), py::arg("weight_packed"), py::arg("out"), py::arg("block_dim") = 0);
    m.def("hc_gemv_up_nz", &py_hc_gemv_up_nz, "AIC gemv up with pre-NZ packed weight",
          py::arg("x"), py::arg("weight_packed"), py::arg("out"), py::arg("block_dim") = 0);
    m.def("hc_int8_gemm", &py_hc_int8_gemm, "int8 W8A8 HC GEMV prototype (AIC-only, int32 out): is_up=0 down, 1 up",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("is_up") = 0, py::arg("block_dim") = 0);
    m.def("hc_sm_gemm", &py_hc_sm_gemm, "small-M catlass GEMM variants (0=nt16k1024f32,1=nt32k1024f32,2=nt16k1024bf,3=nt32k1024bf,4=nt16k512bf,5=nt32k512bf,6=nt128k64bf,7=nt256k64bf,8=nt16k64bf)",
          py::arg("x"), py::arg("weight"), py::arg("out"), py::arg("variant") = 0, py::arg("block_dim") = 0);
}
