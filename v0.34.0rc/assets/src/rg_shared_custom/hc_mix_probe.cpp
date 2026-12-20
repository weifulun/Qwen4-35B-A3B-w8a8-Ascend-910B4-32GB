// cannop-hc: MIX probe for partial-fusion feasibility: AIC catlass down with AIV idle (dispatch tax test).
// Separate translation unit (MIX only; KERNEL_TASK_TYPE_DEFAULT is per-file).
#ifndef CATLASS_ARCH
#define CATLASS_ARCH 2201
#endif
#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif
#include "kernel_operator.h"
#include "catlass/arch/arch.hpp"
#include "catlass/arch/resource.hpp"
#include "catlass/coord.hpp"
#include "catlass/gemm_coord.hpp"
#include "catlass/matrix_coord.hpp"
#include "catlass/catlass.hpp"
#include "catlass/gemm/block/block_mmad.hpp"
#include "catlass/gemm/dispatch_policy.hpp"
#include "catlass/gemm/gemm_type.hpp"
#include "catlass/layout/layout.hpp"
#include "probe_kernels.h"

using namespace Catlass;

using ElementA = bfloat16_t;
using ElementB = bfloat16_t;
using ElementC = bfloat16_t;
using LayoutA = layout::RowMajor;
using LayoutB = layout::ColumnMajor;
using LayoutC = layout::RowMajor;
using ArchTag = Arch::AtlasA2;
using DispatchPolicy = Gemm::MmadAtlasA2Pingpong<true>;
using L1Down = GemmShape<16, 16, 1024>;
using L0Down = GemmShape<16, 16, 1024>;
using AType = Gemm::GemmType<ElementA, LayoutA>;
using BType = Gemm::GemmType<ElementB, LayoutB>;
using CType = Gemm::GemmType<ElementC, LayoutC>;
using BlockDown = Gemm::Block::BlockMmad<DispatchPolicy, L1Down, L0Down, AType, BType, CType>;

// AIC: catlass down (same math/tiling as hc_catlass_down_kernel); AIV: idle.
extern "C" __global__ __aicore__ void hc_mix_down_only_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm,
    uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        return;
    }
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockDown blockMmad(resource);
    LayoutA layoutA{16U, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, 16U, k};
    for (uint32_t n0 = bid * 16U; n0 < n; n0 += bdim * 16U) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(n0) * k], layoutB,
                  gmC[n0], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

void LaunchHcMixDownOnly(void *x, void *weight, void *out,
                         uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream)
{
    hc_mix_down_only_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(out), rows, k, n);
}

extern "C" __global__ __aicore__ void hc_mix11_empty_kernel(uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    (void)n;
}

extern "C" __global__ __aicore__ void hc_mix11_down_only_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm,
    uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
    if ASCEND_IS_AIV {
        return;
    }
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockDown blockMmad(resource);
    LayoutA layoutA{16U, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, 16U, k};
    for (uint32_t n0 = bid * 16U; n0 < n; n0 += bdim * 16U) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(n0) * k], layoutB,
                  gmC[n0], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

void LaunchHcMix11Empty(uint32_t block_dim, void *stream)
{
    hc_mix11_empty_kernel<<<block_dim, nullptr, stream>>>(0);
}

void LaunchHcMix11DownOnly(void *x, void *weight, void *out,
                           uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream)
{
    hc_mix11_down_only_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(out), rows, k, n);
}
