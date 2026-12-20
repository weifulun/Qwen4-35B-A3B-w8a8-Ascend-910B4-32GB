// cannop-hc: AIC-only HC GEMV tiling variants (separate AIC-only TU).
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
using AType = Gemm::GemmType<ElementA, LayoutA>;
using BType = Gemm::GemmType<ElementB, LayoutB>;
using CType = Gemm::GemmType<ElementC, LayoutC>;
using L1Down = GemmShape<16, 16, 1024>;
using L0Down = GemmShape<16, 16, 1024>;
using L1Down2048 = GemmShape<16, 16, 2048>;
using L1Down4096 = GemmShape<16, 16, 4096>;
using L1Up = GemmShape<16, 256, 256>;
using L0Up = GemmShape<16, 256, 64>;
using BlockDown = Gemm::Block::BlockMmad<DispatchPolicy, L1Down, L0Down, AType, BType, CType>;
using BlockDown2048 = Gemm::Block::BlockMmad<DispatchPolicy, L1Down2048, L0Down, AType, BType, CType>;
using BlockDown4096 = Gemm::Block::BlockMmad<DispatchPolicy, L1Down4096, L0Down, AType, BType, CType>;
using BlockUp = Gemm::Block::BlockMmad<DispatchPolicy, L1Up, L0Up, AType, BType, CType>;
using BTypeNZ = Gemm::GemmType<ElementB, layout::nZ>;
using BlockDownNZ = Gemm::Block::BlockMmad<DispatchPolicy, L1Down, L0Down, AType, BTypeNZ, CType>;
using BlockUpNZ = Gemm::Block::BlockMmad<DispatchPolicy, L1Up, L0Up, AType, BTypeNZ, CType>;

template <class BlockT>
__aicore__ inline void run_down(GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm,
                                uint32_t rows, uint32_t k, uint32_t n)
{
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockT blockMmad(resource);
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

extern "C" __global__ __aicore__ void hc_gemv_down_k1024_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_down<BlockDown>(x_gm, w_gm, out_gm, rows, k, n);
}

extern "C" __global__ __aicore__ void hc_gemv_down_k2048_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_down<BlockDown2048>(x_gm, w_gm, out_gm, rows, k, n);
}

extern "C" __global__ __aicore__ void hc_gemv_down_k4096_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_down<BlockDown4096>(x_gm, w_gm, out_gm, rows, k, n);
}

extern "C" __global__ __aicore__ void hc_gemv_up_variant_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockUp blockMmad(resource);
    LayoutA layoutA{16U, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, 256U, k};
    for (uint32_t n0 = bid * 256U; n0 < n; n0 += bdim * 256U) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(n0) * k], layoutB,
                  gmC[n0], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}


// ---- pre-NZ (per-N-tile fractal) weight layout variants: GM->L1 is a plain contiguous DataCopy ----
// down: weight packed as [n/16 tiles][k_blk][n_in(16)][k_in(16)] (each tile k*16 elems); layoutB = nZ(k,16)
extern "C" __global__ __aicore__ void hc_gemv_down_nz_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockDownNZ blockMmad(resource);
    LayoutA layoutA{16U, k};
    auto layoutBNZ = layout::nZ::template MakeLayout<ElementB>(k, 16U);
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, 16U, k};
    const uint32_t tiles = n / 16U;
    for (uint32_t t = bid; t < tiles; t += bdim) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(t) * k * 16U], layoutBNZ,
                  gmC[t * 16U], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

// up: weight packed as [n/256 tiles][k_blk][n_blk(16)][n_in(16)][k_in(16)] (each tile k*256 elems); layoutB = nZ(k,256)
extern "C" __global__ __aicore__ void hc_gemv_up_nz_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<ElementC> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ ElementC *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockUpNZ blockMmad(resource);
    LayoutA layoutA{16U, k};
    auto layoutBNZ = layout::nZ::template MakeLayout<ElementB>(k, 256U);
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, 256U, k};
    const uint32_t tiles = n / 256U;
    for (uint32_t t = bid; t < tiles; t += bdim) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(t) * k * 256U], layoutBNZ,
                  gmC[t * 256U], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

void LaunchHcGemvDownNZ(void *x, void *weight, void *out,
                        uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream)
{
    hc_gemv_down_nz_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(out), rows, k, n);
}

void LaunchHcGemvUpNZ(void *x, void *weight, void *out,
                      uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream)
{
    hc_gemv_up_nz_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(out), rows, k, n);
}

void LaunchHcGemvUpVariant(void *x, void *weight, void *out,
                           uint32_t rows, uint32_t k, uint32_t n,
                           uint32_t block_dim, void *stream)
{
    hc_gemv_up_variant_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(out), rows, k, n);
}

void LaunchHcGemvDownVariant(void *x, void *weight, void *out,
                             uint32_t rows, uint32_t k, uint32_t n,
                             uint32_t variant, uint32_t block_dim, void *stream)
{
    if (variant == 0) {
        hc_gemv_down_k1024_kernel<<<block_dim, nullptr, stream>>>(
            reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
            reinterpret_cast<GM_ADDR>(out), rows, k, n);
    } else if (variant == 1) {
        hc_gemv_down_k2048_kernel<<<block_dim, nullptr, stream>>>(
            reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
            reinterpret_cast<GM_ADDR>(out), rows, k, n);
    } else {
        hc_gemv_down_k4096_kernel<<<block_dim, nullptr, stream>>>(
            reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(weight),
            reinterpret_cast<GM_ADDR>(out), rows, k, n);
    }
}

// ---- generic small-M GEMM variants (catlass BlockMmad) for RG / shared-down / GDN-out ----
template <uint32_t L1K, uint32_t NT, uint32_t L0K, typename CElem>
__aicore__ inline void run_sm_gemm(GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm,
                                   uint32_t rows, uint32_t k, uint32_t n)
{
    using CT = Gemm::GemmType<CElem, layout::RowMajor>;
    using BlockT = Gemm::Block::BlockMmad<DispatchPolicy, GemmShape<16, NT, L1K>, GemmShape<16, NT, L0K>,
                                          AType, BType, CT>;
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<ElementA> gmA;
    AscendC::GlobalTensor<ElementB> gmB;
    AscendC::GlobalTensor<CElem> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ ElementA *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ ElementB *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ CElem *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockT blockMmad(resource);
    LayoutA layoutA{16U, k};
    LayoutB layoutB{k, n};
    LayoutC layoutC{16U, n};
    GemmCoord actualShape{rows, NT, k};
    for (uint32_t n0 = bid * NT; n0 < n; n0 += bdim * NT) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(n0) * k], layoutB,
                  gmC[n0], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

#define DEF_SM_GEMM_KERNEL(NAME, L1K, NT, L0K, CELEM) \
extern "C" __global__ __aicore__ void NAME( \
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n) \
{ \
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY); \
    run_sm_gemm<L1K, NT, L0K, CELEM>(x_gm, w_gm, out_gm, rows, k, n); \
}

DEF_SM_GEMM_KERNEL(hc_sm_nt16_k1024_f32, 1024, 16, 1024, float)
DEF_SM_GEMM_KERNEL(hc_sm_nt32_k1024_f32, 1024, 32, 512, float)
DEF_SM_GEMM_KERNEL(hc_sm_nt16_k1024_bf, 1024, 16, 1024, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt32_k1024_bf, 1024, 32, 512, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt16_k512_bf, 512, 16, 512, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt32_k512_bf, 512, 32, 256, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt128_k64_bf, 64, 128, 64, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt256_k64_bf, 64, 256, 64, bfloat16_t)
DEF_SM_GEMM_KERNEL(hc_sm_nt16_k64_bf, 64, 16, 64, bfloat16_t)

void LaunchHcSmGemm(void *x, void *weight, void *out,
                    uint32_t rows, uint32_t k, uint32_t n,
                    uint32_t variant, uint32_t block_dim, void *stream)
{
    GM_ADDR xp = reinterpret_cast<GM_ADDR>(x);
    GM_ADDR wp = reinterpret_cast<GM_ADDR>(weight);
    GM_ADDR op = reinterpret_cast<GM_ADDR>(out);
    switch (variant) {
        case 0: hc_sm_nt16_k1024_f32<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 1: hc_sm_nt32_k1024_f32<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 2: hc_sm_nt16_k1024_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 3: hc_sm_nt32_k1024_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 4: hc_sm_nt16_k512_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 5: hc_sm_nt32_k512_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 6: hc_sm_nt128_k64_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        case 7: hc_sm_nt256_k64_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
        default: hc_sm_nt16_k64_bf<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n); break;
    }
}


// ---- int8 W8A8 HC GEMV prototype (AIC-only): A int8 [M,K], B int8 [N,K]->[K,N], C int32 [M,N] ----
using ATypeI8 = Gemm::GemmType<int8_t, layout::RowMajor>;
using BTypeI8 = Gemm::GemmType<int8_t, layout::ColumnMajor>;
using CTypeI32 = Gemm::GemmType<int32_t, layout::RowMajor>;
using L1DownI8 = GemmShape<32, 32, 1024>;
using L0DownI8 = GemmShape<32, 32, 1024>;
using L1UpI8 = GemmShape<32, 256, 256>;
using L0UpI8 = GemmShape<32, 256, 64>;
using BlockDownI8 = Gemm::Block::BlockMmad<DispatchPolicy, L1DownI8, L0DownI8, ATypeI8, BTypeI8, CTypeI32>;
using BlockUpI8 = Gemm::Block::BlockMmad<DispatchPolicy, L1UpI8, L0UpI8, ATypeI8, BTypeI8, CTypeI32>;

template <class BlockT, uint32_t NT>
__aicore__ inline void run_int8_gemm(GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm,
                                     uint32_t rows, uint32_t k, uint32_t n)
{
    const uint32_t bid = AscendC::GetBlockIdx();
    const uint32_t bdim = AscendC::GetBlockNum();
    AscendC::GlobalTensor<int8_t> gmA;
    AscendC::GlobalTensor<int8_t> gmB;
    AscendC::GlobalTensor<int32_t> gmC;
    gmA.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(x_gm));
    gmB.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t *>(w_gm));
    gmC.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(out_gm));
    Arch::Resource<ArchTag> resource;
    BlockT blockMmad(resource);
    layout::RowMajor layoutA{32U, k};
    layout::ColumnMajor layoutB{k, n};
    layout::RowMajor layoutC{32U, n};
    GemmCoord actualShape{rows, NT, k};
    for (uint32_t n0 = bid * NT; n0 < n; n0 += bdim * NT) {
        blockMmad(gmA, layoutA, gmB[static_cast<uint64_t>(n0) * k], layoutB,
                  gmC[n0], layoutC, actualShape);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void hc_int8_down_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_int8_gemm<BlockDownI8, 32U>(x_gm, w_gm, out_gm, rows, k, n);
}

extern "C" __global__ __aicore__ void hc_int8_up_kernel(
    GM_ADDR x_gm, GM_ADDR w_gm, GM_ADDR out_gm, uint32_t rows, uint32_t k, uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    run_int8_gemm<BlockUpI8, 256U>(x_gm, w_gm, out_gm, rows, k, n);
}

void LaunchHcInt8Gemm(void *x, void *weight, void *out,
                      uint32_t rows, uint32_t k, uint32_t n,
                      uint32_t is_up, uint32_t block_dim, void *stream)
{
    GM_ADDR xp = reinterpret_cast<GM_ADDR>(x);
    GM_ADDR wp = reinterpret_cast<GM_ADDR>(weight);
    GM_ADDR op = reinterpret_cast<GM_ADDR>(out);
    if (is_up) {
        hc_int8_up_kernel<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n);
    } else {
        hc_int8_down_kernel<<<block_dim, nullptr, stream>>>(xp, wp, op, rows, k, n);
    }
}
