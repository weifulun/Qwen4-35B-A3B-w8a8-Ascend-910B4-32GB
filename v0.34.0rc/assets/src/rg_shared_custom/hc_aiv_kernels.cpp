// cannop-hc: optimized AscendC AIV kernels for HC glue (combine_norm / gate_mix / silu).
// AIV_ONLY translation unit (do not mix task types in one file: KERNEL_TASK_TYPE_DEFAULT is per-file).
#include "kernel_operator.h"
#include "hc_aiv_kernels.h"

using namespace AscendC;

namespace {
constexpr uint32_t kMaxGroup = 2048;
constexpr uint32_t kMaxHill = 8192;
constexpr uint32_t kMaxSilu = 256;
}

// combined = (residual + 2*sigmoid(inj/hc) * block_out) -> bf16
// normalized = gemma_rmsnorm(combined) -> bf16
extern "C" __global__ __aicore__ void hc_aiv_cn_kernel(
    GM_ADDR residual_gm, GM_ADDR block_gm, GM_ADDR inj_gm, GM_ADDR weight_gm,
    GM_ADDR comb_gm, GM_ADDR norm_gm,
    uint32_t rows, uint32_t dim, uint32_t group_dim, uint32_t hc_count,
    uint32_t has_inj, uint32_t weight_shared, float eps)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> resBfB, blkBfB, wBfB, combBfB, normBfB, injBfB;
    TBuf<TPosition::VECCALC> resFB, blkFB, cfFB, sqB, wFB, normFB, tmpFB, redTmpB, redDstB, onesB;
    pipe.InitBuffer(resBfB, kMaxGroup * sizeof(bfloat16_t));
    pipe.InitBuffer(blkBfB, kMaxGroup * sizeof(bfloat16_t));
    pipe.InitBuffer(wBfB, kMaxGroup * sizeof(bfloat16_t));
    pipe.InitBuffer(combBfB, kMaxGroup * sizeof(bfloat16_t));
    pipe.InitBuffer(normBfB, kMaxGroup * sizeof(bfloat16_t));
    pipe.InitBuffer(injBfB, 32);
    pipe.InitBuffer(resFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(blkFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(cfFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(sqB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(wFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(normFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(tmpFB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(redTmpB, kMaxGroup * sizeof(float));
    pipe.InitBuffer(redDstB, 32);
    pipe.InitBuffer(onesB, 32);

    LocalTensor<bfloat16_t> resBf = resBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> blkBf = blkBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> wBf = wBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> combBf = combBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> normBf = normBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> injBf = injBfB.Get<bfloat16_t>();
    LocalTensor<float> resF = resFB.Get<float>();
    LocalTensor<float> blkF = blkFB.Get<float>();
    LocalTensor<float> cfF = cfFB.Get<float>();
    LocalTensor<float> sq = sqB.Get<float>();
    LocalTensor<float> wF = wFB.Get<float>();
    LocalTensor<float> normF = normFB.Get<float>();
    LocalTensor<float> tmpF = tmpFB.Get<float>();
    LocalTensor<float> redTmp = redTmpB.Get<float>();
    LocalTensor<float> redDst = redDstB.Get<float>();
    LocalTensor<float> ones = onesB.Get<float>();

    GlobalTensor<bfloat16_t> resGm, blkGm, injGm, wGm, combGm, normGm;
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(residual_gm));
    blkGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(block_gm));
    injGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inj_gm));
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight_gm));
    combGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(comb_gm));
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(norm_gm));

    Duplicate(ones, 1.0f, 8);
    PipeBarrier<PIPE_V>();

    const uint32_t tasks = rows * hc_count;
    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum();
    const uint32_t count = group_dim;
    const float inv_group = 1.0f / static_cast<float>(group_dim);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};

    for (uint32_t task = bid; task < tasks; task += bnum) {
        const uint32_t row = task / hc_count;
        const uint32_t stream = task % hc_count;
        const uint64_t rowBaseRes = static_cast<uint64_t>(row) * dim;
        const uint64_t rowBaseGrp = static_cast<uint64_t>(row) * group_dim;
        const uint64_t colBase = static_cast<uint64_t>(stream) * group_dim;

        // issue all loads together
        DataCopy(resBf, resGm[rowBaseRes + colBase], count);
        DataCopy(blkBf, blkGm[rowBaseGrp], count);
        DataCopy(wBf, wGm[weight_shared ? 0ULL : colBase], count);
        if (has_inj) {
            DataCopyExtParams icp{1, static_cast<uint32_t>(hc_count * 2U), 0, 0, 0};
            DataCopyPad(injBf, injGm[static_cast<uint64_t>(row) * hc_count], icp, pad);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        float factor = 1.0f;
        if (has_inj) {
            Cast(redDst, injBf, RoundMode::CAST_NONE, hc_count);
            PipeBarrier<PIPE_V>();
            Muls(redDst, redDst, -inv_hc, hc_count);
            PipeBarrier<PIPE_V>();
            Exp(redDst, redDst, hc_count);
            PipeBarrier<PIPE_V>();
            Adds(redDst, redDst, 1.0f, hc_count);
            PipeBarrier<PIPE_V>();
            Div(redDst, ones, redDst, hc_count);
            PipeBarrier<PIPE_V>();
            Muls(redDst, redDst, 2.0f, hc_count);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            factor = redDst.GetValue(stream);
        }

        Cast(resF, resBf, RoundMode::CAST_NONE, count);
        Cast(blkF, blkBf, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        if (has_inj) {
            Muls(blkF, blkF, factor, count);
            PipeBarrier<PIPE_V>();
        }
        Add(resF, resF, blkF, count);
        PipeBarrier<PIPE_V>();
        Cast(combBf, resF, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(combGm[rowBaseRes + colBase], combBf, count);
        PipeBarrier<PIPE_V>();

        Cast(cfF, combBf, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(sq, cfF, cfF, count);
        PipeBarrier<PIPE_V>();
        ReduceSum<float, true>(redDst, sq, redTmp, static_cast<int32_t>(count));
        PipeBarrier<PIPE_V>();
        Muls(redDst, redDst, inv_group, 8);
        PipeBarrier<PIPE_V>();
        Adds(redDst, redDst, eps, 8);
        PipeBarrier<PIPE_V>();
        Sqrt(redDst, redDst, 8);
        PipeBarrier<PIPE_V>();
        Div(redDst, ones, redDst, 8);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float rrms = redDst.GetValue(0);

        Cast(wF, wBf, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Muls(normF, cfF, rrms, count);
        PipeBarrier<PIPE_V>();
        Mul(tmpF, normF, wF, count);
        PipeBarrier<PIPE_V>();
        Add(normF, normF, tmpF, count);
        PipeBarrier<PIPE_V>();
        Cast(normBf, normF, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(normGm[rowBaseRes + colBase], normBf, count);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

// out[m, j] = (1/hc) * sum_s sigmoid(gate[m, s*group + j]) * x[m, s*group + j]
extern "C" __global__ __aicore__ void hc_aiv_gm_kernel(
    GM_ADDR x_gm, GM_ADDR gate_gm, GM_ADDR out_gm,
    uint32_t rows, uint32_t dim, uint32_t group_dim, uint32_t hc_count, uint32_t tile)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    const uint32_t tot_max = 4U * 1024U;
    TBuf<TPosition::VECCALC> xBfB, gBfB, xFB, gFB, accB, outBfB, onesB;
    pipe.InitBuffer(xBfB, tot_max * sizeof(bfloat16_t));
    pipe.InitBuffer(gBfB, tot_max * sizeof(bfloat16_t));
    pipe.InitBuffer(xFB, tot_max * sizeof(float));
    pipe.InitBuffer(gFB, tot_max * sizeof(float));
    pipe.InitBuffer(accB, 1024U * sizeof(float));
    pipe.InitBuffer(outBfB, 1024U * sizeof(bfloat16_t));
    pipe.InitBuffer(onesB, tot_max * sizeof(float));

    LocalTensor<bfloat16_t> xBf = xBfB.Get<bfloat16_t>();
    LocalTensor<bfloat16_t> gBf = gBfB.Get<bfloat16_t>();
    LocalTensor<float> xF = xFB.Get<float>();
    LocalTensor<float> gF = gFB.Get<float>();
    LocalTensor<float> acc = accB.Get<float>();
    LocalTensor<bfloat16_t> outBf = outBfB.Get<bfloat16_t>();
    LocalTensor<float> ones = onesB.Get<float>();

    GlobalTensor<bfloat16_t> xGm, gGm, outGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x_gm));
    gGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate_gm));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out_gm));

    const uint32_t tot = hc_count * tile;
    Duplicate(ones, 1.0f, tot);
    PipeBarrier<PIPE_V>();

    const uint32_t num_tiles = group_dim / tile;
    const uint32_t tasks = rows * num_tiles;
    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum();
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};

    for (uint32_t task = bid; task < tasks; task += bnum) {
        const uint32_t row = task / num_tiles;
        const uint32_t ti = task % num_tiles;
        const uint32_t off = ti * tile;
        const uint64_t base = static_cast<uint64_t>(row) * dim + off;

        DataCopyExtParams cp{static_cast<uint16_t>(hc_count),
                             static_cast<uint32_t>(tile * 2U),
                             static_cast<uint32_t>((group_dim - tile) * 2U), 0, 0};
        DataCopyPad(xBf, xGm[base], cp, pad);
        DataCopyPad(gBf, gGm[base], cp, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Cast(xF, xBf, RoundMode::CAST_NONE, tot);
        Cast(gF, gBf, RoundMode::CAST_NONE, tot);
        PipeBarrier<PIPE_V>();
        Muls(gF, gF, -1.0f, tot);
        PipeBarrier<PIPE_V>();
        Exp(gF, gF, tot);
        PipeBarrier<PIPE_V>();
        Adds(gF, gF, 1.0f, tot);
        PipeBarrier<PIPE_V>();
        Div(gF, ones, gF, tot);
        PipeBarrier<PIPE_V>();
        Mul(gF, gF, xF, tot);
        PipeBarrier<PIPE_V>();
        Add(acc, gF, gF[tile], tile);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, gF[2U * tile], tile);
        PipeBarrier<PIPE_V>();
        Add(acc, acc, gF[3U * tile], tile);
        PipeBarrier<PIPE_V>();
        Muls(acc, acc, inv_hc, tile);
        PipeBarrier<PIPE_V>();
        Cast(outBf, acc, RoundMode::CAST_RINT, tile);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams ocp{1, static_cast<uint32_t>(tile * 2U), 0, 0, 0};
        DataCopyPad(outGm[static_cast<uint64_t>(row) * group_dim + off], outBf, ocp);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

// out = silu(x / hc) = v * sigmoid(v), v = x/hc
extern "C" __global__ __aicore__ void hc_aiv_silu_kernel(
    GM_ADDR x_gm, GM_ADDR out_gm, uint32_t rows, uint32_t dim, uint32_t hc_count)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> xBfB, xFB, sigFB, outBfB, onesB;
    pipe.InitBuffer(xBfB, kMaxSilu * sizeof(bfloat16_t));
    pipe.InitBuffer(xFB, kMaxSilu * sizeof(float));
    pipe.InitBuffer(sigFB, kMaxSilu * sizeof(float));
    pipe.InitBuffer(outBfB, kMaxSilu * sizeof(bfloat16_t));
    pipe.InitBuffer(onesB, kMaxSilu * sizeof(float));

    LocalTensor<bfloat16_t> xBf = xBfB.Get<bfloat16_t>();
    LocalTensor<float> xF = xFB.Get<float>();
    LocalTensor<float> sigF = sigFB.Get<float>();
    LocalTensor<bfloat16_t> outBf = outBfB.Get<bfloat16_t>();
    LocalTensor<float> ones = onesB.Get<float>();
    GlobalTensor<bfloat16_t> xGm, outGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x_gm));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out_gm));

    Duplicate(ones, 1.0f, kMaxSilu);
    PipeBarrier<PIPE_V>();
    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum();
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    for (uint32_t row = bid; row < rows; row += bnum) {
        DataCopy(xBf, xGm[static_cast<uint64_t>(row) * dim], dim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(xF, xBf, RoundMode::CAST_NONE, dim);
        PipeBarrier<PIPE_V>();
        Muls(xF, xF, inv_hc, dim);
        PipeBarrier<PIPE_V>();
        Muls(sigF, xF, -1.0f, dim);
        PipeBarrier<PIPE_V>();
        Exp(sigF, sigF, dim);
        PipeBarrier<PIPE_V>();
        Adds(sigF, sigF, 1.0f, dim);
        PipeBarrier<PIPE_V>();
        Div(sigF, ones, sigF, dim);
        PipeBarrier<PIPE_V>();
        Mul(xF, xF, sigF, dim);
        PipeBarrier<PIPE_V>();
        Cast(outBf, xF, RoundMode::CAST_RINT, dim);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(outGm[static_cast<uint64_t>(row) * dim], outBf, dim);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
    }
}

void LaunchHcAivCn(void *residual, void *block_out, void *injection, void *weight,
                   void *combined, void *normalized, uint32_t rows, uint32_t dim,
                   uint32_t group_dim, uint32_t hc_count, uint32_t has_injection,
                   uint32_t weight_shared, float eps, uint32_t block_dim, void *stream)
{
    hc_aiv_cn_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(residual), reinterpret_cast<GM_ADDR>(block_out),
        reinterpret_cast<GM_ADDR>(injection), reinterpret_cast<GM_ADDR>(weight),
        reinterpret_cast<GM_ADDR>(combined), reinterpret_cast<GM_ADDR>(normalized),
        rows, dim, group_dim, hc_count, has_injection, weight_shared, eps);
}

void LaunchHcAivGm(void *x, void *gate, void *out, uint32_t rows, uint32_t dim,
                   uint32_t group_dim, uint32_t hc_count, uint32_t tile,
                   uint32_t block_dim, void *stream)
{
    hc_aiv_gm_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(gate),
        reinterpret_cast<GM_ADDR>(out), rows, dim, group_dim, hc_count, tile);
}

void LaunchHcAivSilu(void *x, void *out, uint32_t rows, uint32_t dim,
                     uint32_t hc_count, uint32_t block_dim, void *stream)
{
    hc_aiv_silu_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(x), reinterpret_cast<GM_ADDR>(out), rows, dim, hc_count);
}
