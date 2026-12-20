// cannop-hc AIV probes: MTE2 stream bandwidth, SyncAll<true> cost, vector op throughput.
#include "kernel_operator.h"
#include "probe_kernels.h"

using namespace AscendC;

// 1) Pure MTE2 stream bandwidth: each core reads its slice of src (bf16 elems).
extern "C" __global__ __aicore__ void probe_stream_kernel(
    GM_ADDR src_gm, GM_ADDR out_gm, uint32_t total_elems, uint32_t chunk_elems)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, chunk_elems * sizeof(bfloat16_t));
    LocalTensor<bfloat16_t> ub = buf.Get<bfloat16_t>();
    GlobalTensor<bfloat16_t> sg;
    sg.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(src_gm));
    GlobalTensor<bfloat16_t> og;
    og.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(out_gm));

    const uint32_t bid = GetBlockIdx();
    const uint32_t bnum = GetBlockNum();
    uint32_t per = total_elems / bnum;
    per = (per / 256U) * 256U; // 256 bf16 = 512B align
    const uint32_t start = bid * per;
    for (uint32_t off = 0; off < per; off += chunk_elems) {
        uint32_t cnt = (per - off >= chunk_elems) ? chunk_elems : (per - off);
        DataCopy(ub, sg[start + off], cnt);
    }
    PipeBarrier<PIPE_ALL>();
    if (bid == 0) {
        DataCopyExtParams cp{1, 32U, 0, 0, 0};
        DataCopyPad(og, ub, cp);
    }
    PipeBarrier<PIPE_ALL>();
}

// 2) SyncAll<true> (AIV-only hardware barrier) cost.
extern "C" __global__ __aicore__ void probe_sync_kernel(GM_ADDR out_gm, uint32_t nsync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    for (uint32_t i = 0; i < nsync; ++i) {
        SyncAll<true>();
    }
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<float> og;
    og.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 32);
    LocalTensor<float> ub = buf.Get<float>();
    Duplicate(ub, 1.0f, 8);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopyExtParams cp{1, 32U, 0, 0, 0};
    DataCopyPad(og, ub, cp);
    PipeBarrier<PIPE_ALL>();
}

// 3) Vector op throughput on one core. ops:
//   0 MulAddDst<float,float> (+PipeBarrier)   1 Cast bf16->fp32
//   2 MulAddDst<float,half>                   3 Mul+Add separate
//   4 Cast bf16->half                         5 MulAddDst<float,float> no barrier
//   6 ReduceSum<float> over n
extern "C" __global__ __aicore__ void probe_vec_kernel(
    GM_ADDR in_gm, GM_ADDR out_gm, uint32_t n, uint32_t reps, uint32_t op)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, aBuf, bBuf, dBuf, hBuf, tmpBuf;
    pipe.InitBuffer(inBuf, n * sizeof(bfloat16_t));
    pipe.InitBuffer(aBuf, n * sizeof(float));
    pipe.InitBuffer(bBuf, n * sizeof(float));
    pipe.InitBuffer(dBuf, n * sizeof(float));
    pipe.InitBuffer(hBuf, n * sizeof(half));
    pipe.InitBuffer(tmpBuf, n * sizeof(float));
    LocalTensor<bfloat16_t> inBf = inBuf.Get<bfloat16_t>();
    LocalTensor<float> a = aBuf.Get<float>();
    LocalTensor<float> b = bBuf.Get<float>();
    LocalTensor<float> d = dBuf.Get<float>();
    LocalTensor<half> h = hBuf.Get<half>();
    LocalTensor<float> tmp = tmpBuf.Get<float>();
    GlobalTensor<bfloat16_t> inG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(in_gm));
    GlobalTensor<float> outG;
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_gm));

    DataCopy(inBf, inG, n);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (op == 0) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        Duplicate(b, 1.0f, n);
        Duplicate(d, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            MulAddDst(d, a, b, n);
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 1) {
        for (uint32_t i = 0; i < reps; ++i) {
            Cast(d, inBf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 2) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        Cast(h, a, RoundMode::CAST_NONE, n); // fp32 -> half (supported combo)
        Duplicate(d, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            MulAddDst(d, h, h, n);
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 3) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        Duplicate(b, 1.0f, n);
        Duplicate(d, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            Mul(tmp, a, b, n);
            PipeBarrier<PIPE_V>();
            Add(d, d, tmp, n);
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 4) {
        for (uint32_t i = 0; i < reps; ++i) {
            Cast(a, inBf, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Cast(h, a, RoundMode::CAST_NONE, n); // fp32 -> half
            PipeBarrier<PIPE_V>();
        }
        Cast(d, h, RoundMode::CAST_NONE, n); // half -> fp32
        PipeBarrier<PIPE_V>();
    } else if (op == 5) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        Duplicate(b, 1.0f, n);
        Duplicate(d, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            MulAddDst(d, a, b, n);
        }
        PipeBarrier<PIPE_V>();
    } else if (op == 6) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            ReduceSum<float, true>(d, a, tmp, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 7) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        Duplicate(d, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            Axpy(d, a, 1.5f, n);
            PipeBarrier<PIPE_V>();
        }
    } else if (op == 8) {
        Cast(a, inBf, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < reps; ++i) {
            Muls(d, a, 1.5f, n);
            PipeBarrier<PIPE_V>();
        }
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(outG, d, n);
    PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void probe_empty_aiv_kernel(uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)n;
}

void LaunchProbeEmptyAiv(uint32_t block_dim, void *stream)
{
    probe_empty_aiv_kernel<<<block_dim, nullptr, stream>>>(0);
}

void LaunchProbeStream(void *src, void *out, uint32_t total_elems, uint32_t chunk_elems,
                       uint32_t block_dim, void *stream)
{
    probe_stream_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(src), reinterpret_cast<GM_ADDR>(out), total_elems, chunk_elems);
}

void LaunchProbeSync(void *out, uint32_t nsync, uint32_t block_dim, void *stream)
{
    probe_sync_kernel<<<block_dim, nullptr, stream>>>(reinterpret_cast<GM_ADDR>(out), nsync);
}

void LaunchProbeVec(void *in_bf, void *out_f, uint32_t n, uint32_t reps, uint32_t op,
                    uint32_t block_dim, void *stream)
{
    probe_vec_kernel<<<block_dim, nullptr, stream>>>(
        reinterpret_cast<GM_ADDR>(in_bf), reinterpret_cast<GM_ADDR>(out_f), n, reps, op);
}
