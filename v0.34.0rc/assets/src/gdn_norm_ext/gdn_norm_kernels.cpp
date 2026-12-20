// Qwen4 gated RMSNorm AscendC kernel (arch22 / 910B4).
// Matches vllm_ascend Triton `_layer_norm_fwd_1pass_kernel_npu` math for
// RMSNormGated(head_v_dim=128, group_size=None, norm_before_gate=True,
// bias=None, is_rms_norm=True, activation=silu|sigmoid):
//   var  = sum(x*x, fp32) / 128
//   rstd = 1 / sqrt(var + eps)
//   y    = (x * rstd) * w * gate(z);  gate(z) = z*sigmoid(z) (silu) or sigmoid(z)
// x: bf16 [T,H,D] contiguous; z: bf16 [T,H,D] (token stride zStride0, inner H*D
// contiguous); weight: bf16 [D]; out: bf16 [T,H*D] contiguous.
// Each task handles `tokensPerTask` tokens (rows = tokensPerTask * H <= 8),
// vectorized as `rows` rows of 128 fp32 (Fold+WholeReduceSum stats, Brcb rstd).

#include "kernel_operator.h"
#include "gdn_norm_kernels.h"

using namespace AscendC;

namespace {

constexpr uint32_t kD = 128;
constexpr uint32_t kVecF = 64;
constexpr uint32_t kRowBlocks = 16;   // 32B blocks per 128-fp32 row
constexpr uint32_t kMaxRows = 8;

struct NormArgs {
    GM_ADDR x;
    GM_ADDR z;
    GM_ADDR w;
    GM_ADDR out;
    uint32_t T;
    uint32_t H;
    uint64_t zStride0;
    float eps;
    uint32_t silu;
    uint32_t tokensPerTask;
};

class Q4GdnGatedNorm {
public:
    __aicore__ inline Q4GdnGatedNorm(const NormArgs &a) : a_(a) {}

    __aicore__ inline void Init(TPipe *pipe)
    {
        pipe_ = pipe;
        x_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.x, (uint64_t)a_.T * a_.H * kD);
        z_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.z, (uint64_t)a_.T * a_.zStride0);
        out_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.out, (uint64_t)a_.T * a_.H * kD);
        w_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.w, kD);

        rows_ = a_.tokensPerTask * a_.H;
        uint32_t off = 0;
        offXRaw_ = off;  off += rows_ * kD * sizeof(bfloat16_t);
        offZRaw_ = off;  off += rows_ * kD * sizeof(bfloat16_t);
        offOutBf_ = off; off += rows_ * kD * sizeof(bfloat16_t);
        offF_[0] = off;  off += rows_ * kD * sizeof(float);   // xF
        offF_[1] = off;  off += rows_ * kD * sizeof(float);   // zF
        offF_[2] = off;  off += rows_ * kD * sizeof(float);   // prod
        offF_[3] = off;  off += rows_ * kD * sizeof(float);   // neg
        offF_[4] = off;  off += rows_ * kD * sizeof(float);   // sig
        offF_[5] = off;  off += rows_ * kD * sizeof(float);   // gate
        offF_[6] = off;  off += rows_ * kD * sizeof(float);   // onesBig
        offWraw_ = off;  off += kD * sizeof(bfloat16_t);
        offWf_ = off;    off += kD * sizeof(float);
        offSub_ = off;   off += 6 * 64 * sizeof(float);       // sum/rs/rstd/ones8/bcast (+pad)
        ubBytes_ = off;
        pipe_->InitBuffer(ub_, ubBytes_);

        evData_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evRaw_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evOutReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evOut_ = pipe_->AllocEventID<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Process()
    {
        const uint32_t blocks = GetBlockNum();
        const uint32_t block = GetBlockIdx();
        auto wRaw = ub_.GetWithOffset<bfloat16_t>(kD, offWraw_);
        auto wF = ub_.GetWithOffset<float>(kD, offWf_);
        auto ones8 = ub_.GetWithOffset<float>(64, offSub_ + 3 * 64 * sizeof(float));
        auto onesBig = ub_.GetWithOffset<float>(rows_ * kD, offF_[6]);
        auto xRaw = ub_.GetWithOffset<bfloat16_t>(rows_ * kD, offXRaw_);
        auto zRaw = ub_.GetWithOffset<bfloat16_t>(rows_ * kD, offZRaw_);
        auto xF = ub_.GetWithOffset<float>(rows_ * kD, offF_[0]);
        auto zF = ub_.GetWithOffset<float>(rows_ * kD, offF_[1]);
        auto prod = ub_.GetWithOffset<float>(rows_ * kD, offF_[2]);
        auto neg = ub_.GetWithOffset<float>(rows_ * kD, offF_[3]);
        auto sig = ub_.GetWithOffset<float>(rows_ * kD, offF_[4]);
        auto gate = ub_.GetWithOffset<float>(rows_ * kD, offF_[5]);
        auto sum = ub_.GetWithOffset<float>(64, offSub_);
        auto rs = ub_.GetWithOffset<float>(64, offSub_ + 64 * sizeof(float));
        auto rstd = ub_.GetWithOffset<float>(64, offSub_ + 2 * 64 * sizeof(float));
        auto bcast = ub_.GetWithOffset<float>(64, offSub_ + 4 * 64 * sizeof(float));
        auto outBf = ub_.GetWithOffset<bfloat16_t>(rows_ * kD, offOutBf_);

        // weight once per block
        {
            DataCopyExtParams wp{1, static_cast<uint32_t>(kD * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            DataCopyPad(wRaw, w_, wp, pad);
            SetFlag<HardEvent::MTE2_V>(evData_);
            WaitFlag<HardEvent::MTE2_V>(evData_);
            Cast(wF, wRaw, RoundMode::CAST_NONE, kD);
            PipeBarrier<PIPE_V>();
        }
        Duplicate(ones8, 1.0f, 8);
        Duplicate(onesBig, 1.0f, rows_ * kD);
        PipeBarrier<PIPE_V>();

        const uint32_t tpT = a_.tokensPerTask;
        const uint32_t totalTasks = (a_.T + tpT - 1) / tpT;
        bool rawPending = false;
        bool outPending = false;
        for (uint32_t task = block; task < totalTasks; task += blocks) {
            const uint32_t t0 = task * tpT;
            const uint32_t nt = (a_.T - t0 < tpT) ? (a_.T - t0) : tpT;
            const uint32_t nrows = nt * a_.H;

            if (rawPending) {
                WaitFlag<HardEvent::V_MTE2>(evRaw_);
                rawPending = false;
            }
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            {
                DataCopyExtParams xp{1, static_cast<uint32_t>(nrows * kD * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(xRaw, x_[static_cast<uint64_t>(t0) * a_.H * kD], xp, pad);
                DataCopyExtParams zp{static_cast<uint16_t>(nt),
                                     static_cast<uint32_t>(a_.H * kD * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.zStride0 - a_.H * kD) * sizeof(bfloat16_t)),
                                     0, 0};
                DataCopyPad(zRaw, z_[static_cast<uint64_t>(t0) * a_.zStride0], zp, pad);
                SetFlag<HardEvent::MTE2_V>(evData_);
                WaitFlag<HardEvent::MTE2_V>(evData_);
            }
            Cast(xF, xRaw, RoundMode::CAST_NONE, nrows * kD);
            Cast(zF, zRaw, RoundMode::CAST_NONE, nrows * kD);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evRaw_);
            rawPending = true;

            // stats (x*x fold+reduce) || gate sigmoid chain interleaved
            Mul(prod, xF, xF, nrows * kD);
            Muls(neg, zF, -1.0f, nrows * kD);
            PipeBarrier<PIPE_V>();
            Add(prod[kVecF], prod, prod[kVecF], kVecF, nrows, {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
            Exp(neg, neg, nrows * kD);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(sum, prod[kVecF], kVecF, nrows, 1, 1, kRowBlocks);
            Adds(neg, neg, 1.0f, nrows * kD);
            PipeBarrier<PIPE_V>();
            Muls(sum, sum, 1.0f / 128.0f, 8);
            Div(sig, onesBig, neg, nrows * kD);
            PipeBarrier<PIPE_V>();
            Adds(sum, sum, a_.eps, 8);
            if (a_.silu) {
                Mul(gate, zF, sig, nrows * kD);
            }
            PipeBarrier<PIPE_V>();
            Sqrt(rs, sum, 8);
            PipeBarrier<PIPE_V>();
            Div(rstd, ones8, rs, 8);
            PipeBarrier<PIPE_V>();
            Brcb(bcast, rstd, static_cast<uint8_t>(1), {1, 8});
            PipeBarrier<PIPE_V>();
            for (uint32_t half = 0; half < kD; half += kVecF) {
                Mul(xF[half], xF[half], bcast, kVecF, nrows, {1, 1, 0, kRowBlocks, kRowBlocks, 1});
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t half = 0; half < kD; half += kVecF) {
                Mul(xF[half], xF[half], wF[half], kVecF, nrows, {1, 1, 1, kRowBlocks, kRowBlocks, 0});
            }
            PipeBarrier<PIPE_V>();
            if (a_.silu) {
                Mul(xF, xF, gate, nrows * kD);
            } else {
                Mul(xF, xF, sig, nrows * kD);
            }
            PipeBarrier<PIPE_V>();

            if (outPending) {
                WaitFlag<HardEvent::MTE3_V>(evOut_);
                outPending = false;
            }
            Cast(outBf, xF, RoundMode::CAST_RINT, nrows * kD);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evOutReady_);
            WaitFlag<HardEvent::V_MTE3>(evOutReady_);
            DataCopyExtParams op{1, static_cast<uint32_t>(nrows * kD * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(out_[static_cast<uint64_t>(t0) * a_.H * kD], outBf, op);
            SetFlag<HardEvent::MTE3_V>(evOut_);
            outPending = true;
        }
        if (rawPending) {
            WaitFlag<HardEvent::V_MTE2>(evRaw_);
        }
        if (outPending) {
            WaitFlag<HardEvent::MTE3_V>(evOut_);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evData_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evRaw_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evOutReady_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evOut_);
    }

private:
    NormArgs a_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<bfloat16_t> x_, z_, w_, out_;
    TEventID evData_, evRaw_, evOutReady_, evOut_;
    uint32_t rows_ = 0;
    uint32_t ubBytes_ = 0;
    uint32_t offXRaw_ = 0, offZRaw_ = 0, offOutBf_ = 0;
    uint32_t offF_[7] = {0, 0, 0, 0, 0, 0, 0};
    uint32_t offWraw_ = 0, offWf_ = 0, offSub_ = 0;
};

} // namespace

extern "C" __global__ __aicore__ void q4_gdn_gated_norm_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR out,
    uint32_t T, uint32_t H, uint64_t zStride0, float eps,
    uint32_t silu, uint32_t tokensPerTask)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    NormArgs a{x, z, weight, out, T, H, zStride0, eps, silu, tokensPerTask};
    TPipe pipe;
    Q4GdnGatedNorm op(a);
    op.Init(&pipe);
    op.Process();
}

void LaunchQ4GdnGatedNorm(void *x, void *z, void *weight, void *out,
                          uint32_t T, uint32_t H, uint64_t zStride0,
                          float eps, uint32_t silu, uint32_t tokensPerTask,
                          uint32_t blockDim, void *stream)
{
    q4_gdn_gated_norm_kernel<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)z, (GM_ADDR)weight, (GM_ADDR)out,
        T, H, zStride0, eps, silu, tokensPerTask);
}
