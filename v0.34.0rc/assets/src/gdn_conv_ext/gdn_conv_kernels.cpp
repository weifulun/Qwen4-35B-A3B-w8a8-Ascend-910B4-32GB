// Qwen4 GDN causal_conv1d_update AscendC kernel (AIV-only, arch22 / 910B4).
// Derived CANN semantics (gdnqsa 108 probes; Triton prototype bit-exact):
//   per request i: Ti = qsl[i+1]-qsl[i]; A_eff = clamp(acc[i],1,6); cidx = idx[i];
//   hist = state[cidx, A_eff-1 : A_eff+2]; window = hist ++ x[start:start+Ti]
//   out[t] = silu(bias + sum_{k=0..3} w[k]*window[t+k]) (fp32 -> bf16 rne)
//   state_new = concat(state[cidx, A_eff:A_eff+2], x[:Ti], state[cidx, 2+Ti:8])
//   cidx==0 or Ti<=0 -> skip (out/state untouched). Ti<=6 (max_query_len<=6).
// Parallel: task = (request, dim-chunk of blockD=128/256/512); each task loads
// hist(3)+x(Ti) rows of blockD, w(4)+bias, writes out(Ti) rows + state rows
// 0..1 (prefix copy) and 2..2+Ti-1 (x raw copy). Tail state rows unchanged.

#include "kernel_operator.h"
#include "gdn_conv_kernels.h"

using namespace AscendC;

namespace {

struct ConvArgs {
    GM_ADDR x;
    GM_ADDR state;
    GM_ADDR weight;
    GM_ADDR bias;
    GM_ADDR idx;
    GM_ADDR acc;
    GM_ADDR qsl;
    GM_ADDR out;
    uint32_t dim;
    uint32_t nreq;
    uint32_t maxq;
    uint64_t xS0;
    uint64_t outS0;
    uint64_t stS0;
    uint64_t stS1;
    uint64_t wS0;
    uint32_t silu;
    uint32_t blockD;
};

constexpr uint32_t kSL = 8;
constexpr uint32_t kW = 4;
constexpr uint32_t kMaxBD = 512;

class Q4GdnConvUpdate {
public:
    __aicore__ inline Q4GdnConvUpdate(const ConvArgs &a) : a_(a) {}

    __aicore__ inline void Init(TPipe *pipe)
    {
        pipe_ = pipe;
        x_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.x, (uint64_t)1 << 40);
        out_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.out, (uint64_t)1 << 40);
        state_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.state, (uint64_t)1 << 40);
        weight_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.weight, (uint64_t)1 << 40);
        bias_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.bias, (uint64_t)1 << 40);
        idx_.SetGlobalBuffer((__gm__ int32_t *)a_.idx, a_.nreq + 8);
        acc_.SetGlobalBuffer((__gm__ int32_t *)a_.acc, a_.nreq + 8);
        qsl_.SetGlobalBuffer((__gm__ int32_t *)a_.qsl, a_.nreq + 9);

        bd_ = a_.blockD;
        uint32_t off = 0;
        offWRaw_ = off;   off += kW * bd_ * sizeof(bfloat16_t);
        offBRaw_ = off;   off += bd_ * sizeof(bfloat16_t);
        offHRaw_ = off;   off += 3u * bd_ * sizeof(bfloat16_t);
        offXRaw_ = off;   off += 6u * bd_ * sizeof(bfloat16_t);
        offOutBf_ = off;  off += 6u * bd_ * sizeof(bfloat16_t);
        offWF_ = off;     off += kW * bd_ * sizeof(float);
        offBF_ = off;     off += bd_ * sizeof(float);
        offHF_ = off;     off += 3u * bd_ * sizeof(float);
        offXF_ = off;     off += 6u * bd_ * sizeof(float);
        offAccF_ = off;   off += 6u * bd_ * sizeof(float);
        offTmpF_ = off;   off += 6u * bd_ * sizeof(float);
        offNegF_ = off;   off += 6u * bd_ * sizeof(float);
        offSigF_ = off;   off += 6u * bd_ * sizeof(float);
        offOnesF_ = off;  off += bd_ * sizeof(float);
        ubBytes_ = off;
        pipe_->InitBuffer(ub_, ubBytes_);

        evData_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evAll_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evVOut_ = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evOutReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
    }

    __aicore__ inline void Process()
    {
        const uint32_t bdim = GetBlockNum();
        const uint32_t bid = GetBlockIdx();
        const uint32_t nchunks = a_.dim / bd_;
        const uint32_t total = a_.nreq * nchunks;

        auto wRaw = ub_.GetWithOffset<bfloat16_t>(kW * bd_, offWRaw_);
        auto bRaw = ub_.GetWithOffset<bfloat16_t>(bd_, offBRaw_);
        auto hRaw = ub_.GetWithOffset<bfloat16_t>(3u * bd_, offHRaw_);
        auto xRaw = ub_.GetWithOffset<bfloat16_t>(6u * bd_, offXRaw_);
        auto outBf = ub_.GetWithOffset<bfloat16_t>(6u * bd_, offOutBf_);
        auto wF = ub_.GetWithOffset<float>(kW * bd_, offWF_);
        auto biasF = ub_.GetWithOffset<float>(bd_, offBF_);
        auto hF = ub_.GetWithOffset<float>(3u * bd_, offHF_);
        auto xF = ub_.GetWithOffset<float>(6u * bd_, offXF_);
        auto accF = ub_.GetWithOffset<float>(6u * bd_, offAccF_);
        auto tmpF = ub_.GetWithOffset<float>(6u * bd_, offTmpF_);
        auto negF = ub_.GetWithOffset<float>(6u * bd_, offNegF_);
        auto sigF = ub_.GetWithOffset<float>(6u * bd_, offSigF_);
        auto onesF = ub_.GetWithOffset<float>(bd_, offOnesF_);

        Duplicate(onesF, 1.0f, bd_);
        PipeBarrier<PIPE_V>();

        bool pending = false;
        for (uint32_t task = bid; task < total; task += bdim) {
            if (pending) {
                WaitFlag<HardEvent::MTE3_MTE2>(evAll_);
                WaitFlag<HardEvent::MTE3_V>(evVOut_);
                pending = false;
            }
            const uint32_t i = task / nchunks;
            const uint32_t c = task - i * nchunks;
            const uint64_t d0 = static_cast<uint64_t>(c) * bd_;
            const int32_t cidx = idx_.GetValue(i);
            const int32_t accRaw = acc_.GetValue(i);
            const int32_t start = qsl_.GetValue(i);
            const int32_t end = qsl_.GetValue(i + 1);
            const int32_t Ti = end - start;
            if (cidx <= 0 || Ti <= 0 || Ti > 6) {
                continue;
            }
            int32_t Aeff = accRaw;
            if (Aeff < 1) Aeff = 1;
            if (Aeff > 6) Aeff = 6;
            const uint64_t histBase = static_cast<uint64_t>(cidx) * a_.stS0 +
                                      static_cast<uint64_t>(Aeff - 1) * a_.stS1 + d0;
            const uint64_t xBase = static_cast<uint64_t>(start) * a_.xS0 + d0;

            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            {
                DataCopyExtParams wp{kW, static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.wS0 - bd_) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(wRaw, weight_[d0], wp, pad);
                DataCopyExtParams bp{1, static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(bRaw, bias_[d0], bp, pad);
                DataCopyExtParams hp{3u, static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.stS1 - bd_) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(hRaw, state_[histBase], hp, pad);
                DataCopyExtParams xp{static_cast<uint16_t>(Ti),
                                     static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.xS0 - bd_) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(xRaw, x_[xBase], xp, pad);
                SetFlag<HardEvent::MTE2_V>(evData_);
                WaitFlag<HardEvent::MTE2_V>(evData_);
            }
            Cast(wF, wRaw, RoundMode::CAST_NONE, kW * bd_);
            Cast(biasF, bRaw, RoundMode::CAST_NONE, bd_);
            Cast(hF, hRaw, RoundMode::CAST_NONE, 3u * bd_);
            Cast(xF, xRaw, RoundMode::CAST_NONE, Ti * bd_);
            PipeBarrier<PIPE_V>();

            for (uint32_t k = 0; k < kW; ++k) {
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    const uint32_t j = t + k;
                    if (j < 3u) {
                        Mul(tmpF[t * bd_], wF[k * bd_], hF[j * bd_], bd_);
                    } else {
                        Mul(tmpF[t * bd_], wF[k * bd_], xF[(j - 3u) * bd_], bd_);
                    }
                }
                PipeBarrier<PIPE_V>();
                if (k == 0) {
                    for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                        Add(accF[t * bd_], biasF, tmpF[t * bd_], bd_);
                    }
                } else {
                    for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                        Add(accF[t * bd_], accF[t * bd_], tmpF[t * bd_], bd_);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            if (a_.silu) {
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    Muls(negF[t * bd_], accF[t * bd_], -1.0f, bd_);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    Exp(negF[t * bd_], negF[t * bd_], bd_);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    Adds(negF[t * bd_], negF[t * bd_], 1.0f, bd_);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    Div(sigF[t * bd_], onesF, negF[t * bd_], bd_);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                    Mul(accF[t * bd_], accF[t * bd_], sigF[t * bd_], bd_);
                }
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                Cast(outBf[t * bd_], accF[t * bd_], RoundMode::CAST_RINT, bd_);
            }
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evOutReady_);
            WaitFlag<HardEvent::V_MTE3>(evOutReady_);

            const uint64_t oBase = static_cast<uint64_t>(start) * a_.outS0 + d0;
            for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                DataCopyExtParams op{1, static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)), 0, 0, 0};
                DataCopyPad(out_[oBase + static_cast<uint64_t>(t) * a_.outS0], outBf[t * bd_], op);
            }
            const uint64_t stBase = static_cast<uint64_t>(cidx) * a_.stS0 + d0;
            DataCopyExtParams sp1{1, static_cast<uint32_t>(bd_ * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(state_[stBase + 0 * a_.stS1], hRaw[1u * bd_], sp1);
            DataCopyPad(state_[stBase + 1 * a_.stS1], hRaw[2u * bd_], sp1);
            for (uint32_t t = 0; t < static_cast<uint32_t>(Ti); ++t) {
                DataCopyPad(state_[stBase + static_cast<uint64_t>(2u + t) * a_.stS1],
                            xRaw[t * bd_], sp1);
            }
            SetFlag<HardEvent::MTE3_MTE2>(evAll_);
            SetFlag<HardEvent::MTE3_V>(evVOut_);
            pending = true;
        }
        if (pending) {
            WaitFlag<HardEvent::MTE3_MTE2>(evAll_);
            WaitFlag<HardEvent::MTE3_V>(evVOut_);
        }
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evData_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evAll_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evVOut_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evOutReady_);
    }

private:
    ConvArgs a_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<bfloat16_t> x_, state_, weight_, bias_, out_;
    GlobalTensor<int32_t> idx_, acc_, qsl_;
    TEventID evData_, evAll_, evVOut_, evOutReady_;
    uint32_t bd_ = 0;
    uint32_t ubBytes_ = 0;
    uint32_t offWRaw_ = 0, offBRaw_ = 0, offHRaw_ = 0, offXRaw_ = 0, offOutBf_ = 0;
    uint32_t offWF_ = 0, offBF_ = 0, offHF_ = 0, offXF_ = 0, offAccF_ = 0;
    uint32_t offTmpF_ = 0, offNegF_ = 0, offSigF_ = 0, offOnesF_ = 0;
};

} // namespace

extern "C" __global__ __aicore__ void q4_gdn_conv_update_kernel(
    GM_ADDR x, GM_ADDR state, GM_ADDR weight, GM_ADDR bias,
    GM_ADDR idx, GM_ADDR acc, GM_ADDR qsl, GM_ADDR out,
    uint32_t dim, uint32_t nreq, uint32_t maxq,
    uint64_t xS0, uint64_t outS0, uint64_t stS0, uint64_t stS1, uint64_t wS0,
    uint32_t silu, uint32_t blockD)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ConvArgs a{x, state, weight, bias, idx, acc, qsl, out,
               dim, nreq, maxq, xS0, outS0, stS0, stS1, wS0, silu, blockD};
    TPipe pipe;
    Q4GdnConvUpdate op(a);
    op.Init(&pipe);
    op.Process();
}

void LaunchQ4GdnConvUpdate(void *x, void *state, void *weight, void *bias,
                           void *idx, void *acc, void *qsl, void *out,
                           uint32_t dim, uint32_t nreq, uint32_t maxq,
                           uint64_t xS0, uint64_t outS0, uint64_t stS0,
                           uint64_t stS1, uint64_t wS0, uint32_t silu,
                           uint32_t blockD, uint32_t blockDim, void *stream)
{
    q4_gdn_conv_update_kernel<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)x, (GM_ADDR)state, (GM_ADDR)weight, (GM_ADDR)bias,
        (GM_ADDR)idx, (GM_ADDR)acc, (GM_ADDR)qsl, (GM_ADDR)out,
        dim, nreq, maxq, xS0, outS0, stS0, stS1, wS0, silu, blockD);
}
