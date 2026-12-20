// Qwen4-specialized GDN recurrent decode kernel (arch22 / Ascend 910B4).
//
// v2: row-chunked copy of the fla_npu RecurrentGatedDeltaRule arch22 reference
// kernel arithmetic (bit-exact), re-structured for latency:
//   * tasks = (batch, value_head, row_chunk) over the Dv=128 state rows
//     (rows are independent; baseline uses blockDim=min(B*Nv,40) -> 4 blocks
//      for single-stream decode),
//   * prep (q/k l2norm + gate softplus/decay + beta sigmoid) interleaves the
//     independent beta/gate/norm chains behind shared PipeBarrier stages and
//     shares the Newton iterations for q and k (16 lanes: q[0..7], k[8..15]),
//   * metadata (beta/gate window + state indices) moved by MTE2 instead of
//     per-token scalar GM loads,
//   * per token: full-R Muls/Sub/Brcb/Cast plus row-subtile DotRows (RS<=64),
//     one bf16 state snapshot + one MTE3 store per token,
//   * fused q/k l2norm + gate + beta math required by the vllm-ascend fused
//     decode path (use_qk_l2norm/use_gate/use_beta_sigmoid all True, no gk,
//     allow_neg_eigval False).

#include "kernel_operator.h"
#include "gdn_recurr_kernels.h"

using namespace AscendC;

namespace {

constexpr uint32_t kHD = 128;            // head dim (Dk == Dv == 128)
constexpr uint32_t kWin = 8;             // tokens per loaded window
constexpr uint32_t kVecF = 64;           // fp32 elements per 256B vector repeat
constexpr uint32_t kRowBlocks = 16;      // 32B blocks per fp32 row of 128 elems
constexpr uint32_t kSubMax = 64;         // max inner row-tile for DotRows
constexpr uint32_t kMaxLanes = 128;      // metadata lanes (count * 16 padded, strided meta)
constexpr uint32_t kMetaRaw = 128;       // raw bf16 scratch (>= kMaxLanes)
constexpr uint32_t kNormProdOff = 1024;  // float offset of k norm product inside prodF
constexpr float kEps = 1.0e-6f;

struct GdnRecurrArgs {
    GM_ADDR query;
    GM_ADDR key;
    GM_ADDR value;
    GM_ADDR state;
    GM_ADDR beta;
    GM_ADDR gate;
    GM_ADDR lengths;
    GM_ADDR indices;
    GM_ADDR accepted;
    GM_ADDR aLog;
    GM_ADDR dtBias;
    GM_ADDR out;
    uint64_t qStride0;
    uint64_t kStride0;
    uint64_t vStride0;
    uint64_t oStride0;
    uint64_t st0;
    uint64_t st1;
    uint64_t st2;
    uint64_t betaStride0;
    uint64_t gateStride0;
    uint64_t totalTokens;
    uint64_t valueHeads;
    uint64_t keyHeads;
    uint64_t batchSize;
    uint64_t stateSlots;
    uint32_t rowChunks;
    uint32_t rowsPerChunk;
    uint32_t hasAccepted;
    float scale;
};

class Q4GdnRecurr {
public:
    __aicore__ inline Q4GdnRecurr(const GdnRecurrArgs &a) : a_(a) {}

    __aicore__ inline void Init(TPipe *pipe)
    {
        pipe_ = pipe;
        q_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.query, a_.totalTokens * a_.qStride0 + kHD);
        k_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.key, a_.totalTokens * a_.kStride0 + kHD);
        v_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.value, a_.totalTokens * a_.vStride0 + kHD);
        out_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.out, a_.totalTokens * a_.oStride0 + kHD);
        state_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.state, a_.stateSlots * a_.st0 + a_.st1);
        beta_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.beta, a_.totalTokens * a_.betaStride0 + a_.valueHeads);
        gate_.SetGlobalBuffer((__gm__ bfloat16_t *)a_.gate, a_.totalTokens * a_.gateStride0 + a_.valueHeads);
        lengths_.SetGlobalBuffer((__gm__ int32_t *)a_.lengths, a_.batchSize + 1);
        indices_.SetGlobalBuffer((__gm__ int32_t *)a_.indices, a_.totalTokens);
        accepted_.SetGlobalBuffer((__gm__ int32_t *)a_.accepted, a_.batchSize);
        aLog_.SetGlobalBuffer((__gm__ float *)a_.aLog, a_.valueHeads);
        bias_.SetGlobalBuffer((__gm__ float *)a_.dtBias, a_.valueHeads);

        const uint32_t R = a_.rowsPerChunk;
        const uint32_t RS = (R <= kSubMax) ? R : 32U;
        rows_ = R;
        subRows_ = RS;
        numSub_ = R / RS;
        numSnapBanks_ = 2;
        pipelined_ = (R <= 32);

        uint32_t off = 0;
        offStateF_ = off;    off += R * kHD * sizeof(float);
        if (pipelined_) { offStateF1_ = off; off += R * kHD * sizeof(float); }
        offProdF_ = off;     off += RS * kHD * sizeof(float);
        if (pipelined_) { offProdF1_ = off; off += RS * kHD * sizeof(float); }
        offSnapBf_[0] = off; off += R * kHD * sizeof(bfloat16_t);   // bank 0 (also state load raw)
        offSnapBf_[1] = off; off += R * kHD * sizeof(bfloat16_t);   // bank 1
        offQRaw_ = off;      off += kWin * kHD * sizeof(bfloat16_t);
        offKRaw_ = off;      off += kWin * kHD * sizeof(bfloat16_t);
        offVRaw_ = off;      off += kWin * R * sizeof(bfloat16_t);
        offOutBf_ = off;     off += kWin * R * sizeof(bfloat16_t);
        offQF_ = off;        off += kWin * kHD * sizeof(float);
        offKF_ = off;        off += kWin * kHD * sizeof(float);
        offVF_ = off;        off += kWin * R * sizeof(float);
        offBcast_ = off;     off += R * 8 * sizeof(float);          // >= 64 floats
        offBetaRaw_ = off;   off += kMetaRaw * sizeof(bfloat16_t);
        offGateRaw_ = off;   off += kMetaRaw * sizeof(bfloat16_t);
        offBetaF_ = off;     off += kMaxLanes * sizeof(float);
        offGateF_ = off;     off += kMaxLanes * sizeof(float);
        offBT0_ = off;       off += kMaxLanes * sizeof(float);
        offBT1_ = off;       off += kMaxLanes * sizeof(float);
        offGT0_ = off;       off += kMaxLanes * sizeof(float);
        offGT1_ = off;       off += kMaxLanes * sizeof(float);
        offGT2_ = off;       off += kMaxLanes * sizeof(float);
        offLnT_ = off;       off += kMaxLanes * sizeof(float);
        offAlT_ = off;       off += kMaxLanes * sizeof(float);
        offSum_ = off;       off += kMaxLanes * sizeof(float);
        offInv_ = off;       off += kMaxLanes * sizeof(float);
        offCorr_ = off;      off += kMaxLanes * sizeof(float);
        offDelta_ = off;     off += kHD * sizeof(float);
        offOutF_ = off;      off += kHD * sizeof(float);
        offIdx_ = off;       off += kWin * sizeof(int32_t);
        ubBytes_ = off;
        pipe_->InitBuffer(ub_, ubBytes_);

        evDataReady_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evMetaReady_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evRawFree_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evV_S_ = pipe_->AllocEventID<HardEvent::V_S>();
        evSnapReady_[0] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evSnapReady_[1] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evSnapFree_[0] = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evSnapFree_[1] = pipe_->AllocEventID<HardEvent::MTE3_V>();
        evSnapGmFree_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evOutReady_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evOutFree_ = pipe_->AllocEventID<HardEvent::MTE3_V>();
    }

    __aicore__ inline void Process()
    {
        const uint64_t blocks = GetBlockNum();
        const uint64_t block = GetBlockIdx();
        const uint64_t perHead = a_.valueHeads * a_.rowChunks;
        const uint64_t totalTasks = a_.batchSize * perHead;
        const uint64_t quotient = totalTasks / blocks;
        const uint64_t remainder = totalTasks % blocks;
        const uint64_t begin = block * quotient + (block < remainder ? block : remainder);
        const uint64_t end = begin + quotient + (block < remainder ? 1 : 0);
        for (uint64_t task = begin; task < end; ++task) {
            const uint64_t batch = task / perHead;
            const uint64_t rem = task % perHead;
            const uint64_t head = rem / a_.rowChunks;
            const uint32_t chunk = static_cast<uint32_t>(rem % a_.rowChunks);
            const int32_t length = lengths_.GetValue(static_cast<uint32_t>(batch + 1));
            if (length <= 0) {
                continue;
            }
            uint64_t start = static_cast<uint64_t>(lengths_.GetValue(0));
            for (uint64_t b = 0; b < batch; ++b) {
                start += static_cast<uint64_t>(lengths_.GetValue(static_cast<uint32_t>(b + 1)));
            }
            RunTask(batch, head, chunk, start, static_cast<uint32_t>(length));
        }
        ReleaseEvents();
    }

private:
    __aicore__ inline void DotRows(LocalTensor<float> dst, LocalTensor<float> matrix,
                                   LocalTensor<float> vec, LocalTensor<float> prod, uint32_t rows)
    {
        for (uint32_t half = 0; half < kHD; half += kVecF) {
            Mul(prod[half], matrix[half], vec[half], kVecF, rows,
                {1, 1, 1, kRowBlocks, kRowBlocks, 0});
        }
        PipeBarrier<PIPE_V>();
        Add(prod[kVecF], prod, prod[kVecF], kVecF, rows,
            {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dst, prod[kVecF], kVecF, rows, 1, 1, kRowBlocks);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void RunTask(uint64_t batch, uint64_t head, uint32_t chunk,
                                   uint64_t start, uint32_t length)
    {
        const uint64_t keyHead = head / (a_.valueHeads / a_.keyHeads);
        const uint32_t r0 = chunk * rows_;
        const uint32_t R = rows_;
        const uint32_t RS = subRows_;
        const uint32_t numSub = numSub_;
        const uint32_t nv = static_cast<uint32_t>(a_.valueHeads);
        // beta/gate rows may be strided (C17 merged-proj slices: row stride 1544/1552).
        // Packed layout [t*nv+h] when contiguous; else pad each token row to 16 lanes
        // (32B-aligned DataCopyPad per token) -> [t*16+h].
        const bool metaPacked = (a_.betaStride0 == a_.valueHeads) && (a_.gateStride0 == a_.valueHeads);
        const uint32_t metaRowLanes = metaPacked ? nv : 16u;

        const int32_t accepted = a_.hasAccepted ? accepted_.GetValue(static_cast<uint32_t>(batch)) : 1;
        const int32_t initRaw = indices_.GetValue(
            static_cast<uint32_t>(start + static_cast<uint64_t>(accepted - 1)));
        const uint64_t baseSlot = static_cast<uint64_t>(initRaw);
        const float aLog = aLog_.GetValue(static_cast<uint32_t>(head));
        const float bias = bias_.GetValue(static_cast<uint32_t>(head));

        // ---- initial state rows (bf16 raw -> snap bank 0 staging; fp32 Cast runs in
        //      prep stage 0 of window 0; MTE2 ordering via the q/k/v dataReady flag) ----
        {
            SetFlag<HardEvent::MTE3_MTE2>(evSnapGmFree_);
            WaitFlag<HardEvent::MTE3_MTE2>(evSnapGmFree_);
            const uint64_t stateOff = baseSlot * a_.st0 + head * a_.st1 +
                static_cast<uint64_t>(r0) * a_.st2;
            DataCopyExtParams sp{static_cast<uint16_t>(R),
                                 static_cast<uint32_t>(kHD * sizeof(bfloat16_t)),
                                 static_cast<uint32_t>((a_.st2 - kHD) * sizeof(bfloat16_t)), 0, 0};
            DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
            auto raw = ub_.GetWithOffset<bfloat16_t>(R * kHD, offSnapBf_[0]);
            DataCopyPad(raw, state_[stateOff], sp, pad);
        }

        auto qF = ub_.GetWithOffset<float>(kWin * kHD, offQF_);
        auto kF = ub_.GetWithOffset<float>(kWin * kHD, offKF_);
        auto vF = ub_.GetWithOffset<float>(kWin * R, offVF_);
        auto betaF = ub_.GetWithOffset<float>(kMaxLanes, offBetaF_);
        auto gateF = ub_.GetWithOffset<float>(kMaxLanes, offGateF_);
        auto bT0 = ub_.GetWithOffset<float>(kMaxLanes, offBT0_);
        auto bT1 = ub_.GetWithOffset<float>(kMaxLanes, offBT1_);
        auto gT0 = ub_.GetWithOffset<float>(kMaxLanes, offGT0_);
        auto gT1 = ub_.GetWithOffset<float>(kMaxLanes, offGT1_);
        auto gT2 = ub_.GetWithOffset<float>(kMaxLanes, offGT2_);
        auto lnT = ub_.GetWithOffset<float>(kMaxLanes, offLnT_);
        auto alT = ub_.GetWithOffset<float>(kMaxLanes, offAlT_);
        auto sumF = ub_.GetWithOffset<float>(kMaxLanes, offSum_);
        auto invF = ub_.GetWithOffset<float>(kMaxLanes, offInv_);
        auto corrF = ub_.GetWithOffset<float>(kMaxLanes, offCorr_);
        auto deltaF = ub_.GetWithOffset<float>(kHD, offDelta_);
        auto outF = ub_.GetWithOffset<float>(kHD, offOutF_);
        auto bcast = ub_.GetWithOffset<float>(R * 8, offBcast_);
        auto idxUb = ub_.GetWithOffset<int32_t>(kWin, offIdx_);
        auto prodQ = ub_.GetWithOffset<float>(kNormProdOff, offProdF_);
        auto prodK = ub_.GetWithOffset<float>(kNormProdOff, offProdF_ + kNormProdOff * sizeof(float));
        auto prodF = ub_.GetWithOffset<float>(RS * kHD, offProdF_);

        for (uint32_t pos = 0; pos < length; pos += kWin) {
            const uint32_t count = (length - pos < kWin) ? (length - pos) : kWin;
            const uint64_t tokenBase = start + pos;
            const uint32_t laneCount = ((count * metaRowLanes + 7u) / 8u) * 8u;

            if (rawPending_) {
                WaitFlag<HardEvent::V_MTE2>(evRawFree_);
                rawPending_ = false;
            }
            if (outPending_) {
                WaitFlag<HardEvent::MTE3_V>(evOutFree_);
                outPending_ = false;
            }

            auto braw = ub_.GetWithOffset<bfloat16_t>(kMetaRaw, offBetaRaw_);
            auto graw = ub_.GetWithOffset<bfloat16_t>(kMetaRaw, offGateRaw_);
            auto qraw = ub_.GetWithOffset<bfloat16_t>(kWin * kHD, offQRaw_);
            auto kraw = ub_.GetWithOffset<bfloat16_t>(kWin * kHD, offKRaw_);
            auto vraw = ub_.GetWithOffset<bfloat16_t>(kWin * R, offVRaw_);

            // ---- metadata MTE2 ----
            {
                DataCopyExtParams ip{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
                DataCopyPadExtParams<int32_t> ipad{false, 0, 0, 0};
                DataCopyPad(idxUb, indices_[tokenBase], ip, ipad);
                DataCopyPadExtParams<bfloat16_t> mpad{false, 0, 0, 0};
                if (metaPacked) {
                    const uint32_t metaBytes = static_cast<uint32_t>(count * nv * sizeof(bfloat16_t));
                    DataCopyExtParams mp{1, metaBytes, 0, 0, 0};
                    DataCopyPad(braw, beta_[tokenBase * a_.betaStride0], mp, mpad);
                    DataCopyPad(graw, gate_[tokenBase * a_.gateStride0], mp, mpad);
                } else {
                    DataCopyExtParams rp{1, static_cast<uint32_t>(nv * sizeof(bfloat16_t)), 0, 0, 0};
                    for (uint32_t t = 0; t < count; ++t) {
                        DataCopyPad(braw[t * 16u], beta_[(tokenBase + t) * a_.betaStride0], rp, mpad);
                        DataCopyPad(graw[t * 16u], gate_[(tokenBase + t) * a_.gateStride0], rp, mpad);
                    }
                }
                SetFlag<HardEvent::MTE2_S>(evMetaReady_);
            }
            // ---- q/k/v MTE2 ----
            {
                DataCopyPadExtParams<bfloat16_t> pad{false, 0, 0, 0};
                DataCopyExtParams qp{static_cast<uint16_t>(count),
                                     static_cast<uint32_t>(kHD * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.qStride0 - kHD) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(qraw, q_[(tokenBase * a_.qStride0 + keyHead * kHD)], qp, pad);
                DataCopyExtParams kp{static_cast<uint16_t>(count),
                                     static_cast<uint32_t>(kHD * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.kStride0 - kHD) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(kraw, k_[(tokenBase * a_.kStride0 + keyHead * kHD)], kp, pad);
                DataCopyExtParams vp{static_cast<uint16_t>(count),
                                     static_cast<uint32_t>(R * sizeof(bfloat16_t)),
                                     static_cast<uint32_t>((a_.vStride0 - R) * sizeof(bfloat16_t)), 0, 0};
                DataCopyPad(vraw, v_[(tokenBase * a_.vStride0 + head * kHD + r0)], vp, pad);
                SetFlag<HardEvent::MTE2_V>(evDataReady_);
            }
            WaitFlag<HardEvent::MTE2_V>(evDataReady_);

            // ---- stage 0: casts + norm sum zero init (+ initial state Cast on window 0) ----
            if (pos == 0) {
                auto stateRaw = ub_.GetWithOffset<bfloat16_t>(R * kHD, offSnapBf_[0]);
                auto stateF0 = ub_.GetWithOffset<float>(R * kHD, offStateF_);
                Cast(stateF0, stateRaw, RoundMode::CAST_NONE, R * kHD);
            }
            Cast(qF, qraw, RoundMode::CAST_NONE, count * kHD);
            Cast(kF, kraw, RoundMode::CAST_NONE, count * kHD);
            Cast(vF, vraw, RoundMode::CAST_NONE, count * R);
            Cast(betaF, braw, RoundMode::CAST_NONE, laneCount);
            Cast(gateF, graw, RoundMode::CAST_NONE, laneCount);
            Duplicate(sumF, 0.0f, 16);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evRawFree_);
            rawPending_ = true;

            // ---- stage 1: beta/gate/norm starts ----
            Abs(bT0, betaF, laneCount);
            Mins(bT1, betaF, 0.0f, laneCount);
            Adds(gateF, gateF, bias, laneCount);
            Duplicate(alT, aLog, laneCount);
            Mul(prodQ, qF, qF, count * kHD);
            Mul(prodK, kF, kF, count * kHD);
            PipeBarrier<PIPE_V>();
            // ---- stage 2 ----
            Muls(bT0, bT0, -1.0f, laneCount);
            Exp(bT1, bT1, laneCount);
            Maxs(gT0, gateF, 0.0f, laneCount);
            Abs(gT1, gateF, laneCount);
            Exp(alT, alT, laneCount);
            Add(prodQ[kVecF], prodQ, prodQ[kVecF], kVecF, count,
                {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
            Add(prodK[kVecF], prodK, prodK[kVecF], kVecF, count,
                {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
            PipeBarrier<PIPE_V>();
            // ---- stage 3 ----
            Exp(bT0, bT0, laneCount);
            Muls(gT1, gT1, -1.0f, laneCount);
            WholeReduceSum(sumF, prodQ[kVecF], kVecF, count, 1, 1, kRowBlocks);
            WholeReduceSum(sumF[8], prodK[kVecF], kVecF, count, 1, 1, kRowBlocks);
            PipeBarrier<PIPE_V>();
            // ---- stage 4 ----
            Adds(bT0, bT0, 1.0f, laneCount);
            Exp(gT1, gT1, laneCount);
            Adds(sumF, sumF, kEps, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 5 ----
            Div(betaF, bT1, bT0, laneCount);
            Adds(gT2, gT1, 1.0f, laneCount);
            Rsqrt(invF, sumF, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 6 ----
            Adds(gateF, gT2, -1.0f, laneCount);
            Ln(lnT, gT2, laneCount);
            Mul(corrF, invF, invF, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 7 ----
            Sub(gateF, gT1, gateF, laneCount);
            Mul(corrF, corrF, sumF, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 8 ----
            Div(gateF, gateF, gT2, laneCount);
            Muls(corrF, corrF, -0.5f, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 9 ----
            Add(gateF, gateF, lnT, laneCount);
            Adds(corrF, corrF, 1.5f, 16);
            PipeBarrier<PIPE_V>();
            // ---- stage 10 ----
            Add(gateF, gT0, gateF, laneCount);
            Mul(invF, invF, corrF, 16);
            PipeBarrier<PIPE_V>();
            // ---- Newton iterations 2 and 3 (5 stages each) ----
            for (uint32_t it = 0; it < 2; ++it) {
                Mul(corrF, invF, invF, 16);
                PipeBarrier<PIPE_V>();
                Mul(corrF, corrF, sumF, 16);
                PipeBarrier<PIPE_V>();
                Muls(corrF, corrF, -0.5f, 16);
                PipeBarrier<PIPE_V>();
                Adds(corrF, corrF, 1.5f, 16);
                PipeBarrier<PIPE_V>();
                Mul(invF, invF, corrF, 16);
                PipeBarrier<PIPE_V>();
            }
            // ---- stage 21: gate * exp(aLog), norm broadcast ----
            Mul(gateF, gateF, alT, laneCount);
            Brcb(bcast, invF, static_cast<uint8_t>(1), {1, 8});
            Brcb(bcast[64], invF[8], static_cast<uint8_t>(1), {1, 8});
            PipeBarrier<PIPE_V>();
            // ---- stage 22 ----
            Muls(gateF, gateF, -1.0f, laneCount);
            for (uint32_t half = 0; half < kHD; half += kVecF) {
                Mul(qF[half], qF[half], bcast, kVecF, count,
                    {1, 1, 0, kRowBlocks, kRowBlocks, 1});
                Mul(kF[half], kF[half], bcast[64], kVecF, count,
                    {1, 1, 0, kRowBlocks, kRowBlocks, 1});
            }
            PipeBarrier<PIPE_V>();
            // ---- stage 23 ----
            Exp(gateF, gateF, laneCount);
            Muls(qF, qF, a_.scale, count * kHD);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(evV_S_);
            WaitFlag<HardEvent::V_S>(evV_S_);
            WaitFlag<HardEvent::MTE2_S>(evMetaReady_);

            // ---- per-token recurrence ----
            auto outb = ub_.GetWithOffset<bfloat16_t>(kWin * R, offOutBf_);
            const uint64_t outBase = tokenBase * a_.oStride0 + head * kHD + r0;
            if (pipelined_) {
                auto s0 = ub_.GetWithOffset<float>(R * kHD, offStateF_);
                auto s1 = ub_.GetWithOffset<float>(R * kHD, offStateF1_);
                auto p0 = ub_.GetWithOffset<float>(R * kHD, offProdF_);
                auto p1 = ub_.GetWithOffset<float>(R * kHD, offProdF1_);
                const uint32_t pstart = pos & 1u;
                {
                    const float alpha0 = gateF.GetValue(static_cast<uint32_t>(head));
                    auto scur = (pstart == 0) ? s0 : s1;
                    if (pos == 0) {
                        Muls(scur, scur, alpha0, R * kHD);
                    } else {
                        auto sprev = (pstart == 0) ? s1 : s0;
                        Muls(scur, sprev, alpha0, R * kHD);
                    }
                    PipeBarrier<PIPE_V>();
                    auto krow0 = ub_.GetWithOffset<float>(kHD, offKF_);
                    auto pcur = (pstart == 0) ? p0 : p1;
                    DotRows(deltaF, scur, krow0, pcur, R);
                }
                for (uint32_t t = 0; t < count; ++t) {
                    const uint32_t cur = (pos + t) & 1u;
                    const uint32_t nxt = cur ^ 1u;
                    auto s_cur = (cur == 0) ? s0 : s1;
                    auto s_nxt = (nxt == 0) ? s0 : s1;
                    auto p_cur = (cur == 0) ? p0 : p1;
                    auto p_nxt = (nxt == 0) ? p0 : p1;
                    const float beta = betaF.GetValue(t * metaRowLanes + static_cast<uint32_t>(head));
                    const uint64_t slot = static_cast<uint64_t>(idxUb.GetValue(t));
                    auto vrow = ub_.GetWithOffset<float>(R, offVF_ + t * R * sizeof(float));
                    auto krow = ub_.GetWithOffset<float>(kHD, offKF_ + t * kHD * sizeof(float));
                    auto qrow = ub_.GetWithOffset<float>(kHD, offQF_ + t * kHD * sizeof(float));
                    const bool hasNext = (t + 1 < count);
                    const float alphaNxt = hasNext
                        ? gateF.GetValue((t + 1) * metaRowLanes + static_cast<uint32_t>(head)) : 0.0f;
                    auto krowNxt = hasNext
                        ? ub_.GetWithOffset<float>(kHD, offKF_ + (t + 1) * kHD * sizeof(float)) : krow;

                    Sub(deltaF, vrow, deltaF, R);
                    PipeBarrier<PIPE_V>();
                    Muls(deltaF, deltaF, beta, R);
                    PipeBarrier<PIPE_V>();
                    Brcb(bcast, deltaF, static_cast<uint8_t>(R / 8), {1, 8});
                    PipeBarrier<PIPE_V>();
                    for (uint32_t half = 0; half < kHD; half += kVecF) {
                        MulAddDst(s_cur[half], krow[half], bcast, kVecF, R,
                                  {1, 1, 0, kRowBlocks, 0, 1});
                    }
                    PipeBarrier<PIPE_V>();

                    // S1: out-dot Mul || next alpha Muls || snapshot Cast
                    for (uint32_t half = 0; half < kHD; half += kVecF) {
                        Mul(p_cur[half], s_cur[half], qrow[half], kVecF, R,
                            {1, 1, 1, kRowBlocks, kRowBlocks, 0});
                    }
                    if (hasNext) {
                        Muls(s_nxt, s_cur, alphaNxt, R * kHD);
                    }
                    const uint32_t bank = snapCounter_ & 1u;
                    snapCounter_++;
                    if (snapPending_[bank]) {
                        WaitFlag<HardEvent::MTE3_V>(evSnapFree_[bank]);
                        snapPending_[bank] = false;
                    }
                    auto snap = ub_.GetWithOffset<bfloat16_t>(R * kHD, offSnapBf_[bank]);
                    Cast(snap, s_cur, RoundMode::CAST_RINT, R * kHD);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE3>(evSnapReady_[bank]);
                    WaitFlag<HardEvent::V_MTE3>(evSnapReady_[bank]);
                    {
                        const uint64_t stateOff = slot * a_.st0 + head * a_.st1 +
                            static_cast<uint64_t>(r0) * a_.st2;
                        DataCopyExtParams sp{static_cast<uint16_t>(R),
                                             static_cast<uint32_t>(kHD * sizeof(bfloat16_t)), 0,
                                             static_cast<uint32_t>((a_.st2 - kHD) * sizeof(bfloat16_t)), 0};
                        DataCopyPad(state_[stateOff], snap, sp);
                        SetFlag<HardEvent::MTE3_V>(evSnapFree_[bank]);
                        snapPending_[bank] = true;
                    }
                    // S2: out-dot fold Add || next dotk Mul
                    Add(p_cur[kVecF], p_cur, p_cur[kVecF], kVecF, R,
                        {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
                    if (hasNext) {
                        for (uint32_t half = 0; half < kHD; half += kVecF) {
                            Mul(p_nxt[half], s_nxt[half], krowNxt[half], kVecF, R,
                                {1, 1, 1, kRowBlocks, kRowBlocks, 0});
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    // S3: out-dot reduce || next dotk Add
                    WholeReduceSum(outF, p_cur[kVecF], kVecF, R, 1, 1, kRowBlocks);
                    if (hasNext) {
                        Add(p_nxt[kVecF], p_nxt, p_nxt[kVecF], kVecF, R,
                            {1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks});
                    }
                    PipeBarrier<PIPE_V>();
                    // S4: Cast out || next dotk Reduce
                    Cast(outb[t * R], outF, RoundMode::CAST_RINT, R);
                    if (hasNext) {
                        WholeReduceSum(deltaF, p_nxt[kVecF], kVecF, R, 1, 1, kRowBlocks);
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
            auto sAll = ub_.GetWithOffset<float>(R * kHD, offStateF_);
            for (uint32_t t = 0; t < count; ++t) {
                const float beta = betaF.GetValue(t * metaRowLanes + static_cast<uint32_t>(head));
                const float alpha = gateF.GetValue(t * metaRowLanes + static_cast<uint32_t>(head));
                const uint64_t slot = static_cast<uint64_t>(idxUb.GetValue(t));
                auto krow = ub_.GetWithOffset<float>(kHD, offKF_ + t * kHD * sizeof(float));
                auto qrow = ub_.GetWithOffset<float>(kHD, offQF_ + t * kHD * sizeof(float));
                auto vrow = ub_.GetWithOffset<float>(R, offVF_ + t * R * sizeof(float));

                Muls(sAll, sAll, alpha, R * kHD);
                PipeBarrier<PIPE_V>();
                for (uint32_t rs = 0; rs < numSub; ++rs) {
                    DotRows(deltaF[rs * RS], sAll[rs * RS * kHD], krow, prodF, RS);
                }
                Sub(deltaF, vrow, deltaF, R);
                PipeBarrier<PIPE_V>();
                Muls(deltaF, deltaF, beta, R);
                PipeBarrier<PIPE_V>();
                Brcb(bcast, deltaF, static_cast<uint8_t>(R / 8), {1, 8});
                PipeBarrier<PIPE_V>();
                for (uint32_t rs = 0; rs < numSub; ++rs) {
                    for (uint32_t half = 0; half < kHD; half += kVecF) {
                        MulAddDst(sAll[rs * RS * kHD + half], krow[half],
                                  bcast[rs * RS * 8], kVecF, RS,
                                  {1, 1, 0, kRowBlocks, 0, 1});
                    }
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t rs = 0; rs < numSub; ++rs) {
                    DotRows(outF[rs * RS], sAll[rs * RS * kHD], qrow, prodF, RS);
                }
                Cast(outb[t * R], outF, RoundMode::CAST_RINT, R);
                PipeBarrier<PIPE_V>();

                const uint32_t bank = snapCounter_ & 1u;
                snapCounter_++;
                if (snapPending_[bank]) {
                    WaitFlag<HardEvent::MTE3_V>(evSnapFree_[bank]);
                    snapPending_[bank] = false;
                }
                auto snap = ub_.GetWithOffset<bfloat16_t>(R * kHD, offSnapBf_[bank]);
                Cast(snap, sAll, RoundMode::CAST_RINT, R * kHD);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(evSnapReady_[bank]);
                WaitFlag<HardEvent::V_MTE3>(evSnapReady_[bank]);
                const uint64_t stateOff = slot * a_.st0 + head * a_.st1 +
                    static_cast<uint64_t>(r0) * a_.st2;
                DataCopyExtParams sp{static_cast<uint16_t>(R),
                                     static_cast<uint32_t>(kHD * sizeof(bfloat16_t)), 0,
                                     static_cast<uint32_t>((a_.st2 - kHD) * sizeof(bfloat16_t)), 0};
                DataCopyPad(state_[stateOff], snap, sp);
                SetFlag<HardEvent::MTE3_V>(evSnapFree_[bank]);
                snapPending_[bank] = true;
            }
            }
            // ---- store output chunk ----
            SetFlag<HardEvent::V_MTE3>(evOutReady_);
            WaitFlag<HardEvent::V_MTE3>(evOutReady_);
            {
                DataCopyExtParams op{static_cast<uint16_t>(count),
                                     static_cast<uint32_t>(R * sizeof(bfloat16_t)), 0,
                                     static_cast<uint32_t>((a_.oStride0 - R) * sizeof(bfloat16_t)), 0};
                DataCopyPad(out_[outBase], outb, op);
                SetFlag<HardEvent::MTE3_V>(evOutFree_);
                outPending_ = true;
            }
        }

        // ---- drain pending transfers before the buffers can be reused ----
        if (rawPending_) {
            WaitFlag<HardEvent::V_MTE2>(evRawFree_);
            rawPending_ = false;
        }
        for (uint32_t bank = 0; bank < numSnapBanks_; ++bank) {
            if (snapPending_[bank]) {
                WaitFlag<HardEvent::MTE3_V>(evSnapFree_[bank]);
                snapPending_[bank] = false;
            }
        }
        if (outPending_) {
            WaitFlag<HardEvent::MTE3_V>(evOutFree_);
            outPending_ = false;
        }
    }

    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evDataReady_);
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evMetaReady_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evRawFree_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evV_S_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evSnapReady_[0]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evSnapReady_[1]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evSnapFree_[0]);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evSnapFree_[1]);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evSnapGmFree_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evOutReady_);
        pipe_->ReleaseEventID<HardEvent::MTE3_V>(evOutFree_);
    }

    GdnRecurrArgs a_;
    TPipe *pipe_;
    TBuf<TPosition::VECCALC> ub_;
    GlobalTensor<bfloat16_t> q_, k_, v_, out_, state_, beta_, gate_;
    GlobalTensor<int32_t> lengths_, indices_, accepted_;
    GlobalTensor<float> aLog_, bias_;
    TEventID evDataReady_, evMetaReady_, evRawFree_, evV_S_;
    TEventID evSnapReady_[2], evSnapFree_[2], evSnapGmFree_, evOutReady_, evOutFree_;
    bool rawPending_ = false;
    bool snapPending_[2] = {false, false};
    bool outPending_ = false;
    uint32_t rows_ = 0;
    uint32_t subRows_ = 0;
    uint32_t numSub_ = 0;
    uint32_t numSnapBanks_ = 2;
    bool pipelined_ = false;
    uint32_t snapCounter_ = 0;
    uint32_t ubBytes_ = 0;

    uint32_t offStateF_ = 0;
    uint32_t offStateF1_ = 0;
    uint32_t offProdF_ = 0;
    uint32_t offProdF1_ = 0;
    uint32_t offSnapBf_[2] = {0, 0};
    uint32_t offQRaw_ = 0;
    uint32_t offKRaw_ = 0;
    uint32_t offVRaw_ = 0;
    uint32_t offOutBf_ = 0;
    uint32_t offQF_ = 0;
    uint32_t offKF_ = 0;
    uint32_t offVF_ = 0;
    uint32_t offBcast_ = 0;
    uint32_t offBetaRaw_ = 0;
    uint32_t offGateRaw_ = 0;
    uint32_t offBetaF_ = 0;
    uint32_t offGateF_ = 0;
    uint32_t offBT0_ = 0;
    uint32_t offBT1_ = 0;
    uint32_t offGT0_ = 0;
    uint32_t offGT1_ = 0;
    uint32_t offGT2_ = 0;
    uint32_t offLnT_ = 0;
    uint32_t offAlT_ = 0;
    uint32_t offSum_ = 0;
    uint32_t offInv_ = 0;
    uint32_t offCorr_ = 0;
    uint32_t offDelta_ = 0;
    uint32_t offOutF_ = 0;
    uint32_t offIdx_ = 0;
};

} // namespace

extern "C" __global__ __aicore__ void q4_gdn_recurr_decode_kernel(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR state,
    GM_ADDR beta, GM_ADDR gate,
    GM_ADDR lengths, GM_ADDR indices, GM_ADDR accepted,
    GM_ADDR aLog, GM_ADDR dtBias, GM_ADDR out,
    uint64_t qStride0, uint64_t kStride0, uint64_t vStride0, uint64_t oStride0,
    uint64_t stStride0, uint64_t stStride1, uint64_t stStride2,
    uint64_t betaStride0, uint64_t gateStride0,
    uint64_t totalTokens, uint64_t valueHeads, uint64_t keyHeads,
    uint64_t batchSize, uint64_t stateSlots,
    uint32_t rowChunks, uint32_t rowsPerChunk, uint32_t hasAccepted, float scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GdnRecurrArgs a{query, key, value, state, beta, gate, lengths, indices, accepted,
                    aLog, dtBias, out,
                    qStride0, kStride0, vStride0, oStride0,
                    stStride0, stStride1, stStride2,
                    betaStride0, gateStride0,
                    totalTokens, valueHeads, keyHeads, batchSize, stateSlots,
                    rowChunks, rowsPerChunk, hasAccepted, scale};
    TPipe pipe;
    Q4GdnRecurr op(a);
    op.Init(&pipe);
    op.Process();
}

void LaunchQ4GdnRecurr(
    void *query, void *key, void *value, void *state,
    void *beta, void *gate,
    void *lengths, void *indices, void *accepted,
    void *a_log, void *dt_bias, void *out,
    uint64_t qStride0, uint64_t kStride0, uint64_t vStride0, uint64_t oStride0,
    uint64_t stStride0, uint64_t stStride1, uint64_t stStride2,
    uint64_t betaStride0, uint64_t gateStride0,
    uint64_t totalTokens, uint64_t valueHeads, uint64_t keyHeads,
    uint64_t batchSize, uint64_t stateSlots,
    uint32_t rowChunks, uint32_t rowsPerChunk, uint32_t hasAccepted, float scale,
    uint32_t blockDim, void *stream)
{
    q4_gdn_recurr_decode_kernel<<<blockDim, nullptr, stream>>>(
        (GM_ADDR)query, (GM_ADDR)key, (GM_ADDR)value, (GM_ADDR)state,
        (GM_ADDR)beta, (GM_ADDR)gate,
        (GM_ADDR)lengths, (GM_ADDR)indices, (GM_ADDR)accepted,
        (GM_ADDR)a_log, (GM_ADDR)dt_bias, (GM_ADDR)out,
        qStride0, kStride0, vStride0, oStride0,
        stStride0, stStride1, stStride2,
        betaStride0, gateStride0,
        totalTokens, valueHeads, keyHeads, batchSize, stateSlots,
        rowChunks, rowsPerChunk, hasAccepted, scale);
}
