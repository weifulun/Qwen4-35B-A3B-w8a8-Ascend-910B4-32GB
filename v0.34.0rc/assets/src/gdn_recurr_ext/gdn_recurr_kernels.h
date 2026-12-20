#ifndef GDN_RECURR_KERNELS_H
#define GDN_RECURR_KERNELS_H

#include <cstdint>

// Qwen4-specialized GDN recurrent decode kernel (arch22 / Ascend 910B4).
// Row-split over the value-head state rows (Dv=128), fused q/k l2norm + gate
// softplus/decay + beta sigmoid, exactly mirrors fla_npu RecurrentGatedDeltaRule
// arch22 kernel arithmetic (bit-comparable).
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
    uint32_t blockDim, void *stream);

#endif // GDN_RECURR_KERNELS_H
