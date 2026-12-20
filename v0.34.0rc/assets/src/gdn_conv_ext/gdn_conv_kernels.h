#ifndef GDN_CONV_KERNELS_H
#define GDN_CONV_KERNELS_H

#include <cstdint>

// Qwen4-specialized GDN decode causal_conv1d_update (arch22 / 910B4):
// dim=1024, width=4, state_len=8, Ti<=6 per request, null_block=0 skip.
// Semantics match CANN/fla_npu CausalConv1d (validated bit-exactly by gdnqsa).
void LaunchQ4GdnConvUpdate(void *x, void *state, void *weight, void *bias,
                           void *idx, void *acc, void *qsl, void *out,
                           uint32_t dim, uint32_t nreq, uint32_t maxq,
                           uint64_t xS0, uint64_t outS0, uint64_t stS0,
                           uint64_t stS1, uint64_t wS0, uint32_t silu,
                           uint32_t blockD, uint32_t blockDim, void *stream);

#endif
