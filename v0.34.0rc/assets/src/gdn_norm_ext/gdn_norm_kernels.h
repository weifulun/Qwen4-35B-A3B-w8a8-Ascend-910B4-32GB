#ifndef GDN_NORM_KERNELS_H
#define GDN_NORM_KERNELS_H

#include <cstdint>

// Qwen4-specialized gated RMSNorm (RMSNormGated: RMS over D=128 per (token,head),
// norm_before_gate=True, z gate silu/sigmoid, optional weight), reading z with a
// token row stride (C17 merged-proj layout) and writing contiguous [T, H*D] bf16.
void LaunchQ4GdnGatedNorm(void *x, void *z, void *weight, void *out,
                          uint32_t T, uint32_t H, uint64_t zStride0,
                          float eps, uint32_t silu, uint32_t tokensPerTask,
                          uint32_t blockDim, void *stream);

#endif
