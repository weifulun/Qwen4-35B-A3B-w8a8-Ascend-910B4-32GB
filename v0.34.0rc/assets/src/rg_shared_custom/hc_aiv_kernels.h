#ifndef HC_AIV_KERNELS_H
#define HC_AIV_KERNELS_H

#include <cstdint>

void LaunchHcAivCn(void *residual, void *block_out, void *injection, void *weight,
                   void *combined, void *normalized, uint32_t rows, uint32_t dim,
                   uint32_t group_dim, uint32_t hc_count, uint32_t has_injection,
                   uint32_t weight_shared, float eps, uint32_t block_dim, void *stream);

void LaunchHcAivGm(void *x, void *gate, void *out, uint32_t rows, uint32_t dim,
                   uint32_t group_dim, uint32_t hc_count, uint32_t tile,
                   uint32_t block_dim, void *stream);

void LaunchHcAivSilu(void *x, void *out, uint32_t rows, uint32_t dim,
                     uint32_t hc_count, uint32_t block_dim, void *stream);

#endif // HC_AIV_KERNELS_H
