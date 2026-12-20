#ifndef HC_CATLASS_KERNELS_H
#define HC_CATLASS_KERNELS_H

#include <cstdint>

void LaunchHcCatlassDown(void *x, void *weight, void *out,
                         uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);
void LaunchHcCatlassUp(void *x, void *weight, void *out,
                       uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);

#endif // HC_CATLASS_KERNELS_H
