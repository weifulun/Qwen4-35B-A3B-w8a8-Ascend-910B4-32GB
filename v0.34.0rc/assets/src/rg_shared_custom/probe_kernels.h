#ifndef AIV_PROBE_KERNELS_H
#define AIV_PROBE_KERNELS_H

#include <cstdint>

void LaunchProbeStream(void *src, void *out, uint32_t total_elems, uint32_t chunk_elems,
                       uint32_t block_dim, void *stream);
void LaunchProbeSync(void *out, uint32_t nsync, uint32_t block_dim, void *stream);
void LaunchProbeVec(void *in_bf, void *out_f, uint32_t n, uint32_t reps, uint32_t op,
                    uint32_t block_dim, void *stream);

void LaunchProbeEmptyAiv(uint32_t block_dim, void *stream);
void LaunchProbeEmptyAic(uint32_t block_dim, void *stream);
void LaunchProbeEmptyMix(uint32_t block_dim, void *stream);
void LaunchProbeMixSync(uint32_t nsync, uint32_t kind, uint32_t block_dim, void *stream);
void LaunchHcMixDownOnly(void *x, void *weight, void *out,
                         uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);
void LaunchHcMix11Empty(uint32_t block_dim, void *stream);
void LaunchHcGemvDownVariant(void *x, void *weight, void *out,
                             uint32_t rows, uint32_t k, uint32_t n,
                             uint32_t variant, uint32_t block_dim, void *stream);
void LaunchHcGemvUpVariant(void *x, void *weight, void *out,
                           uint32_t rows, uint32_t k, uint32_t n,
                           uint32_t block_dim, void *stream);
void LaunchHcGemvDownNZ(void *x, void *weight, void *out,
                        uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);
void LaunchHcGemvUpNZ(void *x, void *weight, void *out,
                      uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);
void LaunchHcInt8Gemm(void *x, void *weight, void *out,
                      uint32_t rows, uint32_t k, uint32_t n,
                      uint32_t is_up, uint32_t block_dim, void *stream);
void LaunchHcSmGemm(void *x, void *weight, void *out,
                    uint32_t rows, uint32_t k, uint32_t n,
                    uint32_t variant, uint32_t block_dim, void *stream);
void LaunchHcMix11DownOnly(void *x, void *weight, void *out,
                           uint32_t rows, uint32_t k, uint32_t n, uint32_t block_dim, void *stream);

#endif // AIV_PROBE_KERNELS_H
