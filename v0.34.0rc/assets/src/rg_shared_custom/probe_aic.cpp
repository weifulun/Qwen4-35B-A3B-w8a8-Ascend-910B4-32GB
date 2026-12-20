// cannop-hc AIC-only probes (separate translation unit for task type).
#include "kernel_operator.h"
#include "probe_kernels.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void probe_empty_aic_kernel(uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    (void)n;
}

void LaunchProbeEmptyAic(uint32_t block_dim, void *stream)
{
    probe_empty_aic_kernel<<<block_dim, nullptr, stream>>>(0);
}
