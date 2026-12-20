// cannop-hc MIX probes: empty dispatch + SyncAll + CrossCore handshake (MIX files only).
#include "kernel_operator.h"
#include "probe_kernels.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void probe_empty_mix_kernel(uint32_t n)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    (void)n;
}

// SyncAll<false>: AIC+AIV global barrier
extern "C" __global__ __aicore__ void probe_mix_sync_false_kernel(uint32_t nsync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    for (uint32_t i = 0; i < nsync; ++i) {
        SyncAll<false>();
    }
}

// SyncAll<true> inside MIX: AIV-only barrier
extern "C" __global__ __aicore__ void probe_mix_sync_true_kernel(uint32_t nsync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        for (uint32_t i = 0; i < nsync; ++i) {
            SyncAll<true>();
        }
    }
}

// per-pair handshake: AIC sets flag0, AIV waits flag0; AIV sets flag1, AIC waits flag1
extern "C" __global__ __aicore__ void probe_mix_pair_kernel(uint32_t nsync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        for (uint32_t i = 0; i < nsync; ++i) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
            CrossCoreWaitFlag(1);
        }
    }
    if ASCEND_IS_AIV {
        for (uint32_t i = 0; i < nsync; ++i) {
            CrossCoreWaitFlag(0);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(1);
        }
    }
}

// AIV->AIC global barrier: AIV sets 0x2 flag0; AIC waits flag0 then all-AIC mode0 flag2
extern "C" __global__ __aicore__ void probe_mix_aiv2aic_kernel(uint32_t nsync)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        for (uint32_t i = 0; i < nsync; ++i) {
            CrossCoreWaitFlag(0);
            CrossCoreSetFlag<0x0, PIPE_FIX>(2);
            CrossCoreWaitFlag(2);
        }
    }
    if ASCEND_IS_AIV {
        for (uint32_t i = 0; i < nsync; ++i) {
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0);
        }
    }
}

void LaunchProbeEmptyMix(uint32_t block_dim, void *stream)
{
    probe_empty_mix_kernel<<<block_dim, nullptr, stream>>>(0);
}

void LaunchProbeMixSync(uint32_t nsync, uint32_t kind, uint32_t block_dim, void *stream)
{
    if (kind == 0) {
        probe_mix_sync_false_kernel<<<block_dim, nullptr, stream>>>(nsync);
    } else if (kind == 1) {
        probe_mix_sync_true_kernel<<<block_dim, nullptr, stream>>>(nsync);
    } else if (kind == 2) {
        probe_mix_pair_kernel<<<block_dim, nullptr, stream>>>(nsync);
    } else {
        probe_mix_aiv2aic_kernel<<<block_dim, nullptr, stream>>>(nsync);
    }
}
