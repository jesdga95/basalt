// src/models/qwen4exp/kernels/kv_ssd_tier_kernels.cuh - the 3-tier KV resolver's device kernels.
// Definitions in kv_ssd_tier_kernels.cu; launched by kv_ssd_resolve in kv_ssd_tier.cu.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_ssd_tier.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include <cuda_runtime.h>

namespace basalt::kernels {

__global__ void ssd_resolve_and_ring_kernel(KvStreamMap m, KvSsdTierDev tier, const int32_t* ids,
                                const int32_t* steps, int n_q, int cap, int page_size);
__global__ void ssd_resolve_seg_kernel(QsaSegTable t, const int32_t* ids, const int32_t* steps, int cap,
                           int page_size);
__global__ void ssd_copy_ram_and_scales_kernel(KvStreamMap m, QsaAttnPools slots, KvSsdTierDev tier);
__global__ void ssd_copy_ram_and_scales_seg_kernel(QsaSegTable t);
__global__ void ssd_wait_kernel(KvSsdTierDev tier);
__global__ void ssd_wait_seg_kernel(QsaSegTable t);
__global__ void ssd_copy_staging_kernel(QsaAttnPools slots, KvSsdTierDev tier);
__global__ void ssd_copy_staging_seg_kernel(QsaSegTable t);
__global__ void ssd_ack_kernel(KvSsdTierDev tier);
__global__ void ssd_ack_seg_kernel(QsaSegTable t);

}  // namespace basalt::kernels
