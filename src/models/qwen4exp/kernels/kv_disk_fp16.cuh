// src/models/qwen4exp/kernels/kv_disk_fp16.cuh - raw FP16 block transfers for the kv-disk resolve kernels.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"

namespace basalt::kernels::kv_disk_fp16 {

__device__ __forceinline__ void copy_run(void* dst, const void* src, int bytes) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    const int n = bytes >> 4;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) d[i] = s[i];
}

__device__ __forceinline__ uint8_t* plane_at(const uint16_t* p, int64_t block, const KvDiskDev& d) {
    return const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(p)) + block * d.half_code_bytes;
}

// Ring hit: host ring block `rblk` -> resident slot `dslot`.
__device__ __forceinline__ void ring_copy(QsaAttnPools slots, KvHostPools host, int64_t rblk, int64_t dslot,
                                          const KvDiskDev& d) {
    const uint8_t* hk = reinterpret_cast<const uint8_t*>(host.k_pool) + rblk * d.half_code_bytes;
    const uint8_t* hv = reinterpret_cast<const uint8_t*>(host.v_pool) + rblk * d.half_code_bytes;
    copy_run(plane_at(slots.k_pool, dslot, d), hk, d.half_code_bytes);
    copy_run(plane_at(slots.v_pool, dslot, d), hv, d.half_code_bytes);
}

// Staging miss: packed staging block `src` -> resident slot `dslot`.
__device__ __forceinline__ void staging_to_slot(QsaAttnPools slots, int64_t dslot, const uint8_t* src,
                                                const KvDiskDev& d) {
    copy_run(plane_at(slots.k_pool, dslot, d), src, d.half_code_bytes);
    copy_run(plane_at(slots.v_pool, dslot, d), src + d.half_code_bytes, d.half_code_bytes);
}

// Stage pack: stage block `sslot` -> packed staging block `dst`.
__device__ __forceinline__ void stage_to_packed(const QsaAttnPools& stage, int64_t sslot, uint8_t* dst,
                                                const KvDiskDev& d) {
    const uint8_t* kp = reinterpret_cast<const uint8_t*>(stage.k_pool) + sslot * d.half_code_bytes;
    const uint8_t* vp = reinterpret_cast<const uint8_t*>(stage.v_pool) + sslot * d.half_code_bytes;
    copy_run(dst, kp, d.half_code_bytes);
    copy_run(dst + d.half_code_bytes, vp, d.half_code_bytes);
}

// Stage unpack: packed staging block `src` -> stage block `sslot`.
__device__ __forceinline__ void packed_to_stage(QsaAttnPools stage, int64_t sslot, const uint8_t* src,
                                                const KvDiskDev& d) {
    copy_run(plane_at(stage.k_pool, sslot, d), src, d.half_code_bytes);
    copy_run(plane_at(stage.v_pool, sslot, d), src + d.half_code_bytes, d.half_code_bytes);
}

}  // namespace basalt::kernels::kv_disk_fp16
