// src/models/qwen4exp/kernels/kv_shadow.cuh - device helpers for dual-write FP16 shadow KV.
#pragma once

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/models/qwen4exp/kernels/kv_shadow.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

__device__ __forceinline__ void shadow_load_meta(const QsaShadowKv& sh, int& sink_valid, int& tail_valid) {
    if (!sh.enabled()) {
        sink_valid = 0;
        tail_valid = 0x7fffffff;
        return;
    }
    if (sh.meta != nullptr) {
        sink_valid = __ldg(sh.meta);
        tail_valid = __ldg(sh.meta + 1);
    } else {
        sink_valid = sh.sink_len;
        tail_valid = 0;
    }
}

/// Returns pointer to [hd] FP16 shadow row for logical (cell, kvh), or nullptr if caller must read quantized pool.
__device__ __forceinline__ const uint16_t* shadow_row_ptr(const QsaShadowKv& sh, bool is_v, int cell, int q_pos,
                                                          int kvh, int n_kv, int hd, int sink_valid, int tail_valid) {
    if (!sh.enabled() || cell < 0) return nullptr;
    const uint16_t* base = is_v ? sh.v : sh.k;
    if (cell < sink_valid) {
        return base + ((size_t) cell * (size_t) n_kv + (size_t) kvh) * (size_t) hd;
    }
    if (sh.tail_len > 0 && cell > q_pos - sh.tail_len) {
        const uint16_t* cbase = is_v ? sh.chunk_v : sh.chunk_k;
        if (cbase != nullptr && cell >= sh.chunk_pos0) {
            return cbase + ((size_t) (cell - sh.chunk_pos0) * (size_t) n_kv + (size_t) kvh) * (size_t) hd;
        }
        if (cell >= tail_valid) {
            const size_t slot = (size_t) sh.sink_len + (size_t) (cell & sh.tail_mask);
            return base + (slot * (size_t) n_kv + (size_t) kvh) * (size_t) hd;
        }
    }
    return nullptr;
}

/// Predicate matching shadow_row_ptr != nullptr (for quick tile-level checks without computing pointers).
__device__ __forceinline__ bool shadow_cell_hit(const QsaShadowKv& sh, int cell, int q_pos, int sink_valid,
                                                int tail_valid) {
    if (!sh.enabled() || cell < 0) return false;
    if (cell < sink_valid) return true;
    if (sh.tail_len > 0 && cell > q_pos - sh.tail_len) {
        if (sh.chunk_k != nullptr && cell >= sh.chunk_pos0) return true;
        if (cell >= tail_valid) return true;
    }
    return false;
}

/// Write one FP16 element (clamped to finite FP16 range) for both K and V into sink (if pos < M) and ring (if N > 0).
__device__ __forceinline__ void shadow_write_elem(const QsaShadowKv& sh, long long pos, int h, int d, int n_kv, int hd,
                                                  float kf, float vf) {
    if (!sh.enabled() || pos < 0) return;
    const uint16_t kh = f16_from_f32(q8_1_finite(kf));
    const uint16_t vh = f16_from_f32(q8_1_finite(vf));
    if (pos < (long long) sh.sink_len) {
        const size_t off = ((size_t) pos * (size_t) n_kv + (size_t) h) * (size_t) hd + (size_t) d;
        sh.k[off] = kh;
        sh.v[off] = vh;
    }
    if (sh.tail_len > 0) {
        const size_t slot = (size_t) sh.sink_len + (size_t) ((int) pos & sh.tail_mask);
        const size_t off = (slot * (size_t) n_kv + (size_t) h) * (size_t) hd + (size_t) d;
        sh.k[off] = kh;
        sh.v[off] = vh;
    }
}

/// Write one side (K or V) element into sink (if pos < M) and either transient chunk (if non-null) or ring (if N > 0).
__device__ __forceinline__ void shadow_write_side_elem(const QsaShadowKv& sh, bool is_v, long long pos, long long t,
                                                       int h, int d, int n_kv, int hd, uint16_t val,
                                                       uint16_t* dst_chunk) {
    if (!sh.enabled() || pos < 0) return;
    uint16_t* base = is_v ? sh.v : sh.k;
    if (pos < (long long) sh.sink_len) {
        base[((size_t) pos * (size_t) n_kv + (size_t) h) * (size_t) hd + (size_t) d] = val;
    }
    if (dst_chunk != nullptr) {
        dst_chunk[((size_t) t * (size_t) n_kv + (size_t) h) * (size_t) hd + (size_t) d] = val;
    } else if (sh.tail_len > 0) {
        const size_t slot = (size_t) sh.sink_len + (size_t) ((int) pos & sh.tail_mask);
        base[(slot * (size_t) n_kv + (size_t) h) * (size_t) hd + (size_t) d] = val;
    }
}

/// Load 8 consecutive FP16 values from a shadow row at `d0` (multiple of 8) into 8 floats.
__device__ __forceinline__ void shadow_load_f16x8(const uint16_t* row, int d0, float* out) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(row + d0));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

/// Load 2 consecutive FP16 values from a shadow row at even `d0` as packed uint32_t.
__device__ __forceinline__ uint32_t shadow_load_h2(const uint16_t* row, int d0) {
    return __ldg(reinterpret_cast<const uint32_t*>(row + d0));
}

/// Load 4 consecutive FP16 values from a shadow row at 4-aligned `d0` as packed uint2 ({d0,d0+1}, {d0+2,d0+3}).
__device__ __forceinline__ uint2 shadow_load_h4(const uint16_t* row, int d0) {
    return __ldg(reinterpret_cast<const uint2*>(row + d0));
}

/// Override two packed {row_a[d], row_b[d]} and {row_a[d+1], row_b[d+1]} MMA V fragments where either row is shadow.
__device__ __forceinline__ void shadow_patch_v_pair(const uint16_t* row_a, const uint16_t* row_b, int d0,
                                                    uint32_t& even, uint32_t& odd) {
    if (row_a == nullptr && row_b == nullptr) return;
    const uint32_t qa = __byte_perm(even, odd, 0x5410u);
    const uint32_t qb = __byte_perm(even, odd, 0x7632u);
    const uint32_t ua = row_a != nullptr ? shadow_load_h2(row_a, d0) : qa;
    const uint32_t ub = row_b != nullptr ? shadow_load_h2(row_b, d0) : qb;
    even = __byte_perm(ua, ub, 0x5410u);
    odd = __byte_perm(ua, ub, 0x7632u);
}

}  // namespace basalt::kernels
