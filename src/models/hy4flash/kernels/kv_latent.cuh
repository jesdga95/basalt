// Shared sparse latent decoding for target attention and the draft cache gather.
#pragma once

#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/models/hy4flash/kv_row.hpp"

namespace basalt::models::hy4flash {

template <KvRow F>
struct KvLatent {
    static_assert(F == KvRow::Int8 || F == KvRow::Nvfp4);
    static constexpr bool int8 = F == KvRow::Int8;
    static constexpr int bits = int8 ? 8 : 4;
    static constexpr int scales = 512 * bits / 8;
    static constexpr int bytes = kv_row_bytes(F);
    static constexpr int rope = bytes - 64 * 2;

    static __device__ __forceinline__ float scale(const uint8_t* row, int i) {
        if constexpr (int8) return reinterpret_cast<const float*>(row + scales)[i / 32];
        else return basalt::kernels::kv4_e4m3_value(row[scales + i / 16]);
    }
    static __device__ __forceinline__ float decode(uint32_t code, float s) {
        if constexpr (int8) return static_cast<int8_t>(code) * s;
        else return basalt::kernels::kv4_e2m1_value14(code & 15u) * (16384.f * s);
    }
};

template <KvRow F>
__device__ __forceinline__ float kv_latent_value(const uint8_t* row, int i) {
    using K = KvLatent<F>;
    if (i >= 512) return __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(row + K::rope)[i - 512] << 16);
    const uint32_t code = row[i * K::bits / 8] >> ((i * K::bits) & 7);
    return K::decode(code, K::scale(row, i));
}

}  // namespace basalt::models::hy4flash
