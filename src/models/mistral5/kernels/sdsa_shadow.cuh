// src/models/mistral5/kernels/sdsa_shadow.cuh - device helpers for the BF16 shadow KV cache (sink + rolling tail ring)
// shared between sdsa_store.cu and sdsa_attend.cuh.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::models::mistral5 {
namespace {

__device__ __forceinline__ uint16_t float_to_bf16_bits(float x) {
    const uint32_t u = __float_as_uint(x);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Resolve `key` for query `q_pos` to its 1,024-byte BF16 shadow row, or nullptr to read the quantized cache.
// Precedence: sink [0..sink_n), then current prompt chunk [chunk_pos0..), then valid suffix [tail_valid..) of tail ring.
__device__ __forceinline__ const uint8_t* shadow_row_ptr(const SdsaShadow& sh, const uint8_t* buf, int32_t key,
                                                         int32_t q_pos, int32_t tail_valid) {
    if (!buf) return nullptr;
    if (key < sh.sink_n) return buf + (size_t) key * kShadowRowBytes;
    if (sh.tail_n > 0 && key > q_pos - sh.tail_n) {
        if (sh.chunk && key >= sh.chunk_pos0)
            return sh.chunk + (size_t) (key - sh.chunk_pos0) * kShadowRowBytes;
        if (key >= tail_valid)
            return buf + (size_t) (sh.sink_n + (key & sh.tail_mask)) * kShadowRowBytes;
    }
    return nullptr;
}

struct RawTileShadow {
    uint4 a0, a0b, a1, a1b;
    bool s0, s1;
};

}  // namespace
}  // namespace basalt::models::mistral5
