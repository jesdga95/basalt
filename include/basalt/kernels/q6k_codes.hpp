// Shared by the Q6_K matrix-vector dots and the prompt tile loader.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

/// Subtract 32 from four unpacked Q6_K bytes. Each code is at most 63, so adding
/// 96 cannot carry into the next byte. Toggling the high bit then subtracts 128.
__host__ __device__ constexpr uint32_t q6k_center_bytes(uint32_t codes) {
    return (codes + 0x60606060u) ^ 0x80808080u;
}
