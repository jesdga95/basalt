// src/models/dory2/matrix.hpp - a linear layer's weights as stored: BF16, NVFP4 or MXFP8 (ggml types). No CUDA.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::dory2 {

inline constexpr int kTypeF32 = 0;      ///< GGML type id of the vectors and the conv
inline constexpr int kTypeBf16 = 30;    ///< GGML type id of BF16 matrices
inline constexpr int kTypeMxfp8 = 46;   ///< ggml blocks of 128 values, 132 bytes: four exponent bytes d[s], then qs[128] E4M3;
                                        ///< value 32 s + j is qs[32 s + j] * 2^(d[s] - 127)
inline constexpr int kTypeNvfp4 = 40;   ///< ggml blocks of 64 values, 36 bytes: four E4M3 scale bytes d[s], then qs[32] E2M1; value
                                        ///< 16 s + j is d[s] times the low (j < 8) or high nibble of qs[8 s + j % 8]
inline constexpr int kTypeNvfp4Planes = 45;   ///< the same values in the window GEMM's planes, on the device only
inline constexpr int kTypeMxfp8Planes = 47;   ///< the same values in the window GEMM's MXFP8 planes (E4M3 codes, then bf16
                                              ///< scales per 32 values), on the device only

/// Bytes of a matrix; 0 when the type is neither or n_in is not a whole number of blocks.
inline size_t packed_bytes(int type, int64_t n_in, int64_t n_out) {
    const int64_t values = type == kTypeNvfp4 ? 64 : type == kTypeMxfp8 ? 128 : 0, bytes = type == kTypeNvfp4 ? 36 : 132;
    return values && n_in > 0 && n_out > 0 && n_in % values == 0 ? (size_t) (n_in / values * bytes * n_out) : 0;
}

/// A matrix [n_out][n_in] on the host or the device. The value of w[r][i] is decoded times `scale` (NVFP4 only: its
/// matrix scale; 1 otherwise).
struct Matrix {
    const void* w = nullptr;
    int type = kTypeBf16;
    float scale = 1.0f;
    const float* scale_dev = nullptr;   ///< the same scale in device memory, for the products; null when 1
    explicit operator bool() const { return w != nullptr; }
};

/// out[0..n_in) = row `row` of m, decoded to F32.
void decode_row(const Matrix& m, int64_t n_in, int64_t row, float* out);

}  // namespace basalt::models::dory2
