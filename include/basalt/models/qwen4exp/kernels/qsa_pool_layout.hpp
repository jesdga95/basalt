#pragma once

#include <cstdint>

namespace basalt::kernels {

// Pooled keys only. Row width excludes neighboring layers in an interleaved arena.
// E4M3 describes the wire layout for interoperability, without enabling an FP8 reader.
enum class QsaPoolStorage : uint8_t { FP32, FP16, E4M3 };

struct QsaPoolLayout {
    QsaPoolStorage storage;

    constexpr uint64_t element_bytes() const {
        return storage == QsaPoolStorage::FP32 ? 4 : storage == QsaPoolStorage::FP16 ? 2 : 1;
    }
    constexpr uint64_t row_bytes(uint64_t dim) const { return dim * element_bytes(); }
    constexpr uint64_t pitch_bytes(uint64_t dim, uint64_t layers) const { return row_bytes(dim) * layers; }
    // Disjoint from the rotated KV bit (+16). Never restore across storage formats.
    constexpr int snapshot_tag() const {
        return storage == QsaPoolStorage::FP32 ? 0 : storage == QsaPoolStorage::FP16 ? 32 : 64;
    }
};

// Current FP32/FP16 kernel ABI counts 32-bit words. Only streamed FP16 is packed.
// A grouped FP32 pitch is not a storage tag. E4M3 needs an explicit format at dispatch.
#ifdef __CUDACC__
__host__ __device__
#endif
inline constexpr bool qsa_pooled_fp16(int64_t dim, int64_t stride) {
    return dim == 128 && stride == 64;
}

inline constexpr QsaPoolLayout qsa_pool_layout(int64_t dim, int64_t stride) {
    return {qsa_pooled_fp16(dim, stride) ? QsaPoolStorage::FP16 : QsaPoolStorage::FP32};
}

inline constexpr uint64_t qsa_pooled_row_bytes(int64_t dim, int64_t stride) {
    return qsa_pool_layout(dim, stride).row_bytes(dim);
}

inline constexpr uint64_t qsa_pool_pitch_bytes(uint64_t stride_words) {
    return stride_words * sizeof(float);
}

}  // namespace basalt::kernels
