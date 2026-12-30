// src/vision/preprocess_internal.hpp - internal bicubic taps and the resampling kernels for each ISA.
#pragma once

#include "basalt/platform/compiler.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::vision::detail {

inline constexpr int kBicubicBits = Taps::kBits;
// Reconstruct the same centered 4:2:0 chroma samples as the JPEG file decoder.
std::vector<uint8_t> jpeg_nv12_rgb(int width, int height, const uint8_t* y, int y_stride,
                                   const uint8_t* uv, int uv_stride);


// The bicubic taps (a = -0.5) from `in` to `out` samples.
Taps make_taps(int in, int out);

void resample_x_scalar(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t);
void resample_y_scalar(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t);
void resample_y_row_ring_scalar(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                                const int32_t* k, uint8_t* dst_row, size_t row_bytes);

#if defined(BASALT_ARCH_X86)
void resample_x_avx2(const uint8_t* src, uint8_t* dst, int iw, int ih, int ow, const Taps& t);
void resample_y_avx2(const uint8_t* src, uint8_t* dst, int iw, int oh, const Taps& t);
void resample_y_row_ring_avx2(const uint8_t* ring, int ring_cap, int start_slot, int cnt,
                              const int32_t* k, uint8_t* dst_row, size_t row_bytes);
#endif

}  // namespace basalt::vision::detail
