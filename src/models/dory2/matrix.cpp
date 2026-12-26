// src/models/dory2/matrix.cpp - decodes matrix rows to F32 (see matrix.hpp).
#include "models/dory2/matrix.hpp"

#include "basalt/artifact/dequant.hpp"

#include <cstring>

namespace basalt::models::dory2 {

void decode_row(const Matrix& m, int64_t n_in, int64_t row, float* out) {
    if (m.type == kTypeBf16) {
        const uint16_t* w = static_cast<const uint16_t*>(m.w) + row * n_in;
        for (int64_t i = 0; i < n_in; ++i) {
            const uint32_t u = (uint32_t) w[i] << 16;
            std::memcpy(out + i, &u, sizeof(float));
        }
        return;
    }
    const bool nvfp4 = m.type == kTypeNvfp4;
    const int64_t values = nvfp4 ? 64 : 128, bytes = nvfp4 ? 36 : 132;
    const uint8_t* w = static_cast<const uint8_t*>(m.w) + row * (n_in / values * bytes);
    for (int64_t b = 0; b < n_in / values; ++b) {
        if (nvfp4) dequantize_nvfp4(w + b * bytes, out + b * values);
        else dequantize_mxfp8(w + b * bytes, out + b * values);
    }
    for (int64_t i = 0; i < n_in; ++i) out[i] *= m.scale;
}

}  // namespace basalt::models::dory2
