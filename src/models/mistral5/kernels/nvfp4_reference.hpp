// FP64 host reference shared by the two sparse attention parity tests.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

namespace basalt::models::mistral5 {
inline double e2m1(uint8_t c) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}

inline void hadamard256(double* v) {
    for (int h = 1; h < kSdsaHeadDim; h <<= 1)
        for (int i = 0; i < kSdsaHeadDim; i += 2 * h)
            for (int j = 0; j < h; ++j) {
                const double a = v[i + j], b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
    for (int i = 0; i < kSdsaHeadDim; ++i) v[i] *= 0.0625;
}

}  // namespace basalt::models::mistral5
