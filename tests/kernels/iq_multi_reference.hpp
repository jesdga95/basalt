#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace iq_reference {

// The MXFP4 down rows' weights for the double reference: basalt::dequantize_mxfp4 (the host port of ggml's
// dequantize_row_mxfp4 the CPU tier uses), one 17-byte block at a time
inline std::vector<float> mxfp4_dequant_host(const uint8_t* w, int64_t rows, int64_t n) {
    std::vector<float> v((size_t) rows * n);
    for (int64_t b = 0; b < rows * (n / 32); ++b)
        basalt::dequantize_mxfp4(w + (size_t) b * 17, v.data() + (size_t) b * 32);
    return v;
}

// q8_1 blocks (fp16 scale, fp16 sum, 32 int8) back to floats
inline std::vector<double> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<double> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, &q[b * 36], 2);
        const double d = basalt::kernels::f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (int8_t) q[b * 36 + 4 + i];
    }
    return v;
}

inline bool check_iq3(const char* name, int t, int K, int N, int cols, int ld, const std::vector<uint8_t>& w,
                      const std::vector<uint8_t>& q8, const std::vector<float>& got) {
    const auto xd = dequant_q8_1(q8, cols * K);
    const auto unpack = ggml_get_type_traits(static_cast<ggml_type>(t))->to_float;
    std::vector<float> row(K);
    double abs_max = 0, rel_max = 0, num = 0, den = 0;
    for (int j = 0; j < 32; ++j) {
        const int r = j * (N - 1) / 31;
        unpack(w.data() + r * basalt::kernels::iq_row_bytes(t, K), row.data(), K);
        for (int c = 0; c < cols; ++c) {
            double dot = 0;
            for (int i = 0; i < K; ++i) dot += row[i] * xd[c * K + i];
            const double err = std::fabs(dot - got[c * ld + r]);
            num += err;
            den += std::fabs(dot);
            abs_max = std::max(abs_max, err);
            rel_max = std::max(rel_max, err / (std::fabs(dot) + 1e-30));
        }
    }
    std::printf("%s CPU reference %d x %d: max abs %.3e, max rel %.3e, L1 rel %.3e\n",
                name, N, K, abs_max, rel_max, num / den);
    return num < 1e-2 * den;
}

}  // namespace iq_reference
