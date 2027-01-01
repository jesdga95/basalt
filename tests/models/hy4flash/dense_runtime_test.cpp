// Focused mixed dense row tests; build with ggml_quants (no model load).
#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include "models/hy4flash/dense_rows.hpp"

int main() {
    using namespace basalt::models::hy4flash::dense;
    if (output_bytes(8, 3072, 120832, 394395648) != 394395648 ||
        output_bytes(30, 3072, 120832, 3072ull * 120832 * 2) != 394395648) return 8;
    if (output_bytes(8, 4096, 3, 128 * 34 * 3) != 128 * 34 * 3 ||
        output_bytes(30, 4096, 3, 4096 * 2 * 3) != 128 * 34 * 3 ||
        output_bytes(14, 4096, 3, 16 * 210 * 3) || output_bytes(8, 4095, 3, 100) ||
        output_bytes(8, 4096, 3, 128 * 34 * 3 - 1)) return 7;
    constexpr int E = 3072, V = 3;
    const size_t rb = embedding_row_bytes(14, E);
    if (rb != 12 * 210 || embedding_row_bytes(14, E - 1) || embedding_row_bytes(9, E) ||
        embedding_row_bytes(-1, E) || embedding_row_bytes(14, 0)) return 1;
    std::vector<float> src(E * V), out(E), ref(E);
    for (size_t i = 0; i < src.size(); ++i) src[i] = std::sin(float(i) * 0.17f) * 2.0f;
    std::vector<uint8_t> data(rb * V);
    const auto* tr = ggml_get_type_traits(GGML_TYPE_Q6_K);
    tr->from_float_ref(src.data(), data.data(), E * V);
    for (int t = V - 1; t >= 0; --t) {
        if (!embedding_row(14, E, t, data.data(), data.size(), out.data())) return 2;
        for (int b = 0; b < E / 256; ++b)
            basalt::dequantize_q6_K(data.data() + t * rb + b * 210, ref.data() + b * 256);
        for (int i = 0; i < E; ++i) if (out[i] != ref[i]) return 3;
    }
    if (embedding_row(14, E, V, data.data(), data.size(), out.data()) ||
        embedding_row(14, E, -1, data.data(), data.size(), out.data()) ||
        embedding_row(14, E, 0, data.data(), rb - 1, out.data())) return 4;
    for (int type : {8, 30}) {
        const size_t row = embedding_row_bytes(type, 256);
        std::vector<uint8_t> bytes(row);
        if (type == 8) ggml_get_type_traits(GGML_TYPE_Q8_0)->from_float_ref(src.data(), bytes.data(), 256);
        else for (int i = 0; i < 256; ++i) {
            const uint16_t v = uint16_t(0x3f00 + i);
            std::memcpy(bytes.data() + 2 * i, &v, 2);
        }
        if (!embedding_row(type, 256, 0, bytes.data(), bytes.size(), out.data())) return 5;
        if (type == 8) for (int b = 0; b < 8; ++b) basalt::dequantize_q8_0(bytes.data() + b * 34, ref.data() + b * 32);
        else basalt::dequantize_bf16(bytes.data(), ref.data(), 256);
        for (int i = 0; i < 256; ++i) if (out[i] != ref[i]) return 6;
    }
    std::puts("PASS embedding Q6_K independent reference, Q8_0/BF16 regression, invalid rows");
    return 0;
}
