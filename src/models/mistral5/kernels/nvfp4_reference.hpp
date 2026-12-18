// FP64 host reference shared by the two sparse attention parity tests.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5 {
inline double e2m1(uint8_t c) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) ? -kMag[c & 7u] : kMag[c & 7u];
}

template <typename E4M3>
inline double kv_nvfp4_host(const uint8_t* row, int part, int i, E4M3 decode_e4m3) {
    const uint8_t b = row[part * (kSdsaHeadDim / 2) + (i >> 1)];
    const uint8_t c = (i & 1) ? (uint8_t) (b >> 4) : (uint8_t) (b & 15u);
    return e2m1(c) * (double) decode_e4m3(row[kSdsaHeadDim + part * (kSdsaHeadDim / 16) + (i >> 4)]);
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

template <typename E4M3>
inline double kv_row_host(const uint8_t* row, int part, int i, KvFmt f, E4M3 decode_e4m3) {
    if (f == KvFmt::Nvfp4) return kv_nvfp4_host(row, part, i, decode_e4m3);
    float s;
    std::memcpy(&s, row + 2 * kSdsaHeadDim + 4 * (part * 2 + (i >> 7)), 4);
    const uint8_t c = row[part * 256 + i];
    return (f == KvFmt::Fp8 ? decode_e4m3(c) : (float) (int8_t) c) * (double) s;
}

template <typename E4M3>
inline double kv_store_max_err(const std::vector<float>& kv, const std::vector<uint8_t>& rows, int P, int64_t ld,
                               KvFmt fmt, E4M3 decode_e4m3) {
    constexpr int D = kSdsaHeadDim;
    double qerr = 0;
    for (int p = 0; p < P; ++p)
        for (int part = 0; part < 2; ++part) {
            double refv[D];
            for (int i = 0; i < D; ++i) refv[i] = kv[(size_t) p * ld + part * D + i];
            if (fmt == KvFmt::Nvfp4) hadamard256(refv);
            const uint8_t* row = rows.data() + (size_t) p * kv_row_bytes(fmt);
            for (int i = 0; i < D; ++i) qerr = std::max(qerr, std::fabs(kv_row_host(row, part, i, fmt, decode_e4m3) - refv[i]));
        }
    return qerr;
}

template <typename E4M3, typename Bf16Round>
inline std::vector<double> sdsa_attend_host_ref(const std::vector<float>& q, const std::vector<uint8_t>& rows,
                                                const std::vector<int32_t>& qpos, const std::vector<int32_t>& sel,
                                                int R, int heads, int topk, float scale, KvFmt fmt,
                                                E4M3 decode_e4m3, Bf16Round round_bf16) {
    constexpr int D = kSdsaHeadDim;
    std::vector<double> oref((size_t) R * heads * D);
    for (int r = 0; r < R; ++r) {
        std::vector<int> keys;
        if (qpos[r] + 1 > topk) keys.assign(sel.begin() + (size_t) r * topk, sel.begin() + (size_t) (r + 1) * topk);
        else for (int k = 0; k <= qpos[r]; ++k) keys.push_back(k);
        for (int h = 0; h < heads; ++h) {
            double qv[D];
            for (int i = 0; i < D; ++i) qv[i] = q[((size_t) r * heads + h) * D + i];
            if (fmt == KvFmt::Nvfp4) hadamard256(qv);
            for (int i = 0; i < D; ++i) qv[i] = round_bf16((float) qv[i]);
            std::vector<double> sc(keys.size());
            double mx = -1e300;
            for (size_t j = 0; j < keys.size(); ++j) {
                const uint8_t* row = rows.data() + (size_t) keys[j] * kv_row_bytes(fmt);
                double d = 0;
                for (int i = 0; i < D; ++i) d += qv[i] * kv_row_host(row, 0, i, fmt, decode_e4m3);
                mx = std::max(mx, sc[j] = d * scale);
            }
            double sum = 0;
            for (double& v : sc) sum += (v = std::exp(v - mx));
            double ov[D];
            for (int i = 0; i < D; ++i) {
                double a = 0;
                for (size_t j = 0; j < keys.size(); ++j)
                    a += sc[j] * kv_row_host(rows.data() + (size_t) keys[j] * kv_row_bytes(fmt), 1, i, fmt, decode_e4m3);
                ov[i] = a / sum;
            }
            if (fmt == KvFmt::Nvfp4) hadamard256(ov);
            for (int i = 0; i < D; ++i) oref[((size_t) r * heads + h) * D + i] = ov[i];
        }
    }
    return oref;
}

template <typename E4M3, typename Bf16Decode>
inline void decode_kv_vec(const uint8_t* row, int part, KvFmt fmt, double out_v[kSdsaHeadDim],
                          E4M3 decode_e4m3, Bf16Decode decode_bf16) {
    if (fmt == KvFmt::Bf16) {
        const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
        for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) decode_bf16(bp[d]);
    } else if (fmt == KvFmt::Nvfp4) {
        for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = kv_nvfp4_host(row, part, d, decode_e4m3);
        hadamard256(out_v);
    } else {
        float sc[4];
        std::memcpy(sc, row + 2 * kSdsaHeadDim, sizeof(sc));
        for (int g = 0; g < 2; ++g) {
            const double s = (double) sc[part * 2 + g];
            for (int i = 0; i < 128; ++i) {
                const int d = g * 128 + i;
                const uint8_t c = row[part * kSdsaHeadDim + d];
                out_v[d] = (fmt == KvFmt::Fp8 ? (double) decode_e4m3(c) : (double) (int8_t) c) * s;
            }
        }
    }
}

}  // namespace basalt::models::mistral5
