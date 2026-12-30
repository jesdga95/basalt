// SPDX-License-Identifier: MIT
// Reference arithmetic follows llama.cpp 761b4fd69, ggml/src/ggml-cpu/ops.cpp.
// Copyright (c) 2023-2026 The ggml authors. See THIRD_PARTY_LICENSES for the MIT license.
#include "matched_attention.hpp"
#include "matched_math.hpp"

#include <algorithm>
#include <immintrin.h>
#include <stdexcept>

namespace basalt::models::qwen4exp::matched {
namespace {
void normalize(float* x, const float* gamma, int n) {
    const float scale = scale1(x, n);
    for (int i = 0; i < n; ++i) x[i] = x[i] * scale * gamma[i];
}

void rotate(float* x, const float* gamma, int position, const int32_t* coords, int width = 256) {
    normalize(x, gamma, width);
    // Text shares a single position across rotary sections.
    float angles[3] = {float(position), float(position), float(position)};
    if (coords) for (int i = 0; i < 3; ++i) angles[i] = float(coords[i]);
    const float step = std::pow(1e7f, -1.f / 32);
    for (int j = 0; j < 32; ++j) {
        const float theta = angles[j % 3];
        const float a = x[j], b = x[j + 32], c = std::cos(theta), s = std::sin(theta);
        x[j] = std::fma(a, c, -b * s);
        x[j + 32] = std::fma(a, s, b * c);
        for (auto& angle : angles) angle *= step;
    }
}
}  // namespace

// Same polynomial and explicit rounding points as row_math::exp. For
// overflow, underflow and NaNs keep its scalar split-scale path.
void silu_channels(float* x, int size) {
    if (size <= 0 || size % 8) throw std::invalid_argument("SiLU width must be a positive multiple of eight");
    const auto splat = [](float v) { return _mm256_set1_ps(v); };
    const auto one = splat(1.f);
    for (int i = 0; i < size; i += 8) {
        const auto v = _mm256_loadu_ps(x + i);
        const auto a = _mm256_sub_ps(_mm256_setzero_ps(), v);
        const auto bias = splat(0x1.8p23f);
        const auto n = _mm256_sub_ps(_mm256_fmadd_ps(a, splat(0x1.715476p+0f), bias), bias);
        const auto magnitude = _mm256_andnot_ps(splat(-0.f), n);
        if (_mm256_movemask_ps(_mm256_cmp_ps(magnitude, splat(126.f), _CMP_NLE_UQ))) {
            silu(8, x + i, x + i);
            continue;
        }
        const auto b = _mm256_fnmadd_ps(n, splat(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, splat(0x1.62e4p-1f), a));
        const auto u = _mm256_mul_ps(b, b);
        const auto p = _mm256_fmadd_ps(splat(0x1.0e4020p-7f), b, splat(0x1.573e2ep-5f));
        const auto q = _mm256_fmadd_ps(splat(0x1.555e66p-3f), b, splat(0x1.fffdb6p-2f));
        const auto j = _mm256_fmadd_ps(_mm256_fmadd_ps(p, u, q), u, _mm256_mul_ps(splat(0x1.ffffecp-1f), b));
        const auto exponent = _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127));
        const auto k = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
        const auto e = _mm256_fmadd_ps(j, k, k);
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
}

// Round activations to BF16 before applying the reference's matrix or
// vector reduction order. Each BF16 product is exact in FP32.
void project_index(const float* input, const float* weights, float* result, int rows, bool prefill) {
    float rounded[2048];
    for (int i = 0; i < 2048; ++i) {
        const auto bits = std::bit_cast<uint32_t>(input[i]);
        rounded[i] = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
    for (int r = 0; r < rows; ++r)
        result[r] = prefill ? row_math::dot<8, true>(rounded, weights + r * 2048)
                            : row_math::dot<32, true>(rounded, weights + r * 2048);
}

void Index::append(const float* input, int position, const int32_t* coords, bool prefill) {
    if (pooled.empty()) return;
    float raw[128];
    project_index(input, wk.data(), raw, 128, prefill);
    if (position % 4 == 0) {
        // A new block (including position zero after reset) replaces stale state.
        for (int j = 0; j < 3; ++j) tail.origin[j] = coords ? coords[j] : position;
        std::copy_n(raw, 128, tail.sum.begin());
    } else {
        for (int j = 0; j < 128; ++j) tail.sum[j] += raw[j];
    }
    if (position % 4 == 3) {
        auto* key = pooled.data() + position / 4 * 128;
        for (int j = 0; j < 128; ++j) key[j] = tail.sum[j] * 0.25f;
        rotate(key, kn.data(), position - 3, tail.origin.data(), 128);
    }
}

BlockMask select_blocks(const float* keys, const float* query, int cells) {
    const int blocks = cells / 4;
    constexpr int budget = 2048 / 4;
    if (blocks <= budget) return {};
    struct Score { float score; int id; };
    std::vector<Score> rank(blocks);
    const float head_scale = 1.f / std::sqrt(128.f);
    for (int b = 0; b < blocks; ++b) {
        float score = 0;
        // Apply each head's scale before ranking to retain the reference's
        // FP32 cutoff order when two block scores are close.
        for (int h = 0; h < 4; ++h)
            score = std::fma(std::max(0.f, dot1(keys + b * 128, query + h * 128, 128)), head_scale, score);
        rank[b] = {score, b};
    }
    std::nth_element(rank.begin(), rank.begin() + budget, rank.end(), [](Score a, Score b) {
        return a.score != b.score ? a.score > b.score : a.id < b.id;
    });
    BlockMask mask(blocks + 1);
    for (int b = 0; b < budget; ++b) mask[rank[b].id] = 1;
    mask.back() = 1;  // incomplete tail, never ranked
    return mask;
}

BlockMask Index::select(const float* input, int position, const int32_t* coords, bool prefill) const {
    if (position + 1 < 2052) return {};
    float query[512];
    project_index(input, wq.data(), query, 512, prefill);
    for (int h = 0; h < 4; ++h) rotate(query + h * 128, qn.data(), position, coords, 128);
    return select_blocks(pooled.data(), query, position + 1);
}


void append_kv(const float* kv, float* cache, int position, const float* kn, const int32_t* coords, int context) {
    if (position < 0 || position >= context) throw std::out_of_range("QSA replay exceeds context");
    auto* keys = cache + 512 * position;
    std::copy_n(kv, 512, keys);
    for (int h = 0; h < 2; ++h) rotate(keys + 256 * h, kn, position, coords);
    for (int j = 0; j < 512; ++j) {
        float* dst = cache + (512 + j) * context + position;
        // Decode reads to a 32-lane boundary, even after a session reset.
        if (position % 32 == 0) std::fill_n(dst, 32, 0.f);
        *dst = kv[512 + j];
    }
}

void attend(float* query, const float* cache, float* output, int position, const float* qn, bool prefill,
            const int32_t* coords, int context, const BlockMask& mask) {
    if (position < 0 || position >= context) throw std::out_of_range("QSA replay exceeds context");
    // Keep the original row order for both dense and sparse probability reductions.
    const int n = (position / 256 + 1) * 256;
    float scores[max_context], probabilities[max_context];
    for (int h = 0; h < 16; ++h) {
        float* q = query + 512 * h;
        rotate(q, qn, position, coords);
        const int group = h / 8 * 256;
        float peak = -std::numeric_limits<float>::infinity();
        for (int t = 0; t <= position; ++t) {
            if (!mask.empty() && !mask[t / 4]) {
                scores[t] = -std::numeric_limits<float>::infinity();
                continue;
            }
            scores[t] = dot1(cache + 512 * t + group, q, 256) * 0.0625f;
            peak = std::max(peak, scores[t]);
        }
        std::fill(scores + position + 1, scores + n, -std::numeric_limits<float>::infinity());
        const float inv = float(1. / row_math::softmax(n, probabilities, scores, peak));
        for (int t = 0; t <= position; ++t) probabilities[t] *= inv;

        // All later values and masked probabilities are zero. Keep the
        // complete final 32-lane group to preserve the decode reduction.
        const int visible = (position / 32 + 1) * 32;
        for (int j = 0; j < 256; ++j) {
            const float* values = cache + (512 + group + j) * context;
            const float z = prefill ? row_math::dot<8, true>(values, probabilities, position + 1)
                                    : dot1(values, probabilities, visible);
            output[h * 256 + j] = z * sigmoid(q[256 + j]);
        }
    }
}

void update(float* k, float* q, const float* v, std::size_t position, const float* kn, const float* qn,
            const float* cn, const float* filter, float* history) {
    constexpr int width = 2048;
    constexpr int channels = 4 * width;
    float gated[width];
    const std::size_t slot = position % 9;
    for (int h = 0; h < channels; h += width) {
        normalize(k + h, kn + h, width);
        normalize(q + h, qn + h, width);
        double dot = 0;
        for (int j = h; j < h + width; ++j) dot += q[j] * k[j];
        const float s = float(dot) * (1.f / std::sqrt(float(width)));
        const float z = s == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(s), 1e-6f)), s);
        const float gate = sigmoid(z);
        for (int j = 0; j < width; ++j) k[h + j] = gated[j] = gate * v[j];
        normalize(gated, cn + h, width);
        for (int j = 0; j < width; ++j) {
            const int c = h + j;
            // Read all three dilated taps before replacing the oldest history entry.
            float conv = 0;
            for (int b = 0; b < 3; ++b)
                conv = std::fma(history[((slot + 3 * b) % 9) * channels + c], filter[c * 4 + b], conv);
            q[c] = std::fma(gated[j], filter[c * 4 + 3], conv);
            history[slot * channels + c] = gated[j];
        }
    }
    silu_channels(q);
}

}  // namespace basalt::models::qwen4exp::matched
