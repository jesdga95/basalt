#include "matched_attention.hpp"
#include "matched_moe.hpp"
#include "matched_math.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include "vision/cpu_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <numeric>
#include <thread>

namespace basalt::models::qwen4exp {

// Same sign, pair saturation, eight FMA chains and horizontal reduction
// as ggml_vec_dot_q8_0_q8_0. Four adjacent rows share the activation load.
template<size_t width>
static void dot_four(const uint8_t* weights, const uint8_t* input, float* out) {
    __m256 acc[4]{};
    constexpr int stride = width / 32 * 34;
    auto scale = [](const uint8_t* b) {
        uint16_t h;
        std::memcpy(&h, b, 2);
        return _cvtsh_ss(h);
    };
    for (int offset = 0; offset < stride; offset += 34) {
        const auto y = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input + offset + 2));
        const float d = scale(input + offset);
        for (int r = 0; r < 4; ++r) {
            const auto* p = weights + r * stride + offset;
            const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 2));
            const auto pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(y, x));
            const auto sum = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(scale(p) * d), _mm256_cvtepi32_ps(sum), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) {
        auto a = _mm_add_ps(_mm256_extractf128_ps(acc[r], 1), _mm256_castps256_ps128(acc[r]));
        a = _mm_add_ps(a, _mm_movehl_ps(a, a));
        out[r] = _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
    }
}

template<size_t width>
static void mixer_project(const uint8_t* weights, std::span<const float, width> input, std::span<float> output) {
    // Quantize once before waking workers, then assign disjoint rows.
    constexpr size_t stride = width / 32 * 34;
    alignas(64) uint8_t activation[stride];
    const auto* traits = ggml_get_type_traits_cpu_avx2(GGML_TYPE_Q8_0);
    traits->from_float(input.data(), activation, input.size());
    static const int threads = int(std::min(6u, std::thread::hardware_concurrency()));
    vision::vision_parallel_for(int(output.size()), threads, [&](int lo, int hi) {
        int r = lo;
        for (; r + 4 <= hi; r += 4)
            dot_four<width>(weights + r * stride, activation, output.data() + r);
        for (; r < hi; ++r)
            traits->vec_dot(width, output.data() + r, 0, weights + r * stride, 0, activation, 0, 1);
        if constexpr (width == 256)
            for (int k = lo; k < hi; ++k) output[k] = matched::sigmoid(output[k]);
    });
}

void matched::mixer_down(const uint8_t* weights, std::span<const float, 8192> input, std::span<float> output) {
    mixer_project(weights, input, output);
}

void matched::mixer_gate(const uint8_t* weights, std::span<const float, 256> input, std::span<float, 8192> output) {
    mixer_project(weights, input, output);
}

MatchedMoe::MatchedMoe(const GgufModel& model, unsigned layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
    auto matrix = [&](const std::string& suffix, std::vector<uint64_t> shape, bool router = false) {
        const auto name = prefix + suffix + ".weight";
        size_t shard = 0;
        const auto* t = model.find(name, &shard);
        if (!t || t->shape != shape || !model.in_bounds(*t, shard))
            throw std::runtime_error("invalid MoE tensor " + name);
        const auto* data = model.shard(shard).tensor_data(*t);
        const auto rows = shape.size() == 1 ? 1 : shape[1];
        if (router && t->type == 0) return Matrix{data, nullptr, shape[0], rows, shape[0] * sizeof(float), ggml_type(t->type)};
        if (router || (t->type != GGML_TYPE_Q8_0 && t->type != GGML_TYPE_Q4_K &&
                       t->type != GGML_TYPE_IQ3_S && t->type != GGML_TYPE_IQ4_XS))
            throw std::runtime_error("unsupported MoE format " + name);
        const auto type = ggml_type(t->type);
        const auto* traits = ggml_get_type_traits_cpu_avx2(type);
        if (!traits || !traits->vec_dot) throw std::runtime_error("unsupported host expert dots " + name);
        const auto* activation = ggml_get_type_traits_cpu_avx2(traits->vec_dot_type);
        if (!activation || !activation->from_float ||
            ggml_row_size(traits->vec_dot_type, shape[0]) > kernels::cpu::kNativeActBytes)
            throw std::runtime_error("unsupported host expert activation " + name);
        return Matrix{data, traits, shape[0], rows, ggml_row_size(type, shape[0]), type};
    };
    auto expert = [&](bool shared) {
        auto projection = [&](const char* op, uint64_t width, uint64_t rows) {
            std::vector<uint64_t> shape{width, rows};
            if (!shared) shape.push_back(256);
            return matrix(std::string(op) + (shared ? "_shexp" : "_exps"), shape);
        };
        return Expert{projection("gate", 2048, 512), projection("up", 2048, 512), projection("down", 512, 2048)};
    };
    router_ = matrix("gate_inp", {2048, 256}, true);
    shared_gate_ = matrix("gate_inp_shexp", {2048}, true);
    routed_ = expert(false);
    shared_ = expert(true);
}

namespace {
MatchedMoe::Route route(std::span<const float, 256> logits) {
    std::array<int, 256> order;
    std::iota(order.begin(), order.end(), 0);
    for (float x : logits)
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite Qwen4 router logit");
    const float peak = *std::max_element(logits.begin(), logits.end());
    std::array<float, 256> ex;
    const double total = row_math::softmax(256, ex.data(), logits.data(), peak);
    const float inv = float(1 / total);
    auto probability = [&](int i) { return float(ex[i] * inv); };
    MatchedMoe::Route result;
    std::partial_sort(order.begin(), order.begin() + result.ids.size(), order.end(), [&](int a, int b) {
        const float x = probability(a), y = probability(b);
        return x == y ? a < b : x > y;
    });
    double sum = 0;
    for (size_t i = 0; i < result.ids.size(); ++i) {
        result.ids[i] = order[i];
        result.weights[i] = probability(order[i]);
        sum += result.weights[i];
    }
    for (auto& v : result.weights) v /= std::max(float(sum), 0x1p-14f);
    return result;
}
}  // namespace

void MatchedMoe::Matrix::project(size_t expert, const float* x, float* out, bool prefill) const {
    if (traits) {
        alignas(64) uint8_t activation[kernels::cpu::kNativeActBytes];
        ggml_get_type_traits_cpu_avx2(traits->vec_dot_type)->from_float(x, activation, width);
        const auto* base = data + expert * rows * stride;
        for (size_t r = 0; r < rows; ++r)
            traits->vec_dot(int(width), out + r, 0, base + r * stride, 0, activation, 0, 1);
        return;
    }
    // The reference uses different FMA reductions for multi-row and single-row router inputs.
    static const int threads = int(std::min(6u, std::thread::hardware_concurrency()));
    vision::vision_parallel_for(int(rows), rows == 1 ? 1 : threads, [&](int lo, int hi) {
        float row[2048];
        for (int r = lo; r < hi; ++r) {
            std::memcpy(row, data + (expert * rows + r) * stride, stride);
            out[r] = prefill ? row_math::dot<8, true>(row, x, int(width)) : row_math::dot1(row, x, int(width));
        }
    });
}

void MatchedMoe::Expert::evaluate(size_t expert, const float* x, float* out, Placement* placement) const {
    float g[512], u[512];
    const bool device = placement && placement->on_device(expert);
    auto project = [&](const Matrix& m, unsigned op, const float* input, float* output) {
        if (device) placement->project(m, expert, op, input, output);
        else m.project(expert, input, output);
    };
    project(gate, 0, x, g);
    project(up, 1, x, u);
    matched::expert_swiglu(g, u);
    project(down, 2, g, out);
}

MatchedMoe::Route MatchedMoe::forward(std::span<const float, 2048> input, std::span<float, 2048> output,
                                      bool prefill, Placement* placement, Batch* batch) const {
    std::array<float, 256> logits;
    router_.project(0, input.data(), logits.data(), prefill);
    const auto selected = route(logits);
    float gate;
    shared_gate_.project(0, input.data(), &gate);
    std::array<float, 2048> routed{};
    alignas(64) Rows results;
    // Device placement owns a single staging slot. Host projections are independent.
    static const int threads = int(std::min(9u, std::thread::hardware_concurrency()));
    // The caller runs shard zero, so a hit batch uses the session's device
    // context while pool workers execute the misses and shared expert.
    int jobs[9], count = 0;
    unsigned indices[8], hits = 0;
    const unsigned limit = batch ? batch->limit() : 0;
    for (unsigned i = 0; i < 8; ++i) {
        if (hits < limit && batch->has(selected.ids[i])) indices[hits++] = i;
        else jobs[count++] = int(i);
    }
    if (hits) {
        jobs[count] = -1;
        std::swap(jobs[0], jobs[count]);
        ++count;
    }
    jobs[count++] = 8;
    vision::vision_parallel_for(count, placement ? 1 : threads, [&](int lo, int hi) {
        for (int j = lo; j < hi; ++j) {
            const int i = jobs[j];
            if (i < 0) {
                batch->run(selected, {indices, hits}, input.data(), results);
                continue;
            }
            if (i == 8) shared_.evaluate(0, input.data(), results[i].data());
            else routed_.evaluate(selected.ids[i], input.data(), results[i].data(), placement);
        }
    });
    // Reduce in route order, independent of worker completion order.
    for (size_t i = 0; i < selected.ids.size(); ++i)
        for (size_t k = 0; k < routed.size(); ++k)
            routed[k] += selected.weights[i] * results[i][k];
    const float scale = matched::sigmoid(gate);
    for (size_t k = 0; k < output.size(); ++k)
        output[k] = routed[k] + (0.f + scale * results.back()[k]);
    return selected;
}

}  // namespace basalt::models::qwen4exp
