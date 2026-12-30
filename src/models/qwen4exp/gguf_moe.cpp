#include "basalt/models/qwen4exp/gguf_moe.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace basalt::models::qwen4exp {
namespace {
float half(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }
}

GgufMoe::GgufMoe(const GgufModel& model, unsigned layer) {
    const auto prefix = "blk." + std::to_string(layer) + ".ffn_";
    auto matrix = [&](const std::string& suffix, std::vector<uint64_t> shape, bool router = false) {
        const auto name = prefix + suffix + ".weight";
        size_t shard = 0;
        const auto* t = model.find(name, &shard);
        if (!t || t->shape != shape || !model.in_bounds(*t, shard))
            throw std::runtime_error("invalid MoE tensor " + name);
        const auto* data = model.shard(shard).tensor_data(*t);
        const auto rows = shape.size() == 1 ? 1 : shape[1];
        if (router && t->type == 0) return Matrix{data, nullptr, shape[0], rows, shape[0] * sizeof(float)};
        if (router || (t->type != 8 && t->type != 12 && t->type != 21 && t->type != 23))
            throw std::runtime_error("unsupported MoE format " + name);
        const auto type = ggml_type(t->type);
        return Matrix{data, ggml_get_type_traits(type)->to_float, shape[0], rows, ggml_row_size(type, shape[0])};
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

GgufMoe::Route GgufMoe::route(std::span<const float, 256> logits) {
    std::array<int, 256> order;
    std::iota(order.begin(), order.end(), 0);
    const float peak = *std::max_element(logits.begin(), logits.end());
    std::array<double, 256> ex;
    double total = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) throw std::runtime_error("nonfinite Qwen4 router logit");
        total += (ex[i] = std::exp(double(logits[i]) - peak));
    }
    const float inv = float(1 / total);
    auto probability = [&](int i) { return float(ex[i] * inv); };
    Route result;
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
    for (auto& v : result.weights) v = float(v / std::max(sum, 0x1p-14));
    return result;
}

void GgufMoe::Matrix::project(size_t expert, const float* x, float* out) const {
    float row[2048];
    for (size_t r = 0; r < rows; ++r) {
        const auto* src = data + (expert * rows + r) * stride;
        if (decode) decode(src, row, int64_t(width));
        else std::memcpy(row, src, stride);
        double sum = 0;
        for (size_t k = 0; k < width; ++k) sum += double(row[k]) * x[k];
        out[r] = float(sum);
    }
}

void GgufMoe::Expert::add(size_t expert, const float* x, float weight, float* out) const {
    float g[512], u[512], y[2048];
    gate.project(expert, x, g);
    up.project(expert, x, u);
    for (int k = 0; k < 512; ++k) g[k] = half(g[k] / (1 + std::exp(-g[k])) * u[k]);
    down.project(expert, g, y);
    for (int k = 0; k < 2048; ++k) out[k] += weight * y[k];
}

std::array<float, 256> GgufMoe::logits(std::span<const float, 2048> input) const {
    std::array<float, 256> result;
    router_.project(0, input.data(), result.data());
    return result;
}

GgufMoe::Route GgufMoe::experts(std::span<const float, 2048> input, std::span<float, 2048> output,
                                std::span<float, 2048> shared) const {
    float x[2048];
    const auto selected = route(logits(input));
    std::transform(input.begin(), input.end(), x, half);
    std::fill(output.begin(), output.end(), 0);
    for (size_t i = 0; i < selected.ids.size(); ++i)
        routed_.add(selected.ids[i], x, selected.weights[i], output.data());
    float gate;
    shared_gate_.project(0, input.data(), &gate);
    shared_.add(0, x, 1 / (1 + std::exp(-gate)), shared.data());
    return selected;
}

GgufMoe::Route GgufMoe::forward(std::span<const float, 2048> input, std::span<float, 2048> output) const {
    return experts(input, output, output);
}

}  // namespace basalt::models::qwen4exp
