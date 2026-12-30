#pragma once

#include "basalt/artifact/dequant.hpp"
#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <span>

namespace qwen4_reference {

struct Moe {
    std::array<int, 256> ids;
    std::array<double, 8> weights;
    std::vector<double> output = std::vector<double>(2048);

    Moe(const basalt::GgufModel& model, unsigned layer, std::span<const float, 2048> input) {
        auto project = [&](const std::string& op, const auto& x, size_t expert = 0) {
            const auto name = "blk." + std::to_string(layer) + ".ffn_" + op + ".weight";
            size_t shard = 0;
            const auto* t = model.find(name, &shard);
            if (!t || !model.in_bounds(*t, shard) || t->shape.front() != x.size())
                throw std::runtime_error("invalid MoE reference matrix " + name);
            const size_t n = t->shape.size() > 1 ? t->shape[1] : 1;
            const size_t stride = basalt::tensor_payload_bytes(*t) / (t->elements() / x.size());
            const auto* data = model.shard(shard).tensor_data(*t) + n * stride * expert;
            std::vector<double> result(n);
            std::vector<float> row(x.size());
            for (auto& y : result) {
                if (!t->type) std::memcpy(row.data(), data, stride);
                else if (t->type == 21) ggml_get_type_traits(GGML_TYPE_IQ3_S)->to_float(data, row.data(), x.size());
                else {
                    int elems, bytes;
                    if (!basalt::block_geometry(*t, elems, bytes)) throw std::runtime_error("unknown MoE format");
                    auto decode = t->type == 8 ? basalt::dequantize_q8_0 :
                                  t->type == 12 ? basalt::dequantize_q4_K : basalt::dequantize_iq4_xs;
                    for (size_t b = 0; b < stride / bytes; ++b) decode(data + b * bytes, row.data() + b * elems);
                }
                for (size_t i = 0; i < row.size(); ++i) y += double(row[i]) * x[i];
                data += stride;
            }
            return result;
        };
        const auto logits = project("gate_inp", input);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
        double sum = 0;
        for (size_t i = 0; i < weights.size(); ++i) sum += (weights[i] = std::exp(logits[ids[i]] - logits[ids[0]]));
        for (double& w : weights) w /= sum;
        auto fp16 = [](double x) { return basalt::fp16_to_fp32(ggml_fp32_to_fp16(float(x))); };
        std::array<float, 2048> x;
        std::transform(input.begin(), input.end(), x.begin(), fp16);
        for (size_t i = 0; i <= 8; ++i) {
            const auto expert = i == 8 ? 0 : ids[i];
            const std::string kind = i == 8 ? "_shexp" : "_exps";
            const auto gate = project("gate" + kind, x, expert);
            auto up = project("up" + kind, x, expert);
            for (size_t j = 0; j < up.size(); ++j)
                up[j] = fp16(up[j] * gate[j] / (1 + std::exp(-gate[j])));
            auto down = project("down" + kind, up, expert);
            double weight = i == 8 ? 1 / (1 + std::exp(-project("gate_inp_shexp", input)[0])) : weights[i];
            for (size_t j = 0; j < output.size(); ++j) output[j] += down[j] * weight;
        }
    }
};

}  // namespace qwen4_reference
