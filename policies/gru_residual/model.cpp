#include "model.hpp"

#include <fstream>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace basalt::policy::gru_residual {
namespace {

uint32_t word32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

uint64_t word64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-std::clamp(x, -30.0f, 30.0f)));
}

float dot(const float* a, const float* b, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

struct TensorSpec {
    const char* name;
    std::vector<size_t> shape;
    std::vector<float>* output;
    bool seen = false;
};

bool read_file(const std::string& path, std::vector<uint8_t>& raw, std::string& err) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        err = "recurrent expert model: cannot open " + path;
        return false;
    }
    const std::streamoff bytes = file.tellg();
    if (bytes < 1 || bytes > 64 * 1024 * 1024) {
        err = "recurrent expert model: invalid file size";
        return false;
    }
    raw.resize((size_t) bytes);
    file.seekg(0);
    if (!file.read((char*) raw.data(), bytes)) {
        err = "recurrent expert model: cannot read " + path;
        return false;
    }
    return true;
}

}  // namespace

bool RecurrentReuseModel::load(const std::string& path, int layers, int experts, std::string& err) {
    std::vector<uint8_t> raw;
    if (!read_file(path, raw, err)) return false;
    router_scores_ = false;
    raw_bias_features_ = false;
    fixed_router_features_ = false;
    context_ = residual_ = true;
    residual_scale_ = 0;
    router_reuse_.clear();
    router_next_.clear();
    router_mean_.clear();
    router_std_.clear();
    router_features_.clear();
    probability_.clear();
    if (layers < 2 || experts < 1) {
        err = "recurrent expert model: invalid geometry";
        return false;
    }
    constexpr size_t header_bytes = 44, tensor_header_bytes = 16;
    if (raw.size() < header_bytes || std::memcmp(raw.data(), "BSTGRU01", 8) != 0) {
        err = "recurrent expert model: bad header";
        return false;
    }
    const uint32_t version = word32(raw.data() + 8), nl = word32(raw.data() + 12), ne = word32(raw.data() + 16);
    const uint32_t width = word32(raw.data() + 20), hidden = word32(raw.data() + 24), horizons = word32(raw.data() + 28);
    const uint32_t tensors = word32(raw.data() + 32);
    if (version != 6 || nl != (uint32_t) layers || ne != (uint32_t) experts || width < 1 || hidden < 1 || horizons != 4 ||
        word64(raw.data() + 36) != raw.size()) {
        err = "recurrent expert model: incompatible version, geometry, horizons or file size";
        return false;
    }
    const bool score_inputs = false;
    const size_t d = width, h = hidden, l = (size_t) layers, e = (size_t) experts,
                 input = (context_ ? 4 : score_inputs ? 3 : 2) * d;
    const size_t query_input = h + (context_ ? 5 : 3) * d;
    std::vector<TensorSpec> specs;
    auto tensor = [&](const char* name, std::vector<size_t> shape, std::vector<float>* output) {
        specs.push_back({name, std::move(shape), output});
    };
    tensor("expert_embedding.weight", {e, d}, &expert_);
    tensor("gru.bias_hh", {3 * h}, &bhh_);
    tensor("gru.bias_ih", {3 * h}, &bih_);
    tensor("gru.weight_hh", {3 * h, h}, &whh_);
    tensor("gru.weight_ih", {3 * h, input}, &wih_);
    tensor("horizon_embedding.weight", {4, d}, &horizon_);
    tensor("initial_hidden", {l, h}, &initial_);
    tensor("layer_embedding.weight", {l, d}, &layer_);
    tensor("mode_embedding.weight", {2, d}, nullptr);
    tensor("next_bias", {2, l, e}, nullptr);
    tensor("next_query.bias", {d}, nullptr);
    tensor("next_query.weight", {d, query_input}, nullptr);
    tensor("reuse_bias", {4, l, e}, &reuse_bias_);
    tensor("reuse_history.weight", {4, 6}, &history_weight_);
    tensor("reuse_query.bias", {d}, &query_bias_);
    tensor("reuse_query.weight", {d, query_input}, &query_weight_);
    if (context_) {
        tensor("context_input.weight", {d, 16}, &context_input_);
        tensor("prompt_input.weight", {d, 56}, &prompt_input_);
        tensor("context_mean", {l, 16}, &context_mean_);
        tensor("context_std", {l, 16}, &context_std_);
        tensor("prompt_mean", {56}, &prompt_mean_);
        tensor("prompt_std", {56}, &prompt_std_);
    }
    if (residual_) {
        tensor("residual.input.weight", {64, 128}, &residual_input_);
        tensor("residual.input.bias", {64}, &residual_input_bias_);
        tensor("residual.output.weight", {4, 64}, &residual_output_);
        tensor("residual.output.bias", {4}, &residual_output_bias_);
        tensor("residual.scale", {1}, &residual_scale_value_);
    }
    if (tensors != specs.size()) {
        err = "recurrent expert model: wrong tensor count";
        return false;
    }
    size_t at = header_bytes;
    for (uint32_t n = 0; n < tensors; ++n) {
        if (at > raw.size() || raw.size() - at < tensor_header_bytes) {
            err = "recurrent expert model: truncated tensor header";
            return false;
        }
        const uint32_t name_bytes = word32(raw.data() + at), ndim = word32(raw.data() + at + 4);
        const uint64_t payload_bytes = word64(raw.data() + at + 8);
        at += tensor_header_bytes;
        if (ndim < 1 || ndim > 4 || name_bytes < 1 || name_bytes > 127 || at > raw.size() ||
            raw.size() - at < (uint64_t) ndim * 4 + name_bytes) {
            err = "recurrent expert model: invalid tensor header";
            return false;
        }
        std::vector<size_t> shape(ndim);
        for (uint32_t i = 0; i < ndim; ++i) shape[i] = word32(raw.data() + at + (size_t) i * 4);
        at += (size_t) ndim * 4;
        const std::string name((const char*) raw.data() + at, name_bytes);
        at += name_bytes;
        auto spec = std::find_if(specs.begin(), specs.end(), [&](const TensorSpec& s) { return name == s.name; });
        if (spec == specs.end() || spec->seen || spec->shape != shape || at > raw.size() || raw.size() - at < payload_bytes) {
            err = "recurrent expert model: unknown, duplicate, or wrongly shaped tensor " + name;
            return false;
        }
        size_t elements = 1;
        for (size_t dim : shape) {
            if (dim == 0 || elements > SIZE_MAX / dim) {
                err = "recurrent expert model: invalid tensor dimensions";
                return false;
            }
            elements *= dim;
        }
        if (elements > SIZE_MAX / sizeof(float) || payload_bytes != elements * sizeof(float)) {
            err = "recurrent expert model: wrong tensor byte count for " + name;
            return false;
        }
        if (spec->output != nullptr) spec->output->resize(elements);
        for (size_t i = 0; i < elements; ++i) {
            float value;
            std::memcpy(&value, raw.data() + at + i * sizeof(float), sizeof value);
            if (!std::isfinite(value)) {
                err = "recurrent expert model: non-finite tensor value in " + name;
                return false;
            }
            if (spec->output != nullptr) (*spec->output)[i] = value;
        }
        spec->seen = true;
        at += (size_t) payload_bytes;
    }
    if (at != raw.size() || std::any_of(specs.begin(), specs.end(), [](const TensorSpec& s) { return !s.seen; })) {
        err = "recurrent expert model: missing tensors or trailing data";
        return false;
    }
    if (version == 4 && std::any_of(router_std_.begin(), router_std_.end(), [](float v) { return !(v > 0); })) {
        err = "recurrent expert model: router normalization scale must be positive";
        return false;
    }
    if (context_ && (std::any_of(context_std_.begin(), context_std_.end(), [](float v) { return !(v > 0); }) ||
                     std::any_of(prompt_std_.begin(), prompt_std_.end(), [](float v) { return !(v > 0); }))) {
        err = "recurrent expert model: context normalization scale must be positive";
        return false;
    }
    if (residual_) {
        if (residual_scale_value_.size() != 1 || !(residual_scale_value_[0] > 0)) {
            err = "recurrent expert model: residual scale must be positive";
            return false;
        }
        residual_scale_ = residual_scale_value_[0];
    }
    layers_ = layers;
    experts_ = experts;
    width_ = (int) width;
    hidden_ = (int) hidden;
    tensor_count_ = tensors;
    router_scores_ = score_inputs;
    raw_bias_features_ = version == 3 || version == 4;
    fixed_router_features_ = version == 4;
    states_.resize(l * h);
    pooled_.resize(l * d);
    queries_.resize(l * 4 * d);
    scratch_input_.resize(input);
    router_features_.resize(score_inputs ? 2 * e : 0);
    probability_.resize(score_inputs ? e : 0);
    scratch_a_.resize(3 * h);
    scratch_b_.resize(3 * h);
    scratch_query_.resize(query_input);
    scratch_context_.resize(context_ ? 2 * d : 0);
    scratch_context_values_.resize(context_ ? 72 : 0);
    residual_common_base_.resize(residual_ ? 64 : 0);
    reset();
    return true;
}

void RecurrentReuseModel::reset() {
    states_ = initial_;
    std::fill(pooled_.begin(), pooled_.end(), 0.0f);
    std::fill(queries_.begin(), queries_.end(), 0.0f);
    std::fill(router_features_.begin(), router_features_.end(), 0.0f);
}

void RecurrentReuseModel::set_residual_common(const double* features) {
    if (!residual_ || features == nullptr) return;
    for (size_t j = 0; j < 64; ++j) {
        float sum = residual_input_bias_[j];
        for (size_t i = 0; i < 128; ++i) sum += residual_input_[j * 128 + i] * (float) features[i];
        residual_common_base_[j] = sum;
    }
}

void RecurrentReuseModel::start_layer(int layer, const int32_t* ids, int k, const float* router_logits, const float* router_bias,
                                      const float* router_context, const float* prompt_features) {
    const size_t d = (size_t) width_, h = (size_t) hidden_, e = (size_t) experts_;
    float* pooled = pooled_.data() + (size_t) layer * d;
    std::fill(pooled, pooled + d, 0.0f);
    int count = 0;
    for (int i = 0; i < k; ++i) {
        const int id = ids[i];
        if (id < 0 || id >= experts_) continue;
        const float* embedding = expert_.data() + (size_t) id * d;
        for (size_t j = 0; j < d; ++j) pooled[j] += embedding[j];
        ++count;
    }
    if (count > 0) for (size_t j = 0; j < d; ++j) pooled[j] /= count;
    const float* layer_embedding = layer_.data() + (size_t) layer * d;
    const size_t input = (context_ ? 4 : router_scores_ ? 3 : 2) * d;
    std::copy(pooled, pooled + d, scratch_input_.data());
    if (context_) {
        std::fill(scratch_context_.begin(), scratch_context_.end(), 0.0f);
        if (router_context != nullptr && prompt_features != nullptr) {
            float* normalized = scratch_context_values_.data();
            for (size_t i = 0; i < 16; ++i)
                normalized[i] = (router_context[i] - context_mean_[(size_t) layer * 16 + i]) /
                                context_std_[(size_t) layer * 16 + i];
            for (size_t i = 0; i < 56; ++i)
                normalized[16 + i] = (prompt_features[i] - prompt_mean_[i]) / prompt_std_[i];
            for (size_t j = 0; j < d; ++j) {
                scratch_context_[j] = dot(context_input_.data() + j * 16, normalized, 16);
                scratch_context_[d + j] = dot(prompt_input_.data() + j * 56, normalized + 16, 56);
            }
        }
        std::copy(scratch_context_.begin(), scratch_context_.end(), scratch_input_.data() + d);
        std::copy(layer_embedding, layer_embedding + d, scratch_input_.data() + 3 * d);
    } else {
        std::copy(layer_embedding, layer_embedding + d, scratch_input_.data() + (router_scores_ ? 2 * d : d));
    }
    if (router_scores_) {
        float* pool = scratch_input_.data() + d;
        std::fill(pool, pool + d, 0.0f);
        std::fill(router_features_.begin(), router_features_.end(), 0.0f);
        if (router_logits != nullptr && router_bias != nullptr) {
            const float maximum = *std::max_element(router_logits, router_logits + e);
            float sum = 0.0f;
            for (size_t i = 0; i < e; ++i) {
                probability_[i] = std::exp(router_logits[i] - maximum);
                sum += probability_[i];
            }
            for (size_t i = 0; i < e; ++i) {
                probability_[i] /= sum;
                const float* embedding = expert_.data() + i * d;
                for (size_t j = 0; j < d; ++j) pool[j] += probability_[i] * embedding[j];
            }
            for (size_t i = 0; i < e; ++i) {
                if (raw_bias_features_) probability_[i] = router_bias[i];
                else {
                    const float softplus = router_logits[i] > 20 ? router_logits[i] : std::log1p(std::exp(router_logits[i]));
                    probability_[i] = std::sqrt(softplus) + router_bias[i];
                }
            }
            const auto normalize = [&](const float* values, size_t feature) {
                double mean = 0.0;
                for (size_t i = 0; i < e; ++i) mean += values[i];
                mean /= e;
                double variance = 0.0;
                for (size_t i = 0; i < e; ++i) {
                    const double centered = values[i] - mean;
                    variance += centered * centered;
                }
                const float scale = 1.0f / std::sqrt(variance / e + 1e-6);
                for (size_t i = 0; i < e; ++i) router_features_[i * 2 + feature] = ((float) ((values[i] - mean) * scale));
            };
            if (fixed_router_features_) {
                for (size_t feature = 0; feature < 2; ++feature) {
                    const float* values = feature == 0 ? router_logits : probability_.data();
                    const float mean = router_mean_[(size_t) layer * 2 + feature];
                    const float std = router_std_[(size_t) layer * 2 + feature];
                    for (size_t i = 0; i < e; ++i) router_features_[i * 2 + feature] = (values[i] - mean) / std;
                }
            } else {
                normalize(router_logits, 0);
                normalize(probability_.data(), 1);
            }
        }
    }
    float* state = states_.data() + (size_t) layer * h;
    for (size_t gate = 0; gate < 3; ++gate)
        for (size_t j = 0; j < h; ++j) {
            const size_t row = gate * h + j;
            scratch_a_[row] = bih_[row] + dot(wih_.data() + row * input, scratch_input_.data(), input);
            scratch_b_[row] = bhh_[row] + dot(whh_.data() + row * h, state, h);
        }
    for (size_t j = 0; j < h; ++j) {
        const float reset = sigmoid(scratch_a_[j] + scratch_b_[j]);
        const float update = sigmoid(scratch_a_[h + j] + scratch_b_[h + j]);
        const float candidate = std::tanh(scratch_a_[2 * h + j] + reset * scratch_b_[2 * h + j]);
        state[j] = (1.0f - update) * candidate + update * state[j];
    }
    const size_t query_input = h + (context_ ? 5 : 3) * d;
    for (size_t horizon = 0; horizon < 4; ++horizon) {
        float* query = scratch_query_.data();
        std::copy(state, state + h, query);
        std::copy(pooled, pooled + d, query + h);
        const size_t layer_offset = h + (context_ ? 3 * d : d);
        if (context_) std::copy(scratch_context_.begin(), scratch_context_.end(), query + h + d);
        std::copy(layer_embedding, layer_embedding + d, query + layer_offset);
        const float* he = horizon_.data() + horizon * d;
        std::copy(he, he + d, query + layer_offset + d);
        for (size_t j = 0; j < d; ++j)
            queries_[((size_t) layer * 4 + horizon) * d + j] =
                query_bias_[j] + dot(query_weight_.data() + j * query_input, query, query_input);
    }
}

double RecurrentReuseModel::score(int layer, int expert, const double* history, const double* raw_features) const {
    const size_t d = (size_t) width_;
    const float* embedding = expert_.data() + (size_t) expert * d;
    float probability[4];
    float residual_hidden[64];
    if (residual_ && raw_features != nullptr) {
        for (size_t j = 0; j < 64; ++j) {
            float sum = residual_common_base_[j];
            for (size_t i = 0; i < 15; ++i) {
                if (i == 7 || i == 8 || i == 9) continue;
                sum += residual_input_[j * 128 + i] * (float) raw_features[i];
            }
            residual_hidden[j] = std::max(sum, 0.0f);
        }
    }
    for (size_t horizon = 0; horizon < 4; ++horizon) {
        const float* query = queries_.data() + ((size_t) layer * 4 + horizon) * d;
        float z = reuse_bias_[(horizon * (size_t) layers_ + (size_t) layer) * experts_ + (size_t) expert] +
                  dot(query, embedding, d);
        float history_score = 0.0f;
        for (size_t j = 0; j < 6; ++j) history_score += (float) history[j] * history_weight_[horizon * 6 + j];
        z += history_score;
        if (router_scores_) {
            float direct = 0.0f;
            for (size_t j = 0; j < 2; ++j)
                direct += router_reuse_[((size_t) layer * 4 + horizon) * 2 + j] * router_features_[(size_t) expert * 2 + j];
            z += direct;
        }
        probability[horizon] = sigmoid(z);
        if (residual_ && raw_features != nullptr) {
            const float clipped = std::clamp(probability[horizon], 1e-5f, 1.0f - 1e-5f);
            const float base = std::log(clipped / (1.0f - clipped));
            float correction = residual_output_bias_[horizon];
            for (size_t j = 0; j < 64; ++j)
                correction += residual_output_[horizon * 64 + j] * residual_hidden[j];
            probability[horizon] = sigmoid(base + residual_scale_ * std::tanh(correction));
        }
        if (horizon > 0) probability[horizon] = std::max(probability[horizon], probability[horizon - 1]);
    }
    const double expected = 256 - 3 * probability[0] - 12 * probability[1] - 48 * probability[2] - 192 * probability[3];
    return 1.0 / std::max(expected, 1e-6);
}

}  // namespace basalt::policy::gru_residual
