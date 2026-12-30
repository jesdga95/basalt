// Exercise each registered shape through its own host metadata rules, independent of device support.
#include "../core/gguf_fixture.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/program/model_registry.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/ernie55/meta.hpp"
#include "models/gemma4/meta.hpp"
#include "models/glm5next/meta.hpp"
#include "models/hy4flash/meta.hpp"
#include "models/inkling2/meta.hpp"
#include "models/mistral5/meta.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/qwen35/meta.hpp"
#include "models/qwen4exp/gguf_session.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {
using namespace basalt;
using namespace basalt::models;
using program::ModelShape;

struct Rules {
    std::string_view arch;
    std::string (*validate)(const GgufFile&);
    model::ModelDesc (*describe)(const GgufFile&);
};

const Rules rules[] = {
    {"deepseek41", deepseek41::validate_meta, deepseek41::describe_meta},
    {"ernie55", ernie55::validate_meta, ernie55::describe_meta},
    {"gemma4", gemma4::validate_meta, gemma4::describe_meta},
    {"glm5next", glm5next::validate_meta, glm5next::describe_meta},
    {"hy4flash", hy4flash::validate_meta, hy4flash::describe_meta},
    {"inkling2", inkling2::validate_meta, inkling2::describe_meta},
    {"mistral5", mistral5::validate_meta, mistral5::describe_meta},
    {"museglimmer", museglimmer::validate_meta, museglimmer::describe_meta},
    {"qwen35", qwen35::validate_meta, qwen35::describe_meta},
    {"qwen35moe", qwen35::validate_meta, qwen35::describe_meta},
    {"qwen4exp", qwen4exp::validate_meta, qwen4exp::describe_meta},
};

// Supply the registry dimensions and just the additional fields the adapter requires.
// Auxiliary widths and the layer pattern are synthetic.
std::vector<fixture::Kv> keys(const ModelShape& shape) {
    using namespace fixture;
    const std::string prefix = std::string(shape.prefix) + ".";
    const std::string_view arch = shape.arch;
    std::vector<Kv> kv{str("general.architecture", shape.arch), u32(prefix + "block_count", shape.layers),
                       u32(prefix + "embedding_length", shape.width)};
    auto add = [&](const char* key, int64_t n) { kv.push_back(u32(prefix + key, n)); };
    if (shape.experts) add("expert_count", shape.experts);
    if (arch == "qwen4exp") {
        const bool flash = shape.width == qwen4exp::kFlash.embd;
        const auto& s = flash ? qwen4exp::kFlash : qwen4exp::kA3b;
        add("attention.head_count", s.heads);
        add("attention.head_count_kv", 2);
        add("ssm.time_step_rank", s.gdn_v);
        add("attention.indexer.key_length", s.idx_dim);
        add("expert_feed_forward_length", s.ff);
        add("expert_shared_feed_forward_length", s.ff);
        add("expert_used_count", flash ? 10 : 8);
        add("hyper_connection.low_rank", s.lr);
        add("embedding_length_per_layer_input", flash ? 160 : 128);
        kv.push_back(u32arr(prefix + "ple.layers", {1}));
        add("ple.ngram_size", 3);
        add("ple.heads_per_ngram", 8);
        add("ple.conv_kernel", 4);
        kv.push_back(f32(prefix + "rope.freq_base", 1e7f));
        kv.push_back(f32(prefix + "attention.layer_norm_rms_epsilon", 1e-6f));
        return kv;
    }
    if (shape.experts) {
        add("expert_used_count", 8);
        add("expert_feed_forward_length", 2048);
    }
    if (arch == "qwen35" || arch == "qwen35moe") {
        add(shape.experts ? "expert_shared_feed_forward_length" : "feed_forward_length", 2048);
        add("attention.head_count_kv", 2);
        add("attention.key_length", 256);
        add("rope.dimension_count", 64);
        add("ssm.state_size", 128);
        add("ssm.group_count", 16);
        add("ssm.time_step_rank", 32);
        add("ssm.conv_kernel", 4);
        add("full_attention_interval", 4);
        kv.push_back(u32arr("tokenizer.ggml.tokens", {0, 1}));
    }
    if (arch == "museglimmer" || arch == "gemma4") add("feed_forward_length", 16384);
    if (arch == "museglimmer" || arch == "gemma4" || arch == "inkling2") add("attention.sliding_window", 1024);
    if (arch == "museglimmer" || arch == "gemma4" || arch == "mistral5" || arch == "qwen35" || arch == "qwen35moe")
        add("attention.head_count", 16);
    if (arch == "ernie55" || arch == "hy4flash" || arch == "mistral5") add("expert_latent_length", 1024);
    if (arch == "hy4flash") add("attention.kv_lora_rank", 512);
    if (arch == "inkling2") {
        add("loop.start", 1);
        add("loop.end", 12);
        add("loop.count", 2);
    }
    if (arch == "mistral5") {
        add("gdp.head_count", 8);
        kv.push_back(u32arr(prefix + "layer_pattern", std::vector<uint64_t>(shape.layers, 1)));
    }
    if (arch == "glm5next") {
        add("kda.head_dim", 128);
        add("ssm.conv_kernel", 4);
        add("attention.indexer.kpool", 4);
        add("hyper_connection.count", 4);
        add("nextn_predict_layers", 1);
        std::vector<uint64_t> kinds(shape.layers);
        kinds.at(kinds.size() - 1) = 1;
        kv.push_back(u32arr(prefix + "attention.head_count_kv", kinds));
    }
    return kv;
}

void check(const ModelShape& shape, const Rules& rule, const char* arch) {
    const std::string file = "amd_metadata_test.gguf";
    auto meta = keys(shape);
    meta.front().s = arch;
    fixture::write(file, meta, {});
    {
        const GgufFile g(file);
        if (auto err = rule.validate(g); !err.empty()) throw std::runtime_error(err);
        const auto desc = rule.describe(g);
        const int draft = rule.arch == "glm5next" ? 1 : 0;
        if (desc.arch != shape.arch || desc.n_layers != shape.layers - draft || desc.n_embd != shape.width)
            throw std::runtime_error("unexpected architecture or geometry");
        const int64_t experts = rule.arch == "qwen35moe" ? int64_t(qwen35::key_u(g, "expert_count")) : desc.n_expert;
        if (experts != shape.experts)
            throw std::runtime_error("unexpected expert count");
    }
    // The adapter can recognize many more shapes than the native session can execute.
    const bool supported = std::string_view(shape.model) == "Qwen4-35B-A3B";
    auto session_accepts = [&] {
        const auto model = GgufModel::open(file);
        try {
            qwen4exp::GgufSessionConfig::validate(model);
            return true;
        } catch (const std::invalid_argument&) {
            return false;
        } catch (const std::runtime_error&) {
            return false;
        }
    };
    if (session_accepts() != supported) throw std::runtime_error("unexpected native session admission");
    if (supported) {
        meta.push_back(fixture::u32("qwen4exp.context_length", 1024));
        fixture::write(file, meta, {});
        if (session_accepts()) throw std::runtime_error("accepted short context");
        meta.pop_back();
        std::erase_if(meta, [](const auto& kv) { return kv.key == "qwen4exp.attention.layer_norm_rms_epsilon"; });
        fixture::write(file, meta, {});
        if (session_accepts()) throw std::runtime_error("accepted missing RMS epsilon");
        meta.push_back(fixture::f32("qwen4exp.attention.layer_norm_rms_epsilon", std::numeric_limits<float>::quiet_NaN()));
        fixture::write(file, meta, {});
        if (session_accepts()) throw std::runtime_error("accepted NaN RMS epsilon");
    }
    meta.erase(meta.begin() + 2);  // missing embedding_length
    fixture::write(file, meta, {});
    if (rule.validate(GgufFile(file)).find("embedding_length") == std::string::npos)
        throw std::runtime_error("missing width not diagnosed");
    std::filesystem::remove(file);
    std::printf("%s (%s) metadata accepted, missing width refused, native geometry %s\n",
                shape.model, arch, supported ? "accepted" : "refused");
}
}  // namespace

int main() {
    basalt::models::register_model_table();
    size_t n = 0;
    const auto* shapes = basalt::program::model_shapes(n);
    if (!n) return 1;
    for (size_t i = 0; i < n; ++i) {
        const auto& shape = shapes[i];
        const auto* rule = std::find_if(std::begin(rules), std::end(rules), [&](auto& r) { return r.arch == shape.arch; });
        try {
            if (rule == std::end(rules)) throw std::runtime_error("missing metadata fixture");
            check(shape, *rule, shape.arch);
            if (shape.alt_arch) check(shape, *rule, shape.alt_arch);
            if (rule->arch == "hy4flash") check(shape, *rule, hy4flash::kGgufArch);
        } catch (const std::exception& e) {
            std::printf("%s: %s\n", shape.model, e.what());
            return 1;
        }
    }
}
