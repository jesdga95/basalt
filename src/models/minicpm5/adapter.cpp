#include "memory_plan.hpp"

#include <algorithm>

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/options.hpp"

namespace basalt::models::minicpm5 {

model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = "minicpm5";
    d.n_layers = Layers;
    d.n_embd = H;
    d.n_vocab = Vocab;
    d.n_expert = Experts;
    d.n_expert_used = Used;
    d.n_ff_exp = FF;
    d.n_expert_shared = 1;
    d.context_length = MaxContext;
    d.expert_gate_up_type.assign(Layers, 40);
    d.expert_gate_up_type[0] = 0;
    d.expert_down_type = d.expert_gate_up_type;
    return d;
}

namespace {
class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "minicpm5"; }
    std::string validate(const GgufFile& g) const override {
        const std::pair<const char*, float> fields[] = {
            {"block_count", Layers}, {"embedding_length", H}, {"expert_count", Experts}, {"expert_used_count", Used},
            {"expert_shared_count", 1}, {"expert_feed_forward_length", FF}, {"feed_forward_length", Dense},
            {"leading_dense_block_count", 1}, {"expert_weights_scale", Scale}, {"expert_weights_norm", 1},
            {"attention.head_count", Heads}, {"attention.head_count_kv", KvHeads}, {"attention.key_length", D},
            {"attention.layer_norm_rms_epsilon", Eps}, {"rope.freq_base", Theta}, {"context_length", MaxContext},
            {"vocab_size", Vocab}
        };
        for (auto [key, value] : fields) {
            const auto* entry = g.get(std::string("minicpm5.") + key);
            if (!entry || !entry->is_num() || (float) entry->num() != value) return std::string("invalid minicpm5.") + key;
        }
        const auto* layout = g.get("minicpm5.attention.q_gate_layout");
        const auto* gate = g.get("minicpm5.expert_gating_func");
        const auto* tokens = g.get("tokenizer.ggml.tokens");
        if (!layout || layout->s != "per_head" || !gate || gate->s != "sigmoid")
            return "minicpm5 requires per-head gates and sigmoid routing";
        if (!tokens || tokens->count != Vocab) return "invalid minicpm5 vocabulary";
        return {};
    }
    model::ModelDesc describe(const GgufFile&) const override { return description(); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Model>(); }
    model::KvFormats kv_formats() const override { return cache_formats(); }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (auto code = model::check_kv(kv_formats(), o.kv, "basalt minicpm5")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        return std::nullopt;
    }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { minicpm5::plan_memory(ask, out); }
    int max_slots() const override { return 1; }
    program::GpuModes gpu_modes() const override { return {1, 0, 0, false}; }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", arch()}; }
    PreTokenizer pretokenizer() const override { return {"minicpm5", program::tokenizer::pretok_isolated_numbers}; }
    model::TokenNames token_names() const override {
        return {{"</s>", "<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"};
    }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<function name=\"";
        f.call_close = "</function>";
        f.fn_mid = "\">";
        f.param_open = "<param name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</param>";
        f.text_end = "]]>";
        f.text_reopen = "<![CDATA[";
        f.trigger = f.call_open;
        return f;
    }
};
}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

Session::Session(Model& model) : m(model), tiers{model.tier.get()} {
    draws.init(Vocab, [this](size_t bytes) -> void* {
        try { return m.take(bytes); } catch (const std::exception&) { return nullptr; }
    });
}

Result Session::validate(int64_t pos, const int32_t* tokens, int n) const {
    if (pos < 0 || pos > valid) return error("position outside the cached prefix");
    if (n < 0 || n > m.capacity - pos) return {Status::Refused, "minicpm5: context exceeded"};
    if (n && !tokens) return error("missing input tokens");
    for (int t = 0; t < n; ++t)
        if (tokens[t] < 0 || tokens[t] >= Vocab) return error("token outside vocabulary");
    return {};
}

Result Session::prefill_chunk(const model::PrefillRequest& r) try {
    if (r.n_images) return error("text only");
    if (auto result = validate(r.pos, r.tokens, r.n_tokens); !result.ok()) return result;
    reset_prefix((int) r.pos);
    for (int i = 0; i < r.n_tokens;) {
        if (r.stop && r.stop()) return {};
        const int n = std::min(Window, r.n_tokens - i);
        m.forward(r.tokens + i, n, (int) r.pos + i, false);
        i += n;
        valid = (int) r.pos + i;
        if (r.progress) r.progress(i);
    }
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Session::decode_window(const model::DecodeRequest& r) try {
    const int n = r.n_tokens;
    if (n < 1 || n > max_window()) return error("invalid decode window");
    if (auto result = validate(r.pos, r.tokens, n); !result.ok()) return result;
    const int len = r.history ? r.history_len : 0;
    if (len < 0 || len > Sizing::history_width(m.capacity)) return error("invalid history length");
    reset_prefix((int) r.pos);
    m.forward(r.tokens, n, (int) r.pos, true);
    valid = (int) r.pos + n;
    row_count = n;
    if (len) check(cudaMemcpyAsync(m.history, r.history, sizeof(int32_t) * n * len, cudaMemcpyHostToDevice, m.stream));
    rows = {m.logits, m.stream, m.history, len};
    sampling = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!r.sampling) sampling.greedy = true;
    if (r.row_tokens) {
        if (!sampling.greedy && sampling.temperature > 0.f &&
            kernels::sampler_list_len(sampling.top_k, Vocab) > kernels::kSamplerNarrowMax &&
            !kernels::sampler_wide_reserve(Vocab, m.stream)) return error("cannot reserve sampler workspace");
        sampling.logit_bias = draws.bias();
        kernels::sample_tokens(m.logits, n, Vocab, len ? m.history : nullptr, len, sampling, m.pick, m.stream);
        check(cudaMemcpyAsync(r.row_tokens, m.pick, n * sizeof(int32_t), cudaMemcpyDeviceToHost, m.stream));
        check(cudaStreamSynchronize(m.stream));
        if (r.next_token) *r.next_token = r.row_tokens[n - 1];
    } else if (r.next_token) {
        if (auto result = resample_row(n - 1, nullptr, nullptr, *r.next_token); !result.ok()) return result;
    }
    if (r.logits) return copy_logits(n - 1, r.logits);
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Session::set_logit_bias(const float* bias) {
    std::string err;
    if (!draws.set_bias(bias, m.stream, err)) return error(err);
    return {};
}

Result Session::resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) {
    if (row < 0 || row >= row_count || !rows.logits) return error("no such logit row");
    std::string err;
    if (!draws.redraw(rows, row, sampling, mask, bias, true, m.pick, &token, err)) return error(err);
    return {};
}

Result Session::copy_logits(int row, float* out) try {
    if (row < 0 || row >= row_count || !rows.logits || !out) return error("no such logit row");
    check(cudaMemcpyAsync(out, m.logits + row * Vocab, Vocab * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
    check(cudaStreamSynchronize(m.stream));
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Session::row_logprobs(int row, int n, const int32_t* picks, int top, float* out) {
    if (row < 0 || n <= 0 || row > row_count - n || !rows.logits || !picks || !out || top < 0 || top > kernels::kLogprobMaxTop)
        return error("invalid logprob request");
    if (draws.logprobs(rows, row, n, picks, top, m.lp_scratch, m.lp_out, m.pick, out) != core::HeadDraws::Logprobs::ok)
        return error("cannot read logprobs");
    return {};
}

}  // namespace basalt::models::minicpm5
