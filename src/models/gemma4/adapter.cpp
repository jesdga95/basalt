// Gemma 4 adapter: registers the architecture, validates and describes the file from its `gemma4.*` metadata, and loads
// the pack into a Gemma4Model.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/gemma4/kernels.hpp"
#include "basalt/program/options.hpp"
#include "models/gemma4/meta.hpp"
#include "models/gemma4/model.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::gemma4 {
namespace {

// The checkpoint's tokenizer has no pre-tokenizer (its split on spaces runs after the normalizer has replaced them): a
// span between special tokens is one piece.
void pretok_gemma4(const char*, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    if (size > 0) ends.push_back(size);
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Gemma4Model>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        if (ask.req.gpus.mode == program::GpuMode::Split) {
            out.reason = "gemma4: split memory is sized at start";
            return;
        }
        gemma4::plan_memory(ask, out);
    }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "gemma4"}; }
    // the 26B A4B's routing order (the experts the card keeps first); a dense pack routes nothing
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "gemma4-30x128") return {};
        return {key + ".prof"};
    }
    // A call: <|tool_call>call:NAME{key:value,...}<tool_call|>, a string value between <|"|> marks.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|tool_call>";
        f.call_close = "<tool_call|>";
        f.fn_open = "call:";
        f.fn_mid = "{";
        f.fn_close = "}";
        f.param_mid_text = ":<|\"|>";
        f.param_close_text = "<|\"|>";
        f.param_mid_value = ":";
        f.param_sep = ",";
        f.text_end = "<|\"|>";
        f.sorted_args = true;
        f.trigger = "<|tool_call>";
        return f;
    }
    // A reply's thinking: <|channel>thought\n ... <channel|>, then the answer (the model emits <|channel> itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<|channel>";
        f.think_close = "<channel|>";
        f.reply_opens_think = true;
        return f;
    }
    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "gemma4";
        p.split = pretok_gemma4;
        p.sentencepiece = true;
        return p;
    }
    program::GpuModes gpu_modes() const override { return {0, 2, 0}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a split reads its prompts between the decode windows: its prefill and its batch forward share both cards' scratch
    // and streams, so a chunk cannot read beside a window
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode != "split"; }
    // one architecture for every size: the pack's experts and layer count name it
    // --kv: the attention caches; --spec, --suffix-draft, --draft-log: the drafter's windows
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"nvfp4"}}; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt gemma4")) return code;
        if (o.diag_gpu_same && (o.gpu_mode != "split" || o.diag_gpu_cut <= 0 || o.batch > 1 || o.kv_floor != 0)) {
            basalt::log::error("basalt gemma4", "--diag-gpu-same needs a layer split, an explicit cut, one slot and --kv-pool on");
            return 2;
        }
        // the pack's assistant drafter offers its own draft count plus the anchor unless --spec caps it
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !o.model.empty() && file.open(o.model, err, true) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* n = kv ? kv->get("gemma4.assistant.draft_tokens") : nullptr;
        if (!o.spec_given) o.spec = n ? std::min(kRows, (int) n->num() + 1) : 0;
        if (o.spec >= 2 && !n) {
            basalt::log::warn("basalt gemma4", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

    // <turn|> ends a reply (<eos> the text, <|tool_response> a tool call's turn), <|turn> opens a turn, runs of <|image|>
    // hold a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<turn|>", "<eos>", "<|tool_response>"}, "<|turn>", "<|image|>", "<|video|>", "model", ""};
    }

private:
    static constexpr int kMaxSlots = 64;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::gemma4
