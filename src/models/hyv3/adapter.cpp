// hyv3 adapter: registers the architecture, validates and describes the file from its `hy_v3.*` metadata, and loads the pack
// into a Hyv3Model.
//
// The text-level answers are the release's own, read from its tokenizer and chat_template.jinja:
//   - a turn is the user token `<｜hy_User｜>` followed by the text, the model's own turn opens with `<｜hy_Assistant｜>` and is
//     closed by the release's end token (`<eos:...>`, whose suffix differs between releases, so the name takes a `*`);
//   - its thinking is a `<think> .. </think>` block, written empty in front of a reply that does not think;
//   - the tokenizer.json split is the three expressions of llama.cpp's hunyuan-dense pre-type, the same as Hy4-flash's.
// The server renders the conversation from the pack's own chat template, so chat_format names the model to the server
// and selects nothing in the engine.
#include "models/hyv3/adapter.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "models/hyv3/meta.hpp"
#include "models/hyv3/model.hpp"
#include "unicode_flags.hpp"

#include <memory>

namespace basalt::models::hyv3 {
namespace {

void pretok_hunyuan_dense(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cjk_words(text, size, ends, program::tokenizer::CjkWordMode::Left3Resplit);
}

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}

    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Hyv3Model>(); }

    // One sequence: the pass runs one conversation's windows.
    int max_slots() const override { return 1; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "hyv3"}; }

    // The main card alone: the experts the card does not hold are computed by the CPU pool from pinned RAM.
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    PreTokenizer pretokenizer() const override { return {"hunyuan-dense", pretok_hunyuan_dense}; }

    model::TokenNames token_names() const override { return {{"<eos:*>"}, "", "", "", "", ""}; }

    // The template's calls: `<tool_calls>`, then per call `<tool_call>NAME<tool_sep>` with `<arg_key>` / `<arg_value>` pairs.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_calls>";
        f.call_close = "</tool_calls>";
        f.fn_open = "<tool_call>";
        f.fn_mid = "<tool_sep>";
        f.fn_close = "</tool_call>";
        f.param_open = "<arg_key>";
        f.param_mid_text = "</arg_key><arg_value>";
        f.param_mid_value = "</arg_key><arg_value>";
        f.param_close = "</arg_value>";
        f.text_end = "</arg_value>";
        f.calls_share_block = true;
        f.trigger = "<tool_calls>";
        return f;
    }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // A pack keeps the GGUF's own `general.architecture` in its gguf_kv, which is what the registry looks an adapter up by.
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(kGgufArch));
    return std::make_unique<Adapter>(kArch);
}

}  // namespace basalt::models::hyv3
