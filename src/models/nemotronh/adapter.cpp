// Nemotron-H adapter: registers the architecture, validates and describes the file from its `nemotron_h_moe.*` (or
// `nemotron_h.*`) metadata, and loads the pack into a NemotronModel.
//
// The text-level answers are the release's own, read from its tokenizer and chat_template.jinja:
//   - the turn is `<|im_start|>` ROLE, closed by `<|im_end|>` (token 11, the eos_token of tokenizer_config.json); the
//     model's own turn opens with the role word `assistant`, a system turn with `system`;
//   - the template tells the model to call a tool as `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n
//     </function>\n</tool_call>`, the form the Qwen family writes (program/qwen_forms.hpp);
//   - its thinking is a `<think> .. </think>` block, the grammar guard's default;
//   - the tokenizer.json split is o200k's case-aware expression without contractions and one digit a piece, which
//     llama.cpp names `pixtral` (program/cased_forms.hpp, pretok_tekken); the BPE model ignores merges for a piece that
//     is a vocabulary entry.
// The server renders the conversation from the pack's own chat template, so chat_format names the model to the server
// and selects nothing in the engine.
#include "models/nemotronh/adapter.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/program/cased_forms.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/nemotronh/meta.hpp"
#include "models/nemotronh/model.hpp"

#include <cstdlib>
#include <memory>

namespace basalt::models::nemotronh {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}

    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronModel>(); }

    // One sequence: the Mamba-2 state and conv history are per sequence and the pass has no batch window.
    int max_slots() const override { return 1; }

    // --spec 2: the pack's MTP block drafts one token a window
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int&) const override {
        if (a != "--spec") return false;
        o.spec = std::atoi(args.next("--spec"));
        o.spec_given = true;
        return true;
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotronh"}; }

    // The main card alone: the experts the card does not hold are computed by the CPU pool from pinned RAM.
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    PreTokenizer pretokenizer() const override { return {"pixtral", program::tokenizer::pretok_tekken, true}; }
    std::vector<PreTokenizer> pretokenizers() const override {
        return {pretokenizer(), {"tekken", program::tokenizer::pretok_tekken, true}};
    }

    model::TokenNames token_names() const override { return {{"<|im_end|>"}, "<|im_start|>", "", "", "assistant", "system"}; }

    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // A pack keeps the GGUF's own `general.architecture` in its gguf_kv, which is what the registry looks an adapter up
    // by: the same adapter answers to the MoE and the dense spelling.
    for (const char* a : {kGgufArch, kGgufArchDense})
        if (model::find_adapter(a) == nullptr) model::register_adapter(std::make_unique<Adapter>(a));
    return std::make_unique<Adapter>(kArch);
}

}  // namespace basalt::models::nemotronh
