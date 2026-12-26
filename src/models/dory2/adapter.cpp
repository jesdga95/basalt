// Dory 2.0 adapter: registers the architecture, validates and describes the file from its `dory2.*` metadata, and loads
// the pack into a Dory2Model. One card, up to 64 chats.
//
// The text-level answers come from the release's tokenizer and chat template (dory2-refs):
//   - generation_config.json's eos_token_id 11 is `<|im_end|>`, the end of a reply.
//   - the template opens every turn with `<|im_start|>` (id 10) followed by the role word: `system`, `user`, `assistant`.
//   - the template has no image or video spans, so the pads are empty.
//   - the tool call is `<tool_call>`, `<function=NAME>`, `<parameter=NAME>` VALUE `</parameter>`, `</function>`, `</tool_call>`.
//   - the pre-tokenizer is the cased split with contractions off and digits split one by one; ignore_merges is true in
//     tokenizer.json.
#include "models/dory2/adapter.hpp"

#include "basalt/core/kv_floor.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "basalt/program/options.hpp"
#include "program/tokenizer/pretok_cased.hpp"
#include "models/dory2/meta.hpp"
#include "models/dory2/model.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace basalt::models::dory2 {
namespace {

// The cased split with contractions off and digits one at a time.
void split_dory2(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, program::tokenizer::CasedSplit{false, false, 1});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Dory2Model>(); }

    // Every chat has its own caches; the chats' decode rows share a pass.
    int max_slots() const override { return kMaxSessions; }

    // The caches of the whole context are allocated at start and held, so any --kv-pool floor is met already.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (o.kv_floor != 0)
            basalt::log::info("basalt dory2", "--kv-pool %s: the KV of the whole context is allocated at start and held, so the floor is held already",
                              core::kv_floor_text(o.kv_floor).c_str());
        return std::nullopt;
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "dory2"}; }

    // One card only.
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }

    PreTokenizer pretokenizer() const override { return {"dory2", split_dory2, true}; }

    std::vector<PreTokenizer> pretokenizers() const override { return {pretokenizer()}; }

    model::TokenNames token_names() const override {
        return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm form = program::qwen_tool_form();
        form.call_tail = "\n";   // the release writes `</tool_call>\n<|im_end|>`
        return form;
    }

    // --loops: the recurrent loop count, read by plan(). --loop-draft: the drafter's token count, read by plan().
    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions&, int&) const override {
        if (row.id == model::Flag::loops) {
            loops_flag() = static_cast<int>(value.number);
            return true;
        }
        if (row.id == model::Flag::loop_draft) {
            loop_draft_flag() = static_cast<int>(value.number);
            return true;
        }
        if (row.id == model::Flag::gdp_state) {
            gdp_bf16_flag() = std::string_view(value.text) == "bf16";
            return true;
        }
        return false;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::dory2
