// src/models/xing41/adapter.cpp - Xing4.1-Flash ModelAdapter registration, flags, tool form, and token names.
//
// Release tokenizer and template facts from XingChen-AGI/Xing4.1-Flash:
//   - BOS `<_start>` (0), EOS `<_end>` (1), PAD `<_pad>` (2), turn roles `<_system>` / `<_user>` / `<_bot>` / `<_observation>`.
//   - Pre-tokenizer regex matches program::tokenizer::pretok_glm4 exactly.
//   - Tool calls use `<tool_call>NAME<param_key>K</param_key><param_value>V</param_value></tool_call>`.
//   - Reasoning uses `<think>` / `</think>`.
#include "models/xing41/adapter.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/kv_formats.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/grammar/tool_form.hpp"
#include "basalt/program/options.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/meta.hpp"
#include "models/xing41/model.hpp"

#include <memory>
#include <optional>

namespace basalt::models::xing41 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<XingModel>(); }

    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override {
        XingModel::plan_memory(ask, out);
    }

    int max_slots() const override { return kExpertRows; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    bool blas_own_workspaces() const override { return true; }
    bool kv_resident_host() const override { return true; }
    bool kv_resident_auto() const override { return true; }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", kArch}; }

    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "xing41-45x256") return {};
        return {key + ".prof"};
    }

    program::GpuModes gpu_modes() const override { return {6, 2, 0, true}; }

    PreTokenizer pretokenizer() const override { return {kArch, program::tokenizer::pretok_glm4, false}; }

    std::vector<PreTokenizer> pretokenizers() const override { return {pretokenizer()}; }

    model::KvFormats kv_formats() const override { return {{"fp8"}, {"fp16"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt xing41")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        if (o.kv_resident > 0) {
            basalt::log::error("basalt xing41", "--kv-resident %lld: xing41 supports 0, host, or auto",
                               (long long) o.kv_resident);
            return 2;
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err);
        const bool drafter = opened && file.find("mtp") != nullptr;
        if (!o.spec_given) {
            o.spec = (drafter || o.suffix_draft > 0) ? 6 : 0;
            if (opened && !drafter) {
                basalt::log::info("basalt xing41", "no mtp section: %s",
                                  o.spec >= 2 ? "prompt lookup" : "plain decode");
            }
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt xing41", "--spec %d off: the pack has no mtp section", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

    model::TokenNames token_names() const override {
        return {{"<_end>", "<_user>", "<_observation>"}, "<_bot>", "", "", "", ""};
    }

    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.fn_open = "";
        f.fn_mid = "";
        f.fn_close = "";
        f.param_open = "<param_key>";
        f.param_mid_text = f.param_mid_value = "</param_key><param_value>";
        f.param_close = "</param_value>";
        f.text_end = "</param_value>";
        f.trigger = "<tool_call>";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<think>";
        f.think_close = "</think>";
        return f;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::xing41
