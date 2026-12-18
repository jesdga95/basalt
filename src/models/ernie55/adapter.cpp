// src/models/ernie55/adapter.cpp - ERNIE-5.5-Flash ModelAdapter registration, flags, tool form, and token names.
#include "models/ernie55/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/options.hpp"
#include "models/ernie55/context_policy.hpp"
#include "models/ernie55/dspark.hpp"
#include "models/ernie55/meta.hpp"
#include "models/ernie55/model.hpp"

#include <cstdlib>

namespace basalt::models::ernie55 {
namespace {

constexpr float kRoutePriorBare = 0.05f;

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "ernie55"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<ErnieModel>(); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "ernie55"}; }

    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "ernie55-43x512") return {};
        return {key + ".prof"};
    }

    // <ernie:tool_call>\n<invoke name="N"><parameter name="P">V</parameter></invoke>\n</ernie:tool_call>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<ernie:tool_call>\n";
        f.call_close = "\n</ernie:tool_call>";
        f.fn_open = "<invoke name=\"";
        f.fn_mid = "\">";
        f.fn_close = "</invoke>";
        f.param_open = "<parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</parameter>";
        f.text_end = "</parameter>";
        f.calls_share_block = true;
        f.sorted_args = true;
        f.trigger = "<ernie:tool_call>";
        return f;
    }

    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<ernie:think>";
        f.think_close = "</ernie:think>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"ernie55", pretok_ernie55}; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { ErnieModel::plan_memory(ask, out); }
    int max_slots() const override { return 1; }   // one slot: no slot flags

    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&, program::CommonOptions& o, int&) const override {
        if (row.id != model::Flag::draft_experts) return false;
        o.draft_experts = value.number < 0 ? -1 : (int) value.number;   // any negative is the auto probe's sentinel; 0..128 is the user's number
        draft_experts_given_ = true;
        return true;
    }

    model::KvFormats kv_formats() const override { return {{"fp8"}, {"fp16"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        // The drafter's GPU cache of hot experts (slots per stage): auto by the head card's free VRAM unless given
        // (-1), so a roomy card caches hot draft experts while a small one leaves every byte to the main model's
        // expert tier, and the draft stays off pageable host copies on the drafter's stream either way.
        if (!draft_experts_given_) o.draft_experts = -1;
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt ernie55")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        ctxp::CacheFormat fmt = ctxp::CacheFormat::Fp8;
        (void) ctxp::cache_format(o.kv, fmt);   // the list took the name
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err);
        const bool drafter = opened && file.find("dspark") != nullptr;
        if (!o.spec_given) {
            o.spec = (drafter || o.suffix_draft > 0) ? kDsparkBlock + 1 : 0;
            if (opened && !drafter)
                basalt::log::info("basalt ernie55", "no dspark section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt ernie55", "--spec %d off: the pack has no dspark section", o.spec);
            o.spec = 0;
        }
        int top_k = 0;
        if (o.route.tail_skip != 0 || o.route.prior != 0.0f) {
            const core::Json* kv = opened && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
            const core::Json* used = kv ? kv->get("ernie55.expert_used_count") : nullptr;
            top_k = used ? (int) used->num() : 0;
        }
        return model::finish_route_flags(o, top_k, kRoutePriorBare, "basalt ernie55");
    }

    model::TokenNames token_names() const override {
        return {{"<|ernie:im_end|>", "<|ERNIE_MASK|>"}, "<|ernie:im_start|>", "", "", "assistant", ""};
    }

private:
    mutable bool draft_experts_given_ = false;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::ernie55
