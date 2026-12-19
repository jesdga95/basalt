#include "models/muse_glimmer/loaded.hpp"

namespace basalt::models::muse_glimmer {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "muse_glimmer"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { muse_glimmer::plan_memory(ask, out); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "muse_glimmer"}; }
    PreTokenizer pretokenizer() const override { return {"inkling2", pretok_muse_glimmer, kIgnoreMerges}; }
    model::TokenNames token_names() const override { return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "", "", "assistant", "system"}; }
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<|message|><atem:function_calls>\n";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.fn_close = "</atem:invoke>\n";
        f.fn_close_empty = "</atem:invoke>\n";
        f.call_close = "</atem:function_calls>";
        f.next_call_open = "<|eom|><|start|>assistant to=";
        f.trigger = "<|message|><atem:function_calls>";
        f.recipient_named_call = true;
        return f;
    }
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.header = "<|start|>";
        f.msg_open = "<|message|>";
        f.think_close = "<|eom|>";
        f.think_open = "";
        return f;
    }
    int max_slots() const override { return 64; }
    int quality_window() const override { return 0; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    bool reads_beside(const program::CommonOptions&) const override { return true; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }

    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? 16 : 0;
    }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}}; }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt muse_glimmer")) return code;
        if (o.spec_given && (o.spec < 0 || o.spec > 16)) {
            basalt::log::error("basalt muse_glimmer", "--spec %d: 0 (off) to 16", o.spec);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? 16 : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt muse_glimmer", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && t->get("dflash.fc.0.weight") != nullptr;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::muse_glimmer
