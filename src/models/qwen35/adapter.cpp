// src/models/qwen35/adapter.cpp - the Qwen3.5-family dense hybrid (Qwen3.8-27B): registers the architecture and hands out its loader.
#include "models/qwen35/loaded.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include <cmath>
#include <limits>
#include <filesystem>

namespace basalt::models::qwen35 {
namespace {

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(bool moe) : moe_(moe) {}
    const char* arch() const override { return moe_ ? "qwen35moe" : "qwen35"; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Loaded>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { qwen35::plan_memory(ask, out); }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "qwen"}; }
    PreTokenizer pretokenizer() const override { return {"qwen35", program::tokenizer::pretok_qwen35}; }
    model::TokenNames token_names() const override { return program::qwen_token_names(); }
    program::grammar::ToolForm tool_form() const override { return program::qwen_tool_form(); }
    // with the KV pool the slots are state slots, as many as kMaxRunning, their windows packed into batch windows of
    // kBatch rows
    int max_slots() const override { return kMaxRunning; }
    int quality_window() const override { return 0; }
    // the slots cost their recurrent state alone while every cell backs from the KV pool (not with --kv-resident, nor on a
    // layer split, whose later layers' cells sit on the cards that hold them)
    bool pooled_slots(const program::CommonOptions& o) const override {
        const size_t b = o.gpu_mode.find_first_not_of(" \t"), e = o.gpu_mode.find_last_not_of(" \t");
        const bool split = b != std::string::npos && o.gpu_mode.compare(b, e - b + 1, "split") == 0;   // (--gpu-mode, as given)
        return o.kv_resident == 0 && !split;
    }
    // with a second card (a peer's prompt split or a layer split) a prompt reads alone (dense prefill_window_rows)
    bool reads_beside(const program::CommonOptions& o) const override { return o.gpu_mode.find_first_not_of(" \t") == std::string::npos; }
    program::GpuModes gpu_modes() const override { return {2, 8, 0}; }   // peer: one prompt stage; split: up to 8 cards


    // the pack's drafter runs in windows of up to 16 unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 ? o.spec : 0;
        return has_drafter(o.model) ? default_spec() : 0;
    }

    model::KvFormats kv_formats() const override { return {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v5", true}}; }

    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs&,
                    program::CommonOptions& o, int& code) const override {
        using model::Flag;
        const std::string text = value.text ? value.text : "";
        switch (row.id) {
        case Flag::lptune: o.lptune = true; break;
        case Flag::lptune_file: o.lptune_file = text; break;
        case Flag::lptune_strength:
            if (!std::isfinite(value.real) || value.real < 0 || value.real > std::numeric_limits<float>::max()) {
                basalt::log::error("basalt", "--lptune-strength must be finite and nonnegative");
                code = 2;
                return true;
            }
            o.lptune_strength_given = true;
            o.lptune_strength = (float) value.real;
            break;
        default: return false;
        }
        return true;
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.lptune && (o.lptune_strength_given || !o.lptune_file.empty())) {
            basalt::log::error("basalt", "--lptune-file and --lptune-strength require --lptune");
            return 2;
        }
        if (o.lptune) {
            if ((!o.serve && !o.gpu_plan) || o.diag_batch_check) {
                basalt::log::error("basalt", "LPTune requires basalt serve");
                return 2;
            }
            // Never turn state from a generated continuation into a later native prompt.
            o.prefill_only_cache = true;
            if (o.batch > 1) {
                basalt::log::error("basalt", "LPTune prompt caching requires a single slot");
                return 2;
            }
            o.batch = 1;
            o.conversation_cache_mib = 0;
            o.conversation_cache_disk_mib = 0;
            o.conversation_cache_dir.clear();
            if (o.lptune_strength > 0) o.lossy.push_back({"--lptune", "the learned edit changes the recurrent state the response continues from"});
            if (moe_) return 2;
            if (o.lptune_file.empty()) {
                o.lptune_file = (std::filesystem::u8path(o.model).parent_path() / "lptune.safetensors").string();
            }
        }
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt qwen35")) return code;
        if ((o.kv == "nvfp4" || o.kv == "k8v5") && o.kv_resident > 0) {
            basalt::log::error("basalt qwen35", "--kv %s keeps every cell on the card: leave --kv-resident off", o.kv.c_str());
            return 2;
        }
        if (const auto code = model::check_rope_flags(o.rope, "basalt qwen35")) return code;
        if (o.kv_resident < 0) {
            basalt::log::error("basalt qwen35", "--kv-resident %lld: cells per attention layer kept in VRAM, or 0 (all)",
                               (long long) o.kv_resident);
            return 2;
        }
        int spec_limit = 16;
        if (o.spec_given && o.spec > 16 && !moe_) {
            core::ModelFile file;
            std::string err;
            if (file.open(o.model, err) && file.load_meta(err)) {
                const core::Json* tensors = file.meta().get("tensors");
                if (tensors && tensors->get("dflash.selector.unary_scale")) spec_limit = 32;
            }
        }
        if (o.spec_given && (o.spec < 0 || o.spec > spec_limit)) {
            basalt::log::error("basalt qwen35", "--spec %d: 0 (off) to %d", o.spec, spec_limit);
            return 2;
        }
        if (!o.spec_given) o.spec = has_drafter(o.model) ? default_spec() : 0;
        if (o.spec >= 2 && !has_drafter(o.model)) {
            basalt::log::warn("basalt qwen35", "--spec %d off: the pack has no drafter layer", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }

private:
    static constexpr int kMaxRunning = 64;
    // a routed-expert layer reads a different expert set for each row of a window, so its best window is shorter
    int default_spec() const { return moe_ ? 8 : 16; }
    static bool has_drafter(const std::string& path) {
        core::ModelFile file;
        std::string err;
        if (path.empty() || !file.open(path, err) || !file.load_meta(err)) return false;
        const core::Json* t = file.meta().get("tensors");
        return t != nullptr && (t->get("mtp.fc.weight") != nullptr || t->get("dflash.fc.0.weight") != nullptr);
    }
    bool moe_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(false); }
std::unique_ptr<model::ModelAdapter> make_moe_adapter() { return std::make_unique<Adapter>(true); }

}  // namespace basalt::models::qwen35

// The routed-expert variant is the same adapter and layers with a routed-expert FFN, so it is registered from this library
// as its own architecture id; the composition root finds it as basalt::models::qwen35moe::make_adapter().
namespace basalt::models::qwen35moe {
std::unique_ptr<model::ModelAdapter> make_adapter() { return qwen35::make_moe_adapter(); }
}  // namespace basalt::models::qwen35moe
