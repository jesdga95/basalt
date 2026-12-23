// DeepSeek-V4.1-Flash adapter: registers the architecture, validates and describes the file from its
// `deepseek41.*` metadata, and loads the pack into a DsModel.
#include "models/deepseek41/adapter.hpp"

#include "basalt/log.hpp"
#include "basalt/program/options.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/meta.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr float kRoutePriorBare = 0.1f;   // --route-prior alone: on the biased score, which runs about 0.5 to 3

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return "deepseek41"; }

    std::string validate(const GgufFile& g) const override { return validate_meta(g); }

    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }

    // the routing order of the experts, and the drafter's ranking of each stage's experts (one for every pack)
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key == "deepseek41-40x384") return {key + ".prof", dspark_ranking_file()};
        return {dspark_ranking_file()};
    }

    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<DsModel>(); }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        // the Engram table; its row geometry comes from the pack's meta.engram
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 256, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "deepseek"}; }

    // <｜DSML｜ calls>, <｜DSML｜ invoke name="N">, <｜DSML｜ parameter name="P" string="true|false">
    program::grammar::ToolForm tool_form() const override {
        const std::string dsml = "\xef\xbd\x9c" "DSML\xef\xbd\x9c";
        program::grammar::ToolForm f;
        f.call_open = "<" + dsml + " calls>\n";
        f.call_close = "\n</" + dsml + " calls>";
        f.fn_open = "<" + dsml + " invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</" + dsml + " invoke>";
        f.fn_close_empty = "\n" + f.fn_close;   // the template's call with no parameter: ">\n\n</invoke>"
        f.param_open = "<" + dsml + " parameter name=\"";
        f.param_mid_text = "\" string=\"true\">";
        f.param_mid_value = "\" string=\"false\">";
        f.param_close = "</" + dsml + " parameter>\n";
        f.text_end = "</" + dsml + " parameter>";
        f.calls_share_block = true;
        f.trigger = "<" + dsml + " calls>";
        return f;
    }

    PreTokenizer pretokenizer() const override { return {"joyai-llm", pretok_joyai}; }

    /// Peer: the second cards hold experts, each a contiguous block of layers. Split: the layers divide between two cards.
    int max_slots() const override { return kMaxRows; }   // one row each of a batch window
    // the compressed caches always back from each card's pool (--kv-pool full|N holds a floor of it)
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // a prompt reads on the serving thread with the windows between its chunks (Session::prefill_beside_rows)
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }   // peer/split; peer_ada: prefill_ffn.cu builds for sm_89
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { DsModel::plan_memory(ask, out); }


    bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args,
                    program::CommonOptions& o, int& code) const override {
        const char* text = value.text;
        switch (row.id) {
        case model::Flag::draft_experts:
            o.draft_experts = (int) value.number;
            return true;
        case model::Flag::ple_row_cache:
            o.engram_cache_rows = value.number;
            return true;
        case model::Flag::control_vector: o.cvec_files.push_back({text, 1.0f}); return true;
        case model::Flag::control_vector_scaled: {
            // FILE:SCALE, comma-separated; the LAST colon splits (as in qwen4exp's flags.cpp)
            std::stringstream list(args.next(row.name));
            std::string item;
            while (std::getline(list, item, ',')) {
                const size_t colon = item.rfind(':');
                char* end = nullptr;
                const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
                if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                    basalt::log::error("basalt", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                    code = 2;
                    return true;
                }
                o.cvec_files.push_back({item.substr(0, colon), sc});
            }
            return true;
        }
        case model::Flag::control_vector_layer_range: {
            model::FlagValue first, last;
            if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, first, code)) return true;
            if (!model::read_number(row.name, args.next(row.name), model::FlagKind::Int, last, code)) return true;
            o.cvec_first = (int) first.number;
            o.cvec_last = (int) last.number;
            return true;
        }
        case model::Flag::cvec_mode: o.cvec_mode = std::string(text) == "project" ? 0 : 1; return true;   // add otherwise
        case model::Flag::cvec_dir: {
            const std::string d = args.next(row.name);
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) {
                model::FlagValue layer;
                if (!model::read_number(row.name, d.c_str() + 7, model::FlagKind::Int, layer, code)) return true;
                o.cvec_single = (int) layer.number;
            } else {
                basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str());
                code = 2;
                return true;
            }
            return true;
        }
        default: return false;
        }
    }

    model::KvFormats kv_formats() const override { return {{"fp8"}, {"fp16"}}; }

    // A context the pack refuses is refused with the flags, before anything loads; the memory check needs the card.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        CacheFormat fmt = CacheFormat::Fp8;
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt deepseek41")) return code;
        if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
        (void) ctxp::cache_format(o.kv, fmt);   // the list took the name
        if (o.ple_io != "direct" && o.ple_io != "ram") {
            basalt::log::error("basalt deepseek41", "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
            return 2;
        }
        if (o.engram_cache_rows < 0 || o.engram_cache_rows > UINT32_MAX) {
            basalt::log::error("basalt deepseek41", "--ple-row-cache must fit an unsigned 32-bit row count");
            return 2;
        }
        if (o.draft_experts < 0 || o.draft_experts > 128 || o.draft_experts % 32 != 0) {
            basalt::log::error("basalt deepseek41", "--draft-experts %d: 32, 64, 96 or 128, or 0 for all", o.draft_experts);
            return 2;
        }
        core::ModelFile file;
        std::string err;
        const bool opened = !o.model.empty() && file.open(o.model, err, true);
        const bool drafter = opened && file.find("dspark/gguf") != nullptr;
        // the pack's drafter offers a whole block (the window policy takes the rows that pay) unless --spec caps it;
        // a token file drafts in its place
        if (!o.spec_given) {
            o.spec = drafter ? (o.suffix_draft > 0 ? kMaxT : kDsparkBlock + 1) : (o.suffix_draft > 0 ? kMaxT : 0);
            if (opened && !drafter)
                basalt::log::info("basalt deepseek41", "no dspark/gguf section: %s", o.spec >= 2 ? "prompt lookup" : "plain decode");
        }
        if (o.spec >= 2 && o.spec_oracle.empty() && !drafter && o.suffix_draft <= 0) {
            basalt::log::warn("basalt deepseek41", "--spec %d off: the pack has no dspark/gguf section", o.spec);
            o.spec = 0;
        }
        const bool meta = opened && file.load_meta(err);
        const core::Json* kv = meta ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* geo = meta ? file.meta().get("geometry") : nullptr;
        const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
        if (const std::optional<int> c = model::finish_route_flags(o, used ? (int) used->num() : 0, kRoutePriorBare, "basalt deepseek41"))
            return c;
        if (!meta) return std::nullopt;
        const core::Json* native = kv ? kv->get("deepseek41.context_length") : nullptr;
        const ctxp::Plan p = ctxp::plan_context(o.max_context, native ? (int64_t) native->u64() : 0, UINT64_MAX, {}, fmt);
        if (p.error.empty()) return std::nullopt;
        basalt::log::error("basalt deepseek41", "%s", p.error.c_str());
        return 2;
    }

    // The disk tier's records count positional cells; this model's caches keep compressed rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "end\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c>"}, "<\xef\xbd\x9cUser\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "deepseek_image\xef\xbd\x9c>", "", "", ""};   // its User token opens no reply
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::deepseek41
