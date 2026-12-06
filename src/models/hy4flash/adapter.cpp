// Hy4-flash adapter: registers the architecture, validates and describes the file from its `hy_v4_flash.*` metadata, and
// loads the pack into a Hy4Model.
#include "models/hy4flash/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/program/options.hpp"
#include "models/hy4flash/dfly.hpp"   // DFLY HOOK
#include "models/hy4flash/meta.hpp"
#include "models/hy4flash/model.hpp"

#include <string_view>

#include <cstdlib>
#include <sstream>

namespace basalt::models::hy4flash {
namespace {

constexpr float kRoutePriorBare = 0.01f;   // --route-prior alone: on the biased score (a sigmoid plus its bias)
constexpr const char* kDefaultHytkSuffix = ":opensource";

// Resolves the pack's HYTK tag suffix (e.g. ":opensource" or ":6124c78e") from tokenizer/vocab.json.
std::string hytk_suffix_from_vocab(std::string_view vocab_json) {
    program::json::Scan sc{vocab_json};
    if (!sc.eat('{')) return kDefaultHytkSuffix;
    std::string key;
    std::string think_suf;
    std::string end_suf;
    static constexpr std::string_view kCallsPre = "<tool_calls:";
    static constexpr std::string_view kThinkPre = "<think:";
    static constexpr std::string_view kEndPre = "<\xef\xbd\x9c" "hy_end:";
    static constexpr std::string_view kEndTail = "\xef\xbd\x9c>";
    if (!sc.eat('}')) {
        do {
            int64_t id = 0;
            if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) break;
            if (key.size() > kCallsPre.size() + 1 && key.compare(0, kCallsPre.size(), kCallsPre) == 0 && key.back() == '>') {
                return key.substr(kCallsPre.size() - 1, key.size() - kCallsPre.size());
            }
            if (think_suf.empty() && key.size() > kThinkPre.size() + 1 &&
                key.compare(0, kThinkPre.size(), kThinkPre) == 0 && key.back() == '>') {
                think_suf = key.substr(kThinkPre.size() - 1, key.size() - kThinkPre.size());
            }
            if (end_suf.empty() && key.size() > kEndPre.size() + kEndTail.size() &&
                key.compare(0, kEndPre.size(), kEndPre) == 0 &&
                key.compare(key.size() - kEndTail.size(), kEndTail.size(), kEndTail) == 0) {
                end_suf = key.substr(kEndPre.size() - 1, key.size() - kEndPre.size() - kEndTail.size() + 1);
            }
        } while (sc.eat(','));
    }
    if (!think_suf.empty()) return think_suf;
    if (!end_suf.empty()) return end_suf;
    return kDefaultHytkSuffix;
}

std::string hytk_suffix(const core::ModelFile& file) {
    std::vector<uint8_t> text;
    std::string err;
    if (!core::read_range(file.range("tokenizer/vocab.json"), text, err)) return kDefaultHytkSuffix;
    return hytk_suffix_from_vocab(std::string_view((const char*) text.data(), text.size()));
}

program::grammar::ToolForm make_tool_form(const std::string& suf) {
    program::grammar::ToolForm f;
    f.call_open = "<tool_calls" + suf + ">";
    f.call_close = "</tool_calls" + suf + ">";
    f.fn_open = "<tool_call" + suf + ">";
    f.fn_mid = "";
    f.fn_close = "</tool_call" + suf + ">";
    f.param_open = "<arg_key" + suf + ">";
    f.param_mid_text = "</arg_key" + suf + "><arg_value" + suf + ">";
    f.param_mid_value = "</arg_key" + suf + "><arg_value" + suf + ">";
    f.param_close = "</arg_value" + suf + ">";
    f.text_end = "</arg_value" + suf + ">";
    f.calls_share_block = true;
    f.trigger = "<tool_calls" + suf + ">";
    return f;
}

program::grammar::ReplyForm make_reply_form(const std::string& suf) {
    program::grammar::ReplyForm f;
    f.think_open = "<think" + suf + ">";
    f.think_close = "</think" + suf + ">";
    return f;
}

class Adapter final : public model::ModelAdapter {
public:
    explicit Adapter(const char* name) : name_(name) {}
    const char* arch() const override { return name_; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<Hy4Model>(); }

    // the routing order of the experts: decode routing over prose, code, conversation, structured output and agent turns
    std::vector<std::string> shipped_profiles(const std::string& key) const override {
        if (key != "hy4flash-42x512") return {};
        return {key + ".prof"};
    }

    std::vector<model::SideTableSpec> side_tables(const model::ModelDesc&) const override {
        return {{model::SideTableSpec::Kind::Engram, "per_layer_token_embd.weight", 96, 0}};
    }

    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "hy_v4"}; }

    // <tool_calls:suf><tool_call:suf>NAME<arg_key:suf>K</arg_key:suf><arg_value:suf>V</arg_value:suf></tool_call:suf></tool_calls:suf>
    program::grammar::ToolForm tool_form() const override { return make_tool_form(kDefaultHytkSuffix); }
    program::grammar::ToolForm tool_form(const core::ModelFile& file) const override {
        return make_tool_form(hytk_suffix(file));
    }
    program::grammar::ReplyForm reply_form() const override { return make_reply_form(kDefaultHytkSuffix); }
    program::grammar::ReplyForm reply_form(const core::ModelFile& file) const override {
        return make_reply_form(hytk_suffix(file));
    }

    PreTokenizer pretokenizer() const override { return {"hy_v4", pretok_hy4}; }
    int max_slots() const override { return kBatchRows; }   // one row each of a batch window
    // the latent caches and the slots' state back from each card's KV pool (--kv-pool off is refused at the flags)
    int pool_slots(const program::CommonOptions&) const override { return kBatchRows; }
    // a prompt reads alone: its chunks lend the expert tier and the CPU pool that the windows use
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    program::GpuModes gpu_modes() const override { return {kMaxSecondCards + 1, 2, 0, true}; }   // peer: experts by layer block; split: the layer split; peer_ada: ops.cu builds for sm_89

    // --kv (the sparse layers' latent rows, fp16 by default or fp8), --ple-io (Engram table reads) and, DFLY HOOK, --spec and its companions as DeepSeek's
    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (model::parse_route_flag(a, args, o.route, code)) return true;
        if (a == "--diag-rows") {
            o.diag_rows = std::atoi(args.next("--diag-rows"));
            return true;
        }
        if (a == "--kv") {
            o.kv = args.next("--kv");
            return true;
        }
        if (a == "--ple-io") {
            o.ple_io = args.next("--ple-io");
            return true;
        }
        // Control vectors (issue #964's model-specific wiring): the same five flags qwen4exp's flags.cpp parses, so a
        // pack steers with the same command line as a Flash-Next one.
        if (a == "--control-vector") { o.cvec_files.push_back({args.next("--control-vector"), 1.0f}); return true; }
        if (a == "--control-vector-scaled") {
            // FILE:SCALE, comma-separated; the LAST colon splits (as in qwen4exp's flags.cpp)
            std::stringstream list(args.next("--control-vector-scaled"));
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
        if (a == "--control-vector-layer-range") {
            o.cvec_first = std::atoi(args.next("--control-vector-layer-range"));
            o.cvec_last = std::atoi(args.next("--control-vector-layer-range"));
            return true;
        }
        if (a == "--cvec-mode") {
            const std::string m = args.next("--cvec-mode");
            if (m == "project") o.cvec_mode = 0;
            else if (m == "add") o.cvec_mode = 1;
            else { basalt::log::error("basalt", "--cvec-mode: add or project, got '%s'", m.c_str()); code = 2; return true; }
            return true;
        }
        if (a == "--cvec-dir") {
            const std::string d = args.next("--cvec-dir");
            if (d == "per-layer") o.cvec_single = -1;
            else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
            else { basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); code = 2; return true; }
            return true;
        }
        return dfly_parse_flag(a, args, o);
    }

    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (!o.kv.empty() && o.kv != "fp16" && o.kv != "fp8" && o.kv != "f32") {
            basalt::log::error("basalt hy4flash", "--kv %s: the latent caches are fp16 (the default) or fp8", o.kv.c_str());
            return 2;
        }
        if (o.ple_io != "direct" && o.ple_io != "ram") {
            basalt::log::error("basalt hy4flash", "--ple-io %s: direct (the default) or ram", o.ple_io.c_str());
            return 2;
        }
        if (!o.kv_pool) {
            basalt::log::error("basalt hy4flash", "--kv-pool off: Hy4-flash's caches always back from each card's KV pool");
            return 2;
        }
        dfly_finish_flags(o);
        int top_k = 0;
        if (o.route.tail_skip != 0 || o.route.prior != 0.0f) {   // the routed experts per token, from the pack
            core::ModelFile file;
            std::string err;
            const core::Json* geo = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("geometry") : nullptr;
            const core::Json* used = geo ? geo->get("expert_used_count") : nullptr;
            top_k = used ? (int) used->num() : 0;
        }
        return model::finish_route_flags(o, top_k, kRoutePriorBare, "basalt hy4flash");
    }

    // The pack's own special tokens, by name: their suffix differs between the packs (the test pack's GGUF carries a hash, the
    // release `opensource`), so the names take a `*`. <hy_end> ends a reply, <hy_start> opens a turn, a run of
    // <hy_image_pad> holds a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<\xef\xbd\x9c" "hy_end:*\xef\xbd\x9c>"}, "<\xef\xbd\x9c" "hy_start:*\xef\xbd\x9c>",
                "<\xef\xbd\x9c" "hy_image\xe2\x96\x81pad:*\xef\xbd\x9c>", "", "", ""};
    }

private:
    const char* name_;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() {
    // The test pack made from the AngelSlim GGUF keeps that file's `general.architecture` (hy_v4_flash) in its gguf_kv, which is
    // what the registry looks an adapter up by; the same adapter answers to it. Packs written with hy4flash need no alias.
    if (model::find_adapter(kGgufArch) == nullptr) model::register_adapter(std::make_unique<Adapter>(kGgufArch));
    return std::make_unique<Adapter>("hy4flash");
}

}  // namespace basalt::models::hy4flash
