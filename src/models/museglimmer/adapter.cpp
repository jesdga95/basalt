// Muse Glimmer adapter: registers the architecture, validates and describes the file from its `museglimmer.*` metadata, and
// loads the pack into a MuseGlimmerModel.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::museglimmer {
namespace {

// The release's tokenizer.json splits with OpenAI's o200k expression (llama.cpp's GPT4O pre-type): the shared cased split
// with its contractions and digits in groups of three from the left (program/tokenizer/pretok_cased.hpp); it sets
// ignore_merges (a piece that is a vocabulary entry is that one token).
void pretok_museglimmer(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {true, false});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<MuseGlimmerModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { museglimmer::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "museglimmer"}; }
    // A call is a message to the tool: <|start|>assistant to=NAME<|message|>, then
    // <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n...
    // </atem:invoke>\n</atem:function_calls>, a string value as its text, any other as JSON. A later call opens a message
    // of its own after <|eom|>.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<atem:function_calls>\n";
        f.call_close = "</atem:function_calls>";
        f.fn_open = "<atem:invoke name=\"";
        f.fn_mid = "\">\n";
        f.fn_close = "</atem:invoke>\n";
        f.param_open = "<atem:parameter name=\"";
        f.param_mid_text = "\">";
        f.param_mid_value = "\">";
        f.param_close = "</atem:parameter>\n";
        f.text_end = "</atem:parameter>";
        f.text_never = {"</atemp", "</atemi", "</atemf"};   // </atemparameter> and the like: the closing tag without its colon
        f.trigger = "<atem:function_calls>";
        f.trigger_pattern = "<\\|message\\|>\\n?(<atem:function_calls>)";
        // several calls are messages of one reply: <|eom|>, then the next to the tool (the last ends on <|eot|>)
        f.call_head = " to=";
        f.call_join = "<|eom|><|start|>assistant to=";
        f.call_join_end = "<|message|>";
        f.call_start = "<atem";   // a tag that breaks off here (<atem<|message|>, <ateminvoke) never reaches the trigger
        f.call_note = " constrain=";
        f.think_to = "self";
        return f;
    }
    // The reply's messages: " to=self<|message|>" the thinking, " to=user<|message|>" the answer, to=NAME a call.
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.answer_header = " to=user<|message|>";
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"museglimmer", pretok_museglimmer, true}; }
    // gpu-mode split over up to 8 cards (split.hpp); no peer: a dense model has no experts to lend
    // the split fills the main card first: a later card is often the slower one
    program::GpuModes gpu_modes() const override { return {0, kSplitCards, 0, false, true}; }
    // the slots back their caches from the KV pool and pack into batch windows of kBatchRows rows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    // --kv: the attention caches
    model::KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}, {"int8"}, {"nvfp4"}, {"zha", true}}; }
    bool kv_resident_host() const override { return true; }
    bool kv_resident_auto() const override { return true; }
    // the pack's DFlash 2 drafter runs in windows of its block (16) unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 && draft_block(o.model) ? o.spec : 0;
        return o.kv == "zha" ? 0 : draft_block(o.model, true);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt museglimmer")) return code;
        if (!o.ablate_file.empty()) {
            uint64_t bytes = 0;
            if (!platform::file_size(o.ablate_file, bytes) || bytes == 0) {
                basalt::log::error("basalt museglimmer", "--ablate %s: cannot read the ablation file", o.ablate_file.c_str());
                return 2;
            }
        }
        if (o.kv == "zha") {
            if ((o.spec_given && o.spec != 0) || o.max_running > 1) {
                basalt::log::error("basalt museglimmer", "--kv zha requires --spec 0 and --max-running 1");
                return 2;
            }
            o.lossy.push_back({"--kv=zha", "--kv zha approximates distant attention using chunk summaries"});
            o.suffix_draft = 0;
            o.spec = 0;
            return std::nullopt;
        }
        // A cut inside a chunk's first window can switch those rows from prompt to decode arithmetic.
        if (o.prompt_cache_every % kCheckpointGrid != 0) {
            basalt::log::error("basalt museglimmer", "--prompt-cache-every must be a multiple of %d tokens", kCheckpointGrid);
            return 2;
        }
        if (o.kv_resident > 0) {
            basalt::log::error("basalt museglimmer", "--kv-resident %lld: museglimmer supports 0, host, or auto",
                               (long long) o.kv_resident);
            return 2;
        }
        const int block = draft_block(o.model, !o.spec_given);
        if (o.spec_given && (o.spec < 0 || o.spec > kRows)) {
            basalt::log::error("basalt museglimmer", "--spec %d: 0 (off) to %d", o.spec, kRows);
            return 2;
        }
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            basalt::log::warn("basalt museglimmer", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // <|eot|> ends a reply and <|end_of_text|> the text; <|eom|> only ends one message of a reply (its reasoning to
    // "self", an update to "commentary"), which goes on with the next <|start|>assistant. <|start|> opens a message, the
    // role word after it; <|patch|> holds a picture's rows.
    model::TokenNames token_names() const override {
        return {{"<|eot|>", "<|end_of_text|>"}, "<|start|>", "<|patch|>", "<|video|>", "assistant", "system"};
    }

private:
    static constexpr int kMaxSlots = 64;
    // the drafter's block (its widest window) when the pack holds one, else 0
    static int draft_block(const std::string& path, bool automatic = false) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const auto* native = kv ? kv->get("museglimmer.native_gguf") : nullptr;
        if (automatic && native && native->b) return 0;
        const core::Json* n = kv ? kv->get("museglimmer.dflash.block_size") : nullptr;
        return n ? std::min(kRows, (int) n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::museglimmer
