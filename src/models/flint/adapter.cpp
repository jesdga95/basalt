// Flint adapter: registers the architecture, validates and describes the file from its `flint.*` metadata, and loads
// the pack into a FlintModel. Text only, no drafter.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/program/options.hpp"
#include "models/flint/meta.hpp"
#include "models/flint/model.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"

#include <algorithm>

namespace basalt::models::flint {
namespace {

// The tokenizer's three splits in turn:
//   \p{N}{1,3}
//   [U+4E00-U+9FA5 U+3040-U+30FF]+
//   <the two cased-letter alternatives of pretok_cased.hpp>| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// The third runs on each stretch the first two leave, so its (?!\S) sees that stretch's end. Text no alternative
// matches (a control or format character) is a piece of its own run.
void split_words(const char* text, size_t begin, size_t end, std::vector<size_t>& ends, std::vector<size_t>& word) {
    namespace tk = program::tokenizer;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* table = tk::cpt_flag_table();
    constexpr uint16_t kWord = tk::kLetter | tk::kMark;
    constexpr uint16_t kPunct = tk::kPunctuation | tk::kSymbol;

    size_t done = begin;   // where the last piece ended
    const auto add = [&](size_t from, size_t to) {
        if (from > done) ends.push_back(from);
        ends.push_back(to);
        done = to;
    };
    for (size_t pos = begin; pos < end;) {
        const tk::DecodedCp cur = tk::peek_cp(s, end, table, pos);
        const tk::DecodedCp next = tk::peek_cp(s, end, table, cur.next);

        const bool prefixed = cur.cp != '\r' && cur.cp != '\n' && !(cur.fl & tk::kNumber) && (next.fl & kWord);
        if ((cur.fl & kWord) || prefixed) {
            // The letter run here, with room for a contraction: every piece that starts in it is a letter alternative's.
            size_t run = (cur.fl & kWord) ? cur.next : next.next;
            while (run < end) {
                const tk::DecodedCp c = tk::peek_cp(s, end, table, run);
                if (!(c.fl & kWord)) break;
                run = c.next;
            }
            tk::pretok_cased(text + pos, std::min(run + 3, end) - pos, word, {true, false});
            const size_t from = pos;
            for (const size_t e : word) {
                add(pos, from + e);
                pos = from + e;
                if (pos >= run) break;
            }
            continue;
        }

        // ' '?[\p{P}\p{S}]+[\r\n]*
        if ((cur.fl & kPunct) || (cur.cp == ' ' && (next.fl & kPunct))) {
            size_t q = (cur.fl & kPunct) ? cur.next : next.next;
            while (q < end) {
                const tk::DecodedCp c = tk::peek_cp(s, end, table, q);
                if (!(c.fl & kPunct)) break;
                q = c.next;
            }
            while (q < end && (s[q] == '\r' || s[q] == '\n')) ++q;
            add(pos, q);
            pos = q;
            continue;
        }

        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if (cur.fl & tk::kWhitespace) {
            size_t q = pos, last = pos, newline = 0, count = 0;
            while (q < end) {
                const tk::DecodedCp c = tk::peek_cp(s, end, table, q);
                if (!(c.fl & tk::kWhitespace)) break;
                last = q;
                q = c.next;
                ++count;
                if (c.cp == '\r' || c.cp == '\n') newline = q;
            }
            const size_t to = newline ? newline : (q < end && count > 1) ? last : q;
            add(pos, to);
            pos = to;
            continue;
        }

        pos = cur.next;
    }
    if (end > done) ends.push_back(end);
}

void pretok_flint(const char* text, size_t size, std::vector<size_t>& ends) {
    namespace tk = program::tokenizer;
    const uint8_t* s = reinterpret_cast<const uint8_t*>(text);
    const uint16_t* table = tk::cpt_flag_table();
    std::vector<size_t> word;
    ends.clear();
    size_t rest = 0;   // the start of the text that is neither a number nor CJK
    for (size_t pos = 0; pos < size;) {
        const tk::DecodedCp cur = tk::peek_cp(s, size, table, pos);
        const bool number = cur.fl & tk::kNumber;
        if (!number && !tk::is_cjk_kana(cur.cp)) {
            pos = cur.next;
            continue;
        }
        split_words(text, rest, pos, ends, word);
        pos = cur.next;
        for (int n = 1; pos < size && (!number || n < 3); ++n) {
            const tk::DecodedCp c = tk::peek_cp(s, size, table, pos);
            if (number ? !(c.fl & tk::kNumber) : !tk::is_cjk_kana(c.cp)) break;
            pos = c.next;
        }
        ends.push_back(pos);
        rest = pos;
    }
    split_words(text, rest, size, ends, word);
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<FlintModel>(); }
    void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& out) const override { flint::plan_memory(ask, out); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "flint"}; }
    std::vector<std::string> shipped_profiles(const std::string&) const override { return {}; }
    // A call: <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<tool_call>";
        f.call_close = "</tool_call>";
        f.param_open = "<arg_key>";
        f.param_mid_text = f.param_mid_value = "</arg_key><arg_value>";
        f.param_close = "</arg_value>";
        f.text_end = "</arg_value>";
        f.trigger = "<tool_call>";
        return f;
    }
    // A reply's thinking: <think> ... </think>, then the answer (the model writes <think> itself).
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.reply_opens_think = true;
        return f;
    }
    PreTokenizer pretokenizer() const override { return {"flint", pretok_flint}; }
    program::GpuModes gpu_modes() const override { return {0, 0, 0}; }
    // the slots back their caches from the KV pool and pack into batch windows
    int max_slots() const override { return kMaxSlots; }
    bool pooled_slots(const program::CommonOptions&) const override { return true; }
    model::KvFormats kv_formats() const override { return {model::KvFormat{"fp16"}}; }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt flint")) return code;
        if (!o.spec_given) o.spec = 0;   // no drafter
        return std::nullopt;
    }

    // A reply ends at <|end_of_text|> or at the role token of a next turn; <|assistant|> opens the model's own.
    model::TokenNames token_names() const override {
        return {{"<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>"}, "<|assistant|>", "", "", "", ""};
    }

private:
    static constexpr int kMaxSlots = 64;
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::flint
