// src/program/grammar/guard_vocab.inc - pack vocab decoding and tag helpers extracted from guard.cpp.
#pragma once

namespace {

using json::next_cp;
using json::put_utf8;
using json::Scan;

// the byte-level BPE spelling: a printable byte stands for itself, the others for U+0100 upward in byte order
struct ByteAlphabet {
    int16_t from_cp[324];
    ByteAlphabet() {
        for (auto& v : from_cp) v = -1;
        uint32_t next = 256;
        for (int b = 0; b < 256; ++b) {
            const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            from_cp[plain ? (uint32_t) b : next++] = (int16_t) b;
        }
    }
};

const ByteAlphabet& char_to_byte() {
    static const ByteAlphabet table;
    return table;
}

ReplyForm g_reply_form;

// True when a control token's literal text appears in the active tool-call form (so the grammar trie and lazy trigger
// can match it by bytes). Single-character tokens are excluded so punctuation cannot collide.
bool in_tool_form(const ToolForm& tf, const std::string& key) {
    if (key.size() < 2) return false;
    for (const std::string* s : {&tf.call_open, &tf.call_close, &tf.fn_open, &tf.fn_mid, &tf.fn_close,
                                 &tf.fn_close_empty, &tf.param_open, &tf.param_mid_text, &tf.param_mid_value,
                                 &tf.param_close, &tf.text_end, &tf.trigger, &tf.call_head, &tf.call_join, &tf.call_join_end}) {
        if (!s->empty() && s->find(key) != std::string::npos) return true;
    }
    return false;
}

}  // namespace

void set_reply_form(const ReplyForm& form) { g_reply_form = form; }
const ReplyForm& reply_form() { return g_reply_form; }

bool decode_pack_bytes(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                       const std::vector<int32_t>& end_ids, std::vector<std::string>& bytes,
                       PackVocab& out, std::string& err) {
    std::vector<int8_t> types(n_vocab, -1);
    {
        Scan sc{types_json};
        if (!sc.eat('[')) { err = "token_type.json: not an array"; return false; }
        size_t id = 0;
        if (!sc.eat(']')) {
            do {
                int64_t t = 0;
                if (!sc.integer(t)) { err = "token_type.json: bad entry"; return false; }
                if (id < n_vocab) types[id] = (int8_t) t;
                ++id;
            } while (sc.eat(','));
        }
    }
    std::vector<uint8_t> is_end_id(n_vocab, 0);
    for (int32_t e : end_ids) {
        if (e >= 0 && (size_t) e < n_vocab) is_end_id[(size_t) e] = 1;
    }
    bytes.assign(n_vocab, std::string());
    out.think_open = out.think_close = out.block_header = out.answer_open = out.header_end = -1;
    out.framing.clear();
    const ReplyForm& form = reply_form();
    const ToolForm& tform = tool_form();
    const bool blocks = !form.header.empty();
    out.reply_opens_think = !blocks && form.reply_opens_think;
    const auto& to_byte = char_to_byte();
    Scan sc{vocab_json};
    if (!sc.eat('{')) { err = "vocab.json: not an object"; return false; }
    std::string key;
    if (!sc.eat('}')) {
        do {
            int64_t id = 0;
            if (!sc.str(key) || !sc.eat(':') || !sc.integer(id)) { err = "vocab.json: bad entry"; return false; }
            if (id < 0 || (size_t) id >= n_vocab) continue;
            const int ty = types[(size_t) id];
            std::string& b = bytes[(size_t) id];
            if (ty == 3 || ty == 4) {   // thinking and block markers may be control or user-defined added tokens
                if (blocks && key == form.header) out.block_header = (int32_t) id;
                else if (key == form.think_open) out.think_open = (int32_t) id;
                else if (key == form.think_close) out.think_close = (int32_t) id;
                else if (blocks && key == form.answer_open) out.answer_open = (int32_t) id;
            }
            if (ty == 5 || ty == 6) continue;   // unused and byte entries never appear as text
            if (ty == 3) {
                // Control tokens referenced by the active tool form keep their literal text so tool grammars and
                // triggers can match them; turn-ending control tokens stay non-text.
                if (!is_end_id[(size_t) id] && in_tool_form(tform, key)) {
                    b = key;
                    out.framing.push_back((int32_t) id);
                    if (key == tform.call_join_end) out.header_end = (int32_t) id;
                }
                continue;
            }
            if (ty == 4) {
                b = key;   // an added token keeps its literal text
                continue;
            }
            for (size_t i = 0; i < key.size();) {
                const uint32_t cp = next_cp(key, i);
                if (cp < 324 && to_byte.from_cp[cp] >= 0) b += (char) to_byte.from_cp[cp];
                else put_utf8(b, cp);
            }
        } while (sc.eat(','));
    }
    if (!sc.eat('}')) { err = "vocab.json: unterminated"; return false; }
    return true;
}

bool vocab_from_pack(std::string_view vocab_json, std::string_view types_json, size_t n_vocab,
                     const std::vector<int32_t>& end_ids, PackVocab& out, std::string& err) {
    std::vector<std::string> bytes;
    if (!decode_pack_bytes(vocab_json, types_json, n_vocab, end_ids, bytes, out, err)) return false;
    const ReplyForm& form = reply_form();
    const bool blocks = !form.header.empty();
    std::vector<int32_t> ends = end_ids;
    if (blocks && (out.block_header < 0 || out.think_close < 0))   // not this vocabulary's form: no thinking known
        out.think_open = out.think_close = out.block_header = out.answer_open = -1;
    // When the block end is also a literal tool-form delimiter, keep it out of Vocab::end_ids so tool grammars can
    // match it in the trie; Guard gates it directly during block-answer phases.
    if (out.block_header >= 0 && bytes[(size_t) out.think_close].empty() &&
        std::find(ends.begin(), ends.end(), out.think_close) == ends.end())
        ends.push_back(out.think_close);   // the answer block's end: allowed where the grammar can end
    out.vocab = std::make_shared<const Vocab>(std::move(bytes), std::move(ends));
    return true;
}

namespace {

// The grammar takes any text here: a parameter's value or a JSON string, no part of a call's own spelling.
bool takes_text(const GrammarState& st) { return st.allows("q") && st.allows("7") && st.allows(" "); }

std::string_view skip_blank(std::string_view s) {
    const size_t at = s.find_first_not_of(" \t\r\n");
    return at == std::string_view::npos ? std::string_view() : s.substr(at);
}

// The end of a tag completed by the token at 'from', even when the tag spans several tokens.
size_t tag_end(std::string_view text, size_t from, std::string_view tag) {
    const size_t at = text.find(tag, from >= tag.size() ? from - tag.size() + 1 : 0);
    return at == std::string_view::npos ? at : at + tag.size();
}

// The text without the whitespace around it, Unicode's too, as the reply's parser takes it off a header.
std::string_view trim(std::string_view s) {
    static constexpr std::string_view kSpaces[] = {
        " ", "\t", "\n", "\v", "\f", "\r", "\x1c", "\x1d", "\x1e", "\x1f", "\xc2\x85", "\xc2\xa0", "\xe1\x9a\x80",
        "\xe2\x80\x80", "\xe2\x80\x81", "\xe2\x80\x82", "\xe2\x80\x83", "\xe2\x80\x84", "\xe2\x80\x85", "\xe2\x80\x86", "\xe2\x80\x87",
        "\xe2\x80\x88", "\xe2\x80\x89", "\xe2\x80\x8a", "\xe2\x80\xa8", "\xe2\x80\xa9", "\xe2\x80\xaf", "\xe2\x81\x9f", "\xe3\x80\x80"};
    for (bool more = true; more;) {
        more = false;
        for (const std::string_view w : kSpaces) {
            if (s.starts_with(w)) s.remove_prefix(w.size()), more = true;
            if (s.ends_with(w)) s.remove_suffix(w.size()), more = true;
        }
    }
    return s;
}

bool is_letter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
bool is_word(char c) { return is_letter(c) || (c >= '0' && c <= '9'); }

// The text after the last call_head ("to=", its blank optional) that starts a word there; false without one.
bool after_head(std::string_view text, std::string_view& rest) {
    const std::string_view key = skip_blank(tool_form().call_head);
    for (size_t at = text.rfind(key); at != std::string_view::npos; at = at > 0 ? text.rfind(key, at - 1) : std::string_view::npos)
        if (at == 0 || !is_word(text[at - 1])) {
            rest = text.substr(at + key.size());
            return true;
        }
    return false;
}

// The recipient of a message's header (`header`: its whole text, `role`: what it may start with): up to the header's end or its
// note, without the blanks around it.
std::string_view recipient(std::string_view header, std::string_view role) {
    header = trim(header);
    if (header.starts_with(role)) header = trim(header.substr(role.size()));
    // A different role can quote a recipient. Require the first head before looking for a retry.
    std::string_view rest;
    if (!header.starts_with(skip_blank(tool_form().call_head)) || !after_head(header, rest)) return {};
    const std::string& note = tool_form().call_note;
    return trim(note.empty() ? rest : rest.substr(0, rest.find(note)));
}

// Whether a message to `to` is part of what the reply says: its thinking is addressed to itself.
bool says(std::string_view to) { return !to.empty() && to != tool_form().think_to; }

// The recipient of a header in the middle of a text, with no control token before it: a name that starts with a letter and has no
// blank after it, but for a note of one word.
std::string_view bare_recipient(std::string_view text) {
    std::string_view rest;
    if (!after_head(text, rest) || rest.empty() || !is_letter(rest[0])) return {};
    const std::string& note = tool_form().call_note;
    const size_t at = note.empty() ? std::string_view::npos : rest.find(note);
    if (at == std::string_view::npos) return rest;
    const std::string_view word = rest.substr(at + note.size());
    const bool one = !word.empty() && std::all_of(word.begin(), word.end(), [](char c) { return is_word(c) || c == '-'; });
    return one ? rest.substr(0, at) : std::string_view();
}

}  // namespace

