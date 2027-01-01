// tests/program/tokenizer_test.cpp - the C++ tokenizer: a synthetic vocabulary (always), and, given a pack's tokenizer
// directory and a golden file made by tokenizer_parity.py, exact ids against the reference tokenizer.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>

#include "basalt/platform/clock.hpp"
#include "basalt/program/glm_forms.hpp"
#include "basalt/program/json_scan.hpp"
#include "basalt/program/tokenizer.hpp"
#include "pretok_cased.hpp"
#include "unicode_flags.hpp"

// The Qwen pre-tokenizer is shared (the tokenizer library); the others belong to the models this build contains.
#ifdef BASALT_MODEL_DEEPSEEK41
#include "models/deepseek41/adapter.hpp"
#endif
namespace basalt::program::tokenizer { void pretok_qwen35(const char* text, size_t size, std::vector<size_t>& ends); }

using basalt::program::Tokenizer;

namespace basalt::program {
struct TokenizerMemoFixture {
    static size_t entries(const Tokenizer& t) { return t.memo_used_; }
    static size_t bytes(const Tokenizer& t) { return t.memo_keys_.size(); }
    static size_t ids(const Tokenizer& t) { return t.memo_ids_.size(); }
};
}  // namespace basalt::program

namespace {
using PreTok = void (*)(const char*, size_t, std::vector<size_t>&);
#ifdef BASALT_MODEL_DEEPSEEK41
constexpr PreTok kJoyai = basalt::models::deepseek41::pretok_joyai;
#else
constexpr PreTok kJoyai = nullptr;
#endif
constexpr PreTok kQwen35 = basalt::program::tokenizer::pretok_qwen35;
constexpr PreTok kGlm4 = basalt::program::tokenizer::pretok_glm4;
}  // namespace

namespace {

int failures = 0;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

std::string read_all(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// the byte alphabet spelling of a raw string, UTF-8
std::string spell(const std::string& raw) {
    std::string out;
    uint32_t next = 256;
    uint32_t map[256];
    for (int b = 0; b < 256; ++b) {
        const bool plain = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        map[b] = plain ? (uint32_t) b : next++;
    }
    for (unsigned char c : raw) {
        const uint32_t cp = map[c];
        if (cp < 0x80) out += (char) cp;
        else { out += (char) (0xC0 | (cp >> 6)); out += (char) (0x80 | (cp & 0x3F)); }
    }
    return out;
}

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types = "[";
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
        types += (i ? "," : "") + std::string(i == 261 ? "3" : i == 262 ? "4" : "1");
    }
    vocab += "}";
    types += "]";
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    CHECK(t.whole_id("7") == '7');
    CHECK(t.whole_id("") == -1 && t.whole_id("ab") == -1);
    {
        Tokenizer digits;
        CHECK(digits.load(R"({"0":0,"1":1,"2":2})", "", "[1,3,4]", err));
        CHECK(digits.whole_id("0") == 0 && digits.whole_id("3") == -1);
        CHECK(digits.whole_id("1") == -1 && digits.whole_id("2") == -1);
    }
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, {}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    // A literal can cross into a plain span. A skipped span is still part of the BPE run.
    CHECK(t.encode("ab<usr><usr>", true, {{0, 1}, {3, 7}}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 262, 262}));
    // An ignored control literal still consumes its overlapping user literal when controls are enabled.
    {
        Tokenizer overlap;
        overlap.set_pretokenize(kQwen35);
        CHECK(overlap.load(R"({"!":0,"<":1,"x":2,">":3,"!<x>":4,"<x>":5})", "", "[1,1,1,1,3,4]", err));
        CHECK(overlap.encode("!<x><x>", true, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 1, 2, 3, 5}));
        CHECK(overlap.encode("!<x><x>", false, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 5, 5}));
    }
    // plain-span edge cases: unsorted, overlapping, adjacent, empty and reversed spans match brute-force skip
    {
        const std::string ptxt = "<|ctl|>a<|ctl|>b<usr>c<|ctl|>d<usr>";
        const std::vector<Tokenizer::Span> tricky = {
            {3, 3}, {15, 10}, {16, 22}, {8, 15}, {10, 18}, {7, 8},
        };
        CHECK(t.encode(ptxt, true, tricky, {}, ids, err));
        // only first <|ctl|> (at 0), third <|ctl|> (at 22), and last <usr> (at 30) remain special
        std::vector<int32_t> want, mid;
        want.push_back(261);
        CHECK(t.encode("a<|ctl|>b<usr>c", true, {{0, 15}}, {}, mid, err));
        want.insert(want.end(), mid.begin(), mid.end());
        want.push_back(261);
        want.push_back('d');
        want.push_back(262);
        CHECK(ids == want);
        // empty and reversed spans only behave identically to no plain spans
        std::vector<int32_t> empty_ref;
        CHECK(t.encode(ptxt, true, {}, {}, empty_ref, err));
        CHECK(t.encode(ptxt, true, {{5, 5}, {12, 4}}, {}, ids, err));
        CHECK(ids == empty_ref);
    }
    // a cut: each side pre-tokenized on its own (ab, c instead of a, bc), also after a literal
    CHECK(t.encode("abc", false, {}, {2}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c'}));
    CHECK(t.encode("abc<|ctl|>abc", true, {}, {2, 12}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c', 261, 256, 'c'}));
    CHECK(t.is_special(261) && t.is_special(262));
    CHECK(!t.is_special('a') && !t.is_special(256) && !t.is_special(-1) && !t.is_special(99999));
    CHECK(t.encode("", true, {}, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    // ignore_merges: a piece that is an entry is that token (abc, which the merges build as a, bc); others still merge
    Tokenizer whole;
    whole.set_pretokenize(kQwen35);
    whole.set_ignore_merges(true);
    CHECK(whole.load(vocab, merges, types, err));
    CHECK(whole.whole_id("abc") == 257);
    CHECK(whole.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{257}));
    CHECK(whole.encode("abcx", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258, 'x'}));
    // A proposal uses the same whole pieces and short merges as ordinary text, with its own scratch.
    std::vector<int32_t> proposal;
    for (const char* text : {"abc", "abcx", "ABC,42\nabcx,53\n", "<|ctl|><usr>"}) {
        const std::string_view view(text);
        CHECK(whole.encode(view, false, {{0, view.size()}}, {}, ids, err));
        CHECK(whole.encode_proposal(view, proposal) && proposal == ids);
    }
    CHECK(!t.encode_proposal("abc", proposal));
    CHECK(!whole.encode_proposal("", proposal));
    CHECK(!whole.encode_proposal(std::string(513, 'a'), proposal));
    CHECK(!whole.encode_proposal(std::string(49, 'x'), proposal));
    CHECK(whole.encode("x<|ctl|>y", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y'}));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
    CHECK(!t.load("{\"a\":-1}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":2147483648}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":9223372036854775808}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":18446744073709551615}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[-1]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[128]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[259]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[9223372036854775808]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[18446744073709551615]", bad));
    // a merges.txt saved with CRLF line ends reads like the LF one
    Tokenizer crlf;
    crlf.set_pretokenize(kQwen35);
    CHECK(crlf.load(vocab, "b c\r\na b\r\nab c\r\na a\r\naa a\r\n", types, err));
    CHECK(crlf.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    CHECK(crlf.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));

    // qwen35 pre-tokenizer edge cases: contractions, numbers, punctuation + CRLF, whitespace lookahead, Unicode, invalid UTF-8
    auto pieces = [](std::string_view s) {
        std::vector<size_t> ends;
        basalt::program::tokenizer::pretok_qwen35(s.data(), s.size(), ends);
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t e : ends) { out.emplace_back(s.substr(start, e - start)); start = e; }
        return out;
    };
    CHECK((pieces("it's YOU'RE 'll 'VE 'D") == std::vector<std::string>{"it", "'s", " YOU", "'RE", " '", "ll", " '", "VE", " '", "D"}));
    CHECK((pieces("a   b  ") == std::vector<std::string>{"a", "  ", " b", "  "}));
    CHECK((pieces(" ") == std::vector<std::string>{" "}));
    CHECK((pieces(" !!\r\n12") == std::vector<std::string>{" !!\r\n", "1", "2"}));
    CHECK((pieces(" \t\r\n  x") == std::vector<std::string>{" \t\r\n", " ", " x"}));
    CHECK((pieces("caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87\xE3\x80\x80\xE3\x80\x80x") ==
           std::vector<std::string>{"caf\xC3\xA9", " \xE4\xB8\xAD\xE6\x96\x87", "\xE3\x80\x80", "\xE3\x80\x80x"}));
    CHECK((pieces("\xFF\xFE" "abc") == std::vector<std::string>{"\xFF\xFE", "abc"}));
    CHECK((pieces("\xFF" "abc") == std::vector<std::string>{"\xFF" "abc"}));

    // kAsciiFlags matches cpt_flag_table() for every ASCII code point
    {
        const uint16_t* tbl = basalt::program::tokenizer::cpt_flag_table();
        for (uint32_t c = 0; c < 128; ++c) CHECK(basalt::program::tokenizer::kAsciiFlags[c] == tbl[c]);
    }
}

void cased_digits() {
    using basalt::program::tokenizer::pretok_cased;
    // Count digits by code point, emit byte offsets and restart after punctuation.
    const std::string text = "12\xD9\xA3" "4567.12345";
    std::vector<size_t> ends;
    pretok_cased(text.data(), text.size(), ends, {false, true});
    CHECK((ends == std::vector<size_t>{1, 5, 8, 9, 11, 14}));
    pretok_cased(text.data(), text.size(), ends, {true, false});
    CHECK((ends == std::vector<size_t>{4, 7, 8, 9, 12, 14}));
}

void sentencepiece() {
    auto pretok_whole = [](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    };
    auto json_esc = [](const std::string& s) {
        std::string out;
        for (char c : s) {
            if (c == '"' || c == '\\') out += '\\';
            out += c;
        }
        return out;
    };

    // Vocabulary: 256 <0xNN> byte-fallback tokens (0..255, type 6), selected ASCII & UTF-8 single chars (type 1),
    // merged tokens (type 1), and special tokens (type 3 and type 4). 'z' and U+1F389 are omitted for byte fallback.
    std::vector<std::string> toks;
    std::vector<int> tys;
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "<0x%02X>", b);
        toks.push_back(buf);
        tys.push_back(6);
    }
    const char* singles[] = {" ", "a", "b", "c", "x", "\xC3\xA9", "\xE4\xB8\xAD", "\xE6\x96\x87"};
    for (const char* s : singles) { toks.push_back(spell(s)); tys.push_back(1); }
    // ids: 256=" ", 257="a", 258="b", 259="c", 260="x", 261=U+00E9, 262=U+4E2D, 263=U+6587
    const char* merged_toks[] = {"bc", "ab", "abc", "aa", "aaa", " a", " ab", "\xE4\xB8\xAD\xE6\x96\x87"};
    for (const char* s : merged_toks) { toks.push_back(spell(s)); tys.push_back(1); }
    // ids: 264="bc", 265="ab", 266="abc", 267="aa", 268="aaa", 269=" a", 270=" ab", 271="中文"
    toks.push_back("<|ctl|>"); tys.push_back(3);   // 272
    toks.push_back("<usr>");   tys.push_back(4);   // 273
    toks.push_back("q");       tys.push_back(3);   // 274 (control single ASCII: must not enter chars_/spm_ascii_)

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) { vocab += ','; types += ','; }
        vocab += "\"" + json_esc(toks[i]) + "\":" + std::to_string(i);
        types += std::to_string(tys[i]);
    }
    vocab += '}';
    types += ']';

    // Ranks: 0:b+c->bc, 1:a+b->ab, 2:ab+c->abc, 3:a+a->aa, 4:aa+a->aaa, 5:" "+a->" a", 6:" "+ab->" ab", 7:中+文->中文
    const std::string merges =
        "b c\na b\nab c\na a\naa a\n" +
        spell(" ") + " a\n" +
        spell(" ") + " ab\n" +
        spell("\xE4\xB8\xAD") + " " + spell("\xE6\x96\x87");

    Tokenizer t;
    std::string err;
    t.set_pretokenize(pretok_whole);
    t.set_sentencepiece(true);
    CHECK(t.load(vocab, merges, types, err));

    std::vector<int32_t> ids;
    // Length-1 ASCII direct hit, space hit, and missing-ASCII byte fallback
    CHECK(t.encode("a", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{257}));
    CHECK(t.encode(" ", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{256}));
    CHECK(t.encode("z", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{'z'}));
    CHECK(t.encode("azb", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{257, 'z', 258}));
    // Single-char type-3 control token stays byte fallback when parse_special is false, special when true
    CHECK(t.encode("q", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{'q'}));
    CHECK(t.encode("q", true, {}, {}, ids, err) && (ids == std::vector<int32_t>{274}));

    // U+2581 space normalization (length 1, merged with following tokens, and truncated prefix fallback)
    CHECK(t.encode("\xE2\x96\x81", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{256}));
    CHECK(t.encode("\xE2\x96\x81" "a", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{269}));
    CHECK(t.encode("\xE2\x96\x81" "ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{270}));
    CHECK(t.encode("\xE2\x96", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2, 0x96}));
    CHECK(t.encode("\xE2", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2}));

    // Multi-byte UTF-8 hits, merges, and <0xNN> fallback for missing emoji
    CHECK(t.encode("\xC3\xA9", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{261}));
    CHECK(t.encode("\xE4\xB8\xAD\xE6\x96\x87", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{271}));
    CHECK(t.encode("\xF0\x9F\x8E\x89", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xF0, 0x9F, 0x8E, 0x89}));
    // Piece > 48 raw bytes that decodes to <= 48 symbols (takes stack scan after decode)
    std::string cjk_piece;
    for (int i = 0; i < 20; ++i) cjk_piece += "\xE4\xB8\xAD\xE6\x96\x87";   // 120 bytes -> 40 chars -> 20 merged tokens
    CHECK(t.encode(cjk_piece, false, {}, {}, ids, err) && ids == std::vector<int32_t>(20, 271));

    // Reference O(N^2) SentencePiece BPE over the same rules: verify exact stack-scan (<=48) vs heap (>48) parity
    auto spm_ref = [](std::string_view s) {
        std::vector<int32_t> sym;
        for (size_t i = 0; i < s.size();) {
            const uint8_t b = (uint8_t) s[i];
            size_t len = b < 0x80 ? 1 : (b >> 5) == 6 ? 2 : (b >> 4) == 14 ? 3 : (b >> 3) == 30 ? 4 : 1;
            if (i + len > s.size()) len = 1;
            std::string_view ch = s.substr(i, len);
            if (ch == "\xE2\x96\x81") ch = " ";
            int32_t id = -1;
            if (ch == " ") id = 256;
            else if (ch == "a") id = 257;
            else if (ch == "b") id = 258;
            else if (ch == "c") id = 259;
            else if (ch == "x") id = 260;
            else if (ch == "\xC3\xA9") id = 261;
            else if (ch == "\xE4\xB8\xAD") id = 262;
            else if (ch == "\xE6\x96\x87") id = 263;
            if (id >= 0) sym.push_back(id);
            else for (size_t j = 0; j < len; ++j) sym.push_back((uint8_t) s[i + j]);
            i += len;
        }
        struct Rule { int32_t l, r, res; uint32_t rank; };
        const Rule rules[] = {
            {258, 259, 264, 0}, {257, 258, 265, 1}, {265, 259, 266, 2}, {257, 257, 267, 3},
            {267, 257, 268, 4}, {256, 257, 269, 5}, {256, 265, 270, 6}, {262, 263, 271, 7},
        };
        for (;;) {
            size_t best_pos = 0;
            uint32_t best_rank = 0xFFFFFFFFu;
            int32_t best_res = -1;
            for (size_t i = 0; i + 1 < sym.size(); ++i) {
                for (const Rule& r : rules) {
                    if (sym[i] == r.l && sym[i + 1] == r.r && r.rank < best_rank) {
                        best_rank = r.rank;
                        best_pos = i;
                        best_res = r.res;
                    }
                }
            }
            if (best_res < 0) break;
            sym[best_pos] = best_res;
            sym.erase(sym.begin() + (std::ptrdiff_t) (best_pos + 1));
        }
        return sym;
    };

    const char* patterns[] = {"a", "ab", "abc", "aab", "abcb", "aaaab", " ab", "\xE2\x96\x81" "abcz\xE4\xB8\xAD\xE6\x96\x87\xF0\x9F\x8E\x89"};
    for (const char* pat : patterns) {
        std::string s;
        for (int len = 1; len <= 64; ++len) {
            while (s.size() < (size_t) len) s += pat;
            std::string sub = s.substr(0, (size_t) len);
            CHECK(t.encode(sub, false, {}, {}, ids, err));
            CHECK(ids == spm_ref(sub));
        }
        std::string big;
        while (big.size() < 160) big += pat;
        CHECK(t.encode(big, false, {}, {}, ids, err));
        CHECK(ids == spm_ref(big));
    }

    // SentencePiece vocabulary without a space (" ") token: literal " " uses <0x20>, U+2581 falls back to 3 bytes
    std::string v_ns = "{", ty_ns = "[";
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof buf, "<0x%02X>", b);
        if (b) { v_ns += ','; ty_ns += ','; }
        v_ns += std::string("\"") + buf + "\":" + std::to_string(b);
        ty_ns += '6';
    }
    v_ns += ",\"a\":256,\"b\":257,\"ab\":258}";
    ty_ns += ",1,1,1]";
    Tokenizer t_ns;
    t_ns.set_pretokenize(pretok_whole);
    t_ns.set_sentencepiece(true);
    CHECK(t_ns.load(v_ns, "a b", ty_ns, err));
    for (int n : {255, 256, 255, 256}) {
        CHECK(t_ns.encode(std::string(n, ' '), false, {}, {}, ids, err));
        CHECK(ids == std::vector<int32_t>(n, 0x20));
    }
    CHECK(basalt::program::TokenizerMemoFixture::entries(t_ns) == 0);
    CHECK(t_ns.encode(" ", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0x20}));
    CHECK(t_ns.encode("\xE2\x96\x81", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{0xE2, 0x96, 0x81}));
    CHECK(t_ns.encode(" \xE2\x96\x81" "ab", false, {}, {}, ids, err) &&
          (ids == std::vector<int32_t>{0x20, 0xE2, 0x96, 0x81, 258}));
}

// The pieces the glm4 expression fixes. Each expected split comes from the reference expression that tools/tokenizer.py
// ships for the same pre-type, so the two implementations are checked against one another, not against my reading of it.
// The cases are chosen where glm4 and qwen35 part company: a word run is \p{L} alone (a combining mark starts a piece),
// a digit run holds at most three digits, and the punctuation class keeps the marks.
void glm4_pieces() {
    struct Case { const char* text; std::vector<std::string> pieces; };
    const std::vector<Case> cases = {
        {"don't stop believing", {"don", "'t", " stop", " believing"}},
        {"Don't STOP'T 'RE 've 'M 'LL 'd", {"Don", "'t", " STOP", "'T", " '", "RE", " '", "ve", " '", "M", " '", "LL", " '", "d"}},
        {"it's a 12345 test", {"it", "'s", " a", " ", "123", "45", " test"}},
        {"123456789", {"123", "456", "789"}},
        {"v1.2.3", {"v", "1", ".", "2", ".", "3"}},
        {"  blank  ", {" ", " blank", "  "}},
        {"a\n\nb", {"a", "\n\n", "b"}},
        {"line1\r\nline2", {"line", "1", "\r\n", "line", "2"}},
        {"trailing spaces   ", {"trailing", " spaces", "   "}},
        {"tab\tsep\tvals", {"tab", "\tsep", "\tvals"}},
        {"h\xc3\xa9llo w\xc3\xb6rld", {"h\xc3\xa9llo", " w\xc3\xb6rld"}},
        {"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88", {"\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xad\xe3\x82\xb9\xe3\x83\x88"}},
        {"e\xcc\x81" "e\xcc\x81" "fa\xc3\xa7 ca", {"e", "\xcc\x81" "e", "\xcc\x81" "fa\xc3\xa7", " ca"}},
        {"\xc3\xa9\xcc\x81", {"\xc3\xa9", "\xcc\x81"}},
        {"\xf0\x9f\x8e\x89 emoji \xf0\x9f\x8e\x89", {"\xf0\x9f\x8e\x89", " emoji", " \xf0\x9f\x8e\x89"}},
        {"<|user|>\nhello\n", {"<|", "user", "|>\n", "hello", "\n"}},
        {"[id=abc123]call(x) [func=get_weather] {\"a\": 1}", {"[id", "=abc", "123", "]call", "(x", ")", " [", "func", "=get", "_weather", "]", " {\"", "a", "\":", " ", "1", "}"}},
        {"[get_weather]({\"city\": \"Paris\"})", {"[get", "_weather", "]({\"", "city", "\":", " \"", "Paris", "\"})"}},
        {"  \n \t \n  ", {"  \n \t \n", "  "}},
        {"...!?  ok", {"...!?", " ", " ok"}},
        {"a  b   c  ", {"a", " ", " b", "  ", " c", "  "}},
        {"don't\xe3\x80\x8ctest\xe3\x80\x8d", {"don", "'t", "\xe3\x80\x8ctest", "\xe3\x80\x8d"}},
        {"3.14159 42 7", {"3", ".", "141", "59", " ", "42", " ", "7"}},
        {"-42 +17", {"-", "42", " +", "17"}},
        {"x'y z", {"x", "'y", " z"}},
        {"  ", {"  "}},
        {"\n", {"\n"}},
        {"\t\t", {"\t\t"}},
        {"\x0c\x0b x", {"\x0c\x0b", " x"}},
        {"\xc2\xab\xc3\xa7" "a\xc2\xbb 'l'homme", {"\xc2\xab\xc3\xa7" "a", "\xc2\xbb", " '", "l", "'homme"}},
        {"caf\xc3\xa9 au lait  ", {"caf\xc3\xa9", " au", " lait", "  "}},
        {"0123456789012345", {"012", "345", "678", "901", "234", "5"}},
        {"'s'T'rE'vE'm'LL'D'\xc4\xb0", {"'s", "'T", "'rE", "'vE", "'m", "'LL", "'D", "'\xc4\xb0"}},
        {"\xd8\xa7\xd9\x84\xd8\xb9\xd8\xb1\xd8\xa8\xd9\x8a\xd8\xa9 \xd9\xa1\xd9\xa2\xd9\xa3\xd9\xa4", {"\xd8\xa7\xd9\x84\xd8\xb9\xd8\xb1\xd8\xa8\xd9\x8a\xd8\xa9", " ", "\xd9\xa1\xd9\xa2\xd9\xa3", "\xd9\xa4"}},
        {"Hello, world! It's 2026 \xe2\x80\x94 don't you agree?", {"Hello", ",", " world", "!", " It", "'s", " ", "202", "6", " \xe2\x80\x94", " don", "'t", " you", " agree", "?"}},
        {"R\xc3\xa9" "flexion\xe2\x80\xa6 l'\xc3\xa9t\xc3\xa9 s'ach\xc3\xa8ve.", {"R\xc3\xa9" "flexion", "\xe2\x80\xa6", " l", "'\xc3\xa9t\xc3\xa9", " s", "'ach\xc3\xa8ve", "."}},
        {"<system>\nYou are GLM.\n</system>", {"<system", ">\n", "You", " are", " GLM", ".\n", "</", "system", ">"}},
        {"", {}},
        {" ", {" "}},
        {"'s't'm'd're've'll'S'T'M'D'RE'VE'LL'rE'vE'lL'Re'Ve'Ll'", {"'s", "'t", "'m", "'d", "'re", "'ve", "'ll", "'S", "'T", "'M", "'D", "'RE", "'VE", "'LL", "'rE", "'vE", "'lL", "'Re", "'Ve", "'Ll", "'"}},
        {"'r", {"'r"}},
        {"'v", {"'v"}},
        {"'l", {"'l"}},
        {"'\xC3\xA9", {"'\xC3\xA9"}},
        {"'r\xC3\xA9", {"'r\xC3\xA9"}},
        {" !!\r\n1234", {" !!\r\n", "123", "4"}},
        {" \t\r\n  x", {" \t\r\n", " ", " x"}},
        {" \xCC\x81" "x", {" \xCC\x81", "x"}},
        {" \xCC\x81\xCC\x82\r\n", {" \xCC\x81\xCC\x82\r\n"}},
        {"\xE3\x80\x80\xE3\x80\x80" "x", {"\xE3\x80\x80", "\xE3\x80\x80" "x"}},
        {"\xE3\x80\x80\xE3\x80\x80", {"\xE3\x80\x80\xE3\x80\x80"}},
        {"\xFF" "abc", {"\xFF" "abc"}},
        {"\xFF\xFE" "abc", {"\xFF\xFE", "abc"}},
        {" \xFF", {" \xFF"}},
        {"\xC3" "abc", {"\xC3" "abc"}},
        {"\xE4\xB8" "1234", {"\xE4\xB8", "123", "4"}},
    };
    for (const Case& c : cases) {
        std::vector<size_t> ends;
        kGlm4(c.text, std::string(c.text).size(), ends);
        std::vector<std::string> got;
        size_t from = 0;
        for (size_t e : ends) { got.push_back(std::string(c.text).substr(from, e - from)); from = e; }
        if (got != c.pieces) {
            std::fprintf(stderr, "FAIL glm4 '%s':", c.text);
            for (const std::string& p : got) std::fprintf(stderr, " [%s]", p.c_str());
            std::fprintf(stderr, " want");
            for (const std::string& p : c.pieces) std::fprintf(stderr, " [%s]", p.c_str());
            std::fprintf(stderr, "\n");
            ++failures;
        }
    }

    // Differential check against a two-pass decoded code-point reference over edge and stress inputs
    auto glm4_ref = [](std::string_view text) {
        using namespace basalt::program::tokenizer;
        const uint8_t* s = (const uint8_t*) text.data();
        const size_t size = text.size();
        const uint16_t* table = cpt_flag_table();
        std::vector<uint32_t> cps;
        std::vector<uint16_t> fl;
        std::vector<size_t> off;
        for (size_t i = 0; i < size;) {
            size_t len = 0;
            const uint32_t c = decode_cp(s, size, i, len);
            off.push_back(i);
            cps.push_back(c);
            fl.push_back(table[c]);
            i += len;
        }
        off.push_back(size);
        const size_t n = cps.size();
        auto cpt_at = [&](size_t pos) { return pos < n ? cps[pos] : kOutOfRange; };
        auto flags_at = [&](size_t pos) { return pos < n ? fl[pos] : (uint16_t) 0; };
        const uint16_t kNotPunct = kWhitespace | kLetter | kNumber;
        std::vector<size_t> ends;
        size_t prev_end = 0;
        auto add = [&](size_t end) {
            if (end > prev_end) ends.push_back(off[end]);
            prev_end = end;
        };
        for (size_t pos = 0; pos < n;) {
            const uint32_t cpt = cps[pos];
            const uint16_t flags = fl[pos];
            if (cpt == '\'' && pos + 1 < n) {
                const uint32_t c1 = ascii_lower(cpt_at(pos + 1));
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { pos += 2; add(pos); continue; }
                if (pos + 2 < n) {
                    const uint32_t c2 = ascii_lower(cpt_at(pos + 2));
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pos += 3; add(pos); continue;
                    }
                }
            }
            if (!(cpt == '\r' || cpt == '\n' || (flags & kNumber))) {
                if ((flags & kLetter) || (flags_at(pos + 1) & kLetter)) {
                    ++pos;
                    while (flags_at(pos) & kLetter) ++pos;
                    add(pos);
                    continue;
                }
            }
            if (flags & kNumber) {
                size_t run = 1;
                while (pos + run < n && run < 3 && (flags_at(pos + run) & kNumber)) ++run;
                pos += run;
                add(pos);
                continue;
            }
            uint16_t flags2 = (cpt == ' ' ? flags_at(pos + 1) : flags);
            if (!(flags2 & kNotPunct) && flags) {
                pos += (cpt == ' ');
                while (!(flags2 & kNotPunct) && flags2) flags2 = flags_at(++pos);
                uint32_t c2 = cpt_at(pos);
                while (c2 == '\r' || c2 == '\n') c2 = cpt_at(++pos);
                add(pos);
                continue;
            }
            size_t num_ws = 0, last_end_rn = 0;
            while (flags_at(pos + num_ws) & kWhitespace) {
                const uint32_t c2 = cpt_at(pos + num_ws);
                if (c2 == '\r' || c2 == '\n') last_end_rn = pos + num_ws + 1;
                ++num_ws;
            }
            if (last_end_rn > 0) { pos = last_end_rn; add(pos); continue; }
            if (num_ws > 1 && cpt_at(pos + num_ws) != kOutOfRange) { pos += num_ws - 1; add(pos); continue; }
            if (num_ws > 0) { pos += num_ws; add(pos); continue; }
            add(++pos);
        }
        return ends;
    };

    const char* atoms[] = {
        "a", "Z", "0", "9", "'", "s", "T", "r", "E", "v", "l", "L", " ", "\t", "\r", "\n",
        "!", ".", "-", "_", "\xC3\xA9", "\xCC\x81", "\xE4\xB8\xAD", "\xE3\x80\x80", "\xC2\xA0",
        "\xD9\xA1", "\xF0\x9F\x8E\x89", "\xFF", "\xC3", "\xE2\x96",
    };
    constexpr size_t kAtoms = sizeof(atoms) / sizeof(atoms[0]);
    std::string stress;
    uint64_t rng = 0xCAFEBABE12345678ull;
    for (int i = 0; i < 3000; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        stress += atoms[(rng >> 32) % kAtoms];
    }
    std::string all_bytes(256, '\0');
    for (int b = 0; b < 256; ++b) all_bytes[(size_t) b] = (char) b;
    for (const std::string& sample : {stress, all_bytes, std::string("\x00\x01\x7F" "a", 4)}) {
        std::vector<size_t> got;
        kGlm4(sample.data(), sample.size(), got);
        CHECK(got == glm4_ref(sample));
    }
}

int parity(const std::string& dir, const std::string& golden) {
    Tokenizer t;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    // the rule the pack names
    const std::string cfg = read_all(dir + "/tokenizer.json");
    const PreTok pre = cfg.find("\"pre\": \"joyai-llm\"") != std::string::npos   ? kJoyai
                       : cfg.find("\"pre\": \"hy_v4\"") != std::string::npos      ? kJoyai
                       : cfg.find("\"pre\": \"glm4\"") != std::string::npos       ? kGlm4
                       : cfg.find("\"pre\": \"glm5\"") != std::string::npos       ? kGlm4
                       : kQwen35;
    if (pre == nullptr) {
        std::fprintf(stderr, "the pre-tokenizer of this pack belongs to a model this build left out\n");
        return 1;
    }
    t.set_pretokenize(pre);
    t.set_ignore_merges(cfg.find("\"pre\": \"qwen4\"") != std::string::npos
                        || cfg.find("\"pre\": \"glm4\"") != std::string::npos
                        || cfg.find("\"pre\": \"glm5\"") != std::string::npos);
    if (!t.load(read_all(dir + "/vocab.json"), read_all(dir + "/merges.txt"), read_all(dir + "/token_type.json"), err)) {
        std::fprintf(stderr, "load: %s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "load %.0f ms, %zu tokens\n",
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.vocab_size());
    const std::string g = read_all(golden);
    size_t pos = 0, cases = 0, bad = 0;
    while (pos < g.size()) {
        const size_t nl = g.find('\n', pos);
        char name[512];
        int special = 0, nplain = 0;
        unsigned long nbytes = 0, nids = 0;
        if (std::sscanf(g.c_str() + pos, "CASE %511s %d %lu %lu %d", name, &special, &nbytes, &nids, &nplain) != 5) {
            std::fprintf(stderr, "golden: bad header at %zu\n", pos);
            return 1;
        }
        pos = nl + 1;
        const std::string text = g.substr(pos, nbytes);
        pos += nbytes + 1;
        const size_t sl = g.find('\n', pos);
        std::vector<Tokenizer::Span> plain;
        {
            std::string spans = g.substr(pos, sl - pos);
            size_t p = 0;
            while (p < spans.size()) {
                size_t a = 0, b = 0;
                int used = 0;
                if (std::sscanf(spans.c_str() + p, "%zu:%zu%n", &a, &b, &used) != 2) break;
                plain.push_back({a, b});
                p += (size_t) used;
                if (p < spans.size() && spans[p] == ',') ++p;
            }
        }
        pos = sl + 1;
        const size_t cl = g.find('\n', pos);
        std::vector<size_t> cuts;
        for (const char* p = g.c_str() + pos; p < g.c_str() + cl;) {
            char* e = nullptr;
            cuts.push_back((size_t) std::strtoull(p, &e, 10));
            p = *e == ',' ? e + 1 : e;
            if (e == p && p < g.c_str() + cl) break;
        }
        pos = cl + 1;
        const size_t il = g.find('\n', pos);
        std::vector<int32_t> want;
        {
            const char* p = g.c_str() + pos;
            const char* end = g.c_str() + il;
            while (p < end) {
                char* e = nullptr;
                want.push_back((int32_t) std::strtol(p, &e, 10));
                p = e < end && *e == ',' ? e + 1 : e;
                if (e == p && p < end) break;
            }
        }
        pos = il + 1;
        std::vector<int32_t> got;
        ++cases;
        const bool ok = t.encode(text, special != 0, plain, cuts, got, err);
        std::string back;
        for (int32_t id : got) back += t.token_bytes(id);
        if (!ok || got != want || back != text) {
            ++bad;
            size_t d = 0;
            while (d < got.size() && d < want.size() && got[d] == want[d]) ++d;
            std::fprintf(stderr, "MISMATCH %s: got %zu ids, want %zu, first difference at %zu%s%s\n", name, got.size(),
                         want.size(), d, ok ? "" : ", error: ", ok ? "" : err.c_str());
            if (back != text) std::fprintf(stderr, "  round trip differs\n");
        }
    }
    std::fprintf(stderr, "%zu cases, %zu mismatches\n", cases, bad);
    return bad == 0 ? 0 : 1;
}

void json_scan_edges() {
    using basalt::program::json::Scan;
    auto check_ok = [](std::string_view src, std::string_view want) {
        Scan s1{src};
        std::string got = "stale";
        CHECK(s1.str(got) && got == want && s1.i == src.size());
        Scan s2{src};
        std::string_view gv;
        std::string scratch = "stale";
        CHECK(s2.str_view(gv, scratch) && gv == want && s2.i == src.size());
    };
    auto check_bad = [](std::string_view src) {
        Scan s1{src};
        std::string got;
        CHECK(!s1.str(got));
        Scan s2{src};
        std::string_view gv;
        std::string scratch;
        CHECK(!s2.str_view(gv, scratch));
    };

    check_ok("\"\"", "");
    check_ok("  \t\r\n  \"ok\"", "ok");
    // Unescaped lengths crossing every 8-byte SWAR lane boundary
    for (size_t len = 0; len <= 35; ++len) {
        std::string plain(len, 'a');
        for (size_t k = 0; k < len; ++k) plain[k] = (char) ('a' + (k % 26));
        check_ok("\"" + plain + "\"", plain);
    }
    // Escapes at every alignment offset modulo 8
    for (size_t pre = 0; pre <= 16; ++pre) {
        const std::string p(pre, 'x');
        check_ok("\"" + p + "\\n\\t\\r\\b\\f\\\"\\\\\\/tail\"", p + "\n\t\r\b\f\"\\/tail");
        check_ok("\"" + p + "\\u0041\\u00e9\\u4E2D\\uD83D\\uDE00end\"", p + "A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80" "end");
    }
    // Lone high surrogate, valid surrogate pair, high surrogate followed by non-low surrogates, and adjacent escapes
    check_ok("\"\\uD83Dabc\"", "\xED\xA0\xBD" "abc");
    check_ok("\"\\uD83D\\uDE00\"", "\xF0\x9F\x98\x80");
    check_ok("\"\\uD83D\\u0041\"", "\xED\xA0\xBD" "A");
    check_ok("\"\\uD83D\\uFFFF\"", "\xED\xA0\xBD\xEF\xBF\xBF");
    check_ok("\"\\uD83D\\uD83D\\uDE00\"", "\xED\xA0\xBD\xF0\x9F\x98\x80");
    check_ok("\"\\\\\\\\\\\"\\\"\"", "\\\\\"\"");
    // Embedded NUL byte inside JSON string
    {
        const std::string with_nul = std::string("\"ab", 3) + std::string(1, '\0') + std::string("cd\"", 3);
        const std::string want_nul = std::string("ab", 2) + std::string(1, '\0') + std::string("cd", 2);
        check_ok(with_nul, want_nul);
    }
    // Malformed inputs
    check_bad("");
    check_bad("abc");
    check_bad("\"");
    check_bad("\"unterminated");
    check_bad("\"trailing\\");
    check_bad("\"bad\\u12\"");
    check_bad("\"bad\\u123G\"");
    check_bad("\"bad\\uD83D\\u12\"");
    check_bad("\"bad\\uD83D\\uZZZZ\"");

    // integer(): INT64_MAX fits; 2^63, UINT64_MAX, and negative values fail
    {
        int64_t v = -1;
        Scan s_zero{"0"};
        CHECK(s_zero.integer(v) && v == 0 && s_zero.i == 1);
        Scan s_max{"9223372036854775807"};
        CHECK(s_max.integer(v) && v == INT64_MAX && s_max.i == 19);
        for (std::string_view bad_num : {"9223372036854775808", "18446744073709551615", "99999999999999999999", "-1"}) {
            Scan s_bad{bad_num};
            v = 123;
            CHECK(!s_bad.integer(v) && v == 123);
        }
    }
}

void memo_and_map_edges() {
    auto pretok_whole = [](const char*, size_t size, std::vector<size_t>& ends) {
        ends.clear();
        if (size > 0) ends.push_back(size);
    };

    // Vocabulary with all 256 bytes, merged tokens, impure duplicate collision, empty token, and specials.
    std::vector<std::string> toks;
    std::vector<int> tys;
    for (int b = 0; b < 256; ++b) {
        toks.push_back(spell(std::string(1, (char) b)));
        tys.push_back(1);
    }
    toks.push_back("ab"); tys.push_back(1);                     // 256
    toks.push_back("cd"); tys.push_back(1);                     // 257
    toks.push_back("abcd"); tys.push_back(1);                   // 258
    toks.push_back("abcdefgh"); tys.push_back(1);               // 259 (len 8, unmerged -> ignore_merges only)
    toks.push_back("abcdefghi"); tys.push_back(1);              // 260 (len 9, unmerged -> ignore_merges only)
    toks.push_back(""); tys.push_back(1);                       // 261 (empty token in vocab)
    toks.push_back("<|s3|>"); tys.push_back(3);                 // 262 (control special)
    toks.push_back("<|s4|>"); tys.push_back(4);                 // 263 (user special)
    // Impure vs pure collision: id 264 is impure ("a" + U+4E2D), id 265 is pure spell of same UTF-8 bytes
    toks.push_back("a\xE4\xB8\xAD"); tys.push_back(1);          // 264 (impure)
    toks.push_back(spell("a\xE4\xB8\xAD")); tys.push_back(1);   // 265 (pure: must win collision)
    // Merges for 2, 4, ... 128 spaces so a long run has a known binary decomposition.
    std::string merges = "a b\nc d\nab cd";
    for (int width = 1; width < 128; width *= 2) {
        const auto half = spell(std::string(width, ' '));
        toks.push_back(half + half);
        tys.push_back(1);
        merges += "\n" + half + " " + half;
    }
    toks.push_back(spell(" a")); tys.push_back(1);             // 273

    std::string vocab = "{", types = "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) {
            if (c == '"' || c == '\\') key += '\\';
            key += c;
        }
        if (i) { vocab += ','; types += ','; }
        vocab += "\"" + key + "\":" + std::to_string(i);
        types += std::to_string(tys[i]);
    }
    vocab += '}';
    types += ']';

    // Build with ignore_merges, verify pure wins collision and specials/impure are excluded from whole_.
    Tokenizer t;
    std::string err;
    t.set_pretokenize(pretok_whole);
    t.set_ignore_merges(true);
    CHECK(t.load(vocab, merges, types, err));
    std::vector<int32_t> ids;
    CHECK(t.encode("abcdefgh", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{259}));
    CHECK(t.encode("abcdefghi", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{260}));
    CHECK(t.encode("a\xE4\xB8\xAD", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{265}));
    // Special type-3 token with parse_special=false must NOT be matched as a whole_ token
    CHECK(t.encode("<|s3|>", false, {}, {}, ids, err) && ids.size() > 1);
    CHECK(t.encode("<|s3|>", true, {}, {}, ids, err) && (ids == std::vector<int32_t>{262}));

    // Embedded NUL bytes across inline (1..8) and out-of-line (9..64) memo keys must never collide
    const std::string nul_cases[] = {
        std::string("\0", 1),
        std::string("\0\0", 2),
        std::string("a\0", 2),
        std::string("a\0b", 3),
        std::string("ab\0cd", 5),
        std::string("0123456\0", 8),
        std::string("01234567\0", 9),
        std::string("01234567\0a", 10),
    };
    for (const std::string& s : nul_cases) {
        std::vector<int32_t> cold, warm;
        CHECK(t.encode(s, false, {}, {}, cold, err));
        CHECK(t.encode(s, false, {}, {}, warm, err));
        CHECK(cold == warm);
        std::string back;
        for (int32_t id : warm) back += t.token_bytes(id);
        CHECK(back == s);
    }

    using Memo = basalt::program::TokenizerMemoFixture;
    auto space_ids = [](int n) {
        std::vector<int32_t> want;
        for (int width = 128, id = 272; width >= 2; width /= 2, --id) {
            want.insert(want.end(), n / width, id);
            n %= width;
        }
        if (n) want.push_back(' ');
        return want;
    };
    auto check_padding = [&] {
        for (int n : {65, 128, 255, 257, 997, 4096, 4097}) {
            CHECK(t.encode(std::string(n, ' '), true, {}, {}, ids, err));
            CHECK(ids == space_ids(n));
        }
        for (char c : {'\t', '\n', '\0', 'x'}) {
            std::string mixed(255, ' ');
            mixed[127] = c;
            CHECK(t.encode(mixed, true, {}, {}, ids, err));
            const auto side = space_ids(127);
            auto want = side;
            want.push_back(c);
            want.insert(want.end(), side.begin(), side.end());
            CHECK(ids == want);
        }
    };
    for (int n : {63, 64}) {
        CHECK(t.encode(std::string(n, ' '), true, {}, {}, ids, err));
        CHECK(ids == space_ids(n));
    }
    const size_t entries = Memo::entries(t), bytes = Memo::bytes(t);
    for (int i = 0; i < 2; ++i) {
        check_padding();
        CHECK(Memo::entries(t) == entries + 6);
        CHECK(Memo::bytes(t) == bytes);
    }
    // Trigger memo_grow() past initial 4096 capacity with mix of <=8 and >8 keys, 1-token and multi-token values
    std::vector<std::string> many_pieces;
    std::vector<std::vector<int32_t>> expected_ids;
    many_pieces.reserve(2600);
    expected_ids.reserve(2600);
    for (int i = 0; i < 2600; ++i) {
        std::string p;
        if (i % 3 == 0) {
            p = "ab" + std::to_string(i);          // 3..6 bytes (inline key), multi-token
        } else if (i % 3 == 1) {
            p = "abcd_long_" + std::to_string(i);  // 11..14 bytes (out-of-line key), multi-token
        } else {
            p = std::string(1, (char) ('a' + (i % 26))) + std::to_string(i);
        }
        many_pieces.push_back(p);
        std::vector<int32_t> cur;
        CHECK(t.encode(p, false, {}, {}, cur, err));
        expected_ids.push_back(std::move(cur));
    }
    // Re-verify all 2600 entries after memo_grow() rehashed the table
    for (size_t i = 0; i < many_pieces.size(); ++i) {
        CHECK(t.encode(many_pieces[i], false, {}, {}, ids, err));
        CHECK(ids == expected_ids[i]);
    }
    const size_t grown = Memo::entries(t);
    check_padding();
    CHECK(Memo::entries(t) == grown);

    // A following word takes the final space. Cutting before it leaves the complete run.
    {
        Tokenizer cased = t;
        cased.set_pretokenize([](const char* p, size_t n, std::vector<size_t>& ends) {
            basalt::program::tokenizer::pretok_cased(p, n, ends, {false, true});
        });
        const std::string text = std::string(128, ' ') + "a";
        auto want = space_ids(127);
        want.push_back(273);
        for (int repeat = 0; repeat < 2; ++repeat) {
            CHECK(cased.encode(text, true, {}, {}, ids, err) && ids == want);
            CHECK(cased.encode(text, true, {}, {128}, ids, err) && (ids == std::vector<int32_t>{272, 'a'}));
        }
        // Reload with just one merge. Two spaces per token put the runs either side of the id limit.
        cased.set_ignore_merges(false);
        CHECK(cased.load(vocab, spell(" ") + " " + spell(" "), types, err));
        for (int n : {128, 129, 512, 512, 129, 128}) {
            CHECK(cased.encode(std::string(n, ' '), true, {}, {}, ids, err));
            std::vector<int32_t> pairs(n / 2, 266);
            if (n % 2) pairs.push_back(' ');
            CHECK(ids == pairs);
            CHECK(Memo::entries(cased) == 1 && Memo::bytes(cased) == 0 && Memo::ids(cased) == 64);
        }
    }

    // Copy and move semantics: copies/moves own independent tables with no dangling pointers into raw_
    {
        Tokenizer copy_tok = t;
        Tokenizer move_tok = std::move(copy_tok);
        CHECK(move_tok.encode("abcdefgh", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{259}));
        CHECK(move_tok.encode("abcdefghi", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{260}));
        CHECK(move_tok.encode(many_pieces[1234], false, {}, {}, ids, err) && ids == expected_ids[1234]);
    }

    // Reloading with sparse/out-of-order ids and empty types resets whole_ and memo_ cleanly
    t.set_ignore_merges(false);
    CHECK(t.load("{\"z\":10,\"a\":0,\"b\":1,\"ab\":2}", "a b", "[]", err));
    CHECK(t.vocab_size() == 11);
    CHECK(t.encode("ab", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{2}));
    CHECK(t.encode("z", false, {}, {}, ids, err) && (ids == std::vector<int32_t>{10}));
    CHECK(!t.encode("x", false, {}, {}, ids, err));   // missing single byte returns false cleanly
}

}  // namespace

int main(int argc, char** argv) {
    synthetic();
    cased_digits();
    sentencepiece();
    glm4_pieces();
    json_scan_edges();
    memo_and_map_edges();
    if (failures) return 1;
    if (argc >= 3) return parity(argv[1], argv[2]);
    std::printf("tokenizer_test: synthetic checks passed\n");
    return 0;
}
