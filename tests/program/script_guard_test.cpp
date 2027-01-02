// tests/program/script_guard_test.cpp - unit tests for Unicode script classification and ScriptGuard.
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/script_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

using namespace basalt::program;

void test_defaults() {
    CommonOptions o;
    check(o.script_filter == CommonOptions::ScriptFilter::off, "script_filter defaults to off (exact)");
}

void test_classify() {
    check(classify_utf8_scripts("hello world 123") == kScriptLatin, "ASCII letters are Latin");
    check(classify_utf8_scripts("Füllung Straße őűáé — “quote”") == kScriptLatin,
          "German/Hungarian letters are Latin; em-dash and quotes are not letters");
    check(classify_utf8_scripts("ÄÖÜ ß æøå Āā Čč") == kScriptLatin, "Latin-1 and Extended-A letters are Latin");
    check(classify_utf8_scripts("123 !? () × ÷ —") == 0, "digits, punctuation and symbols are not a script");
    check((classify_utf8_scripts("Привет мир") & kScriptCyrillic) != 0, "Cyrillic detected");
    check((classify_utf8_scripts("สวัสดี") & kScriptThai) != 0, "Thai detected");
    check((classify_utf8_scripts("مرحبا") & kScriptArabic) != 0, "Arabic detected");
    check((classify_utf8_scripts("填充") & kScriptCJK) != 0, "CJK Unified Ideographs detected");
    check((classify_utf8_scripts("abc中def") & (kScriptCJK | kScriptLatin)) == (kScriptCJK | kScriptLatin),
          "mixed Latin+CJK detected");
    check((classify_utf8_scripts("㐀") & kScriptCJK) != 0, "CJK Ext A detected");
    check((classify_utf8_scripts("，。") & kScriptCJK) != 0, "CJK/fullwidth punctuation detected");
    check((classify_utf8_scripts("（テスト）") & (kScriptCJK | kScriptKana)) == (kScriptCJK | kScriptKana),
          "fullwidth parens + Katakana detected");
    check((classify_utf8_scripts("처리") & kScriptHangul) != 0, "Hangul detected");
    check((classify_utf8_scripts("あいうカタカナ") & kScriptKana) != 0, "Kana detected");
    check((classify_utf8_scripts("שלום") & kScriptHebrew) != 0, "Hebrew detected");
    check((classify_utf8_scripts("नमस्ते") & kScriptDevanagari) != 0, "Devanagari detected");
    check((classify_utf8_scripts("Ελληνικά") & kScriptGreek) != 0, "Greek detected");

    // Incomplete UTF-8 multi-byte lead bytes split across BPE tokens
    const std::string split_cjk = "\xE4\xB8";         // first 2 bytes of 中 (E4 B8 AD)
    const std::string split_hangul = "\xEC\xB2";      // first 2 bytes of 처 (EC B2 98)
    const std::string split_yi = "\xEA\x80";          // first 2 bytes of ꀀ (U+A000 Yi): must NOT be flagged as Hangul
    const std::string split_emdash = "\xE2\x80";      // first 2 bytes of — (E2 80 94): must NOT be flagged
    const std::string split_kana = "\xE3\x81";        // first 2 bytes of あ (E3 81 82): Kana, NOT Latin
    const std::string split_cjk_exta = "\xE3\x90";    // first 2 bytes of 㐀 (E3 90 80): CJK Ext A
    const std::string split_cyr = "\xD0";             // 1st byte of Cyrillic (D0 80..BF)
    const std::string split_arabic = "\xD8";          // 1st byte of Arabic
    const std::string split_thai = "\xE0\xB8";        // first 2 bytes of Thai
    const std::string split_deva = "\xE0\xA4";        // first 2 bytes of Devanagari
    const std::string split_cjk_extb = "\xF0\xA0";    // first 2 bytes of CJK Ext B
    const std::string split_emoji = "\xF0\x9F\x98";   // first 3 bytes of 😀 (F0 9F 98 80): must NOT be flagged
    const std::string split_math = "\xF0\x9D\x90";    // first 3 bytes of 𝐀 (F0 9D 90 80): must NOT be flagged as Arabic
    const std::string split_e3_lone = "\xE3";         // shared by Kana/CJK/Hangul Jamo: ambiguous until byte 2
    check((classify_utf8_scripts(split_cjk) & kScriptCJK) != 0, "split UTF-8 CJK lead bytes detected");
    check((classify_utf8_scripts(split_hangul) & kScriptHangul) != 0, "split UTF-8 Hangul lead bytes detected");
    check(classify_utf8_scripts(split_yi) == 0, "split UTF-8 Yi lead bytes NOT flagged as Hangul");
    check(classify_utf8_scripts(split_emdash) == 0, "split UTF-8 em-dash lead bytes NOT flagged");
    check(classify_utf8_scripts(split_kana) == kScriptKana, "split UTF-8 Kana prefix detected without Latin false positive");
    check(classify_utf8_scripts(split_cjk_exta) == kScriptCJK, "split UTF-8 CJK Ext-A prefix detected");
    check(classify_utf8_scripts(split_cyr) == kScriptCyrillic, "split UTF-8 Cyrillic lead byte detected");
    check(classify_utf8_scripts(split_arabic) == kScriptArabic, "split UTF-8 Arabic lead byte detected");
    check(classify_utf8_scripts(split_thai) == kScriptThai, "split UTF-8 Thai prefix detected");
    check(classify_utf8_scripts(split_deva) == kScriptDevanagari, "split UTF-8 Devanagari prefix detected");
    check(classify_utf8_scripts(split_cjk_extb) == kScriptCJK, "split UTF-8 CJK Ext-B prefix detected");
    check(classify_utf8_scripts(split_emoji) == 0, "split UTF-8 Emoji prefix NOT flagged");
    check(classify_utf8_scripts(split_math) == 0, "split UTF-8 Math prefix NOT flagged as Arabic");
    check(classify_utf8_scripts(split_e3_lone) == 0, "ambiguous lone 0xE3 left for pending UTF-8 guard");
    check(classify_utf8_scripts("\xE4") == 0 && classify_utf8_scripts("\xE4\xB7") == 0 &&
              classify_utf8_scripts("\xE4\xB7\x80") == 0,
          "Yijing symbols stay unguarded across token boundaries");
    check(classify_utf8_scripts("\xF0\xAE") == 0 && classify_utf8_scripts("\xEF\xBC") == 0,
          "prefixes spanning a script boundary stay undecided");
}

void test_decode_pack_bytes() {
    const std::string vj = R"({"hello":0,"填充":1,"<|end|>":2})";
    const std::string tj = "[1,1,3]";
    std::vector<std::string> bytes;
    grammar::PackVocab markers;
    std::string err;
    check(grammar::decode_pack_bytes(vj, tj, 3, {2}, bytes, markers, err), "decode_pack_bytes succeeds");
    ScriptVocab sv;
    sv.build(bytes, {2});
    check(sv.token_script(0) == kScriptLatin && (sv.token_script(1) & kScriptCJK) != 0 && sv.token_script(2) == 0,
          "decode_pack_bytes -> ScriptVocab classifies tokens and ignores control/EOS");
}

void test_vocab_and_guard() {
    // 0: "hello", 1: "Füllung", 2: "填充" (CJK), 3: "처리" (Hangul), 4: "あ" (Kana),
    // 5: "Привет" (Cyrillic), 6: "中あ" (CJK|Kana), 7: "填充" (EOS)
    std::vector<std::string> bytes = {"hello", "Füllung", "填充", "처리", "あ", "Привет", "中あ", "填充"};
    std::vector<int32_t> ends = {7};
    ScriptVocab sv;
    sv.build(bytes, ends);
    check(!sv.empty() && sv.size() == 8, "ScriptVocab size");

    const int64_t de_prompt[] = {0, 1};
    const int64_t zh_prompt[] = {0, 2};
    const int64_t ko_prompt[] = {0, 3};
    const int64_t ja_prompt[] = {0, 4};
    const int64_t ru_prompt[] = {0, 5};

    // Soft, hard, and combined_bias
    const auto soft = sv.bias(kAllGuardedScripts, false);
    const auto hard = sv.bias(kScriptCJK | kScriptHangul, true);
    check((*soft)[0] == 0.0f && (*soft)[2] == -10.0f && (*soft)[3] == -10.0f && (*soft)[5] == -10.0f, "soft bias");
    check((*hard)[0] == 0.0f && std::isinf((*hard)[2]) && (*hard)[2] < 0.0f && (*hard)[5] == 0.0f, "hard bias");

    std::vector<float> req_bias(8, 0.0f);
    req_bias[1] = 2.5f;
    req_bias[2] = 1.0f;
    std::vector<float> comb;
    sv.combined_bias(req_bias, kScriptCJK, false, comb);
    check(comb[1] == 2.5f && comb[2] == -9.0f && comb[3] == 0.0f, "combined_bias preserves req_bias and adds penalty");

    // Per-script prompt tracking
    ScriptGuard g;
    g.begin(CommonOptions::ScriptFilter::off, &sv, de_prompt, 2);
    check(!g.on, "off disables guard");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    check(g.on && !g.hard_ban && g.banned_mask == kAllGuardedScripts, "Latin prompt guards all non-Latin scripts");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ko_prompt, 2);
    check(g.on && (g.banned_mask & kScriptHangul) == 0 && (g.banned_mask & kScriptCJK) != 0,
          "Korean prompt allows Hangul while still guarding CJK");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ja_prompt, 2);
    check(g.on && (g.banned_mask & (kScriptKana | kScriptCJK)) == 0 && (g.banned_mask & kScriptHangul) != 0,
          "Japanese prompt allows Kana+CJK while guarding Hangul");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, zh_prompt, 2);
    check(g.on && (g.banned_mask & kScriptCJK) == 0 && (g.banned_mask & kScriptHangul) != 0,
          "Chinese prompt allows CJK while guarding Hangul");

    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ru_prompt, 2);
    check(g.on && (g.banned_mask & kScriptCyrillic) == 0 && (g.banned_mask & kScriptCJK) != 0,
          "Russian prompt allows Cyrillic while guarding CJK");

    g.begin(CommonOptions::ScriptFilter::ban_cjk, &sv, zh_prompt, 2);
    check(g.on && g.hard_ban && g.banned_mask == (kScriptCJK | kScriptHangul), "ban-cjk stays on even with CJK prompt");

    // EOS before trailing banned token: must NOT resample
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_eos[] = {0, 7, 2};
    int emit_a = 2, a = 2, calls = 0;
    const std::vector<int64_t> eos = {7};
    const std::vector<float> no_bias;
    check(g.check_window(&sv, out_eos, 0, emit_a, a, 3, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "EOS stops scan before trailing leak");
    check(calls == 0 && emit_a == 2, "no resample after EOS");

    // max_emit boundary: token at index >= max_emit is ignored
    int32_t out_max[] = {0, 2};
    emit_a = 1; a = 1;
    check(g.check_window(&sv, out_max, 0, emit_a, a, 1, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "max_emit=1 ignores index 1");
    check(calls == 0, "no resample past max_emit");

    // Realistic masked resampler: returns a non-banned token (tok = 0, Latin).
    // Isolated single-token leak: suppressed and does NOT unlock.
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_l1[] = {2};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_l1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && out_l1[0] == 0 && g.last_hit_pos[0] == 0 && (g.banned_mask & kScriptCJK) != 0,
          "1st leak is resampled to Latin, records original hit pos, does NOT unlock");

    // A second leak far later (> kUnlockWindowTokens) must NOT unlock.
    int32_t out_far[20] = {};
    out_far[18] = 2;
    emit_a = 18; a = 18;
    g.check_window(&sv, out_far, 0, emit_a, a, 19, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && (g.banned_mask & kScriptCJK) != 0, "distant leak resets window and stays guarded");

    // A 2nd original-token hit within kUnlockWindowTokens (even with Latin/space tokens between) unlocks and keeps tok!
    int32_t out_trans[] = {0, 0, 2};
    emit_a = 2; a = 2;
    g.check_window(&sv, out_trans, 0, emit_a, a, 3, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && out_trans[2] == 2 && (g.banned_mask & kScriptCJK) == 0,
          "2nd original CJK hit within window unlocks CJK without resampling");

    // Multi-script token (CJK|Kana) within window unlocks remaining script (Kana) cleanly
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_m1[] = {6};  // CJK | Kana
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_m1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && g.last_hit_pos[0] == 0 && g.last_hit_pos[2] == 0,
          "multi-script token records both CJK and Kana hits");

    int32_t out_m2[] = {2};  // CJK only
    emit_a = 0; a = 0;
    g.check_window(&sv, out_m2, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 1 && (g.banned_mask & kScriptCJK) == 0 && (g.banned_mask & kScriptKana) != 0,
          "2nd CJK hit unlocks CJK while keeping Kana guarded");

    // Hard ban (ban-cjk) NEVER unlocks even on repeated hits
    g.begin(CommonOptions::ScriptFilter::ban_cjk, &sv, zh_prompt, 2);
    int32_t out_h1[] = {2};
    int32_t out_h2[] = {2};
    emit_a = 0; a = 0;
    g.check_window(&sv, out_h1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 0; return true; });
    emit_a = 0; a = 0;
    g.check_window(&sv, out_h2, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 0; return true; });
    check(g.on && (g.banned_mask & kScriptCJK) != 0, "ban-cjk stays locked on repeated hits");

    // Multi-token window: token 0 unlocks Cyrillic, token 1 (CJK leak) must still be caught and resampled!
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_ru1[] = {5};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out_ru1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    int32_t out_mix[] = {5, 2};  // 5 unlocks Cyrillic, 2 is still-banned CJK in same window
    emit_a = 1; a = 1;
    g.check_window(&sv, out_mix, 0, emit_a, a, 2, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { ++calls; tok = 0; return true; });
    check(calls == 2 && out_mix[0] == 5 && out_mix[1] == 0 && emit_a == 1 && (g.banned_mask & kScriptCyrillic) == 0 &&
              (g.banned_mask & kScriptCJK) != 0,
          "unlocking one script in a multi-token window continues scanning remaining tokens");

    // extra_allowed (e.g. system turn) unlocks that script; Greek math is not in kAllGuardedScripts
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2, kScriptCyrillic);
    check((g.banned_mask & kScriptCyrillic) == 0 && (g.banned_mask & kScriptGreek) == 0,
          "extra_allowed allows system-turn script and Greek is excluded from default auto-ban");
}

void test_translation_script() {
    auto target = [](const std::vector<std::string_view>& parts, bool has_role = false) {
        std::vector<int64_t> ids;
        for (size_t i = 0; i < parts.size(); ++i) ids.push_back((int64_t) i);
        return translation_script(ids.data(), ids.size(), has_role, [&](int32_t id) { return parts[(size_t) id]; });
    };
    const std::string_view prompt = "Translate the following English sentence into natural Japanese. This is my book.";
    for (size_t cut = 1; cut < prompt.size(); ++cut) {
        check(target({"user", "\n", prompt.substr(0, cut), prompt.substr(cut)}, true) == kScriptKana,
              "translation target is independent of token boundaries");
    }
    check(target({"user", "\n", "Translate", " this", " sentence", " into", " Japanese", ".", "", "assistant"}, true) ==
              kScriptKana, "a turn-ending control token closes a complete directive");
    check(target({"assistant", "\n", "Translate", " into", " Japanese", "."}, true) == 0 &&
          target({"system", "\n", "Translate into Japanese."}, true) == 0 &&
          target({"user", "", "Translate into Japanese."}, true) == 0,
          "do not skip past another role or an intervening control token");
    check(target({" Please\tTRANSLATE this sentence to  JaPaneSe:"}) == kScriptKana &&
          target({"Translate into Japanese (日本語)."}) == kScriptKana &&
          target({"Translate into polite Japanese", ""}) == kScriptKana, "explicit Japanese target");
    check(target({"Translate into Chinese. "}) == kScriptCJK && target({"Translate to Korean"}) == kScriptHangul &&
          target({"Translate into Russian:\nHello"}) == kScriptCyrillic && target({"Translate into Thai!"}) == kScriptThai &&
          target({"Translate into Arabic."}) == kScriptArabic && target({"Translate to Hebrew\nHi"}) == kScriptHebrew &&
          target({"Translate this word to Hindi."}) == kScriptDevanagari, "only the named target script");
    check(target({"Translate into Traditional Chinese."}) == kScriptCJK &&
          target({"Please translate to SIMPLIFIED ", "Chinese: Hello"}) == kScriptCJK,
          "qualified Chinese targets allow CJK");
    for (auto text : {"Translate into Traditional English.", "Translate to Simplified Chinese or Korean.",
                      "Translate from Traditional Chinese to English.", "Translate into Simplified.",
                      "Do not translate into Japanese.", "Translate this sentence, not into Japanese.",
                      "Translate from Japanese to English.", "Translate Japanese into English.",
                      "Translate into German: Translate into Japanese.", "Explain 'Translate into Japanese.'",
                      "\"Translate into Japanese.\"", "Translate 'into Japanese' into French.",
                      "Translate into Japanese-style English.", "Translate to Japanesely.", "Translate into Japanese.exe",
                      "Translate into Japanese or Korean.", "Translate into Japanese (actually, don't).",
                      "Translate into Japanese and answer in English.", "Tell me about Japanese."}) {
        check(target({text}) == 0, "negation, source, discussion or ambiguous target leaves the guard alone");
    }
    check(target({"tool", "\nTranslate into Japanese."}, true) == 0 && target({}, true) == 0 &&
          target({"Translate into Japa", "", "nese."}) == 0 && target({std::string(128, ' '), prompt}) == 0,
          "no inference across roles, control tokens or a truncated prefix");

    using Mode = CommonOptions::ScriptFilter;
    ScriptVocab sv;
    sv.build({"Translate into Japanese.", "明日", "です", "한", "Привет"}, {});
    const int64_t src[] = {0};
    const auto extra = target({"Translate into Japanese."});
    ScriptGuard g;
    g.begin(Mode::auto_mode, &sv, src, 1, extra);
    int32_t out[] = {1, 2, 3};
    int emit = 2, a = 2, calls = 0;
    g.check_window(&sv, out, 0, emit, a, 3, {}, {},
                   [&](int row, const std::vector<float>& bias, int32_t& tok) {
                       ++calls;
                       check(row == 2 && bias[1] == 0 && bias[2] == 0 && bias[3] < 0 && bias[4] < 0,
                             "first Kanji and Kana kept, unrelated scripts still penalised");
                       tok = 0;
                       return true;
                   });
    check(calls == 1 && out[0] == 1 && out[1] == 2 && out[2] == 0, "only the stray Hangul was redrawn");
    g.begin(Mode::auto_mode, &sv, src, 1, target({"Translate into Chinese."}));
    check(g.banned_mask == (kAllGuardedScripts & ~kScriptCJK), "Chinese does not enable Kana");
    g.begin(Mode::ban_cjk, &sv, src, 1, extra);
    check(g.hard_ban && (g.banned_mask & kScriptCJK), "a translation request cannot override ban-cjk");
    g.begin(Mode::off, &sv, src, 1, extra);
    check(!g.on, "off stays off");
    g.begin(Mode::ban_latin, &sv, src, 1, extra);
    check(!g.on, "ban-latin uses the actual turn");
}

void test_ban_latin() {
    // 0: "hello" (Latin), 1: "Привет" (Cyrillic), 2: "`", 3: "```", 4: "```json", 5: "мир" (EOS)
    std::vector<std::string> bytes = {"hello", "Привет", "`", "```", "```json", "мир"};
    std::vector<int32_t> ends = {5};
    ScriptVocab sv;
    sv.build(bytes, ends);
    check(sv.token_script(0) == kScriptLatin && (sv.token_marks(0) & ScriptVocab::kMarkTick) == 0,
          "Latin token has no code mark");
    check((sv.token_marks(2) & ScriptVocab::kMarkTick) != 0 && (sv.token_marks(3) & ScriptVocab::kMarkFence) != 0 &&
              (sv.token_marks(4) & ScriptVocab::kMarkFence) != 0,
          "backtick and fence tokens carry their marks");

    const std::vector<int64_t> eos = {5};
    const std::vector<float> no_bias;
    const int64_t ru_prompt[] = {1};
    const int64_t en_prompt[] = {0};
    int emit_a = 0, a = 0, calls = 0;

    ScriptGuard g;
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    check(g.on && !g.hard_ban && g.banned_mask == kScriptLatin, "ban-latin guards Latin only when the user turn is Cyrillic");

    // auto never guards Latin
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, ru_prompt, 1);
    check((g.banned_mask & kScriptLatin) == 0, "auto leaves Latin out of the guarded set");

    // A plain Latin word is resampled to a non-Latin token.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out1[] = {0};
    emit_a = 0; a = 0; calls = 0;
    g.check_window(&sv, out1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out1[0] == 1, "plain Latin word is resampled");

    // Fenced code: Latin inside the fence is kept; Latin after the closing fence is resampled.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out2[] = {4, 0, 3, 0};  // ```json, hello, ```, hello
    emit_a = 3; a = 3; calls = 0;
    g.check_window(&sv, out2, 0, emit_a, a, 4, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out2[1] == 0 && out2[3] == 1, "Latin inside a fence is kept; after the fence it is resampled");

    // Inline code span: the same with one backtick each way.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    int32_t out3[] = {2, 0, 2, 0};  // `, hello, `, hello
    emit_a = 3; a = 3; calls = 0;
    g.check_window(&sv, out3, 0, emit_a, a, 4, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& t) { ++calls; t = 1; return true; });
    check(calls == 1 && out3[1] == 0 && out3[3] == 1, "Latin inside inline code is kept; outside it is resampled");

    // A last user turn with Latin turns the mode off; Latin only in the system turn does not.
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, en_prompt, 1);
    check(!g.on, "ban-latin is off when the last user turn has Latin");
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1, kScriptLatin);
    check(g.on, "Latin in the system turn does not turn ban-latin off");
}

void test_pending_utf8_guard() {
    // Simulated byte-level BPE tokens across multi-byte UTF-8 boundaries:
    // 0: "ok", 1: "\xE3" (ambiguous lead), 2: "\x81" (Kana byte 2), 3: "\x82" (byte 3 -> あ),
    // 4: "\x84\xB1" (Hangul Jamo ㄱ = E3 84 B1), 5: "\x90\x80" (CJK Ext-A 㐀 = E3 90 80),
    // 6: "\xF0" (ambiguous 4-byte lead), 7: "\x9F\x98\x80" (Emoji 😀 = F0 9F 98 80),
    // 8: "\xA0\x80\x80" (CJK Ext-B = F0 A0 80 80), 9: "\x84" (byte 2 shared by Bopomofo & Hangul Jamo),
    // 10: "\x85" (byte 3 -> Bopomofo ㄅ = E3 84 85, CJK), 11: "\xB1" (byte 3 -> Hangul Jamo ㄱ = E3 84 B1),
    // 12: "<eos>"
    std::vector<std::string> bytes = {
        "ok", "\xE3", "\x81", "\x82", "\x84\xB1", "\x90\x80", "\xF0", "\x9F\x98\x80", "\xA0\x80\x80",
        "\x84", "\x85", "\xB1", "<eos>"
    };
    std::vector<int32_t> ends = {12};
    ScriptVocab sv;
    sv.build(bytes, ends);
    const std::vector<int64_t> eos = {12};
    const std::vector<float> no_bias;

    const int64_t prompt[] = {1, 2, 3};
    ScriptGuard automatic;
    automatic.begin(CommonOptions::ScriptFilter::auto_mode, &sv, prompt, 3);
    check((automatic.banned_mask & (kScriptKana | kScriptCJK)) == 0,
          "auto allows Kana and Kanji for a split Hiragana prompt");
    const int64_t interrupted[] = {1, 12, 2, 3};
    check(sv.prompt_scripts(interrupted, 4) == 0, "end tokens interrupt split prompt bytes");

    // 1. Hard ban on CJK + Kana (preserving Hangul): 0xE3 + 0x81 (Hiragana あ) must be caught on byte 2
    //    and continuation-aware bias must ban 0x81, 0x90\x80, ASCII "ok" while allowing Hangul Jamo 0x84\xB1.
    ScriptGuard g;
    g.on = true;
    g.hard_ban = true;
    g.banned_mask = kScriptCJK | kScriptKana;
    int32_t out_kana[] = {1, 2, 3};  // <E3> <81> <82>
    int emit_a = 2, a = 2, calls = 0;
    std::vector<float> seen_bias;
    check(g.check_window(&sv, out_kana, 0, emit_a, a, 3, eos, no_bias,
                         [&](int miss, const std::vector<float>& b, int32_t& tok) {
                             ++calls;
                             seen_bias = b;
                             check(miss == 1, "split Kana caught at byte-2 token");
                             tok = 4;  // valid Hangul Jamo continuation ㄱ
                             return true;
                         }),
          "pending UTF-8 check_window succeeds");
    check(calls == 1 && out_kana[1] == 4 && emit_a == 1 && g.utf8_len == 0,
          "split Kana resampled to Hangul Jamo and resets pending UTF-8 state");
    check(std::isinf(seen_bias[0]) && std::isinf(seen_bias[2]) && std::isinf(seen_bias[5]) && seen_bias[4] == 0.0f,
          "pending_utf8_bias blocks ASCII break, Kana, and CJK Ext-A while allowing Hangul Jamo");

    // 2. Hangul Jamo split across tokens (<E3> + <84 B1> = ㄱ) passes untouched with 0 resamples.
    g.utf8_len = 0;
    int32_t out_jamo[] = {1, 4};
    emit_a = 1; a = 1; calls = 0;
    check(g.check_window(&sv, out_jamo, 0, emit_a, a, 2, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "split Hangul Jamo passes");
    check(calls == 0 && emit_a == 1 && g.utf8_len == 0, "split Hangul Jamo incurs 0 resamples");

    // 3. 3-token 1-byte-at-a-time split across ambiguous byte 2 (0xE3 0x84 covers Bopomofo U+3100..312F and Hangul Jamo U+3130..313F):
    //    <E3> + <84> + <85> (Bopomofo ㄅ = CJK) is caught on byte 3, while <E3> + <84> + <B1> (Hangul ㄱ) passes.
    g.utf8_len = 0;
    int32_t out_bopo[] = {1, 9, 10};  // <E3> <84> <85>
    emit_a = 2; a = 2; calls = 0;
    seen_bias.clear();
    g.check_window(&sv, out_bopo, 0, emit_a, a, 3, eos, no_bias,
                   [&](int miss, const std::vector<float>& b, int32_t& tok) {
                       ++calls;
                       seen_bias = b;
                       check(miss == 2, "3-token split Bopomofo caught at byte-3 token");
                       tok = 11;  // valid byte-3 Hangul Jamo ㄱ
                       return true;
                   });
    check(calls == 1 && out_bopo[2] == 11 && emit_a == 2 && g.utf8_len == 0 &&
              std::isinf(seen_bias[10]) && seen_bias[11] == 0.0f,
          "3-token split Bopomofo blocked at byte 3 while Hangul Jamo byte 3 allowed");

    // 4. Emoji split across tokens (<F0> + <9F 98 80> = 😀) passes untouched, while CJK Ext-B (<F0> + <A0 80 80>) is blocked.
    g.utf8_len = 0;
    int32_t out_emoji[] = {6, 7};
    emit_a = 1; a = 1; calls = 0;
    g.check_window(&sv, out_emoji, 0, emit_a, a, 2, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; });
    check(calls == 0 && emit_a == 1 && g.utf8_len == 0, "split Emoji passes with 0 resamples");

    int32_t out_extb[] = {6, 8};
    emit_a = 1; a = 1; calls = 0;
    seen_bias.clear();
    g.check_window(&sv, out_extb, 0, emit_a, a, 2, eos, no_bias,
                   [&](int miss, const std::vector<float>& b, int32_t& tok) {
                       ++calls;
                       seen_bias = b;
                       check(miss == 1, "split CJK Ext-B caught at continuation");
                       tok = 7;
                       return true;
                   });
    check(calls == 1 && out_extb[1] == 7 && g.utf8_len == 0 && std::isinf(seen_bias[8]) && seen_bias[7] == 0.0f,
          "split CJK Ext-B blocked while Emoji continuation allowed");

    // 5. Soft penalty (auto mode) penalizes banned continuations without banning non-banned tokens.
    const uint8_t p_e3[1] = {0xE3u};
    std::vector<float> soft;
    sv.pending_utf8_bias(p_e3, 1, no_bias, kScriptCJK | kScriptKana, false, soft);
    check(soft[0] == 0.0f && soft[4] == 0.0f && soft[2] < 0.0f && !std::isinf(soft[2]) && soft[5] < 0.0f,
          "soft pending_utf8_bias applies finite penalty only to banned continuations");

    // 6. Hard-ban fallback when no continuation is allowed: must never collapse all logits to -inf.
    std::vector<float> fb;
    sv.pending_utf8_bias(p_e3, 1, no_bias, kScriptCJK | kScriptKana | kScriptHangul, true, fb);
    bool any_finite = false;
    for (float v : fb) {
        if (v > -std::numeric_limits<float>::infinity()) {
            any_finite = true;
            break;
        }
    }
    check(any_finite, "hard-ban pending_utf8_bias falls back instead of collapsing all logits to -inf");
    const uint8_t mixed[] = {0xE3u, 0x84u};
    sv.pending_utf8_bias(mixed, 2, no_bias, kScriptCJK | kScriptHangul, true, fb);
    check(fb[0] == 0.0f && std::isinf(fb[10]) && std::isinf(fb[11]),
          "fallback cannot complete a banned Bopomofo or Hangul character");
}

void test_prefix_primitives() {
    // 0: "hello" (Latin), 1: "Привет" (Cyrillic), 2: "`", 3: "```", 4: "\xE3", 5: "\x90\x80" (CJK Ext-A),
    // 6: "\x88\x80" (neutral E3 cont U+3200), 7: "<eos>"
    std::vector<std::string> bytes = {"hello", "Привет", "`", "```", "\xE3", "\x90\x80", "\x88\x80", "<eos>"};
    std::vector<int32_t> ends = {7};
    ScriptVocab sv;
    sv.build(bytes, ends);
    const std::vector<float> no_bias;
    const std::vector<int64_t> eos = {7};

    // 1. redraw_bias switches to pending_utf8_bias only when utf8_len > 0 at accepted prefix.
    ScriptGuard g;
    const int64_t prompt[] = {0};
    g.begin(CommonOptions::ScriptFilter::ban_cjk, &sv, prompt, 1);
    std::shared_ptr<const std::vector<float>> sb;
    std::vector<float> scratch;
    const std::vector<float>* bp = nullptr;
    check(g.redraw_bias(&sv, no_bias, sb, scratch, bp) && bp != nullptr && (*bp)[0] == 0.0f && (*bp)[5] == 0.0f,
          "redraw_bias uses static bias when utf8_len == 0");

    g.advance_token(&sv, 4);   // commit ambiguous 0xE3 (e.g. from grammar redraw)
    check(g.utf8_len == 1 && g.utf8_buf[0] == 0xE3u && g.emitted_pos == 1, "advance_token records pending 0xE3");
    check(g.redraw_bias(&sv, no_bias, sb, scratch, bp) && bp != nullptr && std::isinf((*bp)[0]) &&
              std::isinf((*bp)[5]) && (*bp)[6] == 0.0f,
          "redraw_bias uses pending_utf8_bias when accepted prefix ends with 0xE3");

    g.advance_token(&sv, 6);   // commit neutral continuation
    check(g.utf8_len == 0 && g.emitted_pos == 2, "advance_token clears pending UTF-8 after completion");

    // 2. ban-latin: redraw_bias suppresses script bias inside code spans, and resampled tick/fence updates state.
    const int64_t ru_prompt[] = {1};
    g.begin(CommonOptions::ScriptFilter::ban_latin, &sv, ru_prompt, 1);
    check(g.redraw_bias(&sv, no_bias, sb, scratch, bp) && (*bp)[0] < 0.0f,
          "ban-latin redraw_bias penalizes Latin outside code spans");
    int32_t out_tick[] = {0};  // Latin outside code -> resampled to "`" (opens inline code)
    int emit_a = 0, a = 0;
    check(g.check_window(&sv, out_tick, 0, emit_a, a, 1, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t& tok) { tok = 2; return true; }),
          "ban-latin resample to backtick succeeds");
    check(g.inline_open, "check_window updates inline_open when resample picks a backtick");
    check(!g.redraw_bias(&sv, no_bias, sb, scratch, bp) && bp == &no_bias,
          "ban-latin redraw_bias is inactive inside an open code span");
    g.advance_token(&sv, 2);
    check(!g.inline_open && g.redraw_bias(&sv, no_bias, sb, scratch, bp),
          "closing backtick re-enables ban-latin redraw_bias");
}

}  // namespace

int main() {
    test_defaults();
    test_classify();
    test_decode_pack_bytes();
    test_vocab_and_guard();
    test_translation_script();
    test_ban_latin();
    test_pending_utf8_guard();
    test_prefix_primitives();
    if (g_fail == 0) std::printf("script_guard_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
