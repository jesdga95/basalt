// tests/program/script_guard_test.cpp - unit tests for Unicode script classification and ScriptGuard.
#include "basalt/program/grammar/guard.hpp"
#include "basalt/program/script_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

    // Incomplete UTF-8 3-byte lead bytes split across BPE tokens
    const std::string split_cjk = "\xE4\xB8";     // first 2 bytes of 中 (E4 B8 AD)
    const std::string split_hangul = "\xEC\xB2";  // first 2 bytes of 처 (EC B2 98)
    const std::string split_yi = "\xEA\x80";      // first 2 bytes of ꀀ (U+A000 Yi): must NOT be flagged as Hangul
    const std::string split_emdash = "\xE2\x80";  // first 2 bytes of — (E2 80 94): must NOT be flagged
    check((classify_utf8_scripts(split_cjk) & kScriptCJK) != 0, "split UTF-8 CJK lead bytes detected");
    check((classify_utf8_scripts(split_hangul) & kScriptHangul) != 0, "split UTF-8 Hangul lead bytes detected");
    check(classify_utf8_scripts(split_yi) == 0, "split UTF-8 Yi lead bytes NOT flagged as Hangul");
    check(classify_utf8_scripts(split_emdash) == 0, "split UTF-8 em-dash lead bytes NOT flagged");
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

}  // namespace

int main() {
    test_defaults();
    test_classify();
    test_decode_pack_bytes();
    test_vocab_and_guard();
    test_ban_latin();
    if (g_fail == 0) std::printf("script_guard_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
