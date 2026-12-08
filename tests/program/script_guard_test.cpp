// tests/program/script_guard_test.cpp - unit tests for Unicode script classification and ScriptGuard.
#include "basalt/program/script_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

void test_classify() {
    check(classify_utf8_scripts("hello world 123") == 0, "ascii has no guarded scripts");
    check(classify_utf8_scripts("Füllung Straße őűáé") == 0, "German/Hungarian diacritics are allowed");
    check((classify_utf8_scripts("Привет мир") & kScriptCyrillic) != 0, "Cyrillic detected");
    check((classify_utf8_scripts("สวัสดี") & kScriptThai) != 0, "Thai detected");
    check((classify_utf8_scripts("مرحبا") & kScriptArabic) != 0, "Arabic detected");
    check((classify_utf8_scripts("填充") & kScriptCJK) != 0, "CJK Unified Ideographs detected");
    check((classify_utf8_scripts("abc中def") & kScriptCJK) != 0, "mixed ASCII+CJK detected");
    check((classify_utf8_scripts("㐀") & kScriptCJK) != 0, "CJK Ext A detected");
    check((classify_utf8_scripts("처리") & kScriptHangul) != 0, "Hangul detected");
    check((classify_utf8_scripts("あいうカタカナ") & kScriptKana) != 0, "Kana detected");
}

void test_vocab_and_guard() {
    // 0: "hello", 1: "Füllung", 2: "填充" (CJK), 3: "처리" (Hangul), 4: "あ" (Kana),
    // 5: "Привет" (Cyrillic), 6: "สวัสดี" (Thai), 7: "填充" (EOS)
    std::vector<std::string> bytes = {"hello", "Füllung", "填充", "처리", "あ", "Привет", "สวัสดี", "填充"};
    std::vector<int32_t> ends = {7};
    ScriptVocab sv;
    sv.build(bytes, ends);
    check(!sv.empty() && sv.size() == 8, "ScriptVocab size");
    check(sv.token_script(0) == 0 && sv.token_script(1) == 0, "Latin tokens unflagged");
    check((sv.token_script(2) & kScriptCJK) != 0, "CJK token flagged");
    check((sv.token_script(3) & kScriptHangul) != 0, "Hangul token flagged");
    check((sv.token_script(4) & kScriptKana) != 0, "Kana token flagged");
    check((sv.token_script(5) & kScriptCyrillic) != 0, "Cyrillic token flagged");
    check((sv.token_script(6) & kScriptThai) != 0, "Thai token flagged");
    check(sv.token_script(7) == 0, "EOS token cleared");

    const int64_t de_prompt[] = {0, 1};
    const int64_t zh_prompt[] = {0, 2};
    const int64_t ko_prompt[] = {0, 3};
    const int64_t ja_prompt[] = {0, 4};
    const int64_t ru_prompt[] = {0, 5};

    // Soft vs hard bias
    const auto& soft = sv.bias(kAllGuardedScripts, false);
    const auto& hard = sv.bias(kScriptCJK | kScriptHangul, true);
    check(soft[0] == 0.0f && soft[2] == -10.0f && soft[3] == -10.0f && soft[5] == -10.0f, "soft bias values");
    check(hard[0] == 0.0f && std::isinf(hard[2]) && hard[2] < 0.0f && std::isinf(hard[3]) && hard[3] < 0.0f &&
              hard[5] == 0.0f,
          "hard bias values");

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

    // check_window: no hit
    g.begin(CommonOptions::ScriptFilter::auto_mode, &sv, de_prompt, 2);
    int32_t out_ok[] = {0, 1, 7};
    int emit_a = 2, a = 2;
    int calls = 0;
    const std::vector<int64_t> eos = {7};
    const std::vector<float> no_bias;
    check(g.check_window(&sv, out_ok, 0, emit_a, a, 3, eos, no_bias,
                         [&](int, const std::vector<float>&, int32_t&) { ++calls; return true; }),
          "no-hit returns true");
    check(calls == 0 && emit_a == 2 && a == 2, "no-hit does not resample or truncate");

    // check_window: hit at index 1 suppressed by -10.0f
    int32_t out_leak[] = {0, 2, 1};
    emit_a = 2;
    a = 2;
    check(g.check_window(&sv, out_leak, 0, emit_a, a, 3, eos, no_bias,
                         [&](int miss, const std::vector<float>& bias, int32_t& tok) {
                             ++calls;
                             check(miss == 1, "miss index is 1");
                             check(bias[2] == -10.0f && bias[5] == -10.0f, "soft penalty passed");
                             tok = 1;
                             return true;
                         }),
          "hit resample returns true");
    check(calls == 1 && out_leak[1] == 1 && emit_a == 1 && a == 1, "hit replaces token and truncates window");

    // Adaptive unlock: 2 consecutive surviving CJK tokens unlock kScriptCJK
    int32_t out_intent1[] = {2};
    emit_a = 0; a = 0;
    g.check_window(&sv, out_intent1, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 2; return true; });
    check((g.banned_mask & kScriptCJK) != 0 && g.streak_count == 1, "1st surviving token sets streak=1");

    int32_t out_intent2[] = {2};
    emit_a = 0; a = 0;
    g.check_window(&sv, out_intent2, 0, emit_a, a, 1, eos, no_bias,
                   [&](int, const std::vector<float>&, int32_t& tok) { tok = 2; return true; });
    check((g.banned_mask & kScriptCJK) == 0 && g.streak_count == 0, "2nd surviving token unlocks kScriptCJK");
}

}  // namespace

int main() {
    test_classify();
    test_vocab_and_guard();
    if (g_fail == 0) std::printf("script_guard_test: all passed\n");
    return g_fail == 0 ? 0 : 1;
}
