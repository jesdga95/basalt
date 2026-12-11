// tests/program/drift_guard_test.cpp - unit tests for DriftGuard Red-Zone shield, 5-gate verifier, and bounded ledger.
#include "basalt/program/drift_guard.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::program;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_id(float& slot, int32_t id) {
    std::memcpy(&slot, &id, sizeof(int32_t));
}

// Helper: populate a synthetic row_logprobs output buffer given sorted (token_id, prob) pairs and the queried draft id.
void fill_lp(float* lp, int32_t draft_id, const std::vector<std::pair<int32_t, float>>& dist, int top) {
    for (int i = 0; i < basalt::kernels::kLogprobStride; ++i) lp[i] = 0.0f;
    float p_d = 1e-9f;
    for (const auto& kv : dist) {
        if (kv.first == draft_id) {
            p_d = kv.second;
            break;
        }
    }
    lp[0] = std::log(p_d);
    lp[1] = 0.0f;
    for (int j = 0; j < top; ++j) {
        if ((size_t) j < dist.size()) {
            write_id(lp[2 + 2 * j], dist[(size_t) j].first);
            lp[3 + 2 * j] = std::log(dist[(size_t) j].second);
        } else {
            write_id(lp[2 + 2 * j], -1);
            lp[3 + 2 * j] = -1e30f;
        }
    }
}

DriftGuardVocab make_test_vocab() {
    // 0: " the" (safe)
    // 1: " quick" (safe)
    // 2: " brown" (safe)
    // 3: " fox" (safe)
    // 4: " jumped" (safe)
    // 5: " over" (safe)
    // 6: "42" (RED: digit)
    // 7: " +" (RED: operator)
    // 8: "  " (RED: indentation >= 2 spaces)
    // 9: " not" (RED: negation keyword)
    // 10: " return" (RED: control keyword)
    // 11: "\xe4\xb8\x8d" (U+4E0D, RED: CJK negation)
    // 12: "\xe4\xb8\x89" (U+4E09, RED: CJK numeral)
    // 13: "<tool_call>" (RED: operator + tool open)
    // 14: "</tool_call>" (RED: operator + tool close)
    // 15: "" (RED: empty/control token)
    // 16: "hello" (safe prose, marked as EOS to test end_id protection)
    std::vector<std::string> bytes = {
        " the", " quick", " brown", " fox", " jumped", " over",
        "42", " +", "  ", " not", " return",
        "\xe4\xb8\x8d", "\xe4\xb8\x89",
        "<tool_call>", "</tool_call>", "", "hello",
    };
    DriftGuardVocab v;
    v.build(bytes, {16}, "<tool_call>\n", "\n</tool_call>");
    return v;
}

void test_red_zone_classifier() {
    check(!is_red_zone_token(" the"), "plain prose word is not red");
    check(!is_red_zone_token(" however"), "safe prose adverb is not red");
    check(!is_red_zone_token("."), "period punctuation is not red");
    check(!is_red_zone_token(","), "comma punctuation is not red");
    check(is_red_zone_token(""), "empty/control token is red");
    check(is_red_zone_token("  "), "2-space indentation is red");
    check(is_red_zone_token("    "), "4-space indentation is red");
    check(is_red_zone_token("\n"), "newline control byte is red");
    check(is_red_zone_token("7"), "digit is red");
    check(is_red_zone_token(" x1"), "token containing digit is red");
    check(is_red_zone_token(" ="), "math/code operator is red");
    check(is_red_zone_token(" not"), "negation keyword is red");
    check(is_red_zone_token(" Return"), "case-insensitive control keyword is red");
    check(is_red_zone_token("False"), "boolean literal is red");
    check(is_red_zone_token("\xe4\xb8\x8d\xe6\x98\xaf"), "CJK negation is red");
    check(is_red_zone_token("\xe4\xb8\x89\xe4\xb8\xaa"), "CJK numeral is red");
    check(is_red_zone_token("\xef\xbc\x95"), "fullwidth digit is red");
}

void test_spec_parser() {
    DriftGuardConfig c;
    check(DriftGuardConfig::parse_spec("default", c) && c.enabled && std::fabs(c.d_max - 3.0f) < 1e-6f, "default preset");
    check(DriftGuardConfig::parse_spec("d30", c) && c.enabled && c.max_rank == 6 && c.max_consec == 2, "d30 preset");
    check(DriftGuardConfig::parse_spec("d55", c) && c.enabled && std::fabs(c.d_max - 5.5f) < 1e-6f && c.max_rank == 12, "d55 preset");
    check(DriftGuardConfig::parse_spec("2.25", c) && c.enabled && std::fabs(c.d_max - 2.25f) < 1e-6f, "custom float D_max");
    check(DriftGuardConfig::parse_spec("off", c) && !c.enabled, "off disables");
    for (const char* bad : {"", "0", "-1", "17", "bogus", "3.0x"})
        check(!DriftGuardConfig::parse_spec(bad, c), "invalid spec rejected");
}

void test_bidirectional_redzone_and_zero_probes() {
    const DriftGuardVocab v = make_test_vocab();
    check(v.tool_open_id() == 13 && v.tool_close_id() == 14, "tool open/close IDs resolved");
    check(v.is_red(16), "EOS token is red even with prose text");
    check(v.is_red(-1) && v.is_red(999), "out-of-range IDs conservatively red");

    DriftGuard dg;
    dg.begin(DriftGuardConfig::preset_d30(), &v, true);

    // Exact match window: 0 probes!
    int probes_called = 0;
    int32_t win_exact[4] = {0, 1, 2, 3};
    int32_t out_exact[4] = {1, 2, 3, 4};
    int a = dg.accept_window(&v, win_exact, out_exact, 4, [&](int, int32_t, int, float*) {
        ++probes_called;
        return true;
    });
    check(a == 3 && probes_called == 0 && dg.strict_accepted == 4 && dg.relaxed_accepted == 0,
          "exact match accepts all drafts with 0 GPU probes");

    // Gate 1: mismatch where draft is red (6="42") -> blocked with 0 probes!
    int32_t win_rd[3] = {0, 6, 2};
    int32_t out_rd[3] = {1, 2, 3};
    a = dg.accept_window(&v, win_rd, out_rd, 3, [&](int, int32_t, int, float*) {
        ++probes_called;
        return true;
    });
    check(a == 0 && out_rd[0] == 1 && probes_called == 0 && dg.blk_redzone == 1,
          "red draft token blocked before GPU probe");

    // Gate 1: mismatch where target pick is red (9=" not") -> blocked with 0 probes!
    int32_t win_ry[3] = {0, 1, 2};
    int32_t out_ry[3] = {9, 2, 3};
    a = dg.accept_window(&v, win_ry, out_ry, 3, [&](int, int32_t, int, float*) {
        ++probes_called;
        return true;
    });
    check(a == 0 && out_ry[0] == 9 && probes_called == 0 && dg.blk_redzone == 2,
          "red target token blocked before GPU probe");

    // Gate 1b: inside <tool_call>...</tool_call> span, even safe prose mismatch is blocked with 0 probes!
    int32_t win_tool[2] = {0, 13};
    int32_t out_tool[2] = {13, 0};
    a = dg.accept_window(&v, win_tool, out_tool, 2, [&](int, int32_t, int, float*) {
        ++probes_called;
        return true;
    });
    check(a == 1 && dg.in_tool_call, "entering tool_call sets in_tool_call");
    int32_t win_in_tool[3] = {0, 1, 2};
    int32_t out_in_tool[3] = {2, 3, 4};
    a = dg.accept_window(&v, win_in_tool, out_in_tool, 3, [&](int, int32_t, int, float*) {
        ++probes_called;
        return true;
    });
    check(a == 0 && probes_called == 0 && dg.blk_redzone == 3, "tool-call span blocks prose relaxation with 0 probes");
}

void test_gates_2_3_4_and_5_bounded_ledger() {
    const DriftGuardVocab v = make_test_vocab();

    // Gate 2 (sharpness): p_y = 0.96 >= 0.95 blocks even if p_d = 0.04 and rank = 1.
    {
        DriftGuard dg;
        dg.begin(DriftGuardConfig::preset_d30(), &v, true);
        int32_t win[3] = {0, 2, 3};
        int32_t out[3] = {1, 3, 4};
        const int a = dg.accept_window(&v, win, out, 3, [&](int, int32_t d, int top, float* lp) {
            fill_lp(lp, d, {{1, 0.96f}, {2, 0.04f}}, top);
            return true;
        });
        check(a == 0 && dg.blk_sharp == 1 && dg.probes == 1, "Gate 2 sharpness guard blocks high-confidence target");
    }

    // Gate 3 (prob floor / ratio / rank): p_d = 0.02 < min_p (0.04) blocks.
    {
        DriftGuard dg;
        dg.begin(DriftGuardConfig::preset_d30(), &v, true);
        int32_t win[3] = {0, 2, 3};
        int32_t out[3] = {1, 3, 4};
        const int a = dg.accept_window(&v, win, out, 3, [&](int, int32_t d, int top, float* lp) {
            fill_lp(lp, d, {{1, 0.60f}, {3, 0.38f}, {2, 0.02f}}, top);
            return true;
        });
        check(a == 0 && dg.blk_prob == 1, "Gate 3 rejects low-probability draft");
    }

    // Gate 4 (consecutive relaxed cap = 2): 3 consecutive safe mismatches accept 2 and block the 3rd with 0 probe on 3rd!
    {
        DriftGuard dg;
        dg.begin(DriftGuardConfig::preset_d30(), &v, true);
        int32_t win[5] = {0, 2, 3, 4, 5};
        int32_t out[5] = {1, 2, 3, 5, 0};
        const int a = dg.accept_window(&v, win, out, 5, [&](int row, int32_t d, int top, float* lp) {
            const int32_t y = out[row];
            fill_lp(lp, d, {{y, 0.55f}, {d, 0.45f}}, top);
            return true;
        });
        check(a == 2 && out[0] == 2 && out[1] == 3 && out[2] == 3 && dg.relaxed_accepted == 2 &&
                  dg.blk_consec == 1 && dg.probes == 2,
              "Gate 4 caps consecutive relaxed drafts at max_consec=2 and skips probing the 3rd");
    }

    // Gate 5 (Theorem 1 O(1) bounded ledger): 10,000 adversarial steps never exceed D_max!
    {
        DriftGuard dg;
        DriftGuardConfig cfg = DriftGuardConfig::preset_d30();
        dg.begin(cfg, &v, true);
        bool ever_exceeded = false;
        for (int step = 0; step < 2500; ++step) {
            int32_t win[5] = {0, 2, 3, 4, 5};
            int32_t out[5] = {1, 2, 3, 5, 0};
            (void) dg.accept_window(&v, win, out, 5, [&](int row, int32_t d, int top, float* lp) {
                const int32_t y = out[row];
                // Large per-step deficit log(0.80 / 0.12) ~= 1.897 -> triggers ledger cap repeatedly!
                fill_lp(lp, d, {{y, 0.80f}, {d, 0.12f}, {0, 0.08f}}, top);
                return true;
            });
            if (dg.ledger > cfg.d_max + 1e-5f || dg.max_ledger > cfg.d_max + 1e-5f) ever_exceeded = true;
        }
        check(!ever_exceeded, "Gate 5 strictly bounds ledger <= D_max across 10,000 adversarial steps");
        check(dg.blk_ledger > 0 && dg.relaxed_accepted > 0, "Gate 5 both accepts safe drafts and brakes on cap");
        check(!dg.summary().empty(), "summary formats non-empty diagnostic line");
    }
}

}  // namespace

int main() {
    test_red_zone_classifier();
    test_spec_parser();
    test_bidirectional_redzone_and_zero_probes();
    test_gates_2_3_4_and_5_bounded_ledger();
    if (g_fail != 0) {
        std::printf("drift_guard_test: %d failures\n", g_fail);
        return 1;
    }
    std::printf("drift_guard_test: ok\n");
    return 0;
}
