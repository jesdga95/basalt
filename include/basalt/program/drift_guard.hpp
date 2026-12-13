// include/basalt/program/drift_guard.hpp - bounded-deficit speculative acceptance with a bidirectional Red-Zone shield.
// Implements LuckySpec DriftGuard (https://doi.org/10.5281/zenodo.25074813) on top of ModelSession::row_logprobs.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/kernels/logprobs.hpp"

namespace basalt::program {

namespace grammar {
class Vocab;
}

/// Five-gate configuration for --drift-guard (default off = exact decoding).
struct DriftGuardConfig {
    bool enabled = false;
    bool redzone = true;      ///< Gate 1: bidirectional Red-Zone shield (both draft and target pick)
    float sharp = 0.95f;      ///< Gate 2: reject relaxation if target top-1 prob p_y >= sharp
    float alpha = 0.14f;      ///< Gate 3: require p_d >= alpha * p_y
    float min_p = 0.04f;      ///< Gate 3: require p_d >= min_p
    int max_rank = 6;         ///< Gate 3: require 0-based rank(d) <= max_rank
    int max_consec = 2;       ///< Gate 4: consecutive relaxed drafts before forcing an exact anchor
    float d_max = 3.00f;      ///< Gate 5: O(1) leaky-integrator deficit cap L_t <= d_max
    float gamma = 0.82f;      ///< Gate 5: per-step exponential decay factor in (0, 1)

    static DriftGuardConfig preset_d30() {
        DriftGuardConfig c;
        c.enabled = true;
        return c;
    }

    static DriftGuardConfig preset_d55() {
        DriftGuardConfig c;
        c.enabled = true;
        c.sharp = 0.98f;
        c.alpha = 0.06f;
        c.min_p = 0.015f;
        c.max_rank = 12;
        c.max_consec = 3;
        c.d_max = 5.50f;
        c.gamma = 0.85f;
        return c;
    }

    /// Parses "off", "default" / "d30", "d55", or a finite float D_max in (0, 16] (on top of d30 gates).
    static bool parse_spec(const char* s, DriftGuardConfig& out);
};

/// Deterministic Red-Zone token classifier (digits, math/code operators, indentation >= 2 spaces, control chars,
/// negation/control-flow keywords, CJK numerals and negations).  Empty byte strings (control/special tokens) are red.
bool is_red_zone_token(std::string_view token_bytes);

/// Per-vocabulary Red-Zone mask and optional tool-call delimiter IDs (built once per served model, shared across slots).
class DriftGuardVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids,
               std::string_view tool_open = {}, std::string_view tool_close = {});
    void build(const grammar::Vocab& vocab, std::string_view tool_open = {}, std::string_view tool_close = {});

    bool empty() const { return red_.empty(); }
    size_t size() const { return red_.size(); }
    size_t red_count() const { return red_count_; }

    /// Out-of-range IDs conservatively return true (protected).
    bool is_red(int32_t id) const {
        return id < 0 || (size_t) id >= red_.size() || red_[(size_t) id] != 0;
    }

    int32_t tool_open_id() const { return tool_open_id_; }
    int32_t tool_close_id() const { return tool_close_id_; }

private:
    std::vector<uint8_t> red_;
    size_t red_count_ = 0;
    int32_t tool_open_id_ = -1;
    int32_t tool_close_id_ = -1;
};

/// Per-request / per-slot O(1)-memory DriftGuard streaming verifier.
struct DriftGuard {
    DriftGuardConfig cfg{};
    bool on = false;
    float ledger = 0.0f;
    float max_ledger = 0.0f;
    int consec_relaxed = 0;
    bool in_tool_call = false;

    uint64_t strict_accepted = 0;
    uint64_t relaxed_accepted = 0;
    uint64_t blk_redzone = 0;
    uint64_t blk_sharp = 0;
    uint64_t blk_prob = 0;
    uint64_t blk_consec = 0;
    uint64_t blk_ledger = 0;
    uint64_t probes = 0;

    void begin(const DriftGuardConfig& c, const DriftGuardVocab* vocab, bool eligible) {
        cfg = c;
        on = c.enabled && eligible && vocab != nullptr && !vocab->empty();
        ledger = 0.0f;
        max_ledger = 0.0f;
        consec_relaxed = 0;
        in_tool_call = false;
        strict_accepted = relaxed_accepted = 0;
        blk_redzone = blk_sharp = blk_prob = blk_consec = blk_ledger = probes = 0;
    }

    bool active() const { return on; }

    /// Verifies drafted tokens window[1..T-1] against greedy picks outv[0..T-1] and returns accepted draft count `a`.
    /// When a non-red-zone mismatch passes all 5 gates, overwrites outv[a] = window[a + 1] so emitted tokens stay
    /// 100% consistent with the target model's KV/recurrent state in subsequent rows.
    /// `probe(int row, int32_t draft_id, int top, float* lp_row)` fills kLogprobStride floats as row_logprobs() does
    /// and is invoked lazily ONLY on non-red-zone, non-consecutive-capped mismatches (0 calls on exact matches).
    template <typename ProbeFn>
    int accept_window(const DriftGuardVocab* vocab, const int32_t* window, int32_t* outv, int T, ProbeFn&& probe) {
        auto note_tool = [&](int32_t tok) {
            if (vocab == nullptr) return;
            if (vocab->tool_open_id() >= 0 && tok == vocab->tool_open_id()) in_tool_call = true;
            else if (vocab->tool_close_id() >= 0 && tok == vocab->tool_close_id()) in_tool_call = false;
        };

        int a = 0;
        if (!on || vocab == nullptr || T <= 1) {
            while (a < T - 1 && window[a + 1] == outv[a]) ++a;
            return a;
        }

        const int top = std::clamp(cfg.max_rank + 1, 1, basalt::kernels::kLogprobMaxTop);
        std::array<float, basalt::kernels::kLogprobStride> lp{};

        while (a < T - 1) {
            const int32_t d = window[a + 1];
            const int32_t y = outv[a];
            if (d == y) {
                consec_relaxed = 0;
                ledger *= cfg.gamma;
                ++strict_accepted;
                note_tool(y);
                ++a;
                continue;
            }
            // Gate 1: Bidirectional Red-Zone + tool-call shield (checked before any GPU logit probe).
            if (in_tool_call || (cfg.redzone && (vocab->is_red(d) || vocab->is_red(y)))) {
                ++blk_redzone;
                break;
            }
            // Gate 4: Hard anchor consecutive spacing (also checked before any GPU probe).
            if (consec_relaxed >= cfg.max_consec) {
                ++blk_consec;
                break;
            }

            // Lazy GPU probe for this mismatch row only.
            ++probes;
            if (!probe(a, d, top, lp.data())) break;

            int32_t top0_id = -1;
            std::memcpy(&top0_id, &lp[2], sizeof(int32_t));
            if (top0_id != y) {
                // Target pick does not match raw head top-1 (e.g. active bias/penalty): stay exact.
                break;
            }

            const float lp_d = lp[0];
            const float lp_y = lp[3];
            const float p_d = std::isfinite(lp_d) ? std::exp(lp_d) : 0.0f;
            const float p_y = std::isfinite(lp_y) ? std::exp(lp_y) : 1.0f;

            // Gate 2: Target sharpness guard.
            if (p_y >= cfg.sharp) {
                ++blk_sharp;
                break;
            }

            int rank_d = top;
            for (int j = 0; j < top; ++j) {
                int32_t id_j = -1;
                std::memcpy(&id_j, &lp[(size_t) (2 + 2 * j)], sizeof(int32_t));
                if (id_j < 0) break;
                if (id_j == d) {
                    rank_d = j;
                    break;
                }
            }

            // Gate 3: Support rank + relative ratio + absolute probability floor.
            if (rank_d > cfg.max_rank || p_d < cfg.min_p || p_d < cfg.alpha * p_y) {
                ++blk_prob;
                break;
            }

            // Gate 5: O(1) leaky-integrator deficit ledger brake.
            const float kl = std::max(0.0f, lp_y - lp_d);
            const float next_l = ledger * cfg.gamma + kl;
            if (!std::isfinite(next_l) || next_l > cfg.d_max) {
                ++blk_ledger;
                break;
            }

            outv[a] = d;
            ledger = next_l;
            if (ledger > max_ledger) max_ledger = ledger;
            ++consec_relaxed;
            ++relaxed_accepted;
            note_tool(d);
            ++a;
        }

        // The bonus token outv[a] is always an exact target pick (hard anchor).
        consec_relaxed = 0;
        ledger *= cfg.gamma;
        ++strict_accepted;
        note_tool(outv[a]);
        return a;
    }

    std::string summary() const;
};

}  // namespace basalt::program
