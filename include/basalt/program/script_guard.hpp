// include/basalt/program/script_guard.hpp - prompt-aware Unicode script leakage guard for --serve.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "basalt/program/options.hpp"

namespace basalt::program {

namespace grammar {
class Vocab;
}

enum ScriptMask : uint8_t {
    kScriptCJK      = 1 << 0,  // CJK Unified Ideographs + Ext + Compat + CJK Punctuation + Fullwidth
    kScriptHangul   = 1 << 1,  // Hangul Syllables + Jamo
    kScriptKana     = 1 << 2,  // Hiragana + Katakana
    kScriptCyrillic = 1 << 3,  // Cyrillic + Supplement
    kScriptThai     = 1 << 4,  // Thai
    kScriptArabic   = 1 << 5,  // Arabic
};

inline constexpr int kNumGuardedScripts = 6;
inline constexpr uint8_t kAllGuardedScripts =
    kScriptCJK | kScriptHangul | kScriptKana | kScriptCyrillic | kScriptThai | kScriptArabic;

/// Returns the ScriptMask bits present in UTF-8 `text` (including incomplete CJK/Hangul UTF-8 lead bytes).
uint8_t classify_utf8_scripts(std::string_view text);

/// Per-vocabulary script bitmask + bounded, thread-safe bias vector cache (shared across slots).
class ScriptVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids);
    void build(const grammar::Vocab& vocab);

    bool empty() const { return scripts_.empty(); }
    size_t size() const { return scripts_.size(); }

    uint8_t token_script(int32_t id) const {
        return (id >= 0 && (size_t) id < scripts_.size()) ? scripts_[(size_t) id] : 0;
    }

    /// Bitwise OR of ScriptMask bits across `ids[0..n)`.
    uint8_t prompt_scripts(const int64_t* ids, size_t n) const;

    /// Cached n_vocab bias vector (-inf for hard_ban, -10.0f for soft penalty on `banned_mask`; 0.0f elsewhere).
    std::shared_ptr<const std::vector<float>> bias(uint8_t banned_mask, bool hard_ban) const;

    /// Combines `req_bias` (if non-empty) with `bias(banned_mask, hard_ban)` into `out`.
    void combined_bias(const std::vector<float>& req_bias, uint8_t banned_mask, bool hard_ban,
                       std::vector<float>& out) const;

private:
    static constexpr size_t kMaxCachedBiases = 8;
    std::vector<uint8_t> scripts_;
    mutable std::mutex mu_;
    mutable std::unordered_map<uint16_t, std::shared_ptr<const std::vector<float>>> bias_cache_;
};

/// Per-request script leakage state; 1-byte check per emitted token on the hot path, resample_row only on a hit.
struct ScriptGuard {
    bool on = false;
    bool hard_ban = false;
    uint8_t banned_mask = 0;
    std::array<uint8_t, kNumGuardedScripts> streak{};

    void begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt);

    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any id in `eos_ids`). If a banned script token is
    /// found at `miss`, invokes `resample(miss, bias_vec, new_tok)`, writes `out[miss] = new_tok`, and truncates
    /// `emit_a = a = miss`. In soft (`auto`) mode, per-script consecutive surviving streaks unlock a script after 2
    /// consecutive tokens (resetting whenever any non-banned token precedes `miss`, so window size does not matter).
    template<typename ResampleFn>
    bool check_window(const ScriptVocab* sv, int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, const std::vector<float>& req_bias,
                      ResampleFn&& resample) {
        if (!on || banned_mask == 0 || sv == nullptr || sv->empty()) return true;
        const int limit = std::min(emit_a, max_emit - 1);
        int miss = -1;
        for (int i = first; i <= limit; ++i) {
            const int32_t tok = out[i];
            if ((sv->token_script(tok) & banned_mask) != 0) {
                miss = i;
                break;
            }
            if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok) != eos_ids.end()) break;
        }
        if (miss < 0) {
            streak.fill(0);
            return true;
        }
        if (miss > first) streak.fill(0);
        int32_t new_tok = out[miss];
        if (req_bias.empty()) {
            const auto sb = sv->bias(banned_mask, hard_ban);
            if (!resample(miss, *sb, new_tok)) return false;
        } else {
            std::vector<float> comb;
            sv->combined_bias(req_bias, banned_mask, hard_ban, comb);
            if (!resample(miss, comb, new_tok)) return false;
        }
        if (!hard_ban) {
            const uint8_t survived = sv->token_script(new_tok) & banned_mask;
            for (int b = 0; b < kNumGuardedScripts; ++b) {
                const uint8_t bit = (uint8_t) (1u << b);
                if ((survived & bit) != 0) {
                    if (++streak[(size_t) b] >= 2) {
                        banned_mask &= (uint8_t) ~bit;
                        streak[(size_t) b] = 0;
                    }
                } else {
                    streak[(size_t) b] = 0;
                }
            }
            if (banned_mask == 0) on = false;
        }
        out[miss] = new_tok;
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
