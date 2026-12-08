// include/basalt/program/script_guard.hpp - prompt-aware Unicode script leakage guard for --serve.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "basalt/program/options.hpp"

namespace basalt::program {

namespace grammar {
class Vocab;
}

enum ScriptMask : uint8_t {
    kScriptCJK    = 1 << 0,  // CJK Unified Ideographs + Extensions + Compatibility Ideographs
    kScriptHangul = 1 << 1,  // Hangul Syllables + Jamo
    kScriptKana   = 1 << 2,  // Hiragana + Katakana
};

/// Returns the ScriptMask bits present in UTF-8 `text`.
uint8_t classify_utf8_scripts(std::string_view text);

/// Per-vocabulary script bitmask + lazily built logit-bias vectors (shared across slots).
class ScriptVocab {
public:
    void build(const std::vector<std::string>& token_bytes, const std::vector<int32_t>& end_ids);
    void build(const grammar::Vocab& vocab);

    bool empty() const { return scripts_.empty(); }
    size_t size() const { return scripts_.size(); }

    uint8_t token_script(int32_t id) const {
        return (id >= 0 && (size_t) id < scripts_.size()) ? scripts_[(size_t) id] : 0;
    }

    bool prompt_has_cjk(const int64_t* ids, size_t n) const;

    /// Static n_vocab bias vector (-inf for hard_ban, -10.0f for soft penalty on CJK|Hangul; 0.0f elsewhere).
    const std::vector<float>& bias(bool hard_ban) const;

    /// Combines `req_bias` (if non-empty) with `bias(hard_ban)` into `out`.
    void combined_bias(const std::vector<float>& req_bias, bool hard_ban, std::vector<float>& out) const;

private:
    std::vector<uint8_t> scripts_;
    mutable std::once_flag soft_once_, hard_once_;
    mutable std::vector<float> soft_bias_, hard_bias_;
};

/// Per-request script leakage state; 1-byte check per emitted token on the hot path, resample_row only on a hit.
struct ScriptGuard {
    bool on = false;
    bool hard_ban = false;
    uint8_t banned_mask = 0;

    void begin(CommonOptions::ScriptFilter mode, const ScriptVocab* sv, const int64_t* prompt, size_t n_prompt);

    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any id in `eos_ids`). If a banned script token is
    /// found at `miss`, invokes `resample(miss, bias_vec, new_tok)`, writes `out[miss] = new_tok`, and truncates
    /// `emit_a = a = miss`. Returns false only if `resample` fails.
    template<typename ResampleFn>
    bool check_window(const ScriptVocab* sv, int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, const std::vector<float>& req_bias,
                      ResampleFn&& resample) const {
        if (!on || sv == nullptr || sv->empty()) return true;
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
        if (miss < 0) return true;
        int32_t new_tok = out[miss];
        if (req_bias.empty()) {
            if (!resample(miss, sv->bias(hard_ban), new_tok)) return false;
        } else {
            std::vector<float> comb;
            sv->combined_bias(req_bias, hard_ban, comb);
            if (!resample(miss, comb, new_tok)) return false;
        }
        out[miss] = new_tok;
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
