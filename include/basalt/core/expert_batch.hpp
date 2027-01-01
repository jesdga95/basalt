// A bounded routing batch and its expert-to-token/output-row mapping, without device addresses.
#pragma once

#include <array>
#include <cstdint>
#include <string>

namespace basalt::core {

template <int MaxTokens>
struct ExpertUse {
    int nt = 0;
    int tok[MaxTokens] = {};
    int row[MaxTokens] = {};
};

/// Experts in first-use order; every routed slot maps back to its original token-major output row.
template <int MaxTokens, int MaxPicks>
class ExpertBatch {
    static_assert(MaxTokens > 0 && MaxPicks > 0);

public:
    static constexpr int kCapacity = MaxTokens * MaxPicks;
    int n_unique = 0;
    std::array<int32_t, kCapacity> experts;
    std::array<int, kCapacity> row_expert;
    std::array<ExpertUse<MaxTokens>, kCapacity> uses;

    /// On failure no partial batch is published (n_unique is zero).
    bool group(const int32_t* ids, int tokens, int picks, int expert_count, std::string& err) {
        n_unique = 0;
        err.clear();
        const auto fail = [&](const char* why) {
            n_unique = 0;
            err = why;
            return false;
        };
        if (!ids || tokens < 1 || tokens > MaxTokens || picks < 1 || picks > MaxPicks || expert_count < picks)
            return fail("expert batch: invalid routing geometry");
        for (int t = 0; t < tokens; ++t) {
            for (int k = 0; k < picks; ++k) {
                const int row = t * picks + k;
                const int32_t expert = ids[row];
                if (expert < 0 || expert >= expert_count)
                    return fail("expert batch: expert id outside the model");
                int u = 0;
                while (u < n_unique && experts[(size_t) u] != expert) ++u;
                if (u == n_unique) {
                    experts[(size_t) u] = expert;
                    uses[(size_t) u] = {};
                    ++n_unique;
                }
                ExpertUse<MaxTokens>& use = uses[(size_t) u];
                if (use.nt > 0 && use.tok[use.nt - 1] == t)
                    return fail("expert batch: duplicate expert in a token's picks");
                row_expert[(size_t) row] = u;
                use.tok[use.nt] = t;
                use.row[use.nt] = row;
                ++use.nt;
            }
        }
        return true;
    }
};

}  // namespace basalt::core
