#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace basalt::core {

// Sparse alternatives for one prompt token. The first is the token already gathered and used for PLE.
struct TokenMixture {
    struct Term { int32_t id; float weight; };
    int32_t pos, count;
    std::array<Term, 8> terms;
};
using TokenMixtures = std::span<const TokenMixture>;

inline TokenMixtures mixtures_in(TokenMixtures rows, int64_t first, int64_t end) {
    if (rows.empty() || first >= end) return {};
    const auto before = [](const TokenMixture& r, int64_t p) { return r.pos < p; };
    const auto a = std::lower_bound(rows.begin(), rows.end(), first, before);
    return {a, std::lower_bound(a, rows.end(), end, before)};
}

// The output of the broadcast is scratch until it starts. Keep all operations on the gather stream.
template<class Gather, class Scale, class Add>
bool mix_token_rows(TokenMixtures rows, int64_t first, int64_t width, float* embeddings, float* scratch,
                    Gather gather, Scale scale, Add add) {
    for (const auto& row : rows) {
        float* dst = embeddings + (row.pos - first) * width;
        scale(dst, row.terms[0].weight);
        for (int j = 1; j < row.count; ++j) {
            if (!gather(row.terms[j].id, scratch)) return false;
            scale(scratch, row.terms[j].weight);
            add(dst, scratch);
        }
    }
    return true;
}

}  // namespace basalt::core
