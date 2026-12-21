// Select candidates for peer cache warming from the prompt's routing tail.
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace basalt::models::mistral5 {

// Replay every lookup for the tier's recency and admission counts, but avoid
// swapping in long-tail experts that are likely to be evicted before decode.
// Equal counts keep expert ID order. A layer's padding is never a choice.
inline std::vector<uint8_t> replay_candidates(const int32_t* ids, int stride, int pairs, int layers, int experts) {
    constexpr int kCandidates = 48;
    const int limit = std::min(experts, kCandidates);
    std::vector<uint8_t> hot((size_t) layers * experts);
    std::vector<int> count(experts), order(experts);
    for (int l = 0; l < layers; ++l) {
        std::fill(count.begin(), count.end(), 0);
        for (int i = 0; i < pairs; ++i) {
            const int e = ids[(size_t) l * stride + i];
            if (e >= 0 && e < experts) ++count[e];
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + limit, order.end(), [&](int a, int b) {
            return count[a] != count[b] ? count[a] > count[b] : a < b;
        });
        for (int i = 0; i < limit && count[order[i]]; ++i) hot[(size_t) l * experts + order[i]] = 1;
    }
    return hot;
}

}  // namespace basalt::models::mistral5
