#pragma once

#include "basalt/core/token_mixture.hpp"
#include <cmath>
#include <cstdio>
#include <vector>

namespace basalt::program::serve {

inline constexpr int32_t kMixtureMagic = 0x32455653;  // SVE2

// The sparse records follow all picture records. Each refers to a text token in the final, expanded prompt.
inline bool read_mixture(std::FILE* file, const int32_t (&hdr)[5], const std::vector<int64_t>& ids,
                         int64_t vocab, int64_t image_pad, int64_t video_pad, std::vector<core::TokenMixture>& rows) {
    core::TokenMixture row{};
    row.pos = hdr[1];
    row.count = hdr[3];
    if (hdr[0] != kMixtureMagic || hdr[4] != 0 || row.pos < 0 || (size_t) row.pos + 1 >= ids.size() ||
        (!rows.empty() && rows.back().pos >= row.pos) || ids[(size_t) row.pos] != hdr[2] ||
        row.count < 1 || (size_t) row.count > row.terms.size()) return false;
    static_assert(sizeof(core::TokenMixture::Term) == 8);
    if (std::fread(row.terms.data(), sizeof(row.terms[0]), (size_t) row.count, file) != (size_t) row.count) return false;
    int primary = -1;
    double sum = 0;
    for (int i = 0; i < row.count; ++i) {
        const auto [id, weight] = row.terms[i];
        if (id < 0 || id >= vocab || id == image_pad || id == video_pad ||
            !std::isfinite(weight) || weight <= 0 || weight > 1) return false;
        for (int j = 0; j < i; ++j) if (row.terms[j].id == id) return false;
        if (id == hdr[2]) primary = i;
        sum += weight;
    }
    if (primary < 0 || std::abs(sum - 1) > 1e-4) return false;
    std::swap(row.terms[0], row.terms[primary]);
    for (int j = 0; j < row.count; ++j) row.terms[j].weight = (float) (row.terms[j].weight / sum);
    rows.push_back(row);
    return true;
}

// Live, parked and disk prefixes all compare the same position-ordered keys below their checkpoint.
template<class Key, class Hash>
void add_mixture_keys(std::vector<Key>& keys, core::TokenMixtures rows, Hash hash) {
    if (rows.empty()) return;
    const size_t images = keys.size();
    keys.reserve(images + rows.size());
    for (const auto& row : rows) {
        const int32_t header[] = {kMixtureMagic, row.pos, row.count};
        const auto h = hash(header, sizeof header, 1469598103934665603ull);
        keys.push_back({row.pos, hash(row.terms.data(), (size_t) row.count * sizeof(row.terms[0]), h)});
    }
    std::inplace_merge(keys.begin(), keys.begin() + images, keys.end(),
                       [](const Key& a, const Key& b) { return a.start < b.start; });
}

}  // namespace basalt::program::serve
