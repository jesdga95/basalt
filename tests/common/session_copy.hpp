// Byte equality for a copied session's caches, drafts and continuation.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/session_check.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::test {

inline bool same_cells(const std::vector<core::ConversationKv>& a, const std::vector<core::ConversationKv>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto& x = a[i];
        const auto& y = b[i];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
            x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim ||
            x.k != y.k || x.v != y.v || x.k_scale != y.k_scale ||
            x.v_scale != y.v_scale || x.pooled != y.pooled) return false;
    }
    return true;
}

inline bool same_drafts(model::ModelSession& a, model::ModelSession& b, int32_t token, int64_t pos, std::string& err) {
    const int want = std::min(a.max_window(), b.max_window()) - 1;
    if (want <= 0) return true;
    std::vector<int32_t> ids[2] = {std::vector<int32_t>((size_t) want), std::vector<int32_t>((size_t) want)};
    std::vector<float> conf[2] = {std::vector<float>((size_t) want), std::vector<float>((size_t) want)};
    int sizes[2]{};
    model::ModelSession* sessions[2] = {&a, &b};
    for (int i = 0; i < 2; ++i) {
        auto r = sessions[i]->draft_begin(token, pos, want);
        if (r.ok()) r = sessions[i]->draft_end(ids[i].data(), conf[i].data(), want, sizes[i],
                                               [](const float*, int, int) { return true; });
        if (!r.ok()) { err = r.message; return false; }
        if (sizes[i] < 0 || sizes[i] > want) { err = "invalid draft count"; return false; }
    }
    if (sizes[0] != sizes[1] || !std::equal(ids[0].begin(), ids[0].begin() + sizes[0], ids[1].begin()) ||
        std::memcmp(conf[0].data(), conf[1].data(), (size_t) sizes[0] * sizeof(float)) != 0) {
        err = "copied drafts or confidences differ";
        return false;
    }
    return true;
}

}  // namespace basalt::test
