// Byte equality for a copied session's caches, drafts and continuation.
#pragma once

#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/model/adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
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

inline bool same_decode(model::ModelSession& a, model::ModelSession& b, int32_t token, int64_t pos,
                        int rows, int64_t vocab, std::string& err, bool allow_logits_only = false,
                        double* max_logprob_delta = nullptr) {
    if (vocab <= 0) { err = "no vocabulary for continuation comparison"; return false; }
    if (max_logprob_delta) *max_logprob_delta = 0;
    std::vector<float> logits[2] = {std::vector<float>((size_t) vocab), std::vector<float>((size_t) vocab)};
    constexpr int top = 5;
    float probabilities[2][kernels::kLogprobStride]{};
    model::ModelSession* sessions[2] = {&a, &b};
    for (int row = 0; row < rows; ++row) {
        int32_t next[2]{};
        bool native[2]{};
        double denominator[2]{};
        for (int i = 0; i < 2; ++i) {
            model::DecodeRequest r;
            r.tokens = &token;
            r.n_tokens = 1;
            r.pos = pos + row;
            r.next_token = &next[i];
            r.logits = logits[i].data();
            auto result = sessions[i]->decode_window(r);
            if (!result.ok()) { err = result.message; return false; }
            result = sessions[i]->row_logprobs(0, 1, &next[i], top, probabilities[i]);
            native[i] = result.ok();
            if (!result.ok() && !(allow_logits_only && result.status == model::Status::NotImplemented)) {
                err = result.message;
                return false;
            }
            const int kept = 1;
            result = sessions[i]->decode_kept(sessions + i, &kept, 1);
            if (!result.ok()) { err = result.message; return false; }
            const float high = *std::max_element(logits[i].begin(), logits[i].end());
            if (!std::isfinite(high)) { err = "nonfinite continuation logits"; return false; }
            double sum = 0;
            for (const float value : logits[i]) {
                if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
                    err = "nonfinite continuation logits";
                    return false;
                }
                sum += std::exp((double) value - high);
            }
            denominator[i] = high + std::log(sum);
        }
        double delta = 0;
        for (int64_t v = 0; v < vocab; ++v) {
            const float x = logits[0][(size_t) v], y = logits[1][(size_t) v];
            if (x == -std::numeric_limits<float>::infinity() && y == x) continue;
            delta = std::max(delta, std::abs(((double) x - denominator[0]) - ((double) y - denominator[1])));
        }
        if (max_logprob_delta) *max_logprob_delta = std::max(*max_logprob_delta, delta);
        if (next[0] != next[1] || std::memcmp(logits[0].data(), logits[1].data(), (size_t) vocab * sizeof(float)) != 0 ||
            native[0] != native[1] || (native[0] && std::memcmp(probabilities[0], probabilities[1], (2 + 2 * top) * sizeof(float)) != 0)) {
            err = "copied continuation tokens, logits or log probabilities differ at " + std::to_string(pos + row);
            return false;
        }
        token = next[0];
    }
    return true;
}

}  // namespace basalt::test
