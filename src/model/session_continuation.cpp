#include "basalt/model/session_check.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace basalt::model {

bool same_continuation(ModelSession& a, ModelSession& b, int32_t token, int64_t pos, int rows, int64_t vocab,
                       std::string& error, bool allow_logits_only, double* max_logprob_delta, int32_t* next_token) {
    if (max_logprob_delta) *max_logprob_delta = 0;
    if (&a == &b || vocab <= 0 || vocab > INT32_MAX || token < 0 || token >= vocab || pos < 0 || rows <= 0 ||
        pos > INT64_MAX - rows) {
        error = "invalid continuation comparison";
        return false;
    }
    std::vector<float> logits[2] = {std::vector<float>((size_t) vocab), std::vector<float>((size_t) vocab)};
    const int top = (int) std::min<int64_t>(5, vocab);
    float probabilities[2][kernels::kLogprobStride]{};
    ModelSession* sessions[2] = {&a, &b};
    const auto fail = [&](const Result& r) { error = r.message; return false; };
    for (int row = 0; row < rows; ++row) {
        int32_t next[2] = {-1, -1};
        bool native[2]{};
        double denominator[2]{};
        for (int i = 0; i < 2; ++i) {
            DecodeRequest request;
            request.tokens = &token;
            request.n_tokens = 1;
            request.pos = pos + row;
            request.next_token = &next[i];
            if (Result r = sessions[i]->decode_window(request); !r.ok()) return fail(r);
            if (next[i] < 0 || next[i] >= vocab) { error = "invalid continuation pick"; return false; }
            std::fill(logits[i].begin(), logits[i].end(), std::numeric_limits<float>::quiet_NaN());
            if (Result r = sessions[i]->copy_logits(0, logits[i].data()); !r.ok()) return fail(r);
            std::fill_n(probabilities[i], kernels::kLogprobStride, std::numeric_limits<float>::quiet_NaN());
            const Result probabilities_result = sessions[i]->row_logprobs(0, 1, &next[i], top, probabilities[i]);
            native[i] = probabilities_result.ok();
            if (!native[i] && !(allow_logits_only && probabilities_result.status == Status::NotImplemented))
                return fail(probabilities_result);
            const int kept = 1;
            if (Result r = sessions[i]->decode_kept(sessions + i, &kept, 1); !r.ok()) return fail(r);
            const float high = *std::max_element(logits[i].begin(), logits[i].end());
            if (!std::isfinite(high)) { error = "nonfinite continuation logits"; return false; }
            double sum = 0;
            for (const float value : logits[i]) {
                if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
                    error = "nonfinite continuation logits";
                    return false;
                }
                sum += std::exp((double) value - high);
            }
            denominator[i] = high + std::log(sum);
            if (native[i]) {
                for (int j = 0; j < 2 + 2 * top; ++j) {
                    if (j >= 2 && j % 2 == 0) {
                        int32_t id = -1;
                        std::memcpy(&id, probabilities[i] + j, sizeof id);
                        if (id < 0 || id >= vocab) { error = "invalid native logprob token"; return false; }
                    } else if (std::isnan(probabilities[i][j]) || probabilities[i][j] == std::numeric_limits<float>::infinity() ||
                               (j == 1 && !std::isfinite(probabilities[i][j]))) {
                        error = "nonfinite native logprob";
                        return false;
                    }
                }
            }
        }
        double delta = 0;
        for (int64_t v = 0; v < vocab; ++v) {
            const float x = logits[0][(size_t) v], y = logits[1][(size_t) v];
            if (x == -std::numeric_limits<float>::infinity() && y == x) continue;
            delta = std::max(delta, std::abs(((double) x - denominator[0]) - ((double) y - denominator[1])));
        }
        if (native[0] && native[1]) {
            for (int j = 0; j < 2 + 2 * top; ++j) {
                if (j >= 2 && j % 2 == 0) continue;
                const float x = probabilities[0][j], y = probabilities[1][j];
                if (x != y) delta = std::max(delta, std::abs((double) x - y));
            }
        }
        if (max_logprob_delta) *max_logprob_delta = std::max(*max_logprob_delta, delta);
        if (next[0] != next[1] || std::memcmp(logits[0].data(), logits[1].data(), (size_t) vocab * sizeof(float)) != 0 ||
            native[0] != native[1] || (native[0] && std::memcmp(probabilities[0], probabilities[1], (2 + 2 * top) * sizeof(float)) != 0)) {
            error = "copied continuation tokens, logits or native log probabilities differ at " + std::to_string(pos + row);
            return false;
        }
        token = next[0];
    }
    if (next_token) *next_token = token;
    return true;
}

}  // namespace basalt::model
