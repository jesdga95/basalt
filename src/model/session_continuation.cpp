#include "basalt/model/session_check.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace basalt::model {

bool same_continuation(ModelSession& a, ModelSession& b, int32_t token, int64_t pos, int rows, int64_t vocab,
                       std::string& error, bool allow_logits_only, double* max_logprob_delta, int32_t* next_token,
                       const std::function<bool(ModelSession&, int32_t, int64_t, std::string&)>& before_row,
                       std::vector<int32_t>* played) {
    if (max_logprob_delta) *max_logprob_delta = 0;
    if (&a == &b || vocab <= 0 || vocab > INT32_MAX || token < 0 || token >= vocab || pos < 0 || rows <= 0 ||
        pos > INT64_MAX - rows) {
        error = "invalid continuation comparison";
        return false;
    }
    const int top = (int) std::min<int64_t>(5, vocab);
    const auto fail = [&](const Result& r) { error = r.message; return false; };
    struct Row {
        int32_t input = -1;
        int32_t next = -1;
        bool native = false;
        double denominator = 0;
        std::vector<float> logits;
        std::array<float, kernels::kLogprobStride> probabilities{};
    };
    const auto step = [&](ModelSession& session, int32_t input, int64_t at, Row& out) -> bool {
        if (before_row && !before_row(session, input, at, error)) return false;
        out.input = input;
        DecodeRequest request;
        request.tokens = &input;
        request.n_tokens = 1;
        request.pos = at;
        request.next_token = &out.next;
        if (Result r = session.decode_window(request); !r.ok()) return fail(r);
        if (out.next < 0 || out.next >= vocab) { error = "invalid continuation pick"; return false; }
        out.logits.assign((size_t) vocab, std::numeric_limits<float>::quiet_NaN());
        if (Result r = session.copy_logits(0, out.logits.data()); !r.ok()) return fail(r);
        out.probabilities.fill(std::numeric_limits<float>::quiet_NaN());
        const Result probabilities_result = session.row_logprobs(0, 1, &out.next, top, out.probabilities.data());
        out.native = probabilities_result.ok();
        if (!out.native && !(allow_logits_only && probabilities_result.status == Status::NotImplemented))
            return fail(probabilities_result);
        ModelSession* self = &session;
        const int kept = 1;
        if (Result r = session.decode_kept(&self, &kept, 1); !r.ok()) return fail(r);
        const float high = *std::max_element(out.logits.begin(), out.logits.end());
        if (!std::isfinite(high)) { error = "nonfinite continuation logits"; return false; }
        double sum = 0;
        for (const float value : out.logits) {
            if (std::isnan(value) || value == std::numeric_limits<float>::infinity()) {
                error = "nonfinite continuation logits";
                return false;
            }
            sum += std::exp((double) value - high);
        }
        out.denominator = high + std::log(sum);
        if (out.native) {
            for (int j = 0; j < 2 + 2 * top; ++j) {
                if (j >= 2 && j % 2 == 0) {
                    int32_t id = -1;
                    std::memcpy(&id, out.probabilities.data() + j, sizeof id);
                    if (id < 0 || id >= vocab) { error = "invalid native logprob token"; return false; }
                } else if (std::isnan(out.probabilities[(size_t) j]) ||
                           out.probabilities[(size_t) j] == std::numeric_limits<float>::infinity() ||
                           (j == 1 && !std::isfinite(out.probabilities[(size_t) j]))) {
                    error = "nonfinite native logprob";
                    return false;
                }
            }
        }
        return true;
    };
    std::vector<Row> reference((size_t) rows);
    int32_t current = token;
    for (int row = 0; row < rows; ++row) {
        if (!step(a, current, pos + row, reference[(size_t) row])) return false;
        current = reference[(size_t) row].next;
    }
    Row copy;
    for (int row = 0; row < rows; ++row) {
        const Row& ref = reference[(size_t) row];
        if (!step(b, ref.input, pos + row, copy)) return false;
        double delta = 0;
        for (int64_t v = 0; v < vocab; ++v) {
            const float x = ref.logits[(size_t) v], y = copy.logits[(size_t) v];
            if (x == -std::numeric_limits<float>::infinity() && y == x) continue;
            delta = std::max(delta, std::abs(((double) x - ref.denominator) - ((double) y - copy.denominator)));
        }
        if (ref.native && copy.native) {
            for (int j = 0; j < 2 + 2 * top; ++j) {
                if (j >= 2 && j % 2 == 0) continue;
                const float x = ref.probabilities[(size_t) j], y = copy.probabilities[(size_t) j];
                if (x != y) delta = std::max(delta, std::abs((double) x - y));
            }
        }
        if (max_logprob_delta) *max_logprob_delta = std::max(*max_logprob_delta, delta);
        if (ref.next != copy.next || std::memcmp(ref.logits.data(), copy.logits.data(), (size_t) vocab * sizeof(float)) != 0 ||
            ref.native != copy.native ||
            (ref.native && std::memcmp(ref.probabilities.data(), copy.probabilities.data(), (2 + 2 * top) * sizeof(float)) != 0)) {
            error = "copied continuation tokens, logits or native log probabilities differ at " + std::to_string(pos + row);
            return false;
        }
    }
    if (played) {
        played->reserve(played->size() + (size_t) rows);
        for (const Row& ref : reference) played->push_back(ref.input);
    }
    if (next_token) *next_token = current;
    return true;
}

}  // namespace basalt::model
