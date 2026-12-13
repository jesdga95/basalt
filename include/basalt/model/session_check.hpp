// Native continuation and positional-copy checks through the session interface.
#pragma once

#include "basalt/model/adapter.hpp"

#include <functional>

namespace basalt::model {

/// Read each row's native outputs before another session can overwrite shared head buffers, running all rows on `a`
/// before `b` so adapters with lazy per-model scratch commits do not overwrite the other session's pending row. A
/// caller allowing a missing native logprob hook still requires exact logits and compares the full vocabulary's double
/// log-softmax. On success, `next_token` receives the captured greedy token after the last compared row and `played`
/// appends the `rows` input tokens decoded by both sessions.
bool same_continuation(ModelSession& a, ModelSession& b, int32_t token, int64_t pos, int rows, int64_t vocab,
                       std::string& error, bool allow_logits_only = false, double* max_logprob_delta = nullptr,
                       int32_t* next_token = nullptr,
                       const std::function<bool(ModelSession&, int32_t, int64_t, std::string&)>& before_row = {},
                       std::vector<int32_t>* played = nullptr);

/// The existing running-state transfers; host tests provide synchronous transfers of their own state regions.
struct SessionCheckTransfers {
    bool (*save)(const core::RunningState&, uint8_t*, std::string&) = nullptr;
    bool (*restore)(const core::RunningState&, const uint8_t*, std::string&) = nullptr;
};

struct SessionCopyCheck {
    bool supported = false;
    int copies = 0;
    int64_t rows = 0;
    double max_logprob_delta = 0;
    std::string report;
    std::string summary() const;
};

/// One source reads the prompt. Each other session copies its current checkpoint, then copies it again after the
/// source has decoded beyond it. Both copies must restore the checkpoint exactly and continue with identical native
/// greedy picks, full logits and logprobs. An unsupported mode is reported explicitly without changing its sessions.
Result check_session_copy(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                          int64_t vocab, const SessionCheckTransfers& transfers, SessionCopyCheck& out);

}  // namespace basalt::model
