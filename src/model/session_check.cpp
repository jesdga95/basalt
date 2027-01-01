#include "basalt/model/session_check.hpp"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

namespace basalt::model {
namespace {

struct Checkpoint {
    std::vector<uint8_t> bytes;
    std::vector<size_t> shape;
};

std::vector<size_t> shape(const core::RunningState& state) {
    std::vector<size_t> out{state.head.size()};
    const auto add = [&](const std::vector<core::DeviceRegion>& regions) {
        out.push_back(regions.size());
        for (const auto& region : regions) out.push_back(region.bytes);
    };
    add(state.regions);
    add(state.peer_regions);
    out.push_back(state.further.size());
    for (const auto& card : state.further) add(card.regions);
    return out;
}

Result save(ModelSession& session, int64_t pos, const SessionCheckTransfers& transfers, Checkpoint& checkpoint) {
    core::RunningState state;
    if (Result r = session.running_state(pos, true, state); !r.ok()) return r;
    checkpoint.shape = shape(state);
    checkpoint.bytes.resize(state.bytes());
    if (!state.head.empty()) std::memcpy(checkpoint.bytes.data(), state.head.data(), state.head.size());
    uint8_t empty = 0;
    std::string error;
    if (!transfers.save(state, checkpoint.bytes.empty() ? &empty : checkpoint.bytes.data(), error))
        return {Status::Error, "saving running checkpoint: " + error};
    return {};
}

Result restore(ModelSession& session, const std::vector<int32_t>& prompt, const SessionCheckTransfers& transfers,
               const Checkpoint& checkpoint) {
    const int64_t pos = (int64_t) prompt.size() - 1;
    core::RunningState state;
    if (Result r = session.running_restore_begin(pos); !r.ok()) return r;
    if (Result r = session.running_state(pos, false, state); !r.ok()) return r;
    if (shape(state) != checkpoint.shape || state.bytes() != checkpoint.bytes.size())
        return {Status::Error, "copied checkpoint layout differs"};
    const uint8_t empty = 0;
    const uint8_t* bytes = checkpoint.bytes.empty() ? &empty : checkpoint.bytes.data();
    std::string error;
    if (!transfers.restore(state, bytes, error)) return {Status::Error, "restoring running checkpoint: " + error};
    if (Result r = session.running_restored(pos, bytes); !r.ok()) return r;
    return session.set_history(prompt.data(), pos);
}

Result read(ModelSession& session, const std::vector<int32_t>& tokens) {
    PrefillRequest request;
    request.tokens = tokens.data();
    // The last prefill row needs the following token for MTP.
    request.n_tokens = request.total_tokens = (int) tokens.size() - 1;
    request.rows_after = 0;
    const Result result = session.prefill_chunk(request);
    session.end_prompt();
    return result;
}

}  // namespace

std::string SessionCopyCheck::summary() const {
    if (!supported) return "session copy check: not run (this mode cannot copy positional cells)\n";
    std::ostringstream text;
    text << "session copy check: " << copies << " copies, " << rows
         << " greedy/logit/native-logprob rows identical, max |d_logprob|=" << std::setprecision(17) << max_logprob_delta
         << ": PASSED\n";
    return text.str();
}

Result check_session_copy(ModelSession* const* sessions, int n, const std::vector<int32_t>& prompt, int steps,
                          int64_t vocab, const SessionCheckTransfers& transfers, SessionCopyCheck& out) {
    out = {};
    if (!sessions || n < 2 || prompt.size() < 2 || prompt.size() > INT32_MAX || steps <= 0 || vocab <= 0 || vocab > INT32_MAX)
        return {Status::Error, "invalid session copy check"};
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]) return {Status::Error, "missing session in copy check"};
        for (int j = 0; j < i; ++j)
            if (sessions[i] == sessions[j]) return {Status::Error, "duplicate session in copy check"};
    }
    for (const int32_t token : prompt)
        if (token < 0 || token >= vocab) return {Status::Error, "invalid prompt token in copy check"};
    if (!sessions[0]->copies_cells()) return {};
    out.supported = true;
    if (!transfers.save || !transfers.restore) return {Status::Error, "missing running-state transfers in copy check"};
    const int64_t pos = (int64_t) prompt.size() - 1;
    for (int i = 0; i < n; ++i) {
        if (!sessions[i]->copies_cells()) return {Status::Error, "inconsistent positional copy support"};
        if (Result r = sessions[i]->kv_back(pos + steps); !r.ok()) return r;
        if (Result r = sessions[i]->prepare(); !r.ok()) return r;
    }
    ModelSession& source = *sessions[0];
    if (Result r = read(source, prompt); !r.ok()) return r;
    if (Result r = source.set_history(prompt.data(), pos); !r.ok()) return r;
    Checkpoint checkpoint;
    if (Result r = save(source, pos, transfers, checkpoint); !r.ok()) return r;
    std::vector<int32_t> other(prompt.begin(), prompt.begin() + (ptrdiff_t) std::min<int64_t>(pos, 32) + 1);
    for (int32_t& token : other) token = (int32_t) (((int64_t) token + 1) % vocab);
    for (int i = 1; i < n; ++i) {
        ModelSession& destination = *sessions[i];
        if (Result r = read(destination, other); !r.ok()) return r;
        if (Result r = restore(source, prompt, transfers, checkpoint); !r.ok()) return r;
        for (const bool advanced : {false, true}) {
            const std::string where = "session copy " + std::string(advanced ? "advanced" : "current") +
                                      " source to slot " + std::to_string(i);
            const auto explain = [&](Result result) { result.message = where + ": " + result.message; return result; };
            if (!destination.can_copy_cells_from(source, pos))
                return {Status::Refused, where + ": checkpoint cells are not copyable"};
            if (Result r = destination.copy_cells_from(source, pos); !r.ok()) return explain(r);
            if (Result r = restore(destination, prompt, transfers, checkpoint); !r.ok()) return explain(r);
            Checkpoint restored;
            if (Result r = save(destination, pos, transfers, restored); !r.ok()) return explain(r);
            if (restored.shape != checkpoint.shape || restored.bytes != checkpoint.bytes)
                return {Status::Error, where + ": copied running checkpoint differs"};
            if (Result r = restore(source, prompt, transfers, checkpoint); !r.ok()) return explain(r);
            double delta = 0;
            std::string error;
            const bool same = same_continuation(source, destination, prompt.back(), pos, steps, vocab, error, false, &delta);
            out.max_logprob_delta = std::max(out.max_logprob_delta, delta);
            if (!same) return {Status::Error, where + ": " + error};
            ++out.copies;
            out.rows += steps;
            out.report += where + ": " + std::to_string(steps) + " rows identical\n";
        }
    }
    return {};
}

}  // namespace basalt::model
