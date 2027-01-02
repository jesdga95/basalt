// The native copy diagnostic over host sessions with shared head buffers and delayed commits.
#include "basalt/model/session_check.hpp"
#include "basalt/kernels/logprobs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>

namespace {
using namespace basalt;
using namespace basalt::model;

constexpr int kVocab = 16;
int failures = 0;
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

enum class Fault {
    None, Prepare, Back, Prefill, SaveState, SaveTransfer, Ineligible, CopyRefused, CopyError, RestoreState,
    RestoreTransfer, Shape, Restored, RestoredBytes, History, Decode, Logits, PartialLogits, LogitBit,
    Probabilities, MissingProbabilities, ProbabilityBit, ProbabilityId, ProbabilityNan, Kept, Cells, AdvancedCells,
    Pick, Nan, Infinity, AllNegativeInfinity, NegativeInfinity, SignedZero
};

class Session;
struct Engine {
    Fault fault = Fault::None;
    int fault_slot = 1;
    bool supported = true;
    bool lazy_shared_scratch = false;
    Session* scratch_owner = nullptr;
    int32_t scratch_token = -1;
    std::array<float, kVocab> logits{};
    Session* head = nullptr;
    int operations = 0, native_rows = 0, commits = 0, transfers = 0;
    std::vector<std::pair<int64_t, int64_t>> copies;
};

uint64_t mix(uint64_t value, uint64_t token) { return (value ^ (token + 17)) * 1099511628211ull; }

class Session final : public ModelSession {
public:
    Session(Engine& engine, int slot) : engine_(engine), slot_(slot) {}
    bool fault(Fault which) const { return engine_.fault == which && (engine_.fault_slot < 0 || engine_.fault_slot == slot_); }
    Result failed(const char* where, Status status = Status::Error) const { return {status, where}; }
    Engine& engine() { return engine_; }
    int prefills = 0, ends = 0;
    int32_t next_token = -1;
    int64_t position = 0;
    int32_t last_pick = -1;

    bool copies_cells() const override { return engine_.supported; }
    Result prepare() override {
        ++engine_.operations;
        return fault(Fault::Prepare) ? failed("prepare") : Result{};
    }
    Result kv_back(int64_t) override {
        ++engine_.operations;
        return fault(Fault::Back) ? failed("back", Status::Refused) : Result{};
    }
    Result prefill_chunk(const PrefillRequest& r) override {
        ++engine_.operations;
        ++prefills;
        if (fault(Fault::Prefill)) return failed("prefill");
        if (r.pos != 0 || r.rows_after != 0 || r.n_tokens < 1) return failed("unexpected prompt boundary");
        pending_ = false;
        lazy_pending_ = false;
        engine_.head = nullptr;
        next_token = r.tokens[r.n_tokens];   // MTP consumes the next token for the final prefill row.
        cells_.assign(r.tokens, r.tokens + r.n_tokens);
        history_ = cells_;
        position = r.n_tokens;
        state_ = 11;
        for (int32_t token : cells_) state_ = mix(state_, (uint64_t) token);
        return {};
    }
    void end_prompt() override { ++ends; }
    bool can_copy_cells_from(const ModelSession& from, int64_t pos) const override {
        const auto* source = dynamic_cast<const Session*>(&from);
        return !fault(Fault::Ineligible) && source && source != this && &source->engine_ == &engine_ &&
               pos >= 0 && pos <= source->position;
    }
    Result copy_cells_from(ModelSession& from, int64_t pos) override {
        ++engine_.operations;
        if (fault(Fault::CopyRefused)) return failed("copy refused", Status::Refused);
        if (fault(Fault::CopyError)) return failed("copy error");
        if (!can_copy_cells_from(from, pos)) return failed("copy ineligible");
        auto& source = static_cast<Session&>(from);
        engine_.copies.emplace_back(source.position, pos);
        cells_.assign(source.cells_.begin(), source.cells_.begin() + pos);
        if (fault(Fault::Cells) || (fault(Fault::AdvancedCells) && source.position > pos)) cells_[0] ^= 1;
        engine_.head = nullptr;
        return {};
    }
    Result running_state(int64_t pos, bool saving, core::RunningState& state) override {
        ++engine_.operations;
        if (fault(saving ? Fault::SaveState : Fault::RestoreState)) return failed("running state");
        if (saving && lazy_pending_) {
            if (Result r = settle_lazy(); !r.ok()) return r;
        }
        if (saving && (pos != position || pending_)) return failed("checkpoint before commit");
        state.head.resize(sizeof position + (fault(Fault::Shape) && !saving ? 1 : 0));
        if (saving) std::memcpy(state.head.data(), &position, sizeof position);
        state.regions = {{&state_, sizeof state_}};
        state.stream = this;
        engine_.head = nullptr;
        return {};
    }
    Result running_restored(int64_t pos, const uint8_t* head) override {
        if (fault(Fault::Restored)) return failed("running restored");
        std::memcpy(&position, head, sizeof position);
        if (position != pos) return failed("wrong checkpoint position");
        if (fault(Fault::RestoredBytes)) state_ ^= 1;
        pending_ = false;
        lazy_pending_ = false;
        return {};
    }
    Result set_history(const int32_t* tokens, int64_t n) override {
        if (fault(Fault::History)) return failed("history");
        if (position != n) return failed("history before running restore");
        history_.assign(tokens, tokens + n);
        return {};
    }
    Result decode_window(const DecodeRequest& r) override {
        ++engine_.operations;
        if (fault(Fault::Decode)) return failed("decode");
        if (lazy_pending_) {
            if (Result s = settle_lazy(); !s.ok()) return s;
        }
        if (r.pos != position || r.n_tokens != 1 || pending_ || (int64_t) history_.size() != position)
            return failed("decode before commit or history restore");
        if (engine_.lazy_shared_scratch) {
            engine_.scratch_owner = this;
            engine_.scratch_token = r.tokens[0];
        }
        uint64_t key = mix(state_, (uint64_t) r.tokens[0]);
        for (int64_t p = 0; p < position; ++p) key = mix(key, (uint64_t) cells_[(size_t) p]);
        for (int v = 0; v < kVocab; ++v) engine_.logits[(size_t) v] = (float) ((key >> (v % 8)) % 97 + (uint64_t) v) / 64;
        if (fault(Fault::LogitBit)) engine_.logits[0] = std::nextafter(engine_.logits[0], 4.f);
        if (fault(Fault::Nan)) engine_.logits[0] = std::numeric_limits<float>::quiet_NaN();
        if (fault(Fault::Infinity)) engine_.logits[0] = std::numeric_limits<float>::infinity();
        if (fault(Fault::AllNegativeInfinity)) engine_.logits.fill(-std::numeric_limits<float>::infinity());
        if (fault(Fault::NegativeInfinity)) engine_.logits[0] = -std::numeric_limits<float>::infinity();
        if (engine_.fault == Fault::SignedZero) engine_.logits[0] = fault(Fault::SignedZero) ? -0.f : 0.f;
        int32_t pick = (int32_t) (std::max_element(engine_.logits.begin(), engine_.logits.end()) - engine_.logits.begin());
        if (fault(Fault::Pick)) pick = (pick + 1) % kVocab;
        *r.next_token = pick;
        last_pick = pick;
        pending_token_ = r.tokens[0];
        pending_ = true;
        logits_read_ = probabilities_read_ = false;
        engine_.head = this;
        return {};
    }
    Result copy_logits(int row, float* out) override {
        if (fault(Fault::Logits)) return failed("copy logits");
        if (row != 0 || engine_.head != this || !pending_) return failed("overwritten head logits");
        const int count = fault(Fault::PartialLogits) ? kVocab - 1 : kVocab;
        std::copy_n(engine_.logits.data(), count, out);
        logits_read_ = true;
        return {};
    }
    Result row_logprobs(int row, int n, const int32_t* picks, int top, float* out) override {
        if (engine_.head != this || !pending_ || !logits_read_ || row != 0 || n != 1) return failed("overwritten head probabilities");
        probabilities_read_ = true;
        if (fault(Fault::Probabilities)) return failed("native probabilities");
        if (fault(Fault::MissingProbabilities)) return failed("no native probabilities", Status::NotImplemented);
        ++engine_.native_rows;
        out[0] = -0.25f;
        out[1] = 3.5f;
        for (int j = 0; j < top; ++j) {
            const int32_t id = (picks[0] + j) % kVocab;
            std::memcpy(out + 2 + 2 * j, &id, sizeof id);
            out[3 + 2 * j] = -0.25f - (float) j / 8;
        }
        if (fault(Fault::ProbabilityBit)) out[0] = std::nextafter(out[0], 0.f);
        if (fault(Fault::ProbabilityNan)) out[0] = std::numeric_limits<float>::quiet_NaN();
        if (fault(Fault::ProbabilityId)) { const int32_t id = kVocab; std::memcpy(out + 2, &id, sizeof id); }
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        if (fault(Fault::Kept)) return failed("kept");
        if (n != 1 || sessions[0] != this || kept[0] != 1 || !pending_ || !logits_read_ || !probabilities_read_)
            return failed("outputs not consumed before commit");
        if (engine_.lazy_shared_scratch && slot_ > 0) {
            lazy_pending_ = true;
            ++position;
            ++engine_.commits;
            pending_ = false;
            engine_.head = nullptr;
            return {};
        }
        cells_.resize((size_t) position + 1);
        cells_[(size_t) position] = pending_token_;
        history_.push_back(pending_token_);
        state_ = mix(state_, (uint64_t) pending_token_);
        ++position;
        ++engine_.commits;
        pending_ = false;
        lazy_pending_ = false;
        engine_.head = nullptr;
        return {};
    }

private:
    Result settle_lazy() {
        if (engine_.scratch_owner != this) return failed("shared scratch clobbered before lazy settle");
        const int64_t at = position - 1;
        cells_.resize((size_t) position);
        cells_[(size_t) at] = engine_.scratch_token;
        history_.push_back(engine_.scratch_token);
        state_ = mix(state_, (uint64_t) engine_.scratch_token);
        lazy_pending_ = false;
        return {};
    }
    Engine& engine_;
    int slot_;
    uint64_t state_ = 11;
    std::vector<int32_t> cells_, history_;
    bool pending_ = false, lazy_pending_ = false, logits_read_ = false, probabilities_read_ = false;
    int32_t pending_token_ = 0;
};

bool save(const core::RunningState& state, uint8_t* bytes, std::string& error) {
    auto& session = *static_cast<Session*>(state.stream);
    if (session.fault(Fault::SaveTransfer)) { error = "save transfer"; return false; }
    ++session.engine().transfers;
    bytes += state.head.size();
    for (const auto& region : state.regions) { std::memcpy(bytes, region.dev, region.bytes); bytes += region.bytes; }
    return true;
}

bool restore(const core::RunningState& state, const uint8_t* bytes, std::string& error) {
    auto& session = *static_cast<Session*>(state.stream);
    if (session.fault(Fault::RestoreTransfer)) { error = "restore transfer"; return false; }
    ++session.engine().transfers;
    bytes += state.head.size();
    for (const auto& region : state.regions) { std::memcpy(region.dev, bytes, region.bytes); bytes += region.bytes; }
    return true;
}

struct Fixture {
    Engine engine;
    std::vector<std::unique_ptr<Session>> owners;
    std::vector<ModelSession*> sessions;
    std::vector<int32_t> prompt;
    SessionCopyCheck output;
    SessionCheckTransfers transfers{save, restore};
    explicit Fixture(int count = 6) {
        for (int i = 0; i < count; ++i) {
            owners.push_back(std::make_unique<Session>(engine, i));
            sessions.push_back(owners.back().get());
        }
        for (int i = 0; i < 64; ++i) prompt.push_back((i * 7 + 3) % kVocab);
    }
    Result run() { return check_session_copy(sessions.data(), (int) sessions.size(), prompt, 4, kVocab, transfers, output); }
    void read_prompt() {
        for (const auto& session : owners) {
            PrefillRequest request;
            request.tokens = prompt.data();
            request.n_tokens = 63;
            request.rows_after = 0;
            check(session->prefill_chunk(request).ok(), "prepare continuation fixture");
            session->end_prompt();
        }
    }
};

void successful_copy() {
    Fixture f;
    const Result result = f.run();
    check(result.ok(), result.message.c_str());
    check(f.output.supported && f.output.copies == 10 && f.output.rows == 40 && f.output.max_logprob_delta == 0,
          "six sessions compare two copies per destination with exact native outputs");
    check(f.engine.native_rows == 80 && f.engine.commits == 80, "every session's native outputs precede its commit");
    check(f.engine.copies.size() == 10, "every destination actually copies cells twice");
    check(f.owners[0]->next_token == f.prompt.back() && f.owners[1]->next_token == (f.prompt[32] + 1) % kVocab,
          "source and shortened destination reads both supply the next token");
    for (size_t i = 0; i < f.engine.copies.size(); ++i)
        check(f.engine.copies[i] == std::make_pair<int64_t, int64_t>(i % 2 == 0 ? 63 : 67, 63),
              "current and source-advanced checkpoints use the same earlier extent");
    for (const auto& session : f.owners)
        check(session->prefills == 1 && session->ends == 1, "only one source read and one short dirty read per destination");
    check(f.output.summary().find("10 copies, 40 greedy/logit/native-logprob rows identical, max |d_logprob|=0: PASSED") != std::string::npos,
          "summary states exact native probability scope and measured delta");
    check(f.output.report.find("current source to slot 5") != std::string::npos &&
          f.output.report.find("advanced source to slot 5") != std::string::npos, "both source states are reported for every destination");
}

void failures_propagate() {
    for (Fault fault : {Fault::Prepare, Fault::Back, Fault::Prefill, Fault::SaveState, Fault::SaveTransfer, Fault::Ineligible,
                       Fault::CopyRefused, Fault::CopyError, Fault::RestoreState, Fault::RestoreTransfer, Fault::Shape,
                       Fault::Restored, Fault::RestoredBytes, Fault::History, Fault::Decode, Fault::Logits, Fault::PartialLogits,
                       Fault::LogitBit, Fault::Probabilities, Fault::MissingProbabilities, Fault::ProbabilityBit, Fault::ProbabilityId,
                       Fault::ProbabilityNan, Fault::Kept, Fault::Cells, Fault::AdvancedCells, Fault::Pick, Fault::Nan,
                       Fault::Infinity, Fault::AllNegativeInfinity, Fault::SignedZero}) {
        Fixture f(2);
        f.engine.fault = fault;
        if (fault == Fault::SaveState || fault == Fault::SaveTransfer) f.engine.fault_slot = 0;
        const Result result = f.run();
        check(!result.ok() && !result.message.empty(), "operation and bitwise parity failures fail the diagnostic");
        if (fault == Fault::Back || fault == Fault::CopyRefused || fault == Fault::Ineligible)
            check(result.status == Status::Refused, "resource refusals keep their result status");
        if (fault == Fault::AdvancedCells)
            check(f.output.copies == 1 && result.message.find("advanced source") != std::string::npos,
                  "corrupting only an older prefix is detected after the current copy passed");
        if (fault == Fault::Shape)
            check(result.message.find("layout differs") != std::string::npos, "checkpoint shape is checked before transfer");
        if (fault == Fault::Prefill) check(f.owners[1]->ends == 1, "failed prompt reads release their workspaces");
        if (fault == Fault::ProbabilityBit) {
            char a[32], b[32];
            std::snprintf(a, sizeof a, "%.6f", (double) -0.25f);
            std::snprintf(b, sizeof b, "%.6f", (double) std::nextafter(-0.25f, 0.f));
            check(std::strcmp(a, b) == 0 && f.output.max_logprob_delta > 0,
                  "one native probability ULP fails even though six-decimal protocol values are identical");
        }
    }
}

void validation() {
    {
        Fixture f;
        f.engine.supported = false;
        check(f.run().ok() && !f.output.supported && f.engine.operations == 0 && f.output.summary().find("not run") != std::string::npos,
              "unsupported modes are explicit and do not mutate sessions");
    }
    for (int which = 0; which < 9; ++which) {
        Fixture f(2);
        if (which == 0) f.sessions[1] = f.sessions[0];
        if (which == 1) f.sessions[1] = nullptr;
        if (which == 2) f.prompt.clear();
        if (which == 3) f.prompt.resize(1);
        if (which == 4) f.prompt[0] = -1;
        if (which == 5) f.prompt[0] = kVocab;
        if (which == 6) f.transfers.save = nullptr;
        if (which == 7) f.transfers.restore = nullptr;
        if (which == 8) f.sessions.resize(1);
        check(!f.run().ok() && f.engine.operations == 0, "invalid copy input is rejected before mutation");
    }
    Fixture f(2);
    check(!check_session_copy(nullptr, 2, f.prompt, 4, kVocab, f.transfers, f.output).ok(), "null session array is rejected");
    check(!check_session_copy(f.sessions.data(), 2, f.prompt, 0, kVocab, f.transfers, f.output).ok(), "empty continuation is rejected");
    check(!check_session_copy(f.sessions.data(), 2, f.prompt, 4, 0, f.transfers, f.output).ok(), "empty vocabulary is rejected");
    check(!check_session_copy(f.sessions.data(), 2, f.prompt, 4, (int64_t) INT32_MAX + 1, f.transfers, f.output).ok(),
          "unrepresentable vocabulary is rejected");
}

void logits_only() {
    for (int missing = 0; missing < 3; ++missing) {
        Fixture f(2);
        f.engine.fault = Fault::MissingProbabilities;
        f.engine.fault_slot = missing == 2 ? -1 : missing;
        f.read_prompt();
        std::string error;
        double delta = -1;
        const bool result = same_continuation(*f.sessions[0], *f.sessions[1], f.prompt.back(), 63, 4, kVocab, error, true, &delta);
        check(result == (missing == 2), "logits-only opt-in requires both native hooks to be absent");
        if (result) check(delta == 0, "explicit logits-only comparison measures zero full-log-softmax difference");
    }
    Fixture f(2);
    f.engine.fault = Fault::NegativeInfinity;
    f.engine.fault_slot = -1;
    check(f.run().ok(), "matching masked negative-infinity logits remain valid");
    std::string error;
    check(!same_continuation(*f.sessions[0], *f.sessions[0], 0, 0, 1, kVocab, error), "self-comparison is rejected");
    check(!same_continuation(*f.sessions[0], *f.sessions[1], 0, INT64_MAX, 1, kVocab, error), "position overflow is rejected");
}

void captured_anchor() {
    Fixture f(2);
    f.read_prompt();
    std::string error;
    int32_t next = -1;
    check(same_continuation(*f.sessions[0], *f.sessions[1], f.prompt.back(), 63, 4, kVocab, error, false, nullptr, &next),
          "continuation returns its final captured greedy token");
    check(next == f.owners[0]->last_pick && next == f.owners[1]->last_pick && next >= 0,
          "captured anchor is the last compared row's greedy token");
    float logits[kVocab];
    check(!f.sessions[0]->copy_logits(0, logits).ok() && !f.sessions[1]->copy_logits(0, logits).ok(),
          "the captured token remains usable after shared head buffers are invalidated");
    check(f.engine.native_rows == 8 && f.engine.commits == 8, "capturing the anchor adds no decode or late head read");
    Fixture bad(2);
    bad.read_prompt();
    bad.engine.fault = Fault::ProbabilityBit;
    next = -7;
    check(!same_continuation(*bad.sessions[0], *bad.sessions[1], bad.prompt.back(), 63, 1, kVocab, error, false, nullptr, &next) && next == -7,
          "a failed parity comparison publishes no next anchor");
}

void lazy_shared_scratch() {
    Fixture f;
    f.engine.lazy_shared_scratch = true;
    const Result result = f.run();
    check(result.ok(), result.message.c_str());
    check(f.output.copies == 10 && f.output.rows == 40 && f.output.max_logprob_delta == 0,
          "sequential continuation preserves lazy per-model scratch commits across slots");
    Fixture seq(2);
    seq.engine.lazy_shared_scratch = true;
    seq.read_prompt();
    std::vector<int32_t> played;
    int hooks[2]{};
    std::string error;
    int32_t next = -1;
    const auto before = [&](ModelSession& s, int32_t, int64_t, std::string&) {
        ++hooks[&s == seq.sessions[1] ? 1 : 0];
        return true;
    };
    check(same_continuation(*seq.sessions[0], *seq.sessions[1], seq.prompt.back(), 63, 4, kVocab, error, false, nullptr,
                            &next, before, &played),
          "before_row hook and played tokens run sequentially per session");
    check(hooks[0] == 4 && hooks[1] == 4 && played.size() == 4 && played.front() == seq.prompt.back() && next >= 0,
          "before_row runs once per row on each session and records all played inputs");
}
}  // namespace

int main() {
    successful_copy();
    failures_propagate();
    validation();
    logits_only();
    captured_anchor();
    lazy_shared_scratch();
    std::printf("session_copy_check_test: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
