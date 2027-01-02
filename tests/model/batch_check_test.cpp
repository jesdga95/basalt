// tests/model/batch_check_test.cpp - the batch check (model/batch_check.hpp) on a fake session, CPU only.
// sound: a window's state moves at once. late commit: a window's commit is applied only by the next window or batch, and a
// prompt read from position 0 does not apply it, so a commit left open lands in the next prompt's state (the fault of the
// settle fix). late commit after batch calls only: alone windows are sound, so the alone passes repeat; the commit of a batch
// call lands late, so the control pass (the company pass again, from a fresh start) starts with the company pass's last
// commit pending and differs from it. Only the control pass shows that mode, so the check must count it.
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_check.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
using namespace basalt::model;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// overwrite: a split pipeline's stage 1 reads the card-1 hand-off buffer when its rows are kept, so a stage 0 that runs
// beside it (the overlapped pass) has already overwritten the buffer, and the stage 1 rows differ. The staged pass, with
// no stage 0 in between, reads its own values and stays bitwise the company pass.
enum class Mode { Sound, Narrow, LateCommit, LateAfterBatch, Overwrite, FourthRow };

constexpr int kVocab = 32;
constexpr int kCap = 4;
constexpr uint64_t kSeed = 1469598103934665603ull;

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h * 1099511628211ull;
}

class Fake;

struct Engine {
    Mode mode = Mode::Sound;
    int cap = kCap;
    bool last_batch = false;                 // the last window call was decode_batch (not decode_window)
    std::vector<std::pair<Fake*, uint64_t>> pending;   // commits not yet applied: session and its window's digest
    uint64_t card1[kCap] = {};               // the card-1 hand-off buffer of a split pipeline, shared by the calls
};

class Fake : public ModelSession {
public:
    Fake(Engine& e, int id) : e_(e), id_(id) {}

    int batch_rows() const override { return e_.cap; }
    int max_window() const override {
        if (e_.mode == Mode::FourthRow) return 4;
        return e_.mode == Mode::Narrow && id_ < 2 ? id_ + 1 : 3;
    }
    bool split_pipeline_capable() const override { return true; }
    bool split_pipeline_overlap_check() const override { return true; }

    // stage 0 settles the state and hands its value to card 1; stage 1 computes the rows from the value it was given
    Result decode_batch_stage0(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        (void) reqs;
        apply_pending();
        e_.last_batch = true;
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            f->staged_ = f->h_;
            e_.card1[i] = f->h_;   // the hand-off value: the state the company pass computes from
        }
        return {};
    }

    Result decode_batch_stage1(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            f->s1_index_ = i;
            f->s1_req_ = &reqs[i];
            if (e_.mode != Mode::Overwrite) {   // the rows now; in the overwrite mode at the kept step
                f->compute_from(f->staged_, reqs[i]);
                f->s1_req_ = nullptr;
            }
        }
        return {};
    }

    Result prefill_chunk(const PrefillRequest& r) override {
        if (r.pos == 0) h_ = kSeed;   // a read from position 0 zeroes the state; it does not apply pending commits
        for (int i = 0; i < r.n_tokens; ++i) h_ = mix(h_, (uint64_t) r.tokens[i]);
        return {};
    }

    Result decode_window(const DecodeRequest& r) override {
        if (r.n_tokens > max_window()) return {Status::Error, "window exceeds the session's limit"};
        apply_pending();
        e_.last_batch = false;
        compute(r);
        return {};
    }

    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        apply_pending();
        e_.last_batch = true;
        for (int i = 0; i < n; ++i) static_cast<Fake*>(sessions[i])->compute(reqs[i]);
        // A bad fourth pick in the trailing segment only when the second session leads.
        if (e_.mode == Mode::FourthRow && id_ == 1 && n == 2 && reqs[0].n_tokens == 4 && reqs[1].n_tokens == 4)
            reqs[1].row_tokens[3] ^= 1;
        return {};
    }

    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        (void) kept;
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
            if (f->s1_req_) {   // overwrite mode: the rows of a stage 1 are computed from the hand-off buffer as it is now
                f->compute_from(e_.card1[f->s1_index_], *f->s1_req_);
                f->s1_req_ = nullptr;
            }
            const bool late = e_.mode == Mode::LateCommit || (e_.mode == Mode::LateAfterBatch && e_.last_batch);
            if (late)
                e_.pending.emplace_back(f, f->digest_);
            else
                f->h_ = mix(f->h_, f->digest_);
        }
        return {};
    }

private:
    void apply_pending() {
        for (auto& p : e_.pending) p.first->h_ = mix(p.first->h_, p.second);
        e_.pending.clear();
    }

    // the window's rows: each row's logits and pick follow the state, the row's token and its position
    void compute(const DecodeRequest& r) { compute_from(h_, r); }

    void compute_from(uint64_t base, const DecodeRequest& r) {
        uint64_t rs = base;
        uint64_t d = kSeed;
        for (int j = 0; j < r.n_tokens; ++j) {
            rs = mix(rs, (uint64_t) r.tokens[j] * 131 + (uint64_t) (r.pos + j));
            int best = 0;
            float best_v = -1.0f;
            for (int v = 0; v < kVocab; ++v) {
                const float val = (float) (mix(rs, (uint64_t) v) % 100003) / 100003.0f;
                if (r.logits) r.logits[(size_t) j * kVocab + (size_t) v] = val;
                if (val > best_v) {
                    best_v = val;
                    best = v;
                }
            }
            if (r.row_tokens) r.row_tokens[j] = best;
            d = mix(d, (uint64_t) best);
        }
        digest_ = d;
    }

    Engine& e_;
    int id_;
    uint64_t h_ = kSeed;
    uint64_t digest_ = kSeed;
    uint64_t staged_ = 0;                       // stage 0's value for this session's window
    const DecodeRequest* s1_req_ = nullptr;     // a stage 1 whose rows are not computed yet
    int s1_index_ = 0;                          // its position in the call
};

std::vector<int32_t> make_prompt() {
    std::vector<int32_t> p(64);
    for (size_t i = 0; i < p.size(); ++i) p[i] = (int32_t) ((i * 13 + 5) % kVocab);
    return p;
}

Result run(Mode mode, BatchCheck& out) {
    Engine e;
    e.mode = mode;
    std::vector<Fake> sessions;
    sessions.reserve(4);
    for (int i = 0; i < 4; ++i) sessions.emplace_back(e, i);
    ModelSession* ss[4] = {&sessions[0], &sessions[1], &sessions[2], &sessions[3]};
    const std::vector<int32_t> prompt = make_prompt();
    return check_batch(ss, 4, prompt, 3, kVocab, out);
}

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }
}  // namespace

int main() {
    for (int cap : {1, 7, 8}) {
        Engine e;
        e.cap = cap;
        e.mode = Mode::FourthRow;
        Fake a(e, 0), b(e, 1);
        ModelSession* ss[] = {&a, &b};
        BatchCheck out;
        const Result r = check_batch(ss, 2, make_prompt(), 3, kVocab, out);
        if (cap == 1)
            check(!r.ok(), "no shared windows cannot establish parity");
        else if (cap == 7)
            check(r.ok() && out.compared > 0 && !out.failed(), "a pair respects its shared row limit");
        else
            check(r.ok() && out.differ == 1 && out.unstable == 0 && out.control_differ == 0 && out.failed(),
                  "a fourth-row mismatch with the leader reversed fails the batch check");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Sound, out);
        check(r.ok(), "sound: the check runs");
        check(out.compared > 0, "sound: windows were compared");
        check(out.differ == 0 && out.unstable == 0 && out.control_differ == 0, "sound: no difference in any pass");
        check(!out.failed(), "sound: the check passes");
        check(contains(out.report, "control pass (company again): "), "sound: the report has the control pass line");
        check(contains(out.summary(), "0 differ in the control pass: PASSED"), "sound: the summary names the control count, PASSED");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Sound, out);
        check(r.ok(), "staged: the check runs");
        check(contains(out.report, "staged pass (stage 0 then stage 1 per call): "), "staged: the staged pass runs");
        check(out.staged_differ == 0, "staged: stage 0 then stage 1 equals decode_batch (0 differ)");
        check(contains(out.report, "overlapped pass (stage 0 beside"), "staged: the overlapped pass runs");
        check(out.overlap_differ == 0, "staged: the overlapped pass is bitwise the alone run");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Narrow, out);
        check(r.ok() && !out.failed(), "narrow: every window fits its own session");
        check(contains(out.report, " 0:1x1") && contains(out.report, " 1:1x2") && contains(out.report, " 2:0x3"),
              "narrow: the one-row slot leaves the two- and three-row slots at their own widths");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::Overwrite, out);
        check(r.ok(), "overwritten hand-off: the check runs");
        check(out.differ == 0 && out.control_differ == 0 && out.staged_differ == 0,
              "overwritten hand-off: the alone, control and staged passes agree");
        check(out.overlap_differ > 0, "overwritten hand-off: the overlapped pass differs");
        const std::string needle = ", " + std::to_string(out.overlap_differ) + " differ in the overlapped pass, ";
        check(out.summary().find(needle) != std::string::npos, "overwritten hand-off: the summary names the overlapped count");
        check(out.failed(), "overwritten hand-off: the check fails");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::LateCommit, out);
        check(r.ok(), "late commit: the check runs");
        check(out.failed(), "late commit: the check fails");
        check(out.unstable > 0, "late commit: a session does not repeat itself alone");
        check(out.control_differ > 0, "late commit: the control pass differs");
        check(contains(out.summary(), "differ in the control pass: FAILED"), "late commit: the summary names the control count, FAILED");
    }
    {
        BatchCheck out;
        const Result r = run(Mode::LateAfterBatch, out);
        check(r.ok(), "late commit after batch calls: the check runs");
        check(out.unstable == 0, "late commit after batch calls: alone windows repeat");
        check(out.differ == 0, "late commit after batch calls: the first company pass matches the alone windows");
        check(out.control_differ > 0, "late commit after batch calls: only the control pass shows it");
        check(out.failed(), "late commit after batch calls: the check fails through the control count");
        check(contains(out.summary(), "differ in the control pass: FAILED"), "late commit after batch calls: the summary names the control count");
    }
    {
        check(pick_failure_message("mistral5", nullptr, "out of device memory for the sampling history") ==
                  "mistral5: the pick failed: out of device memory for the sampling history",
              "pick_failure_message preserves draw() error");
        check(pick_failure_message("mistral5", "host sync", "", "an illegal memory access was encountered") ==
                  "mistral5: the pick failed (host sync): an illegal memory access was encountered",
              "pick_failure_message formats host_sync CUDA error with context");
        check(pick_failure_message("mistral5", "compact redraw", "pick copy: invalid argument", "ignored") ==
                  "mistral5: the pick failed (compact redraw): pick copy: invalid argument",
              "pick_failure_message prefers draw() error over fallback detail");
        check(pick_failure_message("gemma4", nullptr, "", nullptr) == "gemma4: the pick failed",
              "pick_failure_message stays clean without detail");
        check(pick_failure_message("mistral5", "tp2", "", "TP timeout") == "mistral5: the pick failed (tp2): TP timeout",
              "pick_failure_message formats TP timeout context");
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
