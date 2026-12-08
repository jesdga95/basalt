// tests/model/batch_check_test.cpp - the batch check (model/batch_check.hpp) on a fake session, three modes, CPU only.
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

enum class Mode { Sound, LateCommit, LateAfterBatch };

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
    bool last_batch = false;                 // the last window call was decode_batch (not decode_window)
    std::vector<std::pair<Fake*, uint64_t>> pending;   // commits not yet applied: session and its window's digest
};

class Fake : public ModelSession {
public:
    explicit Fake(Engine& e) : e_(e) {}

    int batch_rows() const override { return kCap; }

    Result prefill_chunk(const PrefillRequest& r) override {
        if (r.pos == 0) h_ = kSeed;   // a read from position 0 zeroes the state; it does not apply pending commits
        for (int i = 0; i < r.n_tokens; ++i) h_ = mix(h_, (uint64_t) r.tokens[i]);
        return {};
    }

    Result decode_window(const DecodeRequest& r) override {
        apply_pending();
        e_.last_batch = false;
        compute(r);
        return {};
    }

    Result decode_batch(ModelSession* const* sessions, const DecodeRequest* reqs, int n) override {
        apply_pending();
        e_.last_batch = true;
        for (int i = 0; i < n; ++i) static_cast<Fake*>(sessions[i])->compute(reqs[i]);
        return {};
    }

    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        (void) kept;
        for (int i = 0; i < n; ++i) {
            Fake* f = static_cast<Fake*>(sessions[i]);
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
    void compute(const DecodeRequest& r) {
        uint64_t rs = h_;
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
    uint64_t h_ = kSeed;
    uint64_t digest_ = kSeed;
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
    for (int i = 0; i < 4; ++i) sessions.emplace_back(e);
    ModelSession* ss[4] = {&sessions[0], &sessions[1], &sessions[2], &sessions[3]};
    const std::vector<int32_t> prompt = make_prompt();
    return check_batch(ss, 4, prompt, 3, kVocab, out);
}

bool contains(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }
}  // namespace

int main() {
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
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}
