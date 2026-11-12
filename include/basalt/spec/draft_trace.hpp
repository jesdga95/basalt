// include/basalt/spec/draft_trace.hpp - a replayable record of what the drafters offered and what the verify pass took.
//
// Why this exists. Tuning a drafting policy means asking "what would a DIFFERENT policy have done?" — a wider
// lookup window, an agreement gate at depth 3, a different threshold. Answering that on the GPU costs a full
// engine run per variant, and on a machine whose RAM holds one engine at a time that is the expensive way to
// ask a question twice.
//
// It is also unnecessary. Exact (greedy, verified) drafting does not depend on the drafts: the verify pass
// commits the longest prefix of the proposed window that matches what the model itself would have produced, so
// the committed tokens and the model's own next tokens are the same whatever was proposed. Therefore a record of
//   * the prompt,
//   * per round: the position, the tokens the round committed, and the drafts that were on the table,
// pins down everything a drafter could have acted on, and any policy can be replayed against it offline.
//
// PRECONDITIONS, because the claim is only true under them:
//   1. greedy decoding (temperature 0) — under sampling the accepted token depends on the window, so a trace
//      records one sample out of many and replay is not exact;
//   2. the recorded round must be a round the engine actually verified: a draft never verified is not evidence
//      about that draft, so a replay that widens a window past what was recorded can only be *predicted*, not
//      replayed exactly — the simulator must say which of the two it is doing;
//   3. grammar/constrained decoding, logit_bias and tool-call masking make the model's pick depend on the
//      mask rather than only the prefix, so trace runs should leave them off;
//   4. the trace is per request; a batch window's rows belong to different streams and are not recorded here.
//
// Off unless --draft-trace FILE is given; nothing is opened, and nothing is written, otherwise.
//
// Line grammar (one round per line, `|` splits committed from proposed):
//   Q <stream> <n> t1 .. tn                     the request's prompt tokens.  <stream> is a per-thread request
//                                               counter, not an object address: those get reused, and two
//                                               requests sharing an id would silently merge in replay.
//   R <stream> <pos0> <T> <keep> <a> g0 .. g(keep-1) | d1 .. d(nd)
//       pos0  the position of g0 in the sequence
//       T     the window's width, so a replay can price the round (cost grows with T)
//       keep  rows the round committed (g0.. are them)
//       a     drafts the verify pass accepted
//       d1..  the drafts the drafter had queued for the NEXT round, in order, as the engine saw them
#include "basalt/core/diag.hpp"

#include <cstdio>
#include <cstdint>

namespace basalt::spec {

class DraftTrace {
public:
    /// The single sink, opened once from --draft-trace. Null when the flag is off, which is the whole cost.
    static FILE* file() {
        static FILE* f = [] {
            const std::string& p = basalt::core::diagnostics().draft_trace;
            if (p.empty()) return static_cast<FILE*>(nullptr);
            FILE* h = std::fopen(p.c_str(), "a");
            if (h) std::setvbuf(h, nullptr, _IOLBF, 0);
            return h;
        }();
        return f;
    }

    static bool on() { return file() != nullptr; }

    /// The request's id. NOT the request object's address: those come off a stack and get reused, so two
    /// different requests would merge into one trace. A decode loop stays on one thread, so a per-thread
    /// counter that advances on every prompt separates concurrent requests and sequential ones alike.
    struct Ids {
        unsigned counter = 0;   // requests this thread has traced
        unsigned mine = 0;      // the one it is tracing now
    };
    static Ids& ids() {
        static thread_local Ids t;
        return t;
    }
    static unsigned id() { return ids().mine; }

    template <class Int>
    static void prompt(const void* /*request*/, const Int* toks, size_t n) {
        FILE* f = file();
        if (!f) return;
        Ids& t = ids();
        t.mine = ++t.counter;
        std::fprintf(f, "Q %u %zu", t.mine, n);
        for (size_t i = 0; i < n; ++i) std::fprintf(f, " %d", (int) toks[i]);
        std::fputc('\n', f);
    }

    static void round(const void* /*request*/, int64_t pos0, int T, int keep, int accepted, const int32_t* committed,
                      const int32_t* drafts, int nd) {
        FILE* f = file();
        if (!f) return;
        if (keep < 0) keep = 0;
        std::fprintf(f, "R %u %lld %d %d %d", id(), (long long) pos0, T, keep, accepted);
        for (int i = 0; i < keep; ++i) std::fprintf(f, " %d", (int) committed[i]);
        std::fprintf(f, " |");
        for (int i = 0; i < nd; ++i) std::fprintf(f, " %d", (int) drafts[i]);
        std::fputc('\n', f);
    }
};

}  // namespace basalt::spec
