// tests/program/wide_verify_test.cpp - history proposal width under memory pressure.
#include "program/serve/wide_verify.hpp"
#include "program/serve/fields.hpp"

#include <cstdio>

int run_wide_verify_test() {
    using basalt::program::serve::WideVerify;
    int failed = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL: %s\n", what);
            ++failed;
        }
    };
    WideVerify policy;
    check(policy.rows(0, false) == 32, "full width before measurements");
    check(policy.rows(0, true) == 16 && policy.rows(1, true) == 16, "RAM guard narrows immediately");
    check(policy.rows(2, false) == 32, "RAM guard cleared");
    policy.observe(3, 10, true);
    policy.observe(4, 12, true);
    check(policy.rows(4, false) == 32, "ordinary host lookups keep full width");
    policy.observe(5, 100, false);
    check(policy.rows(5, false) == 32, "no host lookups");
    policy.observe(6, 100, true);
    for (int i = 6; i < 10; ++i) check(policy.rows(i, false) == 16, "bounded backoff");
    check(policy.rows(10, false) == 32 && policy.rows(10, true) == 16, "retry still respects RAM guard");
    policy.observe(11, 20, true);
    check(policy.rows(11, false) == 16, "stalls do not mask the next slow window");
    policy.observe(16, 11, true);
    check(policy.rows(16, false) == 32, "fast retry resumes full width");
    check(WideVerify{}.rows(0, false) == 32, "new request has its own state");

    using basalt::model::Status;
    using basalt::program::serve::back_window;
    struct Session {
        int max_window() const { return 4; }
        int calls = 0;
        int64_t end = -1;
        Status status = Status::Refused;
        basalt::model::Result kv_back(int64_t positions) {
            ++calls;
            end = positions;
            return {status, "backing"};
        }
    } session;
    struct Window {
        basalt::model::DecodeRequest d;
        int T = 1;
        bool reading = false;
        int round0 = 0;
    } w;
    for (const int width : {16, 32}) {
        session = {};
        w.T = width;
        w.round0 = 123;
        w.d.pos = 4092;
        w.d.proposal_rows = &w.T;
        int plans = 0;
        const auto begin = [&](int limit) {
            ++plans;
            w.T = w.d.n_tokens = limit;
            w.d.pos = 4092;
        };
        check(back_window(session, w, begin).ok() && session.calls == 1 && session.end == 4092 + width &&
              w.T == 4 && w.d.n_tokens == 4 && !w.d.proposal_rows && w.round0 == 123 && plans == 1,
              "page refusal rebuilds at reserved width and discards stale outputs");
        check(back_window(session, w, begin).ok() && session.calls == 1 && plans == 1, "reserved width needs no retry");
        w.T = width;
        session.status = Status::Ok;
        check(back_window(session, w, begin).ok() && session.calls == 2 && w.T == width && plans == 1,
              "backed width is unchanged");
        session.status = Status::Error;
        const auto error = back_window(session, w, begin);
        check(error.status == Status::Error && error.message == "backing" && plans == 1 && session.calls == 3,
              "a backing error is not a refusal");
        w.reading = true;
        check(back_window(session, w, begin).ok() && session.calls == 3, "prompt rows keep their own backing");
        w.reading = false;
    }

    using basalt::program::serve::sample_proposals;
    basalt::kernels::SamplerParams sp;
    basalt::model::DecodeRequest d;
    int accepted = -1;
    d.sampling = &sp;
    d.tree_accepted = &accepted;
    d.n_tokens = 4;
    d.probe_first_draft = d.drawn_drafts = true;
    sp.draw_drafts = true;
    check(sample_proposals(d, 3) && !sample_proposals(d, 2), "only a complete neural chain is sampled");
    sp.draw_drafts = false;
    check(!sample_proposals(d, 3), "seeded draw keeps its window");
    sp.draw_drafts = true;
    d.history_len = 1;
    check(!sample_proposals(d, 3), "penalty rows keep their history");
    d.history_len = 0;
    d.probe_first_draft = false;
    check(!sample_proposals(d, 3), "solo sampled chain must be enabled");
    d.probe_first_draft = true;
    d.tree_accepted = nullptr;
    check(!sample_proposals(d, 3), "the session must be able to return its acceptance count");

    {
        using namespace basalt::program::serve::fields;
        Row rows[3];
        View partial;
        std::string tail;
        check(recent("\nL A=1\nL B=2\nL C=3\nL ", "\n", rows, partial) && partial == "L " &&
              continue_rows("1,A\n2,B\n3,C\n4,D\n5,E\n", rows, partial, tail) && tail == "D=4\nL E=5\n",
              "field forecast follows the unique input columns and respects partial output");
        check(!continue_rows("1,A\n2,B\n3,C\n4,D\n1,A\n2,B\n3,C\n5,E\n", rows, partial, tail) &&
              !continue_rows("1,A,A\n2,B,B\n3,C,C\n4,D,D\n", rows, partial, tail),
              "ambiguous input groups or columns suppress the forecast");
        check(!continue_rows("1,A\n2,B\n3,C\n4,D\n", rows, "X", tail), "partial field mismatch is declined");
    }
    return failed ? 1 : 0;
}
