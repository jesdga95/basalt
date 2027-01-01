// tests/program/wide_verify_test.cpp - history proposal width under memory pressure.
#include "program/serve/wide_verify.hpp"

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
    for (int neural : {2, 3}) {
        check(!WideVerify::rejoin(5 + neural, neural, true), "predicted tokens alone do not qualify a sampled rejoin");
        check(WideVerify::rejoin(6 + neural, neural, true), "six committed tokens qualify a sampled rejoin");
        check(!WideVerify::rejoin(5, neural, false) && WideVerify::rejoin(6, neural, false), "greedy rejoin unchanged");
    }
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

    check(policy.forecast_drafts(31) == 31, "first record gets full width");
    policy.observe_forecast(6);
    check(policy.forecast_drafts(31) == 7 && policy.forecast_drafts(0) == 0, "cap a weak forecast without making one");
    check(policy.rows(16, false) == 32, "forecast misses leave suffix copies alone");
    policy.observe_forecast(0);
    check(policy.forecast_drafts(15) == 7 && WideVerify{}.forecast_drafts(15) == 15, "probe stays local to the request");
    policy.observe_forecast(7);
    check(policy.forecast_drafts(31) == 31 && policy.rows(17, true) == 16, "probe success restores width under the RAM limit");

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
    return failed ? 1 : 0;
}
