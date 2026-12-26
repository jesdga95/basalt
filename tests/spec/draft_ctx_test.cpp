// tests/spec/draft_ctx_test.cpp - DraftCtx: a subset draft head's context rows.
//   1. a prompt's tokens the subset lacks are queued once each, in the order of their last use, the subset's own skipped;
//   2. a prompt with more such tokens than its share keeps its latest ones;
//   3. take() hands out the queue (padded to the alignment with its first token) and the rows are counted;
//   4. picks fill the rows left, never past the cap; a held token is not queued again;
//   5. a prompt that cannot fit with the rows held gives them back first.
#include "basalt/spec/draft_ctx.hpp"

#include <cstdio>
#include <vector>

using basalt::spec::DraftCtx;

namespace {
int failures = 0;
void expect(const char* what, bool ok) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}
}  // namespace

int main() {
    std::printf("spec_draft_ctx_test:\n");
    const std::vector<int32_t> base = {0, 1, 2, 3};
    {
        DraftCtx c;
        c.init(100, base.data(), 4, 8, 4);
        const std::vector<int32_t> p = {1, 10, 11, 10, 2, 12};
        c.prompt(p.data(), (int64_t) p.size());
        expect("a prompt's lacking tokens, once each, in the order of their last use",
               c.take(0, 1) == std::vector<int32_t>({11, 10, 12}));
        expect("rows counted", c.rows() == 3);
        const std::vector<int32_t> q = {20, 21, 22, 23, 24, 25};
        c.prompt(q.data(), (int64_t) q.size());   // 3 held + 4 share fit in 8
        expect("past its share a prompt keeps its latest tokens", c.take(0, 1) == std::vector<int32_t>({22, 23, 24, 25}));
        c.note(10);
        c.note(3);
        expect("held and subset tokens are not queued", c.take(0, 1).empty());
        c.note(50);
        c.note(51);
        expect("picks take the rows left, up to the cap", c.take(0, 1) == std::vector<int32_t>({50}) && c.rows() == 8);
        const std::vector<int32_t> r = {60, 61};
        c.prompt(r.data(), (int64_t) r.size());
        expect("a prompt that cannot fit gives the rows back", c.rows() == 0 && c.take(0, 1) == std::vector<int32_t>({60, 61}));
    }
    {
        DraftCtx c;
        c.init(100, base.data(), 4, 16, 8);
        const std::vector<int32_t> p = {30, 31, 32};
        c.prompt(p.data(), 3);
        expect("below the minimum nothing is taken", c.take(4, 1).empty());
        expect("padded to the alignment with the first", c.take(1, 4) == std::vector<int32_t>({30, 31, 32, 30}));
    }
    {
        DraftCtx c;
        c.init(100, base.data(), 4, 10, 10);
        const std::vector<int32_t> p1 = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        c.prompt(p1.data(), (int64_t) p1.size());
        const auto out = c.take(1, 4);
        expect("truncating padded take keeps aligned prefix",
               out == std::vector<int32_t>({10, 11, 12, 13, 14, 15, 16, 17}) && c.rows() == 8);
        const std::vector<int32_t> p2 = {18, 19};
        c.prompt(p2.data(), (int64_t) p2.size());
        expect("tokens dropped by truncation can be queued again after clear",
               c.take(0, 1) == std::vector<int32_t>({18, 19}));
    }
    {
        DraftCtx c;
        c.init(100, base.data(), 4, 10, 10);
        const std::vector<int32_t> p1 = {10, 11, 12, 13, 14, 15, 16, 17};
        c.prompt(p1.data(), (int64_t) p1.size());
        (void) c.take(1, 4);
        c.note(20);
        expect("take that truncates to zero returns empty", c.take(1, 4).empty());
        const std::vector<int32_t> p3 = {20};
        c.prompt(p3.data(), (int64_t) p3.size());
        expect("token dropped by zero-keep truncation can be queued again",
               c.take(0, 1) == std::vector<int32_t>({20}));
    }
    std::printf(failures ? "spec_draft_ctx_test: %d failed\n" : "spec_draft_ctx_test: all passed\n", failures);
    return failures ? 1 : 0;
}
