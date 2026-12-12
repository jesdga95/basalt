// tests/platform/commit_budget_test.cpp - the --commit-reserve-mib budget arithmetic and its protocol line.
#include "basalt/platform/memory.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/protocol.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

int fails = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

}  // namespace

int main() {
    using basalt::platform::CommitBudget;
    using basalt::platform::commit_headroom;
    using basalt::platform::commit_budget;

    CommitBudget b;
    b.known = true;
    b.limit = 75ull << 30;
    b.committed = 60ull << 30;
    b.physical = 64ull << 30;
    check(commit_headroom(b, false) == (15ull << 30), "system: the limit less the commit charge");
    check(commit_headroom(b, true) == (4ull << 30), "physical-only: the smaller of the limit and physical RAM");
    b.committed = 64ull << 30;
    check(commit_headroom(b, true) == 0, "headroom clamps at zero");
    b.committed = 0;
    b.physical = 80ull << 30;
    check(commit_headroom(b, true) == (75ull << 30), "physical RAM above the limit changes nothing");
    b.known = false;
    check(commit_headroom(b, false) == 0, "unknown budget: no headroom");

    // The two modes can disagree, and the arithmetic holds at the 64-bit boundary.
    CommitBudget low;
    low.known = true;
    low.limit = 70ull << 30;      // the OS allows 70 GiB of commit
    low.committed = 68ull << 30;  // 2 GiB of commit headroom, but physical RAM is 64 GiB
    low.physical = 64ull << 30;
    check(commit_headroom(low, false) == (2ull << 30), "system sees 2 GiB of commit headroom");
    check(commit_headroom(low, true) == 0, "physical-only sees the commit charge above physical RAM: none");
    CommitBudget edge;
    edge.known = true;
    edge.limit = UINT64_MAX;
    edge.committed = UINT64_MAX - 1;
    edge.physical = UINT64_MAX;
    check(commit_headroom(edge, false) == 1, "headroom at the 64-bit boundary");
    edge.committed = UINT64_MAX;
    check(commit_headroom(edge, false) == 0, "commit charge exactly at the limit: no headroom");

    // The platform reader: its figures are consistent when it could read this host, and it never refuses on a failure.
    const CommitBudget host = commit_budget();
    check(!host.known || host.limit > 0, "a known budget has a limit");
    check(!host.known || host.committed <= host.limit, "the commit charge is within its limit");
    check(!host.known || host.physical > 0, "a known budget has physical RAM");

    // The start's rule: off, sufficient, insufficient, and the physical-only limit; an unknown budget never refuses.
    {
        CommitBudget s;
        s.known = true;
        s.limit = 75ull << 30;
        s.committed = 60ull << 30;
        s.physical = 64ull << 30;
        using basalt::program::commit_reserve_problem;
        check(commit_reserve_problem(s, 0, false).empty(), "commit reserve 0: the guard is off");
        check(commit_reserve_problem(s, 12 * 1024, false).empty(), "a reserve below the headroom does not refuse");
        check(!commit_reserve_problem(s, 20 * 1024, false).empty(), "a reserve above the system headroom refuses");
        check(!commit_reserve_problem(s, 10 * 1024, true).empty(), "physical-only clamps the headroom");
        check(!commit_reserve_problem(s, INT64_MAX, false).empty(), "a reserve beyond the MiB range still refuses");
        s.known = false;
        check(commit_reserve_problem(s, 9999, false).empty(), "an unknown budget never refuses");
    }
    // --gpu-plan is the server's planning query (it loads nothing): it must not refuse the model at check time.
    {
        using basalt::program::commit_check_applies;
        check(!commit_check_applies(0, false), "commit check off at reserve 0");
        check(commit_check_applies(2048, false), "commit check applies to a real start");
        check(!commit_check_applies(2048, true), "--gpu-plan is a planning query: no commit admission check");
    }

    // The protocol line is one complete line: the server reads stdout by lines, so the last byte is its newline.
    const std::string line = basalt::protocol::commit_reserve_line(1024ull << 20, 8192ull << 20);
    check(!line.empty() && line.back() == '\n', "the commit line ends with its newline");
    check(line.find('\n') == line.size() - 1, "the commit line holds no embedded newline");
    check(line.find("free_mib=1024 reserve_mib=8192") != std::string::npos, "the commit line carries both figures");
    check(line.rfind("ERR commit_reserve ", 0) == 0, "the commit line is an ERR line");

    if (fails == 0) std::printf("commit_budget_test: ok\n");
    return fails == 0 ? 0 : 1;
}
