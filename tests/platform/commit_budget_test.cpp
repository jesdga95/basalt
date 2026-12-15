// tests/platform/commit_budget_test.cpp - the --commit-reserve-mib budget arithmetic and its protocol line.
#include "basalt/platform/memory.hpp"
#include "basalt/model/flag_table.hpp"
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
    // The byte conversion and the flag parser's CountMib bound: 2^44 MiB used to shift to zero and disable the check.
    {
        using basalt::program::commit_reserve_bytes;
        using basalt::program::kMaxCommitReserveMib;
        check(commit_reserve_bytes(0) == 0, "reserve 0 is 0 bytes");
        check(commit_reserve_bytes(1) == (1ull << 20), "1 MiB is one mebibyte");
        check(commit_reserve_bytes(kMaxCommitReserveMib) == ((uint64_t) kMaxCommitReserveMib << 20),
              "the parser's largest reserve converts exactly");
        check(commit_reserve_bytes(kMaxCommitReserveMib + 1) == UINT64_MAX, "one past the parser limit saturates");
        check(commit_reserve_bytes(int64_t(1) << 44) == UINT64_MAX, "2^44 MiB saturates rather than wrapping to zero");
        check(commit_reserve_bytes(INT64_MAX) == UINT64_MAX, "an out-of-range direct call saturates");
        CommitBudget s;
        s.known = true;
        s.limit = 75ull << 30;
        s.committed = 60ull << 30;
        s.physical = 64ull << 30;
        check(!basalt::program::commit_reserve_problem(s, int64_t(1) << 44, false).empty(),
              "2^44 MiB refuses instead of disabling the check");
    }
    // The flag parser's CountMib bound, checked here because Windows builds do not include the flag_dump binary
    // (tests/program/flag_table_test.py runs the same boundary through it on the Linux CI).
    {
        using basalt::model::FlagArgs;
        using basalt::model::FlagValue;
        using basalt::model::find_flag;
        using basalt::model::read_flag;
        const auto* row = find_flag("--commit-reserve-mib", nullptr);
        check(row != nullptr, "the commit reserve flag row exists");
        if (row != nullptr) {
            const auto parse = [&](const char* text, bool& ok, int& code, long long& number) {
                char name[] = "--commit-reserve-mib";
                char value[32];
                std::snprintf(value, sizeof value, "%s", text);
                char* argv[] = {name, value};
                int i = 0;
                FlagValue v;
                FlagArgs args(2, argv, i);
                code = 0;
                ok = read_flag(*row, nullptr, args, v, code);
                number = v.number;
            };
            bool ok = false;
            int code = 0;
            long long number = 0;
            parse("8796093022207", ok, code, number);
            check(ok && code == 0 && number == 8796093022207LL, "the parser accepts the CountMib upper bound");
            parse("8796093022208", ok, code, number);
            check(!ok && code == 2, "the parser refuses one past the CountMib upper bound");
            parse("17592186044416", ok, code, number);
            check(!ok && code == 2, "the parser refuses 2^44 MiB");
        }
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
