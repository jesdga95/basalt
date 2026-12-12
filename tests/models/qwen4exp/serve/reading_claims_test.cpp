// tests/models/qwen4exp/serve/reading_claims_test.cpp - the reading_ claim protocol under deterministic barriers:
// a read's claim must gate the serving round's reclaim of the retained buffers from the moment it is made, a read
// that fails must roll it back, and a duplicate admission must not disturb the read it found.  Each scenario
// rendezvouses its parties at the barriers; no ordering is left to timing.
#include "models/qwen4exp/serve/reading_claims.hpp"

#include <atomic>
#include <barrier>
#include <cstdio>
#include <thread>

namespace {
using basalt::models::qwen4exp::serve::ReadingClaims;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

// (a) slot_read overlapping round_begin, the rendezvous between the claim and the setup: a round check made
// while the read is open must see the claim, and the read's finish must release it.
void test_read_overlaps_round() {
    ReadingClaims claims;
    std::barrier<> claimed(2), checked(2);
    std::atomic_bool first{false}, open_mid_read{false};
    std::thread read([&] {
        first = claims.claim(3);          // the claim: before anything the read can access
        claimed.arrive_and_wait();        // the read is open; its setup runs next
        open_mid_read = !claims.empty();  // a round check mid-read must not reclaim
        checked.arrive_and_wait();        // the round has made its decision
        claims.finish(3);                 // the read completes
    });
    claimed.arrive_and_wait();            // the serving round, while the read is open
    const bool round_may_not_reclaim = !claims.empty();
    checked.arrive_and_wait();
    read.join();
    check(first, "(a) the read's claim makes it the slot's first part");
    check(open_mid_read, "(a) a round check mid-read sees the claim");
    check(round_may_not_reclaim, "(a) round_begin may not reclaim while a read is open");
    check(claims.empty(), "(a) the finish releases the claim");
}

// (b) read_finish overlapping the serving round's checks: the round sees the read until its finish, and a later
// admission is the slot's first part again.
void test_finish_overlaps_round() {
    ReadingClaims claims;
    std::barrier<> open(2), checked(2), done(2);
    std::thread read([&] {
        claims.claim(3);
        open.arrive_and_wait();    // the read is open; the round checks next
        checked.arrive_and_wait(); // the round has made its decision; the finish may run
        claims.finish(3);
        done.arrive_and_wait();    // the round checks after the finish
    });
    open.arrive_and_wait();
    const bool still_open = !claims.empty();
    checked.arrive_and_wait();
    done.arrive_and_wait();
    const bool released = claims.empty();
    const bool first_again = claims.claim(3);
    claims.finish(3);
    read.join();
    check(still_open, "(b) a round check while the read is open sees the claim");
    check(released, "(b) a round check after the finish sees no read");
    check(first_again, "(b) a later admission is the first part again");
}

// (c) a setup failure between the claim and the read's success: the rollback erases the claim, and the success
// path leaves it to finish().
void test_failure_rolls_back() {
    ReadingClaims claims;
    {   // the read fails: the function returns without the success path
        const bool claimed = claims.claim(3);
        ReadingClaims::Guard guard{claims, 3, claimed};
        check(claimed, "(c) the failed read made the claim");
    }   // the guard rolls the claim back
    check(claims.empty(), "(c) a failed read leaves no claim behind");
    {   // the read succeeds: the claim stays for finish()
        const bool claimed = claims.claim(3);
        ReadingClaims::Guard guard{claims, 3, claimed};
        guard.set_keep(true);
    }
    check(!claims.empty(), "(c) a completed read's claim stays until finish");
    claims.finish(3);
    check(claims.empty(), "(c) finish releases it");
}

// (d) repeated admission/completion cycles, then several reads open at once: the round sees no emptiness until
// every open read is done.
void test_repeated_cycles() {
    ReadingClaims claims;
    bool ok = true;
    for (int cycle = 0; cycle < 64; ++cycle) {
        const int slot = cycle % 4;   // the slots are reused, as requests come and go
        ok &= claims.claim(slot);     // the previous cycle finished: the slot is free again
        ok &= !claims.empty();        // the round may not reclaim while the read is open
        claims.finish(slot);
        ok &= claims.empty();         // and may once it is done
    }
    check(ok, "(d) repeated admit/complete cycles keep the claim in step");

    std::barrier<> opened(5), checked(5);
    std::atomic<int> firsts{0};
    std::thread readers[4];
    for (int t = 0; t < 4; ++t)
        readers[t] = std::thread([&, t] {
            if (claims.claim(10 + t)) ++firsts;
            opened.arrive_and_wait();    // all four are open before any finishes
            checked.arrive_and_wait();   // the round has made its decision
            claims.finish(10 + t);
        });
    opened.arrive_and_wait();
    const bool all_open = !claims.empty();
    checked.arrive_and_wait();
    for (auto& th : readers) th.join();
    check(firsts == 4 && all_open && claims.empty(),
          "(d) concurrent reads hold the round until all of them finish");
}

// (e) duplicate admission attempts for the same slot: the duplicate is not the first part, and its rollback
// never erases the claim it did not make.
void test_duplicate_admission() {
    ReadingClaims claims;
    const bool first = claims.claim(3);
    ReadingClaims::Guard first_guard{claims, 3, first};
    first_guard.set_keep(true);            // the first read completes normally
    const bool second = claims.claim(3);   // a duplicate admission finds the slot already claimed
    {   // the duplicate fails before its read: its rollback must leave the first read's claim alone
        ReadingClaims::Guard duplicate_guard{claims, 3, second};
    }
    check(first && !second, "(e) the duplicate admission is not the first part");
    check(!claims.empty(), "(e) the duplicate's failure leaves the first read's claim");
    claims.finish(3);
    check(claims.empty(), "(e) the first read's finish releases the claim");
}

// (f) the serving round's reclaim is gated by the claim: it runs only while no read is open.  A read open at the
// reclaim's decision stops it; once the read is done, the reclaim runs.
void test_reclaim_gated_by_claim() {
    ReadingClaims claims;
    std::barrier<> claimed(2), checked(2);
    bool took = false;
    std::thread read([&] {
        claims.claim(3);
        claimed.arrive_and_wait();     // the read is open; the reclaim decides next
        checked.arrive_and_wait();     // the reclaim has decided; the read may finish
        claims.finish(3);
    });
    claimed.arrive_and_wait();         // the serving round, while the read is open
    const bool ran_while_open = claims.reclaim_if_no_read([&] { took = true; });
    checked.arrive_and_wait();
    read.join();
    check(!ran_while_open && !took, "(f) the reclaim does not run while a read is open");
    const bool ran_when_closed = claims.reclaim_if_no_read([&] { took = true; });
    check(ran_when_closed && took, "(f) the reclaim runs once no read is open");
}

// (g) the reclaim takes the kept region under the claim's lock, so a read admitting after it finds the region gone and
// lends fresh memory: the round never frees a region a read is about to use.  `region` stands in for PfPart::own.
void test_reclaim_before_claim_resets_region() {
    ReadingClaims claims;
    void* region = reinterpret_cast<void*>(0x1234);
    bool took = false;
    const bool ran = claims.reclaim_if_no_read([&] { region = nullptr; took = true; });   // the round, no read open
    check(ran && took, "(g) with no read open the reclaim runs and takes the region");
    check(region == nullptr, "(g) the taken region is reset, so a later read lends fresh");
    const bool claimed = claims.claim(3);   // a read admits after the reclaim took the region
    check(claimed && region == nullptr, "(g) the read's first access finds the region gone");
    claims.finish(3);
}
}  // namespace

int main() {
    test_read_overlaps_round();
    test_finish_overlaps_round();
    test_failure_rolls_back();
    test_repeated_cycles();
    test_duplicate_admission();
    test_reclaim_gated_by_claim();
    test_reclaim_before_claim_resets_region();
    if (failures != 0) {
        std::printf("reading_claims_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("reading_claims_test: ok\n");
    return 0;
}
