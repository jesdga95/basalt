// tests/models/qwen4exp/fold_book_test.cpp - the GDN fold's books (fold_book.hpp): windows, keeps, settles, restores and
// zeros, and what each refuses (host only).
#include "basalt/models/qwen4exp/decode/fold_book.hpp"

#include <cstdio>
#include <string>

using basalt::core::FoldBook;
using Pend = FoldBook::Pend;

namespace {

int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c);           \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

// a window of `S` slots launched and confirmed; its ticket id
uint64_t window(FoldBook& b, const int* slots, const int* lens, int S) {
    std::string why;
    b.stage_begin();
    if (!b.usable(slots, S, why)) return 0;
    const uint64_t id = b.launched(slots, lens, S);
    b.confirmed();
    return id;
}
bool keep(FoldBook& b, uint64_t id, const int* slots, int S, const int* n_keep, std::string& why) {
    uint32_t gens[FoldBook::kMaxSeg];
    for (int i = 0; i < S; ++i) gens[i] = b.owner(slots[i]).gen;
    if (!b.keep_ok(id, slots, gens, S, n_keep, why)) return false;
    b.commit_launched(n_keep);
    b.commit_confirmed();
    return true;
}

void kept_rows_become_pending() {
    FoldBook b(4);
    std::string why;
    const int slots[2] = {0, 1}, lens[2] = {3, 1}, nk[2] = {2, 1};
    const uint64_t a = window(b, slots, lens, 2);
    CHECK(a != 0);
    CHECK(keep(b, a, slots, 2, nk, why));
    CHECK(b.owner(0).pend == Pend::Pending && b.owner(0).k == 2);
    CHECK(b.owner(1).pend == Pend::None);   // a one-row segment wrote its state in place
    CHECK(b.fold_k(0) == 2 && b.fold_k(1) == 0);
    // the next window replays them; once it is confirmed they are in the state, kept or not
    b.stage_begin();
    CHECK(b.usable(slots, 2, why));
    b.launched(slots, lens, 2);
    CHECK(b.owner(0).pend == Pend::Inflight);
    b.confirmed();
    CHECK(b.owner(0).pend == Pend::None && b.fold_k(0) == 0);
}

void late_keep_of_an_older_window() {   // equal-size windows A and B with distinct counts
    FoldBook b(4);
    std::string why;
    const int sa[2] = {0, 1}, la[2] = {3, 2}, sb[2] = {2, 3}, lb[2] = {2, 3}, nka[2] = {2, 1}, nkb[2] = {1, 3};
    const uint64_t a = window(b, sa, la, 2);
    const uint64_t c = window(b, sb, lb, 2);
    CHECK(!keep(b, a, sa, 2, nka, why));
    CHECK(keep(b, c, sb, 2, nkb, why));
    CHECK(b.owner(0).pend == Pend::None && b.owner(1).pend == Pend::None);   // A was abandoned: no stash
    CHECK(b.owner(2).pend == Pend::Pending && b.owner(2).k == 1 && b.owner(3).k == 3);
}

void failed_restage_on_the_same_owners() {
    FoldBook b(2);
    std::string why;
    const int slots[2] = {0, 1}, lens[2] = {3, 3}, nk[2] = {2, 3};
    CHECK(keep(b, window(b, slots, lens, 2), slots, 2, nk, why));
    const uint64_t a = window(b, slots, lens, 2);   // replays both slots' rows, confirmed, not kept yet
    CHECK(b.owner(0).pend == Pend::None);
    b.stage_begin();   // the next staging on the same slots fails before its launch
    CHECK(!keep(b, a, slots, 2, nk, why));   // A died with the staging: its rows cannot be paired with B's tables
    // a failure before the launch issues no device write: a pending prefix stays intact
    CHECK(keep(b, window(b, slots, lens, 2), slots, 2, nk, why));
    b.stage_begin();
    CHECK(b.owner(0).pend == Pend::Pending && b.owner(0).k == 2 && b.fold_k(1) == 3);
}

void duplicate_and_reordered_keeps() {
    FoldBook b(3);
    std::string why;
    const int slots[3] = {2, 0, 1}, lens[3] = {2, 2, 2}, nk[3] = {1, 2, 2}, swapped[3] = {0, 2, 1};
    const uint64_t a = window(b, slots, lens, 3);
    uint32_t gens[3] = {0, 0, 0};
    CHECK(!b.keep_ok(a, swapped, gens, 3, nk, why));
    CHECK(!b.keep_ok(a, slots, gens, 2, nk, why));
    const int bad[3] = {1, 3, 2};
    CHECK(!b.keep_ok(a, slots, gens, 3, bad, why));
    CHECK(keep(b, a, slots, 3, nk, why));
    CHECK(!b.keep_ok(a, slots, gens, 3, nk, why) && why == "a second commit of one window");
}

void failures_after_the_launch() {
    FoldBook b(3);
    std::string why;
    const int slots[3] = {0, 1, 2}, lens[3] = {3, 2, 1}, nk[3] = {2, 1, 1};
    CHECK(keep(b, window(b, slots, lens, 3), slots, 3, nk, why));   // slot 0 and 1 pending, slot 2 none
    b.stage_begin();
    const uint64_t a = b.launched(slots, lens, 3);
    b.window_failed();   // every slot of the window, a slot with no pending rows (k = 0) and several rows included
    CHECK(b.owner(0).pend == Pend::Indet && b.owner(1).pend == Pend::Indet && b.owner(2).pend == Pend::Indet);
    uint32_t gens[3] = {0, 0, 0};
    CHECK(!b.keep_ok(a, slots, gens, 3, nk, why));
    CHECK(!b.usable(slots, 3, why) && !b.exposable(0, why));
    b.zeroed(0);
    CHECK(b.owner(0).pend == Pend::None && b.owner(0).gen == 1);
    // a commit that fails (a one-row segment's too) leaves its slots indeterminate
    FoldBook c(1);
    const int one[1] = {0}, len1[1] = {1}, k1[1] = {1};
    const uint64_t w = window(c, one, len1, 1);
    uint32_t g0[1] = {0};
    CHECK(c.keep_ok(w, one, g0, 1, k1, why));
    c.commit_failed();
    CHECK(c.owner(0).pend == Pend::Indet && !c.exposable(0, why));
}

void stale_views() {
    FoldBook b(2);
    std::string why;
    const int slots[2] = {0, 1}, lens[2] = {2, 2}, nk[2] = {1, 1};
    const uint64_t a = window(b, slots, lens, 2);
    uint32_t stale[2] = {0, 0};
    b.zeroed(1);   // slot 1 changed hands after the window: the window cannot be kept
    CHECK(!b.keep_ok(a, slots, stale, 2, nk, why));
    const uint64_t c = window(b, slots, lens, 2);
    CHECK(!b.keep_ok(c, slots, stale, 2, nk, why));   // a session that still names the old owner of slot 1
    uint32_t now[2] = {b.owner(0).gen, b.owner(1).gen};
    CHECK(b.keep_ok(c, slots, now, 2, nk, why));
}

void restores() {
    FoldBook b(1);
    std::string why;
    const int one[1] = {0}, len[1] = {4}, nk[1] = {3};
    CHECK(keep(b, window(b, one, len, 1), one, 1, nk, why));
    CHECK(!b.restore_begin(0, why));   // pending rows settle first
    b.settled(0);
    CHECK(b.restore_begin(0, why));
    CHECK(!b.exposable(0, why) && !b.usable(one, 1, why));   // a save or a window during the copy is refused
    // the copy failed: no restored(); a save is still refused, then a retry completes
    CHECK(!b.exposable(0, why));
    CHECK(b.restore_begin(0, why));
    CHECK(b.restored(0, why) && b.owner(0).pend == Pend::None && b.owner(0).gen == 1);
    CHECK(!b.restored(0, why));
    // or the slot is zeroed instead
    CHECK(b.restore_begin(0, why));
    b.zeroed(0);
    CHECK(b.exposable(0, why) && b.owner(0).gen == 2);
    // a zero that fails after its enqueue
    b.zero_failed(0);
    CHECK(b.owner(0).pend == Pend::Indet);
    CHECK(b.restore_begin(0, why) && b.restored(0, why) && b.exposable(0, why));   // a complete restore recovers it
}

void failed_zero_and_revoked_window() {
    FoldBook b(2);
    std::string why;
    const int slots[2] = {0, 1}, lens[2] = {3, 2}, nk[2] = {2, 1};
    // a zero of one of a confirmed window's slots fails: the window cannot be kept, under its own view either
    uint64_t a = window(b, slots, lens, 2);
    uint32_t gens[2] = {b.owner(0).gen, b.owner(1).gen};
    b.zero_failed(1);
    CHECK(b.owner(1).pend == Pend::Indet && b.owner(1).gen == gens[1]);
    CHECK(!b.keep_ok(a, slots, gens, 2, nk, why));
    CHECK(!b.usable(slots, 2, why) && !b.exposable(1, why));
    b.zeroed(1);
    gens[1] = b.owner(1).gen;
    // a settle that fails between a window and its keep: the indeterminate owner is refused under the live ticket
    a = window(b, slots, lens, 2);
    b.settle_failed(0);
    CHECK(!b.keep_ok(a, slots, gens, 2, nk, why) && why == "slot 0's GDN state is indeterminate");
    b.zeroed(0);
    gens[0] = b.owner(0).gen;
    // a window the verifier confirmed and its caller then failed: every slot indeterminate, its keep refused
    a = window(b, slots, lens, 2);
    b.window_failed();
    CHECK(b.owner(0).pend == Pend::Indet && b.owner(1).pend == Pend::Indet);
    CHECK(!b.keep_ok(a, slots, gens, 2, nk, why));
}

void released_slot() {
    FoldBook b(2);
    std::string why;
    const int slots[2] = {0, 1}, lens[2] = {3, 3}, nk[2] = {2, 2};
    CHECK(keep(b, window(b, slots, lens, 2), slots, 2, nk, why));
    CHECK(b.needs_settle(1));
    // slot 1's conversation leaves with rows pending: they are dropped with its state, never replayed
    const uint32_t g1 = b.owner(1).gen;
    b.released(1);
    CHECK(b.owner(1).pend == Pend::Released && b.fold_k(1) == 0 && !b.needs_settle(1));
    CHECK(!b.exposable(1, why) && why == "slot 1's GDN state is released");
    CHECK(b.owner(1).gen == g1);
    // a window naming it is refused; the other slot goes on
    CHECK(!b.usable(slots, 2, why) && why == "slot 1's GDN state is released");
    const int one[1] = {0}, l1[1] = {3}, k1[1] = {2};
    CHECK(keep(b, window(b, one, l1, 1), one, 1, k1, why));
    // a release under a confirmed window of its slot: the window's keep is refused
    b.zeroed(1);
    const uint32_t gens[2] = {b.owner(0).gen, b.owner(1).gen};
    const uint64_t a = window(b, slots, lens, 2);
    CHECK(a != 0);
    b.released(1);
    CHECK(!b.keep_ok(a, slots, gens, 2, nk, why));
    // a zero or a restore takes it back
    b.zeroed(1);
    CHECK(b.owner(1).pend == Pend::None && b.owner(1).gen == g1 + 2 && b.exposable(1, why));
    b.released(1);
    CHECK(b.restore_begin(1, why) && b.restored(1, why) && b.owner(1).pend == Pend::None);
}

// the fold goes off for an image and comes back (Verifier::fold_suspend / fold_resume): what each state allows
void off_and_back() {
    FoldBook b(4);
    std::string why;
    std::vector<int> list;
    CHECK(b.suspendable(why));
    b.settle_slots(list);
    CHECK(list.empty());
    // a kept multi-row segment's rows settle first, then the park is allowed
    const int s2[2] = {0, 1}, l2[2] = {3, 1}, nk2[2] = {2, 1};
    CHECK(keep(b, window(b, s2, l2, 2), s2, 2, nk2, why));
    b.settle_slots(list);
    CHECK(list.size() == 1 && list[0] == 0);
    CHECK(b.suspendable(why));
    b.settled(0);
    // a released slot holds no rows: it does not stop the park, and it stays released across it
    b.released(1);
    CHECK(b.suspendable(why));
    b.settle_slots(list);
    CHECK(list.empty());
    // each state between two states refuses the park
    {
        FoldBook c(2);   // Staged: the commit launched, its rows not confirmed
        std::string w;
        const int s[2] = {0, 1}, l[2] = {3, 1}, nk[2] = {2, 1};
        CHECK(window(c, s, l, 2) != 0);
        uint32_t g[2] = {c.owner(0).gen, c.owner(1).gen};
        CHECK(c.keep_ok(c.ticket().id, s, g, 2, nk, w));
        c.commit_launched(nk);
        CHECK(c.owner(0).pend == Pend::Staged && !c.suspendable(w));
    }
    {
        FoldBook c(2);   // Inflight: a window launched over a pending slot, not confirmed
        std::string w;
        const int s[2] = {0, 1}, l[2] = {3, 1}, nk[2] = {2, 1};
        CHECK(keep(c, window(c, s, l, 2), s, 2, nk, w));
        c.stage_begin();
        CHECK(c.usable(s, 2, w));
        c.launched(s, l, 2);
        CHECK(c.owner(0).pend == Pend::Inflight && !c.suspendable(w));
    }
    {
        FoldBook c(2);   // Restoring: the copy runs
        std::string w;
        CHECK(c.restore_begin(0, w));
        CHECK(!c.suspendable(w));
    }
    {
        FoldBook c(2);   // Indet: a zero that failed
        c.zero_failed(0);
        std::string w;
        CHECK(!c.suspendable(w));
    }
    // the fold comes back: every state but the released one is current, the generations go on, the window
    // launched before cannot be kept, and a new one can, with the same generations
    FoldBook c(4);
    std::string w3;
    const int s3[2] = {0, 1}, l3[2] = {3, 1}, nk3[2] = {2, 1};
    CHECK(keep(c, window(c, s3, l3, 2), s3, 2, nk3, w3));
    const uint32_t g0 = c.owner(0).gen, g1 = c.owner(1).gen;
    c.released(2);
    c.stage_begin();
    const uint64_t old = c.launched(s3, l3, 2);
    CHECK(old != 0);
    c.resume_current();
    CHECK(c.owner(0).pend == Pend::None && c.owner(0).k == 0 && c.owner(0).gen == g0);
    CHECK(c.owner(1).pend == Pend::None && c.owner(1).gen == g1);
    CHECK(c.owner(2).pend == Pend::Released);
    const uint32_t gg[2] = {g0, g1};
    CHECK(!c.keep_ok(old, s3, gg, 2, nk3, w3));
    CHECK(c.ticket().st == FoldBook::Tk::Dead);
    const uint64_t fresh = window(c, s3, l3, 2);
    CHECK(fresh != 0 && keep(c, fresh, s3, 2, nk3, w3));
}

}  // namespace

int main() {
    kept_rows_become_pending();
    late_keep_of_an_older_window();
    failed_restage_on_the_same_owners();
    duplicate_and_reordered_keeps();
    failures_after_the_launch();
    stale_views();
    restores();
    failed_zero_and_revoked_window();
    released_slot();
    off_and_back();
    std::printf("fold_book_test: %s (%d failures)\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
