// tests/models/qwen4exp/mtp_store_span_test.cpp - the draft pages a slot copy takes from a sequence that ran on past
// the copy's end: only the pages its ring still keeps, refused once the window at the end has left it, also after the
// sequence rolled back to the copy's end (host only).
#include "basalt/models/qwen4exp/decode/mtp.hpp"

#include <cstdio>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
}  // namespace

int main() {
    using basalt::core::MtpDrafter;
    constexpr int64_t ps = 64, window = 32768, ring = (window + 16384 + 4 * 8 + 64 + ps - 1) / ps + 1, pages = 4096;
    const int64_t cells = 155648, n1 = cells / ps;   // the checkpoint ends on a page boundary
    // the first cell a sequence read from cell 0 and decoded on to `hi` still holds
    auto low_at = [&](int64_t hi, int64_t r) { return MtpDrafter::held_from(0, 0, hi, r, pages, ps); };
    // the source still at the checkpoint: the whole ring below it
    MtpDrafter::StoreSpan s = MtpDrafter::store_span(cells, low_at(cells, ring), ps, window, ring);
    check(s.ok && s.first == n1 - ring, "a source at the checkpoint: the ring below it, all held");
    // the source decoded 4096 cells on: the oldest 64 pages of that ring now hold its newer ones
    s = MtpDrafter::store_span(cells, low_at(cells + 4096, ring), ps, window, ring);
    check(s.ok && s.first == n1 + 4096 / ps - ring, "a source a little past: its newer pages are not copied as older ones");
    // past the roll-back allowance: the window's first page is gone
    s = MtpDrafter::store_span(cells, low_at(cells + 20000, ring), ps, window, ring);
    check(!s.ok, "a source past the roll-back allowance: the window has left the ring, refused");
    // the boundary: the window's first page is the oldest still held, then one page more is too far
    const int64_t need = (cells - window - 64) / ps;
    s = MtpDrafter::store_span(cells, low_at((need + ring) * ps, ring), ps, window, ring);
    check(s.ok && s.first == need, "the window's first page as the oldest held: copied from there");
    s = MtpDrafter::store_span(cells, low_at((need + ring) * ps + 1, ring), ps, window, ring);
    check(!s.ok, "one cell more and that page is overwritten: refused");
    // no ring (a window over every cell, or a store that holds every page): every page below the checkpoint
    s = MtpDrafter::store_span(cells, low_at(cells + 100000, pages), ps, window, pages);
    check(s.ok && s.first == 0, "a store that holds every page: all of them, whatever the source's end");
    s = MtpDrafter::store_span(cells, low_at(cells + 100000, pages), ps, 0, pages);
    check(s.ok && s.first == 0, "no draft window: no ring to leave");
    // a short conversation: the window reaches cell 0
    s = MtpDrafter::store_span(4096, low_at(4096 + 2048, ring), ps, window, ring);
    check(s.ok && s.first == 0, "a conversation shorter than the window: from page 0");

    // wrap, then roll back to the checkpoint: the source read to `cells`, decoded 20000 on (its ring gave the window's
    // first pages away), then a turn rolled back to `cells` and wrote a short reply there.  Its end is near `cells`
    // again, but the pages the ring gave away were not written again: refused right after the wrap and after the reply.
    int64_t low = MtpDrafter::held_from(0, 0, cells, ring, pages, ps);
    for (int64_t p = cells; p < cells + 20000; p += 4) low = MtpDrafter::held_from(low, p, p + 4 + 9, ring, pages, ps);
    check(!MtpDrafter::store_span(cells, low, ps, window, ring).ok, "wrapped: a copy at the checkpoint is refused");
    const int64_t wrapped = low;
    low = MtpDrafter::held_from(low, cells, cells + 16, ring, pages, ps);
    check(low == wrapped && !MtpDrafter::store_span(cells, low, ps, window, ring).ok,
          "a short write at the checkpoint after the wrap: still refused");
    // the end the old guard read: a rolled-back end near the checkpoint would have passed it
    check(MtpDrafter::store_span(cells, low_at(cells + 16, ring), ps, window, ring).ok,
          "(the same end without the wrap's history: held)");
    // a write from below the held cells makes them the sequence's again from there
    low = MtpDrafter::held_from(low, cells - window - 1024, cells + 16, ring, pages, ps);
    check(low == cells - window - 1024 && MtpDrafter::store_span(cells, low, ps, window, ring).ok,
          "a turn rewritten from below the window: held again from its first cell");
    // a fresh conversation in the store: held from cell 0
    check(MtpDrafter::held_from(wrapped, 0, 8192, ring, pages, ps) == 0, "a sequence written from cell 0: held from there");
    // the store that holds every page never loses one
    check(MtpDrafter::held_from(0, 0, cells + 100000, pages, pages, ps) == 0, "a store of every page: held from cell 0");
    std::printf("mtp_store_span_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
