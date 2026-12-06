// tests/models/qwen4exp/mtp_store_span_test.cpp - the draft pages a slot copy takes from a sequence that ran on past
// the copy's end: only the pages its ring still keeps, refused once the window at the end has left it (host only).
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
    // the source still at the checkpoint: the whole ring below it
    MtpDrafter::StoreSpan s = MtpDrafter::store_span(cells, cells, ring, pages, ps, window, ring);
    check(s.ok && s.first == n1 - ring, "a source at the checkpoint: the ring below it, all held");
    // the source decoded 4096 cells on: the oldest 64 pages of that ring now hold its newer ones
    s = MtpDrafter::store_span(cells, cells + 4096, ring, pages, ps, window, ring);
    check(s.ok && s.first == n1 + 4096 / ps - ring, "a source a little past: its newer pages are not copied as older ones");
    // past the roll-back allowance: the window's first page is gone
    s = MtpDrafter::store_span(cells, cells + 20000, ring, pages, ps, window, ring);
    check(!s.ok, "a source past the roll-back allowance: the window has left the ring, refused");
    // the boundary: the window's first page is the oldest still held, then one page more is too far
    const int64_t need = (cells - window - 64) / ps;
    s = MtpDrafter::store_span(cells, (need + ring) * ps, ring, pages, ps, window, ring);
    check(s.ok && s.first == need, "the window's first page as the oldest held: copied from there");
    s = MtpDrafter::store_span(cells, (need + ring) * ps + 1, ring, pages, ps, window, ring);
    check(!s.ok, "one cell more and that page is overwritten: refused");
    // no ring (a window over every cell, or a store that holds every page): every page below the checkpoint
    s = MtpDrafter::store_span(cells, cells + 100000, pages, pages, ps, window, pages);
    check(s.ok && s.first == 0, "a store that holds every page: all of them, whatever the source's end");
    s = MtpDrafter::store_span(cells, cells + 100000, ring, pages, ps, 0, pages);
    check(s.ok && s.first == 0, "no draft window: no ring to leave");
    // a short conversation: the window reaches cell 0
    s = MtpDrafter::store_span(4096, 4096 + 2048, ring, pages, ps, window, ring);
    check(s.ok && s.first == 0, "a conversation shorter than the window: from page 0");
    std::printf("mtp_store_span_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
