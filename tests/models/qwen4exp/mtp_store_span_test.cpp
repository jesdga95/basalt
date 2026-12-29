// tests/models/qwen4exp/mtp_store_span_test.cpp - the draft pages a slot copy takes from a sequence that ran on past
// the copy's end: only the pages its ring still keeps, refused once the window at the end has left it, also after the
// sequence rolled back to the copy's end (host only).
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cstdio>
#include <string>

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
    // a swap round trip: the source saved to an image from its store at `cells` + 16, restored into the main sequence
    // and copied into a slot; then another slot asks for `cells`.  The window at `cells` starts on a page edge.
    check((cells - window - 64) % ps == 0, "(the window at the checkpoint starts on a page edge)");
    const int64_t at = cells + 16, n_at = (at + ps - 1) / ps;
    auto round_trip = [&](int64_t src_low, bool known) {
        const int64_t img = known ? MtpDrafter::image_held_from(src_low, true, n_at, ring, ps) : -1;
        const int64_t main_low = MtpDrafter::restored_held_from(img, at);
        return std::max(std::max<int64_t>(0, n_at - ring) * ps, main_low);   // copy_store's hand-on into the slot
    };
    check(!MtpDrafter::store_span(cells, wrapped, ps, window, ring).ok, "wrapped, before the round trip: refused");
    check(!MtpDrafter::store_span(cells, round_trip(wrapped, true), ps, window, ring).ok,
          "wrapped, after the round trip: still refused");
    int64_t plain = MtpDrafter::held_from(0, 0, cells, ring, pages, ps);
    plain = MtpDrafter::held_from(plain, cells, at, ring, pages, ps);
    const MtpDrafter::StoreSpan direct = MtpDrafter::store_span(cells, plain, ps, window, ring);
    const MtpDrafter::StoreSpan trip = MtpDrafter::store_span(cells, round_trip(plain, true), ps, window, ring);
    check(direct.ok && trip.ok && trip.first == direct.first, "no wrap: held after the round trip, the same pages copied");
    check(!MtpDrafter::store_span(cells, round_trip(plain, false), ps, window, ring).ok,
          "an image that does not know its held cells: refused");
    check(MtpDrafter::image_held_from(plain, false, n_at, ring, ps) == plain, "an image of the working state: its own");
    // no draft window: the drafts read from cell 0, so a source must hold every cell
    check(!MtpDrafter::store_span(cells, MtpDrafter::restored_held_from(-1, at), ps, 0, pages).ok,
          "no window, an image that does not know its held cells: refused");
    s = MtpDrafter::store_span(cells, MtpDrafter::restored_held_from(0, at), ps, 0, pages);
    check(s.ok && s.first == 0, "no window, an image that holds every cell: all of them");
    check(!MtpDrafter::store_span(cells, 64, ps, 0, pages).ok, "no window, a source that lost its first cells: refused");
    // the store that holds every page never loses one
    check(MtpDrafter::held_from(0, 0, cells + 100000, pages, pages, ps) == 0, "a store of every page: held from cell 0");
    // the bounce's first row: a chunk wholly before the window is skipped whole, one inside it is copied from its start,
    // and a straddling chunk starts at a whole prefill group, never past the window's first row
    constexpr int64_t G = 64;
    check(basalt::core::split_bounce_first_row(1000, 0, 256, G) == 256, "a chunk wholly before the window: r0 = T");
    check(basalt::core::split_bounce_first_row(100, 1000, 256, G) == 0, "a chunk wholly inside the window: r0 = 0");
    check(basalt::core::split_bounce_first_row(1000, 1000, 256, G) == 0, "a chunk starting at the window's first row: r0 = 0");
    const int64_t r = basalt::core::split_bounce_first_row(150, 0, 256, G);
    check(r == 128 && r % G == 0 && r <= 150, "a straddling chunk: a whole group, never past first_needed - p0");

    const int64_t page = basalt::kernels::qsa_real_shapes().page_size;
    constexpr int64_t group = basalt::kernels::kVerifySegMaxT;
    constexpr int64_t reach = window + 64;
    check(page == 4, "production draft page size");
    check(MtpDrafter::prompt_first_needed(cells, 0) == 0 &&
          MtpDrafter::prompt_first_needed(reach - 1, window) == 0 &&
          MtpDrafter::prompt_first_needed(reach, window) == 0 &&
          MtpDrafter::prompt_first_needed(reach + 1, window) == 1, "prompt trimming starts just beyond the draft reach");
    // the first needed cell is one prefill group past the bounce start (page + group on the page grid)
    const int64_t end = reach + page + group;
    const int64_t first = MtpDrafter::prompt_first_needed(end, window);
    const int64_t keep = reach / page;
    const int64_t held = MtpDrafter::held_from(0, 0, end, keep, keep + 4, page);
    s = MtpDrafter::store_span(end, held, page, window, keep);
    check(first == held && s.ok && s.first == first / page, "the first needed cell is on the oldest retained page");
    check(!MtpDrafter::store_span(end, held + 1, page, window, keep).ok, "losing the first needed cell refuses the copy");
    // If the window starts mid-page, copying that page still requires every cell from the start of the window.
    for (int64_t offset = 1; offset < page; ++offset) {
        const auto partial = MtpDrafter::store_span(end + offset, first + offset, page, window, keep + 1);
        check(partial.ok && partial.first == first / page, "a partly held first page still covers the window");
        check(!MtpDrafter::store_span(end + offset, first + offset + 1, page, window, keep + 1).ok,
              "a missing first cell matters even when both starts share a page");
        const auto oldest = MtpDrafter::held_from(held, end, end + offset, keep, keep + 4, page);
        check(oldest == first + page && !MtpDrafter::store_span(end + offset, oldest, page, window, keep).ok,
              "writing a partial last page evicts a whole first page");
    }
    using basalt::core::split_bounce_first_row;
    check(split_bounce_first_row(0, page, 2 * group, group) == 0, "catch-up keeps every group");
    check(split_bounce_first_row(first, page, group, group) == group, "a group ending at the boundary is skipped");
    check(split_bounce_first_row(first - 1, page, group, group) == 0, "a group crossing the boundary is kept");
    const int64_t skip = split_bounce_first_row(first + 1, page, group + 3, group);
    check(skip == group && MtpDrafter::held_from(end, page + skip, page + group + 3, keep, keep, page) == first,
          "a partial last group is held from its start");

    MtpDrafter mtp;
    std::string err;
    check(mtp.prefill_store(0, nullptr, nullptr, 0, page, err) &&
          mtp.prefill_store(0, nullptr, nullptr, group - 1, page, err, first) && err.empty(),
          "empty and fully trimmed chunks need no residual or token rows");
    basalt::prefill::Prefill sp;
    check(!sp.draft_kv(mtp, -1, 0, nullptr, nullptr, 63, 0, err) && err.empty(),
          "an ineligible writer declines before trying to select an invalid store");
    basalt::core::QsaState* state = nullptr;
    check(!mtp.kv_state_for_store(-1, state, err) && !err.empty() && !state, "a store selection error reaches the writer");
    std::printf("mtp_store_span_test: %s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
