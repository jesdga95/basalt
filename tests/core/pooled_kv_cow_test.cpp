// Host tests for core::PooledKv VMM copy-on-write prefix sharing: granule boundary splits, lagging-tail
// (MTP) share/write bounds, write-privatization & stale-tail trimming, and exact physical KvPool + KvReservoir
// conservation across multi-slot sharing, rewinds, resets, shorter re-shares, partial OOM, and randomized stress.
#include "basalt/core/kv_pool.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv_cow.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int fails = 0;
int checks = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGran = 2 * kMiB;

// Host-side physical-granule simulator mirroring ElasticArray + PooledKv + SharedKvPool + KvReservoir semantics.
struct SimPool {
    basalt::core::KvPool pool;
    basalt::core::KvReservoir reservoir;
    uint64_t next_handle = 1;
    uint64_t live_handles = 0;
    int oom_after = -1;   // when >= 0, fail new allocations once counter hits 0

    basalt::core::PageSource source() {
        return {
            [this](uint64_t, bool* oom) -> unsigned long long {
                if (oom) *oom = false;
                if (oom_after == 0) {
                    if (oom) *oom = true;
                    return 0;
                }
                if (oom_after > 0) --oom_after;
                ++live_handles;
                return next_handle++;
            },
            [this](unsigned long long) {
                if (live_handles > 0) --live_handles;
            },
        };
    }

    bool init(uint64_t budget_bytes, uint64_t floor_bytes = 0) {
        pool.set_budget(budget_bytes);
        std::string err;
        if (floor_bytes > 0) return reservoir.hold(floor_bytes, kGran, source(), err);
        return reservoir.open(kGran, source());
    }
};

struct SimPage {
    unsigned long long handle = 0;
    basalt::core::KvReservoir* res = nullptr;
    std::vector<uint8_t> data;
    SimPage(unsigned long long h, basalt::core::KvReservoir* r, size_t n) : handle(h), res(r), data(n, 0) {}
    ~SimPage() {
        if (handle && res) res->give(handle);
    }
};

struct SimExtent {
    uint64_t off = 0;
    uint64_t bytes = 0;
    std::shared_ptr<SimPage> page;
    bool read_only = false;
};

struct SimSlot {
    uint64_t cell_bytes = 0;
    uint64_t capacity = 0;
    uint64_t fixed_bytes = 0;
    uint64_t unmapped = 0;
    uint64_t unmapped_held = 0;
    int64_t backed = 0;
    bool shareable = true;
    bool fixed_backed = false;
    std::vector<SimExtent> cells;
    std::shared_ptr<SimPage> fixed_page;
    uint64_t read_only_end = 0;

    void recompute_ro() {
        uint64_t hi = 0;
        for (const auto& e : cells)
            if (e.read_only) hi = std::max(hi, e.off + e.bytes);
        read_only_end = hi;
    }

    uint64_t cells_backed_bytes() const { return cells.size() * kGran; }

    uint64_t growth(int64_t positions) const {
        uint64_t n = unmapped_held == 0 && positions > 0 ? unmapped : 0;
        if (positions > 0 && !fixed_backed && fixed_bytes > 0) n += kGran;
        const uint64_t want = basalt::core::pooled_kv_span_bytes(cell_bytes, positions, capacity);
        const uint64_t span = want == 0 ? 0 : ((want + kGran - 1) / kGran) * kGran;
        if (span > cells_backed_bytes()) n += span - cells_backed_bytes();
        return n;
    }

    uint64_t pool_held() const {
        uint64_t n = unmapped_held;
        for (const auto& e : cells)
            if (e.page && e.page.use_count() == 1) n += e.bytes;
        if (fixed_page && fixed_page.use_count() == 1) n += kGran;
        return n;
    }

    uint64_t privatize_bytes(int64_t pos, int64_t end = INT64_MAX) const {
        const uint64_t stop = basalt::core::pooled_kv_span_bytes(cell_bytes, end, capacity);
        const uint64_t off = basalt::core::pooled_kv_span_bytes(cell_bytes, pos, capacity);
        if (off >= read_only_end) return 0;
        uint64_t b = 0;
        for (const auto& e : cells)
            if (e.off < stop && e.off + e.bytes > off && e.read_only && e.page && e.page.use_count() > 1) b += e.bytes;
        return b;
    }

    uint64_t unique_bytes(std::unordered_set<unsigned long long>& seen) const {
        uint64_t b = 0;
        for (const auto& e : cells)
            if (e.page && seen.insert(e.page->handle).second) b += e.bytes;
        if (fixed_page && seen.insert(fixed_page->handle).second) b += kGran;
        return b;
    }

    bool back(int64_t positions, SimPool& sp) {
        if (positions <= backed) return true;
        const uint64_t extra = unmapped_held == 0 ? unmapped : 0;
        const uint64_t grow = growth(positions);
        if (!sp.pool.take(grow)) return false;
        const size_t prev_cells = cells.size();
        const bool prev_fixed = fixed_backed;
        uint64_t got = 0;
        bool ok = true;
        const uint64_t want = basalt::core::pooled_kv_span_bytes(cell_bytes, positions, capacity);
        const size_t need_pages = (size_t) ((want + kGran - 1) / kGran);
        while (cells.size() < need_pages) {
            bool oom = false;
            const unsigned long long h = sp.reservoir.take(&oom);
            if (!h) { ok = false; break; }
            cells.push_back({(uint64_t) cells.size() * kGran, kGran, std::make_shared<SimPage>(h, &sp.reservoir, 64), false});
            got += kGran;
        }
        if (ok && fixed_bytes > 0 && !fixed_backed) {
            bool oom = false;
            const unsigned long long h = sp.reservoir.take(&oom);
            if (!h) {
                ok = false;
            } else {
                fixed_page = std::make_shared<SimPage>(h, &sp.reservoir, 64);
                fixed_backed = true;
                got += kGran;
            }
        }
        basalt::core::pooled_kv_cow_pool_reconcile(sp.pool, grow, got + extra, 0);
        if (!ok) {
            uint64_t undone = 0;
            while (cells.size() > prev_cells) {
                if (cells.back().page.use_count() == 1) undone += kGran;
                cells.pop_back();
            }
            if (fixed_backed && !prev_fixed) {
                if (fixed_page.use_count() == 1) undone += kGran;
                fixed_page.reset();
                fixed_backed = false;
            }
            sp.pool.give(undone + extra);
            return false;
        }
        unmapped_held += extra;
        backed = positions;
        return true;
    }

    void trim(int64_t positions, SimPool& sp) {
        if (positions < 0) positions = 0;
        const uint64_t keep_b = basalt::core::pooled_kv_span_bytes(cell_bytes, positions, capacity);
        uint64_t freed = 0;
        while (!cells.empty() && cells.back().off >= keep_b) {
            if (cells.back().page && cells.back().page.use_count() == 1) freed += cells.back().bytes;
            cells.pop_back();
        }
        if (positions == 0) {
            if (fixed_page) {
                if (fixed_page.use_count() == 1) freed += kGran;
                fixed_page.reset();
                fixed_backed = false;
            }
            freed += unmapped_held;
            unmapped_held = 0;
        }
        if (freed > 0) sp.pool.give(freed);
        backed = std::min(backed, positions);
        recompute_ro();
    }

    uint64_t share_prefix_from(SimSlot& src, int64_t positions, SimPool& sp) {
        if (this == &src || positions < 0) return 0;
        const auto span = basalt::core::pooled_kv_prefix_span(cell_bytes, positions, positions, capacity, kGran,
                                                              shareable && src.shareable);
        const size_t share_pages = std::min<size_t>((size_t) (span.share_bytes / kGran), src.cells.size());
        const uint64_t shared_b = (uint64_t) share_pages * kGran;
        uint64_t freed = 0;
        for (size_t i = 0; i < share_pages; ++i) {
            if (i < cells.size()) {
                if (cells[i].page != src.cells[i].page) {
                    if (cells[i].page && cells[i].page.use_count() == 1) freed += cells[i].bytes;
                    cells[i].page = src.cells[i].page;
                }
                cells[i].read_only = true;
            } else {
                cells.push_back({(uint64_t) i * kGran, kGran, src.cells[i].page, true});
            }
            src.cells[i].read_only = true;
        }
        src.recompute_ro();
        recompute_ro();
        if (read_only_end > shared_b) {
            while (!cells.empty() && cells.back().off >= shared_b) {
                if (cells.back().page && cells.back().page.use_count() == 1) freed += cells.back().bytes;
                cells.pop_back();
            }
            recompute_ro();
            backed = std::min<int64_t>(backed, (int64_t) (cells_backed_bytes() / cell_bytes));
        }
        if (freed > 0) sp.pool.give(freed);
        return shared_b;
    }

    void trim_read_only(int64_t keep_pos, SimPool& sp) {
        if (read_only_end == 0) return;
        if (keep_pos <= 0) { trim(0, sp); return; }
        const auto b = basalt::core::pooled_kv_write_bounds(cell_bytes, keep_pos, keep_pos, capacity, kGran, read_only_end);
        if (!b.needs_trim_tail) return;
        uint64_t freed = 0;
        while (!cells.empty() && cells.back().off >= b.keep_byte) {
            if (cells.back().page && cells.back().page.use_count() == 1) freed += cells.back().bytes;
            cells.pop_back();
        }
        if (freed > 0) sp.pool.give(freed);
        backed = std::min<int64_t>(backed, (int64_t) (cells_backed_bytes() / cell_bytes));
        recompute_ro();
    }

    bool privatize_from(int64_t write_pos, SimPool& sp, int64_t end = INT64_MAX) {
        const uint64_t stop = basalt::core::pooled_kv_span_bytes(cell_bytes, end, capacity);
        const uint64_t off = basalt::core::pooled_kv_span_bytes(cell_bytes, write_pos, capacity);
        if (off >= read_only_end) return true;
        const uint64_t need = privatize_bytes(write_pos, end);
        if (need > 0 && !sp.pool.take(need)) return false;
        uint64_t alloc_b = 0;
        bool ok = true;
        for (auto& e : cells) {
            if (e.off >= stop || e.off + e.bytes <= off || !e.read_only) continue;
            if (e.page.use_count() == 1) {
                e.read_only = false;
                continue;
            }
            bool oom = false;
            const unsigned long long h = sp.reservoir.take(&oom);
            if (!h) { ok = false; break; }
            auto np = std::make_shared<SimPage>(h, &sp.reservoir, 64);
            np->data = e.page->data;
            e.page = std::move(np);
            e.read_only = false;
            alloc_b += kGran;
        }
        basalt::core::pooled_kv_cow_pool_reconcile(sp.pool, need, alloc_b, 0);
        recompute_ro();
        return ok;
    }

    // Asserts that writing at [write_pos, end_pos) never hits a read-only or unbacked granule.
    bool write_cells(int64_t write_pos, int64_t end_pos, uint8_t tag) {
        if (write_pos >= end_pos) return true;
        const uint64_t lo = basalt::core::pooled_kv_span_bytes(cell_bytes, write_pos, capacity);
        const uint64_t hi = basalt::core::pooled_kv_span_bytes(cell_bytes, end_pos, capacity);
        for (uint64_t off = (lo / kGran) * kGran; off < hi; off += kGran) {
            const size_t idx = (size_t) (off / kGran);
            if (idx >= cells.size() || !cells[idx].page || cells[idx].read_only) return false;
            if (cells[idx].page.use_count() != 1) return false;   // writing into a shared page would corrupt sibling!
            cells[idx].page->data[0] = tag;
        }
        return true;
    }
};

// Exact physical conservation check across all slots in a pool.
void check_conservation(const SimPool& sp, const std::vector<SimSlot>& slots, const char* where) {
    std::unordered_set<unsigned long long> seen;
    uint64_t phys_pages_bytes = 0;
    uint64_t unmapped_total = 0;
    for (const auto& s : slots) {
        phys_pages_bytes += s.unique_bytes(seen);
        unmapped_total += s.unmapped_held;
    }
    const uint64_t expected_taken = phys_pages_bytes + unmapped_total;
    if (sp.pool.taken() != expected_taken) {
        std::printf("FAIL conservation (%s): pool.taken=%llu expected=%llu (phys=%llu unmapped=%llu)\n",
                    where, (unsigned long long) sp.pool.taken(), (unsigned long long) expected_taken,
                    (unsigned long long) phys_pages_bytes, (unsigned long long) unmapped_total);
        ++fails;
    } else {
        ++checks;
    }
    const uint64_t expected_owned = std::max(sp.reservoir.floor_pages(), (uint64_t) seen.size());
    if (sp.reservoir.owned_pages() != expected_owned ||
        sp.reservoir.free_pages() != expected_owned - (uint64_t) seen.size() ||
        sp.live_handles != expected_owned) {
        std::printf("FAIL reservoir (%s): owned=%llu free=%llu live=%llu expected_live=%llu\n",
                    where, (unsigned long long) sp.reservoir.owned_pages(),
                    (unsigned long long) sp.reservoir.free_pages(), (unsigned long long) sp.live_handles,
                    (unsigned long long) expected_owned);
        ++fails;
    } else {
        ++checks;
    }
}

}  // namespace

int main() {
    using namespace basalt::core;

    // 1. pooled_kv_prefix_span: aligned, unaligned, sub-granule, non-shareable fallback, MTP lag, overflow clamp.
    {
        const auto s0 = pooled_kv_prefix_span(16384, 0, 0, 1ull << 30, kGran, true);
        check(s0.total_bytes == 0 && s0.share_bytes == 0 && s0.tail_bytes == 0, "zero positions yields empty span");

        const auto exact = pooled_kv_prefix_span(16384, 256, 256, 1ull << 30, kGran, true);
        check(exact.total_bytes == 2 * kGran && exact.share_bytes == 2 * kGran && exact.tail_bytes == 0,
              "exact granule multiple shares 100% with zero D2D tail");

        const auto unaligned = pooled_kv_prefix_span(16384, 300, 300, 1ull << 30, kGran, true);
        check(unaligned.total_bytes == 300 * 16384ull && unaligned.share_bytes == 2 * kGran &&
                  unaligned.tail_offset == 2 * kGran && unaligned.tail_bytes == 44 * 16384ull,
              "unaligned prefix shares complete granules and copies partial tail");

        const auto sub = pooled_kv_prefix_span(16384, 127, 127, 1ull << 30, kGran, true);
        check(sub.share_bytes == 0 && sub.tail_offset == 0 && sub.tail_bytes == 127 * 16384ull,
              "sub-granule prefix shares 0 and copies full prefix");

        const auto fallback = pooled_kv_prefix_span(16384, 300, 300, 1ull << 30, kGran, false);
        check(fallback.share_bytes == 0 && fallback.tail_offset == 0 && fallback.tail_bytes == 300 * 16384ull,
              "non-shareable / host-VMM / plain fallback copies full prefix");

        // Unaligned Mistral 5-like cell stride (28688 B does not divide 2 MiB: 73 * 28688 < 2 MiB < 74 * 28688).
        constexpr uint64_t kCs = 28688;
        const auto mtp_edge = pooled_kv_prefix_span(kCs, 74, 73, 1ull << 30, kGran, true);
        check(mtp_edge.total_bytes == 74 * kCs && mtp_edge.share_bytes == 0 && mtp_edge.tail_bytes == 74 * kCs,
              "MTP cell 73 straddling granule 0 blocks sharing granule 0");

        const auto mtp_multi = pooled_kv_prefix_span(kCs, 200, 199, 1ull << 30, kGran, true);
        check(mtp_multi.share_bytes == 2 * kGran && mtp_multi.tail_offset == 2 * kGran &&
                  mtp_multi.tail_bytes == 200 * kCs - 2 * kGran,
              "MTP 200-cell prefix shares 2 full granules and copies tail including cell 199");

        // Overflow safety.
        const uint64_t cap = 16 * kGran;
        const auto clamped = pooled_kv_prefix_span(kCs, std::numeric_limits<int64_t>::max(),
                                                   std::numeric_limits<int64_t>::max(), cap, kGran, true);
        check(clamped.total_bytes == cap && clamped.share_bytes == cap && clamped.tail_bytes == 0,
              "huge position count clamps safely to capacity without overflow");
    }

    // 2. pooled_kv_write_bounds: append, mid-granule rewind, exact granule rewind, MTP boundary, reset to 0.
    {
        constexpr uint64_t kCs = 16384;   // 128 cells per 2 MiB granule
        constexpr uint64_t kCap = 32 * kGran;
        const uint64_t ro = 4 * kGran;    // 512 cells shared RO

        const auto append = pooled_kv_write_bounds(kCs, 512, 512, kCap, kGran, ro);
        check(!append.needs_trim_tail && !append.needs_privatize, "append at read_only_end is O(1) no-op");

        const auto mid_last = pooled_kv_write_bounds(kCs, 400, 400, kCap, kGran, ro);
        check(!mid_last.needs_trim_tail && mid_last.needs_privatize && mid_last.trim_boundary == 4 * kGran,
              "rewind inside last RO granule needs COW only");

        const auto mid_early = pooled_kv_write_bounds(kCs, 150, 150, kCap, kGran, ro);
        check(mid_early.needs_trim_tail && mid_early.needs_privatize && mid_early.trim_boundary == 2 * kGran,
              "rewind into granule 1 trims dead granules 2..3 and COW-copies only granule 1");

        const auto exact_cut = pooled_kv_write_bounds(kCs, 256, 256, kCap, kGran, ro);
        check(exact_cut.needs_trim_tail && !exact_cut.needs_privatize && exact_cut.trim_boundary == 2 * kGran,
              "rewind to exact granule boundary without MTP trims dead tail with zero COW copy");

        const auto mtp_exact_cut = pooled_kv_write_bounds(kCs, 256, 257, kCap, kGran, ro);
        check(mtp_exact_cut.needs_trim_tail && mtp_exact_cut.needs_privatize && mtp_exact_cut.trim_boundary == 3 * kGran,
              "MTP write at exact granule boundary keeps granule 2 (preserving SDSA cell 256) and trims granule 3");

        const auto reset0 = pooled_kv_write_bounds(kCs, 0, 0, kCap, kGran, ro);
        check(reset0.needs_trim_tail && !reset0.needs_privatize && reset0.trim_boundary == 0,
              "reset at pos 0 drops all RO granules with zero COW copy");
    }

    // 3. Lagging-tail (MTP) share and write position helpers.
    {
        check(pooled_kv_share_positions(100, false, 100, 0, 0) == 100, "no MTP shares full positions");
        check(pooled_kv_share_positions(100, true, 100, 0, 99) == 99, "settled MTP excludes cell pos - 1");
        check(pooled_kv_share_positions(1, true, 1, 0, 0) == 0, "MTP with 1 position shares 0");
        check(pooled_kv_share_positions(104, true, 100, 4, 99) == 99,
              "unsettled MTP window excludes unsettled mtp_next..pos");
        check(pooled_kv_share_positions(104, true, 100, 4, 101) == 101,
              "unsettled MTP window respects advanced mtp_next");
        check(pooled_kv_write_pos(100, false, 100, 0, 0) == 100, "no MTP writes from pos");
        check(pooled_kv_write_pos(100, true, 100, 0, 99) == 99, "settled MTP writes from pos - 1");
        check(pooled_kv_write_pos(104, true, 100, 4, 99) == 99, "unsettled MTP window writes from win_pos - 1");
        check(pooled_kv_write_pos(0, true, 100, 4, 99) == 0, "pos 0 writes from 0");
    }

    // 4. Pool reconciliation helper edge cases.
    {
        KvPool p;
        p.set_budget(20 * kGran);
        check(p.take(6 * kGran), "reserve 6 granules");
        pooled_kv_cow_pool_reconcile(p, 6 * kGran, 2 * kGran, 0);
        check(p.taken() == 2 * kGran, "partial OOM returns unused 4 granules");
        check(p.take(4 * kGran), "reserve 4 granules");
        pooled_kv_cow_pool_reconcile(p, 4 * kGran, 1 * kGran, 3 * kGran);
        check(p.taken() == 0, "fatal release_mappings credits freed private granules without underflow");
    }

    {
        SimPool sp;
        check(sp.init(4 * kGran), "four-page pool");
        std::vector<SimSlot> slots(2);
        for (auto& s : slots) {
            s.cell_bytes = kGran / 4;
            s.capacity = 4 * kGran;
        }
        auto& src = slots[0];
        auto& dst = slots[1];
        check(src.back(16, sp) && src.write_cells(0, 16, 19) && dst.share_prefix_from(src, 16, sp) == 4 * kGran &&
              dst.back(16, sp), "two slots share four pages with no free pool space");
        check(!dst.privatize_from(5, sp, 6) && !dst.privatize_from(0, sp, 1) &&
              dst.backed == 16 && dst.cells.size() == 4 && dst.cells[3].page == src.cells[3].page,
              "refused rewind and reset retain the old prefix and suffix");
        check_conservation(sp, slots, "refused rewind");
        sp.pool.set_budget(5 * kGran);
        sp.oom_after = 0;
        check(!dst.privatize_from(5, sp, 6) && dst.backed == 16 && sp.pool.free() == kGran,
              "physical allocation failure retains tail and refunds reservation");
        sp.oom_after = -1;
        check(dst.privatize_from(5, sp, 6) && dst.cells.size() == 4, "retry copies only the touched page");
        dst.trim_read_only(6, sp);
        check(dst.write_cells(5, 6, 42) && src.cells[1].page->data[0] == 19 && src.cells[3].page->data[0] == 19,
              "rewound write leaves sibling unchanged");
        check_conservation(sp, slots, "successful retry");
    }

    // 5. Multi-slot COW lifecycle + exact KvPool / KvReservoir conservation + fits_after + unique_bytes.
    {
        SimPool sp;
        check(sp.init(16 * kGran, 6 * kGran), "init pool (budget 16g, floor 6g)");
        constexpr uint64_t kCs = 28688;
        constexpr uint64_t kCap = 16 * kGran;
        std::vector<SimSlot> slots(3);
        for (auto& s : slots) {
            s.cell_bytes = kCs;
            s.capacity = kCap;
            s.fixed_bytes = kGran;
            s.unmapped = kGran;
        }

        // Slot 0 backs 300 positions (~4.10 granules -> 5 cell granules + 1 fixed + 1 unmapped = 7 granules).
        check(slots[0].back(300, sp), "slot 0 backs 300 positions");
        check(slots[0].write_cells(0, 300, 0x11), "slot 0 writes initial prefix");
        check(sp.pool.taken() == 7 * kGran, "slot 0 takes 7 granules");
        check_conservation(sp, slots, "after slot 0 back");

        // Slot 1 copies 300 positions (MTP-safe share_pos = 299 -> 299 * 28688 = 8,577,712 -> 4 full granules shared!).
        const int64_t share_pos = pooled_kv_share_positions(300, true, 300, 0, 299);
        const uint64_t shared = slots[1].share_prefix_from(slots[0], share_pos, sp);
        check(shared == 4 * kGran, "slot 1 shares 4 complete granules with zero new VRAM");
        check(slots[1].growth(300) == 3 * kGran, "slot 1 growth only charges 1 tail + 1 fixed + 1 unmapped");
        check(slots[1].back(300, sp), "slot 1 backs unshared tail + fixed");
        check(sp.pool.taken() == 10 * kGran, "2 slots hold 10 physical granules instead of 14");
        check_conservation(sp, slots, "after slot 1 share + back");

        // Deduplicated unique_bytes matches true physical VRAM (4 shared + 2 private tails + 2 fixed = 8 pages).
        {
            std::unordered_set<unsigned long long> seen;
            const uint64_t u0 = slots[0].unique_bytes(seen);
            const uint64_t u1 = slots[1].unique_bytes(seen);
            check(u0 == 6 * kGran && u1 == 2 * kGran && u0 + u1 == 8 * kGran,
                  "unique_bytes deduplicates 4 shared granules across slots");
        }

        // fits_after: slot 0 pool_held excludes the 4 shared granules (holds only 1 private tail + 1 fixed + 1 unmapped = 3g).
        check(slots[0].pool_held() == 3 * kGran && slots[1].pool_held() == 3 * kGran,
              "pool_held excludes shared granules on both peers");
        {
            const KvCardNeed need_fit{9 * kGran, sp.pool.free(), slots[0].pool_held()};
            const KvCardNeed need_short{10 * kGran, sp.pool.free(), slots[0].pool_held()};
            check(kv_pool_fits_after(&need_fit, 1) == 1 && kv_pool_fits_after(&need_short, 1) == 0,
                  "fits_after accurately bounds reclaimable bytes while sibling pins shared prefix");
        }

        // Normal forward continuation at pos 300 (MTP writes 299, SDSA writes 300): ZERO COW!
        const int64_t wpos_fwd = pooled_kv_write_pos(300, true, 300, 0, 299);
        check(slots[0].privatize_bytes(wpos_fwd) == 0 && slots[1].privatize_bytes(wpos_fwd) == 0,
              "MTP continuation at pos 300 needs zero COW on both peers");
        check(slots[0].back(320, sp) && slots[1].back(320, sp), "both peers append past shared prefix");
        check(slots[0].write_cells(299, 320, 0x22) && slots[1].write_cells(299, 320, 0x33),
              "both peers write continuation safely without touching shared granules");
        check_conservation(sp, slots, "after forward continuation");

        // Slot 2 shares 300 positions too (3-way share of granules 0..3).
        check(slots[2].share_prefix_from(slots[0], share_pos, sp) == 4 * kGran, "3-way share of 4 granules");
        check(slots[2].back(300, sp), "slot 2 backs tail + fixed");
        check_conservation(sp, slots, "after 3-way share");

        // Slot 1 rewinds to pos 100 (mid granule 1): trims dead RO granules 2..3 (0 COW!), COW-copies ONLY granule 1!
        const int64_t wpos_rw = pooled_kv_write_pos(100, true, 0, 0, 99);
        slots[1].trim_read_only(100, sp);
        check(slots[1].privatize_bytes(wpos_rw) == kGran, "rewind to pos 100 only COW-copies boundary granule 1");
        check(slots[1].privatize_from(wpos_rw, sp), "slot 1 privatizes granule 1");
        check(slots[1].read_only_end == kGran, "granule 0 stays shared while granule 1 becomes private");
        check(slots[1].back(120, sp) && slots[1].write_cells(wpos_rw, 120, 0x44),
              "slot 1 writes rewound branch safely");
        check(slots[0].cells[1].page->data[0] == 0x11 && slots[2].cells[1].page->data[0] == 0x11,
              "siblings 0 and 2 remain 100% untouched after slot 1 COW write");
        check_conservation(sp, slots, "after slot 1 rewind COW");

        // Partial OOM during privatize_from: slot 2 tries to privatize 4 granules with only 2 allocatable pages left.
        sp.oom_after = 2;
        check(!slots[2].privatize_from(0, sp), "privatize_from fails cleanly on mid-loop OOM");
        sp.oom_after = -1;
        check_conservation(sp, slots, "after partial OOM in privatize_from");

        // Source slot 0 trims to 0 while slot 2 still holds granules 2..3 and slot 1 holds granule 0.
        slots[0].trim(0, sp);
        check_conservation(sp, slots, "after source trim(0)");

        // Slot 2 is now sole owner of granules 2..3 (and shares granule 0..1? granule 1 was already privatized by slot 1 & 2!).
        const uint64_t taken_before_flip = sp.pool.taken();
        check(slots[2].privatize_bytes(160) == 0, "sole-owner granules require 0 COW bytes");
        check(slots[2].privatize_from(160, sp) && sp.pool.taken() == taken_before_flip,
              "sole-owner flip allocates zero pool bytes");
        check_conservation(sp, slots, "after sole-owner flip");

        // Shorter re-share over a longer stale read-only prefix frees replaced private & stale RO tail cleanly.
        check(slots[0].back(100, sp), "slot 0 backs shorter 100-pos prefix (1 full granule)");
        const uint64_t short_sh = slots[1].share_prefix_from(slots[0], 99, sp);
        check(short_sh == kGran, "shorter re-share replaces granule 0");
        check_conservation(sp, slots, "after shorter re-share");

        for (auto& s : slots) s.trim(0, sp);
        check(sp.pool.taken() == 0, "pool returns to 0 taken when all slots trim(0)");
        check_conservation(sp, slots, "all trimmed");
    }

    // 6. Randomized 5,000-step stress test of multi-slot share / back / rewind / reset / trim / OOM conservation.
    {
        SimPool sp;
        check(sp.init(24 * kGran, 8 * kGran), "stress init");
        std::vector<SimSlot> slots(4);
        for (auto& s : slots) {
            s.cell_bytes = 28688;
            s.capacity = 12 * kGran;
            s.fixed_bytes = kGran;
            s.unmapped = kGran;
        }
        uint64_t rng = 0x9e3779b97f4a7c15ull;
        const auto next = [&] {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 2685821657736338717ull;
        };
        for (int step = 0; step < 5000; ++step) {
            const size_t a = (size_t) (next() % slots.size());
            const int op = (int) (next() % 6);
            if (op == 0) {   // grow
                const int64_t target = (int64_t) (1 + next() % 600);
                (void) slots[a].back(target, sp);
            } else if (op == 1) {   // share from another backed slot
                const size_t b = (size_t) (next() % slots.size());
                if (a != b && slots[b].backed > 0) {
                    const int64_t pos = (int64_t) (next() % (uint64_t) (slots[b].backed + 1));
                    const int64_t sp_pos = pooled_kv_share_positions(pos, (step & 1) != 0, pos, 0, pos > 0 ? pos - 1 : 0);
                    (void) slots[a].share_prefix_from(slots[b], sp_pos, sp);
                    if (!slots[a].back(std::max<int64_t>(pos, 1), sp) && slots[a].backed == 0) slots[a].trim(0, sp);
                }
            } else if (op == 2) {   // rewind + privatize + write
                const int64_t pos = (int64_t) (next() % 500);
                const bool mtp = (step & 1) != 0;
                const int64_t wpos = pooled_kv_write_pos(pos, mtp, pos, 0, pos > 0 ? pos - 1 : 0);
                slots[a].trim_read_only(pos, sp);
                if (slots[a].privatize_from(wpos, sp) && slots[a].back(pos + 4, sp)) {
                    if (!slots[a].write_cells(wpos, pos + 4, (uint8_t) (step & 0xff))) {
                        check(false, "stress write hit read-only or shared granule");
                        break;
                    }
                }
            } else if (op == 3) {   // partial or full trim
                const int64_t keep = (step % 3 == 0) ? 0 : (int64_t) (next() % 400);
                slots[a].trim(keep, sp);
            } else if (op == 4) {   // reset to 0 via trim_read_only(0)
                slots[a].trim_read_only(0, sp);
            } else {                // injected OOM on back or privatize
                sp.oom_after = (int) (next() % 3);
                if (next() & 1) (void) slots[a].back((int64_t) (1 + next() % 600), sp);
                else (void) slots[a].privatize_from((int64_t) (next() % 300), sp);
                sp.oom_after = -1;
            }
            if ((step & 63) == 0) check_conservation(sp, slots, "stress checkpoint");
        }
        for (auto& s : slots) s.trim(0, sp);
        check(sp.pool.taken() == 0, "stress final pool.taken == 0");
        check_conservation(sp, slots, "stress final");
    }

    if (fails == 0) std::printf("pooled_kv_cow_test: %d checks passed\n", checks);
    return fails == 0 ? 0 : 1;
}
