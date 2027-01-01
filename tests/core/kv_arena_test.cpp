// The elastic KV pools (kv_arena.hpp).  Mapping backs whole pages of every array, zeroed; unmapping gives the VRAM
// back and keeps the cells below the cut exactly as they were; the addresses never move.  With the card's reservoir
// (a KV floor, --kv-pool full|N) the cells, bytes and cuts are the same and the floor's pages never leave the process.
// Needs a CUDA device with virtual memory management (exits 77 without one: the arena then allocates whole and gives
// nothing back).
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

size_t free_vram() {
    size_t f = 0, t = 0;
    basalt::core::gpu_mem_info(&f, &t);
    return f;
}

// Drivers that charge allocations against a system commit limit may retire released virtual memory asynchronously.
size_t wait_for_freed(size_t before, size_t want, size_t tol) {
    size_t freed = 0;
    for (int i = 0; i <= 160; ++i) {
        const size_t cur = free_vram();
        freed = cur > before ? cur - before : 0;
        if (freed + tol >= want) return freed;
        if (i < 160) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return freed;
}

// every byte of the first `bytes` of `p` equals `v`
bool all(const uint8_t* p, uint64_t bytes, uint8_t v) {
    std::vector<uint8_t> h((size_t) bytes);
    if (cudaMemcpy(h.data(), p, (size_t) bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    for (const uint8_t x : h)
        if (x != v) return false;
    return true;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    // INT8 geometry of one QSA layer: per page of 64 cells, 4 KV heads x 128 codes (K, V) and 2 scales each (K, V)
    constexpr int64_t kPage = 64, kPages = 4096;
    const std::vector<uint64_t> page_bytes = {kPage * 4 * 128, kPage * 4 * 128, kPage * 4 * 2 * 2, kPage * 4 * 2 * 2};
    basalt::core::KvArena a;
    std::string err;
    if (!a.open(page_bytes, kPages, kPage, err)) return fail("open", err);
    if (a.flat()) {
        std::puts("no virtual memory management: the arena allocates whole, skipped");
        return 77;
    }
    if (a.cells() != 0 || a.mapped_bytes() != 0 || a.max_cells() != kPages * kPage) return fail("open sizes");
    std::vector<uint8_t*> base;
    for (size_t i = 0; i < page_bytes.size(); ++i) base.push_back(a.array(i));
    // back 10000 cells: whole pages, and whole granules of each array
    if (!a.map(10000, err)) return fail("map", err);
    if (a.cells() < 10000 || a.cells() % kPage != 0) return fail("map cells");
    if (a.grow_bytes(10000) != 0 || a.mapped_bytes() != a.bytes_for(10000)) return fail("map bytes");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t b = (uint64_t) a.cells() / kPage * page_bytes[i];
        if (!all(a.array(i), b, 0)) return fail("fresh pages are zero");
        if (cudaMemset(a.array(i), (int) (i + 1), (size_t) b) != cudaSuccess) return fail("write");
    }
    // back 200000 cells: the old cells kept, the new ones zero, the same addresses
    const int64_t c0 = a.cells();
    // On Linux UMA, cudaMemGetInfo includes unrelated host allocations. Check the arena's own mappings there.
    const bool unified = basalt::core::current_device_unified_memory();
    const bool shared_commit = unified && basalt::platform::available_commit().has_value();
    const bool measure_free = !unified || shared_commit;
    const uint64_t initial_bytes = a.mapped_bytes();
    const size_t before = measure_free ? free_vram() : 0;
    const uint64_t add = a.grow_bytes(200000);
    if (add == 0 || !a.map(200000, err) || a.cells() < 200000) return fail("map more", err);
    if (a.mapped_bytes() != initial_bytes + add) return fail("mapped growth");
    const size_t tol = shared_commit ? (16u << 20) : (4u << 20);
    const size_t taken_after = measure_free ? free_vram() : 0;
    if (measure_free && (before < taken_after || before - taken_after + tol < add)) return fail("VRAM taken");
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        if (a.array(i) != base[i]) return fail("address moved");
        const uint64_t b0 = (uint64_t) c0 / kPage * page_bytes[i], b1 = (uint64_t) 200000 / kPage * page_bytes[i];
        if (!all(a.array(i), b0, (uint8_t) (i + 1))) return fail("old cells kept");
        if (!all(a.array(i) + b0, b1 - b0 - page_bytes[i], 0)) return fail("new cells zero");
    }
    // give back down to 10000: the VRAM back, the first cells as they were
    const size_t mid = measure_free ? free_vram() : 0;
    if (!a.unmap(10000, err) || a.cells() != c0) return fail("unmap", err);
    if (a.mapped_bytes() != initial_bytes) return fail("mapped shrink");
    if (measure_free && wait_for_freed(mid, (size_t) add, tol) + tol < add) return fail("VRAM not given back");
    for (size_t i = 0; i < page_bytes.size(); ++i)
        if (!all(a.array(i), (uint64_t) c0 / kPage * page_bytes[i], (uint8_t) (i + 1))) return fail("kept after unmap");
    // to nothing, then the whole context
    if (!a.unmap(0, err) || a.cells() != 0 || a.mapped_bytes() != 0) return fail("unmap all", err);
    if (!a.map(a.max_cells(), err) || a.cells() != a.max_cells()) return fail("map all", err);
    a.close();
    if (a.valid()) return fail("close");

    // a row array with a tail (the indexer's pooled keys: a row per page and two spare rows) and a table filled from
    // the host (the rope tables) beside a cache array
    {
        constexpr uint64_t kRow = 512, kTab = 128;
        std::vector<uint8_t> table((size_t) (kPages * kTab));
        for (size_t i = 0; i < table.size(); ++i) table[i] = (uint8_t) (i * 7 + 3);
        basalt::core::KvArena b;
        if (!b.open({kPage * 64, kRow, kPage * kTab / 64}, kPages, kPage, err, {0, 2 * kRow, 0})) return fail("open tail", err);
        b.set_contents(2, table);
        if (!b.map(1, err) || b.cells() < kPage) return fail("map one page", err);
        // the first page and the spare rows past it are backed
        if (!all(b.array(1), 3 * kRow, 0)) return fail("rows with a tail");
        const int64_t want = 10000;
        if (!b.map(want, err) || b.cells() < want) return fail("map tail", err);
        const uint64_t pages = (uint64_t) b.cells() / kPage;
        if (!all(b.array(1), (pages + 2) * kRow, 0)) return fail("tail rows backed");
        std::vector<uint8_t> got((size_t) (pages * kPage * kTab / 64));
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table filled from the host");
        // given back and mapped again, the table is filled again; the cells count never runs ahead of the tail
        if (!b.unmap(0, err) || b.cells() != 0 || !b.map(want, err)) return fail("remap", err);
        if (cudaMemcpy(got.data(), b.array(2), got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read table");
        for (size_t i = 0; i < got.size(); ++i)
            if (got[i] != table[i]) return fail("table refilled");
        if (!b.map(b.max_cells(), err) || b.cells() != b.max_cells() || !all(b.array(1), (kPages + 2) * kRow, 0))
            return fail("map all with a tail", err);
    }
    // on a grid, one deep map is given back to the first grid line at or above the cut, the cells below kept
    {
        constexpr int64_t kGrid = 128 * kPage;
        basalt::core::KvArena d;
        if (!d.open(page_bytes, kPages, kPage, err)) return fail("open grid", err);
        d.set_extent_cells(kGrid);
        if (!d.map(kGrid, err) || !d.map(8 * kGrid, err) || d.cells() < 8 * kGrid) return fail("map grid", err);
        if (cudaMemset(d.array(0), 0x5a, (size_t) (3 * kGrid / kPage * page_bytes[0])) != cudaSuccess) return fail("fill grid");
        if (!d.unmap(2 * kGrid + 1, err) || d.cells() != 3 * kGrid || d.mapped_bytes() != d.bytes_for(3 * kGrid))
            return fail("unmap to the grid", err);
        if (!all(d.array(0), 3 * kGrid / kPage * page_bytes[0], 0x5a)) return fail("kept below the grid line");
        basalt::core::KvArena one;
        if (!one.open(page_bytes, kPages, kPage, err) || !one.map(kGrid, err) || !one.map(8 * kGrid, err) ||
            !one.unmap(2 * kGrid + 1, err) || one.mapped_bytes() != one.bytes_for(8 * kGrid))
            return fail("one mapping per call stays", err);
    }
    // segments of one owner's ranges (the drafter's stores in place): each borrower backs its own pages at its offset,
    // independently of the others, and gives them back without releasing the owner's range
    {
        const std::vector<uint64_t>& seg_pb = page_bytes;
        const uint64_t gran = basalt::core::vmm::granularity();
        const uint64_t per = std::lcm(gran / std::gcd(seg_pb[0], gran), gran / std::gcd(seg_pb[2], gran));
        const int64_t kSeg = (int64_t) ((1024 + per - 1) / per * per);   // pages a segment: whole granules of both arrays
        basalt::core::KvArena owner;
        if (!owner.open(seg_pb, 3 * kSeg, kPage, err)) return fail("open owner", err);
        basalt::core::KvArena seg[2];
        for (int k = 0; k < 2; ++k) {
            const uint64_t at = (uint64_t) (k + 1) * kSeg;
            std::vector<uint8_t*> bases;
            for (size_t i = 0; i < seg_pb.size(); ++i) bases.push_back(owner.array(i) + at * seg_pb[i]);
            if (!seg[k].open_at(bases, seg_pb, kSeg, kPage, err))
                return fail("open a segment", err);
        }
        if (seg[0].array(1) != owner.array(1) + kSeg * seg_pb[1]) return fail("segment address");
        if (!seg[0].map(100 * kPage, err) || !seg[1].map(700 * kPage, err)) return fail("map segments", err);
        if (seg[0].mapped_bytes() != seg[0].bytes_for(100 * kPage) ||
            seg[0].mapped_bytes(2) != basalt::core::KvArena::array_bytes(seg_pb[2], 0, kSeg, kPage, 0, gran, 100 * kPage) ||
            seg[1].cells() < 700 * kPage ||
            owner.mapped_bytes() != 0)
            return fail("segments back their own pages");
        if (cudaMemset(seg[0].array(0), 0x11, (size_t) (100 * seg_pb[0])) != cudaSuccess ||
            cudaMemset(seg[1].array(0), 0x22, (size_t) (700 * seg_pb[0])) != cudaSuccess ||
            cudaMemset(seg[1].array(2), 0x23, (size_t) (700 * seg_pb[2])) != cudaSuccess)
            return fail("write segments");
        if (!seg[0].unmap(0, err) || seg[0].mapped_bytes() != 0) return fail("unmap a segment", err);
        if (!all(seg[1].array(0), 700 * seg_pb[0], 0x22) ||
            !all(seg[1].array(2), 700 * seg_pb[2], 0x23)) return fail("the other segment kept");
        if (!seg[0].map(kPage, err) || !all(seg[0].array(0), seg_pb[0], 0) ||
            !all(seg[0].array(2), seg_pb[2], 0)) return fail("a segment remapped zero", err);
        basalt::core::KvArena odd;
        if (odd.open_at({owner.array(0) + seg_pb[0], owner.array(1) + seg_pb[1]}, seg_pb, kSeg, kPage, err))
            return fail("a segment off a granule refused");
        if (odd.open_at({owner.array(0) + kSeg * seg_pb[0], owner.array(1) + kSeg * seg_pb[1]}, {seg_pb[0], 0}, kSeg, kPage, err))
            return fail("a zero page pitch refused");
        seg[0].close();
        seg[1].close();
        // the owner's range outlives its borrowers, and it backs the whole span itself once they are gone
        if (!owner.map(3 * kSeg * kPage, err) || !all(owner.array(0) + 2 * kSeg * seg_pb[0], kSeg * seg_pb[0], 0))
            return fail("the owner maps the span again", err);
        owner.close();
    }
    // unmap_bytes predicts what unmap gives back: 0 inside the last mapping, the whole mappings at or above the cut,
    // and an extent that starts one cell past a cut stays
    {
        constexpr int64_t kGrid = 128 * kPage;
        basalt::core::KvArena e;
        if (!e.open(page_bytes, kPages, kPage, err)) return fail("open unmap_bytes", err);
        e.set_extent_cells(kGrid);
        if (!e.map(kGrid, err) || !e.map(8 * kGrid, err)) return fail("map unmap_bytes", err);
        if (e.unmap_bytes(7 * kGrid + 1) != 0) return fail("unmap_bytes inside the last mapping");
        if (e.unmap_bytes(e.cells()) != 0) return fail("unmap_bytes of all cells");
        const uint64_t hi = e.unmap_bytes(3 * kGrid + 1), mid = e.unmap_bytes(3 * kGrid), low = e.unmap_bytes(2 * kGrid + 1);
        if (hi == 0 || mid <= hi || low != mid) return fail("unmap_bytes at the grid lines");
        if (mid - hi != e.bytes_for(4 * kGrid) - e.bytes_for(3 * kGrid)) return fail("unmap_bytes one mapping at the edge");
        // each prediction is what the unmap then gives back
        for (const int64_t cut : {3 * kGrid + 1, 3 * kGrid, 2 * kGrid + 1}) {
            const uint64_t want = e.unmap_bytes(cut), before = e.mapped_bytes();
            if (!e.unmap(cut, err) || before - e.mapped_bytes() != want) return fail("unmap_bytes matches unmap", err);
        }
        if (e.unmap_bytes(2 * kGrid + 1) != 0) return fail("unmap_bytes after the cuts");
    }
    // in pinned RAM: one copy each way runs across mappings, and a trim gives back to the grid and keeps the rest
    if (basalt::core::vmm::host_granularity() > 0) {
        constexpr int64_t kGrid = 128 * kPage;
        basalt::core::KvArena h(true);
        if (!h.open(page_bytes, kPages, kPage, err)) return fail("open in RAM", err);
        h.set_extent_cells(kGrid);
        if (!h.map(kGrid, err) || !h.map(6 * kGrid, err) || h.cells() < 6 * kGrid) return fail("map in RAM", err);
        const size_t n = (size_t) (6 * kGrid / kPage * page_bytes[0]);
        for (size_t i = 0; i < n; ++i) h.array(0)[i] = (uint8_t) (i * 31 + (i >> 12));
        void* dev = nullptr;
        if (cudaMalloc(&dev, n) != cudaSuccess) return fail("VRAM for the RAM copy");
        std::vector<uint8_t> got(n);
        if (cudaMemcpy(dev, h.array(0), n, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(got.data(), dev, n, cudaMemcpyDeviceToHost) != cudaSuccess || std::memcmp(got.data(), h.array(0), n) != 0)
            return fail("RAM to VRAM across mappings");
        if (cudaMemcpy(h.array(1), dev, n, cudaMemcpyDeviceToHost) != cudaSuccess || std::memcmp(h.array(1), got.data(), n) != 0)
            return fail("VRAM to RAM across mappings");
        cudaFree(dev);
        // RAM is never shared between arenas: a copy-on-write prefix is VRAM's
        basalt::core::KvArena to(true);
        if (!to.open(page_bytes, kPages, kPage, err)) return fail("open a second arena in RAM", err);
        to.set_extent_cells(kGrid);
        if (to.share_prefix_from(h, 6 * kGrid, err) != 0 || !err.empty() || to.mapped_bytes() != 0 || h.has_read_only() ||
            h.needs_privatize(0) || h.reclaimable_bytes(0) != h.mapped_bytes())
            return fail("RAM is not shared", err);
        const uint64_t held = h.mapped_bytes(), back = h.unmap_bytes(2 * kGrid + 1);
        if (back == 0 || !h.unmap(2 * kGrid + 1, err) || held - h.mapped_bytes() != back || h.cells() < 2 * kGrid + 1)
            return fail("trim in RAM", err);
        if (std::memcmp(h.array(0), got.data(), (size_t) (2 * kGrid / kPage * page_bytes[0])) != 0) return fail("RAM kept below the cut");
        if (!h.unmap(0, err) || h.mapped_bytes() != 0) return fail("RAM given back", err);
        if (!h.map(kGrid, err)) return fail("map in RAM again", err);
        for (size_t i = 0; i < (size_t) (kGrid / kPage * page_bytes[0]); ++i)
            if (h.array(0)[i] != 0) return fail("RAM taken again is zero");
    }
    // with the card's reservoir the arena takes its pages from it: the same cells, bytes and cuts as an arena without
    // one; the cells backed before the floor is held count toward it; inside the floor no device memory moves and a page
    // that comes back is zero when it is taken again; above it the pages go back to the driver
    {
        constexpr int64_t kGrid = 128 * kPage;
        const uint64_t gran = basalt::core::vmm::granularity();
        uint64_t created = 0, released = 0;
        const basalt::core::PageSource pages{
            [&](uint64_t bytes, bool* oom) {
                const auto handle = basalt::core::vmm::create(bytes, oom);
                if (handle) created += bytes;
                return handle;
            },
            [&](unsigned long long handle) {
                basalt::core::vmm::release(handle);
                released += gran;
            },
        };
        // A paging driver can move its global free-memory reading when an already-held page is mapped.
        const bool check_free_vram = measure_free && !basalt::platform::gpu_memory_pages();
        basalt::core::KvReservoir res;
        if (!res.open(gran, pages)) return fail("open the reservoir");
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return fail("the current device");
        basalt::core::KvArena r, plain;   // `r` is opened with the card's reservoir set, `plain` without one
        basalt::core::KvArena::set_card_reservoir(dev, &res);
        const bool opened = r.open(page_bytes, kPages, kPage, err);
        basalt::core::KvArena::set_card_reservoir(dev, nullptr);
        if (!opened || !plain.open(page_bytes, kPages, kPage, err)) return fail("open with a reservoir", err);
        r.set_extent_cells(kGrid);
        plain.set_extent_cells(kGrid);
        const auto same = [&] {
            return r.cells() == plain.cells() && r.mapped_bytes() == plain.mapped_bytes() && r.grow_bytes(8 * kGrid) == plain.grow_bytes(8 * kGrid);
        };
        const auto near = [](size_t x, size_t y) { return (x > y ? x - y : y - x) <= (4u << 20); };
        const auto free_beside = [&] { return free_vram() + (size_t) plain.mapped_bytes(); };   // the free VRAM without `plain`'s cells
        if (!r.map(kGrid, err) || !plain.map(kGrid, err) || !same()) return fail("map before the floor", err);
        if (res.owned_bytes() != r.mapped_bytes() || res.free_bytes() != 0) return fail("the arena's pages are the reservoir's");
        const uint64_t floor = r.bytes_for(4 * kGrid);
        if (!res.hold(floor, gran, pages, err)) return fail("hold the floor", err);
        if (res.owned_bytes() != floor || res.free_bytes() != floor - r.mapped_bytes()) return fail("the cells backed before count toward the floor");
        // inside the floor
        if (created != floor || released != 0) return fail("the driver holds exactly the floor");
        const size_t held = check_free_vram ? free_beside() : 0;
        const uint64_t b1 = (uint64_t) kGrid / kPage * page_bytes[0];
        if (cudaMemset(r.array(0), 0x77, (size_t) b1) != cudaSuccess) return fail("fill under the floor");
        if (!r.map(4 * kGrid, err) || res.free_bytes() != 0 || created != floor || released != 0 || (check_free_vram && !near(free_beside(), held)))
            return fail("a grow inside the floor takes no device memory", err);
        if (!all(r.array(0), b1, 0x77) || !all(r.array(0) + b1, 3 * b1, 0)) return fail("old cells kept, new ones zero under the floor");
        if (cudaMemset(r.array(0), 0x33, (size_t) (4 * b1)) != cudaSuccess) return fail("fill the floor");
        if (!plain.map(4 * kGrid, err) || !same()) return fail("the same cells as without a reservoir", err);
        // above the floor: device memory, as without one
        const size_t before = check_free_vram ? free_vram() : 0;
        const uint64_t add = r.grow_bytes(8 * kGrid);
        if (add == 0 || !r.map(8 * kGrid, err) || res.owned_bytes() != r.mapped_bytes() || created != floor + add || released != 0)
            return fail("a grow above the floor takes device memory", err);
        if (check_free_vram) {
            const size_t after = free_vram();
            const size_t used = before > after ? before - after : 0;
            if (used + (4u << 20) < add) return fail("a grow above the floor uses free VRAM");
        }
        if (!plain.map(8 * kGrid, err) || !same()) return fail("the same cells above the floor", err);
        // the same cuts, and the floor is never undercut: its pages come back to it, the rest go to the driver
        for (const int64_t cut : {5 * kGrid + 1, 3 * kGrid, kGrid + 1, (int64_t) 0}) {
            if (r.unmap_bytes(cut) != plain.unmap_bytes(cut)) return fail("the same unmap_bytes with a reservoir");
            const size_t f0 = check_free_vram ? free_beside() : 0;
            const uint64_t released_before = released;
            const uint64_t gone = r.unmap_bytes(cut), above = r.mapped_bytes() > floor ? std::min(gone, r.mapped_bytes() - floor) : 0;
            if (!r.unmap(cut, err)) return fail("unmap with a reservoir", err);
            if (created != floor + add || released - released_before != above || (check_free_vram && !near(free_beside(), f0 + above))) return fail("only the pages above the floor go back to the driver");
            if (!plain.unmap(cut, err) || !same()) return fail("the same cut with a reservoir", err);
            if (res.owned_bytes() != std::max(floor, r.mapped_bytes()) || res.free_bytes() != res.owned_bytes() - r.mapped_bytes())
                return fail("the floor is whole after a cut");
        }
        if (res.free_bytes() != floor || released != add || (check_free_vram && !near(free_beside(), held))) return fail("the floor stays held with nothing backed");
        // the floor's pages again: they held 0x33, and read zero
        if (!r.map(4 * kGrid, err) || created != floor + add || released != add || !all(r.array(0), 4 * b1, 0) ||
            (check_free_vram && !near(free_beside(), held))) return fail("a page taken again is zero", err);
        // an arena in RAM opened while the card's reservoir is set takes none of its VRAM pages
        if (basalt::core::vmm::host_granularity() > 0) {
            const uint64_t owned = res.owned_bytes(), spare = res.free_bytes();
            basalt::core::KvArena h(true);
            basalt::core::KvArena::set_card_reservoir(dev, &res);
            const bool opened_h = h.open(page_bytes, kPages, kPage, err);
            basalt::core::KvArena::set_card_reservoir(dev, nullptr);
            if (!opened_h || !h.map(2 * kGrid, err) || h.cells() < 2 * kGrid) return fail("map in RAM beside a reservoir", err);
            if (res.owned_bytes() != owned || res.free_bytes() != spare) return fail("an arena in RAM takes no reservoir pages");
        }
    }
    std::puts("kv arena: whole pages backed and zeroed on demand, given back past the cut, addresses fixed, mappings "
              "on a grid, segments of a borrowed range, a floor's pages kept");
    return 0;
}
