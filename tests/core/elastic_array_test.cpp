// core::ElasticArray: growing by steps keeps every byte already backed at its address, zeroes the new bytes, and `growth`
// names exactly what a grow maps; a trim followed by a grow zeroes again; a grow or a session's back that fails part way
// gives back what it mapped. Needs a CUDA device; skips (77) without one.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

// the bytes [from, to) of the array, read back
std::vector<uint8_t> read(const basalt::core::ElasticArray& a, uint64_t from, uint64_t to) {
    std::vector<uint8_t> h(to - from);
    if (cudaMemcpy(h.data(), a.data() + from, h.size(), cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}

uint8_t pattern(uint64_t i) { return (uint8_t) (i * 131u + 7u); }
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    using basalt::core::ElasticArray;
    const uint64_t gran = basalt::core::vmm::granularity();
    const uint64_t step = gran * 4;
    ElasticArray a;
    std::string err;
    check(a.open(step * 12 + 12345, err), "open reserves the range");
    check(a.backed() == 0 && a.capacity() >= step * 12 + 12345, "nothing is backed after open");
    check(a.growth(1) == step && a.growth(step) == step && a.growth(step + 1) == 2 * step, "growth rounds up to whole steps");
    check(a.growth(a.capacity() + 1) == 0, "growth of more than the range is 0 (ensure refuses it)");
    check(a.ensure(step / 3, 0, err) && a.backed() == step, "the first ensure backs one step");
    check(a.growth(step / 3) == 0, "growth of what is backed is 0");
    uint8_t* const base = a.data();
    std::vector<uint8_t> want(step);
    for (uint64_t i = 0; i < step; ++i) want[i] = pattern(i);
    check(cudaMemcpy(base, want.data(), step, cudaMemcpyHostToDevice) == cudaSuccess, "write a pattern into the backed bytes");
    // grow past each step boundary: the old bytes stay where they were, the new ones are zero, the address does not move
    for (int k = 2; k <= 9; ++k) {
        const uint64_t ask = step * (uint64_t) (k - 1) + 1;
        const uint64_t g = a.growth(ask), before = a.backed();
        check(a.ensure(ask, 0, err), "ensure past a step boundary");
        check(a.backed() == before + g && a.backed() == step * (uint64_t) k, "growth named what the ensure mapped");
        check(a.data() == base, "the address does not move");
        check(read(a, 0, before) == want, "the bytes backed before the grow are unchanged");
        const std::vector<uint8_t> fresh = read(a, before, a.backed());
        bool zero = !fresh.empty();
        for (uint8_t b : fresh) zero = zero && b == 0;
        check(zero, "the bytes a grow adds are zero");
        want.resize(a.backed(), (uint8_t) k);
        check(cudaMemcpy(base + before, want.data() + before, step, cudaMemcpyHostToDevice) == cudaSuccess, "write the new step");
    }
    check(a.span(step + 1) == 2 * step && a.growth(step + 1) == 0 && a.span(0) == 0, "span counts from nothing, growth from what is backed");
    // trim: whole steps past `bytes` go, the range stays; a grow again gives zeroed bytes at the same addresses
    a.trim(step * 3);
    want.resize(step * 3);
    check(a.backed() == step * 3 && a.data() == base, "trim keeps the steps up to the bytes asked");
    check(read(a, 0, step * 3) == want, "trim leaves the kept steps as they were");
    check(a.ensure(step * 6, 0, err) && a.backed() == step * 6, "a grow after a trim backs the range again");
    check(read(a, 0, step * 3) == want, "regrowth leaves the retained steps unchanged");
    const std::vector<uint8_t> again = read(a, step * 3, step * 6);
    bool zero = !again.empty();
    for (uint8_t b : again) zero = zero && b == 0;
    check(zero, "bytes backed again after a trim are zero");
    check(!a.ensure(a.capacity() + 1, 0, err), "an ensure past the range is refused");
    // with a KV floor held: the pages come from the reservoir (free VRAM does not move below the floor), are zeroed again on
    // reuse, and a trim gives them back to the floor first
    {
        using basalt::core::KvReservoir;
        const auto free_mib = [] { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (int64_t) (f >> 20); };
        KvReservoir res;
        ElasticArray b, c;
        check(res.hold(8 * gran, gran, basalt::core::vmm_page_source(), err), "the floor is held");
        check(b.open(gran * 20, err, 1) && c.open(gran * 20, err, 1), "open two arrays");
        const int64_t f0 = free_mib();
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && b.backed() == gran * 6 && res.free_pages() == 2, "an ensure takes the floor's pages");
        check(std::llabs(free_mib() - f0) <= 8, "free VRAM does not move inside the floor");
        std::vector<uint8_t> ones(gran * 6, 0x5a);
        check(cudaMemcpy(b.data(), ones.data(), ones.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the pages");
        check(c.ensure(gran * 5, 0, err, nullptr, &res) && c.backed() == gran * 5 && res.owned_pages() == 11, "past the floor pages are created");
        b.trim(0, &res);
        check(b.backed() == 0 && res.owned_pages() == 8 && res.free_pages() == 3, "a trim releases the pages above the floor and keeps the rest");
        c.trim(0, &res);
        check(res.owned_pages() == 8 && res.free_pages() == 8, "the floor is whole again and never shrinks");
        check(b.ensure(gran * 6, 0, err, nullptr, &res), "regrow from the reused pages");
        const std::vector<uint8_t> z = read(b, 0, gran * 6);
        bool zeroed = !z.empty();
        for (uint8_t x : z) zeroed = zeroed && x == 0;
        check(zeroed, "reused pages are zeroed again");
    }
    // a page source that creates `left` pages, then fails as a card out of memory does
    int left = 0;
    basalt::core::PageSource scarce;
    scarce.create = [&left](uint64_t bytes, bool* oom) -> unsigned long long {
        if (left <= 0) {
            if (oom) *oom = true;
            return 0;
        }
        --left;
        return basalt::core::vmm::create(bytes, oom);
    };
    scarce.release = [](unsigned long long h) { basalt::core::vmm::release(h); };
    {   // a grow the reservoir cannot finish gives back every page it took and backs nothing
        basalt::core::KvReservoir res;
        ElasticArray d;
        check(res.open(gran, scarce) && d.open(gran * 8, err, 1), "open a reservoir that runs out and an array");
        left = 3;
        check(!d.ensure(gran * 5, 0, err, nullptr, &res) && d.out_of_memory(), "a grow past the pages the card gives fails");
        check(d.backed() == 0 && d.usable() && res.owned_pages() == 0, "the pages it took went back and were released");
        left = 8;
        check(d.ensure(gran * 5, 0, err, nullptr, &res) && d.backed() == gran * 5, "the grow succeeds once the pages come");
        d.trim(0, &res);
        check(res.owned_pages() == 0, "a trim releases them");
    }
    {   // a session's back that maps its first cache and fails on its second gives the first one's pages back, so nothing
        // stays pinned that a trim could not reach; pages_growth counts from nothing, growth from what is backed
        basalt::core::SharedKvPool shared;
        constexpr uint64_t kBudget = 1ull << 40;
        shared.pool.set_budget(kBudget);
        check(shared.reservoir.open(gran, scarce), "open the pool's reservoir");
        basalt::core::PooledKv pk;
        check(pk.add(gran, 64, err) != nullptr && pk.add(gran, 64, err) != nullptr, "two caches of a granule a position");
        left = 4;
        bool refused = false;
        check(!pk.back(4, shared, nullptr, refused, err) && refused, "the second cache cannot be mapped");
        check(pk.backed() == 0 && pk.backing() == 0, "the first cache gave its pages back");
        check(shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "the pool and the reservoir count nothing");
        left = 1 << 20;
        check(pk.back(4, shared, nullptr, refused, err) && pk.backing() == 8 * gran, "the back succeeds once the pages come");
        check(pk.pages_growth(4) == 8 * gran && pk.pages_growth(6) == 12 * gran, "pages_growth counts from nothing");
        check(pk.growth(6) == 4 * gran, "growth counts from what is backed");
        pk.trim(0, shared);
        check(pk.backing() == 0 && shared.pool.free() == kBudget && shared.reservoir.owned_pages() == 0, "trim(0) gives everything back");
    }
    {   // a conversation's cells leave one slot's addresses, stay counted in the pool, and map into another slot
        basalt::core::SharedKvPool shared;
        constexpr uint64_t kBudget = 1ull << 40;
        shared.pool.set_budget(kBudget);
        check(shared.reservoir.open(gran, scarce), "open the detach test's reservoir");
        left = 1 << 20;
        const uint64_t per_cell = gran / 4;   // one granule per four positions
        basalt::core::PooledKv a;
        uint8_t* const cell_a = static_cast<uint8_t*>(a.add(per_cell, 8, err));
        check(cell_a != nullptr && a.add_fixed(gran, err) != nullptr, "a fixed region and a cell cache");
        bool refused = false;
        check(a.back(4, shared, nullptr, refused, err) && a.backed() == 4, "back four positions");
        const uint64_t held = shared.pool.taken();
        check(held == 2 * gran && a.cell_backing() == gran && a.fixed_bytes() == gran, "the pool counts the cells and the fixed region");
        std::vector<uint8_t> want(gran);
        for (uint64_t i = 0; i < gran; ++i) want[i] = pattern(i);
        check(cudaMemcpy(cell_a, want.data(), gran, cudaMemcpyHostToDevice) == cudaSuccess, "write the cell pages");
        basalt::core::VramCells cells;
        check(a.detach_cells(4, cells, shared, err) && cells.bytes == gran && cells.arrays.size() == 1 &&
              cells.arrays[0].per_cell == per_cell, "the cells detach into a VRAM record");
        check(shared.pool.taken() == held, "the pool still counts the detached cells");
        check(a.cell_backing() == 0 && a.backing() == gran, "the slot keeps its fixed region and no cells");
        basalt::core::PooledKv b;
        std::vector<uint8_t> host(gran);
        uint8_t* const cell_b = static_cast<uint8_t*>(b.add(per_cell, 8, err));
        check(cell_b != nullptr && b.add_fixed(gran, err) != nullptr, "the second slot's caches");
        size_t at = 0;
        bool attach_refused = false;
        uint64_t taken = 0;
        check(b.attach_cells(cells, at, 4, shared, nullptr, attach_refused, err, 0, &taken) && at == 1 && taken == gran,
              "the second slot maps the detached cells and takes its fixed region");
        cells = {};   // the session owns the mapped pages now
        check(shared.pool.taken() == 3 * gran, "the attached cells are not counted twice (both fixed regions plus the cell pages)");
        check(b.cell_backing() == gran, "the second slot backs the cells");
        check(cudaMemcpy(host.data(), cell_b, gran, cudaMemcpyDeviceToHost) == cudaSuccess && host == want,
              "the cells moved to the other slot's addresses unchanged");
        basalt::core::VramCells again;
        check(b.detach_cells(4, again, shared, err) && again.bytes == gran && shared.pool.taken() == 3 * gran,
              "the second slot detaches the same cells into a new record");
        at = 0;
        const uint64_t released = b.release_cells(again, at, shared);
        check(released == gran && again.arrays[0].extents.empty() && shared.pool.taken() == 2 * gran,
              "releasing the record gives its cell bytes back once");
        a.trim(0, shared);
        b.trim(0, shared);
        check(shared.pool.taken() == 0 && shared.pool.free() == kBudget, "both slots give their fixed regions back");
    }
    check(cudaGetLastError() == cudaSuccess, "no sticky error");
    std::printf(fails == 0 ? "elastic_array_test: ok\n" : "elastic_array_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
