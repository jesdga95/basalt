// core::ElasticArray: growing by steps keeps every byte already backed at its address, zeroes the new bytes, and `growth`
// names exactly what a grow maps; a trim followed by a grow zeroes again; a grow or a session's back that fails part way
// gives back what it mapped. Needs a CUDA device; skips (77) without one.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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
    {   // a large single-shot grow (e.g. a slot's first prompt of 150k+ tokens) must still trim cleanly when a shorter
        // prompt arrives, both with default step_granules and with PooledKv's step_granules=1
        ElasticArray big;
        check(big.open(gran * 32, err, 1), "open single-granule array for single-shot grow + partial trim");
        check(big.ensure(gran * 24, 0, err) && big.backed() == gran * 24, "single-shot grow backs 24 granules");
        std::vector<uint8_t> keep(gran * 4);
        for (uint64_t i = 0; i < keep.size(); ++i) keep[i] = pattern(i + 19);
        check(cudaMemcpy(big.data(), keep.data(), keep.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write retained prefix");
        big.trim(gran * 4);
        check(big.backed() == gran * 4, "partial trim after single-shot grow releases tail extents");
        check(read(big, 0, gran * 4) == keep, "partial trim preserves retained prefix bytes");
        check(big.ensure(gran * 12, 0, err) && big.backed() == gran * 12, "regrow after single-shot partial trim succeeds");
        const std::vector<uint8_t> regrown = read(big, gran * 4, gran * 12);
        bool regrown_zero = !regrown.empty();
        for (uint8_t b : regrown) regrown_zero = regrown_zero && b == 0;
        check(regrown_zero, "regrown bytes after single-shot partial trim are zero");
    }
    // with a KV floor held: the pages come from the reservoir (free VRAM does not move below the floor), are zeroed again on
    // reuse, and a trim gives them back to the floor first
    {
        using basalt::core::KvReservoir;
        const auto free_mib = [] { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (int64_t) (f >> 20); };
        uint64_t created = 0, released = 0;
        const basalt::core::PageSource pages{
            [&](uint64_t bytes, bool* oom) {
                const auto handle = basalt::core::vmm::create(bytes, oom);
                if (handle) ++created;
                return handle;
            },
            [&](unsigned long long handle) {
                basalt::core::vmm::release(handle);
                ++released;
            },
        };
        // A paging driver can move its global free-memory reading when an already-held page is mapped.
        const bool check_free_vram = !basalt::platform::gpu_memory_pages();
        KvReservoir res;
        ElasticArray b, c;
        check(res.hold(8 * gran, gran, pages, err) && created == 8, "the floor holds eight device pages");
        check(b.open(gran * 20, err, 1) && c.open(gran * 20, err, 1), "open two arrays");
        const int64_t f0 = check_free_vram ? free_mib() : 0;
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && b.backed() == gran * 6 && res.free_pages() == 2, "an ensure takes the floor's pages");
        check(created == 8 && released == 0, "an ensure inside the floor does not allocate or release a device page");
        if (check_free_vram) check(std::llabs(free_mib() - f0) <= 8, "free VRAM does not move inside the floor");
        std::vector<uint8_t> ones(gran * 6, 0x5a);
        check(cudaMemcpy(b.data(), ones.data(), ones.size(), cudaMemcpyHostToDevice) == cudaSuccess, "write the pages");
        check(c.ensure(gran * 5, 0, err, nullptr, &res) && c.backed() == gran * 5 && res.owned_pages() == 11 && created == 11, "past the floor pages are created");
        b.trim(0, &res);
        check(b.backed() == 0 && res.owned_pages() == 8 && res.free_pages() == 3 && released == 3, "a trim releases the pages above the floor and keeps the rest");
        c.trim(0, &res);
        check(res.owned_pages() == 8 && res.free_pages() == 8 && released == 3, "the floor is whole again and never shrinks");
        check(b.ensure(gran * 6, 0, err, nullptr, &res) && created == 11 && released == 3, "regrow from the reused pages");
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
    {   // PooledKv::fits_after: two sessions over one pool (fixed state + unmapped reservation + cells)
        basalt::core::SharedKvPool shared;
        shared.pool.set_budget(10 * gran);
        basalt::core::PooledKv a, b;
        check(a.add(gran, 16, err) != nullptr && a.add_fixed(gran, err) != nullptr, "session a");
        check(b.add(gran, 16, err) != nullptr && b.add_fixed(gran, err) != nullptr, "session b");
        a.set_unmapped(gran);
        b.set_unmapped(gran);
        bool refused = false;
        // a holds 4 cells + 1 fixed + 1 unmapped = 6 granules (4 free)
        check(a.back(4, shared, nullptr, refused, err) && a.pool_held() == 6 * gran, "a backs 6 granules");
        check(b.pool_held() == 0 && shared.pool.free() == 4 * gran, "b holds nothing, 4 granules free");
        // b needs 2 cells + 1 fixed + 1 unmapped = 4 granules: fits now (-1, not pool-limited)
        check(b.fits_after(2, shared, a) == -1, "b already fits in free room");
        // b needs 5 cells + 1 fixed + 1 unmapped = 7 granules: refused beside a, fits once a leaves (4 + 6 = 10 >= 7)
        check(!b.back(5, shared, nullptr, refused, err) && refused, "b refused beside a");
        check(b.fits_after(5, shared, a) == 1, "b fits once a leaves");
        // b needs 9 cells + 1 fixed + 1 unmapped = 11 granules: still short even once a leaves (10 < 11)
        check(b.fits_after(9, shared, a) == 0, "b still short even after a leaves");
        a.trim(0, shared);
        check(a.pool_held() == 0 && shared.pool.free() == 10 * gran, "a leaves pool");
        check(b.back(5, shared, nullptr, refused, err), "b backs after a leaves");
        b.trim(0, shared);
    }
    {   // ElasticArray::reclaimable(keep) matches what trim(keep) actually releases
        ElasticArray e;
        check(e.open(gran * 8, err, 1) && e.ensure(gran * 2, 0, err) && e.ensure(gran * 5, 0, err) && e.backed() == 5 * gran,
              "open two extents totaling 5 granules");
        check(e.reclaimable(0) == 5 * gran, "reclaimable(0) is full backing");
        check(e.reclaimable(2 * gran) == 3 * gran, "reclaimable(2 granules) leaves the first extent");
        check(e.reclaimable(5 * gran) == 0, "reclaimable(backed) is 0");
        const uint64_t before = e.backed();
        e.trim(2 * gran);
        check(before - e.backed() == 3 * gran && e.reclaimable(2 * gran) == 0, "trim(2 granules) matches reclaimable");
        e.trim(0);
        check(e.reclaimable(0) == 0, "empty array has 0 reclaimable");
    }
    // a host part: the bytes from host_from on are pinned host memory at the same addresses, mapped by the first ensure
    // that reaches them and given back by a trim to the device part; only the bytes before them grow on the device
    if (const uint64_t hg = ElasticArray::host_granule(); hg > 0) {
        const uint64_t hstep = hg * 4, split = hstep + hg, all = split + 3 * hg;
        const auto zero_tail = [&](const ElasticArray& x) {
            const std::vector<uint8_t> tail = read(x, split, all);
            bool z = !tail.empty();
            for (uint8_t b : tail) z = z && b == 0;
            return z;
        };
        // a copy from or to host memory takes each part by itself
        const auto read_parts = [&](const ElasticArray& x) {
            std::vector<uint8_t> got = read(x, 0, split);
            const std::vector<uint8_t> tail = read(x, split, all);
            got.insert(got.end(), tail.begin(), tail.end());
            return got;
        };
        ElasticArray h;
        check(h.open(all - 5, err, 4, split - 7), "open with a host part");
        check(h.capacity() == all && h.backed() == 0, "size and host_from round up to the granule");
        check(h.growth(1) == hstep && h.growth(split) == split && h.growth(all) == split, "growth stops at the host part");
        check(h.ensure(split, 0, err) && h.backed() == split, "an ensure of the device part backs it alone");
        check(h.ensure(split + 1, 0, err) && h.backed() == split && h.growth(all) == 0, "an ensure past it maps the host part");
        check(zero_tail(h), "the host part reads zero when mapped");
        std::vector<uint8_t> hw(all);
        for (uint64_t i = 0; i < all; ++i) hw[i] = pattern(i);
        check(cudaMemcpy(h.data(), hw.data(), split, cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(h.data() + split, hw.data() + split, all - split, cudaMemcpyHostToDevice) == cudaSuccess, "write both parts");
        check(read_parts(h) == hw, "both parts read back through the one address range");
        // a device copy spans the two parts: the last granule on the device and the first in host memory, swapped around
        ElasticArray d;
        check(d.open(2 * hg, err) && d.ensure(2 * hg, 0, err), "a device array to copy through");
        check(cudaMemcpy(d.data(), h.data() + split - hg, 2 * hg, cudaMemcpyDeviceToDevice) == cudaSuccess &&
              cudaMemcpy(h.data() + split, d.data(), hg, cudaMemcpyDeviceToDevice) == cudaSuccess &&
              cudaMemcpy(h.data() + split - hg, d.data() + hg, hg, cudaMemcpyDeviceToDevice) == cudaSuccess, "device copies over the boundary");
        std::swap_ranges(hw.begin() + (long) (split - hg), hw.begin() + (long) split, hw.begin() + (long) split);
        check(read_parts(h) == hw, "a device copy reads and writes both parts");
        h.trim(split + 1);
        check(h.backed() == split && read_parts(h) == hw, "a trim above the device part keeps both parts");
        h.trim(split);
        check(h.backed() == split && read(h, 0, split) == std::vector<uint8_t>(hw.begin(), hw.begin() + (long) split),
              "a trim to the device part gives back the host part alone");
        check(h.ensure(all, 0, err) && h.backed() == split && zero_tail(h), "the host part maps again, zero");
        ElasticArray none;
        check(none.open(all, err, 4, all - 1) && none.growth(all) == all,
              "a host part the rounding leaves nothing of is the device's");
        basalt::core::SharedKvPool shared;   // a pool counts the device part alone
        shared.pool.set_budget(2 * hg);
        basalt::core::PooledKv pk;
        bool refused = false;
        check(pk.add(hg, 4, err, 2 * hg) != nullptr && pk.pages_growth(4) == 2 * hg, "a cache with a host part");
        check(pk.back(4, shared, nullptr, refused, err) && pk.backing() == 2 * hg && shared.pool.free() == 0, "the host part takes nothing from the pool");
        pk.trim(0, shared);
        check(pk.backing() == 0 && shared.pool.free() == 2 * hg, "the device part goes back to the pool");
    } else {
        std::puts("no host virtual memory management: the host part is not checked");
    }
    check(cudaGetLastError() == cudaSuccess, "no sticky error");
    std::printf(fails == 0 ? "elastic_array_test: ok\n" : "elastic_array_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
