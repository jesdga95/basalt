// core::ElasticArray: growing by steps keeps every byte already backed at its address, zeroes the new bytes, and `growth`
// names exactly what a grow maps; a trim followed by a grow zeroes again; a grow or a session's back that fails part way
// gives back what it mapped. Needs a CUDA device; skips (77) without one.
#include "basalt/core/device.hpp"
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <unordered_set>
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
    check(!a.ensure(step / 3, UINT64_MAX, err) && err.find("VRAM reserve") != std::string::npos,
          "a reserve larger than the card refuses growth");
    check(a.backed() == 0 && a.usable() && !a.out_of_memory(), "reserve refusal leaves the array unchanged");
    err.clear();
    check(a.ensure(step / 3, 64ull << 20, err) && a.backed() == step, "a modest reserve allows the first step");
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
    // A trim inside the tail extent retains that extent; trimming back to the grow boundary returns all chunks of the grow.
    a.trim(step * 6 - gran);
    check(a.backed() == step * 6, "trim inside a tail extent retains that extent");
    a.trim(step * 3);
    check(a.backed() == step * 3, "trim at the grow boundary returns it");
    if (basalt::platform::gpu_memory_pages()) {
        // Exercise the gap between process and card budgets when present, allowing for movement between reads.
        size_t free_b = 0, total = 0, avail = 0;
        constexpr size_t margin = 64ull << 20;
        check(basalt::core::gpu_mem_info(&free_b, &total) == cudaSuccess, "read free memory before growth");
        const size_t reserve = free_b + margin;
        check(basalt::core::gpu_mem_info_after_reserve(reserve, &avail, nullptr) == cudaSuccess, "read growth budget");
        if (avail >= step + margin) {
            check(a.ensure(step * 4, reserve, err) && a.backed() == step * 4, "growth uses the reported budget above the reserve");
            a.trim(step * 3);
        }
    }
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
    // Copy-on-write shared immutable prefix granules: dual-VA multi-mapping, zero extra physical VRAM, boundary-preserving
    // privatization, sole-owner RW flip, and KvReservoir refcount lifecycle.
    {
        using basalt::core::KvReservoir;
        const auto free_mib = [] { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (int64_t) (f >> 20); };
        ElasticArray src, dst;
        check(src.open(gran * 8, err, 1, true) && dst.open(gran * 8, err, 1, true), "COW: open source and destination arrays");
        check(src.ensure(gran * 4, 0, err) && src.backed() == gran * 4, "COW: back 4 granules on source");
        std::vector<uint8_t> init(gran * 4);
        for (uint64_t i = 0; i < init.size(); ++i) init[i] = pattern(i + 17);
        check(cudaMemcpy(src.data(), init.data(), init.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "COW: write pattern into source");

        // Share 3 complete granules strictly inside prefix (3*gran + 12345 rounds down to 3*gran)
        const int64_t f_before = free_mib();
        const uint64_t shared = dst.share_prefix_from(src, gran * 3 + 12345, err);
        check(shared == gran * 3 && err.empty(), "COW: share_prefix_from shares complete granules inside prefix");
        check(dst.backed() == gran * 3 && dst.read_only_end() == gran * 3 && src.read_only_end() == gran * 3,
              "COW: both arrays track shared read-only prefix end");
        check(src.data() != dst.data(), "COW: source and destination keep distinct virtual addresses");
        check(std::llabs(free_mib() - f_before) <= 8, "COW: sharing prefix allocates zero new physical VRAM");
        check(src.shared_bytes() == gran * 3 && dst.shared_bytes() == gran * 3, "COW: shared_bytes matches");
        check(src.reclaimable(0) == gran && dst.reclaimable(0) == 0,
              "COW: reclaimable excludes still-shared granules");
        check(src.shared_prefix_with(dst, gran * 4) == gran * 3, "COW: shared_prefix_with matches shared granules");
        {
            std::unordered_set<unsigned long long> seen;
            const uint64_t u_src = src.unique_bytes(seen);
            const uint64_t u_dst = dst.unique_bytes(seen);
            check(u_src == gran * 4 && u_dst == 0, "COW: unique_bytes deduplicates shared physical handles");
            check(seen.size() == 3, "COW: unique_bytes only tracks shared handles in seen");
        }
        check(read(dst, 0, gran * 3) == std::vector<uint8_t>(init.begin(), init.begin() + (ptrdiff_t) (gran * 3)),
              "COW: destination reads bit-identical bytes via shared physical pages");

        // Back private tail granule on destination past shared prefix and write to it; source stays untouched
        check(dst.ensure(gran * 4, 0, err) && dst.backed() == gran * 4, "COW: grow private tail past shared prefix");
        check(dst.privatize_from(gran * 3, 0, err), "COW: privatize_from at read_only_end is O(1) no-op");
        std::vector<uint8_t> tail(gran, 0xA5);
        check(cudaMemcpy(dst.data() + gran * 3, tail.data(), gran, cudaMemcpyHostToDevice) == cudaSuccess,
              "COW: write private tail granule on destination");
        check(read(src, gran * 3, gran * 4) == std::vector<uint8_t>(init.begin() + (ptrdiff_t) (gran * 3), init.end()),
              "COW: writing destination tail leaves source tail untouched");

        // Full-granule COW privatization in the middle of granule 1 (offset = gran + 4096)
        const uint64_t cut = gran + 4096;
        check(dst.privatize_bytes(cut) == gran * 2, "COW: privatize_bytes reports the 2 shared granules to clone");
        check(dst.privatize_from(cut, 0, err), "COW: privatize_from mid-granule succeeds");
        check(dst.privatize_bytes(cut) == 0, "COW: privatize_bytes is 0 after privatizing");
        check(dst.read_only_end() == gran && dst.shared_bytes() == gran,
              "COW: granule 0 remains shared while granules 1..2 become private");
        check(read(dst, gran, gran * 3) == std::vector<uint8_t>(init.begin() + (ptrdiff_t) gran, init.begin() + (ptrdiff_t) (gran * 3)),
              "COW: entire boundary and subsequent granules stay bit-identical before mutation");
        std::vector<uint8_t> mutate(gran, 0x3C);
        check(cudaMemcpy(dst.data() + cut, mutate.data(), gran - 4096, cudaMemcpyHostToDevice) == cudaSuccess,
              "COW: privatized boundary granule is writable");
        check(read(dst, gran, cut) == std::vector<uint8_t>(init.begin() + (ptrdiff_t) gran, init.begin() + (ptrdiff_t) cut),
              "COW: bytes before cut on boundary granule stay intact after writing at cut");
        check(read(src, 0, gran * 4) == init, "COW: source bytes remain 100% untouched after destination COW write");

        // Sole-owner zero-copy RW flip after source trims granule 0
        src.trim(0);
        check(dst.reclaimable(0) == gran * 4, "COW: reclaimable includes sole-owner granule after peer trims");
        check(src.backed() == 0 && dst.shared_bytes() == 0 && dst.read_only_end() == gran && dst.privatize_bytes(0) == 0,
              "COW: trimming source drops shared count to 1 while destination keeps granule 0 (0 COW bytes needed)");
        const int64_t f_flip = free_mib();
        check(dst.privatize_from(0, 0, err) && dst.read_only_end() == 0,
              "COW: sole-owner privatize flips read-only page back to writable");
        check(std::llabs(free_mib() - f_flip) <= 8, "COW: sole-owner flip allocates zero new VRAM");
        check(read(dst, 0, gran) == std::vector<uint8_t>(init.begin(), init.begin() + (ptrdiff_t) gran),
              "COW: sole-owner flip preserves all bytes");
        std::vector<uint8_t> overwrite(4096, 0x7E);
        check(cudaMemcpy(dst.data(), overwrite.data(), overwrite.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "COW: flipped granule 0 is writable");

        // KvReservoir refcount lifecycle with shared prefix pages
        KvReservoir res;
        ElasticArray r1, r2;
        check(res.hold(6 * gran, gran, basalt::core::vmm_page_source(), err), "COW reservoir: hold 6-page floor");
        check(r1.open(gran * 8, err, 1, true) && r2.open(gran * 8, err, 1, true), "COW reservoir: open arrays");
        check(r1.ensure(gran * 4, 0, err, nullptr, &res) && res.free_pages() == 2,
              "COW reservoir: r1 takes 4 pages from floor");
        check(cudaMemcpy(r1.data(), init.data(), gran * 4, cudaMemcpyHostToDevice) == cudaSuccess,
              "COW reservoir: write r1");
        check(r2.share_prefix_from(r1, gran * 3, err) == gran * 3 && res.free_pages() == 2 && res.owned_pages() == 6,
              "COW reservoir: sharing 3 pages consumes zero reservoir pages");
        r1.trim(0, &res);
        check(res.free_pages() == 3, "COW reservoir: trimming r1 returns only its 1 private page while 3 stay shared");
        check(read(r2, 0, gran * 3) == std::vector<uint8_t>(init.begin(), init.begin() + (ptrdiff_t) (gran * 3)),
              "COW reservoir: r2 still reads bit-identical bytes after r1 trims");
        r2.trim(0, &res);
        check(res.free_pages() == 6 && res.owned_pages() == 6,
              "COW reservoir: trimming last sharer returns all 3 shared pages to the floor");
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
    {   // the copy of a shared page the page source has no page for: the page stays shared, and the copy works once one comes
        basalt::core::KvReservoir res;
        ElasticArray src, dst;
        check(res.open(gran, scarce) && src.open(gran, err, 1, true) && dst.open(gran, err, 1, true),
              "open a reservoir that runs out and two arrays");
        left = 1;
        check(src.ensure(gran, 0, err, nullptr, &res) && dst.share_prefix_from(src, gran, err) == gran, "share the only page");
        check(!dst.privatize_from(0, 0, err, nullptr, &res) && dst.out_of_memory() && dst.usable(),
              "a copy past the pages the card gives is out of memory");
        check(dst.shared_bytes() == gran, "its page stays shared");
        left = 1;
        check(dst.privatize_from(0, 0, err, nullptr, &res) && dst.shared_bytes() == 0, "the copy works once a page comes");
    }
    if (int dev = 0; cudaGetDevice(&dev) == cudaSuccess && !basalt::core::device_is_integrated(dev)) {
        // a grow past what the card has is out of memory wherever the driver says so (making the pages, or giving access to
        // them): nothing stays mapped, and the array still grows
        uint64_t free_b = 0, total_b = 0;
        check(basalt::core::device_memory(-1, free_b, total_b, err), "read the card's memory");
        const uint64_t past = (total_b / gran + 1) * gran;
        ElasticArray d;
        check(d.open(past, err, 1), "open a range larger than the card");
        check(!d.ensure(past, 0, err) && d.out_of_memory(), "a grow past the card's memory is out of memory");
        check(d.backed() == 0 && d.usable(), "what it mapped went back");
        check(d.ensure(gran, 0, err) && d.backed() == gran, "the array still grows");
    }
    if (int dev = 0; cudaGetDevice(&dev) == cudaSuccess && !basalt::core::device_is_integrated(dev)) {
        // the copy of a shared page the card lacks the memory for is out of memory too: the page stays shared, and the copy
        // works once there is room (the card is filled with real pages: a driver may refuse to map a part of a larger one)
        uint64_t free_b = 0, total_b = 0;
        check(basalt::core::device_memory(-1, free_b, total_b, err), "read the card's memory");
        const uint64_t all = (total_b / gran + 1) * gran;
        ElasticArray src, dst, fill;
        check(src.open(gran, err, 1, true) && dst.open(gran, err, 1, true) && fill.open(all, err, 1),
              "open two arrays and one larger than the card");
        check(src.ensure(gran, 0, err) && dst.share_prefix_from(src, gran, err) == gran, "share one granule");
        for (uint64_t step = all; step >= gran; step = step / 2 / gran * gran)
            while (fill.backed() + step <= all && fill.ensure(fill.backed() + step, 0, err)) {}
        // a driver that pages device memory can back more than the card has, and then has a page for the copy too
        const bool pages = basalt::platform::gpu_memory_pages();
        check(fill.usable() && fill.backed() > 0 && (fill.out_of_memory() || (pages && fill.backed() == all)), "fill the card");
        if (dst.privatize_from(0, 0, err)) {
            check(pages, "a copy on a full card is refused where the driver does not page");
            check(dst.shared_bytes() == 0, "a copied page is no longer shared");
        } else {
            check(dst.out_of_memory() && dst.usable(), "a copy on a full card is out of memory");
            check(dst.shared_bytes() == gran, "the page stays shared");
            fill.trim(0);
            check(dst.privatize_from(0, 0, err) && dst.shared_bytes() == 0, "the copy works once the card has the page");
        }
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
    if (n >= 2 && basalt::core::vmm::host_granularity() > 0 &&
        basalt::core::vmm::host_mappable(0) && basalt::core::vmm::host_mappable(1)) {
        const uint64_t hgran = basalt::core::vmm::host_granularity();
        const std::vector<int> devs = {0, 1};
        check(cudaSetDevice(0) == cudaSuccess, "host_vmm multi-gpu: select device 0");
        ElasticArray shared;
        check(shared.open(hgran * 2, err, 1, false, true, true, &devs), "host_vmm multi-gpu: open shared array");
        check(shared.host_vmm(), "host_vmm multi-gpu: reports host_vmm");
        check(shared.ensure(hgran, 0, err) && shared.backed() == hgran, "host_vmm multi-gpu: ensure backs granule");
        std::vector<uint8_t> src(4096), dst(4096, 0);
        for (size_t i = 0; i < src.size(); ++i) src[i] = pattern(i + 29);
        check(cudaMemcpy(shared.data(), src.data(), src.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "host_vmm multi-gpu: device 0 write");
        check(cudaSetDevice(1) == cudaSuccess, "host_vmm multi-gpu: select device 1");
        check(cudaMemcpy(dst.data(), shared.data(), dst.size(), cudaMemcpyDeviceToHost) == cudaSuccess && dst == src,
              "host_vmm multi-gpu: device 1 reads identical bytes");
        for (size_t i = 0; i < src.size(); ++i) src[i] = pattern(i + 97);
        check(cudaMemcpy(shared.data(), src.data(), src.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "host_vmm multi-gpu: device 1 write");
        check(cudaSetDevice(0) == cudaSuccess, "host_vmm multi-gpu: return to device 0");
        dst.assign(src.size(), 0);
        check(cudaMemcpy(dst.data(), shared.data(), dst.size(), cudaMemcpyDeviceToHost) == cudaSuccess && dst == src,
              "host_vmm multi-gpu: device 0 reads device 1 write");
        shared.trim(0);
        check(shared.backed() == 0, "host_vmm multi-gpu: trim releases shared backing");
    }
    {   // PooledKv VMM COW prefix sharing: SharedKvPool exact physical accounting, KvReservoir refcount,
        // rewind COW privatization, sole-owner flip, shorter re-share over stale RO, fits_after, and unique_backing.
        basalt::core::SharedKvPool shared;
        shared.pool.set_budget(12 * gran);
        check(shared.hold_floor(6 * gran, err), "PooledKv COW: hold 6-granule floor");
        basalt::core::PooledKv a, b;
        uint8_t* a_cells = static_cast<uint8_t*>(a.add(gran / 4, 32, err, false, /*shareable=*/true));
        uint8_t* a_fixed = static_cast<uint8_t*>(a.add_fixed(gran, err));
        uint8_t* b_cells = static_cast<uint8_t*>(b.add(gran / 4, 32, err, false, /*shareable=*/true));
        uint8_t* b_fixed = static_cast<uint8_t*>(b.add_fixed(gran, err));
        check(a_cells && a_fixed && b_cells && b_fixed, "PooledKv COW: open two sessions");
        a.set_unmapped(gran);
        b.set_unmapped(gran);

        bool refused = false;
        // a backs 14 positions (3.5 granules -> 4 cell granules + 1 fixed + 1 unmapped = 6 granules).
        check(a.back(14, shared, nullptr, refused, err) && shared.pool.taken() == 6 * gran,
              "PooledKv COW: a backs 6 granules");
        std::vector<uint8_t> init(4 * gran);
        for (uint64_t i = 0; i < init.size(); ++i) init[i] = pattern(i + 53);
        check(cudaMemcpy(a_cells, init.data(), init.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "PooledKv COW: seed a cells");
        check(cudaDeviceSynchronize() == cudaSuccess, "PooledKv COW: sync seed copy");

        // b shares 14 positions -> 3 complete granules shared read-only, 0 new VRAM.
        const uint64_t sh = b.share_prefix_from(a, 14, shared, err);
        check(sh == 3 * gran && err.empty() && shared.pool.taken() == 6 * gran,
              "PooledKv COW: share_prefix_from shares 3 complete granules with 0 pool charge");
        check(b.growth(14) == 3 * gran, "PooledKv COW: b growth counts only 1 tail + 1 fixed + 1 unmapped");
        check(b.back(14, shared, nullptr, refused, err) && shared.pool.taken() == 9 * gran,
              "PooledKv COW: b backs tail + fixed using 3 granules instead of 6");
        uint64_t off = 0;
        check(b.shared_prefix_for_ptr(a, b_cells, a_cells, off) == 3 * gran && off == 0,
              "PooledKv COW: shared_prefix_for_ptr reports 3 shared granules");
        check(a.pool_held() == 3 * gran && b.pool_held() == 3 * gran,
              "PooledKv COW: pool_held excludes the 3 shared granules");
        {
            std::unordered_set<unsigned long long> seen;
            const uint64_t ua = a.unique_backing(seen);
            const uint64_t ub = b.unique_backing(seen);
            check(ua == 5 * gran && ub == 2 * gran, "PooledKv COW: unique_backing deduplicates shared pages");
        }
        auto read_dev = [](const uint8_t* ptr, uint64_t n) {
            std::vector<uint8_t> h((size_t) n);
            if (cudaMemcpy(h.data(), ptr, (size_t) n, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
            return h;
        };
        // D2D copy only unshared tail [3*gran, 14*(gran/4)).
        const uint64_t tail_b = 14 * (gran / 4) - 3 * gran;
        check(cudaMemcpy(b_cells + 3 * gran, a_cells + 3 * gran, tail_b, cudaMemcpyDeviceToDevice) == cudaSuccess,
              "PooledKv COW: copy partial tail granule");
        check(read_dev(b_cells, 14 * (gran / 4)) ==
                  std::vector<uint8_t>(init.begin(), init.begin() + (ptrdiff_t) (14 * (gran / 4))),
              "PooledKv COW: shared prefix + copied tail are bit-identical");

        // A refused rewind must preserve the complete old suffix, including the private tail.
        shared.pool.set_budget(shared.pool.taken());
        check(!b.privatize_from(5, shared, nullptr, refused, err, 0, 6) && refused && b.backed() == 14 &&
              b.shared_bytes() == 3 * gran && read_dev(b_cells, 14 * (gran / 4)) == read_dev(a_cells, 14 * (gran / 4)),
              "PooledKv COW: refused rewind preserves both conversations");
        shared.pool.set_budget(10 * gran);
        check(b.privatize_bytes(5, 6) == gran && b.privatize_from(5, shared, nullptr, refused, err, 0, 6) &&
              b.shared_bytes() == 2 * gran && b.backed() == 14,
              "PooledKv COW: one free granule suffices for a mid-prefix rewind");
        check(b.trim_read_only(6, shared) && shared.pool.taken() == 9 * gran,
              "PooledKv COW: discard old tail only after privatization succeeds");
        std::vector<uint8_t> mut(gran / 4, 0x6b);
        check(cudaMemcpy(b_cells + 5 * (gran / 4), mut.data(), mut.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "PooledKv COW: write rewound position 5 on b");
        check(read_dev(a_cells, 4 * gran) == init, "PooledKv COW: a stays untouched after b rewind write");

        // Stage an extension over a different live prefix, then refuse its unshared tail and roll back.
        const auto old_b = read_dev(b_cells, 2 * gran);
        const auto old_positions = b.backed();
        shared.pool.set_budget(shared.pool.taken());
        check(b.share_prefix_from(a, 14, shared, err, true) == 3 * gran &&
              !b.back(14, shared, nullptr, refused, err) && refused, "PooledKv COW: replacement tail refused");
        b.trim(old_positions, shared);
        check(b.backed() == old_positions && read_dev(b_cells, 2 * gran) == old_b && read_dev(a_cells, 4 * gran) == init,
              "PooledKv COW: failed replacement preserves the destination and source");
        shared.pool.set_budget(12 * gran);

        // Trim a to 0 while b still holds granule 0 -> only a's private pages (3 cells + 1 fixed + 1 unmapped = 5g) return!
        a.trim(0, shared);
        check(shared.pool.taken() == 4 * gran && b.privatize_bytes(0) == 0,
              "PooledKv COW: trimming a returns only a's private bytes while b keeps granule 0 (now sole owner)");
        check(b.privatize_from(0, shared, nullptr, refused, err) && shared.pool.taken() == 4 * gran && !b.has_read_only(),
              "PooledKv COW: sole-owner flip on b allocates zero pool bytes");
        b.trim(0, shared);
        check(shared.pool.taken() == 0 && shared.reservoir.free_pages() == 6 && shared.reservoir.owned_pages() == 6,
              "PooledKv COW: all pool budget and reservoir floor pages return cleanly");
    }
    {   // A replacement that needed one tail page succeeds without ever paying for a second prefix.
        basalt::core::SharedKvPool shared;
        shared.pool.set_budget(6 * gran);
        basalt::core::PooledKv a, b;
        auto* src = static_cast<uint8_t*>(a.add(gran / 4, 16, err, false, true));
        auto* dst = static_cast<uint8_t*>(b.add(gran / 4, 16, err, false, true));
        bool refused = false;
        check(src && dst && a.back(14, shared, nullptr, refused, err) && b.back(4, shared, nullptr, refused, err),
              "prepare four source pages and one private destination page");
        check(cudaMemset(src, 17, 4 * gran) == cudaSuccess && cudaMemset(dst, 42, gran) == cudaSuccess,
              "seed distinct prefixes");
        check(b.share_prefix_from(a, 14, shared, err, true) == 3 * gran &&
              b.back(14, shared, nullptr, refused, err) && shared.pool.free() == 0,
              "stage two new aliases and reserve the private tail");
        uint8_t first = 0;
        check(cudaMemcpy(&first, dst, 1, cudaMemcpyDeviceToHost) == cudaSuccess && first == 42,
              "staging preserves the old prefix");
        check(b.share_prefix_from(a, 14, shared, err) == 3 * gran && shared.pool.free() == gran &&
              cudaMemcpy(&first, dst, 1, cudaMemcpyDeviceToHost) == cudaSuccess && first == 17,
              "commit replaces the old prefix and returns the private page");
        b.trim(0, shared);
        a.trim(0, shared);
        check(shared.pool.taken() == 0, "replacement leaves the pool balanced");
    }
    check(cudaGetLastError() == cudaSuccess, "no sticky error");
    std::printf(fails == 0 ? "elastic_array_test: ok\n" : "elastic_array_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
