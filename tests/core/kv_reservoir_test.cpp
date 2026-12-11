// The fixed KV pool (kv_reservoir.hpp, --kv-pool-tokens).  The reservoir creates its granules once; taking and giving
// them back moves no VRAM.  A KvArena with a reservoir active maps its pages from those granules: the arena behaves as
// it does on its own (pages zeroed, cells below a cut kept, addresses fixed), but the free VRAM stays where it was
// across every map and unmap, and a map past the pool is refused with the "no VRAM" error the serve loop waits on.
// Needs a CUDA device with virtual memory management (exits 77 without one).
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

int64_t free_vram() {
    size_t f = 0, t = 0;
    basalt::core::gpu_mem_info(&f, &t);
    return (int64_t) f;
}

// another program on the card can move free VRAM by a little between two reads; the pool is far larger than this
// slack, so it still tells "did not move" from "moved"
constexpr int64_t kSlack = 8ll << 20;
bool same(int64_t a, int64_t b) { return std::llabs(a - b) <= kSlack; }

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
    if (!basalt::core::vmm::supported() || basalt::core::vmm::granularity() == 0) {
        std::puts("no virtual memory management: skipped");
        return 77;
    }
    std::string err;
    const int64_t gran = (int64_t) basalt::core::vmm::granularity();
    // granules enough for 200000 cells of the arena below, not for its whole context
    constexpr int64_t kGranules = 128;

    // ---- the reservoir alone: accounting, refusal when empty, no VRAM moved by take/give ----
    auto* r = new basalt::core::KvReservoir();
    const int64_t f0 = free_vram();
    if (!r->create(kGranules, err)) return fail("create", err);
    if (f0 - free_vram() + kSlack < kGranules * gran) return fail("create took the VRAM");
    if (r->total_granules() != kGranules || r->free_granules() != kGranules || r->taken_bytes() != 0)
        return fail("sizes after create");
    const int64_t f1 = free_vram();
    std::vector<unsigned long long> h1, h2;
    if (!r->take(100, h1) || h1.size() != 100 || r->free_granules() != kGranules - 100) return fail("take 100");
    if (r->take(kGranules, h2) || !h2.empty() || r->free_granules() != kGranules - 100) return fail("refused when short");
    if (!same(f1, free_vram())) return fail("take moved VRAM");
    r->give(h1);
    if (r->free_granules() != kGranules) return fail("give back");
    if (!r->take(100, h2)) return fail("take again");
    {   // the same handles come back: nothing new was created
        std::vector<unsigned long long> a = h1, b = h2;
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        if (a != b) return fail("handles reused");
    }
    r->give(h2);
    if (!same(f1, free_vram())) return fail("give moved VRAM");

    // ---- an arena backed from it: the arena's behaviour, the VRAM fixed ----
    basalt::core::KvReservoir::set_active(0, r);
    constexpr int64_t kPage = 64, kPages = 4096;
    const std::vector<uint64_t> page_bytes = {kPage * 4 * 128, kPage * 4 * 128, kPage * 4 * 2 * 2, kPage * 4 * 2 * 2};
    {
        basalt::core::KvArena a;
        if (!a.open(page_bytes, kPages, kPage, err)) return fail("open", err);
        const int64_t v0 = free_vram();
        if (!a.map(10000, err) || a.cells() < 10000) return fail("map", err);
        if (r->taken_bytes() != a.mapped_bytes()) return fail("arena bytes are the pool's taken bytes");
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t b = (uint64_t) a.cells() / kPage * page_bytes[i];
            if (!all(a.array(i), b, 0)) return fail("fresh pages are zero");
            if (cudaMemset(a.array(i), (int) (i + 1), (size_t) b) != cudaSuccess) return fail("write");
        }
        std::vector<uint8_t*> base;
        for (size_t i = 0; i < page_bytes.size(); ++i) base.push_back(a.array(i));
        const int64_t c0 = a.cells();
        if (!a.map(200000, err) || a.cells() < 200000) return fail("map more", err);
        if (!same(v0, free_vram())) return fail("map moved VRAM");
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            if (a.array(i) != base[i]) return fail("address moved");
            if (!all(a.array(i), (uint64_t) c0 / kPage * page_bytes[i], (uint8_t) (i + 1))) return fail("old cells kept");
        }
        // past the pool: refused with the error the serve loop reads as "wait for room", nothing taken
        const uint64_t taken = r->taken_bytes();
        if (a.map(a.max_cells(), err)) return fail("map past the pool");
        if (err.rfind(basalt::core::kKvNoVram, 0) != 0) return fail("pool-full error", err);
        if (r->taken_bytes() < taken || a.mapped_bytes() != r->taken_bytes()) return fail("a refused map leaks handles");
        // back down: the handles return to the pool, the VRAM stays held
        if (!a.unmap(10000, err) || a.cells() != c0) return fail("unmap", err);
        if (r->taken_bytes() != a.mapped_bytes()) return fail("unmap gave the handles back");
        if (!same(v0, free_vram())) return fail("unmap moved VRAM");
        for (size_t i = 0; i < page_bytes.size(); ++i)
            if (!all(a.array(i), (uint64_t) c0 / kPage * page_bytes[i], (uint8_t) (i + 1))) return fail("kept after unmap");
        // remapped from reused handles, the new pages are zeroed again (the old contents never show through)
        if (!a.map(200000, err)) return fail("remap", err);
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t b0 = (uint64_t) c0 / kPage * page_bytes[i], b1 = (uint64_t) 200000 / kPage * page_bytes[i];
            if (!all(a.array(i) + b0, b1 - b0 - page_bytes[i], 0)) return fail("reused pages zeroed");
        }
        a.close();
        if (r->free_granules() != kGranules) return fail("close gave every handle back");
        if (!same(v0, free_vram())) return fail("close moved VRAM");
    }
    basalt::core::KvReservoir::set_active(0, nullptr);
    delete r;
    if (!same(f0, free_vram())) return fail("the reservoir's VRAM back at the end");
    std::puts("kv reservoir: granules created once, taken and given without moving VRAM; an arena on it maps, keeps, "
              "zeroes and refuses past the pool with the free VRAM fixed");
    return 0;
}
