// tests/models/qwen4exp/kv_arena_cow_test.cpp - KvArena copy-on-write prefix sharing and non-page-aligned rewinds
// (pos % page_cells != 0). Needs a CUDA device with VMM; skips (77) without one.
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"

#include <cuda_runtime.h>

#include <cstdint>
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

uint8_t byte_for(uint64_t page, uint64_t off) { return (uint8_t) ((page * 131u + off * 17u + 29u) & 0xffu); }

std::vector<uint8_t> read_bytes(const uint8_t* dev, uint64_t n) {
    std::vector<uint8_t> out((size_t) n);
    if (cudaMemcpy(out.data(), dev, (size_t) n, cudaMemcpyDeviceToHost) != cudaSuccess) out.clear();
    return out;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    using basalt::core::KvArena;
    const uint64_t gran = basalt::core::vmm::granularity();
    // QSA page layout: 4 cells per page, 40 KiB codes + 1280 B scales + 5120 B pooled per page (10-layer grouped layout).
    constexpr int64_t kPageCells = 4;
    constexpr int64_t kPages = 8192;
    const std::vector<uint64_t> page_bytes = {40960, 1280, 5120};
    const std::vector<uint64_t> tail_bytes = {0, 0, 10240};

    KvArena src, dst;
    std::string err;
    check(src.open(page_bytes, kPages, kPageCells, err, tail_bytes), "open src KvArena");
    check(dst.open(page_bytes, kPages, kPageCells, err, tail_bytes), "open dst KvArena");
    src.set_extent_cells(4096);
    dst.set_extent_cells(4096);
    check(src.map(16000, err), "map 16000 cells on src");

    // Start each rewind with shared codes and scales. Two rewind positions can occupy the same scale granule.
    constexpr uint64_t prefix_pages = 4000;
    uint64_t expected_shared = 0;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t bytes = prefix_pages * page_bytes[i];
        expected_shared += bytes / gran * gran;
        std::vector<uint8_t> host((size_t) bytes);
        for (uint64_t p = 0; p < prefix_pages; ++p)
            for (uint64_t off = 0; off < page_bytes[i]; ++off)
                host[(size_t) (p * page_bytes[i] + off)] = byte_for(p + i, off);
        check(cudaMemcpy(src.array(i), host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess, "seed source");
    }
    for (const int64_t pos : {8003, 4002, 2001}) {
        const uint64_t shared = dst.share_prefix_from(src, 16000, err);
        check(shared == expected_shared && err.empty(), "share every complete granule including scales");
        check(dst.map(16000, err), "map tail on dst");
        check(src.has_read_only() && dst.has_read_only(), "both arenas hold shared read-only prefix");
        const uint64_t p = (uint64_t) (pos / kPageCells);
        check(dst.needs_privatize(pos), "needs_privatize is true inside shared prefix");
        check(dst.privatize_bytes(pos) > 0, "privatize_bytes reports non-zero COW allocation");
        if (!dst.privatize_from(pos, err)) {
            check(false, "privatize_from non-page-aligned position");
            return 1;
        }
        check(!dst.needs_privatize(pos), "needs_privatize is false after privatization");
        check(dst.privatize_bytes(pos) == 0, "privatize_bytes is 0 after privatization");
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t bytes = page_bytes[i], off = p * bytes;
            std::vector<uint8_t> expected((size_t) bytes);
            for (uint64_t j = 0; j < bytes; ++j) expected[(size_t) j] = byte_for(p + i, j);
            check(read_bytes(dst.array(i) + off, bytes) == expected, "boundary bytes intact after rewind");
            const size_t cut = (size_t) (bytes * (pos % kPageCells) / kPageCells);
            std::vector<uint8_t> patch(expected.size() - cut, (uint8_t) (0xa0 + i));
            check(cudaMemcpy(dst.array(i) + off + cut, patch.data(), patch.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "privatized boundary is writable");
            check(read_bytes(src.array(i) + off, bytes) == expected, "source unaffected by tail write");
            for (size_t j = cut; j < expected.size(); ++j) expected[j] = patch[j - cut];
            check(read_bytes(dst.array(i) + off, bytes) == expected, "only the destination tail changed");
        }
        check(p * page_bytes[0] < gran || dst.has_read_only(), "granules below rewind point remain shared");
    }

    // Sharing a shorter (or sub-granule) prefix into a destination that already holds a longer stale read-only prefix
    // must trim the stale tail without allocating new physical pages.
    {
        int dev = 0;
        check(cudaGetDevice(&dev) == cudaSuccess, "get current device");
        uint64_t created = 0;
        const basalt::core::PageSource pages{
            [&](uint64_t bytes, bool* oom) {
                const auto handle = basalt::core::vmm::create(bytes, oom);
                if (handle) ++created;
                return handle;
            },
            [](unsigned long long handle) { basalt::core::vmm::release(handle); },
        };
        basalt::core::KvReservoir res;
        check(res.hold(gran, gran, pages, err), "hold reservoir floor for stale-tail test");
        KvArena::set_card_reservoir(dev, &res);
        KvArena long_src, short_src, reused_dst;
        check(long_src.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  short_src.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  reused_dst.open(page_bytes, kPages, kPageCells, err, tail_bytes),
              "open arenas for stale-tail trim test");
        KvArena::set_card_reservoir(dev, nullptr);
        check(long_src.map(16000, err) && short_src.map(4000, err), "map long_src and short_src");

        const uint64_t created_before_share = created;
        const uint64_t long_shared = reused_dst.share_prefix_from(long_src, 16000, err);
        check(long_shared == expected_shared && err.empty() && created == created_before_share,
              "initial 16000-cell share allocates no physical pages");

        // Case 1: share a shorter 4000-cell prefix (codes share >= 1 granule; scales/pooled share fewer or 0).
        uint64_t expected_short = 0;
        for (size_t i = 0; i < page_bytes.size(); ++i) expected_short += (1000ull * page_bytes[i]) / gran * gran;
        const uint64_t short_shared = reused_dst.share_prefix_from(short_src, 4000, err);
        check(short_shared == expected_short && err.empty(), "shorter share succeeds over longer stale read-only prefix");
        check(created == created_before_share, "trimming stale read-only tail allocates zero physical pages");
        check(reused_dst.mapped_bytes() == expected_short, "stale read-only tail past shorter share is unmapped");
        check(!reused_dst.needs_privatize(4000), "no read-only pages remain at or past shorter prefix");
        check(reused_dst.map(4000, err), "re-backing trimmed tail succeeds");

        // Case 2: share a sub-page prefix (2 cells -> 0 shared granules) into a destination holding 16000 shared cells.
        check(reused_dst.share_prefix_from(long_src, 16000, err) == expected_shared && err.empty(),
              "re-establish 16000-cell shared prefix");
        const uint64_t created_before_zero = created;
        const uint64_t zero_shared = reused_dst.share_prefix_from(short_src, 2, err);
        check(zero_shared == 0 && err.empty(), "sub-page share over stale read-only prefix succeeds");
        check(created == created_before_zero, "sub-page stale-tail trim allocates zero physical pages");
        check(!reused_dst.has_read_only() && reused_dst.mapped_bytes() == 0,
              "all stale read-only pages are unmapped when new prefix shares 0 granules");
        check(long_src.mapped_bytes() > 0 && long_src.shared_bytes() == 0,
              "long_src stays backed with zero shared bytes after reused_dst unmaps");
    }

    // Usable/shareable classification and 131072-cell multi-granule preservation across COW reset, rewind, and shorter share.
    {
        KvArena rope_only;
        check(rope_only.open({4096}, 1024, kPageCells, err), "open contents-only arena");
        rope_only.set_contents(0, std::vector<uint8_t>(4096, 1));
        check(rope_only.usable() && !rope_only.has_shareable(), "contents-only arena is usable and non-shareable");
        check(src.usable() && src.has_shareable(), "KV cache arena is usable and shareable");

        constexpr int64_t kLongPages = 32768;   // 131072 cells (4 cells/page)
        KvArena s0, s1, s_short;
        check(s0.open(page_bytes, kLongPages, kPageCells, err, tail_bytes) &&
                  s1.open(page_bytes, kLongPages, kPageCells, err, tail_bytes) &&
                  s_short.open(page_bytes, kLongPages, kPageCells, err, tail_bytes),
              "open 131072-cell arenas");
        s0.set_extent_cells(4096);
        s1.set_extent_cells(4096);
        s_short.set_extent_cells(4096);
        check(s0.map(20000, err) && s_short.map(4000, err), "map 131072-cell sources");

        const uint64_t seed_bytes = 4000ull * page_bytes[0];   // 16000 cells of codes
        std::vector<uint8_t> s0_seed((size_t) seed_bytes);
        for (uint64_t p = 0; p < 4000; ++p)
            for (uint64_t off = 0; off < page_bytes[0]; ++off)
                s0_seed[(size_t) (p * page_bytes[0] + off)] = byte_for(p + 11, off);
        check(cudaMemcpy(s0.array(0), s0_seed.data(), s0_seed.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "seed 131072-cell source");

        // 1. Admitted 32768 cells with 16000 COW-shared prefix -> drop to 0 -> preserve floor back to 32768 (zero_slot / restore).
        check(s1.share_prefix_from(s0, 16000, err) > 0 && err.empty(), "share 16000 prefix into s1");
        check(s1.map(32768, err) && s1.cells() >= 32768, "back 32768 admitted cells on s1");
        const int64_t prev_cells = s1.cells();
        check(s1.unmap(0, err) && s1.cells() == 0, "drop shared prefix to 0");
        check(s1.map(prev_cells, err) && s1.cells() >= prev_cells, "restore full prev_cells floor after drop");
        std::vector<uint8_t> marker(page_bytes[0], 0x5a);
        const uint64_t far_off = (uint64_t) (32764 / kPageCells) * page_bytes[0];
        check(cudaMemcpy(s1.array(0) + far_off, marker.data(), marker.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "write near end of preserved 32768-cell floor after zero/restore");
        check(read_bytes(s0.array(0), seed_bytes) == s0_seed, "sibling s0 unchanged after drop+reback+write");

        // 2. Admitted 32768 cells with 16000 shared prefix -> rewind at 4002 (trim stale RO past 4096) -> preserve 32768 floor.
        check(s1.share_prefix_from(s0, 16000, err) > 0 && err.empty(), "re-share 16000 prefix into s1");
        check(s1.map(32768, err) && s1.cells() >= 32768, "back 32768 cells before rewind");
        const int64_t rewind_prev = s1.cells();
        check(s1.unmap(4096, err) && s1.privatize_from(4002, err), "trim stale RO tail and privatize rewind point");
        check(s1.map(rewind_prev, err) && s1.cells() >= rewind_prev, "restore full floor after rewind trim");
        const uint64_t mid_off = (uint64_t) ((4002 + 749) / kPageCells) * page_bytes[0];
        check(cudaMemcpy(s1.array(0) + mid_off, marker.data(), marker.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(s1.array(0) + far_off, marker.data(), marker.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "write +749 and tail cells after rewind without unmapped fault");
        check(read_bytes(s0.array(0), seed_bytes) == s0_seed, "sibling s0 unchanged after rewind+tail writes");

        // 3. Already-admitted 32768 cells with 16000 shared prefix -> shorter 4000-cell share trims stale RO -> restore 32768 floor.
        check(s1.share_prefix_from(s0, 16000, err) > 0 && err.empty(), "re-share 16000 prefix before shorter share");
        check(s1.map(32768, err) && s1.cells() >= 32768, "back 32768 cells before shorter share");
        const int64_t copy_prev = s1.cells();
        check(s1.share_prefix_from(s_short, 4000, err) > 0 && err.empty(), "shorter share trims stale RO tail");
        check(s1.map(copy_prev, err) && s1.cells() >= copy_prev, "restore full floor after shorter share");
        check(cudaMemcpy(s1.array(0) + mid_off, marker.data(), marker.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                  cudaMemcpy(s1.array(0) + far_off, marker.data(), marker.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "write +749 and tail cells after shorter share without unmapped fault");
        check(s0.usable() && s1.usable() && s_short.usable(), "all 131072-cell arenas remain usable");
    }

    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf(fails == 0 ? "kv_arena_cow_test: ok\n" : "kv_arena_cow_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
