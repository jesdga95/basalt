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

    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf(fails == 0 ? "kv_arena_cow_test: ok\n" : "kv_arena_cow_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
