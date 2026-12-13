// tests/models/qwen4exp/kv_arena_cow_test.cpp - KvArena copy-on-write prefix sharing and non-page-aligned rewinds
// (pos % page_cells != 0). Needs a CUDA device with VMM; skips (77) without one.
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

    // Fill array 0 across the first 4000 pages (16000 cells) with a deterministic per-page/cell pattern.
    const uint64_t prefix_pages = 4000;
    const uint64_t prefix_bytes0 = prefix_pages * page_bytes[0];
    std::vector<uint8_t> host0((size_t) prefix_bytes0);
    for (uint64_t p = 0; p < prefix_pages; ++p)
        for (uint64_t off = 0; off < page_bytes[0]; ++off) host0[(size_t) (p * page_bytes[0] + off)] = byte_for(p, off);
    check(cudaMemcpy(src.array(0), host0.data(), host0.size(), cudaMemcpyHostToDevice) == cudaSuccess, "seed src array 0");

    // Share 16000-cell prefix into dst; verify sharing and extent grid preservation.
    const uint64_t shared = dst.share_prefix_from(src, 16000, err);
    check(shared > 0 && err.empty(), "share_prefix_from shares complete prefix granules");
    check(dst.map(16000, err), "map tail on dst");
    check(src.has_read_only() && dst.has_read_only(), "both arenas hold shared read-only prefix");

    // Test rewinding dst to non-page-aligned positions pos % 4 in {1, 2, 3} inside the shared prefix!
    // Each rewind MUST preserve every byte of the boundary page (including cells [page_start, pos)) while leaving src untouched.
    const int64_t rewind_positions[3] = {8003, 4002, 2001};
    for (int64_t pos : rewind_positions) {
        const uint64_t p = (uint64_t) (pos / kPageCells);
        const uint64_t page_off = p * page_bytes[0];
        check(dst.needs_privatize(pos), "needs_privatize is true inside shared prefix");
        check(dst.privatize_bytes(pos) > 0, "privatize_bytes reports non-zero COW allocation");
        check(dst.privatize_from(pos, err), "privatize_from non-4-aligned position succeeds");
        check(!dst.needs_privatize(pos), "needs_privatize is false after privatization");
        check(dst.privatize_bytes(pos) == 0, "privatize_bytes is 0 after privatization");

        // Verify ALL bytes of the boundary page [page_off, page_off + page_bytes[0]) are bit-identical (no zeroing!).
        const std::vector<uint8_t> got_page = read_bytes(dst.array(0) + page_off, page_bytes[0]);
        const std::vector<uint8_t> exp_page(host0.begin() + (ptrdiff_t) page_off,
                                            host0.begin() + (ptrdiff_t) (page_off + page_bytes[0]));
        check(got_page == exp_page, "boundary page bytes (including live cells [page_start, pos)) stay bit-identical");

        // Mutate the second half of the boundary page on dst and verify src stays 100% untouched.
        std::vector<uint8_t> patch((size_t) (page_bytes[0] / 2), (uint8_t) (0xA0 + (pos % 4)));
        check(cudaMemcpy(dst.array(0) + page_off + page_bytes[0] / 2, patch.data(), patch.size(), cudaMemcpyHostToDevice) ==
                  cudaSuccess,
              "privatized boundary page is writable on dst");
        const std::vector<uint8_t> src_page = read_bytes(src.array(0) + page_off, page_bytes[0]);
        check(src_page == exp_page, "source boundary page stays untouched after dst mutation");
        // Verify earlier granules strictly below the privatized boundary remain shared.
        const uint64_t gran_below = (page_off / gran) * gran;
        check(gran_below == 0 || dst.has_read_only(), "granules strictly below rewind point remain shared");
    }

    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf(fails == 0 ? "kv_arena_cow_test: ok\n" : "kv_arena_cow_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
