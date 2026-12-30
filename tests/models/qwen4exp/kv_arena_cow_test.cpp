// tests/models/qwen4exp/kv_arena_cow_test.cpp - KvArena copy-on-write prefix sharing and non-page-aligned rewinds
// (pos % page_cells != 0). Needs a CUDA device with VMM; skips (77) without one.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_reservoir.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "models/qwen4exp/serve/regrow_refill.hpp"
#include "models/qwen4exp/decode/host_kv.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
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

#ifdef BASALT_TEST_VMM_FAULTS
int g_fail_map_only_at = 0;
int g_fail_set_access_at = 0;
int g_fail_map_host_at = 0;
bool g_host_oom = false;
int g_map_only_hits = 0;
int g_set_access_hits = 0;
int g_map_host_hits = 0;

void reset_vmm_faults() {
    g_host_oom = false;
    g_fail_map_only_at = g_fail_set_access_at = g_fail_map_host_at = 0;
    g_map_only_hits = g_set_access_hits = g_map_host_hits = 0;
}
#endif
}  // namespace

#ifdef BASALT_TEST_VMM_FAULTS
extern "C" {
bool __real__ZN6basalt4core3vmm8map_onlyEPhmy(uint8_t* va, uint64_t bytes, unsigned long long handle);
bool __wrap__ZN6basalt4core3vmm8map_onlyEPhmy(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (g_fail_map_only_at > 0 && --g_fail_map_only_at == 0) { ++g_map_only_hits; return false; }
    return __real__ZN6basalt4core3vmm8map_onlyEPhmy(va, bytes, handle);
}
bool __real__ZN6basalt4core3vmm10set_accessEPhmbPb(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory);
bool __wrap__ZN6basalt4core3vmm10set_accessEPhmbPb(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory) {
    if (g_fail_set_access_at > 0 && --g_fail_set_access_at == 0) {
        ++g_set_access_hits;
        if (out_of_memory) *out_of_memory = false;
        return false;
    }
    return __real__ZN6basalt4core3vmm10set_accessEPhmbPb(va, bytes, read_only, out_of_memory);
}
unsigned long long __real__ZN6basalt4core3vmm8map_hostEPhmPb(uint8_t* va, uint64_t bytes, bool* out_of_memory);
unsigned long long __wrap__ZN6basalt4core3vmm8map_hostEPhmPb(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (g_fail_map_host_at > 0 && --g_fail_map_host_at == 0) {
        ++g_map_host_hits;
        if (out_of_memory) *out_of_memory = g_host_oom;
        return 0;
    }
    return __real__ZN6basalt4core3vmm8map_hostEPhmPb(va, bytes, out_of_memory);
}
}
#endif

// Two ranks, two layers, both K and V. Cross a host mapping boundary in the middle of a page.
static void check_host_kv(uint64_t gran) {
    constexpr int64_t cells = 262144, page_cells = 4;
    constexpr uint64_t page_bytes = 4 * 144;
    if (gran >= (cells / page_cells) * page_bytes) return;
    basalt::core::QsaHostKv a, b;
    std::string err;
    if (!a.open(2, cells / page_cells, page_cells, page_bytes, err) ||
        !b.open(2, cells / page_cells, page_cells, page_bytes, err)) {
        check(false, err.c_str());
        return;
    }
    const int64_t boundary = (int64_t) (gran / page_bytes) * page_cells;
    uint8_t* addr[8];
    for (int i = 0; i < 8; ++i) {
        addr[i] = (i < 4 ? a : b).plane((i / 2) % 2, i % 2);
        addr[i][0] = (uint8_t) (i + 1);
    }
    uint64_t refused = 0;
    check(a.ensure(boundary, &b, refused, err) && a.backed() == 4 * gran && b.backed() == 4 * gran,
          "a full last page fits the initial host mapping");
    check(a.cells() == boundary && b.cells() == boundary, "only complete pages can be copied");
    const uint64_t reserve = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(UINT64_MAX);
    bool known = false;
    (void) basalt::platform::ram_budget(&known);
    if (known) check(!a.ensure(boundary + 1, &b, refused, err) && refused == 8 * gran, "growth reports both ranks to RAM admission");
    basalt::platform::set_ram_reserve(reserve);
#ifdef BASALT_TEST_VMM_FAULTS
    for (int fail = 1; fail <= 8; ++fail) {
        reset_vmm_faults();
        g_host_oom = true;
        g_fail_map_host_at = fail;
        check(!a.ensure(boundary + 1, &b, refused, err) && refused == 8 * gran && g_map_host_hits == 1,
              "allocation failure on either rank refuses growth");
        check(a.usable() && b.usable() && a.backed() == 4 * gran && b.backed() == 4 * gran,
              "allocation rollback restores both ranks");
    }
    reset_vmm_faults();
#endif
    check(a.ensure(boundary + 1, &b, refused, err) && !refused && a.backed() == 8 * gran && b.backed() == 8 * gran,
          "a partial page across the boundary needs the next granule");
    check(a.ensure(cells, &b, refused, err) && a.cells() >= cells, "grow through the context ceiling");
    check(!a.ensure(cells + 1, &b, refused, err) && !refused, "reject requests past the context ceiling");
    check(a.trim(0) && b.trim(1) && a.backed() == 4 * gran && b.backed() == 4 * gran,
          "a fresh request keeps only the initial mappings");
    for (int i = 0; i < 8; ++i) {
        check(addr[i] == (i < 4 ? a : b).plane((i / 2) % 2, i % 2) && addr[i][0] == i + 1,
              "growth and trim preserve addresses and the original bytes");
    }
    check(a.ensure(cells, nullptr, refused, err) && b.backed() == 4 * gran, "one rank can grow alone");
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !basalt::core::vmm::supported()) {
        cudaGetLastError();
        std::puts("no CUDA device with virtual memory management: skipped");
        return 77;
    }
    if (const auto g = basalt::core::vmm::host_granularity()) check_host_kv(g);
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

    // Two slots sharing a read-only prefix alongside a segmented open_sized ExpertCache:
    // share prefix -> lend part of segmented arena (verifying multi-granule segment snapping) ->
    // privatize slot1 while slot0 still owns the prefix -> constrained/failed regrow (including
    // stopping at full_bytes < full_mapped_bytes and a failed refill sync) -> retry to full ->
    // verify mapped_bytes, usable slots, expert bytes, and both slots' KV against isolated references.
    {
        using namespace basalt::models::qwen4exp::serve;
        constexpr int64_t kBlob = 1 << 20, kSlots = 96, kSeg = 8ll << 20;
        constexpr int64_t kLayers = 4, kExperts = 32;
        basalt::core::ExpertCache xc;
        xc.set_segment_bytes(kSeg);
        check(xc.open_sized(std::vector<int64_t>(kSlots, kBlob), kLayers, kExperts, err),
              "open segmented open_sized ExpertCache alongside COW slots");
        const int64_t full_bytes = kSlots * kBlob;
        const int64_t full_mapped = xc.full_mapped_bytes();
        check(xc.segmented() && xc.slots() == kSlots && xc.mapped_bytes() == full_mapped && full_mapped > full_bytes,
              "initial segmented arena mapped_bytes and usable slots include kReadPast tail");

        std::vector<std::vector<uint8_t>> blobs((size_t) kSlots, std::vector<uint8_t>((size_t) kBlob));
        std::vector<int32_t> host_res((size_t) (kLayers * kExperts), basalt::core::kNotResident);
        for (int64_t s = 0; s < kSlots; ++s) {
            std::fill(blobs[(size_t) s].begin(), blobs[(size_t) s].end(), (uint8_t) ((s * 13 + 5) & 0xff));
            const int64_t l = s / kExperts, ex = s % kExperts;
            check(xc.admit(l, ex) == (int32_t) s, "admit expert slot");
            check(xc.fill_slot_blocking((int32_t) s, blobs[(size_t) s].data(), err), "seed expert slot");
            host_res[(size_t) s] = (int32_t) s;
        }
        std::vector<std::pair<int32_t, int32_t>> evicted;
        auto record_evicted = [&] {
            const int64_t live = xc.slots();
            for (size_t i = 0; i < host_res.size(); ++i)
                if (host_res[i] >= live) {
                    evicted.emplace_back((int32_t) i, host_res[i]);
                    host_res[i] = basalt::core::kNotResident;
                }
        };
        auto verify_live_experts = [&] {
            for (int64_t s = 0; s < xc.slots(); ++s)
                if (host_res[(size_t) s] == (int32_t) s && !xc.verify_slot((int32_t) s, blobs[(size_t) s].data(), err))
                    return false;
            return true;
        };

        // Step 1: start two slots sharing a 16,000-cell read-only prefix, with two isolated reference arenas.
        KvArena slot0, slot1, ref0, ref1;
        check(slot0.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  slot1.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  ref0.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  ref1.open(page_bytes, kPages, kPageCells, err, tail_bytes),
              "open two COW slots and two isolated reference arenas");
        slot0.set_extent_cells(4096);
        slot1.set_extent_cells(4096);
        ref0.set_extent_cells(4096);
        ref1.set_extent_cells(4096);
        check(slot0.map(16000, err) && ref0.map(16000, err) && ref1.map(16000, err),
              "map 16,000-cell prefix on slot0 and references");
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t bytes = prefix_pages * page_bytes[i];
            std::vector<uint8_t> host((size_t) bytes);
            for (uint64_t p = 0; p < prefix_pages; ++p)
                for (uint64_t off = 0; off < page_bytes[i]; ++off)
                    host[(size_t) (p * page_bytes[i] + off)] = byte_for(p + i + 11, off);
            check(cudaMemcpy(slot0.array(i), host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(ref0.array(i), host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(ref1.array(i), host.data(), host.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "seed shared prefix into slot0 and isolated references");
        }
        const uint64_t shared = slot1.share_prefix_from(slot0, 16000, err);
        check(shared == expected_shared && err.empty() && slot1.map(16000, err),
              "slot1 shares read-only prefix from slot0");
        // Copy unshared sub-granule prefix tail from slot0 into slot1 (matching Engine::slot_copy_cells).
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t full_b = prefix_pages * page_bytes[i];
            const uint64_t shared_b = full_b / gran * gran;
            if (full_b > shared_b)
                check(cudaMemcpy(slot1.array(i) + shared_b, slot0.array(i) + shared_b, (size_t) (full_b - shared_b),
                                 cudaMemcpyDeviceToDevice) == cudaSuccess,
                      "copy unshared sub-granule prefix tail into slot1");
        }
        check(slot0.has_read_only() && slot1.has_read_only() && slot1.shared_bytes() == expected_shared,
              "both slots hold shared read-only prefix");

        auto check_arena_eq = [&](const KvArena& got, const KvArena& want, uint64_t pages_n, const char* what) {
            for (size_t i = 0; i < page_bytes.size(); ++i) {
                const uint64_t n = pages_n * page_bytes[i];
                if (read_bytes(got.array(i), n) != read_bytes(want.array(i), n)) {
                    check(false, what);
                    return;
                }
            }
            check(true, what);
        };

        // Step 2: lend part of the segmented arena (also checking graph_room_side multi-granule segment snapping).
        // With kSlots=96 (96 MiB) + kReadPast rounded to 2 MiB gran -> full_mapped=98 MiB (segments 0..88..96..98).
        const int64_t shortfall = 10ll << 20;   // 10 MiB on 8 MiB segments
        const int64_t raw_keep = (xc.mapped_bytes() - shortfall) / (int64_t) gran * (int64_t) gran;
        const int64_t snapped_keep = xc.seg_start_below(raw_keep + 1);
        check(snapped_keep == full_bytes - kSeg && full_mapped - snapped_keep >= shortfall,
              "segment-snapped keep frees at least the requested shortfall on multi-granule segments");
        check(xc.shrink(snapped_keep, err), "lend two segments from segmented arena");
        record_evicted();
        check(xc.mapped_bytes() == snapped_keep && xc.slots() == (snapped_keep / kBlob) - 1 &&
                  xc.device_slot((int32_t) (xc.slots() - 1)) != nullptr &&
                  xc.device_slot((int32_t) xc.slots()) == nullptr,
              "mapped_bytes and usable slots updated cleanly after first lend");
        check(verify_live_experts(), "kept expert slots intact after first lend");
        check_arena_eq(slot0, ref0, prefix_pages, "slot0 prefix intact after first lend");
        check_arena_eq(slot1, ref1, prefix_pages, "slot1 prefix intact after first lend");

        // Step 3: privatize slot1 while slot0 still owns the read-only prefix (first verify tight-budget refusal).
        constexpr int64_t kRewindPos = 4002;
        std::string perr;
        check(!slot1.privatize_from(kRewindPos, perr, 1ull << 50) &&
                  perr.rfind(basalt::core::kKvNoVram, 0) == 0 && slot1.needs_privatize(kRewindPos),
              "constrained keep_free refuses privatization without corrupting shared prefix");
        check(xc.shrink(64ll << 20, err), "lend additional segments down to 64 MiB");
        record_evicted();
        check(xc.mapped_bytes() == (64ll << 20) && xc.slots() == 63 &&
                  xc.device_slot(62) != nullptr && xc.device_slot(63) == nullptr,
              "mapped_bytes and usable slots at 64 MiB after second lend");
        check(slot1.privatize_from(kRewindPos, err) && !slot1.needs_privatize(kRewindPos) &&
                  slot0.has_read_only() && slot1.has_read_only(),
              "slot1 privatizes from non-page-aligned pos while slot0 still owns read-only prefix");

        // Advance both slots independently past their divergence points (simulating concurrent decode of both slots).
        constexpr int64_t kEndCells = 16400;
        constexpr uint64_t kEndPages = kEndCells / kPageCells;
        check(slot0.map(kEndCells, err) && ref0.map(kEndCells, err) &&
                  slot1.map(kEndCells, err) && ref1.map(kEndCells, err),
              "map independent decode tails on both slots and isolated references");
        const uint64_t cut_page = (uint64_t) (kRewindPos / kPageCells);
        for (size_t i = 0; i < page_bytes.size(); ++i) {
            const uint64_t pb = page_bytes[i];
            const uint64_t cut_byte = cut_page * pb + pb * (uint64_t) (kRewindPos % kPageCells) / kPageCells;
            const uint64_t s1_len = kEndPages * pb - cut_byte;
            std::vector<uint8_t> s1_tail((size_t) s1_len, (uint8_t) (0xb0 + i));
            check(cudaMemcpy(slot1.array(i) + cut_byte, s1_tail.data(), s1_tail.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(ref1.array(i) + cut_byte, s1_tail.data(), s1_tail.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "write independent privatized suffix to slot1 and ref1");
            const uint64_t s0_off = prefix_pages * pb, s0_len = (kEndPages - prefix_pages) * pb;
            std::vector<uint8_t> s0_tail((size_t) s0_len, (uint8_t) (0xc0 + i));
            check(cudaMemcpy(slot0.array(i) + s0_off, s0_tail.data(), s0_tail.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
                      cudaMemcpy(ref0.array(i) + s0_off, s0_tail.data(), s0_tail.size(), cudaMemcpyHostToDevice) == cudaSuccess,
                  "write independent decode suffix to slot0 and ref0");
        }
        check_arena_eq(slot0, ref0, kEndPages, "slot0 matches isolated ref0 after slot1 privatization and decode");
        check_arena_eq(slot1, ref1, kEndPages, "slot1 matches isolated ref1 after privatization and decode");

        // Step 4: constrained regrow stopping at full_bytes < full_mapped_bytes, plus failed refill sync and retry.
        check(xc.grow(full_bytes, err) && xc.mapped_bytes() == full_bytes && xc.slots() == kSlots - 1 &&
                  xc.device_slot((int32_t) (kSlots - 2)) != nullptr &&
                  xc.device_slot((int32_t) (kSlots - 1)) == nullptr,
              "constrained regrow to full_bytes leaves final slot retired pending kReadPast tail");
        auto choose = [&](int32_t i, int32_t, const std::vector<char>& queued) -> int64_t {
            return host_res[(size_t) i] < 0 && !queued[(size_t) i] ? (int64_t) i : kRefillDrop;
        };
        auto queue = [&](const RegrowFills& todo, std::string& ferr) {
            for (const auto& [pick, slot] : todo)
                if (!xc.fill_slot_queued(slot, blobs[(size_t) pick].data(), ferr)) return false;
            return true;
        };
        RegrowFills fills;
        std::string rerr;
        const auto host_res_before_fail = host_res;
        const auto evicted_before_fail = evicted;
        check(!regrow_refill(evicted, host_res, xc.slots(), choose, queue,
                             [](std::string& ferr) { ferr = "injected constrained sync failure"; return false; },
                             fills, rerr),
              "failed regrow refill sync rejects without publishing unlanded slots");
        check(host_res == host_res_before_fail && evicted == evicted_before_fail && fills.empty() &&
                  regrow_needed(xc.mapped_bytes(), full_mapped, evicted, xc.slots()),
              "failed refill leaves host table, eviction list, and regrow_needed intact");
        check(xc.sync_queued(err), "drain queued copies before retry");
        rerr.clear();
        check(regrow_refill(evicted, host_res, xc.slots(), choose, queue,
                            [&](std::string& ferr) { return xc.sync_queued(ferr); }, fills, rerr) &&
                  rerr.empty(),
              "retry refill at constrained live_slots succeeds for slots below kReadPast boundary");
        for (const auto& [pick, slot] : fills) xc.restore(pick / kExperts, pick % kExperts, slot);
        check(xc.mapped_bytes() == full_bytes && xc.slots() == kSlots - 1 && evicted.size() == 1 &&
                  evicted[0].second == kSlots - 1 && !regrow_refill_due(evicted, xc.slots()) &&
                  regrow_needed(xc.mapped_bytes(), full_mapped, evicted, xc.slots()) && verify_live_experts(),
              "partial regrow restores 95 slots and keeps regrow_needed true for padding-only final slot");

        // Step 5: relax budget and retry regrow to full_mapped_bytes.
        check(xc.grow(full_mapped, err) && xc.mapped_bytes() == full_mapped && xc.slots() == kSlots &&
                  xc.device_slot((int32_t) (kSlots - 1)) != nullptr,
              "retry regrow maps full_mapped_bytes and restores final usable slot");
        check(regrow_refill(evicted, host_res, xc.slots(), choose, queue,
                            [&](std::string& ferr) { return xc.sync_queued(ferr); }, fills, rerr) &&
                  fills.size() == 1 && evicted.empty() &&
                  !regrow_needed(xc.mapped_bytes(), full_mapped, evicted, xc.slots()),
              "final refill restores slot 95 and clears eviction list");
        for (const auto& [pick, slot] : fills) xc.restore(pick / kExperts, pick % kExperts, slot);
        check(verify_live_experts(), "all 96 expert slots match host blobs byte-for-byte after retry");

        // Also verify empty-evicted tail shrink still trips regrow_needed until full_mapped_bytes is remapped.
        check(xc.shrink(full_bytes, err) && xc.mapped_bytes() == full_bytes && xc.slots() == kSlots - 1 &&
                  regrow_needed(xc.mapped_bytes(), full_mapped, evicted, xc.slots()),
              "unmapped padding tail with empty evicted list keeps regrow_needed true");
        check(xc.grow(full_mapped, err) && xc.mapped_bytes() == full_mapped && xc.slots() == kSlots &&
                  !regrow_needed(xc.mapped_bytes(), full_mapped, evicted, xc.slots()),
              "remapping padding tail restores full usable slots and clears regrow_needed");

        // Final check: both slots still match their isolated references byte-for-byte after all lend/regrow steps.
        check_arena_eq(slot0, ref0, kEndPages, "slot0 still matches isolated ref0 after full regrow");
        check_arena_eq(slot1, ref1, kEndPages, "slot1 still matches isolated ref1 after full regrow");
        xc.close();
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

#ifdef BASALT_TEST_VMM_FAULTS
    // Injected partial VMM mapping/access failures: verify rollback leaves no usable partial arena, releases
    // physical pages back to the reservoir/driver, and lets a fresh slot reuse those pages cleanly.
    {
        int dev = 0;
        check(cudaGetDevice(&dev) == cudaSuccess, "get current device for fault-injection suite");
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
        // Hold a large enough floor so all slot mappings stay inside the reservoir and reuse is directly observable.
        const uint64_t floor_bytes = 512ull << 20;
        basalt::core::KvReservoir res;
        check(res.hold(floor_bytes, gran, pages, err), "hold reservoir floor for fault-injection suite");
        auto vram_free_mib = [] {
            size_t fb = 0, tb = 0;
            (void) basalt::core::gpu_mem_info(&fb, &tb);
            return (double) fb / (1024.0 * 1024.0);
        };
        KvArena::set_card_reservoir(dev, &res);
        KvArena f_src, f_map_bad, f_share_bad, f_priv_bad, f_fresh;
        check(f_src.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  f_map_bad.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  f_share_bad.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  f_priv_bad.open(page_bytes, kPages, kPageCells, err, tail_bytes) &&
                  f_fresh.open(page_bytes, kPages, kPageCells, err, tail_bytes),
              "open arenas for VMM fault-injection suite");
        KvArena::set_card_reservoir(dev, nullptr);
        for (KvArena* a : {&f_src, &f_map_bad, &f_share_bad, &f_priv_bad, &f_fresh}) a->set_extent_cells(4096);
        check(f_src.map(16000, err), "map fault-injection source arena");
        const uint64_t seed_bytes = prefix_pages * page_bytes[0];
        std::vector<uint8_t> seed((size_t) seed_bytes);
        for (uint64_t p = 0; p < prefix_pages; ++p)
            for (uint64_t off = 0; off < page_bytes[0]; ++off)
                seed[(size_t) (p * page_bytes[0] + off)] = byte_for(p + 37, off);
        check(cudaMemcpy(f_src.array(0), seed.data(), seed.size(), cudaMemcpyHostToDevice) == cudaSuccess,
              "seed fault-injection source");

        // 1. Partial mapping failure during KvArena::map() on array 1 (after array 0 mapped 80+ granules).
        const uint64_t free_before_map = res.free_bytes();
        const uint64_t created_before_map = created;
        const double vram_before_map = vram_free_mib();
        reset_vmm_faults();
        g_fail_map_only_at = 82;   // inside array 1 after array 0 completed
        check(!f_map_bad.map(16000, err) && g_map_only_hits == 1, "partial map_only failure aborts KvArena::map");
        reset_vmm_faults();
        check(!f_map_bad.usable() && f_map_bad.cells() == 0 && f_map_bad.mapped_bytes() == 0,
              "partial map rollback leaves no usable partial arena");
        check(!f_map_bad.map(4000, err), "poisoned arena refuses subsequent map");
        const uint64_t free_after_map_fail = res.free_bytes();
        const double vram_after_map_fail = vram_free_mib();
        check(free_after_map_fail == free_before_map,
              "partial map rollback returns all physical pages to reservoir");
        check(f_fresh.map(16000, err) && f_fresh.usable() && f_fresh.cells() >= 16000,
              "fresh slot maps cleanly after partial map failure");
        const uint64_t created_after_map_retry = created;
        const double vram_after_map_retry = vram_free_mib();
        std::printf("fault[map_only]: res_free_mib before=%.1f after_rollback=%.1f after_retry=%.1f "
                    "vram_free_mib before=%.1f after_rollback=%.1f after_retry=%.1f created_delta=%llu\n",
                    free_before_map / 1048576.0, free_after_map_fail / 1048576.0, res.free_bytes() / 1048576.0,
                    vram_before_map, vram_after_map_fail, vram_after_map_retry,
                    (unsigned long long) (created_after_map_retry - created_before_map));
        check(created_after_map_retry == created_before_map,
              "fresh slot reuses released reservoir pages without extra allocations");
        check(f_fresh.unmap(0, err) && res.free_bytes() == free_before_map, "fresh slot unmaps back to reservoir");

        // 2. Partial access failure during KvArena::share_prefix_from() (array 0 succeeds, array 1 set_access fails).
        reset_vmm_faults();
        g_fail_set_access_at = 3;   // array 0 dst+src = calls 1..2; array 1 dst set_access = call 3
        check(f_share_bad.share_prefix_from(f_src, 16000, err) == 0 && !err.empty() && g_set_access_hits == 1,
              "set_access failure aborts KvArena::share_prefix_from");
        reset_vmm_faults();
        check(!f_share_bad.usable() && f_share_bad.cells() == 0 && f_share_bad.mapped_bytes() == 0 &&
                  f_share_bad.shared_bytes() == 0,
              "share_prefix_from access-failure rollback leaves no usable partial arena");
        check(f_src.usable() && f_src.shared_bytes() == 0 && read_bytes(f_src.array(0), seed_bytes) == seed,
              "source arena stays usable and byte-exact after destination share access failure");
        check(res.free_bytes() == free_before_map, "failed share leaks zero reservoir pages");

        // 3. Access failure during KvArena::privatize_from() remap: verify rollback releases both prior tail and
        // newly allocated COW page, leaves no usable partial arena, and fresh slot reuses the released pages.
        check(f_priv_bad.share_prefix_from(f_src, 16000, err) == expected_shared && err.empty(),
              "share prefix into f_priv_bad");
        check(f_priv_bad.map(16000, err), "map tail on f_priv_bad");
        const uint64_t free_with_priv_bad = res.free_bytes();
        const uint64_t created_before_priv = created;
        const double vram_before_priv = vram_free_mib();
        reset_vmm_faults();
        g_fail_set_access_at = 2;   // call 1 = tmp_va RW, call 2 = remapped base_+off RW
        check(!f_priv_bad.privatize_from(8003, err) && g_set_access_hits == 1,
              "remap set_access failure aborts KvArena::privatize_from");
        reset_vmm_faults();
        check(!f_priv_bad.usable() && f_priv_bad.cells() == 0 && f_priv_bad.mapped_bytes() == 0 &&
                  f_priv_bad.shared_bytes() == 0,
              "privatize_from access-failure rollback leaves no usable partial arena");
        const uint64_t free_after_priv_fail = res.free_bytes();
        const double vram_after_priv_fail = vram_free_mib();
        check(free_after_priv_fail == free_before_map && free_after_priv_fail > free_with_priv_bad,
              "privatize_from failure releases all private tail and COW pages back to reservoir");
        check(f_src.usable() && f_src.shared_bytes() == 0 && read_bytes(f_src.array(0), seed_bytes) == seed,
              "source arena stays usable and byte-exact after privatize access failure");
        check(f_fresh.share_prefix_from(f_src, 16000, err) == expected_shared && err.empty(),
              "fresh slot shares prefix after privatize access failure");
        check(f_fresh.map(16000, err) && f_fresh.privatize_from(8003, err) && f_fresh.usable(),
              "fresh slot maps and privatizes cleanly after rollback");
        const uint64_t created_after_priv_retry = created;
        const double vram_after_priv_retry = vram_free_mib();
        std::printf("fault[privatize_set_access]: res_free_mib held=%.1f after_rollback=%.1f after_retry=%.1f "
                    "vram_free_mib before=%.1f after_rollback=%.1f after_retry=%.1f created_delta=%llu\n",
                    free_with_priv_bad / 1048576.0, free_after_priv_fail / 1048576.0, res.free_bytes() / 1048576.0,
                    vram_before_priv, vram_after_priv_fail, vram_after_priv_retry,
                    (unsigned long long) (created_after_priv_retry - created_before_priv));
        check(created_after_priv_retry == created_before_priv,
              "fresh slot retry reuses released pages without extra driver allocations");
        const uint64_t shared_code_bytes = seed_bytes / gran * gran;
        check(read_bytes(f_fresh.array(0), shared_code_bytes) ==
                  std::vector<uint8_t>(seed.begin(), seed.begin() + (ptrdiff_t) shared_code_bytes),
              "fresh slot retry shared+privatized bytes match source");
        check(f_fresh.unmap(0, err) && f_src.unmap(0, err), "unmap fault-injection arenas");
        check(res.free_bytes() == res.owned_bytes(), "all reservoir pages accounted for after fault suite");

        // 4. Host-VMM partial mapping failure on ElasticArray::ensure() (exercises host backing path when supported).
        if (const uint64_t hgran = basalt::core::vmm::host_granularity(); hgran > 0) {
            const uint64_t chunk_cap = std::max<uint64_t>(hgran, 8ull << 20);
            const uint64_t total_bytes = chunk_cap * 2;
            basalt::core::ElasticArray h_bad, h_fresh;
            check(h_bad.open(total_bytes, err, 1, false, true) && h_bad.host_vmm(), "open host-VMM array");
            reset_vmm_faults();
            g_fail_map_host_at = 2;   // fail second chunk after first host chunk maps
            check(!h_bad.ensure(total_bytes, 0, err) && g_map_host_hits == 1,
                  "partial host-VMM map_host failure aborts ensure");
            reset_vmm_faults();
            check(!h_bad.usable() && h_bad.backed() == 0,
                  "host-VMM partial map rollback leaves no usable partial array");
            check(!h_bad.ensure(hgran, 0, err), "poisoned host-VMM array refuses subsequent ensure");
            check(h_fresh.open(total_bytes, err, 1, false, true) && h_fresh.ensure(total_bytes, 0, err) &&
                      h_fresh.usable() && h_fresh.backed() == total_bytes,
                  "fresh host-VMM array maps cleanly after rollback");
            std::printf("fault[host_vmm]: gran=%llu backed_after_rollback=%llu fresh_backed=%llu\n",
                        (unsigned long long) hgran, (unsigned long long) h_bad.backed(),
                        (unsigned long long) h_fresh.backed());
        }
        (void) released;
    }
#endif

    check(cudaGetLastError() == cudaSuccess, "no sticky CUDA error");
    std::printf(fails == 0 ? "kv_arena_cow_test: ok\n" : "kv_arena_cow_test: %d failures\n", fails);
    return fails == 0 ? 0 : 1;
}
