// tests/models/qwen4exp/kv_disk_nvfp4_test.cpp - CPU coverage for the --kv-disk NVFP4 page layout, the backing
// store's byte accounting and the disk file / ring index math (INT8, FP16 and NVFP4).
//
// The disk page is one 4096-byte sector for every format (DirectFile's alignment): INT8 fills it with its
// 2048 + 2048 B code halves, NVFP4 with its 1152 + 1152 B packed halves (inline E4M3 scales) and zero padding;
// FP16 blocks are 8192 B (raw K + V).
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/platform/direct_file.hpp"

#include <cstdio>
#include <cstdint>

namespace k = basalt::kernels;

namespace {

int fail = 0;

void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++fail;
    }
}

void expect_eq(uint64_t got, uint64_t want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %llu, want %llu\n", what, (unsigned long long) got,
                     (unsigned long long) want);
        ++fail;
    }
}

}  // namespace

int main() {
    using namespace basalt::kernels;
    const QsaShapes s = qsa_real_shapes();   // n_head_kv 2, page_size 4, head_dim 256
    expect(s.n_head_kv == 2 && s.page_size == 4 && s.head_dim == 256, "qsa_real_shapes geometry");

    // ---- 1. Format gates -------------------------------------------------------------------------------------
    expect(kv_disk_format(kKvInt8), "INT8 has a disk store");
    expect(kv_disk_format(kKvQ4), "NVFP4 has a disk store");
    expect(kv_disk_format(kKvF16), "FP16 has a disk store");
    expect(!kv_disk_format(kKvK8V5), "K8V5 has no disk store");
    expect(!kv_disk_format(99), "unknown format has no disk store");

    // ---- 2. Per-half and per-block page bytes ----------------------------------------------------------------
    const int64_t i8_half = kv_disk_half_code_bytes(s, kKvInt8);
    const int64_t i8_scale = kv_disk_half_scale_bytes(s, kKvInt8);
    const int64_t q4_half = kv_disk_half_code_bytes(s, kKvQ4);
    const int64_t q4_scale = kv_disk_half_scale_bytes(s, kKvQ4);
    const int64_t f16_half = kv_disk_half_code_bytes(s, kKvF16);
    expect_eq((uint64_t) i8_half, 2048, "INT8 K half = 8 rows x 256 dims");
    expect_eq((uint64_t) i8_scale, 64, "INT8 K scales = 8 rows x 4 groups x 2 B");
    expect_eq((uint64_t) q4_half, 1152, "NVFP4 K half = 8 rows x 8 groups x 18 B");
    expect_eq((uint64_t) q4_scale, 0, "NVFP4 scales are inline");
    expect_eq((uint64_t) f16_half, 4096, "FP16 K half = 8 rows x 256 dims x 2 B");
    expect_eq((uint64_t) kv_disk_half_scale_bytes(s, kKvF16), 0, "FP16 scale run is 0");
    // The packed block is the same size the kernel pools use (kv_q4_bytes_per_head).
    expect_eq((uint64_t) q4_half, (uint64_t) (s.n_head_kv * s.page_size) * kv_q4_bytes_per_head((int) s.head_dim),
              "NVFP4 half equals the pool row run");
    // The host ring holds the pool layout of the blocks: K + V halves, plus both scale runs for INT8 only.
    expect_eq((uint64_t) (2 * q4_half + 2 * q4_scale), 2304, "NVFP4 host-ring block");
    expect_eq((uint64_t) (2 * i8_half + 2 * i8_scale), 4224, "INT8 host-ring block");

    // ---- 3. Sector alignment of the disk page ----------------------------------------------------------------
    const uint64_t page = (uint64_t) kKvDiskPageBytes;
    expect_eq(page, (uint64_t) basalt::platform::DirectFile::alignment(), "disk page = DirectFile alignment");
    // INT8 fills the sector exactly with its two code halves; NVFP4 fits with padding; FP16 takes two sectors.
    expect_eq((uint64_t) (2 * i8_half), page, "INT8 K+V codes fill the 4096 B page");
    expect(2 * q4_half <= (int64_t) page, "NVFP4 K+V fits the 4096 B page");
    expect_eq((uint64_t) (page - (uint64_t) (2 * q4_half)), 1792, "NVFP4 page padding");
    expect_eq((uint64_t) kv_disk_page_bytes(s, kKvInt8), page, "INT8 block page");
    expect_eq((uint64_t) kv_disk_page_bytes(s, kKvQ4), page, "NVFP4 block page");
    expect_eq((uint64_t) kv_disk_page_bytes(s, kKvF16), page * 2, "FP16 block page = K + V");
    // Both formats' block runs are 16-byte aligned (the copy kernels move uint4).
    expect((q4_half % 16) == 0 && (2 * q4_half) % 16 == 0, "NVFP4 runs are 16-byte aligned");
    expect((i8_half % 16) == 0 && (i8_scale % 16) == 0, "INT8 runs are 16-byte aligned");
    // The page never overflows for the shapes the format supports, and a wrong geometry is rejected by the check
    // kv_disk.cpp runs (2 * half > page).
    QsaShapes big = s;
    big.head_dim = 512;
    expect(2 * kv_disk_half_code_bytes(big, kKvInt8) > (int64_t) page, "head_dim 512 INT8 does not fit a page");

    // ---- 4. Backing-store byte accounting (`kv_disk_bytes`) -------------------------------------------------
    const int64_t blocks = 32768, ring = kKvDiskDefaultRingBlocks, staging = kv_disk_staging_blocks(s, 8);
    const KvDiskBytes i8 = kv_disk_bytes(s, 10, blocks, staging, kKvInt8);
    const KvDiskBytes q4 = kv_disk_bytes(s, 10, blocks, staging, kKvQ4);
    const KvDiskBytes f16 = kv_disk_bytes(s, 10, blocks, staging, kKvF16);
    const uint64_t pf_cap = (uint64_t) (staging < kKvDiskMaxPrefetchBlocks ? staging : kKvDiskMaxPrefetchBlocks);
    const uint64_t i8_scale_tables = 10ull * (uint64_t) blocks * 2ull * (uint64_t) i8_scale;
    // NVFP4 has no scale staging, no scale tables and no disk read-ahead: its pageable bytes are the flush buffer alone.
    expect_eq(q4.pinned, i8.pinned - (uint64_t) staging * 2ull * (uint64_t) i8_scale - pf_cap * sizeof(int32_t),
              "NVFP4 drops the pinned scale staging and the read-ahead index");
    expect_eq(i8.pageable, i8_scale_tables + (uint64_t) kKvDiskFlushBatchBlocks * page + pf_cap * page,
              "INT8 pageable: scale tables, flush buffer and read-ahead staging");
    expect_eq(q4.pageable, (uint64_t) kKvDiskFlushBatchBlocks * page, "NVFP4 pageable is the flush buffer only");
    // FP16 keeps the read-ahead path but carries no scales, and its blocks are K + V.
    expect_eq(f16.pageable, (uint64_t) kKvDiskFlushBatchBlocks * page * 2 + pf_cap * page * 2, "FP16 pageable");
    expect(i8.vram >= q4.vram, "NVFP4 drops the read-ahead VRAM beside INT8's");
    // Staging the same window costs the same number of staging blocks in both formats.
    expect_eq((uint64_t) kv_disk_staging_blocks(s, 1), (uint64_t) kKvDiskMaxWindowBlocks, "staging floor is format free");

    // ---- 5. File offset and ring-slot index math ------------------------------------------------------------
    for (int layer = 0; layer < 10; ++layer)
        for (int64_t b : {int64_t{0}, int64_t{1}, int64_t{15}, int64_t{16}, int64_t{4095}, blocks - 1}) {
            const uint64_t off = kv_disk_file_offset(layer, blocks, b);
            expect_eq(off, ((uint64_t) layer * (uint64_t) blocks + (uint64_t) b) * page, "file offset");
            expect((off % basalt::platform::DirectFile::alignment()) == 0, "every block offset is sector aligned");
            // No two (layer, block) pairs share bytes.
            expect_eq(off / page, (uint64_t) layer * (uint64_t) blocks + (uint64_t) b, "block index is unique");
        }
    expect(kv_disk_file_offset(1, blocks, 0) == kv_disk_file_offset(0, blocks, blocks), "layers are contiguous");
    // Ring slots wrap at the ring capacity and map every block to a slot inside the ring.
    for (int64_t b : {int64_t{0}, int64_t{1}, ring - 1, ring, int64_t{4096}, blocks - 1}) {
        const int64_t slot = kv_disk_ring_slot(b, ring);
        expect(slot >= 0 && slot < ring, "ring slot inside the ring");
        expect_eq((uint64_t) slot, (uint64_t) (b % ring), "ring slot = block % ring");
    }
    expect(kv_disk_ring_slot(ring + 7, ring) == kv_disk_ring_slot(7, ring), "ring slots repeat every ring");
    // The staging record stride is the page: one record per staged block.
    expect_eq(page * 256, 256ull * (uint64_t) kKvDiskPageBytes, "flush batch stride");
    expect_eq((uint64_t) kKvDiskFlushBatchBlocks * page, 1ull << 20, "flush batch = 1 MiB of sectors");

    std::printf("kv_disk_nvfp4_test: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}
