// include/basalt/kernels/i8p.cuh - the bit-plane layout of the int8 head (the pack's head_i8 rows: 2048 int8 codes a
// row, then one FP32 scale a row after all the codes), as every kernel that reads the head takes it.
//
// Rows are grouped into 32-row superblocks that keep their 64 KiB in place (so any 32-aligned slice keeps its bytes).
// Inside each superblock, the first 48 KiB holds the 6-bit screening planes in 4 K-groups of 512 values
// ([4 K-groups][32 rows][384 B]: 4 K-tiles of 96 B = [64 B nib | 32 B top] per row), and the trailing 16 KiB holds the
// 2-bit low plane in the same 4 K-groups ([4 K-groups][32 rows][128 B]: 4 K-tiles of 32 B per row), each 32-value block
// in q80p's arrangement (q80p.cuh). Each row's 512-value hi6 group (384 B) and low group (128 B) are 128-byte aligned
// contiguous runs; a full-head screen reads only the first 48 KiB per superblock; the scales are untouched.
#pragma once

#include "basalt/kernels/q80p.cuh"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::i8p {

constexpr int kIn = 2048;                                     // values a row
constexpr int kBlocks = kIn / 32;                             // 32-value blocks a row
constexpr int kRowBytes = kIn;                                // bytes a row
constexpr int kTile = 128;                                    // values (4 blocks) a K-tile
constexpr int kTiles = kIn / kTile;                           // 16 K-tiles a row
constexpr int kGroup = 512;                                   // values (4 K-tiles, 16 blocks) a K-group
constexpr int kGroups = kIn / kGroup;                         // 4 K-groups a row
constexpr int kGroupTiles = kGroup / kTile;                   // 4 K-tiles a K-group
constexpr int kSuperRows = 32;                                // rows a superblock (64 KiB in place)
constexpr int kSuperBytes = kSuperRows * kRowBytes;           // 65536 B
constexpr int kTileHiBytes = 64 + 32;                         // 96 B per K-tile: 64 B nib + 32 B top
constexpr int kTileLowBytes = 32;                             // 32 B per K-tile: low 2-bit plane
constexpr int kGroupHiBytes = kGroupTiles * kTileHiBytes;     // 384 B per row per K-group (3 cache lines)
constexpr int kGroupLowBytes = kGroupTiles * kTileLowBytes;   // 128 B per row per K-group (1 cache line)
constexpr int kSuperGroupHiBytes = kSuperRows * kGroupHiBytes;     // 12288 B (12 KiB)
constexpr int kSuperGroupLowBytes = kSuperRows * kGroupLowBytes;   // 4096 B (4 KiB)
constexpr int kSuperHiBytes = kGroups * kSuperGroupHiBytes;        // 49152 B (48 KiB)
constexpr int kSuperLowOff = kSuperHiBytes;                        // 49152 B (48 KiB)
constexpr int kSuperLowBytes = kGroups * kSuperGroupLowBytes;      // 16384 B (16 KiB)

// Byte offsets of superblock, 512-value K-group kg (0..3), and 32-value block b (0..63) of row r from the planes base.
__host__ __device__ constexpr size_t sb_off(int row) { return (size_t) (row >> 5) * kSuperBytes; }
__host__ __device__ constexpr size_t group_hi_at(int row, int kg) {
    return sb_off(row) + (size_t) kg * kSuperGroupHiBytes + (size_t) (row & 31) * kGroupHiBytes;
}
__host__ __device__ constexpr size_t group_low_at(int row, int kg) {
    return sb_off(row) + kSuperLowOff + (size_t) kg * kSuperGroupLowBytes + (size_t) (row & 31) * kGroupLowBytes;
}
__host__ __device__ constexpr size_t nib_at(int row, int b) {
    return group_hi_at(row, b >> 4) + (size_t) ((b >> 2) & 3) * kTileHiBytes + (size_t) (b & 3) * 16;
}
__host__ __device__ constexpr size_t top_at(int row, int b) {
    return group_hi_at(row, b >> 4) + (size_t) ((b >> 2) & 3) * kTileHiBytes + 64 + (size_t) (b & 3) * 8;
}
__host__ __device__ constexpr size_t low_at(int row, int b) {
    return group_low_at(row, b >> 4) + (size_t) (b & 15) * 8;
}

// The raw words of block b of a row: its four nibble words, its two words of bits 6..7 and of bits 0..1.
struct Block {
    uint4 nib;
    uint2 top, low;
};

// The block's codes u >> 2, one per byte: h[2p] values 8p..8p+3, h[2p + 1] values 8p+4..8p+7.
__device__ __forceinline__ void hi6(const Block& b, uint32_t (&h)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) q80p::hi6(n[p], t[p >> 1], p, h[2 * p], h[2 * p + 1]);
}

// The block's int8 codes as the int8 row holds them, four a word in the same order as hi6.
__device__ __forceinline__ void codes(const Block& b, uint32_t (&q)[8]) {
    const uint32_t n[4] = {b.nib.x, b.nib.y, b.nib.z, b.nib.w}, t[2] = {b.top.x, b.top.y}, l[2] = {b.low.x, b.low.y};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        int v0, v1;
        q80p::codes(n[p], t[p >> 1], l[p >> 1], p, v0, v1);
        q[2 * p] = (uint32_t) v0;
        q[2 * p + 1] = (uint32_t) v1;
    }
}

}  // namespace basalt::kernels::i8p
