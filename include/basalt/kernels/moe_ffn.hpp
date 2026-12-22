// include/basalt/kernels/moe_ffn.hpp - tiled expert products for decode windows and peer GPUs.
//
// An expert is one blob [gate | up | down] of NVFP4 blocks (64 values in 36 bytes: four UE4M3 group scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one) and an FP32 tail
// {s_gate, s_up, s_down, 0}; gate and up are [ff][hidden] rows, down [hidden][ff].  Rows are tokens, FP32 unless said.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct NativeExpertLayout;
}

namespace basalt::kernels::moe {

/// The expert tables of one layer: `n_expert` blobs `blob` bytes apart from `base` (device). `type`: the blobs' format,
/// NVFP4 (40, as above) or MXFP8 (46: per 128 values four UE8M0 scales of 32, then 128 E4M3 codes; no tail), gate, up
/// and down alike.
struct Experts {
    const uint8_t* base = nullptr;
    size_t blob = 0;
    int n_expert = 0, hidden = 0, ff = 0;
    int type = 40;
};

/// Where an expert's FP32 tail {s_gate, s_up, s_down, 0} lies in its blob, and the blob's bytes (the tail rounded up to a
/// multiple of 144: MMQ strides experts in whole 36-byte blocks, 16-byte aligned) for these widths (multiples of 64).
inline size_t tail_offset(int hidden, int ff) {
    return 2 * (size_t) ff * (size_t) (hidden / 64) * 36 + (size_t) hidden * (size_t) (ff / 64) * 36;
}
inline size_t blob_bytes(int hidden, int ff) { return (tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

/// A decode window's experts on tensor cores (FP32 accumulation; kernels/cuda/expert_tile.cuh), hidden 2048 and width 512
/// (or 256 for tensor-parallel shards): the normed rows x [rows][hidden] (FP32), moe_plan's groups (expert_plan.hpp;
/// blobs: each expert's address), then h [entry][ff] (at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k).
/// NVFP4 is W4A16 with f16 activations (x is written to xh [rows][hidden] as f16 at xt::xh_pos, or rounded to f16 on the
/// fly for the smallest discrete decode windows; moe_tile.cu) and an f16 h; MXFP8 is W8A16 with bf16 activations (x always
/// first written to xh as bf16 at xh_pos) and a bf16 h. A pair's sums are the same at any pair count, tile shape or company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
};
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream);


/// The peer tier's tile products: a layer whose layout is NVFP4 or MXFP8 (gate, up and down one type, the SwiGLU as the
/// layout names it) at a width the launcher is built for takes them in place of native_expert_grouped. The activations
/// come as rows_xh's f16 (NVFP4) or bf16 (MXFP8) rows at xt::xh_pos; an entry's bits are those of gate_up_tile /
/// down_tile on the same rows (expert_tile.cuh), whatever the card, the tile shape or the pairs beside it.
bool tile_layout_ok(const NativeExpertLayout& L);
/// Bytes of one activation row (rows_xh's) of n_embd values.
size_t tile_row_bytes(int64_t n_embd);
/// xh [rows][n_embd] from the FP32 rows x (null with rows 0: none), and in the same launch `n_words` 32-bit words from
/// `src` to `dst` (the plan block of a host-planned share; null with 0: none). Every pointer may be mapped host memory.
void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream);
/// gate_up_tile / down_tile for a layout `tile_layout_ok` accepts, on rows already in xh: h [entry][n_ff] then y
/// [pair][n_embd] (FP32, at the plan's dst). `n_expert` bounds the groups; p.pairs the entries (the grid's size: a plan
/// whose counts are read on the device may hold fewer).
void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream);
void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream);
/// Runs every tile shape the layout's launches can choose once over `p` (a plan holding no group), so a kernel is loaded
/// before the first window needs it.
void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream);

}  // namespace basalt::kernels::moe
