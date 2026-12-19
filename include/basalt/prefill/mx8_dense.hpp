// include/basalt/prefill/mx8_dense.hpp - a prompt chunk's dense products against MXFP8 matrices (type 46, block_mxfp8:
// per 128 values 4 UE8M0 scales, then 128 E4M3 codes = 132 bytes) on the block-scaled FP8 tensor cores
// (mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32), the weights read in place.
//
// The activations are moe_mxfp8's planes (prefill/moe_mxfp8.hpp quantize_f16 / quantize_tokens: E4M3 codes [rows][cols],
// then UE8M0 scales [rows][cols / 32]). Each output is the same fixed-order FP32 chain over K as moe_mxfp8::run with
// n = 1 (one mma a 32-value block, in K order, from zero, both real block scales in the mma), so its bits are that
// product's, and a token row's bits depend on neither the token count nor the tile it falls in.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8 {

/// One weight of a dense product: block_mxfp8 rows [rows][cols / 128] (16-byte aligned; rows a multiple of 128), its
/// output rows dst[t * ld_dst + r] (ld_dst even, >= rows), FP32 or (bf16) BF16.
struct DenseOut {
    const void* w;
    int64_t rows;
    void* dst;
    int64_t ld_dst;
};
constexpr int kDenseMaxOut = 5;

/// dst[t][r] = sum_k W[r][k] A[t][k] (each 32-value block scaled by both UE8M0 scales) for t < tokens, for up to
/// kDenseMaxOut weights sharing the activation planes `act` (act_bytes(tokens, cols); cols a multiple of 512), in one
/// launch: TMA tiles of 192 tokens x 128 weight rows x 128 K through a two-stage mbarrier ring, persistent CTAs. FP32
/// stored, or (`bf16`) rounded once to BF16. tokens < 2^24.
void dense(const DenseOut* outs, int n, int64_t cols, const void* act, int64_t tokens, bool bf16, void* stream);

/// Whether `dense` takes a product of these shapes: cols a multiple of 512 (a weight row a whole number of 16-byte
/// TMA steps), whole 128-row tiles, 16-byte-aligned weights, outputs aligned with an even pitch >= rows, at most
/// kDenseMaxOut outputs. The caller sends any other product elsewhere.
bool dense_fits(int64_t cols, const DenseOut* outs, int n);

}  // namespace basalt::prefill::mxfp8
