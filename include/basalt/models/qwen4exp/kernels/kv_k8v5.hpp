// include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp - Q8_0 K + Q5_1 V KV storage with the Walsh-Hadamard rotation
// (`--kv k8v5`).
//
// Both sides are rotated by the orthonormal 256-point Hadamard matrix H (kv_q4.hpp's fwht256) and then packed with
// ggml's own block layouts:
//   K: block_q8_0, 32 rotated channels per block: an fp16 scale + 32 int8 codes, 34 B (1.0625 B/value);
//   V: block_q5_1, 32 rotated channels per block: fp16 d and m, four bytes of fifth bits, 16 bytes of nibbles,
//      24 B (0.75 B/value).
// A head of 256 channels is 8 blocks either way: 272 B of K and 192 B of V, 928 B per cell for both KV heads,
// against 1,056 in INT8 and 816 in K8V4. The query is rotated too, so <Hq, Hk> = <q, k>, and the attention output
// (a mix of rotated values) is rotated back with H (self-inverse).
//
// Storage only: `kv_append_k8v5_step` writes the blocks and `qsa_decode_attn_batch` (mode 7) dequantizes them into
// FP32 score/value accumulation. Like K8V4, mode 0 only: no KV streaming and no ring.
#pragma once

#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cstdint>

namespace basalt::kernels {

inline constexpr int K8V5_BLOCK = 32;

#pragma pack(push, 1)
/// ggml's block_q8_0, byte for byte: fp16 d then 32 int8 codes.
struct block_q8_0_kv {
    uint16_t d;
    int8_t qs[K8V5_BLOCK];
};
/// ggml's block_q5_1, byte for byte: fp16 d, fp16 m, four bytes of fifth bits, 16 bytes of nibbles.
struct block_q5_1_kv {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[K8V5_BLOCK / 2];
};
#pragma pack(pop)

static_assert(sizeof(block_q8_0_kv) == 34, "block_q8_0_kv must be 34 bytes");
static_assert(sizeof(block_q5_1_kv) == 24, "block_q5_1_kv must be 24 bytes");

inline uint64_t kv_k8v5_key_bytes_per_head(int64_t head_dim) {
    return (uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q8_0_kv);
}
inline uint64_t kv_k8v5_value_bytes_per_head(int64_t head_dim) {
    return (uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q5_1_kv);
}
/// Bytes per cell and KV head: 272 + 192 for head_dim 256.
inline uint64_t kv_k8v5_bytes_per_head(int64_t head_dim) {
    return kv_k8v5_key_bytes_per_head(head_dim) + kv_k8v5_value_bytes_per_head(head_dim);
}

/// Append the (already rotated) cell at step[kStepPos]. Graph-capturable: the position and page come from device
/// memory, as for every other capturable QSA kernel.
void kv_append_k8v5_step(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, const int32_t* step,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream);

/// The prompt path: T consecutive (rotated) cells from pos0; K/V [T, n_head_kv, head_dim].
void kv_append_k8v5(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, int64_t pos0, int64_t T,
                    const float* K, const float* V, const QsaShapes& s, void* stream);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (still rotated: K from its
/// Q8_0 blocks, V from its Q5_1 blocks).
void kv_gather_k8v5_step(const uint8_t* k_q80, const uint8_t* v_q51, const int32_t* page_table, const int32_t* ids,
                         const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                         uint16_t* v_scratch, void* stream);

}  // namespace basalt::kernels
