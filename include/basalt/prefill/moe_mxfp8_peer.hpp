// include/basalt/prefill/moe_mxfp8_peer.hpp - MXFP8 routed-expert prompt products for peer cards.
//
// Uses expert_tile.cuh's MXFP8 BF16 m16n8k16 tensor-core tiles (zero-copy direct reads from peer VRAM blobs, bit-exact
// with decode MXFP8 tiles on the same architecture). Compiled under PEER_ADA so optional secondary-architecture peers
// execute peer-resident MXFP8 experts in place during prompt prefill instead of streaming weight blobs over PCIe.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::mxfp8_peer {

/// True when the build and `device` (< 0: build-only geometry check) can run the MXFP8 peer prompt tiles for
/// `(n_embd, n_ff)`. Supported geometry capability is `(2048, 512)` on the build's primary target architecture (and
/// optional secondary-architecture peers when built with PEER_ADA).
bool supported(int device, int64_t n_embd, int64_t n_ff);

/// Bytes per activation row in the packed BF16 `xh_pos` layout (`2 * n_embd`).
inline size_t row_bytes(int64_t n_embd) { return (size_t) n_embd * sizeof(uint16_t); }

/// Packs FP32 rows `x [rows][n_embd]` into BF16 `xh_pos` layout `xh [rows][n_embd]` (runs on main or peer card).
void pack_xh_bf16(const float* x, int rows, int64_t n_embd, uint16_t* xh, void* stream);

/// Runs fused gate+up+SwiGLU (into BF16 `h_bf16 [pairs][L.n_ff]`) followed by down (into FP32 `y [pairs][L.n_embd]`)
/// for `n_groups` experts (`*n_groups_dev == n_groups`), reading MXFP8 blobs zero-copy via `ptr[0..n_groups-1]`.
/// Returns false on unsupported geometry or dynamic shared-memory setup failure.
bool products(const basalt::kernels::NativeExpertLayout& L, int n_groups, const unsigned long long* ptr,
              const int32_t* start, const int32_t* n_groups_dev, const int32_t* dst, const int32_t* tok,
              int pairs, int max_group, const uint16_t* xh, uint16_t* h_bf16, float* y, void* stream);

}  // namespace basalt::prefill::mxfp8_peer
