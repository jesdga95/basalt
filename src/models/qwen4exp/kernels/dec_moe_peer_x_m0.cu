// src/models/qwen4exp/kernels/dec_moe_peer_x_m0.cu - the peer window kernel for EXL3/STQ experts, MIX = false
// (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#define DM_PEER_EXL3 1
#include "dec_moe_peer_exl3.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_x_m0() { return (const void*) dm_peer_kernel<false, false, false, true>; }
}  // namespace basalt::kernels
