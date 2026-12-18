// src/models/qwen4exp/kernels/dec_moe_peer_x_m1.cu - the peer window kernel for EXL3/STQ experts, MIX = true
// (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#define DM_PEER_EXL3 1
#include "dec_moe_peer_exl3.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_x_m1() { return (const void*) dm_peer_kernel<false, true, false, true>; }
}  // namespace basalt::kernels
