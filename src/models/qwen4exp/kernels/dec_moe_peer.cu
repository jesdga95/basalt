// src/models/qwen4exp/kernels/dec_moe_peer.cu - the peer window kernel for rings of q8_1 experts alone (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_rings() { return (const void*) dm_peer_kernel<false>; }
}  // namespace basalt::kernels
