// src/models/qwen4exp/kernels/dec_moe_peer.cu - the peer window kernel, without and with the GDN mixer split's item (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn(bool mix) {
    return mix ? (const void*) dm_peer_kernel<true> : (const void*) dm_peer_kernel<false>;
}
}  // namespace basalt::kernels
