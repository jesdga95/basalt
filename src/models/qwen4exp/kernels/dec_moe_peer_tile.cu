// src/models/qwen4exp/kernels/dec_moe_peer_tile.cu - the peer window kernel on the tensor-core experts (see dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_tile.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::kernels {
const void* dm_peer_fn_tile(bool mix) {
    return mix ? (const void*) dm_peer_kernel<true, true> : (const void*) dm_peer_kernel<false, true>;
}
int dm_peer_tile_smem() { return kDmTileSmem; }
}  // namespace basalt::kernels
