// src/models/qwen4exp/kernels/dec_moe_peer.hpp - the peer window kernel's builds: each returns its kernel's address for dec_moe.cu
// to launch.  A build differs from another in the blocks a multiprocessor holds or in the architecture, not in what a pack needs.
#pragma once

namespace basalt::kernels {
/// The experts over q8_1 rows, nothing else: four blocks a multiprocessor.
const void* dm_peer_fn_rings();
/// The same with the GDN mixer split's item: two blocks a multiprocessor.
const void* dm_peer_fn_mix();
/// The EXL3/STQ experts over float rows as well, for a pack that has them: two blocks a multiprocessor.
const void* dm_peer_fn_exl3();
/// The experts on the tensor-core tiles (the a-variant architecture; no Q2_0), without and with the mixer split's item.
const void* dm_peer_fn_tile(bool mix);
/// Dynamic shared memory the tile builds' items take.
int dm_peer_tile_smem();
}  // namespace basalt::kernels
