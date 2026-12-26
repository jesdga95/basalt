// src/models/qwen4exp/kernels/dec_moe_peer.hpp - the peer window kernel's variants, one TU a kind of expert (dec_moe_peer.cu, _exl3.cu,
// _tile.cu): each returns its kernel's address for dec_moe.cu to launch.  mix: with the GDN mixer split's item.
#pragma once

namespace basalt::kernels {
/// The experts over q8_1 rows.
const void* dm_peer_fn(bool mix);
/// The EXL3/STQ experts over float rows.
const void* dm_peer_fn_exl3(bool mix);
/// The experts on the tensor-core tiles (the a-variant architecture; no Q2_0).
const void* dm_peer_fn_tile(bool mix);
/// Dynamic shared memory the tile variants' items take.
int dm_peer_tile_smem();
}  // namespace basalt::kernels
