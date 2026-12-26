// src/models/qwen4exp/kernels/dec_moe.cu - the decode MoE tail, on the shared expert kernels' device code.
// The peer window kernel's variants have TUs of their own, which compile beside this one (dec_moe_peer_*.cu, reached
// through dec_moe_peer.hpp).
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.hpp"
#include "dec_moe_kernels.cuh"   // route, stage, wait and the tests
#include "dec_moe_host.cuh"   // the launchers
