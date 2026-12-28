// tests/models/qwen4exp/kernels/dec_moe_peer_math.hpp - the peer window kernel's work items without its rings.
#pragma once

#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"

namespace basalt::kernels {

/// The persistent kernel's per-group math against native_expert_grouped on one device, without rings.
/// Entries [start[g], start[g+1]) of group g read q8_1 row tok[e] and write row dst[e] of `out` (device).  `gu2`:
/// the gate/up rows two a warp, as the peer window runs them.
void dec_moe_peer_math_test(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* start,
                            int n_groups, const int32_t* tok, const int32_t* dst, const void* xq, void* scratch,
                            float* out, void* stream, bool gu2 = false);

}  // namespace basalt::kernels
