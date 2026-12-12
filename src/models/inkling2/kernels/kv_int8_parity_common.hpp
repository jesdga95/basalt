// src/models/inkling2/kernels/kv_int8_parity_common.hpp - what the files of the INT8 KV parity test share: the cache
// depths, the MMA plans' names, the CUDA error line, and the timing paths that have a file of their own.
#pragma once

#include "basalt/models/inkling2/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace inkling2_kv_int8_parity_detail {

namespace ink = basalt::models::inkling2;
constexpr int kKeys100Ki = 100 * 1024;
// Rows near this depth take all 64 slices, so any smaller slice count slices them differently.
constexpr int kKeysAllSlices = 130000;
constexpr int kKeysPartTail = 128 * 1024 - 1000;   // a deep row whose last slice is partly filled
constexpr int kKeysBetween = 44000;                // rows between the reader's cutoff and the bench's depths

inline const char* mma_ring_name(const ink::Int8MmaPlanInfo& info) {
    return info.stages == 0 ? "direct" : info.ping_pong ? "ping-pong-ring" : "ring";
}

inline const char* mma_plan_name(ink::Int8MmaPlan plan) {
    switch (plan) {
        case ink::Int8MmaPlan::Auto: return "auto";
        case ink::Int8MmaPlan::TwoStageRing: return "two-stage-ring";
        case ink::Int8MmaPlan::ThreeStageRing: return "three-stage-ring";
        case ink::Int8MmaPlan::OneStagePingPong: return "one-stage-ping-pong";
        case ink::Int8MmaPlan::NarrowRing: return "narrow-ring";
        case ink::Int8MmaPlan::Direct: return "direct";
        case ink::Int8MmaPlan::RegisterRing: return "register-ring";
        case ink::Int8MmaPlan::RegisterPingPong: return "register-ping-pong";
        case ink::Int8MmaPlan::SharedRing: return "shared-ring";
    }
    return "unknown";
}

inline bool check_cuda(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "kv_int8_parity: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// kv_int8_parity_bench.cu
bool bench_register_ring();
bool bench_attention();

}  // namespace inkling2_kv_int8_parity_detail

using namespace inkling2_kv_int8_parity_detail;
