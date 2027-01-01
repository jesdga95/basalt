// include/basalt/kernels/router_gate.cuh - the router's gate function (basalt/kernels/router.hpp): an expert's score from
// its logit.  Device code only (no kernel): include from a .cu, which router.cu and the opt-in routing changes that score
// experts again (basalt/kernels/route_lossy.hpp) share.
#pragma once

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::kernels {

/// The score of logit x under gate (RouterGate): 0 sqrt(softplus(x)), 1 the sigmoid, 2 the logit itself (a softmax router
/// normalises over the chosen).
__device__ __forceinline__ float router_gate_score(float x, int gate) {
    if (gate == 0) return sqrtf(x > 20.f ? x : logf(1.f + expf(x)));
    return gate == 1 ? 1.f / (1.f + expf(-x)) : x;
}

}  // namespace basalt::kernels
