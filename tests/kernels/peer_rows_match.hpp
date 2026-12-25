// tests/kernels/peer_rows_match.hpp - a second card's expert rows against the main card's, for the peer parity tests.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

// True when device `ordinal` is below sm_80 (a Turing peer, built with PEER_TURING).
inline bool peer_is_sm75(int ordinal) {
    int major = 0;
    return cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, ordinal) == cudaSuccess && major < 8;
}

// Bitwise on sm_80+. The sm_75 f16 fallback (2 x m16n8k8) sums 8+8 products where sm_80+ sums 16 in one instruction,
// so its last bit may differ: there each value must be within max(1e-6, 1e-5 * |ref|).
inline bool peer_rows_match(const float* got, const float* ref, int n, bool sm75) {
    if (!sm75) return !std::memcmp(got, ref, (size_t) n * sizeof(float));
    for (int i = 0; i < n; ++i)
        if (!(std::fabs((double) got[i] - (double) ref[i]) < std::max(1e-6, 1e-5 * std::fabs((double) ref[i])))) return false;
    return true;
}
