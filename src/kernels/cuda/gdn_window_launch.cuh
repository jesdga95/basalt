// src/kernels/cuda/gdn_window_launch.cuh - what the two files behind include/basalt/kernels/gdn_window.hpp share: gdn_window.cu
// (one window's recurrence and its norm) and gdn_window_seg.cu (segments, the two-card split and the gates on their own).
// Each kernel has a build for every row count and block width.
#pragma once

#include "gdn_window.cuh"

#include "basalt/kernels/cuda_launch.hpp"

#include <cstdlib>
#include <type_traits>

namespace basalt::kernels {

namespace gdn_files {
void load_window();
void load_segments();
/// Every entry point that launches starts with this.
inline void load_modules() { cuda_launch::load_together<load_window, load_segments>(); }
}  // namespace gdn_files

// the launch's value heads under the head map; -1 when the map is out of range
static int mapped_heads(const DecRecArgs& a) {
    if (a.nk == 0) return a.h_v;
    if (a.nk < 0 || a.k0 < 0 || a.k0 + a.nk > a.h_k) return -1;
    return a.nk * (a.h_v / a.h_k);
}

// launch(NJ) for a supported block width, NJ = n_embd / 256 as a constant
template<class L> static void by_nj(int n_embd, L launch) {
    if (n_embd == 5120) launch(std::integral_constant<int, 20>{});
    else if (n_embd == 4096) launch(std::integral_constant<int, 16>{});
    else if (n_embd == 3072) launch(std::integral_constant<int, 12>{});
    else if (n_embd == 2560) launch(std::integral_constant<int, 10>{});
    else launch(std::integral_constant<int, 8>{});
}
// the kernel for a block width: NJ = n_embd / 256
template<template<int, int> class K, int NJ, class L>
static void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f); else if (max_t <= 4) launch(K<4, NJ>::f); else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}
template<template<int, int> class K, class L>
static void by_width(int n_embd, int max_t, L launch) { by_nj(n_embd, [&](auto nj) { by_rows<K, decltype(nj)::value>(max_t, launch); }); }
static void check_gdn(cudaError_t status, const char* op) {
    if (status != cudaSuccess) { basalt::log::error("basalt", "%s: %s", op, cudaGetErrorString(status)); std::exit(1); }
}

}  // namespace basalt::kernels
