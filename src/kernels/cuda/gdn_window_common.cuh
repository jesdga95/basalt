// src/kernels/cuda/gdn_window_common.cuh - what every section of gdn_window.cu reads: the state's shape and the
// row groups a block splits it in.
#pragma once

namespace basalt::kernels {
namespace {

constexpr int S = 128;   // state size
constexpr int RG = 4;    // row groups
constexpr int RPG = S / RG;

}  // namespace
}  // namespace basalt::kernels
