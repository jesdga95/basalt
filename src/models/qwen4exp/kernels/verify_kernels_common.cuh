// src/models/qwen4exp/kernels/verify_kernels_common.cuh - what the parts of verify_kernels.cu share: the GDN commit
// names in basalt::kernels, the state-size constants and the launch-error check.
#pragma once

#include "basalt/kernels/gdn_commit.cuh"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
using gdn_dev::CommitPre;
using gdn_dev::CommitSmem;
using gdn_dev::commit_pre_load;
using gdn_dev::commit_pre_run;
using gdn_dev::commit_layers_body;
using gdn_dev::gdn_conv_commit_n;
namespace {

constexpr int S = 128;          // GDN state size
constexpr int RG = 4;
constexpr int RPG = S / RG;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}
}  // namespace
}  // namespace basalt::kernels
