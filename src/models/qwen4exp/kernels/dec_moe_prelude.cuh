// src/models/qwen4exp/kernels/dec_moe_prelude.cuh - what every dec_moe TU (dec_moe.cu and the dec_moe_peer_*.cu) starts from: the
// shared expert kernels' device functions and the peer mixer's recurrence, then dec_moe.cuh on top of them.
#pragma once
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include "../../../kernels/cuda/iq_kernels_multi.cuh"   // the row dots
#include "../../../kernels/cuda/iq_kernels_q81.cuh"     // the q8_1 store
#include "../../../kernels/cuda/gu2.cuh"                // two gate/up rows a warp

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>

#define FZ_DEV_ONLY
#include "../../../kernels/cuda/gdn_window.cu"   // the peer mixer item's recurrence (device code only)
#undef FZ_DEV_ONLY
#include "dec_moe.cuh"   // DEC_MOE: the decode MoE tail's device code, on the shared row dots
