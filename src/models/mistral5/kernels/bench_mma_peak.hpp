// src/models/mistral5/kernels/bench_mma_peak.hpp - --bench for the block-scaled MXFP4 MMA instruction's practical
// register-resident throughput (E4M3 activation x E2M1 weight, UE8M0 scales), the instruction the prefill product uses.
#pragma once

namespace basalt::models::mistral5::mma_peak_detail {

/// Runs the pure instruction-throughput probe on the current device and prints its TFLOPS line.
void run_mma_peak_bench();

}  // namespace basalt::models::mistral5::mma_peak_detail
