#pragma once

#include <string>

namespace basalt::models::qwen4exp::cli {

// Batch windows (several slots' rows in one window) run on INT8, K8V5, Q4_0 or NVFP4 K/V (resident or streamed), or on
// resident FP16 with the FP16 segment K/V append. The other formats (K8V4) have no segment attention kernels: their
// slots take turns on the verifier's solo windows.
inline bool kv_has_batch_kernels(const std::string& kv, int kv_resident) {
    return kv == "int8" || kv == "k8v5" || kv == "q4_0" || kv == "nvfp4" || (kv == "fp16" && kv_resident == 0);
}

}  // namespace basalt::models::qwen4exp::cli
