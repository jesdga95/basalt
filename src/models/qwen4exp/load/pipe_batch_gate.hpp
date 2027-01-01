#pragma once
#include <cstddef>

namespace basalt::models::qwen4exp::generate {

/// What a layer split's serve start knows when it decides whether batch windows run on two chains.
struct PipeBatchStart {
    bool serve = false;
    bool multi_gpu = false;
    size_t cards = 0;
    int batch = 1;
    bool drafter = false;        ///< an MTP or DFlash 2 drafter is loaded
    bool dmtp = false;
    bool reproducible = false;
    bool vision_in_engine = false;
    bool kv_batch_kernels = false;
};

/// Why the second chain is not built: null when it is wanted, the reason for the start log when it is not.
/// A start that has no batch windows to pipeline (one card, one slot, no server) has nothing to report.
inline const char* pipe_batch_off_reason(const PipeBatchStart& s) {
    if (!s.serve || !s.multi_gpu || s.cards != 2 || s.batch <= 1) return nullptr;
    if (!s.drafter) return "no MTP or DFlash 2 drafter";
    if (s.dmtp) return "--dmtp";
    if (s.reproducible) return "--reproducible";
    if (s.vision_in_engine) return "--vision loads the image encoder (the image positions reach one chain)";
    if (!s.kv_batch_kernels) return "this --kv has no batch kernels";
    return nullptr;
}

/// True when the start builds the second chain.
inline bool pipe_batch_wanted(const PipeBatchStart& s) {
    return s.serve && s.multi_gpu && s.cards == 2 && s.batch > 1 && pipe_batch_off_reason(s) == nullptr;
}

}  // namespace basalt::models::qwen4exp::generate
