#pragma once

#include "basalt/core/expert_compute.hpp"

#include <memory>

namespace basalt::core {
class ExpertStore;

/// Packed native gate/up/down layout for a homogeneous expert layer. Zero bytes marks a dense layer.
struct NativeWorkerLayer {
    int gu_type = 0, down_type = 0;
    uint64_t bytes = 0;
    float swiglu_limit = 0.0f;
};

struct NativeWorkerSpec {
    int width = 0, hidden = 0, picks = 0, experts = 0;
    std::vector<NativeWorkerLayer> layers;
    bool gpu_prefill = false;
};

std::unique_ptr<ExpertWorkerExecutor> make_native_expert_worker(
    NativeWorkerSpec spec, const ExpertStore& store, std::string& err);
}
