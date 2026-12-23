#pragma once

#include "basalt/core/expert_compute.hpp"

#include <memory>

namespace basalt::kernels { struct NativeExpertLayout; }

namespace basalt::core {
class ExpertStore;

/// Workspaces are created on first prefill and reused across layers. The worker owns all weight homes.
class ExpertPrefillWorker {
public:
    ExpertPrefillWorker();
    ~ExpertPrefillWorker();
    bool execute(const ExpertStore&, const kernels::NativeExpertLayout&, const ExpertComputeRequest&,
                 const std::atomic<bool>&, ExpertComputeResult&, std::string&);
private:
    struct State;
    std::unique_ptr<State> state_;
};
}
