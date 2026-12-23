#pragma once
#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_placement.hpp"
namespace basalt::program::cli {
std::vector<core::ExpertComputeRequest> expert_compute_probes(const core::ExpertCatalog&,const core::ExpertPlacement&,uint32_t host);
}
