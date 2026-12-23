#pragma once
#include "basalt/core/expert_placement.hpp"

namespace basalt::core {
bool read_expert_resources(const std::string& path, std::vector<ExpertHostBudget>& out, std::string& err);
}
