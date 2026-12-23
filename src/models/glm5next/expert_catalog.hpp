#pragma once

#include "basalt/core/expert_placement.hpp"

namespace basalt::models::glm5next {
bool read_expert_catalog(const std::string& path, core::ExpertCatalog& out, std::string& err);
}
