#pragma once
#include "basalt/core/expert_load_plan.hpp"

namespace basalt::core {
std::vector<uint8_t> encode_expert_load_report(const ExpertLoadReport& report);
bool decode_expert_load_report(const std::vector<uint8_t>& bytes,ExpertLoadReport& report,std::string& err);
}
