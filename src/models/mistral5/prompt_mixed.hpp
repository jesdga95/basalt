// The mixed-format prompt products and their activation boundary.
#pragma once
#include <cstdint>

namespace basalt::models::mistral5 {

struct PromptCuts {
    uint32_t scale[128];
    uint32_t value[128][128];
};

// Fill the thresholds on the device whose activation this table represents.
void prompt_cuts(PromptCuts* mapped, float cap, void* stream);

// Return false when this pair requires the original device calculation.
bool prompt_pair(const PromptCuts& cuts, const uint8_t* weights, const uint8_t* act, const uint8_t* scales, float* out, bool down_sectors = false);

}  // namespace basalt::models::mistral5
