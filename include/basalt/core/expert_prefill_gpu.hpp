#pragma once

#include <cstdint>

namespace basalt::core {

void expert_prefill_partial(const float* rows, const int32_t* map, const float* weights,
                            uint32_t tokens, uint32_t picks, uint32_t width, float* out, void* stream);

}
