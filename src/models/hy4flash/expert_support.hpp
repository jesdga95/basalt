// Hy4 expert admission shared by the loader and prompt dispatch.
#pragma once
#include <cstdint>
#include <string>

namespace basalt::models::hy4flash {

bool expert_prompt_supported(int gate, int up, int down, int64_t width, int64_t ff, std::string& err);
bool expert_supported(int gate, int up, int down, int64_t width, int64_t ff, uint64_t bytes,
                      bool peer, std::string& err);

}  // namespace basalt::models::hy4flash
