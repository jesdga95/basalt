// src/models/qwen4exp/kernel_stack.hpp - the largest stack a kernel of this build uses.
#pragma once

#include <cstddef>

namespace basalt::models::qwen4exp {

// Measured from the built kernel archives (cmake/check_kernel_stack.cmake), rounded up to 16 bytes.
size_t measured_kernel_stack_bytes();

}  // namespace basalt::models::qwen4exp
