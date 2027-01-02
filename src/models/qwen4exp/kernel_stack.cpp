// src/models/qwen4exp/kernel_stack.cpp - the one source that waits for the finished kernels: it reads their measured stack size.
#include "models/qwen4exp/kernel_stack.hpp"

#include "qwen4exp_kernel_stack.hpp"

namespace basalt::models::qwen4exp {

size_t measured_kernel_stack_bytes(int cc) { return kernel_stack_for(cc, kKernelStackLimits); }

}  // namespace basalt::models::qwen4exp
