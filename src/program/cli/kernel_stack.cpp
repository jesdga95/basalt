// src/program/cli/kernel_stack.cpp - the one source that waits for the finished kernels: it reads their measured stack size.
#include "kernel_stack.hpp"

#include "measured_stack.hpp"

namespace basalt::program::cli {

size_t measured_kernel_stack_bytes(int cc) { return kernel_stack_for(cc, kKernelStackLimits); }

}  // namespace basalt::program::cli
