// tests/models/qwen4exp/load/kernel_stack_test.cpp - stack selection for a main card and its peers.
#include "models/qwen4exp/kernel_stack.hpp"

using basalt::models::qwen4exp::KernelStackLimit;
using basalt::models::qwen4exp::kernel_stack_for;

int main() {
    constexpr KernelStackLimit limits[] = {{80, 1488}, {89, 1504}, {120, 592}};
    static_assert(kernel_stack_for(120, limits) == 592);
    static_assert(kernel_stack_for(89, limits) == 1504);
    static_assert(kernel_stack_for(80, limits) == 1488);
    static_assert(kernel_stack_for(0, limits) == 1504);
    static_assert(kernel_stack_for(86, limits) == 1504);
    constexpr KernelStackLimit single[] = {{121, 592}};
    static_assert(kernel_stack_for(121, single) == 592);
    static_assert(kernel_stack_for(0, single) == 592);
}
