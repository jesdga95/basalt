// src/models/qwen4exp/kernel_stack.hpp - CUDA stack bytes per thread by compute capability.
#pragma once

#include <cstddef>

namespace basalt::models::qwen4exp {

struct KernelStackLimit { int cc; unsigned bytes; };

// If the card's capability is unavailable, keep the conservative limit across all images.
template<size_t N>
constexpr size_t kernel_stack_for(int cc, const KernelStackLimit (&limits)[N]) {
    size_t largest = 0;
    for (const auto& entry : limits) {
        if (entry.cc == cc) return entry.bytes;
        if (entry.bytes > largest) largest = entry.bytes;
    }
    return largest;
}

size_t measured_kernel_stack_bytes(int cc);

}  // namespace basalt::models::qwen4exp
