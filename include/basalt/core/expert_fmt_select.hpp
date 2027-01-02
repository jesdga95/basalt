// include/basalt/core/expert_fmt_select.hpp - the CPU format of one routed expert: its own per-expert entry on a v8
// mixed-rate pack, else the layer's format. A pure helper, so a CPU-only test includes it with no CUDA headers.
#pragma once
#include "basalt/kernels/cpu/native_expert.hpp"
#include <cstddef>
#include <vector>
namespace basalt::core {
/// The CPU format of `expert` of `layer`: its own per-expert entry when `per_expert` and the table is populated,
/// else the layer's format.
inline const kernels::cpu::NativeFmt& cpu_expert_fmt(const std::vector<kernels::cpu::NativeFmt>& layer_fmt,
                                                     const std::vector<kernels::cpu::NativeFmt>& per_expert_fmt,
                                                     int n_expert, int layer, int expert, bool per_expert) {
    return (!per_expert_fmt.empty() && per_expert)
               ? per_expert_fmt[(size_t) layer * (size_t) n_expert + (size_t) expert]
               : layer_fmt[(size_t) layer];
}
}  // namespace basalt::core