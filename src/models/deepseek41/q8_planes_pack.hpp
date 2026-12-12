// src/models/deepseek41/q8_planes_pack.hpp - in-place Q8_0 to q8_planes repacking for dense DeepSeek-V4.1 weights.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/deepseek41/model.hpp"

#include <map>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// Repack eligible dense Q8_0 attention and shared-expert projections in-place to wgemm::q8_planes (0 extra
/// persistent VRAM) for native_q8_planes_mmvq in decode and prefill::q8 INT8 tensor-core GEMM in prompt chunks.
model::Result repack_q8_planes(const Geometry& g, const std::vector<int>& card_devices,
                               std::map<std::string, DevTensor>& dev);

}  // namespace basalt::models::deepseek41
