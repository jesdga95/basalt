#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <functional>

namespace basalt::models::deepseek41::dspark_detail {

struct RoutedWeights {
    // MXFP4 keeps three matrices. The native kernels take one gate/up/down blob per kept expert.
    void *mx_gate = nullptr, *mx_up = nullptr, *mx_down = nullptr;
    void* native_experts = nullptr;
    kernels::NativeExpertLayout layout;
    float *router = nullptr, *router_bias = nullptr;
    int n_exp = 0;
};

std::string dspark_tensor_ranges_problem(const std::vector<TensorInfo>& tensors, uint64_t data_bytes);
bool dspark_fp32_matrix(const TensorInfo* tensor, uint64_t width, uint64_t rows, std::string& err);

std::string dspark_fixed_metadata_problem(const std::map<std::string, MetaValue>& meta);
bool dspark_read_ids(const MetaValue* targets, const MetaValue* mask, int64_t layers, int64_t vocab,
                     std::vector<int>& target_layers, int32_t& mask_id, std::string& err);

bool dspark_place_routed(RoutedWeights& weights, const std::string& prefix, const std::vector<int>& kept,
                         const std::function<const TensorInfo*(const std::string&)>& find,
                         const std::function<bool(void**, size_t)>& alloc,
                         const std::function<void(uint64_t, size_t, void*)>& queue, std::string& err);

}  // namespace basalt::models::deepseek41::dspark_detail
