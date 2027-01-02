// Validation of the DeepSeek-V4.1 DSpark GGUF.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"

namespace basalt::models::deepseek41 {
struct Pack;
namespace dspark_detail {

std::string dspark_target_problem(const Pack& pack);
bool dspark_routed_shape(const TensorInfo& t, bool down);
uint64_t dspark_tensor_weight_bytes(const TensorInfo& t, size_t keep);

std::string dspark_tensor_ranges_problem(const std::vector<TensorInfo>& tensors, uint64_t data_bytes);
std::string dspark_fixed_metadata_problem(const std::map<std::string, MetaValue>& meta);
bool dspark_read_ids(const MetaValue* targets, const MetaValue* mask, int64_t layers, int64_t vocab,
                     std::vector<int>& target_layers, int32_t& mask_id, std::string& err);
bool dspark_fp32_matrix(const TensorInfo* t, uint64_t width, uint64_t rows, std::string& err);
bool dspark_projection_shape(const TensorInfo& t, uint64_t in, uint64_t out);
bool dspark_markov_tables(const TensorInfo& w1, const TensorInfo& w2, uint64_t vocab);

}  // namespace dspark_detail
}  // namespace basalt::models::deepseek41
