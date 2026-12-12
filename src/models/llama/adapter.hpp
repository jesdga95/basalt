// src/models/llama/adapter.hpp - the plain-llama adapter (LlamaForCausalLM dense: Nanbeige4.3-33B).
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::llama {
std::unique_ptr<model::ModelAdapter> make_adapter();
}  // namespace basalt::models::llama