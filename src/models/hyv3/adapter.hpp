// src/models/hyv3/adapter.hpp - the hyv3 adapter contract: the factory the engine's model registry calls.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::hyv3 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::hyv3
