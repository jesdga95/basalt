// src/models/dory2/adapter.hpp - the dory2 adapter contract: the factory the engine's model registry calls.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::dory2 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::dory2
