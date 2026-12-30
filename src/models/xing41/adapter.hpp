// src/models/xing41/adapter.hpp - Xing4.1-Flash ModelAdapter factory.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::xing41 {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::xing41
