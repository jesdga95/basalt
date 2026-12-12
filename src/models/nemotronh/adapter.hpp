// src/models/nemotronh/adapter.hpp - the nemotronh adapter contract: the factory the engine's model registry calls.
// adapter.cpp holds what the model says about its tokenizer, tool grammar and GPU modes.
#pragma once

#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::nemotronh {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace basalt::models::nemotronh
