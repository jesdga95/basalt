#pragma once
#include "nano.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::models::nemochonk {
std::unique_ptr<model::ModelSession> make_session(const Network& net, int context, const int& vram_per_layer,
                                                  const std::string& dump);
}
