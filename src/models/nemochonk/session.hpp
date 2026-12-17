#pragma once
#include "nano.hpp"
#include "basalt/model/adapter.hpp"

namespace basalt::models::nemochonk {
struct Placement;
struct Mtp;
class Vision;
std::unique_ptr<model::ModelSession> make_session(const Network& net, int context, Placement& place,
                                                  const std::string& dump, Vision* vision, const Mtp* mtp, int window,
                                                  bool fp8);
}
