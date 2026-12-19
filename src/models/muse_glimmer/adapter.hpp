#pragma once

#include "basalt/model/adapter.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace basalt::models::muse_glimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();
void pretok_muse_glimmer(const char* text, size_t size, std::vector<size_t>& ends);
inline constexpr bool kIgnoreMerges = true;

}  // namespace basalt::models::muse_glimmer
