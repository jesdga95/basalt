#pragma once

#include <cstddef>
#include <vector>

namespace basalt::models::nemochonk {

/// Tekken v15 piece boundaries as UTF-8 byte offsets.
void pretok_tekken(const char* text, size_t size, std::vector<size_t>& ends);

}  // namespace basalt::models::nemochonk
