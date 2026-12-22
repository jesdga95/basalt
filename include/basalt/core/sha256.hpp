#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {
using Sha256Digest = std::array<uint8_t, 32>;
Sha256Digest sha256(const void* data, size_t bytes);
std::string sha256_hex(const Sha256Digest& digest);
}
