// src/core/card_reads_check.hpp - the batch rules CardReads enforces before a backend sees the blobs.
#pragma once

#include "basalt/core/card_reads.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {

/// Every blob is a positive, 512-byte-aligned run of the pack and of the region; the batch has at most kMost blobs.
/// `region_bytes` and `pack_bytes` are the sizes of the opened region and pack. On failure returns false with `err`.
bool card_reads_check(const CardReads::Blob* blobs, int n, uint64_t region_bytes, uint64_t pack_bytes, std::string* err);

}  // namespace basalt::core
