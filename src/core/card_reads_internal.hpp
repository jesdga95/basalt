// src/core/card_reads_internal.hpp - what the backends of CardReads share.
#pragma once

#include "basalt/core/card_reads.hpp"
#include "basalt/core/card_window.hpp"

namespace basalt::core {
/// Windows: written into the end of every piece before its read (card_reads_windows.cpp).
inline constexpr uint64_t kCardMark = 0x5353'4461'6d6e'9e37ull;
}  // namespace basalt::core
