// src/program/serve/park_mount.hpp - whether a parked image can be mounted on this runtime.
#pragma once

#include <cstddef>

namespace basalt::program::serve {

/// A parked image mounts only when every state it holds is the size this runtime makes now.
/// `want` is the runtime's size at that position. 0 means it could not be measured now: the
/// KV pool refused the probe (or the session could not be asked), which says nothing about
/// the image's layout. Only a measured size that differs is a mismatch.
inline bool parked_state_sized(std::size_t saved, std::size_t want) {
    return want == 0 || saved == want;
}

}  // namespace basalt::program::serve
