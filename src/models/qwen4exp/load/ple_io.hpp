// models/qwen4exp/load/ple_io.hpp - `--ple-io auto`: whether the n-gram table goes into RAM.
#pragma once

#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// `--ple-io auto` opens the table direct and decides once the expert tier is placed and filled: the table goes into
/// RAM when the tier holds every expert the GPUs do not (none left to the file and the OS cache), the RAM this process
/// may use is `known` (a container's limit read, not only the host's), and what is still available above the reserve
/// holds the table.  The tier is sized before the table takes anything, so the table never shrinks it.
inline bool ple_auto_ram(bool experts_whole, bool known, uint64_t available, uint64_t reserve, uint64_t table_bytes) {
    return experts_whole && known && available > reserve && available - reserve >= table_bytes;
}

}  // namespace basalt::models::qwen4exp::generate
