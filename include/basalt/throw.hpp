// include/basalt/throw.hpp - throws a standard exception with a printf-style message, for files that need nothing else of
// <stdexcept> and <string>. nvcc parses a .cu file's headers three times, so kernels' launch code throws through these.
#pragma once

#include "basalt/platform/format_check.hpp"

namespace basalt {

/// throws std::runtime_error: a call to the card failed
[[noreturn]] void throw_runtime(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);
/// throws std::invalid_argument: the caller's shapes or pointers are not ones the kernel takes
[[noreturn]] void throw_invalid(const char* fmt, ...) BASALT_PRINTF_FORMAT(1, 2);

}  // namespace basalt
