// include/basalt/kernels/wait_abort_text.hpp - a timed-out device wait's code (wait_abort.hpp) in words.
#pragma once

#include <string>

namespace basalt::kernels {

/// "<who>: kind K, line L, block B" for a code.
std::string wait_abort_text(unsigned long long code);

}  // namespace basalt::kernels
