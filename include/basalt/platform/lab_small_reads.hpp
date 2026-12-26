// include/basalt/platform/lab_small_reads.hpp - lab: whether small reads of the n-gram table are out, which a layer waits for soon. The
// large reads nobody waits for (LAB_LEARN_BESIDE) start none of their pieces meanwhile.
#pragma once

#include <atomic>

namespace basalt::platform {

inline std::atomic<int>& lab_small_reads() {
    static std::atomic<int> n{0};
    return n;
}

}  // namespace basalt::platform
