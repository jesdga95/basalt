// include/basalt/platform/lab_small_reads.hpp - lab: whether small reads of the n-gram table are out, which a layer waits for soon. The
// large reads nobody waits for (LAB_LEARN_BESIDE) start none of their pieces meanwhile.
#pragma once

#include <atomic>

namespace basalt::platform {

inline std::atomic<int>& lab_small_reads() {
    static std::atomic<int> n{0};
    return n;
}

/// Takes in the small reads that have landed, without waiting (set by the n-gram table's reader when it opens). That reader takes
/// them in only when a layer asks for them, which can be long after the drive has done them.
inline std::atomic<void (*)()>& lab_take_small_reads() {
    static std::atomic<void (*)()> f{nullptr};
    return f;
}

/// For whoever the small reads hold back: whether they are done, after taking in what has landed.
inline bool lab_small_reads_done() {
    if (lab_small_reads().load(std::memory_order_relaxed) == 0) return true;
    if (void (*const take)() = lab_take_small_reads().load(std::memory_order_acquire)) take();
    return lab_small_reads().load(std::memory_order_relaxed) == 0;
}

}  // namespace basalt::platform
