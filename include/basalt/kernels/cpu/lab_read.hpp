// include/basalt/kernels/cpu/lab_read.hpp - lab: how the CPU's experts are read from RAM. No switch changes a result.
#pragma once

namespace basalt::kernels::cpu {

struct LabRead {
    int hint = 0;       ///< LAB_CPU_HINT: the exact IQ rows' software prefetch: 0 into every cache (T0, as always), 1 past the L3 (NTA), 2 none
    int ahead = 2048;   ///< LAB_CPU_AHEAD: the NTA prefetch's distance in bytes
    int tasks = 0;      ///< LAB_CPU_TASKS: parts a thread instead of kTasksPerThread (0: as always)
    int mix = 0;        ///< LAB_CPU_MIX=1: the parts of a batch's experts are taken in turn (first part of each, second part of each, ...), so that experts already in the cache are computed while others are still read
};
extern LabRead lab_read;

}  // namespace basalt::kernels::cpu
