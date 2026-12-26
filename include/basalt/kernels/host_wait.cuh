// include/basalt/kernels/host_wait.cuh - a kernel's wait for a word the host writes, with an end.
//
// A window's kernels wait for the host's answers (the CPU experts, the n-gram rows) in mapped memory. If the process dies inside
// a window - killed, crashed, its console closed - the answer never comes. Without an end the kernel then spins for good: on
// Windows the dead process keeps its RAM and VRAM and the card runs at 100% until the machine restarts. So the wait gives up
// after kHostWaitNs, and through the sticky word (wait_abort.hpp) every later wait of this kind then ends at once: the graph
// runs out and the process goes away. A live host that takes longer loses the window and has to be restarted, whatever
// --stall-seconds allows, so the time is far above any answer from a slow drive. Without a word there is no end: nobody
// would learn that the wait gave up.
#pragma once

#include "basalt/kernels/wait_abort.hpp"

#include <cstdint>

namespace basalt::kernels {

constexpr unsigned long long kHostWaitNs = 600000000000ull;

static __device__ __noinline__ bool host_wait_give_up(unsigned long long* word, unsigned long long waited, unsigned long long code) {
    return wait_give_up_inline(word, waited, kHostWaitNs, code);
}

/// Until `ready()`: polls it every `nap` ns. `word`: wait_abort_device_word().
template <class Ready>
__device__ __forceinline__ void host_wait(Ready&& ready, unsigned long long* word, unsigned kind, unsigned nap = 64) {
    unsigned long long t0 = 0;
    for (unsigned spins = 1; !ready(); ++spins) {
        __nanosleep(nap);
        if ((spins & 1023u) != 0u) continue;
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (t0 == 0) t0 = now;
        const unsigned long long waited = now - t0;
        if (word != nullptr && waited >= kWaitPollNs && host_wait_give_up(word, waited, wait_abort_code_of(kWaitHostAnswer, kind, 0u, 0u))) return;
    }
}

}  // namespace basalt::kernels
