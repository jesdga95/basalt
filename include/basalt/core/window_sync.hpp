// include/basalt/core/window_sync.hpp - the blocking CUDA waits of the decode path with their window clocks on:
// a model's own syncs and graph replays go through these so their time lands in the same parts the shared driver
// code times (window_clock.hpp).  Replay/host-side calls only: none of these may run inside a graph capture, the
// rule every Timer already carries.  Never wrap a call that is already timed: the two Timers would count the same
// span twice (examples that carry their own clocks: CapturedGraph::launch / wait_ms, PeerExperts::read_wait /
// read_until, the pool's finish/run, and the batch driver's syncs).
#pragma once

#include <cuda_runtime.h>

#include "basalt/core/sync_yield.hpp"
#include "basalt/core/window_clock.hpp"

namespace basalt::core::window_sync {

/// a stream synchronize, timed as gpu_wait
inline cudaError_t host_sync(cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return cudaStreamSynchronize(s);
}

/// an event synchronize, timed as gpu_wait
inline cudaError_t host_sync(cudaEvent_t e) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return cudaEventSynchronize(e);
}

/// a stream synchronize that waits spin-then-sleep (sync_yield.hpp's query loop) instead of parking the thread,
/// timed as gpu_wait: the guarded window drains' wait.  A plain host_sync parks for the whole wait; this catches
/// a window that is about to finish without a park or wake, and frees the core once the wait runs long.
inline cudaError_t host_sync_yield(cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::gpu_wait);
    return core::sync_yield::stream_sync_window(s);
}

/// a host loop spinning on mapped memory for the GPU: its whole span is gpu_wait
class HostSpin {
public:
    HostSpin() : t(window_clock::Part::gpu_wait) {}
    HostSpin(const HostSpin&) = delete;
    HostSpin& operator=(const HostSpin&) = delete;

private:
    window_clock::Timer t;
};

/// a graph replay, timed as launch
inline cudaError_t timed_graph_launch(cudaGraphExec_t g, cudaStream_t s) {
    window_clock::Timer t(window_clock::Part::launch);
    return cudaGraphLaunch(g, s);
}

}  // namespace basalt::core::window_sync
