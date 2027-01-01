// include/basalt/models/qwen4exp/serve/record_event.hpp - record an adapt event, fencing a failed record by
// draining its stream instead of leaving a stale event for the following sync.
#pragma once

#include "basalt/log.hpp"

#include <cuda_runtime.h>

namespace basalt::models::qwen4exp::serve {

// Records ev on s, whose device the call site expects to be `expected`.  A failed record is fenced by
// draining s instead: a stale event is harmless once the stream has run, so only a failed drain aborts.
// The log names the stream's device, the current device and the expected device: a record fails with an
// invalid handle when the event and the stream are on different devices.  Sticky errors are cleared here,
// after logging, so they cannot be reported later under an unrelated launch's name.
inline bool record_event(cudaEvent_t ev, cudaStream_t s, int expected, const char* what) {
    const cudaError_t e = cudaEventRecord(ev, s);
    if (e == cudaSuccess) return true;
    int sdev = -1;
#if CUDART_VERSION >= 12080
    if (cudaStreamGetDevice(s, &sdev) != cudaSuccess) {
        (void) cudaGetLastError();
        sdev = -1;
    }
#endif
    int dev = -1;
    (void) cudaGetDevice(&dev);
    basalt::log::error("basalt serve", "%s: %s (stream device %d, current device %d, expected device %d; "
                       "draining the stream)",
                       what, cudaGetErrorString(e), sdev, dev, expected);
    (void) cudaGetLastError();
    if (const cudaError_t de = cudaStreamSynchronize(s); de != cudaSuccess) {
        basalt::log::error("basalt serve", "%s: drain after failed record also failed: %s", what,
                           cudaGetErrorString(de));
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve
