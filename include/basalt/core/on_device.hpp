#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>

namespace basalt::core {

struct OnDevice {
    int previous = -1;
    bool selected = false;
    explicit OnDevice(int device) {
        if (device < 0) { selected = true; return; }
        int cur = 0;
        if (cudaGetDevice(&cur) != cudaSuccess) return;
        if (cur == device) { selected = true; return; }
        if (cudaSetDevice(device) == cudaSuccess) { previous = cur; selected = true; }
    }
    ~OnDevice() { if (previous >= 0) cudaSetDevice(previous); }
    bool ok() const { return selected; }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace basalt::core
