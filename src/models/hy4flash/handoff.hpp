// src/models/hy4flash/handoff.hpp - pinned staging between the two pipeline cards.
#pragma once

#include "basalt/core/on_device.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::hy4flash {

struct Handoff {
    float* h[2] = {nullptr, nullptr};
    float* last = nullptr;
    int64_t floats = 0;
    int slot = 0;

    bool reserve(int64_t count, int head_device, cudaStream_t head_stream, std::string& err) {
        if (count <= floats) return true;
        if (h[0] || h[1]) {
            // The head card may still be reading the previous chunk. Keep both slots on failure.
            const core::OnDevice on(head_device);
            if (!on.ok()) {
                err = "cannot select the head card for hand-off growth";
                return false;
            }
            const cudaError_t status = cudaStreamSynchronize(head_stream);
            if (status != cudaSuccess) {
                (void) cudaGetLastError();   // report this failure here, not again on the next chunk
                err = std::string("cannot drain the head card for hand-off growth: ") + cudaGetErrorString(status);
                return false;
            }
        }
        for (float*& p : h) {
            if (p) cudaFreeHost(p);
            p = nullptr;
        }
        last = nullptr;
        floats = 0;
        for (float*& p : h) {
            void* mem = nullptr;
            if (cudaMallocHost(&mem, (size_t) count * sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "no pinned room for the hand-off";
                return false;
            }
            p = (float*) mem;
        }
        floats = count;
        return true;
    }
};

}  // namespace basalt::models::hy4flash
