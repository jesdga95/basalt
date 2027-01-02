// A tier takes the widest window a model's batch windows hold: the rows of a full batch window times the experts a row uses (peer_experts.hpp).
#include "basalt/core/peer_experts.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>

int main() {
    using basalt::core::PeerExperts;
    constexpr int64_t rows = 128, used = 10, want = rows * used;
    PeerExperts::set_capacity(want);
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: asked for %lld entries, the tier takes %lld\n", (long long) want, (long long) PeerExperts::capacity());
        return 1;
    }
    PeerExperts::set_capacity(64);   // a later, narrower ask never lowers it
    if (PeerExperts::capacity() != want) {
        std::printf("peer_capacity_test: a narrower ask lowered the capacity to %lld\n", (long long) PeerExperts::capacity());
        return 1;
    }
    // On an invalid device index, open_plain must report the real CUDA error rather than masking it as OOM (code 2),
    // and must not leave a new sticky CUDA error behind after cleanup.
    {
        int dev_count = 0;
        const cudaError_t q = cudaGetDeviceCount(&dev_count);
        (void) cudaGetLastError();
        // On driverless hosts cudaGetLastError() itself always returns cudaErrorInsufficientDriver/NoDevice.
        const cudaError_t baseline = cudaGetLastError();
        const int bad_dev = q == cudaSuccess ? dev_count + 16 : 0;
        PeerExperts peer;
        std::string err;
        if (peer.open_plain(bad_dev, 1, 2, 256, 256, nullptr, err)) {
            std::printf("peer_capacity_test: open_plain unexpectedly succeeded on invalid device %d\n", bad_dev);
            return 1;
        }
        if (err.find("peer experts: ") == std::string::npos || err.find("(code 2)") != std::string::npos) {
            std::printf("peer_capacity_test: open_plain masked error on device %d: %s\n", bad_dev, err.c_str());
            return 1;
        }
        const cudaError_t left = cudaGetLastError();
        if (left != baseline) {
            std::printf("peer_capacity_test: open_plain changed sticky CUDA error from %d to %d\n",
                        (int) baseline, (int) left);
            return 1;
        }
    }
    std::printf("peer_capacity_test: %lld entries\n", (long long) want);
    return 0;
}
