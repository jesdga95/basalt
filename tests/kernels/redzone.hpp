// tests/kernels/redzone.hpp - exact-byte device allocations for the compute-sanitizer tail check.
//
// A tail over-read is a read past the last byte a tensor owns. Plain `compute-sanitizer --tool memcheck` cannot
// always see one: the driver hands out device memory in 2 MiB slabs and the sanitizer tracks the allocation's own
// extent, so a read that lands in a neighbouring allocation's bytes (or in a slab's unused tail) is a legal address
// and passes. `compute-sanitizer --tool memcheck --padding 65536` puts a 64 KiB guard band after every allocation,
// tracked at byte granularity, so one byte past the end is an invalid access.
//
// Two rules make that check mean something, and this header holds both:
//
//   1. Every tensor gets its OWN allocation of EXACTLY its byte count. A tensor carved out of a shared arena has no
//      redzone at the internal boundary, so an over-read across it is invisible however the sanitizer is configured.
//      `exact_alloc` therefore never rounds and never shares.
//   2. The guard band must be proven live before a green run is trusted. red_control.cu plants a one-byte over-read
//      and says so; tools/run_sanitizer.sh refuses to trust a parity run whose control did not fault.
//
// This header holds host code only; the control's kernels live in red_control.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace redzone {

// The size the guard-band control reads past.  A 2 MiB allocation is where plain memcheck loses the tail: the
// driver serves it from a 2 MiB slab, so the byte past its end is another allocation's byte and the read is legal.
// Every smaller size this was measured at (17 B, 4 KiB) is caught by plain memcheck as well, so only a size like
// this one tells a live guard band apart from a sanitizer that merely attached.
inline constexpr size_t kGuardBandSize = 2u * 1024u * 1024u;

// cudaMalloc of exactly `bytes`, with nothing spare after it. The returned pointer is the tensor's first byte and
// the byte at `ptr + bytes` is the first byte past it, which is what the guard band has to cover.
inline void* exact_alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    void* p = nullptr;
    cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(e));
        std::exit(2);
    }
    return p;
}

// The same allocation, filled with a byte the kernel is not expected to write, so a row a kernel leaves alone shows
// up as untouched.
inline uint8_t* exact_poisoned(size_t bytes, uint8_t fill = 0xa5) {
    uint8_t* p = static_cast<uint8_t*>(exact_alloc(bytes));
    if (!p) return nullptr;
    cudaError_t e = cudaMemset(p, fill, bytes);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMemset failed: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
    return p;
}

// A device copy of `count` elements from host memory, in an allocation of exactly that size.
template <typename T>
T* exact_copy(const T* host, size_t count) {
    T* p = static_cast<T*>(exact_alloc(count * sizeof(T)));
    if (!p) return nullptr;
    cudaError_t e = cudaMemcpy(p, host, count * sizeof(T), cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D failed: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
    return p;
}

// A device copy of a host vector, in an allocation of exactly its size.
template <typename T>
T* exact_copy(const std::vector<T>& host) {
    return exact_copy(host.data(), host.size());
}

// A device buffer of `count` zeroed elements, in an allocation of exactly that size.
template <typename T>
T* exact_zeros(size_t count) {
    T* p = static_cast<T*>(exact_alloc(count * sizeof(T)));
    if (!p) return nullptr;
    cudaError_t e = cudaMemset(p, 0, count * sizeof(T));
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaMemset failed: %s\n", cudaGetErrorString(e));
        std::exit(2);
    }
    return p;
}

}  // namespace redzone
