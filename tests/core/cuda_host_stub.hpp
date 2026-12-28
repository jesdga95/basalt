// tests/core/cuda_host_stub.hpp - the CUDA calls of the expert tier over host memory, for a test that must not touch a
// card. Force-included ahead of the tier's sources: "device" memory is the heap, streams run at once, and the bytes each
// copy direction moved are counted. Only what those sources call is here; the test's link has no other CUDA reference.
#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <vector>

namespace cuda_stub {

struct PendingCopy { void* dst; const void* src; size_t bytes; };

struct State {
    uint64_t total = 8ull << 30, used = 0;   // the accounted card, far larger than what the test allocates
    uint64_t h2d = 0, d2d = 0, h2d_calls = 0, d2h_calls = 0, stream_syncs = 0;
    bool defer_d2h = false;
    std::vector<PendingCopy> pending_d2h;
    bool defer_h2d = false;                 // opt-in single-stream ordering for page table tests
    std::vector<PendingCopy> pending_h2d;
    int64_t bad = 0;                         // a device address outside every live allocation
    std::map<uintptr_t, uint64_t> live;      // [device address] bytes
};
inline State& state() {
    static State s;
    return s;
}
inline void add(void* p, uint64_t bytes) {
    state().live[(uintptr_t) p] = bytes;
    state().used += bytes;
}
inline void drop(void* p) {
    const auto it = state().live.find((uintptr_t) p);
    if (it == state().live.end()) return;
    state().used -= it->second;
    state().live.erase(it);
}
/// Whether [p, p + n) is live. Mapped segments beside each other count as one range.
inline bool in_device(const void* p, uint64_t n) {
    uintptr_t at = (uintptr_t) p;
    const uintptr_t end = at + n;
    while (at < end) {
        auto it = state().live.upper_bound(at);
        if (it == state().live.begin()) return false;
        --it;
        if (at >= it->first + it->second) return false;
        at = it->first + it->second;
    }
    return true;
}
template <class T> cudaError_t alloc(T** p, size_t n) {
    if (state().used + n > state().total) return cudaErrorMemoryAllocation;
    *p = (T*) ::malloc(n);
    std::memset(*p, 0xcd, n);   // a slot nobody zeroed shows
    add(*p, n);
    return cudaSuccess;
}
inline cudaError_t release(void* p) {
    drop(p);
    ::free(p);
    return cudaSuccess;
}
template <class T> cudaError_t host_alloc(T** p, size_t n, unsigned = 0) {
    *p = (T*) ::malloc(n);
    return cudaSuccess;
}
inline cudaError_t host_free(void* p) {
    ::free(p);
    return cudaSuccess;
}
inline cudaError_t copy(void* d, const void* s, size_t n, cudaMemcpyKind kind, cudaStream_t = nullptr) {
    if (kind != cudaMemcpyDeviceToHost && !in_device(d, n)) ++state().bad;
    if (kind != cudaMemcpyHostToDevice && !in_device(s, n)) ++state().bad;
    if (kind == cudaMemcpyHostToDevice) {
        state().h2d += n;
        ++state().h2d_calls;
        if (state().defer_h2d) {
            state().pending_h2d.push_back({d, s, n});
            return cudaSuccess;
        }
    }
    if (kind == cudaMemcpyDeviceToDevice) state().d2d += n;
    if (kind == cudaMemcpyDeviceToHost) {
        ++state().d2h_calls;
        if (state().defer_d2h) {
            state().pending_d2h.push_back({d, s, n});
            return cudaSuccess;
        }
    }
    std::memmove(d, s, n);
    return cudaSuccess;
}
// The deferred test records and waits on one event before queueing any later copy.
inline cudaError_t sync(cudaStream_t = nullptr) {
    for (const auto& job : state().pending_h2d) std::memmove(job.dst, job.src, job.bytes);
    state().pending_h2d.clear();
    for (const auto& job : state().pending_d2h) std::memmove(job.dst, job.src, job.bytes);
    state().pending_d2h.clear();
    return cudaSuccess;
}
inline cudaError_t stream_sync(cudaStream_t stream) {
    ++state().stream_syncs;
    return sync(stream);
}
inline cudaError_t event_sync(cudaEvent_t) { return sync(); }
inline cudaError_t fill(void* d, int v, size_t n, cudaStream_t = nullptr) {
    if (!in_device(d, n)) ++state().bad;
    std::memset(d, v, n);
    return cudaSuccess;
}
template <class... A> cudaError_t ok(A&&...) { return cudaSuccess; }
template <class T> cudaError_t handle(T* h, unsigned = 0, int = 0) {
    *h = reinterpret_cast<T>((uintptr_t) 0x1000);
    return cudaSuccess;
}
inline cudaError_t zero(int* v) { *v = 0; return cudaSuccess; }
inline cudaError_t one_card(int* v) { *v = 1; return cudaSuccess; }
inline cudaError_t attribute(int* v, cudaDeviceAttr, int) { *v = 0; return cudaSuccess; }
inline cudaError_t priorities(int* lo, int* hi) { *lo = *hi = 0; return cudaSuccess; }
inline cudaError_t mem_info(size_t* free_b, size_t* total_b) {
    *total_b = state().total;
    *free_b = state().total - state().used;
    return cudaSuccess;
}
inline cudaError_t alias(void** d, void* h, unsigned) { *d = h; return cudaSuccess; }
template <class... A> cudaError_t refuse(A&&...) { return cudaErrorNotSupported; }
inline const char* text(cudaError_t) { return "stub error"; }

}  // namespace cuda_stub

#undef cudaGetDriverEntryPointByVersion
#undef cudaGetDeviceProperties
#define cudaDeviceGetAttribute cuda_stub::attribute
#define cudaDeviceGetPCIBusId cuda_stub::refuse
#define cudaDeviceGetStreamPriorityRange cuda_stub::priorities
#define cudaDeviceSynchronize cuda_stub::ok
#define cudaEventCreateWithFlags cuda_stub::handle
#define cudaEventDestroy cuda_stub::ok
#define cudaEventQuery cuda_stub::ok
#define cudaEventRecord cuda_stub::ok
#define cudaEventSynchronize cuda_stub::event_sync
#define cudaFree cuda_stub::release
#define cudaFreeHost cuda_stub::host_free
#define cudaGetDevice cuda_stub::zero
#define cudaGetDeviceCount cuda_stub::one_card
#define cudaGetDeviceProperties cuda_stub::refuse
#define cudaGetDriverEntryPointByVersion cuda_stub::refuse
#define cudaGetErrorString cuda_stub::text
#define cudaGetLastError cuda_stub::ok
#define cudaHostAlloc cuda_stub::host_alloc
#define cudaHostGetDevicePointer cuda_stub::alias
#define cudaHostRegister cuda_stub::ok
#define cudaHostUnregister cuda_stub::ok
#define cudaInitDevice cuda_stub::ok
#define cudaMalloc cuda_stub::alloc
#define cudaMemGetInfo cuda_stub::mem_info
#define cudaMemcpy cuda_stub::copy
#define cudaMemcpyAsync cuda_stub::copy
#define cudaMemset cuda_stub::fill
#define cudaMemsetAsync cuda_stub::fill
#define cudaSetDevice cuda_stub::ok
#define cudaStreamCreateWithFlags cuda_stub::handle
#define cudaStreamCreateWithPriority cuda_stub::handle
#define cudaStreamDestroy cuda_stub::ok
#define cudaStreamQuery cuda_stub::ok
#define cudaStreamSynchronize cuda_stub::stream_sync
#define cudaStreamWaitEvent cuda_stub::ok
// The engine's own card queries and address ranges, defined by the test
#define device_memory stub_device_memory
#define device_rates stub_device_rates
#define devices_allocate stub_devices_allocate
#define nvml_device_memory stub_nvml_device_memory
#define vmm stub_vmm
