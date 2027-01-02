// src/core/conversation_kv_stream.cpp - the shared streamed K/V restore driver; see the header for the contract.
#include "basalt/core/conversation_kv_stream.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/progress.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <set>

namespace basalt::core {
namespace {

constexpr const char* kWhat = "conversation K/V stream";

// Image bytes [at, at + n) into the device destination's pages `page` bytes apart `stride` bytes apart.  Both
// directions' geometry: the store hands the sink host bytes and this is restore, so the device side is the
// destination; a contiguous destination never enters the 2-D branch.
bool paged_h2d(ConversationKvPart p, const uint8_t* image, uint64_t n, uint64_t at, std::string& error) {
    if (!n) return true;
    if (p.page == 0 || p.page == p.stride) {
        const cudaError_t e = device_copy(static_cast<uint8_t*>(p.dst) + at, image, n, cudaMemcpyDefault);
        if (e == cudaSuccess) return true;
        error = std::string(kWhat) + ": " + cudaGetErrorString(e);
        return false;
    }
    uint64_t done = 0;
    while (done < n) {
        const uint64_t pos = at + done, pg = pos / p.page, off = pos % p.page;
        // A partial page: one row from `off`; the arithmetic ran in validation, pg * stride cannot overflow.
        const uint64_t first = pg * p.stride + off;
        if (off != 0 || n - done < p.page) {
            const uint64_t w = std::min(p.page - off, n - done);
            const cudaError_t e = device_copy_2d(static_cast<uint8_t*>(p.dst) + first, p.stride, image + done, p.page,
                                                 w, 1, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                error = std::string(kWhat) + ": " + cudaGetErrorString(e);
                return false;
            }
            done += w;
        } else {  // whole pages: `h` device rows of `page` bytes, host rows `page` apart
            const uint64_t h = (n - done) / p.page;
            const cudaError_t e = device_copy_2d(static_cast<uint8_t*>(p.dst) + first, p.stride, image + done, p.page,
                                                 p.page, h, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) {
                error = std::string(kWhat) + ": " + cudaGetErrorString(e);
                return false;
            }
            done += h * p.page;
        }
    }
    return true;
}

// Restores the thread's previous device on every exit, including sink exceptions.
class DeviceRestore {
public:
    DeviceRestore() : have_previous_(cudaGetDevice(&previous_) == cudaSuccess) {}
    ~DeviceRestore() {
        if (active_) (void) cudaSetDevice(previous_);
    }

    bool have_previous() const { return have_previous_; }
    bool select(int device) {
        if (!have_previous_) return false;
        active_ = true;
        return cudaSetDevice(device) == cudaSuccess;
    }
    bool restore() {
        if (!active_) return true;
        if (cudaSetDevice(previous_) != cudaSuccess) return false;
        active_ = false;
        return true;
    }

private:
    int previous_ = 0;
    bool have_previous_ = false;
    bool active_ = false;
};

}  // namespace

bool conversation_kv_stream_restore(ConversationKvRead& kv, const std::vector<ConversationKvLayer>& layers,
                                    std::string& error) {
    if (kv.layers() != layers.size()) {
        error = std::string(kWhat) + ": layer count differs from the read";
        return false;
    }
    // The caller's current device is remembered at entry: the sink may run on this very thread and leave its own
    // device choice behind, and the caller is entitled to find what it left.
    int caller_device = 0;
    const bool have_caller = cudaGetDevice(&caller_device) == cudaSuccess;
    // Checked, not `(void)`: a failed restoration leaves the caller on the wrong card, and that is a failure of
    // this call, not a detail to drop. On an already-failing return the first error stands.
    const auto restore_caller = [&]() {
        if (!have_caller) return true;
        // Even selecting the current device can initialize its context when the read had no bytes.
        int current = -1;
        if (cudaGetDevice(&current) == cudaSuccess && current == caller_device) return true;
        return cudaSetDevice(caller_device) == cudaSuccess;
    };
    // Everything the sink needs and everything that could fault mid-copy, checked before the first write: exact
    // payload sizes, a destination for every byte, page geometry whose arithmetic cannot overflow, and a device
    // this thread can select.
    std::set<int> devices;
    for (size_t l = 0; l < layers.size(); ++l)
        for (int p = 0; p < 5; ++p) {
            const ConversationKvPart& part = layers[l].parts[(size_t) p];
            if (kv.bytes(l, p) != part.bytes) {
                error = std::string(kWhat) + ": layer " + std::to_string(l) + " part " + std::to_string(p) +
                        " payload size differs from the destination";
                return false;
            }
            if (part.bytes == 0) continue;
            if (part.dst == nullptr) {
                error = std::string(kWhat) + ": layer " + std::to_string(l) + " part " + std::to_string(p) +
                        " has no destination";
                return false;
            }
            if (part.page != 0 && part.page > part.stride) {
                error = std::string(kWhat) + ": layer " + std::to_string(l) + " part " + std::to_string(p) +
                        " stride is smaller than its page";
                return false;
            }
            if (part.page != 0 && part.page != part.stride) {
                // Last byte's address: ceil(bytes / page) pages at stride, plus the bytes inside the last page.
                if (part.bytes > UINT64_MAX - (part.page - 1)) {
                    error = std::string(kWhat) + ": layer " + std::to_string(l) + " part " + std::to_string(p) +
                            " strided extent overflows";
                    return false;
                }
                const uint64_t pages = (part.bytes + part.page - 1) / part.page;
                if (pages - 1 > (UINT64_MAX - part.page) / part.stride) {
                    error = std::string(kWhat) + ": layer " + std::to_string(l) + " part " + std::to_string(p) +
                            " strided extent overflows";
                    return false;
                }
            }
            if (devices.insert(part.device).second) {
                DeviceRestore probe;
                if (!probe.have_previous()) {
                    (void) cudaGetLastError();
                    error = std::string(kWhat) + ": no current device to probe from";
                    return false;
                }
                if (!probe.select(part.device)) {
                    (void) cudaGetLastError();
                    error = std::string(kWhat) + ": no such destination device " + std::to_string(part.device);
                    return false;
                }
                if (!probe.restore()) {
                    (void) cudaGetLastError();
                    error = std::string(kWhat) + ": could not restore the probing device";
                    return false;
                }
            }
        }

    // The store may run its sink on several reader threads at once, so no thread may write a shared string without
    // the mutex: each copy's reason stays thread-local until the first failure wins the lock and publishes it once.
    std::mutex fail_mu;
    std::string sink_error;
    const ConversationKvSink sink = [&layers, &fail_mu, &sink_error](size_t layer, int part, uint64_t offset,
                                                                     const uint8_t* src, uint64_t bytes) {
        try {  // the store's reader threads have no exception boundary: nothing may escape
            if (layer >= layers.size() || part < 0 || part > 4) return false;
            const ConversationKvPart& p = layers[layer].parts[(size_t) part];
            if (offset > p.bytes || bytes > p.bytes - offset) return false;
            progress_beat();  // the serve watchdog: a long conversation's K/V is still arriving
            DeviceRestore device;
            if (!device.select(p.device)) return false;
            std::string local;  // this thread's copy reason until (and unless) it is the first to publish
            bool ok = paged_h2d(p, src, bytes, offset, local);
            // The store's reader threads are reused: leave each one on the device it came in on.
            if (!device.restore()) {
                if (local.empty()) local = std::string(kWhat) + ": could not restore the sink thread's device";
                ok = false;
            }
            if (ok) return true;
            std::lock_guard<std::mutex> lk(fail_mu);
            if (sink_error.empty()) sink_error = std::move(local);
            return false;
        } catch (...) {
            return false;
        }
    };
    const auto drain_devices = [&]() {
        bool ok = true;
        for (const int d : devices)
            if (cudaSetDevice(d) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
            }
        return ok;
    };
    // A reader can throw after delivering some pieces. Finish outstanding copies
    // and restore the device before even allocating a diagnostic for the failure.
    bool read_ok = false;
    try {
        read_ok = kv.read(sink, error);
    } catch (...) {
        // The caller invalidates partial destinations on a failed read.
    }
    const bool drained = drain_devices();
    const bool restored = restore_caller();
    if (!read_ok) {
        std::lock_guard<std::mutex> lk(fail_mu);
        if (error.empty())
            error = sink_error.empty() ? std::string(kWhat) + ": the read failed" : std::move(sink_error);
    }
    // Every read outcome drains the destination devices and restores the caller's device before returning. Cleanup
    // failures are appended without hiding the first read error; a false read stays false even if cleanup also fails.
    if (!drained) {
        if (!error.empty()) error += "; ";
        error += std::string(kWhat) + ": a destination device did not finish";
    }
    if (!restored) {
        if (!error.empty()) error += "; ";
        error += std::string(kWhat) + ": could not restore the calling thread's device";
    }
    (void) cudaGetLastError();  // drain the CUDA error latch after the device checks
    return read_ok && drained && restored;
}

}  // namespace basalt::core
