// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace basalt::core {

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}
}  // namespace

ElasticArray::~ElasticArray() {
    if (!base_) return;
    const OnDevice on_device(device_);
    if (plain_) {
        cudaFree(base_);
        return;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return;
    for (const Extent& e : extents_) {
        if (reservoir_) {
            if (vmm::unmap_only(base_ + e.off, e.bytes)) reservoir_->give(e.handle);
        } else {
            vmm::unmap(base_ + e.off, e.bytes, e.handle);
        }
    }
    if (host_mapped_) vmm::unmap_host(base_ + device_end_, reserved_ - device_end_);
    if (!borrowed_) vmm::release_range(base_, reserved_);
}

uint64_t ElasticArray::host_granule() {
    if (!vmm::supported()) return 0;
    const uint64_t dev = vmm::granularity(), host = vmm::host_granularity();
    return dev && host ? std::max(dev, host) : 0;   // both are powers of two
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules, uint64_t host_from) {
    if (bytes == 0) bytes = 1;
    const bool host = host_from < bytes;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = host ? host_granule() : vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            const uint64_t dev_end = host ? std::min(res, (host_from + g - 1) / g * g) : res;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                device_end_ = dev_end;
                base_ = va;
                return true;
            }
        }
    }
    if (host) {
        err = "cannot map pinned host memory into the array (it needs host virtual memory management)";
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, (size_t) bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(p, bytes, idle)) {
        if (idle) cudaFree(p);
        (void) cudaGetLastError();
        err = "cannot initialize the array";
        return false;
    }
    device_ = dev;
    base_ = (uint8_t*) p;
    reserved_ = backed_ = device_end_ = bytes;
    plain_ = true;
    return true;
}

bool ElasticArray::open_at(uint8_t* base, uint64_t bytes, std::string& err, uint32_t step_granules) {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    if (base_ != nullptr || g == 0 || base == nullptr || (uint64_t) (uintptr_t) base % g != 0 || bytes == 0 || bytes % g != 0) {
        err = "a borrowed range takes virtual memory management and whole granules from a granule";
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
    device_ = dev;
    gran_ = g;
    step_ = g <= std::numeric_limits<uint64_t>::max() / mult ? g * mult : g;
    reserved_ = device_end_ = bytes;
    base_ = base;
    borrowed_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(device_end_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

// The host part, whole and zero before anything reads it, once `bytes` reach it.
bool ElasticArray::back_host(uint64_t bytes, std::string& err, void* stream) {
    if (bytes <= device_end_ || host_mapped_) return true;
    const OnDevice on_device(device_);
    uint8_t* const at = base_ + device_end_;
    const uint64_t n = reserved_ - device_end_;
    if (!vmm::map_host(at, n)) {
        out_of_host_memory_ = true;
        err = "out of page-locked host memory for the array";
        return false;
    }
    bool idle = false;
    if (!clear_extent(at, n, idle, (cudaStream_t) stream)) {
        host_mapped_ = unusable_ = !idle || !vmm::unmap_host(at, n);
        err = "cannot initialize the array's host memory";
        return false;
    }
    host_mapped_ = true;
    return true;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = out_of_host_memory_ = false;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (bytes <= backed_) return true;
    if (bytes > reserved_) {
        err = "the array is full";
        return false;
    }
    const uint64_t n = growth(bytes);
    if (n == 0) return back_host(bytes, err, stream);
    const OnDevice on_device(device_);
    const uint64_t want = backed_ + n;
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    if (reservoir_) {
        if (!ensure_paged(n, keep_free, err, stream, *reservoir_)) return false;
        return back_host(bytes, err, stream);
    }
    if (keep_free > 0) {
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (!device_memory(-1, free_b, total_b, why)) {
            err = "cannot read the free device memory: " + why;
            return false;
        }
        if (keep_free > free_b || n > free_b - keep_free) {
            err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
            return false;
        }
    }
    // Cap each VMM extent so trim() can always reclaim unused tail VRAM even after a large single-shot grow.
    constexpr uint64_t kMaxExtentBytes = 8ull << 20;
    const uint64_t max_chunk = step_ >= kMaxExtentBytes ? step_ : ((kMaxExtentBytes + step_ - 1) / step_) * step_;
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap(base_ + e.off, e.bytes, e.handle)) {
                unusable_ = true;
                return;
            }
            extents_.pop_back();
        }
    };
    uint64_t done = 0;
    while (done < n) {
        const uint64_t chunk = std::min(n - done, max_chunk);
        const unsigned long long h = vmm::map(base_ + start + done, chunk, &out_of_memory_);
        if (!h) {   // any failure but a clean out-of-memory may leave the range mapped untracked
            undo();
            if (!unusable_) unusable_ = !out_of_memory_;
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + done, chunk, h});
        done += chunk;
    }
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (cudaStream_t) stream)) {
        if (!idle) unusable_ = true;
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = want;
    return back_host(bytes, err, stream);
}

bool ElasticArray::ensure_paged(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir& res) {
    const uint64_t pages = n / gran_;
    if (keep_free > 0) {   // only the pages the floor cannot give are new device memory
        const uint64_t fresh = pages > res.free_pages() ? (pages - res.free_pages()) * gran_ : 0;
        uint64_t free_b = 0, total_b = 0;
        std::string why;
        if (fresh > 0) {
            if (!device_memory(-1, free_b, total_b, why)) {
                err = "cannot read the free device memory: " + why;
                return false;
            }
            if (keep_free > free_b || fresh > free_b - keep_free) {
                err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
                return false;
            }
        }
    }
    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {   // the pages mapped so far go back; the extents past `first` are this call's
        while (extents_.size() > first) {
            const Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            res.give(e.handle);
            extents_.pop_back();
        }
    };
    for (uint64_t i = 0; i < pages; ++i) {
        const unsigned long long h = res.take(&out_of_memory_);
        if (!h) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_handle(base_ + start + i * gran_, gran_, h)) {
            res.give(h);
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, h});
    }
    bool idle = false;
    if (!clear_extent(base_ + start, n, idle, (cudaStream_t) stream)) {
        if (!idle) unusable_ = true;   // work may still touch the pages: they stay mapped and recorded
        else undo();
        err = "cannot initialize the array's new backing";
        return false;
    }
    backed_ = start + n;
    return true;
}

uint64_t ElasticArray::reclaimable(uint64_t bytes) const {
    if (unusable_ || plain_ || !base_) return 0;
    uint64_t freed = 0;
    for (auto it = extents_.rbegin(); it != extents_.rend() && it->off >= bytes; ++it) freed += it->bytes;
    return freed;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_) return;
    const bool host_goes = host_mapped_ && bytes <= device_end_;
    if (!host_goes && (extents_.empty() || extents_.back().off < bytes)) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    if (host_goes) {
        if (!vmm::unmap_host(base_ + device_end_, reserved_ - device_end_)) {
            unusable_ = true;
            return;
        }
        host_mapped_ = false;
    }
    while (!extents_.empty() && extents_.back().off >= bytes) {
        const Extent& e = extents_.back();
        if (reservoir_ ? !vmm::unmap_only(base_ + e.off, e.bytes) : !vmm::unmap(base_ + e.off, e.bytes, e.handle)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        if (reservoir_) reservoir_->give(e.handle);
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
}

}  // namespace basalt::core
