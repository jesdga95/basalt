// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>

namespace basalt::core {

struct ElasticArray::Page {
    unsigned long long handle = 0;
    KvReservoir* reservoir = nullptr;
    int device = -1;
    Page(unsigned long long h, KvReservoir* r, int d) : handle(h), reservoir(r), device(d) {}
    ~Page() {
        if (!handle) return;
        const OnDevice on_device(device);
        if (reservoir) reservoir->give(handle);
        else (void) vmm::release(handle);
    }
    Page(const Page&) = delete;
    Page& operator=(const Page&) = delete;
};

namespace {
// The new bytes are zero before any other stream can read them.
bool clear_extent(void* data, uint64_t bytes, bool& idle, cudaStream_t stream = nullptr) {
    const cudaError_t clear = cudaMemsetAsync(data, 0, bytes, stream);
    idle = cudaStreamSynchronize(stream) == cudaSuccess;
    return clear == cudaSuccess && idle;
}

bool check_keep_free(uint64_t fresh_bytes, uint64_t keep_free, std::string& err) {
    if (keep_free == 0 || fresh_bytes == 0) return true;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!device_memory(-1, free_b, total_b, why)) {
        err = "cannot read the free device memory: " + why;
        return false;
    }
    if (keep_free > free_b || fresh_bytes > free_b - keep_free) {
        err = "the VRAM reserve of " + std::to_string(keep_free >> 20) + " MiB stays free";
        return false;
    }
    return true;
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
    for (Extent& e : extents_) {
        if (vmm::unmap_only(base_ + e.off, e.bytes)) e.page.reset();
    }
    extents_.clear();
    vmm::release_range(base_, reserved_);
}

std::shared_ptr<ElasticArray::Page> ElasticArray::alloc_page(KvReservoir* reservoir, bool* oom) {
    if (oom) *oom = false;
    const unsigned long long h = reservoir ? reservoir->take(oom) : vmm::create(gran_, oom);
    if (!h) return nullptr;
    return std::make_shared<Page>(h, reservoir, device_);
}

void ElasticArray::recompute_read_only_end() {
    uint64_t hi = 0;
    for (const Extent& e : extents_)
        if (e.read_only) hi = std::max(hi, e.off + e.bytes);
    read_only_end_ = hi;
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules) {
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    if (vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res); va != nullptr) {
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                return true;
            }
        }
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
    reserved_ = backed_ = bytes;
    plain_ = true;
    return true;
}

uint64_t ElasticArray::span(uint64_t bytes) const {
    if (!base_ || plain_ || gran_ == 0 || step_ == 0 || bytes == 0 || bytes > reserved_) return 0;
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    const uint64_t rounded = bytes <= kMax - (step_ - 1) ? (bytes + step_ - 1) / step_ * step_ : reserved_;
    return std::min(reserved_, rounded);
}

uint64_t ElasticArray::growth(uint64_t bytes) const {
    if (bytes <= backed_) return 0;
    const uint64_t target = span(bytes);
    return target > backed_ ? target - backed_ : 0;
}

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir) {
    out_of_memory_ = false;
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
    if (n == 0) return true;
    const OnDevice on_device(device_);
    // the first extent decides where the array's pages come from until it holds none again: its extents are all the
    // reservoir's one-granule pages or all its own one-granule mappings
    if (extents_.empty()) reservoir_ = reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    return ensure_granules(n, keep_free, err, stream, reservoir_);
}

bool ElasticArray::ensure_granules(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir* res) {
    const uint64_t pages = n / gran_;
    const uint64_t free_pages = res ? res->free_pages() : 0;
    const uint64_t fresh = pages > free_pages ? (pages - free_pages) * gran_ : 0;
    if (!check_keep_free(fresh, keep_free, err)) return false;

    const uint64_t start = backed_;
    const size_t first = extents_.size();
    const auto undo = [&] {
        while (extents_.size() > first) {
            Extent& e = extents_.back();
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // still mapped: its record stays and its page is not given back
                unusable_ = true;
                return;
            }
            e.page.reset();
            extents_.pop_back();
        }
        if (extents_.empty()) reservoir_ = nullptr;
    };
    for (uint64_t i = 0; i < pages; ++i) {
        std::shared_ptr<Page> p = alloc_page(res, &out_of_memory_);
        if (!p) {
            undo();
            err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
            return false;
        }
        if (!vmm::map_only(base_ + start + i * gran_, gran_, p->handle)) {
            p.reset();
            undo();
            unusable_ = true;   // a failed map may leave the range in an unknown state
            err = "the array's new backing could not be mapped";
            return false;
        }
        extents_.push_back({start + i * gran_, gran_, std::move(p), false});
    }
    if (!vmm::set_access(base_ + start, n, false)) {
        undo();
        unusable_ = true;
        err = "the array's new backing access could not be set";
        return false;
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

void ElasticArray::trim(uint64_t bytes, KvReservoir*) {
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    while (!extents_.empty() && extents_.back().off >= bytes) {
        Extent& e = extents_.back();
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        e.page.reset();
        extents_.pop_back();
    }
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
    if (extents_.empty()) reservoir_ = nullptr;
    recompute_read_only_end();
}

uint64_t ElasticArray::share_prefix_from(ElasticArray& src, uint64_t prefix_bytes, std::string& err) {
    err.clear();
    if (this == &src || plain_ || src.plain_ || unusable_ || src.unusable_ || !base_ || !src.base_ ||
        gran_ == 0 || gran_ != src.gran_ || device_ != src.device_)
        return 0;
    const uint64_t limit = std::min(prefix_bytes, std::min(src.backed_, reserved_));
    const uint64_t share_bytes = limit / gran_ * gran_;
    if (share_bytes == 0) return 0;
    const size_t share_pages = (size_t) (share_bytes / gran_);
    if (src.extents_.size() < share_pages) return 0;
    for (size_t i = 0; i < share_pages; ++i) {
        const Extent& se = src.extents_[i];
        if (!se.page || se.off != (uint64_t) i * gran_ || se.bytes != gran_) return 0;
    }
    const OnDevice on_device(device_);
    // Map the destination first (retaining replaced extents until everything succeeds) and flip the source to read-only
    // last, so a partial failure rolls the destination back cleanly without leaving the source stuck read-only.
    KvReservoir* const prev_reservoir = reservoir_;
    if (extents_.empty() && src.reservoir_ != nullptr) reservoir_ = src.reservoir_;
    struct Saved {
        size_t idx = 0;
        Extent prev;
        bool was_new = false;
    };
    std::vector<Saved> modified;
    modified.reserve(share_pages);
    const auto rollback = [&] {
        bool ok = true;
        for (size_t k = modified.size(); k > 0; --k) {
            Saved& m = modified[k - 1];
            const uint64_t off = (uint64_t) m.idx * gran_;
            if (!vmm::unmap_only(base_ + off, gran_)) {
                ok = false;
                continue;
            }
            if (m.was_new) {
                extents_.pop_back();
            } else {
                if (!m.prev.page || !vmm::map_handle(base_ + off, gran_, m.prev.page->handle, m.prev.read_only)) {
                    ok = false;
                    extents_[m.idx].page.reset();
                } else {
                    extents_[m.idx] = std::move(m.prev);
                }
            }
        }
        if (!ok) unusable_ = true;
        if (extents_.empty()) reservoir_ = prev_reservoir;
        recompute_read_only_end();
    };
    bool dst_need_ro = false;
    for (size_t i = 0; i < share_pages; ++i) {
        const uint64_t off = (uint64_t) i * gran_;
        const Extent& se = src.extents_[i];
        if (i < extents_.size()) {
            Extent& de = extents_[i];
            if (de.page == se.page) {
                if (!de.read_only) dst_need_ro = true;
                continue;
            }
            Extent prev = std::move(de);
            if (!vmm::unmap_only(base_ + off, gran_)) {
                de = std::move(prev);
                rollback();
                unusable_ = true;
                err = "cannot unmap destination page for prefix sharing";
                return 0;
            }
            if (!vmm::map_only(base_ + off, gran_, se.page->handle)) {
                if (!prev.page || !vmm::map_handle(base_ + off, gran_, prev.page->handle, prev.read_only)) unusable_ = true;
                else de = std::move(prev);
                rollback();
                err = "cannot map shared prefix page";
                return 0;
            }
            de = {off, gran_, se.page, true};
            modified.push_back({i, std::move(prev), false});
            dst_need_ro = true;
        } else {
            if (!vmm::map_only(base_ + off, gran_, se.page->handle)) {
                rollback();
                err = "cannot map shared prefix page";
                return 0;
            }
            extents_.push_back({off, gran_, se.page, true});
            modified.push_back({i, {}, true});
            dst_need_ro = true;
        }
    }
    if (dst_need_ro && !vmm::set_access(base_, share_bytes, true)) {
        rollback();
        err = "cannot mark shared destination pages read-only";
        return 0;
    }
    bool src_need_ro = false;
    for (size_t i = 0; i < share_pages; ++i)
        if (!src.extents_[i].read_only) { src_need_ro = true; break; }
    if (src_need_ro) {
        if (!vmm::set_access(src.base_, share_bytes, true)) {
            rollback();
            err = "cannot mark source prefix pages read-only";
            return 0;
        }
        for (size_t i = 0; i < share_pages; ++i) src.extents_[i].read_only = true;
        src.read_only_end_ = std::max(src.read_only_end_, share_bytes);
    }
    for (size_t i = 0; i < share_pages; ++i) extents_[i].read_only = true;
    backed_ = std::max(backed_, share_bytes);
    recompute_read_only_end();
    return share_bytes;
}

bool ElasticArray::privatize_from(uint64_t offset, uint64_t keep_free, std::string& err, void* stream,
                                  KvReservoir* reservoir) {
    out_of_memory_ = false;
    if (plain_ || offset >= read_only_end_) return true;
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        unusable_ = true;
        err = "cannot synchronize device before privatizing shared prefix pages";
        return false;
    }
    KvReservoir* res = reservoir_ ? reservoir_
                                  : (reservoir && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr);
    uint64_t need_pages = 0;
    for (const Extent& e : extents_)
        if (e.off + e.bytes > offset && e.read_only && e.page && e.page.use_count() > 1) ++need_pages;
    if (need_pages > 0) {
        const uint64_t free_pages = res ? res->free_pages() : 0;
        const uint64_t fresh = need_pages > free_pages ? (need_pages - free_pages) * gran_ : 0;
        if (!check_keep_free(fresh, keep_free, err)) return false;
    }
    uint8_t* tmp_va = nullptr;
    struct TmpGuard {
        uint8_t*& va;
        uint64_t bytes;
        ~TmpGuard() {
            if (va) vmm::release_range(va, bytes);
        }
    } tmp_guard{tmp_va, gran_};
    uint64_t flip_off = 0, flip_bytes = 0;
    const auto flush_flips = [&] {
        if (flip_bytes == 0) return true;
        if (!vmm::set_access(base_ + flip_off, flip_bytes, false)) {
            unusable_ = true;
            err = "cannot restore write access on unshared prefix page";
            return false;
        }
        flip_bytes = 0;
        return true;
    };
    for (Extent& e : extents_) {
        if (e.off + e.bytes <= offset || !e.read_only) {
            if (!flush_flips()) return false;
            continue;
        }
        if (e.page && e.page.use_count() == 1) {
            if (flip_bytes == 0) flip_off = e.off;
            else if (flip_off + flip_bytes != e.off) {
                if (!flush_flips()) return false;
                flip_off = e.off;
            }
            flip_bytes += e.bytes;
            e.read_only = false;
            continue;
        }
        if (!flush_flips()) return false;
        std::shared_ptr<Page> np = alloc_page(res, &out_of_memory_);
        if (!np) {
            err = out_of_memory_ ? "out of device memory for copy-on-write page" : "cannot create copy-on-write page";
            return false;
        }
        if (!tmp_va && (tmp_va = vmm::reserve(gran_)) == nullptr) {
            err = "cannot reserve scratch virtual range for copy-on-write page";
            return false;
        }
        if (!vmm::map_handle(tmp_va, gran_, np->handle, false)) {
            err = "cannot map copy-on-write page into scratch range";
            return false;
        }
        // Copy the entire granule so live cells in a boundary-straddling page (e.g. pos % page_cells != 0) stay intact.
        const cudaError_t ce =
            cudaMemcpyAsync(tmp_va, base_ + e.off, (size_t) gran_, cudaMemcpyDeviceToDevice, (cudaStream_t) stream);
        const cudaError_t se = cudaStreamSynchronize((cudaStream_t) stream);
        const bool unmapped_tmp = vmm::unmap_only(tmp_va, gran_);
        if (ce != cudaSuccess || se != cudaSuccess || !unmapped_tmp) {
            err = "cannot initialize copy-on-write page";
            return false;
        }
        if (!vmm::unmap_only(base_ + e.off, gran_) || !vmm::map_handle(base_ + e.off, gran_, np->handle, false)) {
            unusable_ = true;
            err = "cannot remap copy-on-write page";
            return false;
        }
        e.page = std::move(np);
        e.read_only = false;
    }
    if (!flush_flips()) return false;
    recompute_read_only_end();
    return true;
}

uint64_t ElasticArray::privatize_bytes(uint64_t offset) const {
    if (plain_ || offset >= read_only_end_) return 0;
    uint64_t b = 0;
    for (const Extent& e : extents_)
        if (e.off + e.bytes > offset && e.read_only && e.page && e.page.use_count() > 1) b += e.bytes;
    return b;
}

uint64_t ElasticArray::shared_bytes() const {
    uint64_t b = 0;
    for (const Extent& e : extents_)
        if (e.page && e.page.use_count() > 1) b += e.bytes;
    return b;
}

uint64_t ElasticArray::unique_bytes(std::unordered_set<unsigned long long>& seen) const {
    if (plain_) return backed_;
    uint64_t b = 0;
    for (const Extent& e : extents_)
        if (e.page && seen.insert(e.page->handle).second) b += e.bytes;
    return b;
}

uint64_t ElasticArray::shared_prefix_with(const ElasticArray& other, uint64_t max_bytes) const {
    if (plain_ || other.plain_ || gran_ == 0 || gran_ != other.gran_ || device_ != other.device_) return 0;
    const size_t n = std::min<size_t>((size_t) (max_bytes / gran_), std::min(extents_.size(), other.extents_.size()));
    size_t i = 0;
    for (; i < n; ++i) {
        const Extent& a = extents_[i];
        const Extent& b = other.extents_[i];
        if (!a.page || a.page != b.page || a.off != (uint64_t) i * gran_ || b.off != a.off) break;
    }
    return (uint64_t) i * gran_;
}

}  // namespace basalt::core
