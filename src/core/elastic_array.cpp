// src/core/elastic_array.cpp - see elastic_array.hpp.
#include "basalt/core/elastic_array.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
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
    // An unrecoverable mapping holds its reference forever: no recycling and no sole-owner write upgrade.
    std::shared_ptr<Page> stranded;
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
    size_t avail = 0;
    if (const cudaError_t e = gpu_mem_info_after_reserve(keep_free, &avail, nullptr); e != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot read the free device memory: " + cuda_error_text(e);
        return false;
    }
    if (fresh_bytes > avail) {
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
    const bool idle = cudaDeviceSynchronize() == cudaSuccess;
    bool unmapped = idle;
    for (Extent& e : extents_) {
        if (!e.page) continue;
        if (!idle || !vmm::unmap_only(base_ + e.off, e.bytes)) {
            e.page->stranded = e.page;
            unmapped = false;
        }
    }
    if (unmapped && !borrowed_) vmm::release_range(base_, reserved_);
}

std::shared_ptr<ElasticArray::Page> ElasticArray::alloc_page(KvReservoir* reservoir, uint64_t bytes, bool* oom) {
    if (oom) *oom = false;
    auto page = std::make_shared<Page>(0, reservoir, device_);
    page->handle = reservoir ? reservoir->take(oom) : vmm::create(bytes, oom);
    if (!page->handle) return nullptr;
    return page;
}

void ElasticArray::recompute_read_only_end() {
    uint64_t hi = 0;
    for (const Extent& e : extents_)
        if (e.read_only) hi = std::max(hi, e.off + e.bytes);
    read_only_end_ = hi;
}

bool ElasticArray::open(uint64_t bytes, std::string& err, uint32_t step_granules, bool shareable, bool host_vmm,
                        bool all_devices, const std::vector<int>* devices) {
    shareable_ = shareable && !host_vmm;
    if (bytes == 0) bytes = 1;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    const bool use_host = host_vmm && vmm::host_granularity() > 0;
    if (use_host || vmm::supported()) {
        constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
        const uint64_t g = use_host ? vmm::host_granularity() : vmm::granularity();
        if (g > 0 && bytes <= kMax - (g - 1)) {
            const uint64_t mult = step_granules > 0 ? (uint64_t) step_granules : 1;
            const uint64_t step = g <= kMax / mult ? g * mult : g;
            const uint64_t res = (bytes + g - 1) / g * g;
            if (uint8_t* va = vmm::reserve(res, g); va != nullptr) {   // on a granule, so a segment can be another array's
                device_ = dev;
                gran_ = g;
                step_ = step;
                reserved_ = res;
                base_ = va;
                host_vmm_ = use_host;
                host_all_devices_ = use_host && all_devices;
                has_host_devices_ = host_all_devices_ && devices != nullptr;
                host_devices_ = has_host_devices_ ? *devices : std::vector<int>{};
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
    reserved_ = bytes;
    base_ = base;
    borrowed_ = true;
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

bool ElasticArray::ensure(uint64_t bytes, uint64_t keep_free, std::string& err, void* stream, KvReservoir* reservoir,
                          uint64_t* freed_physical) {
    out_of_memory_ = false;
    if (freed_physical) *freed_physical = 0;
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
    // reservoir's one-granule pages or all its own mappings
    if (extents_.empty()) reservoir_ = !host_vmm_ && reservoir != nullptr && reservoir->active() && reservoir->granule() == gran_ ? reservoir : nullptr;
    return ensure_extents(n, keep_free, err, stream, reservoir_, freed_physical);
}

bool ElasticArray::ensure_extents(uint64_t n, uint64_t keep_free, std::string& err, void* stream, KvReservoir* res,
                                  uint64_t* freed_physical) {
    // Cap each non-shareable VMM extent so trim() can always reclaim unused tail VRAM even after a large single-shot grow.
    constexpr uint64_t kMaxExtentBytes = 8ull << 20;
    const uint64_t max_chunk = step_ >= kMaxExtentBytes ? step_ : ((kMaxExtentBytes + step_ - 1) / step_) * step_;
    const uint64_t chunk_cap = (res || shareable_) ? gran_ : max_chunk;
    const uint64_t pages = (n + chunk_cap - 1) / chunk_cap;
    const uint64_t free_pages = res ? res->free_pages() : 0;
    const uint64_t fresh = host_vmm_ ? 0 : (res ? (pages > free_pages ? (pages - free_pages) * gran_ : 0) : n);
    if (!check_keep_free(fresh, keep_free, err)) return false;

    const uint64_t start = backed_;
    const size_t first = extents_.size();
    if (first + pages > extents_.capacity()) extents_.reserve(std::max(first * 2, first + (size_t) pages));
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
    uint64_t done = 0;
    while (done < n) {
        const uint64_t chunk = std::min(n - done, chunk_cap);
        std::shared_ptr<Page> p;
        if (host_vmm_) {
            const unsigned long long h = host_all_devices_
                ? vmm::map_host(base_ + start + done, chunk, &out_of_memory_, true,
                                has_host_devices_ ? &host_devices_ : nullptr)
                : vmm::map_host(base_ + start + done, chunk, &out_of_memory_);
            if (!h) {
                undo();
                if (!unusable_) unusable_ = !out_of_memory_;
                if (unusable_) release_mappings(freed_physical);
                err = out_of_memory_ ? "out of host memory for the array" : "the array's new backing could not be mapped";
                return false;
            }
            p = std::make_shared<Page>(h, nullptr, device_);
        } else {
            p = alloc_page(res, chunk, &out_of_memory_);
            if (!p) {
                undo();
                err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing could not be created";
                return false;
            }
            if (!vmm::map_only(base_ + start + done, chunk, p->handle)) {
                p.reset();
                undo();
                unusable_ = true;   // a failed map may leave the range in an unknown state
                release_mappings(freed_physical);
                err = "the array's new backing could not be mapped";
                return false;
            }
        }
        extents_.push_back({start + done, chunk, std::move(p), false});
        done += chunk;
    }
    if (bool oom = false; !host_vmm_ && !vmm::set_access(base_ + start, n, false, &oom)) {
        undo();
        // the device lacks the memory: the new pages are gone again, as when `create` says so, and a later grow may fit
        out_of_memory_ = oom && !unusable_;
        if (!oom) unusable_ = true;
        if (unusable_) release_mappings(freed_physical);
        err = out_of_memory_ ? "out of device memory for the array" : "the array's new backing access could not be set";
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

uint64_t ElasticArray::reclaimable(uint64_t bytes) const {
    if (unusable_ || plain_ || !base_) return 0;
    uint64_t freed = 0;
    for (auto it = extents_.rbegin(); it != extents_.rend() && it->off >= bytes; ++it)
        if (!it->page || it->page.use_count() == 1) freed += it->bytes;
    return freed;
}

void ElasticArray::trim(uint64_t bytes, KvReservoir*, uint64_t* freed_physical) {
    if (freed_physical) *freed_physical = 0;
    if (unusable_ || plain_ || !base_ || extents_.empty() || extents_.back().off < bytes) return;
    const OnDevice on_device(device_);
    if (cudaDeviceSynchronize() != cudaSuccess) {   // a reader may still use what would go
        unusable_ = true;
        return;
    }
    uint64_t freed = 0;
    while (!extents_.empty() && extents_.back().off >= bytes) {
        Extent& e = extents_.back();
        if (!vmm::unmap_only(base_ + e.off, e.bytes)) {   // its record stays: the range is not reused
            unusable_ = true;
            break;
        }
        if (!e.page || e.page.use_count() == 1) freed += e.bytes;
        e.page.reset();
        extents_.pop_back();
    }
    if (freed_physical) *freed_physical = freed;
    backed_ = std::min(backed_, extents_.empty() ? 0 : extents_.back().off + extents_.back().bytes);
    if (extents_.empty()) reservoir_ = nullptr;
    recompute_read_only_end();
}

void ElasticArray::release_mappings(uint64_t* freed_physical) {
    if (freed_physical) *freed_physical = 0;
    if (plain_ || !base_) return;
    uint64_t freed = 0;
    if (!extents_.empty()) {
        const OnDevice on_device(device_);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            unusable_ = true;
            return;
        }
        std::vector<Extent> kept;
        for (Extent& e : extents_) {
            if (!e.page) continue;
            if (!vmm::unmap_only(base_ + e.off, e.bytes)) {
                unusable_ = true;
                kept.push_back(std::move(e));
                continue;
            }
            if (e.page.use_count() == 1) freed += e.bytes;
            e.page.reset();
        }
        extents_ = std::move(kept);
    }
    if (freed_physical) *freed_physical = freed;
    backed_ = 0;
    read_only_end_ = 0;
    if (extents_.empty()) reservoir_ = nullptr;
}

uint64_t ElasticArray::share_prefix_from(ElasticArray& src, uint64_t prefix_bytes, std::string& err,
                                         uint64_t* freed_physical, uint64_t* src_freed_physical, bool append_only) {
    err.clear();
    if (freed_physical) *freed_physical = 0;
    if (src_freed_physical) *src_freed_physical = 0;
    if (!shareable_ || !src.shareable_ || this == &src || plain_ || src.plain_ || unusable_ || src.unusable_ || !base_ || !src.base_ ||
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
    extents_.reserve(share_pages);
    const auto drain_modified = [&] {
        uint64_t freed = 0;
        for (Saved& s : modified) {
            if (!s.was_new && s.prev.page && s.prev.page.use_count() == 1) freed += s.prev.bytes;
            s.prev.page.reset();
        }
        modified.clear();
        return freed;
    };
    // Record ownership as soon as the map succeeds, even if setting access then fails. The destructor can retry
    // the unmap; a vacant entry has no mapping to release.
    const auto restore = [&](Extent& dst, Extent& prev) {
        dst.page.reset();
        if (!vmm::map_only(base_ + prev.off, gran_, prev.page->handle)) return false;
        dst = std::move(prev);
        return vmm::set_access(base_ + dst.off, gran_, dst.read_only);
    };
    const auto rollback = [&] {
        for (auto it = modified.rbegin(); it != modified.rend(); ++it) {
            Extent& dst = extents_[it->idx];
            if (!vmm::unmap_only(base_ + dst.off, gran_)) {
                // A failed tail must not be popped by an earlier entry's rollback. Keep all remaining mappings.
                unusable_ = true;
                break;
            }
            if (it->was_new) extents_.pop_back();
            else if (!restore(dst, it->prev)) unusable_ = true;
        }
        if (extents_.empty()) reservoir_ = prev_reservoir;
        recompute_read_only_end();
    };
    const auto fail_dst = [&](const char* msg, Extent* extra_prev = nullptr) {
        unusable_ = true;
        uint64_t rel = 0;
        release_mappings(&rel);
        if (extra_prev && extra_prev->page) {
            if (extra_prev->page.use_count() == 1) rel += extra_prev->bytes;
            extra_prev->page.reset();
        }
        rel += drain_modified();
        if (freed_physical) *freed_physical = rel;
        err = msg;
        return uint64_t{0};
    };
    // Stage only missing pages while a live destination can still refuse its tail allocation.
    const size_t first = append_only ? std::min(extents_.size(), share_pages) : 0;
    if (first == share_pages) return share_bytes;
    const uint64_t start = first * gran_;
    bool dst_need_ro = false;
    for (size_t i = first; i < share_pages; ++i) {
        const uint64_t off = (uint64_t) i * gran_;
        const Extent& se = src.extents_[i];
        if (i < extents_.size()) {
            Extent& de = extents_[i];
            if (de.page == se.page) {
                if (!de.read_only) dst_need_ro = true;
                continue;
            }
            if (!vmm::unmap_only(base_ + off, gran_))
                return fail_dst("cannot unmap destination page for prefix sharing");
            Extent prev = std::move(de);
            if (!vmm::map_only(base_ + off, gran_, se.page->handle))
                return fail_dst("cannot map shared prefix page", &prev);
            de = {off, gran_, se.page, true};
            modified.push_back({i, std::move(prev), false});
            dst_need_ro = true;
        } else {
            if (!vmm::map_only(base_ + off, gran_, se.page->handle))
                return fail_dst("cannot map shared prefix page");
            extents_.push_back({off, gran_, se.page, true});
            modified.push_back({i, {}, true});
            dst_need_ro = true;
        }
    }
    if (dst_need_ro && !vmm::set_access(base_ + start, share_bytes - start, true))
        return fail_dst("cannot mark shared destination pages read-only");
    bool src_need_ro = false;
    for (size_t i = first; i < share_pages; ++i)
        if (!src.extents_[i].read_only) { src_need_ro = true; break; }
    if (src_need_ro) {
        if (!vmm::set_access(src.base_ + start, share_bytes - start, true)) {
            rollback();
            uint64_t dst_rel = 0, src_rel = 0;
            if (unusable_) release_mappings(&dst_rel);
            dst_rel += drain_modified();
            src.unusable_ = true;
            src.release_mappings(&src_rel);
            if (freed_physical) *freed_physical = dst_rel;
            if (src_freed_physical) *src_freed_physical = src_rel;
            err = "cannot mark source prefix pages read-only";
            return 0;
        }
        for (size_t i = first; i < share_pages; ++i) src.extents_[i].read_only = true;
        src.read_only_end_ = std::max(src.read_only_end_, share_bytes);
    }
    for (size_t i = first; i < share_pages; ++i) extents_[i].read_only = true;
    backed_ = std::max(backed_, share_bytes);
    recompute_read_only_end();
    const uint64_t replaced_freed = drain_modified();
    if (freed_physical) *freed_physical = replaced_freed;
    return share_bytes;
}

bool ElasticArray::privatize_from(uint64_t offset, uint64_t keep_free, std::string& err, void* stream,
                                  KvReservoir* reservoir, uint64_t* allocated_physical, uint64_t* freed_physical, uint64_t end) {
    out_of_memory_ = false;
    uint64_t alloc_b = 0, freed_b = 0;
    struct AccountOut {
        uint64_t* ap;
        uint64_t* fp;
        uint64_t& a;
        uint64_t& f;
        ~AccountOut() {
            if (ap) *ap = a;
            if (fp) *fp = f;
        }
    } account_out{allocated_physical, freed_physical, alloc_b, freed_b};
    if (unusable_) {
        err = "the array's backing is uncertain";
        return false;
    }
    if (plain_ || offset >= read_only_end_) return true;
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
        if (e.off < end && e.off + e.bytes > offset && e.read_only && e.page && e.page.use_count() > 1) ++need_pages;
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
    std::vector<size_t> flip_idx;
    const auto fail_release = [&](const char* msg) {
        unusable_ = true;
        uint64_t rel = 0;
        release_mappings(&rel);
        freed_b += rel;
        err = msg;
        return false;
    };
    const auto flush_flips = [&] {
        if (flip_bytes == 0) return true;
        if (!vmm::set_access(base_ + flip_off, flip_bytes, false))
            return fail_release("cannot restore write access on unshared prefix page");
        for (const size_t idx : flip_idx) extents_[idx].read_only = false;
        flip_idx.clear();
        flip_bytes = 0;
        return true;
    };
    for (size_t ei = 0; ei < extents_.size(); ++ei) {
        Extent& e = extents_[ei];
        if (e.off >= end || e.off + e.bytes <= offset || !e.read_only) {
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
            flip_idx.push_back(ei);
            continue;
        }
        if (!flush_flips()) return false;
        std::shared_ptr<Page> np = alloc_page(res, gran_, &out_of_memory_);
        if (!np) {
            err = out_of_memory_ ? "out of device memory for copy-on-write page" : "cannot create copy-on-write page";
            return false;
        }
        if (!tmp_va && (tmp_va = vmm::reserve(gran_)) == nullptr) {
            err = "cannot reserve scratch virtual range for copy-on-write page";
            return false;
        }
        if (!vmm::map_only(tmp_va, gran_, np->handle)) {
            err = "cannot map copy-on-write page into scratch range";
            return false;
        }
        // Copy the whole granule, including live cells before an unaligned rewind.
        bool oom = false;
        const bool writable = vmm::set_access(tmp_va, gran_, false, &oom);
        const bool copied = writable && cudaMemcpyAsync(tmp_va, base_ + e.off, (size_t) gran_, cudaMemcpyDeviceToDevice,
                                                        (cudaStream_t) stream) == cudaSuccess;
        if ((writable && cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) || !vmm::unmap_only(tmp_va, gran_)) {
            np->stranded = np;
            alloc_b += gran_;
            tmp_va = nullptr;   // the scratch reservation may still be mapped
            return fail_release("cannot retire copy-on-write scratch page");
        }
        if (!copied) {
            out_of_memory_ = oom;   // the shared page is still mapped: a later try may fit
            err = oom ? "out of device memory for copy-on-write page" : "cannot initialize copy-on-write page";
            return false;
        }
        if (!vmm::unmap_only(base_ + e.off, gran_))
            return fail_release("cannot unmap shared prefix page");
        e.page.reset();
        if (!vmm::map_only(base_ + e.off, gran_, np->handle))
            return fail_release("cannot remap copy-on-write page");
        e.page = std::move(np);
        alloc_b += gran_;
        if (!vmm::set_access(base_ + e.off, gran_, false))
            return fail_release("cannot set copy-on-write page access");
        e.read_only = false;
    }
    if (!flush_flips()) return false;
    recompute_read_only_end();
    return true;
}

uint64_t ElasticArray::privatize_bytes(uint64_t offset, uint64_t end) const {
    if (plain_ || offset >= read_only_end_) return 0;
    uint64_t b = 0;
    for (const Extent& e : extents_)
        if (e.off < end && e.off + e.bytes > offset && e.read_only && e.page && e.page.use_count() > 1) b += e.bytes;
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
    for (const Extent& e : extents_) {
        if (!e.page) continue;
        // A page with use_count() == 1 belongs solely to this extent and cannot appear in any other ElasticArray.
        if (e.page.use_count() == 1 || seen.insert(e.page->handle).second) b += e.bytes;
    }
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
