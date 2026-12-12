// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/kv_reservoir.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <utility>

namespace basalt::core {

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (cudaGetDevice(&dev_) != cudaSuccess) { (void) cudaGetLastError(); dev_ = 0; }
    flat_ = !vmm::supported() || (gran_ = vmm::granularity()) == 0;
    if (flat_) gran_ = 2ull << 20;   // the same rounding as a typical VMM granularity
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        if (flat_) {
            void* p = nullptr;
            a.base = cudaMalloc(&p, (size_t) a.reserved) == cudaSuccess ? (uint8_t*) p : nullptr;
            if (a.base == nullptr) (void) cudaGetLastError();
        } else {
            a.base = vmm::reserve(a.reserved);
        }
        if (a.base == nullptr) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(a);
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    for (Array& a : arrays_) {
        if (flat_) {
            cudaFree(a.base);
            continue;
        }
        for (const Extent& x : a.extents) {
            if (!x.pooled.empty()) (void) unmap_pooled(a.base + x.off, x);
            else vmm::unmap(a.base + x.off, x.bytes, x.handle);
        }
        vmm::release_range(a.base, a.reserved);
    }
    arrays_.clear();
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    const int64_t want = cells > 0 ? cells + margin_ : 0;
    const int64_t pages = std::min<int64_t>(pages_, (want + page_cells_ - 1) / page_cells_);
    if (pages == 0) return 0;
    return std::min(a.reserved, ((uint64_t) pages * a.page_bytes + a.tail_bytes + gran_ - 1) / gran_ * gran_);
}

void KvArena::recount() {
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

uint64_t KvArena::mapped_bytes() const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += a.mapped();
    return b;
}

uint64_t KvArena::bytes_for(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) b += need(a, cells);
    return b;
}

uint64_t KvArena::grow_bytes(int64_t cells) const {
    if (flat_) return 0;   // already backed
    uint64_t b = 0;
    for (const Array& a : arrays_) b += std::max(need(a, cells), a.mapped()) - a.mapped();
    return b;
}

bool KvArena::map(int64_t cells, std::string& err) {
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            // a fixed KV pool (--kv-pool-tokens): the backing comes from the reservoir's preallocated handles, never
            // from the driver, so the process's VRAM does not move; short of handles is the same "no room" as no VRAM
            KvReservoir* const pool = flat_ ? nullptr : KvReservoir::active(dev_);
            std::vector<unsigned long long> pooled;
            if (pool != nullptr) {
                if (!map_pooled(*pool, a.base + at, end - at, pooled)) {
                    recount();
                    err = std::string(kKvNoVram) + " (fixed KV pool full: " + std::to_string(pool->taken_bytes() >> 20) +
                          " of " + std::to_string(pool->total_bytes() >> 20) + " MiB taken, " +
                          std::to_string((end - at) >> 20) + " MiB wanted)";
                    return false;
                }
            }
            const unsigned long long h = flat_ ? 1ull : pool != nullptr ? 0ull : vmm::map(a.base + at, end - at);
            if (pool == nullptr && h == 0) {
                (void) cudaGetLastError();
                recount();
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string((end - at) >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, end - at, h, std::move(pooled)});
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            if (cudaMemset(a.base + at, 0, (size_t) (end - at)) != cudaSuccess ||
                (have > 0 && basalt::core::device_copy(a.base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                recount();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    bool synced = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        while (!a.extents.empty() && a.extents.back().off >= want) {
            if (!synced) {
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    err = std::string("the device failed before the KV pools shrank: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                synced = true;
            }
            const Extent& x = a.extents.back();
            const bool ok = flat_ || (!x.pooled.empty() ? unmap_pooled(a.base + x.off, x)
                                                         : vmm::unmap(a.base + x.off, x.bytes, x.handle));
            if (!ok) {
                recount();
                err = "the driver refused to release a KV pool mapping";
                return false;
            }
            a.extents.pop_back();
        }
    }
    recount();
    return true;
}

bool KvArena::map_pooled(KvReservoir& r, uint8_t* va, uint64_t bytes, std::vector<unsigned long long>& handles) {
    const uint64_t g = r.granule();
    // the arena rounds every mapping to its own granularity, which is the device's (the reservoir's) one
    if (g == 0 || g != gran_ || bytes % g != 0) return false;
    const int64_t n = (int64_t) (bytes / g);
    if (!r.take(n, handles)) return false;
    for (int64_t i = 0; i < n; ++i) {
        if (!vmm::map_handle(va + (uint64_t) i * g, g, handles[(size_t) i])) {
            // undo the granules already mapped, then hand every taken handle back
            for (int64_t j = 0; j < i; ++j) (void) vmm::unmap_only(va + (uint64_t) j * g, g);
            r.give(handles);
            handles.clear();
            return false;
        }
    }
    return true;
}

bool KvArena::unmap_pooled(uint8_t* va, const Extent& x) {
    KvReservoir* const r = KvReservoir::active(dev_);
    const uint64_t g = x.bytes / (uint64_t) x.pooled.size();
    bool ok = true;
    for (size_t i = 0; i < x.pooled.size(); ++i) ok = vmm::unmap_only(va + (uint64_t) i * g, g) && ok;
    // the reservoir outlives every arena (the engine closes its sessions first); without it the handles are released
    if (r != nullptr) r->give(x.pooled);
    else
        for (const unsigned long long h : x.pooled) vmm::release(h);
    return ok;
}

uint64_t KvArena::unmap_bytes(int64_t cells) const {
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the same walk as `unmap`: from the back, while a mapping starts at or above the cut
        for (auto it = a.extents.rbegin(); it != a.extents.rend() && it->off >= want; ++it) b += it->bytes;
    }
    return b;
}

}  // namespace basalt::core
