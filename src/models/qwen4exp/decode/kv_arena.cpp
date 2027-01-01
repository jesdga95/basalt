// src/models/qwen4exp/decode/kv_arena.cpp - the elastic KV pools.  Read the header first.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"   // only what the layout rounds to: the ranges are core::ElasticArray

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <utility>

namespace basalt::core {

namespace {
// the cards' reservoirs by device (set while a start makes its sessions, on its one thread)
std::vector<KvReservoir*>& card_reservoirs() {
    static std::vector<KvReservoir*> by_device;
    return by_device;
}

// the current card's stream for zeroing new pages (made at the first map, while nothing runs; kept for the process)
cudaStream_t zero_stream() {
    constexpr int kCards = 16;
    static std::mutex mu;
    static cudaStream_t streams[kCards] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kCards) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const std::lock_guard<std::mutex> lk(mu);
    if (streams[dev] == nullptr && cudaStreamCreateWithFlags(&streams[dev], cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        streams[dev] = nullptr;
    }
    return streams[dev];
}
}  // namespace

void KvArena::set_card_reservoir(int device, KvReservoir* reservoir) {
    if (device < 0) return;
    std::vector<KvReservoir*>& r = card_reservoirs();
    if ((size_t) device >= r.size()) r.resize((size_t) device + 1, nullptr);
    r[(size_t) device] = reservoir;
}

namespace {
// the current device's reservoir, as set_card_reservoir left it (null: none)
KvReservoir* current_card_reservoir() {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = -1;
    }
    return dev >= 0 && (size_t) dev < card_reservoirs().size() ? card_reservoirs()[(size_t) dev] : nullptr;
}
}  // namespace

KvArena::~KvArena() { close(); }

bool KvArena::open(const std::vector<uint64_t>& page_bytes, int64_t pages, int64_t page_cells, std::string& err,
                   const std::vector<uint64_t>& tail_bytes) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (host_ && (gran_ = vmm::host_granularity()) == 0) {
        err = "this driver has no virtual memory management for pinned RAM";
        return false;
    }
    flat_ = !host_ && (!vmm::supported() || vmm::granularity() == 0);
    if (!host_) gran_ = map_granularity();
    // a card's reservoir holds VRAM pages: an arena in RAM never takes them
    reservoir_ = host_ ? nullptr : current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        const uint64_t pb = page_bytes[i];
        Array a;
        a.page_bytes = pb;
        a.tail_bytes = i < tail_bytes.size() ? tail_bytes[i] : 0;
        a.reserved = (pb * (uint64_t) pages + a.tail_bytes + gran_ - 1) / gran_ * gran_;
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        // a range the driver would not reserve is not allocated whole instead: the arena is elastic or it is not
        if (!a.range->open(a.reserved, why, 1, /*shareable=*/!host_, host_) || a.range->plain() != flat_ ||
            a.range->host_vmm() != host_) {
            err = flat_ ? std::string(kKvNoVram) + " (no virtual memory management: a KV pool is allocated whole, " +
                              std::to_string(a.reserved >> 20) + " MiB)"
                        : "KvArena: cannot reserve the address range of a KV pool";
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

bool KvArena::open_at(const std::vector<uint8_t*>& bases, const std::vector<uint64_t>& page_bytes, int64_t pages,
                      int64_t page_cells, std::string& err) {
    close();
    if (pages <= 0 || page_cells <= 0 || page_bytes.empty() || bases.size() != page_bytes.size() ||
        std::find(page_bytes.begin(), page_bytes.end(), 0ull) != page_bytes.end()) {
        err = "KvArena: empty layout";
        return false;
    }
    if (host_) {
        err = "KvArena: an arena in RAM does not borrow a range";
        return false;
    }
    flat_ = false;
    gran_ = vmm::supported() ? vmm::granularity() : 0;
    if (gran_ == 0) { err = "KvArena: a borrowed range needs virtual memory management"; return false; }
    reservoir_ = current_card_reservoir();
    pages_ = pages;
    page_cells_ = page_cells;
    for (size_t i = 0; i < page_bytes.size(); ++i) {
        Array a;
        a.page_bytes = page_bytes[i];
        a.reserved = (page_bytes[i] * (uint64_t) pages + gran_ - 1) / gran_ * gran_;
        if (bases[i] == nullptr || (uint64_t) (uintptr_t) bases[i] % gran_ != 0) {
            err = "KvArena: a borrowed range does not start on a granule";
            close();
            return false;
        }
        a.range = std::make_unique<ElasticArray>();
        std::string why;
        if (!a.range->open_at(bases[i], a.reserved, why, 1)) {
            err = "KvArena: " + why;
            close();
            return false;
        }
        arrays_.push_back(std::move(a));
    }
    return true;
}

void KvArena::set_contents(size_t i, std::vector<uint8_t> bytes) {
    if (i < arrays_.size()) arrays_[i].contents = std::move(bytes);
}

void KvArena::close() {
    if (!arrays_.empty()) cudaDeviceSynchronize();
    arrays_.clear();   // each range gives its backing back (to the reservoir, the pages it took from it)
    cells_ = 0;
    pages_ = 0;
}

uint64_t KvArena::map_granularity() {
    const uint64_t g = vmm::supported() ? vmm::granularity() : 0;
    return g != 0 ? g : 2ull << 20;   // a flat arena: the same rounding as a typical VMM granularity
}

uint64_t KvArena::array_bytes(uint64_t page_bytes, uint64_t tail_bytes, int64_t pages, int64_t page_cells, int64_t margin_cells,
                              uint64_t gran, int64_t cells) {
    const auto whole = [gran](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const int64_t want = cells > 0 ? cells + margin_cells : 0;
    const int64_t n = std::min<int64_t>(pages, (want + page_cells - 1) / page_cells);
    if (n == 0) return 0;
    return std::min(whole(page_bytes * (uint64_t) pages + tail_bytes), whole((uint64_t) n * page_bytes + tail_bytes));
}

uint64_t KvArena::need(const Array& a, int64_t cells) const {
    return array_bytes(a.page_bytes, a.tail_bytes, pages_, page_cells_, margin_, gran_, cells);
}

bool KvArena::usable() const {
    for (const Array& a : arrays_)
        if (a.range && !a.range->usable()) return false;
    return true;
}

bool KvArena::has_shareable() const {
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0) return false;
    for (const Array& a : arrays_)
        if (a.contents.empty() && a.range && a.page_bytes > 0) return true;
    return false;
}

void KvArena::recount() {
    if (!usable()) {
        cells_ = 0;
        return;
    }
    int64_t pages = pages_;
    for (const Array& a : arrays_)
        pages = std::min<int64_t>(pages, (int64_t) ((a.mapped() > a.tail_bytes ? a.mapped() - a.tail_bytes : 0) / a.page_bytes));
    cells_ = ring_ && pages >= pages_ ? INT64_MAX / 4 : std::max<int64_t>(pages * page_cells_ - margin_, 0);
}

void KvArena::release_all_mappings() {
    if (!flat_) {
        for (Array& a : arrays_) {
            if (a.range) a.range->release_mappings();
            a.extents.clear();
        }
    }
    recount();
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
    if (!usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return false;
    }
    std::vector<uint64_t> prev_backed;
    if (!flat_) {
        prev_backed.reserve(arrays_.size());
        for (const Array& a : arrays_) prev_backed.push_back(a.mapped());
    }
    const auto rollback = [&] {
        if (!usable()) {
            release_all_mappings();
            return;
        }
        if (!flat_) {
            for (size_t i = 0; i < arrays_.size(); ++i) {
                Array& a = arrays_[i];
                if (a.range && a.range->backed() > prev_backed[i]) {
                    a.range->trim(prev_backed[i], reservoir_);
                    const uint64_t left = a.range->backed();
                    while (!a.extents.empty() && a.extents.back().off >= left) a.extents.pop_back();
                    if (!a.extents.empty() && a.extents.back().off + a.extents.back().bytes > left)
                        a.extents.back().bytes = left - a.extents.back().off;
                }
            }
        }
        if (!usable()) release_all_mappings();
        else recount();
    };
    // new pages are zeroed on a stream of their own and only that is waited for: a wait for the whole device (or the legacy
    // stream) would wait for the queued layers of a prompt read beside the windows too
    const cudaStream_t zs = zero_stream();
    bool any = false;
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        for (uint64_t at = a.mapped(); at < want; at = a.mapped()) {
            // this mapping ends at the first grid line past `at`; lines finer than a page are a page apart
            uint64_t end = want;
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
            uint8_t* const base = a.range->data();
            // the range backs [at, end) and zeroes it (a flat range is backed already: it is zeroed here)
            std::string why;
            if (!flat_ && !a.range->ensure(end, 0, why, zs, reservoir_)) {
                const bool oom = a.range->out_of_memory();
                (void) cudaGetLastError();
                rollback();
                if (host_ && oom && a.range->usable()) {   // nothing was mapped: the request can wait for room
                    err = std::string(kKvNoRam) + " (" + std::to_string((end - at) >> 20) + " MiB wanted)";
                    return false;
                }
                if (!oom) {
                    err = "backing new KV pages failed: " + why;
                    return false;
                }
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free, " +
                      std::to_string((end - at) >> 20) + " MiB wanted)";
                return false;
            }
            a.extents.push_back({at, end - at});
            if (host_) continue;   // no contents to load: an arena in RAM holds K/V alone
            const uint64_t have = at < a.contents.size() ? std::min<uint64_t>(end - at, a.contents.size() - at) : 0;
            const cudaError_t z = !flat_ ? cudaSuccess
                                : zs != nullptr ? cudaMemsetAsync(base + at, 0, (size_t) (end - at), zs)
                                                : cudaMemset(base + at, 0, (size_t) (end - at));
            if (z != cudaSuccess || (flat_ && have > 0 && zs != nullptr && cudaStreamSynchronize(zs) != cudaSuccess) ||
                (have > 0 && basalt::core::device_copy(base + at, a.contents.data() + at, (size_t) have, cudaMemcpyHostToDevice) != cudaSuccess)) {
                const cudaError_t ce = cudaGetLastError();
                rollback();
                err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(ce);
                return false;
            }
            any = true;
        }
    }
    recount();
    // the zeroing is ordered before work on any stream that follows
    if (any && (zs != nullptr ? cudaStreamSynchronize(zs) : cudaDeviceSynchronize()) != cudaSuccess) {
        const cudaError_t ce = cudaGetLastError();
        rollback();
        err = std::string("zeroing new KV pages failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool KvArena::unmap(int64_t cells, std::string& err) {
    if (!usable()) {
        if (cells <= 0) release_all_mappings();
        else recount();
        err = "the KV arena's backing is uncertain";
        return false;
    }
    for (Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        // the cut: the start of the first mapping at or above `want`
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep == a.extents.size()) continue;
        const uint64_t cut = a.extents[keep].off;
        if (!flat_) {
            a.range->trim(cut, reservoir_);   // waits for the device first
            if (const uint64_t left = a.range->backed(); left > cut) {
                // the device failed or the driver kept a mapping: the mappings still backed stay counted, the last one cut
                // to what is left of it
                while (!a.extents.empty() && a.extents.back().off >= left) a.extents.pop_back();
                if (!a.extents.empty()) a.extents.back().bytes = left - a.extents.back().off;
                recount();
                err = "the KV pools did not shrink: the device failed, or the driver refused to release a mapping";
                return false;
            }
        }
        a.extents.resize(keep);
    }
    recount();
    return true;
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

uint64_t KvArena::reclaimable_bytes(int64_t cells) const {
    if (flat_) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        const uint64_t want = need(a, cells);
        size_t keep = a.extents.size();
        while (keep > 0 && a.extents[keep - 1].off >= want) --keep;
        if (keep < a.extents.size()) b += a.range->reclaimable(a.extents[keep].off);
    }
    return b;
}

uint64_t KvArena::share_prefix_from(KvArena& src, int64_t prefix_cells, std::string& err) {
    err.clear();
    if (!usable() || !src.usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return 0;
    }
    if (this == &src || flat_ || src.flat_ || ring_ || src.ring_ || arrays_.size() != src.arrays_.size() ||
        page_cells_ <= 0 || page_cells_ != src.page_cells_ || gran_ == 0 || gran_ != src.gran_ || prefix_cells <= 0)
        return 0;
    const int64_t immutable_pages = std::min<int64_t>(pages_, prefix_cells / page_cells_);
    uint64_t total_shared = 0;
    for (size_t i = 0; i < arrays_.size(); ++i) {
        Array& a = arrays_[i];
        Array& sa = src.arrays_[i];
        if (!a.contents.empty() || !sa.contents.empty() || a.page_bytes != sa.page_bytes ||
            a.tail_bytes != sa.tail_bytes || a.page_bytes == 0)
            continue;
        const uint64_t immutable_bytes = (uint64_t) immutable_pages * a.page_bytes;
        std::string why;
        const uint64_t shared = immutable_bytes > 0 ? a.range->share_prefix_from(*sa.range, immutable_bytes, why) : 0;
        if (!why.empty()) {
            if (!src.usable()) src.release_all_mappings();
            release_all_mappings();
            err = "sharing KV prefix pages failed: " + why;
            return 0;
        }
        // Any pre-existing read-only extents past `shared` in `this` belong to a replaced conversation: unmap them
        // instead of privatizing stale bytes so tail backing goes through normal room accounting.
        bool trimmed = false;
        if (a.range->read_only_end() > shared) {
            a.range->trim(shared, reservoir_);
            if (const uint64_t left = a.range->backed(); left > shared) {
                release_all_mappings();
                err = "trimming stale read-only KV tail past shared prefix failed";
                return 0;
            }
            trimmed = true;
        }
        if (shared > 0 || trimmed) {
            const uint64_t backed = a.range->backed();
            a.extents.clear();
            const int64_t step = extent_cells_ > 0 ? std::max(extent_cells_, page_cells_) : 0;
            for (uint64_t at = 0; at < backed;) {
                uint64_t end = backed;
                for (int64_t c = step; c > 0 && c < max_cells(); c += step)
                    if (need(a, c) > at) { end = std::min(end, need(a, c)); break; }
                a.extents.push_back({at, end - at});
                at = end;
            }
            total_shared += shared;
        }
    }
    recount();
    return total_shared;
}

bool KvArena::privatize_from(int64_t cells, std::string& err, uint64_t keep_free) {
    if (!usable()) {
        recount();
        err = "the KV arena's backing is uncertain";
        return false;
    }
    if (flat_ || ring_ || page_cells_ <= 0) return true;
    const int64_t pages = cells > 0 ? std::min<int64_t>(pages_, cells / page_cells_) : 0;
    for (Array& a : arrays_) {
        if (!a.contents.empty() || a.range->read_only_end() == 0) continue;
        const uint64_t byte_off = (uint64_t) pages * a.page_bytes;
        if (byte_off >= a.range->read_only_end()) continue;
        std::string why;
        if (!a.range->privatize_from(byte_off, keep_free, why, nullptr, reservoir_)) {
            const bool oom = a.range->out_of_memory();
            if (!usable()) release_all_mappings();
            else recount();
            if (oom || why.rfind("the VRAM reserve", 0) == 0) {
                size_t fb = 0, tb = 0;
                (void) basalt::core::gpu_mem_info(&fb, &tb);
                err = std::string(kKvNoVram) + " (" + std::to_string(fb >> 20) + " MiB free; " + why + ")";
            } else {
                err = "privatizing shared KV prefix failed: " + why;
            }
            return false;
        }
    }
    return true;
}

uint64_t KvArena::privatize_bytes(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return 0;
    const int64_t pages = cells > 0 ? std::min<int64_t>(pages_, cells / page_cells_) : 0;
    uint64_t b = 0;
    for (const Array& a : arrays_) {
        if (!a.contents.empty() || !a.range || a.range->read_only_end() == 0) continue;
        const uint64_t byte_off = (uint64_t) pages * a.page_bytes;
        if (byte_off < a.range->read_only_end()) b += a.range->privatize_bytes(byte_off);
    }
    return b;
}

bool KvArena::has_read_only() const {
    if (flat_) return false;
    for (const Array& a : arrays_)
        if (a.range && a.range->read_only_end() > 0) return true;
    return false;
}

bool KvArena::needs_privatize(int64_t cells) const {
    if (flat_ || ring_ || page_cells_ <= 0) return false;
    const int64_t pages = cells > 0 ? std::min<int64_t>(pages_, cells / page_cells_) : 0;
    for (const Array& a : arrays_) {
        if (!a.contents.empty() || !a.range || a.range->read_only_end() == 0) continue;
        if ((uint64_t) pages * a.page_bytes < a.range->read_only_end()) return true;
    }
    return false;
}

uint64_t KvArena::shared_bytes() const {
    if (flat_) return 0;
    uint64_t b = 0;
    for (const Array& a : arrays_)
        if (a.range) b += a.range->shared_bytes();
    return b;
}

int64_t KvArena::shared_cells() const {
    if (flat_ || ring_ || arrays_.empty() || page_cells_ <= 0) return 0;
    int64_t pages = pages_;
    bool any = false;
    for (const Array& a : arrays_) {
        if (!a.contents.empty() || !a.range || a.page_bytes == 0) continue;
        any = true;
        const uint64_t ro = a.range->read_only_end();
        pages = std::min<int64_t>(pages, (int64_t) ((ro > a.tail_bytes ? ro - a.tail_bytes : 0) / a.page_bytes));
    }
    return any ? std::max<int64_t>(pages * page_cells_ - margin_, 0) : 0;
}

uint64_t KvArena::unique_mapped_bytes(std::unordered_set<unsigned long long>& seen) const {
    if (flat_) return mapped_bytes();
    uint64_t b = 0;
    for (const Array& a : arrays_)
        if (a.range) b += a.range->unique_bytes(seen);
    return b;
}

uint64_t KvArena::shared_prefix_for_ptr(const KvArena& other, const void* ptr, const void* other_ptr,
                                        uint64_t& ptr_offset) const {
    ptr_offset = 0;
    if (flat_ || other.flat_ || ptr == nullptr || other_ptr == nullptr || arrays_.size() != other.arrays_.size())
        return 0;
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    const auto op = reinterpret_cast<uintptr_t>(other_ptr);
    for (size_t i = 0; i < arrays_.size(); ++i) {
        const Array& a = arrays_[i];
        const Array& oa = other.arrays_[i];
        if (!a.range || !oa.range || !a.range->data() || !oa.range->data()) continue;
        const auto base = reinterpret_cast<uintptr_t>(a.range->data());
        if (p < base || p >= base + a.reserved) continue;
        const uint64_t off = (uint64_t) (p - base);
        const auto obase = reinterpret_cast<uintptr_t>(oa.range->data());
        if (op < obase || op >= obase + oa.reserved || (uint64_t) (op - obase) != off) return 0;
        ptr_offset = off;
        return a.range->shared_prefix_with(*oa.range, a.range->backed());
    }
    return 0;
}

}  // namespace basalt::core
