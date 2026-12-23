// src/models/mistral5/tp_experts_homes.hpp - Unbacked VRAM homes helpers: pinned RAM-aware lend backing, double-buffered bounce copies, and startup W_down permute.
#pragma once

#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5::tp_ex_homes {

struct EvictSrc {
    int32_t slot = -1;
    int layer = 0;
    int expert = 0;
    uint64_t bytes = 0;
};

struct SwapCopy {
    int32_t slot = -1;
    int layer = 0;
    const uint8_t* src_host = nullptr;   // incoming expert in RAM (read-only until win_ev completes)
    uint8_t* dst_spare = nullptr;        // untouched spare slot for victim D2H save
    uint64_t bytes = 0;
};

struct BounceFillItem {
    uint8_t* dst_dev = nullptr;
    const uint8_t* src_host = nullptr;
    size_t bytes = 0;
};

// Non-temporal host copy on x86-64 to avoid polluting CPU caches when moving multi-GiB expert blobs through bounce RAM.
inline void stream_copy(void* dst, const void* src, size_t bytes) {
#if defined(BASALT_ARCH_X86)
    auto* d = static_cast<uint8_t*>(dst);
    const auto* s = static_cast<const uint8_t*>(src);
    const size_t head = (16u - (reinterpret_cast<uintptr_t>(d) & 15u)) & 15u;
    if (bytes >= 64 && head < bytes) {
        if (head > 0) {
            std::memcpy(d, s, head);
            d += head;
            s += head;
            bytes -= head;
        }
        const size_t vec = bytes & ~size_t{63};
        for (size_t i = 0; i < vec; i += 64) {
            const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i));
            const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 16));
            const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 32));
            const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + i + 48));
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i), v0);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 16), v1);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 32), v2);
            _mm_stream_si128(reinterpret_cast<__m128i*>(d + i + 48), v3);
        }
        d += vec;
        s += vec;
        bytes -= vec;
        platform::store_fence();
    }
    if (bytes > 0) std::memcpy(d, s, bytes);
#else
    std::memcpy(dst, src, bytes);
#endif
}

// Persistent per-rank double-buffered pinned host staging for unpinned LentStore transfers (~13 MiB/half at 3.2 MiB/slot).
// Released explicitly by the owning rank via close() under the rank's CUDA device context.
struct PinBounce {
    static constexpr size_t kBatch = 4;
    uint8_t* buf[2] = {nullptr, nullptr};
    cudaEvent_t ev[2] = {nullptr, nullptr};
    size_t cap = 0;

    PinBounce() = default;
    PinBounce(const PinBounce&) = delete;
    PinBounce& operator=(const PinBounce&) = delete;

    bool ensure(size_t half_bytes) {
        if (buf[0] && buf[1] && ev[0] && ev[1] && cap >= half_bytes) return true;
        close();
        if (half_bytes == 0) return false;
        const bool ok =
            cudaHostAlloc((void**) &buf[0], half_bytes, cudaHostAllocPortable) == cudaSuccess &&
            cudaHostAlloc((void**) &buf[1], half_bytes, cudaHostAllocPortable) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            close();
            return false;
        }
        cap = half_bytes;
        return true;
    }

    void close() {
        for (int b = 0; b < 2; ++b) {
            if (ev[b]) cudaEventDestroy(ev[b]);
            if (buf[b]) cudaFreeHost(buf[b]);
            ev[b] = nullptr;
            buf[b] = nullptr;
        }
        cap = 0;
    }
};

template <class SlotPtrFn>
inline bool save_evicted_bounced(const std::vector<EvictSrc>& ev_list, SlotPtrFn&& slot_ptr, uint8_t* lent_buf,
                                 const std::vector<uint64_t>& lent_offs, size_t slot_bytes, PinBounce& bounce,
                                 cudaStream_t st, bool& need_sync) {
    if (ev_list.empty()) return true;
    size_t max_bytes = slot_bytes;
    for (const EvictSrc& s : ev_list) max_bytes = std::max(max_bytes, (size_t) s.bytes);
    const size_t half_bytes = PinBounce::kBatch * ((max_bytes + 63u) & ~size_t{63});
    if (!bounce.ensure(half_bytes)) {
        bool ok = true;
        for (size_t i = 0; i < ev_list.size() && ok; ++i)
            ok = cudaMemcpyAsync(lent_buf + lent_offs[i], slot_ptr(ev_list[i].slot), ev_list[i].bytes,
                                 cudaMemcpyDeviceToHost, st) == cudaSuccess;
        need_sync = true;
        return ok;
    }
    struct Pending { size_t src_off; uint8_t* dst; size_t bytes; };
    std::vector<Pending> pend[2];
    bool armed[2] = {false, false};
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> lens;
    dsts.reserve(PinBounce::kBatch);
    srcs.reserve(PinBounce::kBatch);
    lens.reserve(PinBounce::kBatch);

    auto drain_half = [&](int b) -> bool {
        if (!armed[b]) return true;
        const bool ok = cudaEventSynchronize(bounce.ev[b]) == cudaSuccess;
        armed[b] = false;
        if (ok)
            for (const Pending& p : pend[b]) stream_copy(p.dst, bounce.buf[b] + p.src_off, p.bytes);
        pend[b].clear();
        return ok;
    };

    bool ok = true;
    int b = 0;
    for (size_t i = 0; i < ev_list.size() && ok;) {
        if (!drain_half(b)) { ok = false; break; }
        dsts.clear();
        srcs.clear();
        lens.clear();
        size_t off = 0;
        while (i < ev_list.size() && dsts.size() < PinBounce::kBatch) {
            const size_t nb = (size_t) ev_list[i].bytes;
            const size_t step = (nb + 63u) & ~size_t{63};
            if (!dsts.empty() && off + step > bounce.cap) break;
            dsts.push_back(bounce.buf[b] + off);
            srcs.push_back(slot_ptr(ev_list[i].slot));
            lens.push_back(nb);
            pend[b].push_back(Pending{off, lent_buf + lent_offs[i], nb});
            off += step;
            ++i;
        }
        if (!core::memcpy_batch_async(dsts, srcs, lens, st)) {
            for (size_t j = 0; j < dsts.size() && ok; ++j)
                ok = cudaMemcpyAsync(dsts[j], srcs[j], lens[j], cudaMemcpyDeviceToHost, st) == cudaSuccess;
        }
        if (ok) {
            ok = cudaEventRecord(bounce.ev[b], st) == cudaSuccess;
            armed[b] = ok;
        }
        b ^= 1;
    }
    const bool d0 = drain_half(b);
    const bool d1 = drain_half(b ^ 1);
    return ok && d0 && d1;
}

template <class SlotPtrFn>
inline bool save_evicted(const std::vector<EvictSrc>& ev_list, SlotPtrFn&& slot_ptr, uint8_t* lent_buf,
                         const std::vector<uint64_t>& lent_offs, bool lent_pinned, size_t slot_bytes,
                         PinBounce& bounce, cudaStream_t st, bool& need_sync) {
    if (ev_list.empty()) return true;
    if (lent_pinned) {
        std::vector<void*> dsts;
        std::vector<const void*> srcs;
        std::vector<size_t> lens;
        dsts.reserve(ev_list.size());
        srcs.reserve(ev_list.size());
        lens.reserve(ev_list.size());
        for (size_t i = 0; i < ev_list.size(); ++i) {
            dsts.push_back(lent_buf + lent_offs[i]);
            srcs.push_back(slot_ptr(ev_list[i].slot));
            lens.push_back((size_t) ev_list[i].bytes);
        }
        bool ok = true;
        if (!core::memcpy_batch_async(dsts, srcs, lens, st)) {
            for (size_t i = 0; i < dsts.size() && ok; ++i)
                ok = cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDeviceToHost, st) == cudaSuccess;
        }
        need_sync = true;
        return ok;
    }
    return save_evicted_bounced(ev_list, std::forward<SlotPtrFn>(slot_ptr), lent_buf, lent_offs, slot_bytes, bounce,
                                st, need_sync);
}

inline bool fill_pageable_bounced(const std::vector<BounceFillItem>& items, size_t slot_bytes, PinBounce& bounce,
                                  cudaStream_t st, bool& need_sync, std::string& err) {
    if (items.empty()) return true;
    size_t max_bytes = slot_bytes;
    for (const BounceFillItem& it : items) max_bytes = std::max(max_bytes, it.bytes);
    const size_t half_bytes = PinBounce::kBatch * ((max_bytes + 63u) & ~size_t{63});
    if (!bounce.ensure(half_bytes)) {
        for (const BounceFillItem& it : items) {
            const cudaError_t ce = cudaMemcpyAsync(it.dst_dev, it.src_host, it.bytes, cudaMemcpyHostToDevice, st);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                err = std::string("bounced fill fallback: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        need_sync = true;
        return true;
    }
    bool armed[2] = {false, false};
    std::vector<void*> dsts;
    std::vector<const void*> srcs;
    std::vector<size_t> lens;
    dsts.reserve(PinBounce::kBatch);
    srcs.reserve(PinBounce::kBatch);
    lens.reserve(PinBounce::kBatch);

    int b = 0;
    for (size_t i = 0; i < items.size();) {
        if (armed[b]) {
            const cudaError_t ce = cudaEventSynchronize(bounce.ev[b]);
            armed[b] = false;
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                err = std::string("bounced fill wait: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        dsts.clear();
        srcs.clear();
        lens.clear();
        size_t off = 0;
        while (i < items.size() && dsts.size() < PinBounce::kBatch) {
            const size_t nb = items[i].bytes;
            const size_t step = (nb + 63u) & ~size_t{63};
            if (!dsts.empty() && off + step > bounce.cap) break;
            stream_copy(bounce.buf[b] + off, items[i].src_host, nb);
            dsts.push_back(items[i].dst_dev);
            srcs.push_back(bounce.buf[b] + off);
            lens.push_back(nb);
            off += step;
            ++i;
        }
        if (!core::memcpy_batch_async(dsts, srcs, lens, st)) {
            for (size_t j = 0; j < dsts.size(); ++j) {
                const cudaError_t ce = cudaMemcpyAsync(dsts[j], srcs[j], lens[j], cudaMemcpyHostToDevice, st);
                if (ce != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = std::string("bounced fill copy: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        const cudaError_t ce = cudaEventRecord(bounce.ev[b], st);
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("bounced fill event: ") + cudaGetErrorString(ce);
            return false;
        }
        armed[b] = true;
        need_sync = true;
        b ^= 1;
    }
    return true;
}

// Per-rank chunked host backing for unbacked GPU experts temporarily evicted by lend()/lend_all().
// Prefers CUDA-registered pinned chunks when host RAM headroom allows (eliminating synchronous pageable stalls in
// prefill and enabling batched DMA), retains idle chunks only while RAM remains healthy, and falls back gracefully to
// pageable chunks driven through PinBounce on tight-RAM systems.
// Rank 0 writes only chunks_[0] and Rank 1 writes only chunks_[1] inside run_pair(); chunks stay address-stable until
// every expert in a chunk is restored to VRAM and released.
class LentStore {
public:
    void init(size_t tab_n) {
        refs_.assign(tab_n, Ref{});
        for (int r = 0; r < 2; ++r) chunks_[r].clear();
    }

    const uint8_t* ptr(size_t idx) const {
        if (idx >= refs_.size()) return nullptr;
        const Ref& rf = refs_[idx];
        return rf.live ? chunks_[rf.rank][rf.chunk].data.data() + rf.off : nullptr;
    }

    bool is_pinned(size_t idx) const {
        if (idx >= refs_.size()) return false;
        const Ref& rf = refs_[idx];
        return rf.live && chunks_[rf.rank][rf.chunk].pinned;
    }

    static uint64_t evict_bytes(const std::vector<EvictSrc>& ev) {
        uint64_t total = 0;
        for (const EvictSrc& s : ev) total = ((total + 63ull) & ~63ull) + s.bytes;
        return total;
    }

    static bool can_pin_bytes(uint64_t total) {
        if (platform::ram_guard_level() != platform::RamLevel::Ok) return false;
        platform::HostMemory hm;
        if (!platform::host_available_memory(hm)) return true;
        return platform::ram_usable(hm, platform::ram_reserve(), /*pinned=*/true) >= total;
    }

    // Reuses a fitting idle chunk or allocates a new chunk (pinned when `allow_pin` permits) for rank `r`.
    // When `allow_cross_rank` is false, mutates only `chunks_[r]` so both ranks can reserve in parallel.
    // Returns nullptr on allocation failure without mutating `refs_` or any live/reserved chunk.
    uint8_t* reserve(int r, const std::vector<EvictSrc>& ev, int n_expert, uint32_t& chunk_idx_out,
                     std::vector<uint64_t>& offs_out, bool& chunk_pinned_out, int allow_pin = -1,
                     bool allow_cross_rank = true) {
        offs_out.clear();
        chunk_pinned_out = false;
        if (ev.empty()) return nullptr;
        uint64_t total = 0;
        offs_out.reserve(ev.size());
        for (const EvictSrc& s : ev) {
            total = (total + 63ull) & ~63ull;
            offs_out.push_back(total);
            total += s.bytes;
        }
        const bool want_pin = allow_pin >= 0 ? (allow_pin != 0) : can_pin_bytes(total);

        // Reuse the smallest idle chunk on rank `r` that fits `total` without hijacking a much larger slab (e.g. a
        // small KV-growth lend must not consume an idle multi-GiB prefill slab that prefill will need next).
        const uint64_t max_reuse = std::max<uint64_t>(total * 2, total + (256ull << 20));
        uint32_t best_pin = UINT32_MAX, best_unpin = UINT32_MAX;
        for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
            const Chunk& c = chunks_[r][i];
            if (!c.data.data() || c.live != 0 || c.reserved || c.data.capacity() < total || c.data.capacity() > max_reuse)
                continue;
            if (c.pinned) {
                if (best_pin == UINT32_MAX || c.data.capacity() < chunks_[r][best_pin].data.capacity()) best_pin = i;
            } else {
                if (best_unpin == UINT32_MAX || c.data.capacity() < chunks_[r][best_unpin].data.capacity()) best_unpin = i;
            }
        }
        if (best_pin != UINT32_MAX) {
            Chunk& c = chunks_[r][best_pin];
            c.reserved = true;
            chunk_idx_out = best_pin;
            chunk_pinned_out = true;
            (void) n_expert;
            return c.data.data();
        }
        if (best_unpin != UINT32_MAX) {
            Chunk& c = chunks_[r][best_unpin];
            if (want_pin) try_register(c, total);
            c.reserved = true;
            chunk_idx_out = best_unpin;
            chunk_pinned_out = c.pinned;
            (void) n_expert;
            return c.data.data();
        }

        // Drop only smaller idle chunks on rank `r` first so larger idle slabs (e.g. prefill backing) stay warm; fall
        // back to dropping all idle chunks on `r` (and `1 - r` when permitted) only if allocation fails.
        // Align multi-segment chunks to the 128 MiB VMM segment granularity with 1 segment of slack so a +/-1-segment
        // shift (e.g. after first-request CUDA graph capture) still reuses the warm pinned chunk.
        drop_idle_smaller(r, total);
        constexpr uint64_t kChunkAlign = 128ull << 20;
        const uint64_t alloc_b =
            total >= (256ull << 20) ? ((total + kChunkAlign + kChunkAlign - 1) & ~(kChunkAlign - 1)) : total;
        Chunk ch;
        bool ok = alloc_chunk(ch, alloc_b, want_pin) || (alloc_b > total && alloc_chunk(ch, total, want_pin));
        if (!ok) {
            drop_idle_rank(r);
            ok = alloc_chunk(ch, alloc_b, want_pin) || (alloc_b > total && alloc_chunk(ch, total, want_pin));
        }
        if (!ok && allow_cross_rank) {
            drop_idle_rank(1 - r);
            ok = alloc_chunk(ch, alloc_b, want_pin) || (alloc_b > total && alloc_chunk(ch, total, want_pin));
        }
        if (!ok) return nullptr;

        ch.reserved = true;
        chunk_pinned_out = ch.pinned;
        uint8_t* raw = ch.data.data();
        uint32_t ci = (uint32_t) chunks_[r].size();
        for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
            if (!chunks_[r][i].data.data()) { ci = i; break; }
        }
        if (ci == chunks_[r].size()) chunks_[r].push_back(std::move(ch));
        else chunks_[r][ci] = std::move(ch);
        chunk_idx_out = ci;
        (void) n_expert;
        return raw;
    }

    void commit(int r, uint32_t chunk_idx, const std::vector<EvictSrc>& ev, const std::vector<uint64_t>& offs,
                int n_expert) {
        Chunk& ch = chunks_[r][chunk_idx];
        ch.reserved = false;
        for (size_t i = 0; i < ev.size(); ++i) {
            const size_t idx = (size_t) ev[i].layer * n_expert + ev[i].expert;
            refs_[idx] = Ref{(uint8_t) (r & 1), 1, chunk_idx, offs[i]};
            ++ch.live;
        }
    }

    void cancel(int r, uint32_t chunk_idx) {
        if (chunk_idx < chunks_[r].size() && chunks_[r][chunk_idx].live == 0 && chunks_[r][chunk_idx].reserved) {
            chunks_[r][chunk_idx].reserved = false;
            chunks_[r][chunk_idx].release();
        }
    }

    // Called only after fill() has finished copying `idx` back to VRAM and synchronized the copy stream.
    void release(size_t idx) {
        if (idx >= refs_.size() || !refs_[idx].live) return;
        Ref& rf = refs_[idx];
        rf.live = 0;
        Chunk& ch = chunks_[rf.rank][rf.chunk];
        if (ch.live > 0) --ch.live;
    }

    // Releases idle (live == 0 && !reserved) chunks unconditionally when `force` is true, or whenever system RAM
    // pressure or remaining headroom (already excluding `idle_bytes`) falls below 4 GiB above `--ram-reserve-mib`.
    void trim_idle(bool force) {
        uint64_t idle_bytes = 0;
        bool any_pinned = false;
        for (int r = 0; r < 2; ++r) {
            for (const Chunk& ch : chunks_[r]) {
                if (ch.data.data() && ch.live == 0 && !ch.reserved) {
                    idle_bytes += ch.data.capacity();
                    any_pinned = any_pinned || ch.pinned;
                }
            }
        }
        if (idle_bytes == 0) return;
        bool drop = force;
        if (!drop) {
            if (platform::ram_guard_level() != platform::RamLevel::Ok) {
                drop = true;
            } else {
                platform::HostMemory hm;
                if (platform::host_available_memory(hm)) {
                    const uint64_t usable = platform::ram_usable(hm, platform::ram_reserve(), any_pinned);
                    if (usable < (4ull << 30)) drop = true;
                }
            }
        }
        if (!drop) return;
        drop_idle_rank(0);
        drop_idle_rank(1);
    }

    void clear() {
        std::fill(refs_.begin(), refs_.end(), Ref{});
        for (int r = 0; r < 2; ++r) chunks_[r].clear();
    }

private:
    struct Ref {
        uint8_t rank = 0;
        uint8_t live = 0;
        uint32_t chunk = 0;
        uint64_t off = 0;
    };
    struct Chunk {
        core::RamAllocation data;
        core::RamPin pin;
        bool pinned = false;
        bool reserved = false;
        uint32_t live = 0;

        Chunk() = default;
        ~Chunk() { release(); }
        Chunk(Chunk&& o) noexcept
            : data(std::move(o.data)), pin(std::move(o.pin)), pinned(o.pinned), reserved(o.reserved), live(o.live) {
            o.pin = {};
            o.pinned = false;
            o.reserved = false;
            o.live = 0;
        }
        Chunk& operator=(Chunk&& o) noexcept {
            if (this == &o) return *this;
            release();
            data = std::move(o.data);
            pin = std::move(o.pin);
            pinned = o.pinned;
            reserved = o.reserved;
            live = o.live;
            o.pin = {};
            o.pinned = false;
            o.reserved = false;
            o.live = 0;
            return *this;
        }
        Chunk(const Chunk&) = delete;
        Chunk& operator=(const Chunk&) = delete;

        void release() {
            if (data.data()) core::unpin_ram(data.data(), pin);
            pin = {};
            pinned = false;
            data.reset();
        }
    };

    static void try_register(Chunk& ch, uint64_t total) {
        if (ch.data.allocation_pinned()) {
            ch.pinned = true;
            return;
        }
        ch.pin = core::pin_ram(ch.data, {}, /*mapped=*/false);
        ch.pinned = ch.pin.registered_bytes >= total && !ch.pin.sliced;
        if (!ch.pinned) {
            core::unpin_ram(ch.data.data(), ch.pin);
            ch.pin = {};
        }
    }

    static bool alloc_chunk(Chunk& ch, uint64_t total, bool want_pin) {
        if (!ch.data.allocate(total, /*pin=*/want_pin, /*huge=*/true, /*all_devices=*/true)) return false;
        if (want_pin) try_register(ch, total);
        return true;
    }

    void drop_idle_smaller(int r, uint64_t total) {
        for (Chunk& ch : chunks_[r])
            if (ch.data.data() && ch.live == 0 && !ch.reserved && ch.data.capacity() < total) ch.release();
    }

    void drop_idle_rank(int r) {
        for (Chunk& ch : chunks_[r])
            if (ch.data.data() && ch.live == 0 && !ch.reserved) ch.release();
    }

    std::vector<Ref> refs_;
    std::vector<Chunk> chunks_[2];
};

// Permutes W_down of GPU-resident experts in place using a small per-rank host bounce buffer so direct-to-VRAM startup
// loads produce the exact same col-major sparse layout as RAM experts.
template <class SlotPtrFn>
inline bool permute_device_downs(int rank_dev, int64_t total_slots, const std::vector<int32_t>& slot_exp,
                                 SlotPtrFn&& slot_ptr, size_t down_off, size_t down_bytes, int width, int n_ff_exp,
                                 cudaStream_t st, std::string& err) {
    constexpr size_t kBatch = 16;
    std::vector<uint8_t*> ptrs;
    ptrs.reserve((size_t) std::max<int64_t>(total_slots, 0));
    for (int64_t s = 0; s < total_slots; ++s) {
        if (s < (int64_t) slot_exp.size() && slot_exp[(size_t) s] >= 0)
            ptrs.push_back(slot_ptr((int32_t) s) + down_off);
    }
    if (ptrs.empty()) return true;
    const size_t nbuf = std::min(kBatch, ptrs.size());
    const size_t bytes = nbuf * down_bytes;
    uint8_t* h = nullptr;
    bool pinned = cudaHostAlloc((void**) &h, bytes, cudaHostAllocDefault) == cudaSuccess;
    std::unique_ptr<uint8_t[]> fallback;
    if (!pinned) {
        (void) cudaGetLastError();
        fallback.reset(new (std::nothrow) uint8_t[bytes]);
        h = fallback.get();
        if (!h) { err = "out of host memory permuting device W_down on GPU " + std::to_string(rank_dev); return false; }
    }
    bool ok = true;
    for (size_t i = 0; i < ptrs.size() && ok; i += nbuf) {
        const size_t cnt = std::min(nbuf, ptrs.size() - i);
        for (size_t j = 0; j < cnt && ok; ++j)
            ok = cudaMemcpyAsync(h + j * down_bytes, ptrs[i + j], down_bytes, cudaMemcpyDeviceToHost, st) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
        for (size_t j = 0; j < cnt && ok; ++j)
            kernels::cpu::mxfp4_permute_down_colmajor(h + j * down_bytes, width, n_ff_exp);
        for (size_t j = 0; j < cnt && ok; ++j)
            ok = cudaMemcpyAsync(ptrs[i + j], h + j * down_bytes, down_bytes, cudaMemcpyHostToDevice, st) == cudaSuccess;
        if (ok) ok = cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (pinned) cudaFreeHost(h);
    if (!ok) {
        const cudaError_t ce = cudaGetLastError();
        err = "permuting device W_down on GPU " + std::to_string(rank_dev) + ": " + cudaGetErrorString(ce);
    }
    return ok;
}

}  // namespace basalt::models::mistral5::tp_ex_homes