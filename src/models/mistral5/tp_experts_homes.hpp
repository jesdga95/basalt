// src/models/mistral5/tp_experts_homes.hpp - Unbacked VRAM homes helpers: pinned RAM-aware lend backing, double-buffered bounce copies, and startup W_down permute.
#pragma once

#include "models/mistral5/tp_limits.hpp"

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

    static uint64_t alloc_bytes(uint64_t total, bool slack) { return tp_lent_alloc_bytes(total, slack); }

    static bool can_pin_bytes(uint64_t total) {
        if (platform::ram_guard_level() != platform::RamLevel::Ok) return false;
        platform::HostMemory hm;
        if (!platform::host_available_memory(hm)) return true;
        return tp_pin_headroom_fits(total, platform::ram_usable(hm, platform::ram_reserve(), /*pinned=*/true));
    }

    static bool pageable_fits(uint64_t bytes) {
        if (bytes == 0) return true;
        platform::HostMemory hm;
        if (!platform::host_available_memory(hm)) return true;
        return bytes <= platform::ram_usable(hm, platform::ram_reserve(), /*pinned=*/false);
    }

    struct ReuseInfo {
        uint32_t best_pin = UINT32_MAX;
        uint64_t pin_cap = 0;
        uint32_t best_unpin = UINT32_MAX;
        uint64_t unpin_cap = 0;
    };

    ReuseInfo find_reuse(int r, uint64_t total) const {
        ReuseInfo info;
        if (total == 0) return info;
        // Reuse the smallest idle chunk on rank `r` that fits `total` without hijacking a much larger slab (e.g. a
        // small KV-growth lend must not consume an idle multi-GiB prefill slab that prefill will need next).
        const uint64_t max_reuse = std::max<uint64_t>(total * 2, total + (256ull << 20));
        for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
            const Chunk& c = chunks_[r][i];
            if (!c.data.data() || c.live != 0 || c.reserved || c.data.capacity() < total || c.data.capacity() > max_reuse)
                continue;
            if (c.pinned) {
                if (info.best_pin == UINT32_MAX || c.data.capacity() < info.pin_cap) {
                    info.best_pin = i;
                    info.pin_cap = c.data.capacity();
                }
            } else {
                if (info.best_unpin == UINT32_MAX || c.data.capacity() < info.unpin_cap) {
                    info.best_unpin = i;
                    info.unpin_cap = c.data.capacity();
                }
            }
        }
        return info;
    }

    // Plans rounded allocations and pinning across both ranks before parallel reserve() runs.
    void plan_pair(const uint64_t need[2], TpLentRankPlan out[2]) const {
        const ReuseInfo ri[2] = {find_reuse(0, need[0]), find_reuse(1, need[1])};
        const uint64_t rpin[2] = {ri[0].pin_cap, ri[1].pin_cap};
        const uint64_t runpin[2] = {ri[0].unpin_cap, ri[1].unpin_cap};
        const bool guard_ok = platform::ram_guard_level() == platform::RamLevel::Ok;
        platform::HostMemory hm;
        const bool has_hm = platform::host_available_memory(hm);
        const uint64_t res = platform::ram_reserve();
        const uint64_t u_pin = has_hm ? platform::ram_usable(hm, res, /*pinned=*/true) : ~uint64_t{0};
        const uint64_t u_pg = has_hm ? platform::ram_usable(hm, res, /*pinned=*/false) : ~uint64_t{0};
        tp_plan_lent_pair(need, rpin, runpin, guard_ok, u_pin, u_pg, out);
    }

    // Plans both ranks and, if non-reusable idle slabs would block allocation, pinning, or slack rounding,
    // releases those dead slabs across both ranks and re-plans against the freed host RAM.
    void plan_and_prune_pair(const uint64_t need[2], TpLentRankPlan out[2]) {
        plan_pair(need, out);
        bool retry = false;
        ReuseInfo ri[2];
        for (int r = 0; r < 2; ++r) {
            ri[r] = find_reuse(r, need[r]);
            const bool fresh = ri[r].best_pin == UINT32_MAX && ri[r].best_unpin == UINT32_MAX;
            if (need[r] > 0 && (!out[r].allow_alloc || !out[r].want_pin || (fresh && !out[r].use_slack))) retry = true;
        }
        if (!retry) return;
        bool pruned = false;
        for (int r = 0; r < 2; ++r) {
            for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
                Chunk& c = chunks_[r][i];
                if (!c.data.data() || c.live != 0 || c.reserved) continue;
                if (i == ri[r].best_pin || i == ri[r].best_unpin) continue;
                c.release();
                pruned = true;
            }
        }
        if (pruned) plan_pair(need, out);
    }

    // Reuses a fitting idle chunk or allocates a new chunk for rank `r` using the rounded plan from plan_pair().
    // When `allow_cross_rank` is false, mutates only `chunks_[r]` so both ranks can reserve in parallel.
    // Returns nullptr on allocation failure or when `!allow_alloc` without mutating `refs_` or any live/reserved chunk.
    uint8_t* reserve(int r, const std::vector<EvictSrc>& ev, int n_expert, uint32_t& chunk_idx_out,
                     std::vector<uint64_t>& offs_out, bool& chunk_pinned_out, bool want_pin, bool use_slack,
                     bool allow_alloc, bool allow_cross_rank = true) {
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
        const ReuseInfo ri = find_reuse(r, total);
        if (ri.best_pin != UINT32_MAX) {
            Chunk& c = chunks_[r][ri.best_pin];
            c.reserved = true;
            chunk_idx_out = ri.best_pin;
            chunk_pinned_out = true;
            (void) n_expert;
            return c.data.data();
        }
        if (ri.best_unpin != UINT32_MAX) {
            Chunk& c = chunks_[r][ri.best_unpin];
            if (want_pin && can_pin_bytes(c.data.capacity())) try_register(c);
            c.reserved = true;
            chunk_idx_out = ri.best_unpin;
            chunk_pinned_out = c.pinned;
            (void) n_expert;
            return c.data.data();
        }
        if (!allow_alloc) return nullptr;

        // Drop only smaller idle chunks on rank `r` first so larger idle slabs (e.g. prefill backing) stay warm; fall
        // back to dropping all idle chunks on `r` (and `1 - r` when permitted) only if allocation fails.
        drop_idle_smaller(r, total);
        const uint64_t alloc_b = alloc_bytes(total, use_slack);
        const uint64_t exact_b = alloc_bytes(total, false);
        auto try_pinned = [&](Chunk& ch) -> bool {
            if (alloc_b > exact_b && alloc_chunk(ch, alloc_b, /*want_pin=*/true, /*require_pin=*/true)) return true;
            return alloc_chunk(ch, exact_b, /*want_pin=*/true, /*require_pin=*/true);
        };
        auto try_pageable = [&](Chunk& ch) -> bool {
            if (alloc_b > exact_b && pageable_fits(alloc_b) && alloc_chunk(ch, alloc_b, false, false)) return true;
            return pageable_fits(exact_b) && alloc_chunk(ch, exact_b, false, false);
        };

        Chunk ch;
        bool ok = false;
        if (want_pin) {
            ok = try_pinned(ch);
            if (!ok) {
                drop_idle_rank(r);
                ok = try_pinned(ch);
            }
            if (!ok && allow_cross_rank) {
                drop_idle_rank(1 - r);
                ok = try_pinned(ch);
            }
            if (!ok && pageable_fits(exact_b)) {
                ok = alloc_chunk(ch, exact_b, false, false);
                if (ok) {
                    basalt::log::warn("basalt mistral5",
                                      "tensor-mode experts (homes): GPU %d lent slab (%.1f MiB) fell back to pageable RAM",
                                      r, (double) ch.data.capacity() / 1048576.0);
                }
            }
        } else {
            ok = try_pageable(ch);
            if (!ok) {
                drop_idle_rank(r);
                ok = try_pageable(ch);
            }
            if (!ok && allow_cross_rank) {
                drop_idle_rank(1 - r);
                ok = try_pageable(ch);
            }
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

    // Call on the main thread after reserve()/run_pair() completes to update combined high-water marks cleanly.
    void record_peaks() {
        uint64_t pin_b = 0, pg_b = 0;
        for (int r = 0; r < 2; ++r) {
            for (const Chunk& ch : chunks_[r]) {
                if (!ch.data.data()) continue;
                if (ch.pinned) pin_b += ch.data.capacity();
                else pg_b += ch.data.capacity();
            }
        }
        peak_pinned_ = std::max(peak_pinned_, pin_b);
        peak_pageable_ = std::max(peak_pageable_, pg_b);
    }

    uint64_t peak_pinned_bytes() const { return peak_pinned_; }
    uint64_t peak_pageable_bytes() const { return peak_pageable_; }
    uint64_t pinned_bytes() const {
        uint64_t b = 0;
        for (int r = 0; r < 2; ++r)
            for (const Chunk& ch : chunks_[r])
                if (ch.data.data() && ch.pinned) b += ch.data.capacity();
        return b;
    }
    uint64_t pageable_bytes() const {
        uint64_t b = 0;
        for (int r = 0; r < 2; ++r)
            for (const Chunk& ch : chunks_[r])
                if (ch.data.data() && !ch.pinned) b += ch.data.capacity();
        return b;
    }

    void commit(int r, uint32_t chunk_idx, const std::vector<EvictSrc>& ev, const std::vector<uint64_t>& offs,
                int n_expert) {
        Chunk& ch = chunks_[r][chunk_idx];
        ch.reserved = false;
        for (size_t i = 0; i < ev.size(); ++i) {
            const size_t idx = (size_t) ev[i].layer * n_expert + ev[i].expert;
            refs_[idx] = Ref{(uint8_t) (r & 1), 1, chunk_idx, offs[i], ev[i].bytes};
            ++ch.live;
            ch.live_bytes += ev[i].bytes;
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
        ch.live_bytes = ch.live_bytes >= rf.bytes ? ch.live_bytes - rf.bytes : 0;
        rf.bytes = 0;
    }

    // Relocates live experts out of sparse slabs (e.g., after partial reclaim() restores most of a multi-GiB prefill
    // slab) into right-sized chunks so dead host RAM is freed immediately. Caller must ensure no concurrent reader
    // (CPU doorbell or async H2D copy) is reading lent pointers.
    void compact_sparse() {
        for (int r = 0; r < 2; ++r) {
            const size_t n = chunks_[r].size();
            for (size_t ci = 0; ci < n; ++ci) {
                const uint64_t cap = chunks_[r][ci].data.capacity();
                const uint32_t live = chunks_[r][ci].live;
                const uint64_t live_b = chunks_[r][ci].live_bytes;
                if (!chunks_[r][ci].data.data() || chunks_[r][ci].reserved || live == 0) continue;
                if (!tp_lent_should_compact(live_b, cap)) continue;

                std::vector<size_t> idxs;
                std::vector<uint64_t> new_offs;
                idxs.reserve(live);
                new_offs.reserve(live);
                uint64_t total = 0;
                for (size_t idx = 0; idx < refs_.size(); ++idx) {
                    const Ref& rf = refs_[idx];
                    if (rf.live && rf.rank == r && rf.chunk == ci) {
                        total = (total + 63ull) & ~63ull;
                        new_offs.push_back(total);
                        idxs.push_back(idx);
                        total += rf.bytes;
                    }
                }
                if (idxs.empty() || total >= cap) continue;
                const uint64_t exact_b = alloc_bytes(total, false);
                if (!tp_lent_should_compact(exact_b, cap)) continue;

                const bool src_pin = chunks_[r][ci].pinned;
                Chunk dst;
                bool ok = src_pin && can_pin_bytes(exact_b) && alloc_chunk(dst, exact_b, /*want_pin=*/true, /*require_pin=*/true);
                if (!ok && pageable_fits(exact_b)) ok = alloc_chunk(dst, exact_b, /*want_pin=*/false, /*require_pin=*/false);
                if (!ok) continue;

                const uint8_t* src_base = chunks_[r][ci].data.data();
                uint8_t* dst_base = dst.data.data();
                for (size_t j = 0; j < idxs.size(); ++j) {
                    const Ref& rf = refs_[idxs[j]];
                    std::memcpy(dst_base + new_offs[j], src_base + rf.off, rf.bytes);
                }
                const uint64_t dst_cap = dst.data.capacity();
                uint32_t dst_ci = (uint32_t) chunks_[r].size();
                for (uint32_t j = 0; j < chunks_[r].size(); ++j) {
                    if (!chunks_[r][j].data.data()) { dst_ci = j; break; }
                }
                dst.live = (uint32_t) idxs.size();
                dst.live_bytes = total;
                if (dst_ci == chunks_[r].size()) chunks_[r].push_back(std::move(dst));
                else chunks_[r][dst_ci] = std::move(dst);
                for (size_t j = 0; j < idxs.size(); ++j) {
                    Ref& rf = refs_[idxs[j]];
                    rf.chunk = dst_ci;
                    rf.off = new_offs[j];
                }
                chunks_[r][ci].live = 0;
                chunks_[r][ci].live_bytes = 0;
                chunks_[r][ci].release();
                basalt::log::info("basalt mistral5",
                                  "tensor-mode experts (homes): GPU %d compacted lent slab %.2f GiB -> %.1f MiB (%u live experts)",
                                  r, (double) cap / 1073741824.0, (double) dst_cap / 1048576.0, (unsigned) idxs.size());
            }
        }
    }

    // Releases idle (live == 0 && !reserved) chunks: idle pageable chunks and smaller duplicate idle pinned slabs are
    // always freed immediately; the remaining largest idle pinned slab per rank stays warm only when `!force` and
    // host RAM headroom comfortably exceeds both 4 GiB and the idle pinned total.
    void trim_idle(bool force) {
        uint64_t idle_pin = 0;
        for (int r = 0; r < 2; ++r) {
            uint32_t best_pin = UINT32_MAX;
            uint64_t best_cap = 0;
            for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
                Chunk& ch = chunks_[r][i];
                if (!ch.data.data() || ch.live != 0 || ch.reserved) continue;
                if (!ch.pinned) { ch.release(); continue; }
                if (best_pin == UINT32_MAX || ch.data.capacity() > best_cap) {
                    if (best_pin != UINT32_MAX) chunks_[r][best_pin].release();
                    best_pin = i;
                    best_cap = ch.data.capacity();
                } else {
                    ch.release();
                }
            }
            if (best_pin != UINT32_MAX) idle_pin += best_cap;
        }
        if (idle_pin == 0) return;
        bool keep = !force;
        if (keep) {
            const bool guard_ok = platform::ram_guard_level() == platform::RamLevel::Ok;
            platform::HostMemory hm;
            const uint64_t usable_pin = platform::host_available_memory(hm)
                                            ? platform::ram_usable(hm, platform::ram_reserve(), /*pinned=*/true)
                                            : ~uint64_t{0};
            keep = tp_lent_keep_idle_pinned(guard_ok, usable_pin, idle_pin);
        }
        if (!keep) {
            drop_idle_rank(0);
            drop_idle_rank(1);
        }
    }

    void clear() {
        std::fill(refs_.begin(), refs_.end(), Ref{});
        for (int r = 0; r < 2; ++r) chunks_[r].clear();
        peak_pinned_ = 0;
        peak_pageable_ = 0;
    }

private:
    struct Ref {
        uint8_t rank = 0;
        uint8_t live = 0;
        uint32_t chunk = 0;
        uint64_t off = 0;
        uint64_t bytes = 0;
    };
    struct Chunk {
        core::RamAllocation data;
        core::RamPin pin;
        bool pinned = false;
        bool reserved = false;
        uint32_t live = 0;
        uint64_t live_bytes = 0;

        Chunk() = default;
        ~Chunk() { release(); }
        Chunk(Chunk&& o) noexcept
            : data(std::move(o.data)), pin(std::move(o.pin)), pinned(o.pinned), reserved(o.reserved), live(o.live),
              live_bytes(o.live_bytes) {
            o.pin = {};
            o.pinned = false;
            o.reserved = false;
            o.live = 0;
            o.live_bytes = 0;
        }
        Chunk& operator=(Chunk&& o) noexcept {
            if (this == &o) return *this;
            release();
            data = std::move(o.data);
            pin = std::move(o.pin);
            pinned = o.pinned;
            reserved = o.reserved;
            live = o.live;
            live_bytes = o.live_bytes;
            o.pin = {};
            o.pinned = false;
            o.reserved = false;
            o.live = 0;
            o.live_bytes = 0;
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

    static void try_register(Chunk& ch) {
        if (ch.data.allocation_pinned()) {
            ch.pinned = true;
            return;
        }
        const uint64_t cap = ch.data.capacity();
        ch.pin = core::pin_ram(ch.data, {}, /*mapped=*/false);
        ch.pinned = ch.pin.registered_bytes >= cap && !ch.pin.sliced;
        if (!ch.pinned) {
            core::unpin_ram(ch.data.data(), ch.pin);
            ch.pin = {};
        }
    }

    static bool alloc_chunk(Chunk& ch, uint64_t total, bool want_pin, bool require_pin) {
        ch.release();
        if (!ch.data.allocate(total, /*pin=*/want_pin, /*huge=*/true, /*all_devices=*/true)) return false;
        if (want_pin) {
            try_register(ch);
            if (require_pin && !ch.pinned) {
                ch.release();
                return false;
            }
        }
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
    uint64_t peak_pinned_ = 0;
    uint64_t peak_pageable_ = 0;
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