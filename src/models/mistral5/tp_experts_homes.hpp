// src/models/mistral5/tp_experts_homes.hpp - Unbacked VRAM homes helpers: pageable lend backing and startup W_down permute.
#pragma once

#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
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

// Per-rank chunked pageable host backing for unbacked GPU experts temporarily evicted by lend()/lend_all().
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
        return rf.live ? chunks_[rf.rank][rf.chunk].data.get() + rf.off : nullptr;
    }

    // Allocates a pageable chunk for rank `r` and registers destinations for `ev`. Returns nullptr on allocation failure
    // without mutating `refs_` or `chunks_`.
    uint8_t* reserve(int r, const std::vector<EvictSrc>& ev, int n_expert, uint32_t& chunk_idx_out,
                     std::vector<uint64_t>& offs_out) {
        offs_out.clear();
        if (ev.empty()) return nullptr;
        uint64_t total = 0;
        offs_out.reserve(ev.size());
        for (const EvictSrc& s : ev) {
            total = (total + 63ull) & ~63ull;
            offs_out.push_back(total);
            total += s.bytes;
        }
        std::unique_ptr<uint8_t[]> buf(new (std::nothrow) uint8_t[total]);
        if (!buf) return nullptr;
        uint8_t* raw = buf.get();
        Chunk ch;
        ch.data = std::move(buf);
        ch.live = 0;
        uint32_t ci = (uint32_t) chunks_[r].size();
        for (uint32_t i = 0; i < chunks_[r].size(); ++i) {
            if (!chunks_[r][i].data) { ci = i; break; }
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
        for (size_t i = 0; i < ev.size(); ++i) {
            const size_t idx = (size_t) ev[i].layer * n_expert + ev[i].expert;
            refs_[idx] = Ref{(uint8_t) (r & 1), 1, chunk_idx, offs[i]};
            ++ch.live;
        }
    }

    void cancel(int r, uint32_t chunk_idx) {
        if (chunk_idx < chunks_[r].size() && chunks_[r][chunk_idx].live == 0) chunks_[r][chunk_idx].data.reset();
    }

    // Called only after fill() has finished copying `idx` back to VRAM and synchronized the copy stream.
    void release(size_t idx) {
        if (idx >= refs_.size() || !refs_[idx].live) return;
        Ref& rf = refs_[idx];
        rf.live = 0;
        Chunk& ch = chunks_[rf.rank][rf.chunk];
        if (ch.live > 0 && --ch.live == 0) ch.data.reset();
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
        std::unique_ptr<uint8_t[]> data;
        uint32_t live = 0;
    };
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
