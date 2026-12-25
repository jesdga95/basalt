// src/core/expert_tier_scratch.cpp - ExpertTier's flat PCIe fetch scratch (open_fetch_scratch/close_fetch_scratch):
// VRAM left after the permanent slots, the drives' borrowed region, and the drain on close.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/log.hpp"
#include "expert_tier_internal.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::core {

// Non-evicting flat byte-packed PCIe fetch scratch, allocated only from headroom left free AFTER base/ext VRAM slots
// are placed so it never evicts a permanent slot per layer. Before the first prompt loads prefill/cuBLAS modules,
// keeps free_floor_ + 192 MiB untouched; after reclaim() (modules already resident), keeps free_floor_ + 64 MiB.
// Double-buffered (2 banks + 2 events) when each bank can hold at least 4 max-size blobs; falls back to 1 bank (or off)
// rather than activating a tiny bank that would starve wide-window fetches.
void ExpertTier::open_fetch_scratch(bool after_reclaim) {
    if (s_.fetch_scratch <= 0 || fetch_scratch_max_blob_ == 0 || fetch_scratch_ != nullptr ||
        direct_vram_ssd_ || s_.diag_tier_frozen || cover_ <= 0 || (reads_.is_open() && !s_.low_ram && !s_.fetch_spill_hits))
        return;
    uint64_t free_b = 0, total_b = 0;
    std::string why;
    if (!core::device_memory(-1, free_b, total_b, why)) return;
    const uint64_t headroom = after_reclaim ? (64ull << 20) : (192ull << 20);
    const uint64_t keep = free_floor_ + headroom;
    if (free_b <= keep && !card_.is_open()) return;
    const uint64_t avail = free_b > keep ? free_b - keep : 0;
    const uint64_t max_blob = fetch_scratch_max_blob_;
    const uint64_t want_bank = ((uint64_t) s_.fetch_scratch * max_blob) & ~uint64_t(255u);
    if (want_bank < max_blob) return;
    const uint64_t min_bank = std::min<uint64_t>(want_bank, uint64_t{4} * max_blob);
    int banks = 0;
    uint64_t bank_bytes = 0;
    if (card_.is_open() || avail >= 2 * want_bank) {   // the drives' region stays allocated
        banks = 2;
        bank_bytes = want_bank;
    } else if (s_.admit_uses == 0 && avail >= 2 * min_bank) {
        banks = 2;
        bank_bytes = (avail / 2) & ~uint64_t(255u);
    } else if (avail >= want_bank) {
        banks = 1;
        bank_bytes = want_bank;
    } else if (avail >= min_bank) {
        banks = 1;
        bank_bytes = avail & ~uint64_t(255u);
    } else {
        return;
    }
    const size_t total_alloc = (size_t) banks * (size_t) bank_bytes;
    bool ev_ok = true;
    for (int i = 0; i < 2; ++i)
        if (cudaEventCreateWithFlags(&fetch_done_ev_[i], cudaEventDisableTiming) != cudaSuccess) ev_ok = false;
    // the scratch is memory the drives can write, kept for the run once it is open
    if (ev_ok && !s_.drive_map.empty() && reads_.is_open() && !card_.is_open()) {
        std::string why_not;
        const uint64_t room = ((uint64_t) total_alloc + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
        if (!card_.open(s_.drive_map, s_.path, s_.fd, room, why_not)) basalt::log::warn(s_.area.c_str(), "file experts go through RAM: %s", why_not.c_str());
        else {
            fill_ev_.assign((size_t) n_layers_, nullptr);
            filling_.assign((size_t) n_layers_, 0);
            bool good = cudaStreamCreateWithFlags(&fill_stream_, cudaStreamNonBlocking) == cudaSuccess;
            for (cudaEvent_t& e : fill_ev_) good = good && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
            if (!good) { (void) cudaGetLastError(); return; }
            basalt::log::info(s_.area.c_str(), "file experts go from the drives to the card: %.0f MiB", (double) room / 1048576.0);
        }
    }
    if (ev_ok && card_.is_open()) {
        banks = 2;
        bank_bytes = std::min<uint64_t>(want_bank, card_.bytes() / 2) / 4096 * 4096;
        fetch_scratch_ = card_.data();
    }
    if (ev_ok && (fetch_scratch_ != nullptr || cudaMalloc(&fetch_scratch_, total_alloc) == cudaSuccess)) {
        fetch_scratch_banks_ = banks;
        fetch_scratch_bank_bytes_ = bank_bytes;
        fetch_scratch_bank_ = 0;
        fetch_scratch_used_ = false;
        fetch_scratch_released_[0] = fetch_scratch_released_[1] = false;
        basalt::log::info(s_.area.c_str(), "fetch scratch: %d banks of %.0f MiB", banks, (double) bank_bytes / 1048576.0);
    } else {
        (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (fetch_done_ev_[i]) {
                cudaEventDestroy(fetch_done_ev_[i]);
                fetch_done_ev_[i] = nullptr;
            }
        }
        fetch_scratch_ = nullptr;
        fetch_scratch_banks_ = 0;
        fetch_scratch_bank_bytes_ = 0;
    }
}

void ExpertTier::close_fetch_scratch() {
    if (fetch_stream_) cudaStreamSynchronize(fetch_stream_);
    for (int i = 0; i < 2; ++i) {
        if (fetch_done_ev_[i]) {
            if (fetch_scratch_released_[i]) cudaEventSynchronize(fetch_done_ev_[i]);
            cudaEventDestroy(fetch_done_ev_[i]);
            fetch_done_ev_[i] = nullptr;
        }
        fetch_scratch_released_[i] = false;
    }
    if (fetch_scratch_) {
        if (!card_.is_open()) cudaFree(fetch_scratch_);
        fetch_scratch_ = nullptr;
    }
    fetch_scratch_banks_ = 0;
    fetch_scratch_bank_bytes_ = 0;
    fetch_scratch_bank_ = 0;
    fetch_scratch_used_ = false;
}

}  // namespace basalt::core
