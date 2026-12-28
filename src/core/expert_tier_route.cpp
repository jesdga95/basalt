// src/core/expert_tier_route.cpp - what the routers on the cards see of the tier: the tables of the experts it holds, published before a window.
#include "basalt/core/expert_tier.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "../kernels/cpu/sectors/async.hpp"

#include <cstdlib>
#include <mutex>
#include <cstring>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

bool ExpertTier::held(int layer, int e) const {
    return res_[(size_t) layer * n_expert_ + e] >= 0 || peer_blob(layer, e) != nullptr;
}

// The lossy routing flags' table, counters and zero row, once the slots are placed; off when every expert is held.
bool ExpertTier::open_route(std::string& err) {
    if (s_.route_tail_skip <= 0 && s_.route_prior <= 0.0f) return true;
    bool all = true;
    for (int l = 0; all && l < n_layers_; ++l)
        for (int e = 0; all && e < n_expert_; ++e) all = held(l, e);
    if (all) {
        if (s_.route_tail_skip > 0) basalt::log::info(s_.area.c_str(), "route-tail-skip is off: every expert is held by a GPU");
        if (s_.route_prior > 0.0f) basalt::log::info(s_.area.c_str(), "route-prior is off: every expert is held by a GPU");
        return true;
    }
    const size_t n = (size_t) n_layers_ * n_expert_;
    // lab: 12 words more: the thresholds and rows of set_care, the factors of set_row_waits, read on the card (a window's recorded graph would keep a kernel's own arguments for good)
    if (cudaMalloc((void**) &held_dev_, (n + 12) * 4) != cudaSuccess || cudaHostAlloc((void**) &held_pin_, (n + 12) * 4, cudaHostAllocPortable) != cudaSuccess ||
        cudaMalloc((void**) &route_counts_, 8 * 8) != cudaSuccess || cudaMemset(route_counts_, 0, 8 * 8) != cudaSuccess ||
        cudaMalloc((void**) &zero_row_, (size_t) s_.n_embd * 4) != cudaSuccess || cudaMemset(zero_row_, 0, (size_t) s_.n_embd * 4) != cudaSuccess ||
        cudaMemset(held_dev_, 0xff, n * 4) != cudaSuccess || cudaEventCreateWithFlags(&held_ev_, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = s_.name + ": cannot allocate the lossy routing flags' tables";
        return false;
    }
    held_pub_.assign(n, -1);
    if (lab_plan() && peers_.empty() && !any_per_expert()) {
        if (cudaMalloc((void**) &addr_dev_, n * 8) != cudaSuccess || cudaHostAlloc((void**) &addr_pin_, n * 8, cudaHostAllocPortable) != cudaSuccess ||
            cudaMemset(addr_dev_, 0, n * 8) != cudaSuccess) {
            cudaGetLastError();
            err = s_.name + ": cannot allocate the experts' addresses";
            return false;
        }
        slot_pub_.assign(n, -1);
    }
    route_tail_skip_ = s_.route_tail_skip;
    route_prior_ = s_.route_prior;
    return true;
}

void ExpertTier::publish_held(cudaStream_t stream) {
    if (held_dev_ == nullptr) return;
    cudaEventSynchronize(held_ev_);   // the last publish's copies have read the staging
    static const bool counts = std::getenv("LAB_AUTO") != nullptr;
    if (counts && counts_pin_ == nullptr && route_counts_ != nullptr && cudaHostAlloc((void**) &counts_pin_, 64, cudaHostAllocPortable) == cudaSuccess) std::memset(counts_pin_, 0, 64);
    if (counts_pin_ != nullptr) {
        const unsigned long long rows = (counts_pin_[0] - counts_was_[0]) / (unsigned long long) std::max(s_.top_k, 1), quick = counts_pin_[7] - counts_was_[7];
        if (counts_pin_[0] >= counts_was_[0] && counts_pin_[7] >= counts_was_[7] && rows > 0) {
            const double q = 1e-6 * (double) quick / (double) rows;
            quick_lost_ = quick_lost_ < 0.0 ? q : quick_lost_ + 0.1 * (q - quick_lost_);
        }
        std::memcpy(counts_was_, counts_pin_, 64);
        cudaMemcpyAsync(counts_pin_, route_counts_, 64, cudaMemcpyDeviceToHost, stream);   // the windows until now; read at the next one's start
    }
    if (addr_dev_ != nullptr && lands_late()) {   // lab: whatever has landed counts from this window on
        size_t still = 0;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const Pending p = pending_[i];
            if (cudaEventQuery(events_[(size_t) p.event]) == cudaSuccess) apply(p);
            else pending_[still++] = p;
        }
        pending_.resize(still);
    }
    const size_t ne = (size_t) n_expert_;
    static const bool ram_counts = std::getenv("LAB_HELD_RAM") != nullptr;
    const bool flat = peers_.empty();
    if (flat) {   // lab: one card's tier: the whole table in one pass and one copy (30 KB)
        const size_t n = (size_t) n_layers_ * ne;
        const int32_t *const res = res_.data(), *const ram = ram_idx_.data();
        int32_t *const pin = held_pin_, *const pub = held_pub_.data();
        const int32_t in_ram = ram_counts && reads_.is_open() ? 1 : -1;
        int32_t differs = 0;
        for (size_t i = 0; i < n; ++i) {
            const int32_t v = res[i] >= 0 ? 0 : ram[i] >= 0 ? in_ram : -1;
            differs |= v ^ pub[i];
            pin[i] = pub[i] = v;
        }
        if (differs != 0) cudaMemcpyAsync(held_dev_, held_pin_, n * 4, cudaMemcpyHostToDevice, stream);
        if (addr_dev_ != nullptr) {
            int32_t moved = 0;
            for (size_t i = 0; i < n; ++i) moved |= res[i] ^ slot_pub_[i];
            if (moved != 0) {
                for (size_t i = 0; i < n; ++i) slot_pub_[i] = res[i], addr_pin_[i] = res[i] >= 0 ? (unsigned long long) slot_ptr(res[i]) : 0ull;
                cudaMemcpyAsync(addr_dev_, addr_pin_, n * 8, cudaMemcpyHostToDevice, stream);
            }
        }
    }
    for (int l = 0; !flat && l < n_layers_;) {
        // a run of layers that changed goes out in one copy
        const auto changed = [&](int layer) {
            bool c = false;
            int32_t* pin = held_pin_ + (size_t) layer * ne;
            int32_t* pub = held_pub_.data() + (size_t) layer * ne;
            for (int e = 0; e < n_expert_; ++e) {
                // lab: LAB_HELD_RAM=1: with the file as the last tier an expert in RAM counts as held too, so the lossy flags only
                // steer around experts that would have to be read from the drive
                static const bool ram_too = std::getenv("LAB_HELD_RAM") != nullptr;
                const int32_t v = held(layer, e) ? 0 : ram_too && reads_.is_open() && ram_idx_[(size_t) layer * ne + e] >= 0 ? 1 : -1;
                c |= v != pub[e];
                pin[e] = pub[e] = v;
            }
            return c;
        };
        if (!changed(l)) {
            ++l;
            continue;
        }
        int hi = l + 1;
        while (hi < n_layers_ && changed(hi)) ++hi;
        cudaMemcpyAsync(held_dev_ + (size_t) l * ne, held_pin_ + (size_t) l * ne, (size_t) (hi - l) * ne * 4, cudaMemcpyHostToDevice, stream);
        l = hi + 1;   // layer hi was checked (and is unchanged, or past the end)
    }
    if (care_fast_ >= 0.0f) {
        const size_t at = (size_t) n_layers_ * ne;
        std::memcpy(held_pin_ + at, &care_fast_, 4), std::memcpy(held_pin_ + at + 1, &care_slow_, 4), std::memcpy(held_pin_ + at + 2, &care_rows_, 4);
        held_pin_[at + 3] = quick_ ? 1 : 0;
        std::memcpy(held_pin_ + at + 4, row_waits_, 32);
        cudaMemcpyAsync(held_dev_ + at, held_pin_ + at, by_row() ? 48 : 16, cudaMemcpyHostToDevice, stream);
    }
    cudaEventRecord(held_ev_, stream);
}

kernels::ResidentTabs ExpertTier::held_tabs(int layer) const {
    kernels::ResidentTabs t;
    if (held_dev_ != nullptr) t.add(held_dev_ + (size_t) layer * n_expert_);
    static const float ram = std::getenv("LAB_RAM_SHARE") != nullptr ? (float) std::atof(std::getenv("LAB_RAM_SHARE")) : 1.f;   // lab
    t.ram = ram;
    // lab: LAB_WAIT=x[,x...]: a missing expert is waited for from this part of its token's weight on (one for all layers, or one
    // for each layer of the model); with --route-tail-skip on
    static const std::vector<float> wait = [] {
        std::vector<float> v;
        for (const char* p = std::getenv("LAB_WAIT"); p != nullptr && *p != 0;) {
            char* end = nullptr;
            v.push_back(std::strtof(p, &end));
            p = *end == ',' ? end + 1 : nullptr;
        }
        return v;
    }();
    static const float wait_ram = std::getenv("LAB_WAIT_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_WAIT_RAM")) : 0.f;   // lab: the same for experts in RAM
    t.wait_ram = wait_ram;
    static const float care_ram = std::getenv("LAB_CARE_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_CARE_RAM")) : 0.f;   // lab: ... in the rows with care (LAB_CARE_IDS), where otherwise all of RAM's count
    t.care_ram = care_ram;
    static const int ram_most = std::getenv("LAB_RAM_MOST") != nullptr ? std::atoi(std::getenv("LAB_RAM_MOST")) : 0;   // lab: with LAB_RAM_UNDER=part
    static const float ram_under = std::getenv("LAB_RAM_UNDER") != nullptr ? (float) std::atof(std::getenv("LAB_RAM_UNDER")) : 0.f;
    t.ram_most = ram_most, t.ram_under = ram_under;
    static const float card_under = std::getenv("LAB_CARD_UNDER") != nullptr ? (float) std::atof(std::getenv("LAB_CARD_UNDER")) : 0.f;
    t.card_under = card_under;
    static const float wait_draft = std::getenv("LAB_WAIT_DRAFT") != nullptr ? (float) std::atof(std::getenv("LAB_WAIT_DRAFT")) : 0.f;   // lab: for the drafts' rows (1: they never wait)
    t.wait_draft = wait_draft;
    if (!wait.empty()) t.wait = wait[std::min(wait.size() - 1, (size_t) (std::max(s_.profile_layer_lo, 0) + layer))];
    static const bool auto_on = std::getenv("LAB_AUTO") != nullptr;
    static const float ram_calm = std::getenv("LAB_AUTO_RAM") != nullptr ? (float) std::atof(std::getenv("LAB_AUTO_RAM")) : 0.12f;
    if (auto_on && !wait.empty()) t.ram_calm = ram_calm, t.quick_wait = t.wait;
    if (care_fast_ >= 0.0f && held_dev_ != nullptr) t.wait = 1.0f, t.wait_draft = 0.0f, t.live = held_dev_ + (size_t) n_layers_ * n_expert_, t.by_row = by_row(), t.heavy = see_learns() ? 0.2f : 0.0f;
    return t;
}

}  // namespace basalt::core
