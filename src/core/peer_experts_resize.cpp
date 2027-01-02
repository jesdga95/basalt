// src/core/peer_experts_resize.cpp - dynamic single-block peer cache resize for Expert Release/Reload.
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

bool PeerExperts::dynamic_release(int64_t keep_slots, std::vector<std::pair<int32_t, int32_t>> lent, int64_t before,
                                  int64_t& released_bytes, std::string& err) {
    int prev = -1;
    (void) cudaGetDevice(&prev);
    (void) cudaSetDevice(device_);
    struct RestoreDevice { int prev; ~RestoreDevice() { if (prev >= 0) (void) cudaSetDevice(prev); } } restore{prev};
        const auto& lay = basalt::kernels::cpu::expert_layout();
        struct Stage { int32_t slot; size_t off; uint64_t bytes; };
        std::vector<Stage> staged;
        std::vector<uint8_t> host;
        if (keep_slots > 0) {
            size_t total = 0;
            for (size_t i = 0; i < res_.size(); ++i) {
                const int32_t slot = res_[i];
                if (slot < 0 || slot >= keep_slots) continue;
                const uint64_t sz = slot >= 0 && (size_t) slot < slot_sizes_.size()
                    ? (uint64_t) slot_sizes_[(size_t) slot] : (uint64_t) lay.blob_size((int) (i / (size_t) n_expert_), (int) (i % (size_t) n_expert_));
                staged.push_back({slot, total, sz});
                total += staged.back().bytes;
            }
            try { host.resize(total); } catch (const std::bad_alloc&) {
                err = "peer experts: not enough host memory to stage resident experts for release";
                for (const auto& [i, slot] : lent) res_[(size_t) i] = slot;
                loaned_ -= lent.size();
                return false;
            }
            for (const Stage& st : staged) {
                const cudaError_t ce = cudaMemcpy(host.data() + st.off, cache_.device_slot(st.slot), (size_t) st.bytes,
                                                  cudaMemcpyDeviceToHost);
                if (ce != cudaSuccess) {
                    err = std::string("peer experts: staging resident expert failed: ") + cudaGetErrorString(ce);
                    for (const auto& [i, slot] : lent) res_[(size_t) i] = slot;
                    loaned_ -= lent.size();
                    return false;
                }
            }
        }
        { const cudaError_t ce = cudaDeviceSynchronize(); if (ce != cudaSuccess) { err = std::string("peer experts: release synchronize failed: ") + cudaGetErrorString(ce); return false; } }
        cache_.close();
        cache_.set_segment_bytes(0);
        if (keep_slots > 0) {
            std::vector<int64_t> prefix(slot_sizes_.begin(), slot_sizes_.begin() + keep_slots);
            if (!cache_.open_sized(prefix, n_layers_, n_expert_, err)) {
                for (const auto& [i, slot] : lent) res_[(size_t) i] = slot;
                loaned_ -= lent.size();
                return false;
            }
            for (const Stage& st : staged) {
                const cudaError_t ce = cudaMemcpy(cache_.device_slot(st.slot), host.data() + st.off, (size_t) st.bytes,
                                                  cudaMemcpyHostToDevice);
                if (ce != cudaSuccess) {
                    err = std::string("peer experts: restoring resident expert failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            slot_sizes_ = std::move(prefix);
        } else {
            slot_sizes_.clear();
        }
        asleep_ = std::move(lent);
        const int64_t after = cache_.mapped_bytes();
        released_bytes = before > after ? before - after : 0;
        asleep_flag_ = after == 0;
        return true;
        return true;
}

bool PeerExperts::dynamic_reload(ExpertSource* source, std::string& err) {
    ExpertSource* relsrc = source != nullptr ? source : src_;
    if (relsrc == nullptr) { err = "peer experts: no source to restore released experts"; return false; }
    struct Stage { int32_t slot; size_t off; uint64_t bytes; };
    std::vector<Stage> staged;
    std::vector<uint8_t> host;
    size_t total = 0;
    for (size_t i = 0; i < res_.size(); ++i) {
        const int32_t slot = res_[i];
        if (slot < 0) continue;
        const uint64_t sz = (size_t) slot < slot_sizes_.size() ? (uint64_t) slot_sizes_[(size_t) slot] : 0;
        if (sz == 0) { err = "peer experts: no slot size for reload staging"; return false; }
        staged.push_back({slot, total, sz});
        total += staged.back().bytes;
    }
    try { host.resize(total); } catch (const std::bad_alloc&) {
        err = "peer experts: not enough host memory to stage resident experts for reload";
        return false;
    }
    for (const Stage& st : staged) {
        const cudaError_t ce = cudaMemcpy(host.data() + st.off, cache_.device_slot(st.slot), (size_t) st.bytes,
                                          cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess) {
            err = std::string("peer experts: staging resident expert failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "peer experts: reload synchronize failed"; return false; }
    cache_.close();
    cache_.set_segment_bytes(0);
    if (!cache_.open_sized(full_slot_sizes_, n_layers_, n_expert_, err)) return false;
    for (const Stage& st : staged) {
        const cudaError_t ce = cudaMemcpy(cache_.device_slot(st.slot), host.data() + st.off, (size_t) st.bytes,
                                          cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = std::string("peer experts: restoring resident expert failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    for (const auto& [i, slot] : asleep_) {
        res_[(size_t) i] = slot;
        const int l = (int) ((size_t) i / (size_t) n_expert_), e = (int) ((size_t) i % (size_t) n_expert_);
        const uint8_t* b = relsrc->blob(l, e);
        if (b == nullptr) { err = "peer experts: a released expert has no source copy to restore"; return false; }
        const uint64_t sz = (size_t) slot < full_slot_sizes_.size() ? (uint64_t) full_slot_sizes_[(size_t) slot] : 0;
        if (!cache_.fill_slot_blocking(slot, b, err, (int64_t) sz)) return false;
    }
    asleep_.clear();
    asleep_flag_ = false;
    slot_sizes_ = full_slot_sizes_;
    loaned_ = 0;
    return true;
}

}  // namespace basalt::core
