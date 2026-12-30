// src/models/xing41/cache.cpp - elastic PooledKv allocation (VRAM / host NUMA VMM) for Xing4.1-Flash caches.
#include "models/xing41/cache.hpp"

#include <algorithm>

namespace basalt::models::xing41 {

XingCaches::~XingCaches() { free(); }

bool XingCaches::alloc_range(const Geometry& g, int l_begin, int l_end, uint64_t context, bool fp8,
                             const std::vector<uint8_t>& layer_host_vmm, std::string& err) {
    free();
    layout_ = CacheLayout::from_geo(g, fp8);
    context_ = context;
    if (layout_.n_layers <= 0 || layout_.n_full_idx <= 0 || context == 0 ||
        l_begin < 0 || l_end > layout_.n_layers || l_begin >= l_end) {
        err = "xing41 cache: invalid cache geometry, layer range, or context";
        return false;
    }

    const uint64_t kv_row = (uint64_t) layout_.kv_row_bytes();
    const uint64_t idx_row = (uint64_t) layout_.idx_row_bytes();
    const uint64_t kv_bytes = layout_.kv_layer_bytes(context);
    const uint64_t idx_bytes = layout_.idx_layer_bytes(context);
    kv_.assign((size_t) layout_.n_layers, nullptr);
    idx_k_.assign((size_t) layout_.n_full_idx, nullptr);

    for (int l = l_begin; l < l_end; ++l) {
        const bool hv = (l < (int) layer_host_vmm.size()) && (layer_host_vmm[(size_t) l] != 0);
        void* p = pooled_.add(kv_row, (int64_t) context, err, hv);
        if (!p) {
            err = "xing41 cache: failed to reserve MLA KV layer " + std::to_string(l) + ": " + err;
            free();
            return false;
        }
        kv_[(size_t) l] = static_cast<uint8_t*>(p);
        total_bytes_ += kv_bytes;
        (hv ? host_bytes_ : vram_bytes_) += kv_bytes;

        if (g.is_full_indexer(l)) {
            const int s = g.indexer_slot[(size_t) l];
            void* ip = pooled_.add(idx_row, (int64_t) context, err, hv);
            if (!ip) {
                err = "xing41 cache: failed to reserve Indexer K slot " + std::to_string(s) + ": " + err;
                free();
                return false;
            }
            idx_k_[(size_t) s] = static_cast<uint8_t*>(ip);
            total_bytes_ += idx_bytes;
            (hv ? host_bytes_ : vram_bytes_) += idx_bytes;
        }
    }
    return true;
}

bool XingCaches::alloc_mtp(bool host_vmm, std::string& err) {
    if (mtp_kv_ && mtp_idx_k_) return true;
    const uint64_t kv_row = (uint64_t) layout_.kv_row_bytes();
    const uint64_t idx_row = (uint64_t) layout_.idx_row_bytes();
    const uint64_t kv_bytes = layout_.kv_layer_bytes(context_);
    const uint64_t idx_bytes = layout_.idx_layer_bytes(context_);
    void* p_kv = pooled_.add(kv_row, (int64_t) context_, err, host_vmm);
    if (!p_kv) {
        err = "xing41 cache: failed to reserve Layer-45 MTP KV cache: " + err;
        return false;
    }
    void* p_idx = pooled_.add(idx_row, (int64_t) context_, err, host_vmm);
    if (!p_idx) {
        err = "xing41 cache: failed to reserve Layer-45 MTP Indexer cache: " + err;
        return false;
    }
    mtp_kv_ = static_cast<uint8_t*>(p_kv);
    mtp_idx_k_ = static_cast<uint8_t*>(p_idx);
    total_bytes_ += kv_bytes + idx_bytes;
    (host_vmm ? host_bytes_ : vram_bytes_) += kv_bytes + idx_bytes;
    return true;
}

bool XingCaches::back(int64_t positions, core::SharedKvPool& shared, void* stream, bool& refused, std::string& err) {
    if (positions <= 0) return true;
    const int64_t capped = std::min<int64_t>(positions, (int64_t) context_);
    return pooled_.back(capped, shared, stream, refused, err);
}

void XingCaches::trim(int64_t positions, core::SharedKvPool& shared) {
    pooled_.trim(positions, shared);
}

void XingCaches::free() {
    pooled_ = core::PooledKv{};
    kv_.clear();
    idx_k_.clear();
    mtp_kv_ = nullptr;
    mtp_idx_k_ = nullptr;
    total_bytes_ = 0;
    vram_bytes_ = 0;
    host_bytes_ = 0;
    context_ = 0;
}

void XingCaches::reset(void* stream) {
    // MLA KV and IndexShare K caches are strictly causal: every cell [0..pos] is overwritten in full
    // before any attention or indexer kernel reads it.
    (void) stream;
}

}  // namespace basalt::models::xing41
