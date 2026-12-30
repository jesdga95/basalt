// src/models/xing41/cache.hpp - elastic per-session MLA KV & IndexShare K caches backed by core::PooledKv (VRAM or host VMM).
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::xing41 {

/// Pure geometry sizing helper (CPU-only safe).
struct CacheLayout {
    int n_layers = 0;
    int n_full_idx = 0;
    int kv_lora = 512;
    int qk_rope = 64;
    int idx_dim = 128;
    bool fp8 = true;

    static CacheLayout from_geo(const Geometry& g, bool fp8) {
        CacheLayout l;
        l.n_layers = g.n_layers;
        l.n_full_idx = g.num_full_indexers();
        l.kv_lora = g.kv_lora;
        l.qk_rope = g.qk_rope;
        l.idx_dim = g.idx_dim;
        l.fp8 = fp8;
        return l;
    }

    size_t kv_row_bytes() const {
        return fp8 ? (size_t) kDsaFp8RowBytes : (size_t) (kv_lora + qk_rope) * sizeof(uint16_t);
    }

    size_t idx_row_bytes() const {
        return fp8 ? (size_t) kIdxFp4RowBytes : (size_t) idx_dim * sizeof(uint16_t);
    }

    uint64_t kv_layer_bytes(uint64_t context) const { return context * (uint64_t) kv_row_bytes(); }
    uint64_t idx_layer_bytes(uint64_t context) const { return context * (uint64_t) idx_row_bytes(); }

    uint64_t total_bytes(uint64_t context) const {
        return (uint64_t) n_layers * kv_layer_bytes(context) + (uint64_t) n_full_idx * idx_layer_bytes(context);
    }

    uint64_t range_bytes(const Geometry& g, int l_begin, int l_end, uint64_t context,
                         const std::vector<uint8_t>* host_vmm = nullptr) const {
        uint64_t total = 0;
        for (int l = l_begin; l < l_end; ++l) {
            if (host_vmm && l < (int) host_vmm->size() && (*host_vmm)[(size_t) l]) continue;
            total += kv_layer_bytes(context);
            if (g.is_full_indexer(l)) total += idx_layer_bytes(context);
        }
        return total;
    }
    uint64_t mtp_bytes(uint64_t context) const { return kv_layer_bytes(context) + idx_layer_bytes(context); }
};

/// Owns per-layer compressed MLA KV buffers and IndexShare full-indexer K buffers on one card's device.
/// Uses core::PooledKv so virtual addresses stay fixed (graph-safe) while physical pages map lazily in VRAM
/// or NVIDIA Host NUMA VMM (`--kv-resident host|auto`) and unmap cleanly on `trim(0)`.
class XingCaches {
public:
    XingCaches() = default;
    ~XingCaches();

    XingCaches(const XingCaches&) = delete;
    XingCaches& operator=(const XingCaches&) = delete;

    bool alloc(const Geometry& g, uint64_t context, bool fp8, std::string& err) {
        return alloc_range(g, 0, g.n_layers, context, fp8, {}, err);
    }
    bool alloc_range(const Geometry& g, int l_begin, int l_end, uint64_t context, bool fp8,
                     const std::vector<uint8_t>& layer_host_vmm, std::string& err);
    bool alloc_mtp(bool host_vmm, std::string& err);
    bool back(int64_t positions, core::SharedKvPool& shared, void* stream, bool& refused, std::string& err);
    void trim(int64_t positions, core::SharedKvPool& shared);
    void free();
    void reset(void* stream);

    uint8_t* kv(int layer) const { return kv_[(size_t) layer]; }
    uint8_t* idx_k(int full_slot) const { return idx_k_[(size_t) full_slot]; }
    uint8_t* mtp_kv() const { return mtp_kv_; }
    uint8_t* mtp_idx_k() const { return mtp_idx_k_; }

    const CacheLayout& layout() const { return layout_; }
    uint64_t context() const { return context_; }
    uint64_t bytes() const { return total_bytes_; }
    uint64_t vram_reserved_bytes() const { return vram_bytes_; }
    uint64_t host_reserved_bytes() const { return host_bytes_; }
    uint64_t device_backing() const { return pooled_.device_backing(); }
    uint64_t backing() const { return pooled_.backing(); }
    uint64_t growth(int64_t positions) const { return pooled_.growth(positions); }
    uint64_t pool_held() const { return pooled_.pool_held(); }
    int64_t backed() const { return pooled_.backed(); }
    int fits_after(int64_t positions, const core::SharedKvPool& shared, const XingCaches& freed) const {
        return pooled_.fits_after(positions, shared, freed.pooled_);
    }
    bool host_out_of_memory() const { return pooled_.host_out_of_memory(); }
    bool fp8() const { return layout_.fp8; }

private:
    CacheLayout layout_{};
    uint64_t context_ = 0;
    uint64_t total_bytes_ = 0;
    uint64_t vram_bytes_ = 0;
    uint64_t host_bytes_ = 0;
    core::PooledKv pooled_;
    std::vector<uint8_t*> kv_;
    std::vector<uint8_t*> idx_k_;
    uint8_t* mtp_kv_ = nullptr;
    uint8_t* mtp_idx_k_ = nullptr;
};

}  // namespace basalt::models::xing41
