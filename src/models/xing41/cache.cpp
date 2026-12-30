// src/models/xing41/cache.cpp - device allocation and reset of Xing4.1-Flash MLA KV + IndexShare K caches.
#include "models/xing41/cache.hpp"

#include <cuda_runtime.h>

namespace basalt::models::xing41 {

XingCaches::~XingCaches() { free(); }

bool XingCaches::alloc(const Geometry& g, uint64_t context, bool fp8, std::string& err) {
    free();
    layout_ = CacheLayout::from_geo(g, fp8);
    context_ = context;
    if (layout_.n_layers <= 0 || layout_.n_full_idx <= 0 || context == 0) {
        err = "xing41 cache: invalid cache geometry or context";
        return false;
    }

    const uint64_t kv_bytes = layout_.kv_layer_bytes(context);
    const uint64_t idx_bytes = layout_.idx_layer_bytes(context);
    kv_.assign((size_t) layout_.n_layers, nullptr);
    idx_k_.assign((size_t) layout_.n_full_idx, nullptr);

    for (int l = 0; l < layout_.n_layers; ++l) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, (size_t) kv_bytes);
        if (e != cudaSuccess) {
            err = std::string("xing41 cache: failed to allocate MLA KV layer ") + std::to_string(l) + ": " +
                  cudaGetErrorString(e);
            free();
            return false;
        }
        kv_[(size_t) l] = static_cast<uint8_t*>(p);
        total_bytes_ += kv_bytes;
    }

    for (int s = 0; s < layout_.n_full_idx; ++s) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, (size_t) idx_bytes);
        if (e != cudaSuccess) {
            err = std::string("xing41 cache: failed to allocate Indexer K slot ") + std::to_string(s) + ": " +
                  cudaGetErrorString(e);
            free();
            return false;
        }
        idx_k_[(size_t) s] = static_cast<uint8_t*>(p);
        total_bytes_ += idx_bytes;
    }
    return true;
}

void XingCaches::free() {
    for (uint8_t* p : kv_) {
        if (p) cudaFree(p);
    }
    for (uint8_t* p : idx_k_) {
        if (p) cudaFree(p);
    }
    kv_.clear();
    idx_k_.clear();
    total_bytes_ = 0;
    context_ = 0;
}

void XingCaches::reset(void* stream) {
    // MLA KV and IndexShare K caches are strictly causal: every cell [0..pos] is overwritten in full
    // before any attention or indexer kernel reads it, so zeroing gigabytes of VRAM on pos == 0 is unnecessary.
    (void) stream;
}

}  // namespace basalt::models::xing41
