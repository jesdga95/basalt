// tests/models/qwen4exp/kernels/kv_disk_test_util.hpp - pool, map and selection helpers shared by the kv-disk tests.
//
// `Pools` holds one KV layout: INT8 (int8 codes + fp16 scales, 4 planes, 4096 B per block) or FP16 (raw uint16 K/V,
// 2 planes, no scales), or NVFP4 (2 packed planes with inline scales).
#pragma once

#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace kvtest {

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_stream_disk_parity: %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "cudaMalloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "cudaMemset");
    return p;
}

template <typename T>
void halloc_pair(size_t n, T** out_h, T** out_d) {
    void* h = nullptr;
    void* d = nullptr;
    ck(cudaHostAlloc(&h, n * sizeof(T) + 64, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
    std::memset(h, 0, n * sizeof(T) + 64);
    ck(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
    *out_h = static_cast<T*>(h);
    *out_d = static_cast<T*>(d);
}

struct Pools {
    k::KvHostPools dev{};
    int fmt = k::kKvInt8;
    bool is_host = false;
    int8_t* h_kq = nullptr;
    int8_t* h_vq = nullptr;
    uint16_t* h_ks = nullptr;
    uint16_t* h_vs = nullptr;
    uint16_t* h_kp = nullptr;
    uint16_t* h_vp = nullptr;

    void alloc(int64_t pages, const k::QsaShapes& s, bool host, int64_t ring_blocks = 0, int fmt_ = k::kKvInt8) {
        fmt = fmt_;
        is_host = host;
        const size_t elems = (size_t) pages * (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) s.head_dim;
        if (fmt == k::kKvInt8) {
            const size_t scale_elems = elems / (size_t) k::KV_Q8_GROUP;
            if (host) {
                halloc_pair<int8_t>(elems, &h_kq, &dev.k_q);
                halloc_pair<int8_t>(elems, &h_vq, &dev.v_q);
                halloc_pair<uint16_t>(scale_elems, &h_ks, &dev.k_scale);
                halloc_pair<uint16_t>(scale_elems, &h_vs, &dev.v_scale);
                dev.ring_blocks = ring_blocks;
            } else {
                dev.k_q = dalloc<int8_t>(elems);
                dev.v_q = dalloc<int8_t>(elems);
                dev.k_scale = dalloc<uint16_t>(scale_elems);
                dev.v_scale = dalloc<uint16_t>(scale_elems);
            }
        } else if (fmt == k::kKvQ4) {
            const size_t bytes = (size_t) pages * block_plane_bytes(s);
            if (host) {
                uint8_t *kh, *vh;
                halloc_pair<uint8_t>(bytes, &kh, &dev.k_q4);
                halloc_pair<uint8_t>(bytes, &vh, &dev.v_q4);
                h_kq = reinterpret_cast<int8_t*>(kh);
                h_vq = reinterpret_cast<int8_t*>(vh);
                dev.ring_blocks = ring_blocks;
            } else {
                dev.k_q4 = dalloc<uint8_t>(bytes);
                dev.v_q4 = dalloc<uint8_t>(bytes);
            }
        } else if (host) {
            halloc_pair<uint16_t>(elems, &h_kp, &dev.k_pool);
            halloc_pair<uint16_t>(elems, &h_vp, &dev.v_pool);
            dev.ring_blocks = ring_blocks;
        } else {
            dev.k_pool = dalloc<uint16_t>(elems);
            dev.v_pool = dalloc<uint16_t>(elems);
        }
    }

    void free_all() {
        if (is_host) {
            for (void* p : {(void*) h_kq, (void*) h_vq, (void*) h_ks, (void*) h_vs, (void*) h_kp, (void*) h_vp})
                cudaFreeHost(p);
        } else {
            for (void* p : {(void*) dev.k_q, (void*) dev.v_q, (void*) dev.k_scale, (void*) dev.v_scale,
                            (void*) dev.k_pool, (void*) dev.v_pool, (void*) dev.k_q4, (void*) dev.v_q4})
                cudaFree(p);
        }
        dev = k::KvHostPools{};
        h_kq = h_vq = nullptr;
        h_ks = h_vs = nullptr;
        h_kp = h_vp = nullptr;
    }

    /// Bytes of one block's K (or V) plane: including inline NVFP4 scales.
    size_t block_plane_bytes(const k::QsaShapes& s) const {
        return (size_t) k::kv_disk_half_code_bytes(s, fmt);
    }

    /// FP16 scale elements of one block's K plane (always 0 for FP16).
    size_t block_scale_elems(const k::QsaShapes& s) const {
        if (fmt != k::kKvInt8) return 0;
        return (size_t) s.n_head_kv * (size_t) s.page_size * (size_t) (s.head_dim / k::KV_Q8_GROUP);
    }

    /// Byte views of the K/V planes in the pool (device memory, or mapped host memory when `is_host`).
    int8_t* k_bytes() const { return fmt == k::kKvQ4 ? reinterpret_cast<int8_t*>(dev.k_q4) :
                                     fmt == k::kKvInt8 ? dev.k_q : reinterpret_cast<int8_t*>(dev.k_pool); }
    int8_t* v_bytes() const { return fmt == k::kKvQ4 ? reinterpret_cast<int8_t*>(dev.v_q4) :
                                     fmt == k::kKvInt8 ? dev.v_q : reinterpret_cast<int8_t*>(dev.v_pool); }
    int8_t* h_k_bytes() const { return fmt != k::kKvF16 ? h_kq : reinterpret_cast<int8_t*>(h_kp); }
    int8_t* h_v_bytes() const { return fmt != k::kKvF16 ? h_vq : reinterpret_cast<int8_t*>(h_vp); }

    /// One token's K/V into the paged pool (and the host copy when `host` is given).
    void append_step(const int32_t* table, const int32_t* step, const float* kc, const float* vc,
                     const k::QsaShapes& s, const k::KvHostPools* host) const {
        if (fmt == k::kKvInt8)
            k::kv_append_q8_step(dev.k_q, dev.v_q, dev.k_scale, dev.v_scale, table, step, kc, vc, s, nullptr, host);
        else if (fmt == k::kKvQ4)
            k::kv_append_q4_step(dev.k_q4, dev.v_q4, table, step, kc, vc, s, nullptr, host, true);
        else
            k::kv_append_step(dev.k_pool, dev.v_pool, table, step, kc, vc, s, nullptr, host);
    }

    /// Registers this pool's host ring pointers with the backing store (FP16 passes no scale tables).
    bool register_layer(k::KvDiskBacking& disk, int layer, std::string& err) const {
        if (fmt != k::kKvF16) return disk.register_layer(layer, h_kq, h_vq, h_ks, h_vs, err);
        return disk.register_layer(layer, reinterpret_cast<int8_t*>(h_kp), reinterpret_cast<int8_t*>(h_vp), nullptr,
                                   nullptr, err);
    }

    k::QsaAttnPools attn(const int32_t* table) const {
        k::QsaAttnPools a{};
        a.kv_fp4 = fmt == k::kKvQ4;
        a.k_q4 = dev.k_q4;
        a.v_q4 = dev.v_q4;
        a.k_pool = dev.k_pool;
        a.v_pool = dev.v_pool;
        a.k_q = dev.k_q;
        a.v_q = dev.v_q;
        a.k_scale = dev.k_scale;
        a.v_scale = dev.v_scale;
        a.page_table = table;
        return a;
    }
};

k::KvStreamMap alloc_map(int64_t n_blocks, int64_t n_slots) {
    k::KvStreamMap m{};
    m.page_table = dalloc<int32_t>((size_t) n_blocks);
    m.slot_block = dalloc<int32_t>((size_t) n_slots);
    m.slot_stamp = dalloc<int32_t>((size_t) n_slots);
    m.slot_ref = dalloc<int32_t>((size_t) n_slots);
    m.miss_block = dalloc<int32_t>((size_t) n_slots);
    m.miss_slot = dalloc<int32_t>((size_t) n_slots);
    m.ctl = dalloc<int32_t>(k::kKvCtlInts);
    m.n_blocks = n_blocks;
    m.n_slots = n_slots;
    k::kv_stream_reset(m, nullptr);
    return m;
}

void free_map(k::KvStreamMap& m) {
    cudaFree(m.page_table);
    cudaFree(m.slot_block);
    cudaFree(m.slot_stamp);
    cudaFree(m.slot_ref);
    cudaFree(m.miss_block);
    cudaFree(m.miss_slot);
    cudaFree(m.ctl);
    m = k::KvStreamMap{};
}

}  // namespace kvtest
