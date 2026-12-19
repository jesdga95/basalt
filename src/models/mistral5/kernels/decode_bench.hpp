// src/models/mistral5/kernels/decode_bench.hpp - --bench for the decode grouped expert kernel at the post-#3281 window
// shapes: native_expert_grouped with the Mistral 5 gateless MXFP4 layout (39, 39, 768, 4096), q8_1 activations and the
// squared-ReLU activation, at 1..5 rows (top-10 pairs each, distinct experts per call as the prefill bench spreads them).
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5::decode_bench_detail {
namespace bk = basalt::kernels;

constexpr int kNE = 512, kK = 10, kLT = 768, kF = 4096;
constexpr int kTypeMxfp4 = 39;
constexpr float kCap = 16.f;
constexpr int kMs[] = {1, 2, 3, 4, 5};
constexpr double kBlobBytes = 3342336.0;
constexpr double kActRowBytes = (double) (kLT / 32) * 36.0;   // one q8_1 row of 768 values
constexpr int kMaxRows = 5, kMaxPairs = kMaxRows * kK;

struct DeviceGuard {
    int prev = 0;
    explicit DeviceGuard(int d) {
        if (cudaGetDevice(&prev) != cudaSuccess) throw std::runtime_error("cudaGetDevice failed");
        if (prev != d && cudaSetDevice(d) != cudaSuccess) throw std::runtime_error("cudaSetDevice failed");
    }
    ~DeviceGuard() {
        if (prev >= 0) cudaSetDevice(prev);
    }
};

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float unit() { return (float) ((next() >> 40) & 0xFFFFFFu) / 16777216.0f; }
};

inline void run_decode_grouped_bench() {
    DeviceGuard dev(0);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("cudaStreamCreate failed");

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, kLT, kF);
    bk::native_expert_gateless(L, kCap);
    if (L.bytes != (size_t) kBlobBytes || L.bytes % 17 != 0)
        throw std::runtime_error("expert blob geometry is not 3,342,336 B");

    std::vector<void*> trash;
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed (" + std::to_string(bytes) + " B)");
        trash.push_back(p);
        return p;
    };

    // One blob per distinct expert the largest call reads (the kernel only touches the bytes of the groups it is given).
    const size_t blob_bytes = L.bytes;
    const size_t n_blobs = (size_t) kMaxPairs;
    std::vector<uint8_t> host_blobs(n_blobs * blob_bytes);
    {
        Rng r(0x9e3779b97f4a7c15ull);
        for (size_t o = 0; o < host_blobs.size(); o += 17) {
            host_blobs[o] = (uint8_t) (123 + (r.next() & 3));
            const uint64_t x = r.next();
            std::memcpy(host_blobs.data() + o + 1, &x, 8);
            const uint64_t y = r.next();
            std::memcpy(host_blobs.data() + o + 9, &y, 8);
        }
    }
    uint8_t* d_blobs = (uint8_t*) alloc(n_blobs * blob_bytes);
    if (cudaMemcpy(d_blobs, host_blobs.data(), host_blobs.size(), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy blobs failed");
    host_blobs.clear();
    host_blobs.shrink_to_fit();

    std::vector<unsigned long long> ptr_h((size_t) kMaxPairs);
    for (int g = 0; g < kMaxPairs; ++g)
        ptr_h[(size_t) g] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) g * blob_bytes);
    unsigned long long* d_ptr = (unsigned long long*) alloc((size_t) kMaxPairs * sizeof(unsigned long long));
    if (cudaMemcpy(d_ptr, ptr_h.data(), (size_t) kMaxPairs * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy pointer table failed");

    int32_t* d_start = (int32_t*) alloc((size_t) (kMaxPairs + 2) * sizeof(int32_t));
    int32_t* d_ng = (int32_t*) alloc(sizeof(int32_t));
    int32_t* d_dst = (int32_t*) alloc((size_t) kMaxPairs * sizeof(int32_t));
    int32_t* d_tok = (int32_t*) alloc((size_t) kMaxPairs * sizeof(int32_t));
    float* d_out = (float*) alloc((size_t) kMaxPairs * kLT * sizeof(float));

    const size_t scr_bytes = bk::native_expert_scratch_bytes(L, kMaxPairs);
    void* d_scr = alloc(scr_bytes);

    std::vector<float> lat_h((size_t) kMaxRows * kLT);
    {
        Rng r(0x5eed1234ull);
        for (float& x : lat_h) {
            float v = (r.unit() * 2.f - 1.f) * 6.f;
            if ((r.next() & 127u) == 0) v = 0.f;
            x = v;
        }
    }
    float* d_lat = (float*) alloc(lat_h.size() * sizeof(float));
    uint8_t* d_exq = (uint8_t*) alloc((size_t) kMaxRows * kLT / 32 * 36);
    if (cudaMemcpy(d_lat, lat_h.data(), lat_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy activation failed");
    bk::native_quantize_q8_1(d_lat, d_exq, kLT, kMaxRows, st);
    ck("decode bench quantize");

    auto time_us = [&](auto&& fn, int iters) -> double {
        for (int i = 0; i < 4; ++i) fn();
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("warmup synchronize failed");
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess)
            throw std::runtime_error("cudaEventCreate failed");
        if (cudaEventRecord(e0, st) != cudaSuccess) throw std::runtime_error("cudaEventRecord e0 failed");
        for (int i = 0; i < iters; ++i) fn();
        if (cudaEventRecord(e1, st) != cudaSuccess) throw std::runtime_error("cudaEventRecord e1 failed");
        if (cudaEventSynchronize(e1) != cudaSuccess) throw std::runtime_error("cudaEventSynchronize failed");
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, e0, e1) != cudaSuccess) throw std::runtime_error("cudaEventElapsedTime failed");
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return (double) ms * 1000.0 / iters;
    };

    for (int M : kMs) {
        const int pairs = M * kK;
        const int groups = std::min(pairs, kNE);   // one distinct expert per pair (round-robin across the rows)
        std::vector<int32_t> start_h((size_t) groups + 2, 0), dst_h((size_t) pairs), tok_h((size_t) pairs);
        for (int g = 0; g < groups; ++g) start_h[(size_t) g] = g;
        start_h[(size_t) groups] = pairs;
        for (int e = 0; e < pairs; ++e) {
            dst_h[(size_t) e] = e;
            tok_h[(size_t) e] = e / kK;   // row r's top-10 slots each read row r's q8_1 activation
        }
        int32_t ng_h = groups;
        if (cudaMemcpyAsync(d_start, start_h.data(), ((size_t) groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_dst, dst_h.data(), (size_t) pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_tok, tok_h.data(), (size_t) pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
            cudaMemcpyAsync(d_ng, &ng_h, sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
            throw std::runtime_error("cudaMemcpy plan failed");
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("plan synchronize failed");

        const int iters = M <= 2 ? 200 : 80;
        const double us = time_us(
            [&] {
                bk::native_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, std::min(pairs, kNE), pairs, d_exq, d_scr,
                                          d_out, st);
            },
            iters);
        const double weight_bytes = (double) groups * kBlobBytes;
        const double act_bytes = (double) pairs * kActRowBytes;   // one q8_1 row read per entry
        const double total_bytes = weight_bytes + act_bytes;
        const double bw = total_bytes / (us * 1e3);
        std::printf("DECODE BENCH grouped M=%d groups=%d pairs=%d: %.1f us/call  bw=%.1f GB/s  pct448=%.1f%%  "
                    "bytes=%.0f (weights=%.0f act=%.0f, unique_act_rows=%d)\n",
                    M, groups, pairs, us, bw, 100.0 * bw / 448.0, total_bytes, weight_bytes, act_bytes, M);
    }

    for (void* p : trash) cudaFree(p);
    cudaStreamDestroy(st);
    ck("decode grouped bench");
}

}  // namespace basalt::models::mistral5::decode_bench_detail
