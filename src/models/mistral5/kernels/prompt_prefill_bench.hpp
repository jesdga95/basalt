// src/models/mistral5/kernels/prompt_prefill_bench.hpp - --bench for the prompt expert product at the real prefill shape:
// one layer's sorted MXFP4 expert products (the sequence prompt.cpp's expert_products runs: moe_sort, plan_blocks_w4, the
// up product with the squared-ReLU epilogue into MXFP8 H planes, the down product) at 14,856 and 16,384 rows, plus the
// full per-layer prompt sequence (quantize_tokens + product + latent_combine) at 14,856 rows.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5::prefill_bench_detail {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

constexpr int kNE = 512, kK = 10, kH = 768, kF = 4096;
constexpr int kTypeMxfp4 = 39;
constexpr float kCap = 16.f, kEps = 1e-5f;
constexpr int kRows[] = {14856, 16384};
constexpr int kMaxRows = 16384;
constexpr double kBlobBytes = 3342336.0;
constexpr double kFlopPerPair = 12583948.0;
static_assert(kF % 16 == 0, "act_bytes packs scales 16-byte aligned after codes only when cols is 16-aligned");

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

uint64_t fnv1a64(const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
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

inline void run_prompt_prefill_bench() {
    DeviceGuard dev(0);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("cudaStreamCreate failed");

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, kH, kF);
    bk::native_expert_gateless(L, kCap);
    if (L.bytes != (size_t) kBlobBytes || L.bytes % 17 != 0)
        throw std::runtime_error("expert blob geometry is not 3,342,336 B");

    // --- synthetic MXFP4 expert blobs (same layout as the release: [up | down], 512 experts) -----------------------
    const size_t blob_bytes = L.bytes;
    const size_t blob_total = (size_t) kNE * blob_bytes;
    std::vector<uint8_t> host_blobs(blob_total);
    {
        Rng r(0x9e3779b97f4a7c15ull);
        for (size_t o = 0; o < blob_total; o += 17) {
            host_blobs[o] = (uint8_t) (123 + (r.next() & 3));
            const uint64_t x = r.next();
            std::memcpy(host_blobs.data() + o + 1, &x, 8);
            const uint64_t y = r.next();
            std::memcpy(host_blobs.data() + o + 9, &y, 8);
        }
    }

    std::vector<void*> trash;
    auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess)
            throw std::runtime_error("cudaMalloc failed (" + std::to_string(bytes) + " B)");
        trash.push_back(p);
        return p;
    };

    uint8_t* d_blobs = (uint8_t*) alloc(blob_total);
    if (cudaMemcpy(d_blobs, host_blobs.data(), blob_total, cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy blobs failed");
    host_blobs.clear();
    host_blobs.shrink_to_fit();

    std::vector<unsigned long long> up_h((size_t) kNE), dn_h((size_t) kNE);
    for (int e = 0; e < kNE; ++e) {
        up_h[(size_t) e] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) e * blob_bytes);
        dn_h[(size_t) e] = up_h[(size_t) e] + (unsigned long long) L.down_off;
    }
    unsigned long long* d_up = (unsigned long long*) alloc((size_t) kNE * sizeof(unsigned long long));
    unsigned long long* d_dn = (unsigned long long*) alloc((size_t) kNE * sizeof(unsigned long long));
    if (cudaMemcpy(d_up, up_h.data(), (size_t) kNE * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_dn, dn_h.data(), (size_t) kNE * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy tables failed");

    // --- deterministic inputs at the largest chunk: uniform distinct top-10 over 512 experts ------------------------
    const int max_pairs = kMaxRows * kK;
    std::vector<float> lat_h((size_t) kMaxRows * kH), rw_h((size_t) kMaxRows * kK), norm_h((size_t) kH);
    std::vector<int32_t> ids_h((size_t) kMaxRows * kK);
    {
        Rng r(0x5eed1234ull);
        for (size_t i = 0; i < lat_h.size(); ++i) {
            float v = (r.unit() * 2.f - 1.f) * 6.f;
            if ((r.next() & 127u) == 0) v = 0.f;
            lat_h[i] = v;
        }
        for (int row = 0; row < kMaxRows; ++row) {
            int chosen[kK];
            for (int j = 0; j < kK; ++j) {
                int e = 0;
                bool dup = true;
                while (dup) {
                    e = (int) (r.next() % (uint64_t) kNE);
                    dup = false;
                    for (int i = 0; i < j; ++i) dup = dup || chosen[i] == e;
                }
                chosen[j] = e;
                ids_h[(size_t) row * kK + j] = e;
                rw_h[(size_t) row * kK + j] = 0.02f + 0.5f * r.unit();
            }
        }
        for (float& x : norm_h) x = 0.5f + r.unit();
    }
    int covered[kMaxRows > 0 ? 2 : 1] = {};
    {
        for (int si = 0; si < 2; ++si) {
            bool seen[kNE] = {};
            for (int i = 0; i < kRows[si] * kK; ++i) seen[ids_h[(size_t) i]] = true;
            int c = 0;
            for (int e = 0; e < kNE; ++e) c += seen[e];
            covered[si] = c;
        }
    }

    float* d_lat = (float*) alloc(lat_h.size() * sizeof(float));
    int32_t* d_ids = (int32_t*) alloc(ids_h.size() * sizeof(int32_t));
    float* d_rw = (float*) alloc(rw_h.size() * sizeof(float));
    float* d_norm = (float*) alloc(norm_h.size() * sizeof(float));
    if (cudaMemcpy(d_lat, lat_h.data(), lat_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_ids, ids_h.data(), ids_h.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_rw, rw_h.data(), rw_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_norm, norm_h.data(), norm_h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
        throw std::runtime_error("cudaMemcpy inputs failed");

    // --- the prompt path's product workspace (sized to 16,384 rows x top-10) ----------------------------------------
    void* sort_scr = alloc(bk::moe_sort_scratch(max_pairs, kNE));
    int32_t* bounds = (int32_t*) alloc((size_t) (kNE + 1) * sizeof(int32_t));
    int32_t* tok = (int32_t*) alloc((size_t) max_pairs * sizeof(int32_t));
    int32_t* dst = (int32_t*) alloc((size_t) max_pairs * sizeof(int32_t));
    int32_t* exp_sorted = (int32_t*) alloc((size_t) max_pairs * sizeof(int32_t));
    int32_t* blk = (int32_t*) alloc((size_t) (kNE + 1) * sizeof(int32_t));
    void* xq_h = alloc(mx::act_bytes(max_pairs, kF));
    void* xq_lat = alloc(mx::act_bytes(kMaxRows, kH));
    float* d_out = (float*) alloc((size_t) max_pairs * kH * sizeof(float));
    float* d_comb = (float*) alloc((size_t) kMaxRows * kH * sizeof(float));

    auto product_sort = [&](int rows) {
        bk::moe_sort(d_ids, rows, kK, kNE, sort_scr, bounds, tok, dst, exp_sorted, st);
        mx::plan_blocks_w4(bounds, kNE, blk, st);
    };
    auto product_up = [&](int rows) {
        const int64_t pairs = (int64_t) rows * kK;
        mx::Product up;   // W4A8, the up product with the squared-ReLU epilogue writing H's MXFP8 planes
        up.blobs = d_up;
        up.w_rows = kF;
        up.w_cols = kH;
        up.n = kNE;
        up.act = xq_lat;
        up.act_rows = rows;
        up.bounds = bounds;
        up.blk_off = blk;
        up.blocks = mx::max_blocks_w4(pairs, kNE);
        up.ids = tok;
        up.w_mxfp4 = true;
        up.relu2_act = xq_h;
        up.relu2_rows = pairs;
        up.relu2_cap = kCap;
        mx::run(up, st);
    };
    auto product_dn = [&](int rows) {
        const int64_t pairs = (int64_t) rows * kK;
        mx::Product dn;   // the down product reads H's planes and scatters FP32 rows to pair = row * k + slot
        dn.blobs = d_dn;
        dn.w_rows = kH;
        dn.w_cols = kF;
        dn.n = kNE;
        dn.act = xq_h;
        dn.act_rows = pairs;
        dn.bounds = bounds;
        dn.blk_off = blk;
        dn.blocks = mx::max_blocks_w4(pairs, kNE);
        dn.dst_ids = dst;
        dn.dst = d_out;
        dn.ld_dst = kH;
        dn.w_mxfp4 = true;
        mx::run(dn, st);
    };
    auto product = [&](int rows) {
        product_sort(rows);
        product_up(rows);
        product_dn(rows);
    };

    auto full_sequence = [&](int rows) {
        mx::quantize_tokens(d_lat, rows, kH, kH, xq_lat, st);
        product(rows);
        latent_combine(d_out, d_rw, rows, kK, kH, d_norm, kEps, d_comb, st);
    };

    auto time_us = [&](auto&& fn, int iters) -> double {
        for (int i = 0; i < 3; ++i) fn();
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

    constexpr int kIters = 10;
    double product_us[2] = {};
    for (int si = 0; si < 2; ++si) {
        const int rows = kRows[si];
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("synchronize failed");
        mx::quantize_tokens(d_lat, rows, kH, kH, xq_lat, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) throw std::runtime_error("quantize synchronize failed");

        const double pairs = (double) rows * kK;
        const double sort_us = time_us([&] { product_sort(rows); }, kIters);
        const double up_us = time_us([&] { product_up(rows); }, kIters);
        const double dn_us = time_us([&] { product_dn(rows); }, kIters);
        const double side_flops = 2.0 * kF * kH * pairs;
        std::printf("PREFILL BENCH sort+plan rows=%d: %.1f us/call\n", rows, sort_us);
        std::printf("PREFILL BENCH up rows=%d: %.1f us/call  tflops=%.1f\n", rows, up_us, side_flops / (up_us * 1e6));
        std::printf("PREFILL BENCH down rows=%d: %.1f us/call  tflops=%.1f\n", rows, dn_us, side_flops / (dn_us * 1e6));
        product_us[si] = time_us([&] { product(rows); }, kIters);
        const double weight_bytes = (double) covered[si] * kBlobBytes;
        // Logical activation traffic: xq_lat gathered per pair, H planes written and read, out written.
        const double act_bytes = pairs * ((double) kH * 33.0 / 32.0 + 2.0 * (double) kF * 33.0 / 32.0 +
                                          (double) kH * sizeof(float));
        const double total_bytes = weight_bytes + act_bytes;
        const double weight_bw = weight_bytes / (product_us[si] * 1e3);
        const double total_bw = total_bytes / (product_us[si] * 1e3);
        const double tflops = kFlopPerPair * pairs / (product_us[si] * 1e6);
        std::printf("PREFILL BENCH product rows=%d covered=%d pairs=%.0f: %.1f us/call  weight_bw=%.1f GB/s  "
                    "total_bw=%.1f GB/s  tflops=%.1f\n",
                    rows, covered[si], pairs, product_us[si], weight_bw, total_bw, tflops);
        std::printf("PREFILL BENCH   (product includes sort+plan: %.1f us)\n", sort_us);
        std::printf("PREFILL BENCH   weights=%.0f B act=%.0f B total=%.0f B  weight_floor@448GBps=%.1f us\n",
                    weight_bytes, act_bytes, total_bytes, weight_bytes / 448.0 / 1e3);
        {
            std::vector<int> hist(kNE, 0);
            for (int i = 0; i < rows * kK; ++i) ++hist[(size_t) ids_h[(size_t) i]];
            int64_t blocks = 0;
            for (int c : hist) blocks += (c + mx::kBlockTokensW4 - 1) / mx::kBlockTokensW4;
            const double logical_weight_bytes = (double) blocks * kBlobBytes;
            std::printf("PREFILL BENCH   blocks=%lld logical_weights=%.0f B (%.2fx unique) logical_weight_bw=%.1f GB/s\n",
                        (long long) blocks, logical_weight_bytes, (double) blocks / covered[si],
                        logical_weight_bytes / (product_us[si] * 1e3));
        }
        {
            const size_t xh_bytes = mx::act_bytes((int64_t) pairs, kF);
            std::vector<uint8_t> xh_h(xh_bytes);
            std::vector<float> out_h((size_t) pairs * kH);
            if (cudaMemcpy(xh_h.data(), xq_h, xh_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(out_h.data(), d_out, out_h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                throw std::runtime_error("bitref copy failed");
            std::printf("PREFILL BENCH bitref rows=%d xqh=%016llx out=%016llx\n", rows,
                        (unsigned long long) fnv1a64(xh_h.data(), xh_h.size()),
                        (unsigned long long) fnv1a64(out_h.data(), out_h.size() * sizeof(float)));
        }
    }

    const double seq_us = time_us([&] { full_sequence(14856); }, kIters);
    std::printf("PREFILL BENCH full sequence (quantize_tokens + product + latent_combine) rows=14856: %.1f us/call\n",
                seq_us);

    for (void* p : trash) cudaFree(p);
    cudaStreamDestroy(st);
    ck("prompt prefill bench");
}

}  // namespace basalt::models::mistral5::prefill_bench_detail
