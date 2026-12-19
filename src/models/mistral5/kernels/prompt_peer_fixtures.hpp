// Input data and device storage for the peer prompt parity checks.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/platform/file.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/prompt_peer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fstream>
#include <memory>
#include "basalt/platform/system.hpp"
#include <vector>
using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
namespace core = basalt::core;

namespace {

constexpr int H = 768, FF = 4096, K = 10, NE = 512, NL = 2;
constexpr int kMaxRows = 16384, kTypeMxfp4 = 39;
constexpr float kCap = 16.f, kEps = 1e-5f;
int g_fail = 0;

#define CK(x)                                                                                                           \
    do {                                                                                                                \
        const cudaError_t e_ = (x);                                                                                     \
        if (e_ != cudaSuccess) {                                                                                        \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                        \
            std::exit(1);                                                                                               \
        }                                                                                                               \
    } while (0)

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}

struct Dev {
    int prev = 0;
    explicit Dev(int d) {
        cudaGetDevice(&prev);
        if (prev != d) CK(cudaSetDevice(d));
    }
    ~Dev() {
        if (prev >= 0) cudaSetDevice(prev);
    }
};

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

bool bits_equal(const float* a, const float* b, size_t n, const char* what) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x = 0, y = 0;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) {
            std::printf("FAIL: %s differs at %zu (0x%08x vs 0x%08x)\n", what, i, x, y);
            return false;
        }
    }
    return true;
}

Geometry make_geometry() {
    Geometry g{};
    g.n_embd = 3072;
    g.n_latent = H;
    g.n_ff_exp = FF;
    g.n_expert = NE;
    g.n_used = K;
    g.n_moe = NL;
    g.clamp = kCap;
    g.rms_eps = kEps;
    return g;
}

size_t field_sum(const PeerScratch& s) {
    return (size_t) (s.sort_bytes + s.bounds_bytes + s.blk_bytes + s.tok_bytes + s.dst_bytes + s.exp_bytes + s.ids_bytes +
                     s.rw_bytes + s.xq_h_bytes + s.xq_lat_bytes + s.out_bytes + s.lat_in_bytes + s.comb_bytes + s.norm_bytes +
                     s.up_tab_bytes + s.dn_tab_bytes);
}

void test_ladder_and_fields(const Geometry& g) {
    static const int ladder[] = {3072, 1536, 768, 384, 192, 96, 64};
    for (int i = 0; i < 7; ++i) {
        const uint64_t need = peer_scratch_bytes(g, ladder[i]);
        char msg[128];
        std::snprintf(msg, sizeof msg, "ladder fits %d rows", ladder[i]);
        expect(peer_block_rows(need, g) == ladder[i], msg);
        std::snprintf(msg, sizeof msg, "ladder just below %d rows", ladder[i]);
        expect(peer_block_rows(need - 1, g) == (i + 1 < 7 ? ladder[i + 1] : 0), msg);
    }
    expect(peer_block_rows(0, g) == 0, "ladder empty");
    PeerScratch s{};
    std::string err;
    Dev d(0);
    expect(peer_scratch_alloc(s, g, 64, err), "scratch alloc 64");
    expect(s.bytes == peer_scratch_bytes(g, 64), "scratch bytes match peer_scratch_bytes");
    expect(field_sum(s) == s.bytes, "scratch bytes are the sum of its fields");
    expect(s.block && s.sort_scr && s.bounds && s.blk && s.tok && s.dst && s.exp && s.ids && s.rw && s.xq_h && s.xq_lat &&
               s.out && s.lat_in && s.comb && s.lat_norm && s.up_tab && s.dn_tab,
           "scratch fields are set");
    peer_scratch_free(s);
    std::printf("ladder and scratch fields: ok\n");
}

struct DeviceBufs {
    int dev = -1;
    uint8_t* blobs = nullptr;
    unsigned long long* tables = nullptr;   // [NL][2][NE]: up, dn for each layer
    float *lat = nullptr, *rw = nullptr, *comb = nullptr, *norm = nullptr;
    int32_t* ids = nullptr;
    std::vector<unsigned long long> up[NL], dn[NL];
};

struct BlobSet {
    std::vector<uint8_t> data;
    uint64_t layer_off[NL] = {};
    uint64_t stride = 0;
    uint64_t blob_bytes = 0;
    size_t down_off = 0;
};

BlobSet make_blobs() {
    const bk::NativeExpertLayout L = [] {
        bk::NativeExpertLayout x = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, H, FF);
        bk::native_expert_gateless(x, kCap);
        return x;
    }();
    expect(L.bytes == (uint64_t) FF * (H / 32) * 17 + (uint64_t) H * (FF / 32) * 17, "expert blob geometry");
    BlobSet b{};
    b.blob_bytes = L.bytes;
    b.down_off = L.down_off;
    b.stride = (L.bytes + 255) / 256 * 256;
    b.layer_off[0] = 0;
    b.layer_off[1] = (uint64_t) NE * b.stride + 4096;   // distinct offset for the second layer
    const uint64_t total = b.layer_off[NL - 1] + (uint64_t) NE * b.stride + 4096;
    b.data.assign((size_t) total, 0);
    for (int l = 0; l < NL; ++l) {
        for (int e = 0; e < NE; ++e) {
            uint8_t* p = b.data.data() + b.layer_off[l] + (uint64_t) e * b.stride;
            Rng r(0x9e3779b97f4a7c15ull * (uint64_t) ((l * NE + e) + 1) + 17u);
            for (size_t o = 0; o < L.bytes; o += 17) {
                p[o] = (uint8_t) (123 + (r.next() & 3));
                const uint64_t x = r.next();
                std::memcpy(p + o + 1, &x, 8);
                const uint64_t y = r.next();
                std::memcpy(p + o + 9, &y, 8);
            }
        }
    }
    return b;
}

void init_device(DeviceBufs& d, int dev, const BlobSet& b, const std::vector<float>& norm_h, size_t blob_total) {
    d.dev = dev;
    Dev gd(dev);
    CK(cudaMalloc(&d.blobs, blob_total));
    CK(cudaMemcpy(d.blobs, b.data.data(), blob_total, cudaMemcpyHostToDevice));
    for (int l = 0; l < NL; ++l) {
        d.up[l].resize((size_t) NE);
        d.dn[l].resize((size_t) NE);
        const uint64_t base = b.layer_off[l];
        for (int e = 0; e < NE; ++e) {
            d.up[l][(size_t) e] = (unsigned long long) (uintptr_t) (d.blobs + base + (uint64_t) e * b.stride);
            d.dn[l][(size_t) e] = d.up[l][(size_t) e] + (unsigned long long) b.down_off;
        }
    }
    CK(cudaMalloc(&d.tables, (size_t) NL * 2 * NE * sizeof(unsigned long long)));
    for (int l = 0; l < NL; ++l) {
        CK(cudaMemcpy(d.tables + ((size_t) l * 2) * NE, d.up[l].data(), (size_t) NE * sizeof(unsigned long long),
                      cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.tables + ((size_t) l * 2 + 1) * NE, d.dn[l].data(), (size_t) NE * sizeof(unsigned long long),
                      cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d.lat, (size_t) kMaxRows * H * sizeof(float)));
    CK(cudaMalloc(&d.rw, (size_t) kMaxRows * K * sizeof(float)));
    CK(cudaMalloc(&d.comb, (size_t) kMaxRows * H * sizeof(float)));
    CK(cudaMalloc(&d.ids, (size_t) kMaxRows * K * sizeof(int32_t)));
    CK(cudaMalloc(&d.norm, (size_t) H * sizeof(float)));
    CK(cudaMemcpy(d.norm, norm_h.data(), (size_t) H * sizeof(float), cudaMemcpyHostToDevice));
}

void free_device(DeviceBufs& d) {
    if (d.dev < 0) return;
    Dev gd(d.dev);
    for (void* p : {(void*) d.blobs, (void*) d.tables, (void*) d.lat, (void*) d.rw, (void*) d.comb, (void*) d.ids,
                    (void*) d.norm})
        if (p) cudaFree(p);
    d = DeviceBufs{};
}

void load_inputs(DeviceBufs& d, const std::vector<float>& lat_h, const std::vector<int32_t>& ids_h,
                 const std::vector<float>& rw_h, int rows) {
    Dev gd(d.dev);
    CK(cudaMemcpy(d.lat, lat_h.data(), (size_t) rows * H * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.ids, ids_h.data(), (size_t) rows * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.rw, rw_h.data(), (size_t) rows * K * sizeof(float), cudaMemcpyHostToDevice));
}

}  // namespace
