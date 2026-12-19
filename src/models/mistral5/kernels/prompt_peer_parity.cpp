// src/models/mistral5/kernels/prompt_peer_parity.cpp - the peer prompt block runner and PromptPeer against the main
// card's existing prompt sequence: the scratch ladder and field sum, bitwise equality of the pair outputs and combined
// latent rows on two cards (two layers with distinct blob offsets, the forced 64/96-row blocks, chunk 16384 and layers
// alternating cards), the block ladder's OOM halving and card disabling without a VRAM leak, and idempotent teardown.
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
#include <unistd.h>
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

void run_main_sequence(const Geometry& g, const PeerScratch& sc, const DeviceBufs& d, int layer, int rows, cudaStream_t st) {
    const unsigned long long* up = d.tables + ((size_t) layer * 2) * NE;
    const unsigned long long* dn = d.tables + ((size_t) layer * 2 + 1) * NE;
    ExpertBufs eb{};
    eb.sort_scr = sc.sort_scr;
    eb.bounds = sc.bounds;
    eb.tok = sc.tok;
    eb.dst = sc.dst;
    eb.exp = sc.exp;
    eb.blk = sc.blk;
    eb.xq_h = sc.xq_h;
    mx::quantize_tokens(d.lat, rows, H, H, sc.xq_lat, st);
    expert_products(g, eb, up, dn, sc.xq_lat, rows, d.ids, rows, (int64_t) rows * K, sc.out, st);
    latent_combine(sc.out, d.rw, rows, K, H, d.norm, kEps, d.comb, st);
}

void baseline_comb(const Geometry& g, const PeerScratch& sc, const DeviceBufs& d, const std::vector<float>& lat_h,
                   const std::vector<int32_t>& ids_h, const std::vector<float>& rw_h, int layer, int rows, cudaStream_t st,
                   std::vector<float>& comb_h, std::vector<float>* out_h = nullptr) {
    load_inputs(const_cast<DeviceBufs&>(d), lat_h, ids_h, rw_h, rows);
    run_main_sequence(g, sc, d, layer, rows, st);
    CK(cudaStreamSynchronize(st));
    comb_h.resize((size_t) rows * H);
    CK(cudaMemcpy(comb_h.data(), d.comb, comb_h.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (out_h) {
        out_h->resize((size_t) rows * K * H);
        CK(cudaMemcpy(out_h->data(), sc.out, out_h->size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
}

void test_memory_pressure(const Geometry& g) {
    std::string err;
    const uint64_t b64 = peer_scratch_bytes(g, 64);
    const uint64_t b96 = peer_scratch_bytes(g, 96);
    const uint64_t b3072 = peer_scratch_bytes(g, 3072);
    PromptPeer pp;
    expect(pp.init(g, 0, {1}, kMaxRows, err), "pressure: prompt peer init");
    std::vector<unsigned long long> dummy((size_t) NE, 0);
    expect(pp.set_layer(0, 0, dummy, dummy, err), "pressure: set layer");

    expect(pp.open_with_budget({b3072}, kMaxRows, err), "budget 3072 opens");
    expect(pp.block_rows(0) == 3072, "budget 3072 picks 3072");
    pp.end(nullptr);
    std::string ferr;
    expect(!pp.failed(ferr), "end after 3072 clean");

    expect(pp.open_with_budget({b96}, kMaxRows, err), "budget 96 opens");
    expect(pp.block_rows(0) == 96, "budget 96 picks 96");
    pp.end(nullptr);

    expect(pp.open_with_budget({b64}, kMaxRows, err), "budget 64 opens");
    expect(pp.block_rows(0) == 64, "budget 64 picks 64");
    pp.end(nullptr);

    expect(pp.open_with_budget({b64 - 1}, kMaxRows, err), "budget below 64 opens disabled");
    expect(pp.block_rows(0) == 0 && pp.layer_card(0) == -1, "budget below 64 disables the card");
    pp.end(nullptr);

    // Leave less free VRAM than a 64-row block needs: every rung's allocation fails, the card is disabled and no
    // allocation is leaked.
    std::vector<void*> hog;
    size_t free_b = 0, total_b = 0;
    {
        Dev gd(1);
        CK(cudaMemGetInfo(&free_b, &total_b));
        const size_t target = (size_t) (b64 / 2);
        while (free_b > target) {
            size_t want = free_b - target;
            if (want > (1u << 30)) want = 1u << 30;
            void* p = nullptr;
            cudaError_t e = cudaMalloc(&p, want);
            while (e != cudaSuccess && want > (256u << 10)) {
                (void) cudaGetLastError();
                want /= 2;
                e = cudaMalloc(&p, want);
            }
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                break;
            }
            hog.push_back(p);
            CK(cudaMemGetInfo(&free_b, &total_b));
        }
        std::printf("  pressure: free %zu KiB, B(64)=%llu KiB, B(96)=%llu KiB\n", free_b >> 10,
                    (unsigned long long) (b64 >> 10), (unsigned long long) (b96 >> 10));
        expect(free_b < b64, "pressure: device left below B(64)");
        const size_t before_open = free_b;
        expect(pp.open_with_budget({~0ull / 2}, kMaxRows, err), "huge budget opens (all rungs fail)");
        expect(pp.block_rows(0) == 0 && pp.layer_card(0) == -1, "failed allocation disables the card");
        expect(!pp.failed(ferr), "allocation failure is not a hard failure");
        size_t after_open = 0;
        CK(cudaMemGetInfo(&after_open, &total_b));
        expect(after_open + (1u << 20) >= before_open, "no free-VRAM drop after a failed allocation");
        std::printf("  pressure: free before %zu KiB, after %zu KiB\n", before_open >> 10, after_open >> 10);
        for (void* p : hog) CK(cudaFree(p));
        hog.clear();
    }
    // A 3072-row block cannot be allocated but a 1536-row block can: the ladder halves and the card stays active.
    {
        const uint64_t b1536 = peer_scratch_bytes(g, 1536);
        std::vector<void*> hog;
        {
            Dev gd(1);
            CK(cudaMemGetInfo(&free_b, &total_b));
            const size_t target = (size_t) (b1536 + (b3072 - b1536) / 2);
            while (free_b > target) {
                size_t want = free_b - target;
                if (want > (1u << 30)) want = 1u << 30;
                void* p = nullptr;
                cudaError_t e = cudaMalloc(&p, want);
                while (e != cudaSuccess && want > (256u << 10)) {
                    (void) cudaGetLastError();
                    want /= 2;
                    e = cudaMalloc(&p, want);
                }
                if (e != cudaSuccess) {
                    (void) cudaGetLastError();
                    break;
                }
                hog.push_back(p);
                CK(cudaMemGetInfo(&free_b, &total_b));
            }
            expect(free_b < b3072 && free_b > b1536 + (8u << 20), "halving: device between 1536 and 3072 rows");
            expect(pp.open_with_budget({b3072}, kMaxRows, err), "halving: 3072 budget opens");
            expect(pp.block_rows(0) == 1536, "halving: failed 3072 allocation falls to 1536");
            expect(pp.layer_card(0) == 0, "halving: card stays active at 1536");
            pp.end(nullptr);
            expect(!pp.failed(ferr), "halving: clean end");
            for (void* p : hog) CK(cudaFree(p));
        }
    }
    expect(pp.open_with_budget({b3072}, kMaxRows, err), "reopen after pressure");
    expect(pp.block_rows(0) == 3072, "reopen picks 3072");
    pp.end(nullptr);
    pp.end(nullptr);
    expect(!pp.failed(ferr), "end twice after reopen clean");
    std::printf("memory pressure and budget ladder: ok\n");
}

struct HostData {
    std::vector<float> lat, rw, norm;
    std::vector<int32_t> ids;
};

HostData make_rows() {
    HostData h{};
    h.lat.resize((size_t) kMaxRows * H);
    h.ids.resize((size_t) kMaxRows * K);
    h.rw.resize((size_t) kMaxRows * K);
    h.norm.resize(H);
    Rng r(0x51ed270bull);
    for (size_t i = 0; i < h.lat.size(); ++i) {
        float v = (r.unit() * 2.f - 1.f) * 6.f;
        if ((r.next() & 127u) == 0) v = 0.f;
        h.lat[i] = v;
    }
    for (int row = 0; row < kMaxRows; ++row) {
        const int start = (int) (r.next() % (uint64_t) NE);
        const int step = 1 + 2 * (int) (r.next() % (uint64_t) (NE / 2));
        for (int j = 0; j < K; ++j) {
            h.ids[(size_t) row * K + j] = (start + j * step) % NE;
            h.rw[(size_t) row * K + j] = 0.02f + 0.5f * r.unit();
        }
    }
    for (int i = 0; i < H; ++i) h.norm[(size_t) i] = 0.5f + r.unit();
    return h;
}

void test_direct_blocks(const Geometry& g, const HostData& h, DeviceBufs& d0, DeviceBufs& d1, cudaStream_t st0,
                        cudaStream_t st1) {
    std::string err;
    PeerScratch s0{}, s1{}, s64{}, s96{};
    {
        Dev gd0(0);
        expect(peer_scratch_alloc(s0, g, kMaxRows, err), "direct: main scratch");
    }
    {
        Dev gd1(1);
        expect(peer_scratch_alloc(s1, g, 1000, err), "direct: peer scratch 1000");
        expect(peer_scratch_alloc(s64, g, 64, err), "direct: peer scratch 64");
        expect(peer_scratch_alloc(s96, g, 96, err), "direct: peer scratch 96");
    }
    const int rows_list[] = {1, 63, 64, 65, 127, 128, 129, 1000};
    for (int layer = 0; layer < NL; ++layer) {
        const unsigned long long* up1 = d1.tables + ((size_t) layer * 2) * NE;
        const unsigned long long* dn1 = d1.tables + ((size_t) layer * 2 + 1) * NE;
        for (int rows : rows_list) {
            std::vector<float> comb0, out0;
            baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, layer, rows, st0, comb0, &out0);
            {
                Dev gd1(1);
                load_inputs(d1, h.lat, h.ids, h.rw, rows);
                peer_block_run(g, s1, up1, dn1, d1.lat, d1.ids, d1.rw, d1.norm, rows, s1.comb, st1);
                CK(cudaStreamSynchronize(st1));
                std::vector<float> comb1((size_t) rows * H), out1((size_t) rows * K * H);
                CK(cudaMemcpy(comb1.data(), s1.comb, comb1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(out1.data(), s1.out, out1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                char what[160];
                std::snprintf(what, sizeof what, "direct layer %d rows %d out bits", layer, rows);
                expect(bits_equal(out0.data(), out1.data(), out0.size(), what), what);
                std::snprintf(what, sizeof what, "direct layer %d rows %d comb bits", layer, rows);
                expect(bits_equal(comb0.data(), comb1.data(), comb0.size(), what), what);
            }
            if (rows <= 96) {
                PeerScratch& small = rows <= 64 ? s64 : s96;
                Dev gd1(1);
                peer_block_run(g, small, up1, dn1, d1.lat, d1.ids, d1.rw, d1.norm, rows, small.comb, st1);
                CK(cudaStreamSynchronize(st1));
                std::vector<float> comb_s((size_t) rows * H), out_s((size_t) rows * K * H);
                CK(cudaMemcpy(comb_s.data(), small.comb, comb_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(out_s.data(), small.out, out_s.size() * sizeof(float), cudaMemcpyDeviceToHost));
                char what[160];
                std::snprintf(what, sizeof what, "small-scratch layer %d rows %d out bits", layer, rows);
                expect(bits_equal(out0.data(), out_s.data(), out0.size(), what), what);
                std::snprintf(what, sizeof what, "small-scratch layer %d rows %d comb bits", layer, rows);
                expect(bits_equal(comb0.data(), comb_s.data(), comb0.size(), what), what);
            }
        }
    }
    {
        Dev gd0(0);
        peer_scratch_free(s0);
    }
    {
        Dev gd1(1);
        peer_scratch_free(s1);
        peer_scratch_free(s64);
        peer_scratch_free(s96);
    }
    std::printf("direct block parity (2 layers, 8 row counts, 64/96-row scratch): ok\n");
}

void peer_launch_join(PromptPeer& pp, DeviceBufs& main_d, const HostData& h, int layer, int rows, cudaStream_t st,
                      const std::vector<float>& base_comb, const char* what) {
    load_inputs(main_d, h.lat, h.ids, h.rw, rows);
    pp.launch(layer, main_d.lat, main_d.ids, main_d.rw, main_d.norm, rows, st);
    pp.join(layer, rows, main_d.comb, st);
    CK(cudaStreamSynchronize(st));
    std::vector<float> got((size_t) rows * H);
    CK(cudaMemcpy(got.data(), main_d.comb, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    char msg[192];
    std::snprintf(msg, sizeof msg, "%s: comb bits", what);
    expect(bits_equal(base_comb.data(), got.data(), base_comb.size(), msg), msg);
}

void test_prompt_peer(const Geometry& g, const HostData& h, DeviceBufs& d0, DeviceBufs& d1, cudaStream_t st0) {
    std::string err, ferr;
    const uint64_t b64 = peer_scratch_bytes(g, 64);
    const uint64_t b96 = peer_scratch_bytes(g, 96);
    const uint64_t b3072 = peer_scratch_bytes(g, 3072);

    // baseline scratch on device 0 for the largest rows
    PeerScratch s0{};
    {
        Dev gd0(0);
        expect(peer_scratch_alloc(s0, g, kMaxRows, err), "prompt peer: main scratch");
    }

    PromptPeer pp;
    expect(pp.init(g, 0, {1}, kMaxRows, err), "prompt peer init");
    expect(pp.set_layer(0, 0, d1.up[0], d1.dn[0], err), "prompt peer set layer 0");
    expect(pp.set_layer(1, 0, d1.up[1], d1.dn[1], err), "prompt peer set layer 1");

    // 3072-row block, row counts not multiples of 64/128, both layers
    expect(pp.open_with_budget({b3072}, kMaxRows, err), "prompt peer open 3072");
    expect(pp.block_rows(0) == 3072 && pp.layer_card(0) == 0, "prompt peer picks 3072");
    {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 0, 1000, st0, base);
        peer_launch_join(pp, d0, h, 0, 1000, st0, base, "peer 3072 layer0 1000");
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 1, 1000, st0, base);
        peer_launch_join(pp, d0, h, 1, 1000, st0, base, "peer 3072 layer1 1000");
    }
    pp.end(nullptr);

    // forced 96 and 64-row blocks
    expect(pp.open_with_budget({b96}, kMaxRows, err), "prompt peer open 96");
    expect(pp.block_rows(0) == 96, "prompt peer picks 96");
    {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 1, 1000, st0, base);
        peer_launch_join(pp, d0, h, 1, 1000, st0, base, "peer 96 layer1 1000");
    }
    pp.end(nullptr);

    expect(pp.open_with_budget({b64}, kMaxRows, err), "prompt peer open 64");
    expect(pp.block_rows(0) == 64, "prompt peer picks 64");
    for (int rows : {1, 63, 64, 65, 129, 1000}) {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 0, rows, st0, base);
        char what[96];
        std::snprintf(what, sizeof what, "peer 64 layer0 rows %d", rows);
        peer_launch_join(pp, d0, h, 0, rows, st0, base, what);
    }

    // chunk 16384: the production 3072-row block and the forced 64-row ladder, bitwise against the main sequence
    {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 1, kMaxRows, st0, base);
        peer_launch_join(pp, d0, h, 1, kMaxRows, st0, base, "peer forced 64 layer1 16384");
        pp.end(nullptr);
        expect(pp.open_with_budget({b3072}, kMaxRows, err), "prompt peer reopen 3072");
        expect(pp.block_rows(0) == 3072, "prompt peer 3072 again");
        peer_launch_join(pp, d0, h, 1, kMaxRows, st0, base, "peer 3072 layer1 16384");
    }
    pp.end(nullptr);
    pp.end(nullptr);
    expect(!pp.failed(ferr), "prompt peer end twice clean");

    // a card disabled by a tiny budget leaves the layer unowned
    expect(pp.open_with_budget({b64 - 1}, kMaxRows, err), "prompt peer disabled open");
    expect(pp.block_rows(0) == 0 && pp.layer_card(0) == -1, "prompt peer disabled card owns no layer");
    pp.end(nullptr);

    // an interrupted layer is drained by end and the next read reopens cleanly
    expect(pp.open_with_budget({b3072}, kMaxRows, err), "prompt peer reopen for teardown");
    load_inputs(d0, h.lat, h.ids, h.rw, 1000);
    pp.launch(0, d0.lat, d0.ids, d0.rw, d0.norm, 1000, st0);
    pp.end(nullptr);
    {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 0, 1000, st0, base);
        expect(pp.open_with_budget({b64}, kMaxRows, err), "prompt peer reopen after drain");
        peer_launch_join(pp, d0, h, 0, 1000, st0, base, "peer after drain 64 layer0 1000");
    }
    pp.end(nullptr);
    expect(!pp.failed(ferr), "teardown clean");

    // teardown with work in flight drains in the destructor without hanging
    {
        const auto t0 = std::chrono::steady_clock::now();
        {
            PromptPeer dying;
            expect(dying.init(g, 0, {1}, kMaxRows, err), "dying peer init");
            expect(dying.set_layer(0, 0, d1.up[0], d1.dn[0], err), "dying peer set layer");
            expect(dying.open_with_budget({b3072}, kMaxRows, err), "dying peer open");
            load_inputs(d0, h.lat, h.ids, h.rw, 1000);
            dying.launch(0, d0.lat, d0.ids, d0.rw, d0.norm, 1000, st0);
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CK(cudaStreamSynchronize(st0));
        std::printf("  teardown with in-flight work: %lld ms\n", (long long) ms);
    }
    {
        Dev gd0(0);
        peer_scratch_free(s0);
    }
    std::printf("PromptPeer launch/join parity and teardown: ok\n");
}

void test_alternating(const Geometry& g, const HostData& h, DeviceBufs& d0, DeviceBufs& d1, DeviceBufs& d2,
                      cudaStream_t st0) {
    std::string err, ferr;
    const uint64_t b64 = peer_scratch_bytes(g, 64);
    const uint64_t b96 = peer_scratch_bytes(g, 96);
    PeerScratch s0{};
    {
        Dev gd0(0);
        expect(peer_scratch_alloc(s0, g, 1000, err), "alternating: main scratch");
    }
    PromptPeer pp;
    expect(pp.init(g, 0, {1, 2}, 1000, err), "alternating init");
    expect(pp.set_layer(0, 0, d1.up[0], d1.dn[0], err), "alternating layer 0 on card 0");
    expect(pp.set_layer(1, 1, d2.up[1], d2.dn[1], err), "alternating layer 1 on card 1");
    expect(pp.open_with_budget({b64, b96}, 1000, err), "alternating open");
    expect(pp.block_rows(0) == 64 && pp.block_rows(1) == 96, "alternating block ladder per card");
    expect(pp.layer_card(0) == 0 && pp.layer_card(1) == 1, "alternating layer cards");
    {
        std::vector<float> base;
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 0, 129, st0, base);
        peer_launch_join(pp, d0, h, 0, 129, st0, base, "alternating layer0 129");
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 1, 1000, st0, base);
        peer_launch_join(pp, d0, h, 1, 1000, st0, base, "alternating layer1 1000");
        baseline_comb(g, s0, d0, h.lat, h.ids, h.rw, 0, 1000, st0, base);
        peer_launch_join(pp, d0, h, 0, 1000, st0, base, "alternating layer0 1000 again");
    }
    pp.end(nullptr);
    pp.end(nullptr);
    expect(!pp.failed(ferr), "alternating end twice clean");
    {
        Dev gd0(0);
        peer_scratch_free(s0);
    }
    std::printf("alternating cards: ok\n");
}

Geometry make_small_geometry(int n_moe, int n_expert, int n_ff_exp) {
    Geometry g{};
    g.n_embd = 128;
    g.n_latent = 128;
    g.n_ff_exp = n_ff_exp;
    g.n_expert = n_expert;
    g.n_used = 4;
    g.n_moe = n_moe;
    g.clamp = kCap;
    g.rms_eps = kEps;
    return g;
}

struct SmallBlobSet {
    std::vector<uint8_t> data;
    uint64_t blob_bytes = 0, layer_bytes = 0;
    size_t down_off = 0;
};

SmallBlobSet make_small_blobs(const Geometry& g) {
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, kCap);
    SmallBlobSet b{};
    b.blob_bytes = L.bytes;
    b.down_off = L.down_off;
    b.layer_bytes = (uint64_t) g.n_expert * L.bytes;
    b.data.assign((size_t) (b.layer_bytes * (uint64_t) g.n_moe), 0);
    for (int l = 0; l < g.n_moe; ++l)
        for (int e = 0; e < g.n_expert; ++e) {
            uint8_t* p = b.data.data() + (size_t) l * b.layer_bytes + (size_t) e * L.bytes;
            Rng r(0x9e3779b97f4a7c15ull * (uint64_t) (l * g.n_expert + e + 1) + 17u);
            for (size_t o = 0; o < L.bytes; o += 17) {
                p[o] = (uint8_t) (123 + (r.next() & 3));
                const uint64_t x = r.next();
                std::memcpy(p + o + 1, &x, 8);
                const uint64_t y = r.next();
                std::memcpy(p + o + 9, &y, 8);
            }
        }
    return b;
}

struct SmallDev {
    int dev = -1;
    uint8_t* blobs = nullptr;
    unsigned long long* tables = nullptr;
    float *lat = nullptr, *rw = nullptr, *comb = nullptr, *norm = nullptr;
    int32_t* ids = nullptr;
    std::vector<std::vector<unsigned long long>> up, dn;
};

void init_small_dev(SmallDev& d, int dev, const Geometry& g, const SmallBlobSet& b, const std::vector<float>& norm_h,
                    int max_rows) {
    d.dev = dev;
    Dev gd(dev);
    CK(cudaMalloc(&d.blobs, b.data.size()));
    CK(cudaMemcpy(d.blobs, b.data.data(), b.data.size(), cudaMemcpyHostToDevice));
    d.up.assign((size_t) g.n_moe, {});
    d.dn.assign((size_t) g.n_moe, {});
    for (int l = 0; l < g.n_moe; ++l) {
        d.up[(size_t) l].resize((size_t) g.n_expert);
        d.dn[(size_t) l].resize((size_t) g.n_expert);
        for (int e = 0; e < g.n_expert; ++e) {
            const uint64_t up_addr =
                (unsigned long long) (uintptr_t) (d.blobs + (size_t) l * b.layer_bytes + (size_t) e * b.blob_bytes);
            d.up[(size_t) l][(size_t) e] = up_addr;
            d.dn[(size_t) l][(size_t) e] = up_addr + (unsigned long long) b.down_off;
        }
    }
    CK(cudaMalloc(&d.tables, (size_t) g.n_moe * 2 * (size_t) g.n_expert * sizeof(unsigned long long)));
    for (int l = 0; l < g.n_moe; ++l) {
        CK(cudaMemcpy(d.tables + ((size_t) l * 2) * g.n_expert, d.up[(size_t) l].data(),
                      (size_t) g.n_expert * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.tables + ((size_t) l * 2 + 1) * g.n_expert, d.dn[(size_t) l].data(),
                      (size_t) g.n_expert * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d.lat, (size_t) max_rows * g.n_latent * sizeof(float)));
    CK(cudaMalloc(&d.rw, (size_t) max_rows * g.n_used * sizeof(float)));
    CK(cudaMalloc(&d.comb, (size_t) max_rows * g.n_latent * sizeof(float)));
    CK(cudaMalloc(&d.ids, (size_t) max_rows * g.n_used * sizeof(int32_t)));
    CK(cudaMalloc(&d.norm, (size_t) g.n_latent * sizeof(float)));
    CK(cudaMemcpy(d.norm, norm_h.data(), (size_t) g.n_latent * sizeof(float), cudaMemcpyHostToDevice));
}

void free_small_dev(SmallDev& d) {
    if (d.dev < 0) return;
    Dev gd(d.dev);
    for (void* p : {(void*) d.blobs, (void*) d.tables, (void*) d.lat, (void*) d.rw, (void*) d.comb, (void*) d.ids,
                    (void*) d.norm})
        if (p) cudaFree(p);
    d = SmallDev{};
}

struct SmallRows {
    std::vector<float> lat, rw, norm;
    std::vector<int32_t> ids;
};

SmallRows make_small_rows(const Geometry& g, int rows) {
    SmallRows h{};
    h.lat.resize((size_t) rows * g.n_latent);
    h.ids.resize((size_t) rows * g.n_used);
    h.rw.resize((size_t) rows * g.n_used);
    h.norm.resize((size_t) g.n_latent);
    Rng r(0x51ed270bull + (uint64_t) g.n_ff_exp);
    for (size_t i = 0; i < h.lat.size(); ++i) {
        float v = (r.unit() * 2.f - 1.f) * 6.f;
        if ((r.next() & 127u) == 0) v = 0.f;
        h.lat[i] = v;
    }
    for (int row = 0; row < rows; ++row) {
        const int start = (int) (r.next() % (uint64_t) g.n_expert);
        const int step = 1 + 2 * (int) (r.next() % (uint64_t) (g.n_expert / 2));
        for (int j = 0; j < g.n_used; ++j) {
            h.ids[(size_t) row * g.n_used + j] = (start + j * step) % g.n_expert;
            h.rw[(size_t) row * g.n_used + j] = 0.02f + 0.5f * r.unit();
        }
    }
    for (int i = 0; i < g.n_latent; ++i) h.norm[(size_t) i] = 0.5f + r.unit();
    return h;
}

void load_small(SmallDev& d, const SmallRows& h, const Geometry& g, int rows) {
    Dev gd(d.dev);
    CK(cudaMemcpy(d.lat, h.lat.data(), (size_t) rows * g.n_latent * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.ids, h.ids.data(), (size_t) rows * g.n_used * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.rw, h.rw.data(), (size_t) rows * g.n_used * sizeof(float), cudaMemcpyHostToDevice));
}

void small_baseline(const Geometry& g, const PeerScratch& sc, SmallDev& d, const SmallRows& h, int layer, int rows,
                    cudaStream_t st, std::vector<float>& comb) {
    load_small(d, h, g, rows);
    ExpertBufs eb{};
    eb.sort_scr = sc.sort_scr;
    eb.bounds = sc.bounds;
    eb.tok = sc.tok;
    eb.dst = sc.dst;
    eb.exp = sc.exp;
    eb.blk = sc.blk;
    eb.xq_h = sc.xq_h;
    const unsigned long long* up = d.tables + ((size_t) layer * 2) * g.n_expert;
    const unsigned long long* dn = d.tables + ((size_t) layer * 2 + 1) * g.n_expert;
    mx::quantize_tokens(d.lat, rows, g.n_latent, g.n_latent, sc.xq_lat, st);
    expert_products(g, eb, up, dn, sc.xq_lat, rows, d.ids, rows, (int64_t) rows * g.n_used, sc.out, st);
    latent_combine(sc.out, d.rw, rows, g.n_used, g.n_latent, d.norm, g.rms_eps, sc.comb, st);
    CK(cudaStreamSynchronize(st));
    comb.resize((size_t) rows * g.n_latent);
    CK(cudaMemcpy(comb.data(), sc.comb, comb.size() * sizeof(float), cudaMemcpyDeviceToHost));
}

struct SmallTier {
    std::unique_ptr<core::ExpertTier> tier;
    float* h_rows = nullptr;
    ~SmallTier() {
        tier.reset();
        if (h_rows) cudaFreeHost(h_rows);
    }
};

bool open_small_tier(const Geometry& g, const SmallBlobSet& blobs, const std::string& path, int fd,
                     const std::vector<int>& peers, int reserve_mib, int diag_vram, SmallTier& out, std::string& err) {
    core::ExpertTierSpec spec;
    spec.area = "basalt mistral5 test";
    spec.name = "mistral5-test";
    spec.n_layers = g.n_moe;
    spec.n_expert = g.n_expert;
    spec.top_k = g.n_used;
    spec.n_embd = g.n_latent;
    spec.n_ff = g.n_ff_exp;
    for (int l = 0; l < g.n_moe; ++l) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = kTypeMxfp4;
        lay.d_type = kTypeMxfp4;
        lay.offset = (uint64_t) l * blobs.layer_bytes;
        lay.blob_bytes = blobs.blob_bytes;
        lay.relu2 = g.clamp;
        spec.layers.push_back(lay);
    }
    spec.path = path;
    spec.fd = fd;
    spec.range = core::FileRange(path, 0, blobs.data.size());
    spec.diag_tier_ram = g.n_expert;
    spec.diag_tier_vram = diag_vram;
    spec.admit_uses = 2;
    spec.gpus.mode = basalt::program::GpuMode::Peer;
    spec.gpus.cards.resize(peers.size() + 1);
    spec.gpus.cards[0].device = 0;
    for (size_t i = 0; i < peers.size(); ++i) spec.gpus.cards[i + 1].device = peers[i];
    spec.peer_reserve_mib = reserve_mib;
    out.tier = std::make_unique<core::ExpertTier>(spec);
    CK(cudaHostAlloc((void**) &out.h_rows, 1024 * (size_t) g.n_used * (size_t) g.n_latent * sizeof(float),
                     cudaHostAllocMapped | cudaHostAllocPortable));
    core::LoadPlan plan;
    core::ExpertTier::Reserve reserve;
    if (!out.tier->open(reserve, out.h_rows, plan, err)) return false;
    core::Loader loader;
    if (!loader.run(plan, err)) return false;
    return out.tier->attach(err);
}

void test_mixed_layout_staging(cudaStream_t main_st) {
    Dev gd0(0);
    const Geometry g = make_small_geometry(6, 8, 128);
    const int rows = 37;
    const SmallBlobSet blobs = make_small_blobs(g);
    const SmallRows h = make_small_rows(g, rows);
    SmallDev d0, d1;
    init_small_dev(d0, 0, g, blobs, h.norm, rows);
    init_small_dev(d1, 1, g, blobs, h.norm, rows);
    load_small(d0, h, g, rows);

    std::string err, ferr;
    PromptPeer pp;
    expect(pp.init(g, 0, {1}, rows, err), "mixed: prompt peer init");
    // Layers 0, 3 and 5 are all-peer; 1, 2 and 4 stay staged on the main card.
    for (int l : {0, 3, 5}) expect(pp.set_layer(l, 0, d1.up[(size_t) l], d1.dn[(size_t) l], err), "mixed: set peer layer");
    expect(pp.open_with_budget({peer_scratch_bytes(g, 3072)}, rows, err), "mixed: open");
    expect(pp.layer_card(0) == 0 && pp.layer_card(1) == -1 && pp.layer_card(2) == -1 && pp.layer_card(3) == 0 &&
               pp.layer_card(4) == -1 && pp.layer_card(5) == 0,
           "mixed: layer layout");

    expect(staging_next_layer(0, g.n_moe, true) == -1, "staging_next_layer held");
    expect(staging_next_layer(4, g.n_moe, false) == -1, "staging_next_layer past the end");
    expect(staging_next_layer(3, g.n_moe, false) == 5, "staging_next_layer prefetches l + 2");

    // A staging pipeline mirroring PromptPath's two slots, copy stream and done/copied events: peer layers dispatch to
    // PromptPeer::launch/join and staged layers consume the slot that issue() filled.
    const size_t slot_words = 32, slot_bytes = slot_words * sizeof(uint64_t);
    uint8_t* staging = nullptr;
    CK(cudaMalloc(&staging, 2 * slot_bytes));
    CK(cudaMemset(staging, 0xee, 2 * slot_bytes));
    uint64_t *markers = nullptr, *got = nullptr;
    CK(cudaHostAlloc((void**) &markers, (size_t) g.n_moe * slot_bytes, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &got, (size_t) g.n_moe * slot_bytes, cudaHostAllocDefault));
    for (int l = 0; l < g.n_moe; ++l)
        for (size_t i = 0; i < slot_words; ++i)
            markers[(size_t) l * slot_words + i] = 0xabc000ull + (uint64_t) l * 1000ull + i;
    std::memset(got, 0, (size_t) g.n_moe * slot_bytes);
    cudaStream_t copy_st = nullptr;
    CK(cudaStreamCreateWithFlags(&copy_st, cudaStreamNonBlocking));
    cudaEvent_t done[2] = {}, copied[2] = {};
    for (int b = 0; b < 2; ++b) {
        CK(cudaEventCreateWithFlags(&done[b], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&copied[b], cudaEventDisableTiming));
    }
    const auto issue = [&](int l) {
        const int b = l & 1;
        CK(cudaStreamWaitEvent(copy_st, done[b], 0));
        if (pp.layer_card(l) < 0)
            CK(cudaMemcpyAsync(staging + (size_t) b * slot_bytes, markers + (size_t) l * slot_words, slot_bytes,
                               cudaMemcpyHostToDevice, copy_st));
        CK(cudaEventRecord(copied[b], copy_st));
    };
    CK(cudaEventRecord(done[0], main_st));
    CK(cudaEventRecord(done[1], main_st));
    issue(0);
    issue(1);
    for (int l = 0; l < g.n_moe; ++l) {
        if (pp.layer_card(l) >= 0) {
            pp.launch(l, d0.lat, d0.ids, d0.rw, d0.norm, rows, main_st);
            pp.join(l, rows, d0.comb, main_st);
        } else {
            CK(cudaStreamWaitEvent(main_st, copied[l & 1], 0));
            CK(cudaMemcpyAsync(got + (size_t) l * slot_words, staging + (size_t) (l & 1) * slot_bytes, slot_bytes,
                               cudaMemcpyDeviceToHost, main_st));
        }
        // the PromptPath::advance_staging tail: every layer releases its parity slot and prefetches l + 2
        CK(cudaEventRecord(done[l & 1], main_st));
        const int next = staging_next_layer(l, g.n_moe, false);
        if (next >= 0) issue(next);
    }
    CK(cudaStreamSynchronize(main_st));
    for (int l : {1, 2, 4}) {
        bool same = true;
        for (size_t i = 0; i < slot_words; ++i)
            same = same && got[(size_t) l * slot_words + i] == markers[(size_t) l * slot_words + i];
        char what[128];
        std::snprintf(what, sizeof what, "mixed staged layer %d input is the slot issue() copied", l);
        expect(same, what);
    }
    CK(cudaStreamSynchronize(copy_st));
    for (int b = 0; b < 2; ++b) {
        cudaEventDestroy(done[b]);
        cudaEventDestroy(copied[b]);
    }
    CK(cudaStreamDestroy(copy_st));
    CK(cudaFree(staging));
    cudaFreeHost(markers);
    cudaFreeHost(got);
    pp.end(nullptr);
    expect(!pp.failed(ferr), "mixed: clean end");
    free_small_dev(d0);
    free_small_dev(d1);
    std::printf("mixed layout staging pipeline: ok\n");
}

void test_classify(int n_dev) {
    if (n_dev < 3) {
        std::printf("classify: fewer than three devices, skipped\n");
        return;
    }
    Dev gd0(0);
    const Geometry g = make_small_geometry(8, 48, 1024);
    const int rows = 37;
    const SmallBlobSet blobs = make_small_blobs(g);
    const SmallRows h = make_small_rows(g, rows);
    const std::string path = "/tmp/basalt_mistral5_classify_" + std::to_string((long long) getpid()) + ".bin";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f.write((const char*) blobs.data.data(), (std::streamsize) blobs.data.size());
        expect(f.good(), "classify: temp pack written");
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    expect(fd >= 0, "classify: temp pack opened");
    if (fd < 0) return;
    std::string err, ferr;

    SmallDev d0;
    init_small_dev(d0, 0, g, blobs, h.norm, 64);
    load_small(d0, h, g, rows);
    PeerScratch s0{};
    {
        Dev gd(0);
        expect(peer_scratch_alloc(s0, g, 64, err), "classify: main scratch");
    }

    // Full peer placement: every layer all-peer, split between the two peer cards, and down_off derived from the layout.
    {
        size_t free1 = 0, total1 = 0, free2 = 0, total2 = 0;
        {
            Dev gd1(1);
            CK(cudaMemGetInfo(&free1, &total1));
        }
        {
            Dev gd2(2);
            CK(cudaMemGetInfo(&free2, &total2));
        }
        const uint64_t leave = 512ull << 20;
        const size_t min_free = std::min(free1, free2);
        const int reserve_mib = (int) ((min_free > leave ? min_free - leave : 0) >> 20);
        SmallTier st;
        const bool opened = open_small_tier(g, blobs, path, fd, {1, 2}, reserve_mib, /*diag_vram=*/g.n_used, st, err);
        if (!opened) std::printf("  classify full tier: %s\n", err.c_str());
        expect(opened, "classify: full tier opens");
        if (opened) {
            bool all_peer = true;
            for (int l = 0; l < g.n_moe && all_peer; ++l) {
                const core::PeerExperts* pf = st.tier->peer_for(l);
                for (int e = 0; e < g.n_expert; ++e)
                    if (!pf || !st.tier->locate(l, e).peer || !pf->has(l, e)) {
                        all_peer = false;
                        break;
                    }
            }
            expect(all_peer, "classify: full placement has every expert on a peer card");
            PromptPeer pp;
            expect(pp.init(g, 0, {1, 2}, 64, err), "classify: peer init full");
            pp.classify(*st.tier);
            expect(!pp.failed(ferr), "classify: full placement not failed");
            expect(pp.open(rows, err), "classify: PromptPeer::open free-VRAM budget path");
            bool cards_right = true;
            for (int l = 0; l < g.n_moe; ++l) {
                const int c = st.tier->peer_card_index(l);
                cards_right = cards_right && c >= 0 && pp.layer_card(l) == c;
            }
            expect(cards_right, "classify: each layer goes to its tier peer card");
            expect(pp.block_rows(0) >= 64 && pp.block_rows(1) >= 64, "classify: both cards opened with a block");
            for (int card = 0; card < 2; ++card) {
                int layer = -1;
                for (int l = 0; l < g.n_moe; ++l)
                    if (st.tier->peer_card_index(l) == card) {
                        layer = l;
                        break;
                    }
                expect(layer >= 0, "classify: each peer card owns a block of layers");
                if (layer < 0) continue;
                std::vector<float> base, got;
                Dev gd0b(0);
                small_baseline(g, s0, d0, h, layer, rows, nullptr, base);
                pp.launch(layer, d0.lat, d0.ids, d0.rw, d0.norm, rows, nullptr);
                pp.join(layer, rows, d0.comb, nullptr);
                CK(cudaStreamSynchronize(nullptr));
                got.resize((size_t) rows * g.n_latent);
                CK(cudaMemcpy(got.data(), d0.comb, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
                char what[160];
                std::snprintf(what, sizeof what, "classify layer %d on card %d: combined bits match the main sequence", layer,
                              card);
                expect(bits_equal(base.data(), got.data(), base.size(), what), what);
            }
            // guard paths: a mismatched device order and a mismatched card count fail classify loudly
            PromptPeer bad;
            expect(bad.init(g, 0, {2, 1}, 64, err), "classify guard: swapped order init");
            bad.classify(*st.tier);
            expect(bad.failed(ferr), "classify refuses a mismatched peer device order");
            expect(bad.layer_card(0) == -1, "classify mismatch leaves layers unowned");
            PromptPeer one;
            expect(one.init(g, 0, {1}, 64, err), "classify guard: one card init");
            one.classify(*st.tier);
            expect(one.failed(ferr), "classify refuses a mismatched peer count");
            pp.end(nullptr);
            expect(!pp.failed(ferr), "classify: clean end");
        }
    }

    // Partial placement: a card holds only part of every layer's experts, so no layer is all-peer and all stay staged.
    {
        size_t free1 = 0, total1 = 0, free2 = 0, total2 = 0;
        {
            Dev gd1(1);
            CK(cudaMemGetInfo(&free1, &total1));
        }
        {
            Dev gd2(2);
            CK(cudaMemGetInfo(&free2, &total2));
        }
        const size_t min_free = std::min(free1, free2);
        const uint64_t keep = 20ull << 20;
        const int reserve_mib = (int) ((min_free > keep ? min_free - keep : 0) >> 20);
        SmallTier st;
        const bool opened = open_small_tier(g, blobs, path, fd, {1, 2}, reserve_mib, /*diag_vram=*/g.n_used, st, err);
        if (!opened) std::printf("  classify partial tier: %s\n", err.c_str());
        expect(opened, "classify: partial tier opens");
        if (opened) {
            int peer_homes = 0;
            for (int e = 0; e < g.n_expert; ++e) peer_homes += st.tier->locate(0, e).peer != nullptr;
            expect(peer_homes > 0 && peer_homes < g.n_expert, "classify: tier holds a partial peer placement");
            PromptPeer pp;
            expect(pp.init(g, 0, {1, 2}, 64, err), "classify: peer init partial");
            pp.classify(*st.tier);
            expect(!pp.failed(ferr), "classify: partial placement not failed");
            expect(pp.open_with_budget({peer_scratch_bytes(g, 3072)}, rows, err), "classify: partial placement opens");
            expect(pp.block_rows(0) == 0, "classify: a card with no all-peer layers opens no scratch");
            bool all_staged = true;
            for (int l = 0; l < g.n_moe; ++l) all_staged = all_staged && pp.layer_card(l) == -1;
            expect(all_staged, "classify: a layer not all-peer stays on the staging path");
        }
    }

    {
        Dev gd(0);
        peer_scratch_free(s0);
    }
    free_small_dev(d0);
    close(fd);
    std::remove(path.c_str());
    std::printf("classify and open budget: ok\n");
}

}  // namespace

int main() {
    int count = 0;
    CK(cudaGetDeviceCount(&count));
    if (count < 2) {
        std::printf("mistral5_prompt_peer_parity: one device, skipped\n");
        return 77;
    }
    const Geometry g = make_geometry();
    test_ladder_and_fields(g);
    test_memory_pressure(g);

    const BlobSet blobs = make_blobs();
    const HostData h = make_rows();
    const size_t blob_total = blobs.data.size();

    DeviceBufs d0, d1, d2;
    init_device(d0, 0, blobs, h.norm, blob_total);
    init_device(d1, 1, blobs, h.norm, blob_total);
    if (count >= 3) init_device(d2, 2, blobs, h.norm, blob_total);

    cudaStream_t st0 = nullptr, st1 = nullptr;
    {
        Dev gd0(0);
        CK(cudaStreamCreateWithFlags(&st0, cudaStreamNonBlocking));
    }
    {
        Dev gd1(1);
        CK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking));
    }

    test_direct_blocks(g, h, d0, d1, st0, st1);
    test_mixed_layout_staging(st0);
    test_classify(count);
    test_prompt_peer(g, h, d0, d1, st0);
    if (count >= 3) test_alternating(g, h, d0, d1, d2, st0);

    {
        Dev gd0(0);
        CK(cudaStreamDestroy(st0));
    }
    {
        Dev gd1(1);
        CK(cudaStreamDestroy(st1));
    }
    free_device(d0);
    free_device(d1);
    free_device(d2);

    if (g_fail) {
        std::printf("mistral5_prompt_peer_parity: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("mistral5_prompt_peer_parity: all passed\n");
    return 0;
}
