// src/models/mistral5/kernels/prompt_peer_parity.cpp - the peer prompt block runner and PromptPeer against the main
// card's existing prompt sequence: the scratch ladder and field sum, bitwise equality of the pair outputs and combined
// latent rows on two cards (two layers with distinct blob offsets, the forced 64/96-row blocks, chunk 16384 and layers
// alternating cards), the block ladder's OOM halving and card disabling without a VRAM leak, and idempotent teardown.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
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
#include <vector>

using namespace basalt::models::mistral5;
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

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
    pp.join(rows, main_d.comb, st);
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
