// tests/models/museglimmer/tensor_parity.cu - two-card Muse Glimmer TP parity test, plus optional TP kernel and
// 104-node graph microbenches (--bench). --p2p puts the exchange in the receiving card's VRAM. Every TP kernel is checked at
// the model width against the FP32 fused kernel it replaces (where one exists) and a CPU double reference, at rows 1, 16, 64
// and 512, with symmetry, row-position and batch-width checks.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace bk = basalt::kernels;

namespace {

constexpr int kWidth = 6656;
constexpr int kTileRows = 64;            // allreduce links: prompt chunks wrap across row slots
constexpr int kBroadcastTileRows = 512;  // broadcast links: decode windows keep rows <= tile_rows
constexpr int kNodes = 104;
constexpr int kMaxRows = 512;
constexpr int kRows[] = {1, 16, 64, 512};
constexpr int kBenchRows[] = {1, 16, 64, 512};
constexpr double kRelFloor = 1e-2;       // relative-error denominator floor; keeps near-zero outputs meaningful

int fails = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

size_t align128(size_t n) { return (n + 127) & ~(size_t) 127; }

double as_double(float v) { return v; }
double as_double(double v) { return v; }
double as_double(uint16_t v) { return bk::f32_from_bf16(v); }

struct Err {
    double abs = 0.0;
    double rel = 0.0;
};

template <class A, class B>
Err max_err(const std::vector<A>& got, const std::vector<B>& ref) {
    double ma = 0.0, mr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double b = as_double(ref[i]);
        const double d = std::fabs(as_double(got[i]) - b);
        ma = std::max(ma, d);
        mr = std::max(mr, d / std::max(std::fabs(b), kRelFloor));
    }
    return {ma, mr};
}

template <class T>
bool prefix_matches(const std::vector<T>& got, const std::vector<T>& prev) {
    return got.size() >= prev.size() && std::memcmp(got.data(), prev.data(), prev.size() * sizeof(T)) == 0;
}

// Rows a and b of the input were swapped: the full output must be the unswapped output with those rows swapped.
template <class T>
bool permuted_matches(const std::vector<T>& got, const std::vector<T>& main, int rows, int a, int b) {
    const size_t n = (size_t) rows * kWidth;
    if (got.size() != n || main.size() != n) return false;
    for (int r = 0; r < rows; ++r) {
        const int src = r == a ? b : (r == b ? a : r);
        if (std::memcmp(got.data() + (size_t) r * kWidth, main.data() + (size_t) src * kWidth,
                        (size_t) kWidth * sizeof(T)) != 0)
            return false;
    }
    return true;
}

template <class T>
std::vector<T> swapped_rows(const std::vector<T>& src, int rows, int width, int a, int b) {
    std::vector<T> out(src.begin(), src.begin() + (size_t) rows * width);
    for (int i = 0; i < width; ++i) std::swap(out[(size_t) a * width + i], out[(size_t) b * width + i]);
    return out;
}

template <class T>
void host_to_device(T* dst, const std::vector<T>& src, int rows, int dev, cudaStream_t stream, const char* what) {
    check_cuda(cudaSetDevice(dev), "setDevice");
    check_cuda(cudaMemcpyAsync(dst, src.data(), (size_t) rows * kWidth * sizeof(T), cudaMemcpyHostToDevice, stream), what);
}

template <class T>
std::vector<T> device_to_host(const T* src, int rows, int dev, cudaStream_t stream, const char* what) {
    std::vector<T> out((size_t) rows * kWidth);
    check_cuda(cudaSetDevice(dev), "setDevice");
    check_cuda(cudaMemcpyAsync(out.data(), src, out.size() * sizeof(T), cudaMemcpyDeviceToHost, stream), what);
    check_cuda(cudaStreamSynchronize(stream), "sync download");
    return out;
}

template <class T>
void zero_dev(T* dst, int rows, int dev, cudaStream_t stream, const char* what) {
    check_cuda(cudaSetDevice(dev), "setDevice");
    check_cuda(cudaMemsetAsync(dst, 0, (size_t) rows * kWidth * sizeof(T), stream), what);
}

// The two ends of the exchange. Each card's inbox (its peer_flags and rx) sits in one mapped page-locked slab, or with
// `p2p` in the receiving card's VRAM, written through peer access.
struct TestLinks {
    void* slab = nullptr;
    void* inbox[2] = {};
    uint32_t* err_h = nullptr;
    uint64_t* gen[2] = {};
    mg::TpLink link[2];

    // exchange: tx/rx double buffers (allreduce); otherwise the broadcast x/act double buffers.
    void init(int tile, bool exchange, bool p2p) {
        const size_t flag_b = align128(2 * (size_t) tile * sizeof(mg::TpFlag));
        const size_t fp32_dbl = align128(2 * (size_t) tile * kWidth * sizeof(float));
        const size_t bf16_dbl = align128(2 * (size_t) tile * kWidth * sizeof(uint16_t));
        const size_t box = flag_b + fp32_dbl + (exchange ? 0 : bf16_dbl);
        const size_t total = 128 + (p2p ? 0 : 2 * box);
        check_cuda(cudaHostAlloc(&slab, total, cudaHostAllocMapped | cudaHostAllocPortable), "cudaHostAlloc");
        std::memset(slab, 0, total);
        err_h = static_cast<uint32_t*>(slab);
        for (int r = 0; r < 2 && p2p; ++r) {
            check_cuda(cudaSetDevice(r), "setDevice");
            check_cuda(cudaMalloc(&inbox[r], box), "malloc inbox");
            check_cuda(cudaMemset(inbox[r], 0, box), "memset inbox");
            check_cuda(cudaDeviceSynchronize(), "devSync inbox");
        }
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "setDevice");
            void* dp = nullptr;
            check_cuda(cudaHostGetDevicePointer(&dp, slab, 0), "getDevPtr");
            check_cuda(cudaMalloc(&gen[r], (size_t) tile * sizeof(uint64_t)), "malloc gen");
            check_cuda(cudaMemset(gen[r], 0, (size_t) tile * sizeof(uint64_t)), "memset gen");
            uint8_t* b = static_cast<uint8_t*>(dp);
            const auto box_of = [&](int c) { return p2p ? static_cast<uint8_t*>(inbox[c]) : b + 128 + (size_t) c * box; };
            link[r].my_flags = reinterpret_cast<mg::TpFlag*>(box_of(1 - r));
            link[r].peer_flags = reinterpret_cast<const mg::TpFlag*>(box_of(r));
            if (exchange) {
                link[r].tx = reinterpret_cast<float*>(box_of(1 - r) + flag_b);
                link[r].rx = reinterpret_cast<const float*>(box_of(r) + flag_b);
            } else {
                link[r].bcast_x = reinterpret_cast<float*>(box_of(1) + flag_b);
                link[r].bcast_act = reinterpret_cast<uint16_t*>(box_of(1) + flag_b + fp32_dbl);
            }
            link[r].gen = gen[r];
            link[r].err_flag = reinterpret_cast<uint32_t*>(b);
            link[r].tile_rows = tile;
        }
    }

    ~TestLinks() {
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            if (gen[r]) cudaFree(gen[r]);
            if (inbox[r]) cudaFree(inbox[r]);
        }
        if (slab) cudaFreeHost(slab);
    }
};

// A partial's first n values as they read back from its packed row (kernels/tp_rows.hpp): per 32 values a BF16 scale (the
// largest magnitude / 127, rounded up) and int8 codes.
std::vector<float> coded(const std::vector<float>& y, size_t n) {
    std::vector<float> back(n);
    for (size_t g = 0; g < n; g += 32) {
        float m = 0.f;
        for (size_t i = 0; i < 32; ++i) m = std::max(m, std::fabs(y[g + i]));
        const float want = m * (1.0f / 127.0f);
        uint32_t b;
        std::memcpy(&b, &want, 4);
        if (b & 0xffffu) b = (b & 0xffff0000u) + 0x10000u;
        const float scale = bk::f32_from_bf16((uint16_t) (b >> 16)), inv = scale > 0.f ? 1.0f / scale : 0.f;
        for (size_t i = 0; i < 32; ++i) back[g + i] = std::nearbyintf(y[g + i] * inv) * scale;
    }
    return back;
}

constexpr mg::TpWire kWires[] = {mg::TpWire::Fp32, mg::TpWire::Bf16, mg::TpWire::Packed};
constexpr const char* kWireNames[] = {"fp32", "bf16", "int8"};
constexpr double kWireBytes[] = {4.0, 2.0, 1.0625};   // a value

// ---- CPU double references (the BF16 exchange first rounds each card's local partial to BF16, the packed one codes it) ----

void cpu_add_norm(const float* x, const float* p0, const float* p1, const float* w, float eps, int rows, int width,
                  bool bf16, std::vector<double>& out) {
    out.resize((size_t) rows * width);
    std::vector<double> s(width);
    for (int r = 0; r < rows; ++r) {
        const size_t o = (size_t) r * width;
        const float* xr = x + o;
        const float* a = p0 + o;
        const float* b = p1 + o;
        for (int i = 0; i < width; ++i) {
            const double va = bf16 ? (double) bk::f32_from_bf16(bk::bf16_from_f32(a[i])) : (double) a[i];
            const double vb = bf16 ? (double) bk::f32_from_bf16(bk::bf16_from_f32(b[i])) : (double) b[i];
            s[i] = va + vb;
        }
        double ss = 0.0;
        for (int i = 0; i < width; ++i) ss += s[i] * s[i];
        const double inv = 1.0 / std::sqrt(ss / (double) width + (double) eps);
        for (int i = 0; i < width; ++i) out[o + i] = (double) xr[i] + s[i] * inv * (double) w[i];
    }
}

void cpu_add_norm_pack(const float* x, const float* p0, const float* p1, const float* w, float eps, const float* w_next,
                       float eps_next, int rows, int width, bool bf16, std::vector<double>& out,
                       std::vector<double>& next) {
    cpu_add_norm(x, p0, p1, w, eps, rows, width, bf16, out);
    next.resize(out.size());
    for (int r = 0; r < rows; ++r) {
        const size_t o = (size_t) r * width;
        double ss = 0.0;
        for (int i = 0; i < width; ++i) ss += out[o + i] * out[o + i];
        const double inv = 1.0 / std::sqrt(ss / (double) width + (double) eps_next);
        for (int i = 0; i < width; ++i) next[o + i] = out[o + i] * inv * (double) w_next[i];
    }
}

void cpu_ffn_end(const float* x, const float* p0, const float* p1, const float* n_post, float eps_post,
                 const float* next_w, float eps, int rows, int width, bool bf16, std::vector<double>& out,
                 std::vector<double>& next) {
    out.resize((size_t) rows * width);
    if (next_w) next.resize(out.size());
    else next.clear();
    std::vector<double> s(width);
    for (int r = 0; r < rows; ++r) {
        const size_t o = (size_t) r * width;
        const float* xr = x + o;
        const float* a = p0 + o;
        const float* b = p1 + o;
        for (int i = 0; i < width; ++i) {
            const double va = bf16 ? (double) bk::f32_from_bf16(bk::bf16_from_f32(a[i])) : (double) a[i];
            const double vb = bf16 ? (double) bk::f32_from_bf16(bk::bf16_from_f32(b[i])) : (double) b[i];
            s[i] = va + vb;
        }
        double ss = 0.0;
        for (int i = 0; i < width; ++i) ss += s[i] * s[i];
        const double ip = 1.0 / std::sqrt(ss / (double) width + (double) eps_post);
        for (int i = 0; i < width; ++i) out[o + i] = (double) xr[i] + s[i] * ip * (double) n_post[i];
        if (!next_w) continue;
        ss = 0.0;
        for (int i = 0; i < width; ++i) ss += out[o + i] * out[o + i];
        const double in = 1.0 / std::sqrt(ss / (double) width + (double) eps);
        for (int i = 0; i < width; ++i) next[o + i] = out[o + i] * in * (double) next_w[i];
    }
}

}  // namespace

// The exchange beside the product that makes its partials (TpEarly): each card's own NVFP4 product, then its rows' sum, launched as
// a decode layer launches them, against the same two one after the other. Both cards' residuals and next inputs, bit for bit, over
// `kTimes` runs a shape (what could differ is what the exchange reads too early).
void beside_product(TestLinks& tl, cudaStream_t* st, std::mt19937& rng) {
    namespace wg = bk::wgemm;
    namespace np = bk::nvfp4p;
    constexpr int kTimes = 12, kMost = 64;
    static uint32_t seq = 0;
    for (const int64_t K : {(int64_t) 2048, (int64_t) 9984}) {   // the attention's output, the MLP's down
        uint8_t* w[2];
        void* act[2];
        float *y[2], *x[2], *nw[2], *next[2];
        uint16_t* out[2];
        uint32_t* ready[2];
        wg::Workspace ws[2];
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> h_x((size_t) kMost * kWidth), h_a((size_t) kMost * K), h_w(kWidth);
        for (float& v : h_x) v = 10.f * nd(rng);
        for (float& v : h_a) v = nd(rng);
        for (float& v : h_w) v = 1.f + 0.1f * nd(rng);
        const size_t wb = np::bytes(kWidth, K);
        const auto call = [&](int r) {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4, c.rounds = true;
            c.K = K;
            c.m[0] = {w[r], kWidth, nullptr, y[r], kWidth};
            return c;
        };
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "setDevice");
            std::vector<uint8_t> h(wb);
            for (uint8_t& b : h) b = (uint8_t) rng();
            for (size_t i = np::scale_offset(kWidth, K); i < wb; ++i) h[i] = (uint8_t) (0x30 + (h[i] & 15));
            check_cuda(cudaMalloc(&w[r], wb), "malloc w");
            check_cuda(cudaMemcpy(w[r], h.data(), wb, cudaMemcpyHostToDevice), "copy w");
            check_cuda(cudaMalloc(&act[r], wg::act_bytes(K)), "malloc act");
            check_cuda(cudaMalloc(&y[r], h_x.size() * 4), "malloc y");
            check_cuda(cudaMalloc(&x[r], h_x.size() * 4), "malloc x");
            check_cuda(cudaMalloc(&nw[r], kWidth * 4), "malloc weights");
            check_cuda(cudaMalloc(&next[r], kWidth * 4), "malloc weights");
            check_cuda(cudaMalloc(&out[r], h_x.size() * 2), "malloc out");
            check_cuda(cudaMalloc(&ready[r], kWidth / 128 * 4), "malloc ready");
            check_cuda(cudaMemset(ready[r], 0, kWidth / 128 * 4), "memset ready");
            check_cuda(cudaMemcpy(nw[r], h_w.data(), kWidth * 4, cudaMemcpyHostToDevice), "copy weights");
            check_cuda(cudaMemcpy(next[r], h_w.data(), kWidth * 4, cudaMemcpyHostToDevice), "copy weights");
            wg::workspace_need(call(r), ws[r].partial_floats, ws[r].tickets_n);
            if (ws[r].tickets_n) {
                check_cuda(cudaMalloc(&ws[r].partial, ws[r].partial_floats * 4), "malloc partial");
                check_cuda(cudaMalloc(&ws[r].tickets, ws[r].tickets_n * 4), "malloc tickets");
                check_cuda(cudaMemset(ws[r].tickets, 0, ws[r].tickets_n * 4), "memset tickets");
            }
            float* d_a;
            check_cuda(cudaMalloc(&d_a, h_a.size() * 4), "malloc a");
            check_cuda(cudaMemcpy(d_a, h_a.data(), h_a.size() * 4, cudaMemcpyHostToDevice), "copy a");
            wg::pack(d_a, K, K, kMost, act[r], st[r]);
            check_cuda(cudaStreamSynchronize(st[r]), "pack");
            cudaFree(d_a);
        }
        for (const int rows : {1, 5, 16, 24, 27, 48, 64}) {
            std::vector<float> want_x[2], got_x[2];
            std::vector<uint16_t> want_a[2], got_a[2];
            bool same = true, sym = true;
            int early = 0;
            for (int t = 0; t <= kTimes; ++t) {   // run 0: one after the other
                for (int r = 0; r < 2; ++r) host_to_device(x[r], h_x, rows, r, st[r], "x in");
                for (int r = 0; r < 2; ++r) check_cuda(cudaStreamSynchronize(st[r]), "x in");
                for (int r = 0; r < 2; ++r) {
                    check_cuda(cudaSetDevice(r), "setDevice");
                    const bk::PdlScope pdl(t > 0, true);
                    wg::Call c = call(r);
                    mg::TpEarly e;
                    if (t > 0) {
                        c.ready = ready[r], c.ready_seq = ++seq;
                        early = (int) (wg::early_rows(c) / 256 * 256);
                        e = {c.ready, c.ready_seq, early, t % 3 * 1500};
                    }
                    wg::gemm(c, act[r], rows, ws[r], st[r]);
                    mg::tp_allreduce_add_norm_pack(x[r], y[r], nw[r], 1e-6f, next[r], 1e-6f, out[r], rows, kWidth, tl.link[r], st[r], e);
                }
                for (int r = 0; r < 2; ++r) {
                    check_cuda(cudaSetDevice(r), "setDevice");
                    check_cuda(cudaStreamSynchronize(st[r]), "sync");
                    auto &gx = t ? got_x[r] : want_x[r];
                    auto &ga = t ? got_a[r] : want_a[r];
                    gx.resize((size_t) rows * kWidth), ga.resize((size_t) rows * kWidth);
                    check_cuda(cudaMemcpy(gx.data(), x[r], gx.size() * 4, cudaMemcpyDeviceToHost), "x out");
                    check_cuda(cudaMemcpy(ga.data(), out[r], ga.size() * 2, cudaMemcpyDeviceToHost), "act out");
                    if (t) same = same && gx == want_x[r] && ga == want_a[r];
                }
                if (*tl.err_h) same = false;
                if (!t) sym = want_x[0] == want_x[1] && want_a[0] == want_a[1] && want_x[0] != h_x;
            }
            if (!same || !sym) ++fails;
            std::printf("%s exchange beside its product     int8 rows=%3d K=%5lld early values=%4d sym=%d bitwise=%d over %d runs\n", same && sym ? "ok" : "FAIL",
                        rows, (long long) K, early, sym, same, kTimes);
        }
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(r);
            for (void* p : {(void*) w[r], act[r], (void*) y[r], (void*) x[r], (void*) nw[r], (void*) next[r], (void*) out[r], (void*) ready[r],
                            (void*) ws[r].partial, (void*) ws[r].tickets})
                if (p) cudaFree(p);
        }
    }
}

int main(int argc, char** argv) {
    bool bench = false, p2p = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
        if (std::strcmp(argv[i], "--p2p") == 0) p2p = true;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 2) {
        std::printf("skip: need 2 CUDA devices (found %d)\n", ndev);
        return 77;
    }

    if (p2p) {
        int fwd = 0, back = 0;
        check_cuda(cudaDeviceCanAccessPeer(&fwd, 0, 1), "canAccessPeer 0->1");
        check_cuda(cudaDeviceCanAccessPeer(&back, 1, 0), "canAccessPeer 1->0");
        if (!fwd || !back) {
            std::printf("skip: the cards have no peer access both ways (%d/%d)\n", fwd, back);
            return 77;
        }
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "setDevice");
            check_cuda(cudaDeviceEnablePeerAccess(1 - r, 0), "enablePeerAccess");
        }
    }

    cudaStream_t st[2] = {};
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "setDevice");
        check_cuda(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking), "streamCreate");
    }

    TestLinks tl;
    tl.init(kTileRows, true, p2p);
    TestLinks bl;
    bl.init(kBroadcastTileRows, false, p2p);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    const auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (float& f : v) f = dist(rng);
        return v;
    };
    std::vector<float> h_x = rnd((size_t) kMaxRows * kWidth);
    std::vector<float> h_y0 = rnd((size_t) kMaxRows * kWidth);
    std::vector<float> h_y1 = rnd((size_t) kMaxRows * kWidth);
    std::vector<float> h_w(kWidth), h_wn(kWidth), h_npost(kWidth), h_nextw(kWidth);
    for (int i = 0; i < kWidth; ++i) {
        h_w[i] = 1.0f + 0.2f * dist(rng);
        h_wn[i] = 1.0f + 0.2f * dist(rng);
        h_npost[i] = 1.0f + 0.2f * dist(rng);
        h_nextw[i] = 1.0f + 0.2f * dist(rng);
    }
    std::vector<uint16_t> h_act((size_t) kMaxRows * kWidth);
    for (uint16_t& v : h_act) v = bk::bf16_from_f32(dist(rng));
    std::vector<float> h_ysum(h_x.size());
    for (size_t i = 0; i < h_ysum.size(); ++i) h_ysum[i] = h_y0[i] + h_y1[i];

    float *d_x[2] = {}, *d_p[2] = {}, *d_xn[2] = {};
    float *d_w[2] = {}, *d_wn[2] = {}, *d_npost[2] = {}, *d_nextw[2] = {};
    uint16_t* d_act[2] = {};
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "setDevice");
        check_cuda(cudaMalloc(&d_x[r], (size_t) kMaxRows * kWidth * sizeof(float)), "malloc x");
        check_cuda(cudaMalloc(&d_p[r], (size_t) kMaxRows * kWidth * sizeof(float)), "malloc p");
        check_cuda(cudaMalloc(&d_xn[r], (size_t) kMaxRows * kWidth * sizeof(float)), "malloc xn");
        check_cuda(cudaMalloc(&d_act[r], (size_t) kMaxRows * kWidth * sizeof(uint16_t)), "malloc act");
        check_cuda(cudaMalloc(&d_w[r], (size_t) kWidth * sizeof(float)), "malloc w");
        check_cuda(cudaMalloc(&d_wn[r], (size_t) kWidth * sizeof(float)), "malloc wn");
        check_cuda(cudaMalloc(&d_npost[r], (size_t) kWidth * sizeof(float)), "malloc npost");
        check_cuda(cudaMalloc(&d_nextw[r], (size_t) kWidth * sizeof(float)), "malloc nextw");
        check_cuda(cudaMemcpy(d_w[r], h_w.data(), (size_t) kWidth * sizeof(float), cudaMemcpyHostToDevice), "cpy w");
        check_cuda(cudaMemcpy(d_wn[r], h_wn.data(), (size_t) kWidth * sizeof(float), cudaMemcpyHostToDevice), "cpy wn");
        check_cuda(cudaMemcpy(d_npost[r], h_npost.data(), (size_t) kWidth * sizeof(float), cudaMemcpyHostToDevice),
                   "cpy npost");
        check_cuda(cudaMemcpy(d_nextw[r], h_nextw.data(), (size_t) kWidth * sizeof(float), cudaMemcpyHostToDevice),
                   "cpy nextw");
    }
    check_cuda(cudaSetDevice(0), "setDevice 0");
    float *ref_x = nullptr, *ref_p = nullptr, *ref_xn = nullptr;
    uint16_t* ref_act = nullptr;
    check_cuda(cudaMalloc(&ref_x, (size_t) kMaxRows * kWidth * sizeof(float)), "malloc ref_x");
    check_cuda(cudaMalloc(&ref_p, (size_t) kMaxRows * kWidth * sizeof(float)), "malloc ref_p");
    check_cuda(cudaMalloc(&ref_xn, (size_t) kMaxRows * kWidth * sizeof(float)), "malloc ref_xn");
    check_cuda(cudaMalloc(&ref_act, (size_t) kMaxRows * kWidth * sizeof(uint16_t)), "malloc ref_act");
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "setDevice setup");
        check_cuda(cudaDeviceSynchronize(), "devSync setup");
    }

    const auto sync_both = [&](uint32_t* err_h) {
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "setDevice");
            check_cuda(cudaStreamSynchronize(st[r]), "sync");
        }
        if (*err_h != 0) {
            std::printf("FAIL: spin timeout triggered\n");
            ++fails;
        }
    };

    std::printf("Muse Glimmer TP parity: H=%d rows=1,16,64,512 tile_rows=%d (broadcast tile_rows=%d), inboxes in %s\n", kWidth,
                kTileRows, kBroadcastTileRows, p2p ? "the receiving card (P2P)" : "host memory");
    std::printf("  ref = current FP32 fused Basalt kernel, cpu = CPU double reference; max rel denominator floor = %.0e\n",
                kRelFloor);
    std::printf("  bf16-exchange cpu rounds each card's local partial to bf16 before summing, int8-exchange cpu codes it as its packed row\n");
    std::printf("  broadcast has no fused FP32 baseline: its bitwise check is against the input (CPU copy)\n");
    std::printf("  bounds: fp32 output vs ref abs<=1e-4 rel<=1e-2; bf16 out vs ref abs<=3e-2 rel<=2e-2; bf16-exchange\n");
    std::printf("          vs fp32 ref abs<=5e-2 rel<=1.5; cpu fp32 output abs<=1e-4 rel<=1e-2; cpu bf16 out abs<=3e-2 rel<=2e-2\n");
    std::printf("  bf16-exchange rel<=1.5: bf16 partial rounding can move a near-zero output by ~1e-2 with the 1e-2 floor\n");
    std::printf("  same = every row shared with the previous width is bitwise equal (1->16->64->512);\n");
    std::printf("  place = the full rows=64 output with rows 0 and 63 swapped matches the main output permuted\n");

    // 1. Broadcast parity: rank 0's x (FP32) and act (BF16) reach rank 1 exactly.
    {
        mg::TpLink links[2] = {bl.link[0], bl.link[1]};
        std::vector<float> prev_x;
        std::vector<uint16_t> prev_act;
        for (int rows : kRows) {
            const size_t n = (size_t) rows * kWidth;
            host_to_device(d_x[0], h_x, rows, 0, st[0], "up bcast x0");
            host_to_device(d_act[0], h_act, rows, 0, st[0], "up bcast act0");
            zero_dev(d_x[1], rows, 1, st[1], "zero bcast x1");
            zero_dev(d_act[1], rows, 1, st[1], "zero bcast act1");
            check_cuda(cudaSetDevice(1), "dev1");
            mg::tp_broadcast_recv(d_x[1], d_act[1], rows, kWidth, links[1], st[1]);
            check_cuda(cudaSetDevice(0), "dev0");
            mg::tp_broadcast_send(d_x[0], d_act[0], rows, kWidth, links[0], st[0]);
            sync_both(bl.err_h);
            const std::vector<float> gx = device_to_host(d_x[1], rows, 1, st[1], "down bcast x");
            const std::vector<uint16_t> ga = device_to_host(d_act[1], rows, 1, st[1], "down bcast act");
            const bool bitwise = std::memcmp(gx.data(), h_x.data(), n * sizeof(float)) == 0 &&
                                 std::memcmp(ga.data(), h_act.data(), n * sizeof(uint16_t)) == 0;
            const bool same = (prev_x.empty() || prefix_matches(gx, prev_x)) &&
                              (prev_act.empty() || prefix_matches(ga, prev_act));
            bool place = true;
            if (rows == 64) {
                const auto px = swapped_rows(h_x, rows, kWidth, 0, 63);
                const auto pa = swapped_rows(h_act, rows, kWidth, 0, 63);
                host_to_device(d_x[0], px, rows, 0, st[0], "place bcast x0");
                host_to_device(d_act[0], pa, rows, 0, st[0], "place bcast act0");
                zero_dev(d_x[1], rows, 1, st[1], "place zero bcast x1");
                zero_dev(d_act[1], rows, 1, st[1], "place zero bcast act1");
                check_cuda(cudaSetDevice(1), "dev1");
                mg::tp_broadcast_recv(d_x[1], d_act[1], rows, kWidth, links[1], st[1]);
                check_cuda(cudaSetDevice(0), "dev0");
                mg::tp_broadcast_send(d_x[0], d_act[0], rows, kWidth, links[0], st[0]);
                sync_both(bl.err_h);
                const std::vector<float> qx = device_to_host(d_x[1], rows, 1, st[1], "down place bcast x");
                const std::vector<uint16_t> qa = device_to_host(d_act[1], rows, 1, st[1], "down place bcast act");
                place = permuted_matches(qx, gx, rows, 0, 63) && permuted_matches(qa, ga, rows, 0, 63);
            }
            const Err ex = max_err(gx, h_x), ea = max_err(ga, h_act);
            const bool ok = bitwise && same && place;
            const char* place_txt = rows == 64 ? (place ? "1" : "0") : "-";
            std::printf("%s %-28s %-4s rows=%3d bitwise=%d same=%d place=%s x.cpu=%.2e/%.2e act.cpu=%.2e/%.2e\n",
                        ok ? "ok" : "FAIL", "tp_broadcast_send_recv", "fp32", rows, (int) bitwise, (int) same, place_txt,
                        ex.abs, ex.rel, ea.abs, ea.rel);
            fails += !ok;
            prev_x = gx;
            prev_act = ga;
        }
    }

    // 2. tp_allreduce_add_norm_pack vs add_norm_pack and the CPU reference, FP32, BF16 and packed exchange.
    {
        for (int variant = 0; variant < 3; ++variant) {
            const bool bf16 = variant == 1, packed = variant == 2, rounded = variant != 0;
            mg::TpLink links[2] = {tl.link[0], tl.link[1]};
            links[0].wire = links[1].wire = kWires[variant];
            std::vector<float> prev_x;
            std::vector<uint16_t> prev_act;
            for (int rows : kRows) {
                const size_t n = (size_t) rows * kWidth;
                host_to_device(d_x[0], h_x, rows, 0, st[0], "up x0");
                host_to_device(d_x[1], h_x, rows, 1, st[1], "up x1");
                host_to_device(d_p[0], h_y0, rows, 0, st[0], "up p0");
                host_to_device(d_p[1], h_y1, rows, 1, st[1], "up p1");
                zero_dev(d_act[0], rows, 0, st[0], "zero act0");
                zero_dev(d_act[1], rows, 1, st[1], "zero act1");
                host_to_device(ref_x, h_x, rows, 0, st[0], "up ref x");
                host_to_device(ref_p, h_ysum, rows, 0, st[0], "up ref p");
                zero_dev(ref_act, rows, 0, st[0], "zero ref act");
                check_cuda(cudaSetDevice(0), "dev0");
                mg::add_norm_pack(ref_x, ref_p, d_w[0], 1e-8f, d_wn[0], 1e-5f, ref_act, rows, kWidth, st[0]);
                check_cuda(cudaSetDevice(1), "dev1");
                mg::tp_allreduce_add_norm_pack(d_x[1], d_p[1], d_w[1], 1e-8f, d_wn[1], 1e-5f, d_act[1], rows, kWidth,
                                               links[1], st[1]);
                check_cuda(cudaSetDevice(0), "dev0");
                mg::tp_allreduce_add_norm_pack(d_x[0], d_p[0], d_w[0], 1e-8f, d_wn[0], 1e-5f, d_act[0], rows, kWidth,
                                               links[0], st[0]);
                sync_both(tl.err_h);
                const std::vector<float> gx0 = device_to_host(d_x[0], rows, 0, st[0], "down x0");
                const std::vector<float> gx1 = device_to_host(d_x[1], rows, 1, st[1], "down x1");
                const std::vector<uint16_t> ga0 = device_to_host(d_act[0], rows, 0, st[0], "down act0");
                const std::vector<uint16_t> ga1 = device_to_host(d_act[1], rows, 1, st[1], "down act1");
                const std::vector<float> rx = device_to_host(ref_x, rows, 0, st[0], "down ref x");
                const std::vector<uint16_t> ra = device_to_host(ref_act, rows, 0, st[0], "down ref act");
                std::vector<double> cx, ca;
                const std::vector<float> c0 = packed ? coded(h_y0, n) : h_y0, c1 = packed ? coded(h_y1, n) : h_y1;
                cpu_add_norm_pack(h_x.data(), c0.data(), c1.data(), h_w.data(), 1e-8f, h_wn.data(), 1e-5f, rows,
                                  kWidth, bf16, cx, ca);
                const Err x_ref = max_err(gx0, rx), a_ref = max_err(ga0, ra);
                const Err x_cpu = max_err(gx0, cx), a_cpu = max_err(ga0, ca);
                const bool sym = std::memcmp(gx0.data(), gx1.data(), n * sizeof(float)) == 0 &&
                                 std::memcmp(ga0.data(), ga1.data(), n * sizeof(uint16_t)) == 0;
                const bool same = (prev_x.empty() || prefix_matches(gx0, prev_x)) &&
                                  (prev_act.empty() || prefix_matches(ga0, prev_act));
                bool place = true;
                if (rows == 64) {
                    const auto px = swapped_rows(h_x, rows, kWidth, 0, 63);
                    const auto p0 = swapped_rows(h_y0, rows, kWidth, 0, 63);
                    const auto p1 = swapped_rows(h_y1, rows, kWidth, 0, 63);
                    host_to_device(d_x[0], px, rows, 0, st[0], "place x0");
                    host_to_device(d_x[1], px, rows, 1, st[1], "place x1");
                    host_to_device(d_p[0], p0, rows, 0, st[0], "place p0");
                    host_to_device(d_p[1], p1, rows, 1, st[1], "place p1");
                    zero_dev(d_act[0], rows, 0, st[0], "place zero act0");
                    zero_dev(d_act[1], rows, 1, st[1], "place zero act1");
                    check_cuda(cudaSetDevice(1), "dev1");
                    mg::tp_allreduce_add_norm_pack(d_x[1], d_p[1], d_w[1], 1e-8f, d_wn[1], 1e-5f, d_act[1], rows, kWidth,
                                                   links[1], st[1]);
                    check_cuda(cudaSetDevice(0), "dev0");
                    mg::tp_allreduce_add_norm_pack(d_x[0], d_p[0], d_w[0], 1e-8f, d_wn[0], 1e-5f, d_act[0], rows, kWidth,
                                                   links[0], st[0]);
                    sync_both(tl.err_h);
                    const std::vector<float> qx = device_to_host(d_x[0], rows, 0, st[0], "down place x");
                    const std::vector<uint16_t> qa = device_to_host(d_act[0], rows, 0, st[0], "down place act");
                    place = permuted_matches(qx, gx0, rows, 0, 63) && permuted_matches(qa, ga0, rows, 0, 63);
                }
                const bool x_ref_ok = x_ref.abs <= (rounded ? 5e-2 : 1e-4) && x_ref.rel <= (rounded ? 1.5 : 1e-2);
                const bool a_ref_ok = a_ref.abs <= (rounded ? 5e-2 : 3e-2) && a_ref.rel <= (rounded ? 1.5 : 2e-2);
                const bool x_cpu_ok = x_cpu.abs <= 1e-4 && x_cpu.rel <= 1e-2;
                const bool a_cpu_ok = a_cpu.abs <= 3e-2 && a_cpu.rel <= 2e-2;
                const bool ok = sym && same && place && x_ref_ok && a_ref_ok && x_cpu_ok && a_cpu_ok;
                const char* place_txt = rows == 64 ? (place ? "1" : "0") : "-";
                std::printf("%s %-28s %-4s rows=%3d sym=%d same=%d place=%s x.ref=%.2e/%.2e x.cpu=%.2e/%.2e "
                            "act.ref=%.2e/%.2e act.cpu=%.2e/%.2e\n",
                            ok ? "ok" : "FAIL", "tp_allreduce_add_norm_pack", kWireNames[variant], rows, (int) sym,
                            (int) same, place_txt, x_ref.abs, x_ref.rel, x_cpu.abs, x_cpu.rel, a_ref.abs, a_ref.rel,
                            a_cpu.abs, a_cpu.rel);
                fails += !ok;
                prev_x = gx0;
                prev_act = ga0;
            }
        }
    }

    // 3. tp_allreduce_add_norm vs add_norm and the CPU reference, FP32, BF16 and packed exchange.
    {
        for (int variant = 0; variant < 3; ++variant) {
            const bool bf16 = variant == 1, packed = variant == 2, rounded = variant != 0;
            mg::TpLink links[2] = {tl.link[0], tl.link[1]};
            links[0].wire = links[1].wire = kWires[variant];
            std::vector<float> prev_x;
            for (int rows : kRows) {
                const size_t n = (size_t) rows * kWidth;
                host_to_device(d_x[0], h_x, rows, 0, st[0], "up x0");
                host_to_device(d_x[1], h_x, rows, 1, st[1], "up x1");
                host_to_device(d_p[0], h_y0, rows, 0, st[0], "up p0");
                host_to_device(d_p[1], h_y1, rows, 1, st[1], "up p1");
                host_to_device(ref_x, h_x, rows, 0, st[0], "up ref x");
                host_to_device(ref_p, h_ysum, rows, 0, st[0], "up ref p");
                check_cuda(cudaSetDevice(0), "dev0");
                mg::add_norm(ref_x, ref_p, d_w[0], 1e-8f, rows, kWidth, st[0]);
                check_cuda(cudaSetDevice(1), "dev1");
                mg::tp_allreduce_add_norm(d_x[1], d_p[1], d_w[1], 1e-8f, rows, kWidth, links[1], st[1]);
                check_cuda(cudaSetDevice(0), "dev0");
                mg::tp_allreduce_add_norm(d_x[0], d_p[0], d_w[0], 1e-8f, rows, kWidth, links[0], st[0]);
                sync_both(tl.err_h);
                const std::vector<float> gx0 = device_to_host(d_x[0], rows, 0, st[0], "down x0");
                const std::vector<float> gx1 = device_to_host(d_x[1], rows, 1, st[1], "down x1");
                const std::vector<float> rx = device_to_host(ref_x, rows, 0, st[0], "down ref x");
                std::vector<double> cx;
                const std::vector<float> c0 = packed ? coded(h_y0, n) : h_y0, c1 = packed ? coded(h_y1, n) : h_y1;
                cpu_add_norm(h_x.data(), c0.data(), c1.data(), h_w.data(), 1e-8f, rows, kWidth, bf16, cx);
                const Err x_ref = max_err(gx0, rx), x_cpu = max_err(gx0, cx);
                const bool sym = std::memcmp(gx0.data(), gx1.data(), n * sizeof(float)) == 0;
                const bool same = prev_x.empty() || prefix_matches(gx0, prev_x);
                bool place = true;
                if (rows == 64) {
                    const auto px = swapped_rows(h_x, rows, kWidth, 0, 63);
                    const auto p0 = swapped_rows(h_y0, rows, kWidth, 0, 63);
                    const auto p1 = swapped_rows(h_y1, rows, kWidth, 0, 63);
                    host_to_device(d_x[0], px, rows, 0, st[0], "place x0");
                    host_to_device(d_x[1], px, rows, 1, st[1], "place x1");
                    host_to_device(d_p[0], p0, rows, 0, st[0], "place p0");
                    host_to_device(d_p[1], p1, rows, 1, st[1], "place p1");
                    check_cuda(cudaSetDevice(1), "dev1");
                    mg::tp_allreduce_add_norm(d_x[1], d_p[1], d_w[1], 1e-8f, rows, kWidth, links[1], st[1]);
                    check_cuda(cudaSetDevice(0), "dev0");
                    mg::tp_allreduce_add_norm(d_x[0], d_p[0], d_w[0], 1e-8f, rows, kWidth, links[0], st[0]);
                    sync_both(tl.err_h);
                    const std::vector<float> qx = device_to_host(d_x[0], rows, 0, st[0], "down place x");
                    place = permuted_matches(qx, gx0, rows, 0, 63);
                }
                const bool x_ref_ok = x_ref.abs <= (rounded ? 5e-2 : 1e-4) && x_ref.rel <= (rounded ? 1.5 : 1e-2);
                const bool x_cpu_ok = x_cpu.abs <= 1e-4 && x_cpu.rel <= 1e-2;
                const bool ok = sym && same && place && x_ref_ok && x_cpu_ok;
                const char* place_txt = rows == 64 ? (place ? "1" : "0") : "-";
                std::printf("%s %-28s %-4s rows=%3d sym=%d same=%d place=%s x.ref=%.2e/%.2e x.cpu=%.2e/%.2e\n",
                            ok ? "ok" : "FAIL", "tp_allreduce_add_norm", kWireNames[variant], rows, (int) sym, (int) same,
                            place_txt, x_ref.abs, x_ref.rel, x_cpu.abs, x_cpu.rel);
                fails += !ok;
                prev_x = gx0;
            }
        }
    }

    // 4. tp_allreduce_ffn_end vs ffn_end and the CPU reference: no next norm, act out, xn out, FP32, BF16 and packed.
    {
        for (int variant = 0; variant < 3; ++variant) {
            const bool bf16 = variant == 1, packed = variant == 2, rounded = variant != 0;
            mg::TpLink links[2] = {tl.link[0], tl.link[1]};
            links[0].wire = links[1].wire = kWires[variant];
            for (int mode = 0; mode < 3; ++mode) {
                const bool has_next = mode != 0;
                std::vector<float> prev_x;
                std::vector<float> prev_xn;
                std::vector<uint16_t> prev_act;
                for (int rows : kRows) {
                    const size_t n = (size_t) rows * kWidth;
                    host_to_device(d_x[0], h_x, rows, 0, st[0], "up x0");
                    host_to_device(d_x[1], h_x, rows, 1, st[1], "up x1");
                    host_to_device(d_p[0], h_y0, rows, 0, st[0], "up p0");
                    host_to_device(d_p[1], h_y1, rows, 1, st[1], "up p1");
                    if (mode == 1) {
                        zero_dev(d_act[0], rows, 0, st[0], "zero act0");
                        zero_dev(d_act[1], rows, 1, st[1], "zero act1");
                        zero_dev(ref_act, rows, 0, st[0], "zero ref act");
                    } else if (mode == 2) {
                        zero_dev(d_xn[0], rows, 0, st[0], "zero xn0");
                        zero_dev(d_xn[1], rows, 1, st[1], "zero xn1");
                        zero_dev(ref_xn, rows, 0, st[0], "zero ref xn");
                    }
                    host_to_device(ref_x, h_x, rows, 0, st[0], "up ref x");
                    host_to_device(ref_p, h_ysum, rows, 0, st[0], "up ref p");
                    check_cuda(cudaSetDevice(0), "dev0");
                    mg::FfnEnd rfe;
                    rfe.x = ref_x, rfe.mlp = ref_p, rfe.n_post = d_npost[0], rfe.eps_post = 1e-8f, rfe.eps = 1e-5f;
                    if (has_next) rfe.next_w = d_nextw[0];
                    if (mode == 1) rfe.act = ref_act;
                    if (mode == 2) rfe.xn = ref_xn;
                    mg::ffn_end(rfe, rows, kWidth, st[0]);
                    mg::FfnEnd fe0, fe1;
                    fe0.x = d_x[0], fe0.mlp = d_p[0], fe0.n_post = d_npost[0], fe0.eps_post = 1e-8f, fe0.eps = 1e-5f;
                    fe1.x = d_x[1], fe1.mlp = d_p[1], fe1.n_post = d_npost[1], fe1.eps_post = 1e-8f, fe1.eps = 1e-5f;
                    if (has_next) fe0.next_w = d_nextw[0], fe1.next_w = d_nextw[1];
                    if (mode == 1) fe0.act = d_act[0], fe1.act = d_act[1];
                    if (mode == 2) fe0.xn = d_xn[0], fe1.xn = d_xn[1];
                    check_cuda(cudaSetDevice(1), "dev1");
                    mg::tp_allreduce_ffn_end(fe1, rows, kWidth, links[1], st[1]);
                    check_cuda(cudaSetDevice(0), "dev0");
                    mg::tp_allreduce_ffn_end(fe0, rows, kWidth, links[0], st[0]);
                    sync_both(tl.err_h);
                    const std::vector<float> gx0 = device_to_host(d_x[0], rows, 0, st[0], "down x0");
                    const std::vector<float> gx1 = device_to_host(d_x[1], rows, 1, st[1], "down x1");
                    const std::vector<float> rx = device_to_host(ref_x, rows, 0, st[0], "down ref x");
                    std::vector<double> cx, cnext;
                    const std::vector<float> c0 = packed ? coded(h_y0, n) : h_y0, c1 = packed ? coded(h_y1, n) : h_y1;
                    cpu_ffn_end(h_x.data(), c0.data(), c1.data(), h_npost.data(), 1e-8f,
                                has_next ? h_nextw.data() : nullptr, 1e-5f, rows, kWidth, bf16, cx, cnext);
                    const Err x_ref = max_err(gx0, rx), x_cpu = max_err(gx0, cx);
                    bool sym = std::memcmp(gx0.data(), gx1.data(), n * sizeof(float)) == 0;
                    bool same = prev_x.empty() || prefix_matches(gx0, prev_x);
                    std::vector<float> gn0, gn1, rn;
                    std::vector<uint16_t> ga0, ga1, ra;
                    Err n_ref, n_cpu;
                    if (mode == 1) {
                        ga0 = device_to_host(d_act[0], rows, 0, st[0], "down act0");
                        ga1 = device_to_host(d_act[1], rows, 1, st[1], "down act1");
                        ra = device_to_host(ref_act, rows, 0, st[0], "down ref act");
                        n_ref = max_err(ga0, ra);
                        n_cpu = max_err(ga0, cnext);
                        sym = sym && std::memcmp(ga0.data(), ga1.data(), n * sizeof(uint16_t)) == 0;
                        same = same && (prev_act.empty() || prefix_matches(ga0, prev_act));
                    } else if (mode == 2) {
                        gn0 = device_to_host(d_xn[0], rows, 0, st[0], "down xn0");
                        gn1 = device_to_host(d_xn[1], rows, 1, st[1], "down xn1");
                        rn = device_to_host(ref_xn, rows, 0, st[0], "down ref xn");
                        n_ref = max_err(gn0, rn);
                        n_cpu = max_err(gn0, cnext);
                        sym = sym && std::memcmp(gn0.data(), gn1.data(), n * sizeof(float)) == 0;
                        same = same && (prev_xn.empty() || prefix_matches(gn0, prev_xn));
                    }
                    bool place = true;
                    if (rows == 64) {
                        const auto px = swapped_rows(h_x, rows, kWidth, 0, 63);
                        const auto p0 = swapped_rows(h_y0, rows, kWidth, 0, 63);
                        const auto p1 = swapped_rows(h_y1, rows, kWidth, 0, 63);
                        host_to_device(d_x[0], px, rows, 0, st[0], "place x0");
                        host_to_device(d_x[1], px, rows, 1, st[1], "place x1");
                        host_to_device(d_p[0], p0, rows, 0, st[0], "place p0");
                        host_to_device(d_p[1], p1, rows, 1, st[1], "place p1");
                        if (mode == 1) {
                            zero_dev(d_act[0], rows, 0, st[0], "place zero act0");
                            zero_dev(d_act[1], rows, 1, st[1], "place zero act1");
                        } else if (mode == 2) {
                            zero_dev(d_xn[0], rows, 0, st[0], "place zero xn0");
                            zero_dev(d_xn[1], rows, 1, st[1], "place zero xn1");
                        }
                        mg::FfnEnd q0, q1;
                        q0.x = d_x[0], q0.mlp = d_p[0], q0.n_post = d_npost[0], q0.eps_post = 1e-8f, q0.eps = 1e-5f;
                        q1.x = d_x[1], q1.mlp = d_p[1], q1.n_post = d_npost[1], q1.eps_post = 1e-8f, q1.eps = 1e-5f;
                        if (has_next) q0.next_w = d_nextw[0], q1.next_w = d_nextw[1];
                        if (mode == 1) q0.act = d_act[0], q1.act = d_act[1];
                        if (mode == 2) q0.xn = d_xn[0], q1.xn = d_xn[1];
                        check_cuda(cudaSetDevice(1), "dev1");
                        mg::tp_allreduce_ffn_end(q1, rows, kWidth, links[1], st[1]);
                        check_cuda(cudaSetDevice(0), "dev0");
                        mg::tp_allreduce_ffn_end(q0, rows, kWidth, links[0], st[0]);
                        sync_both(tl.err_h);
                        const std::vector<float> qx = device_to_host(d_x[0], rows, 0, st[0], "down place x");
                        place = permuted_matches(qx, gx0, rows, 0, 63);
                        if (mode == 1) {
                            const std::vector<uint16_t> qa = device_to_host(d_act[0], rows, 0, st[0], "down place act");
                            place = place && permuted_matches(qa, ga0, rows, 0, 63);
                        } else if (mode == 2) {
                            const std::vector<float> qn = device_to_host(d_xn[0], rows, 0, st[0], "down place xn");
                            place = place && permuted_matches(qn, gn0, rows, 0, 63);
                        }
                    }
                    const bool x_ref_ok = x_ref.abs <= (rounded ? 5e-2 : 1e-4) && x_ref.rel <= (rounded ? 1.5 : 1e-2);
                    const bool x_cpu_ok = x_cpu.abs <= 1e-4 && x_cpu.rel <= 1e-2;
                    bool next_ok = true;
                    if (mode == 1) {
                        next_ok = n_ref.abs <= (rounded ? 5e-2 : 3e-2) && n_ref.rel <= (rounded ? 1.5 : 2e-2) &&
                                  n_cpu.abs <= 3e-2 && n_cpu.rel <= 2e-2;
                    } else if (mode == 2) {
                        next_ok = n_ref.abs <= (rounded ? 5e-2 : 1e-4) && n_ref.rel <= (rounded ? 1.5 : 1e-2) &&
                                  n_cpu.abs <= 1e-4 && n_cpu.rel <= 1e-2;
                    }
                    const bool ok = sym && same && place && x_ref_ok && x_cpu_ok && next_ok;
                    const char* place_txt = rows == 64 ? (place ? "1" : "0") : "-";
                    const char* next_name = mode == 1 ? "act" : "xn";
                    if (mode == 0) {
                        std::printf("%s %-28s %-4s rows=%3d next=none sym=%d same=%d place=%s x.ref=%.2e/%.2e "
                                    "x.cpu=%.2e/%.2e\n",
                                    ok ? "ok" : "FAIL", "tp_allreduce_ffn_end", kWireNames[variant], rows, (int) sym,
                                    (int) same, place_txt, x_ref.abs, x_ref.rel, x_cpu.abs, x_cpu.rel);
                    } else {
                        std::printf("%s %-28s %-4s rows=%3d next=%-3s sym=%d same=%d place=%s x.ref=%.2e/%.2e "
                                    "x.cpu=%.2e/%.2e %s.ref=%.2e/%.2e %s.cpu=%.2e/%.2e\n",
                                    ok ? "ok" : "FAIL", "tp_allreduce_ffn_end", kWireNames[variant], rows, next_name,
                                    (int) sym, (int) same, place_txt, x_ref.abs, x_ref.rel, x_cpu.abs, x_cpu.rel,
                                    next_name, n_ref.abs, n_ref.rel, next_name, n_cpu.abs, n_cpu.rel);
                    }
                    fails += !ok;
                    prev_x = gx0;
                    if (mode == 1) prev_act = ga0;
                    else if (mode == 2) prev_xn = gn0;
                }
            }
        }
    }

    // The prompt chunks' sum: each card packs its partial (tp_pack_rows), the packed rows cross by a copy, both cards sum them.
    // Against the FP32 fused kernel over the exact sum and against the CPU's double sum of the coded partials.
    {
        const size_t rb = bk::tp_row_bytes(kWidth);
        uint8_t* d_box[2][2] = {};   // [card][partial]
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "dev");
            for (uint8_t*& b : d_box[r]) check_cuda(cudaMalloc(&b, (size_t) kMaxRows * rb), "malloc packed");
        }
        std::vector<float> prev_x;
        for (int rows : kRows) {
            const size_t n = (size_t) rows * kWidth;
            const auto run = [&](const std::vector<float>& x, const std::vector<float>& y0, const std::vector<float>& y1) {
                for (int r = 0; r < 2; ++r) {
                    host_to_device(d_x[r], x, rows, r, st[r], "up x");
                    host_to_device(d_p[r], r == 0 ? y0 : y1, rows, r, st[r], "up p");
                    check_cuda(cudaSetDevice(r), "dev");
                    bk::tp_pack_rows(d_p[r], d_box[r][r], rows, kWidth, st[r]);
                    check_cuda(cudaStreamSynchronize(st[r]), "sync pack");
                }
                for (int r = 0; r < 2; ++r) {
                    check_cuda(cudaSetDevice(r), "dev");
                    check_cuda(cudaMemcpyPeerAsync(d_box[r][1 - r], r, d_box[1 - r][1 - r], 1 - r, (size_t) rows * rb, st[r]), "cross");
                    mg::tp_sum_add_norm(d_x[r], d_box[r][0], d_box[r][1], d_w[r], 1e-8f, rows, kWidth, st[r]);
                }
            };
            run(h_x, h_y0, h_y1);
            const std::vector<float> g0 = device_to_host(d_x[0], rows, 0, st[0], "down x0"), g1 = device_to_host(d_x[1], rows, 1, st[1], "down x1");
            host_to_device(ref_x, h_x, rows, 0, st[0], "up ref x");
            host_to_device(ref_p, h_ysum, rows, 0, st[0], "up ref p");
            check_cuda(cudaSetDevice(0), "dev0");
            mg::add_norm(ref_x, ref_p, d_w[0], 1e-8f, rows, kWidth, st[0]);
            const std::vector<float> rx = device_to_host(ref_x, rows, 0, st[0], "down ref x");
            const std::vector<float> c0 = coded(h_y0, n), c1 = coded(h_y1, n);
            std::vector<double> cx;
            cpu_add_norm(h_x.data(), c0.data(), c1.data(), h_w.data(), 1e-8f, rows, kWidth, false, cx);
            const Err to_ref = max_err(g0, rx), to_cpu = max_err(g0, cx);
            const bool sym = std::memcmp(g0.data(), g1.data(), n * sizeof(float)) == 0;
            const bool same = prev_x.empty() || prefix_matches(g0, prev_x);
            bool place = true;
            if (rows == 64) {
                run(swapped_rows(h_x, rows, kWidth, 0, 63), swapped_rows(h_y0, rows, kWidth, 0, 63), swapped_rows(h_y1, rows, kWidth, 0, 63));
                place = permuted_matches(device_to_host(d_x[0], rows, 0, st[0], "down place x"), g0, rows, 0, 63);
            }
            const bool ok = sym && same && place && to_ref.abs <= 5e-2 && to_cpu.abs <= 1e-4 && to_cpu.rel <= 1e-2;
            std::printf("%s %-28s %-4s rows=%3d sym=%d same=%d place=%s x.ref=%.2e/%.2e x.cpu=%.2e/%.2e\n", ok ? "ok" : "FAIL",
                        "tp_pack_rows+sum_add_norm", "int8", rows, (int) sym, (int) same, rows == 64 ? (place ? "1" : "0") : "-",
                        to_ref.abs, to_ref.rel, to_cpu.abs, to_cpu.rel);
            fails += !ok;
            prev_x = g0;
        }
        for (int r = 0; r < 2; ++r) tl.link[r].wire = mg::TpWire::Packed;
    beside_product(tl, st, rng);

    if (bench) {
            // a whole prompt chunk in buffers of its own, one launch a sync: past the L2 and with no launch beside it
            constexpr int rows = 2048;
            check_cuda(cudaSetDevice(0), "dev0");
            float *y = nullptr, *x = nullptr;
            uint8_t* box[2] = {};
            const size_t n = (size_t) rows * kWidth;
            check_cuda(cudaMalloc(&y, n * 4), "malloc bench y");
            check_cuda(cudaMalloc(&x, n * 4), "malloc bench x");
            for (uint8_t*& p : box) check_cuda(cudaMalloc(&p, (size_t) rows * rb), "malloc bench packed");
            check_cuda(cudaMemset(x, 0, n * 4), "memset bench x");
            for (int r = 0; r < rows; r += kMaxRows)
                check_cuda(cudaMemcpy(y + (size_t) r * kWidth, h_y0.data(), (size_t) kMaxRows * kWidth * 4, cudaMemcpyHostToDevice), "up bench y");
            const auto best_us = [&](auto&& launch) {
                double best = 1e30;
                for (int i = 0; i < 40; ++i) {
                    check_cuda(cudaStreamSynchronize(st[0]), "sync bench");
                    const auto t0 = std::chrono::steady_clock::now();
                    launch();
                    check_cuda(cudaStreamSynchronize(st[0]), "sync bench");
                    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
                return best;
            };
            const double copy = best_us([&] { cudaMemcpyAsync(x, y, n * 4, cudaMemcpyDeviceToDevice, st[0]); });
            const double tp = best_us([&] { bk::tp_pack_rows(y, box[0], rows, kWidth, st[0]); });
            bk::tp_pack_rows(y, box[1], rows, kWidth, st[0]);
            const double ts = best_us([&] { mg::tp_sum_add_norm(x, box[0], box[1], d_w[0], 1e-8f, rows, kWidth, st[0]); });
            const double fp32 = (double) n * 4, packed = (double) rows * (double) rb;
            std::printf("\n=== PROMPT SUM MICROBENCH (H=%d, %d rows) ===\n", kWidth, rows);
            std::printf("device copy      %.1f us  %.1f GB/s\n", copy, 2 * fp32 / copy / 1e3);
            std::printf("tp_pack_rows     %.1f us  %.1f GB/s\n", tp, (fp32 + packed) / tp / 1e3);
            std::printf("tp_sum_add_norm  %.1f us  %.1f GB/s\n", ts, (2 * fp32 + 2 * packed) / ts / 1e3);
            cudaFree(y);
            cudaFree(x);
            for (uint8_t* p : box) cudaFree(p);
        }
        for (int r = 0; r < 2; ++r) {
            check_cuda(cudaSetDevice(r), "dev");
            for (uint8_t* b : d_box[r]) cudaFree(b);
        }
    }

    if (bench) {
        // Restore full random inputs for the timing graphs.
        host_to_device(d_x[0], h_x, kMaxRows, 0, st[0], "bench x0");
        host_to_device(d_x[1], h_x, kMaxRows, 1, st[1], "bench x1");
        host_to_device(d_p[0], h_y0, kMaxRows, 0, st[0], "bench p0");
        host_to_device(d_p[1], h_y1, kMaxRows, 1, st[1], "bench p1");
        host_to_device(d_act[0], h_act, kMaxRows, 0, st[0], "bench act0");
        check_cuda(cudaSetDevice(0), "dev0");
        check_cuda(cudaStreamSynchronize(st[0]), "sync bench0");
        check_cuda(cudaSetDevice(1), "dev1");
        check_cuda(cudaStreamSynchronize(st[1]), "sync bench1");

        const auto bench_us = [&](uint32_t* err_h, int calls, int replays, auto&& launch) {
            cudaGraph_t gr[2] = {};
            cudaGraphExec_t gx[2] = {};
            for (int r = 0; r < 2; ++r) {
                check_cuda(cudaSetDevice(r), "dev");
                check_cuda(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeThreadLocal), "beginCapture");
                for (int i = 0; i < calls; ++i) launch(r, st[r]);
                check_cuda(cudaStreamEndCapture(st[r], &gr[r]), "endCapture");
                check_cuda(cudaGraphInstantiate(&gx[r], gr[r], nullptr, nullptr, 0), "instantiate");
            }
            const auto replay = [&] {
                check_cuda(cudaSetDevice(1), "dev1");
                check_cuda(cudaGraphLaunch(gx[1], st[1]), "launch1");
                check_cuda(cudaSetDevice(0), "dev0");
                check_cuda(cudaGraphLaunch(gx[0], st[0]), "launch0");
                sync_both(err_h);
            };
            for (int i = 0; i < 2; ++i) replay();
            std::vector<double> ms;
            ms.reserve(replays);
            for (int i = 0; i < replays; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                replay();
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            for (int r = 0; r < 2; ++r) {
                check_cuda(cudaSetDevice(r), "dev");
                cudaGraphExecDestroy(gx[r]);
                cudaGraphDestroy(gr[r]);
            }
            return ms[ms.size() / 2] * 1000.0 / calls;
        };

        const auto print_bench = [&](const char* op, const char* variant, int rows, double bytes, double us) {
            std::printf("%-28s %-8s rows=%3d  bytes=%9.0f  us/call=%7.2f  GB/s=%6.1f\n", op,
                        variant, rows, bytes, us, bytes / us / 1e3);
        };

        std::printf("\n=== TP KERNEL MICROBENCH (H=%d, tile_rows=%d, broadcast tile_rows=%d) ===\n", kWidth, kTileRows,
                    kBroadcastTileRows);
        std::printf("  us/call = median graph replay of 16 calls (allreduce), one call per replay (broadcast), both cards synced;\n");
        std::printf("  GB/s = slab bytes / time, counting a write and a read of every exchanged payload on both cards:\n");
        std::printf("    allreduce: 4*rows*H*(4 fp32, 2 bf16, 1.0625 int8)   broadcast: 2*rows*H*(4+2)\n");

        {
            mg::TpLink links[2] = {bl.link[0], bl.link[1]};
            for (int rows : kBenchRows) {
                const double bytes = 2.0 * rows * kWidth * (4 + 2);
                const auto launch = [&](int r, cudaStream_t s) {
                    if (r == 0) mg::tp_broadcast_send(d_x[0], d_act[0], rows, kWidth, links[0], s);
                    else mg::tp_broadcast_recv(d_x[1], d_act[1], rows, kWidth, links[1], s);
                };
                print_bench("tp_broadcast_send_recv", "fp32/bf16", rows, bytes, bench_us(bl.err_h, 1, 50, launch));
            }
        }
        for (int variant = 0; variant < 3; ++variant) {
            mg::TpLink links[2] = {tl.link[0], tl.link[1]};
            links[0].wire = links[1].wire = kWires[variant];
            const double elem = kWireBytes[variant];
            for (int rows : kBenchRows) {
                const double bytes = 4.0 * rows * kWidth * elem;
                const auto launch_pack = [&](int r, cudaStream_t s) {
                    mg::tp_allreduce_add_norm_pack(d_x[r], d_p[r], d_w[r], 1e-8f, d_wn[r], 1e-5f, d_act[r], rows, kWidth,
                                                   links[r], s);
                };
                print_bench("tp_allreduce_add_norm_pack", kWireNames[variant], rows, bytes,
                            bench_us(tl.err_h, 16, 7, launch_pack));
                const auto launch_norm = [&](int r, cudaStream_t s) {
                    mg::tp_allreduce_add_norm(d_x[r], d_p[r], d_w[r], 1e-8f, rows, kWidth, links[r], s);
                };
                print_bench("tp_allreduce_add_norm", kWireNames[variant], rows, bytes,
                            bench_us(tl.err_h, 16, 7, launch_norm));
                const auto launch_ffn = [&](int r, cudaStream_t s) {
                    mg::FfnEnd fe{d_x[r], d_p[r], d_npost[r], 1e-8f, 1e-5f, d_nextw[r], d_act[r], nullptr};
                    mg::tp_allreduce_ffn_end(fe, rows, kWidth, links[r], s);
                };
                print_bench("tp_allreduce_ffn_end", kWireNames[variant], rows, bytes,
                            bench_us(tl.err_h, 16, 7, launch_ffn));
            }
        }

        // 104-node CUDA graph replay microbench (separate from the per-kernel lines above).
        std::printf("\n=== 104-NODE CUDA GRAPH BENCH (H=%d fused AllReduce+Norm) ===\n", kWidth);
        for (int shape = 0; shape < 12; ++shape) {
            constexpr int kShapeRows[] = {1, 8, 16, 64};
            const int variant = shape / 4, rows = kShapeRows[shape % 4];
            mg::TpLink links[2] = {tl.link[0], tl.link[1]};
            links[0].wire = links[1].wire = kWires[variant];
            cudaGraph_t gr[2] = {};
            cudaGraphExec_t gx[2] = {};
            for (int r = 0; r < 2; ++r) {
                check_cuda(cudaSetDevice(r), "dev");
                check_cuda(cudaStreamBeginCapture(st[r], cudaStreamCaptureModeThreadLocal), "beginCapture");
                for (int n = 0; n < kNodes; ++n) {
                    if ((n & 1) == 0) {
                        mg::tp_allreduce_add_norm_pack(d_x[r], d_p[r], d_w[r], 1e-8f, d_wn[r], 1e-5f, d_act[r], rows, kWidth,
                                                       links[r], st[r]);
                    } else {
                        mg::FfnEnd fe{d_x[r], d_p[r], d_w[r], 1e-8f, 1e-5f, d_wn[r], d_act[r], nullptr};
                        mg::tp_allreduce_ffn_end(fe, rows, kWidth, links[r], st[r]);
                    }
                }
                check_cuda(cudaStreamEndCapture(st[r], &gr[r]), "endCapture");
                check_cuda(cudaGraphInstantiate(&gx[r], gr[r], nullptr, nullptr, 0), "instantiate");
            }
            for (int w = 0; w < 10; ++w) {
                check_cuda(cudaSetDevice(1), "dev1"); check_cuda(cudaGraphLaunch(gx[1], st[1]), "launch1");
                check_cuda(cudaSetDevice(0), "dev0"); check_cuda(cudaGraphLaunch(gx[0], st[0]), "launch0");
                sync_both(tl.err_h);
            }
            std::vector<double> ms;
            ms.reserve(50);
            for (int i = 0; i < 50; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                check_cuda(cudaSetDevice(1), "dev1"); check_cuda(cudaGraphLaunch(gx[1], st[1]), "launch1");
                check_cuda(cudaSetDevice(0), "dev0"); check_cuda(cudaGraphLaunch(gx[0], st[0]), "launch0");
                sync_both(tl.err_h);
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2];
            const double p95 = ms[(95 * (ms.size() - 1)) / 100];
            std::printf("%s rows=%2d (%4.0f KiB/sync): min=%.3f ms  med=%.3f ms (%.2f us/sync)  p95=%.3f ms\n", kWireNames[variant],
                        rows, rows * kWidth * kWireBytes[variant] / 1024, ms.front(), med, med * 1000.0 / kNodes, p95);
            for (int r = 0; r < 2; ++r) {
                check_cuda(cudaSetDevice(r), "dev");
                cudaGraphExecDestroy(gx[r]);
                cudaGraphDestroy(gr[r]);
            }
        }
    }

    check_cuda(cudaSetDevice(0), "dev0");
    cudaFree(ref_x); cudaFree(ref_p); cudaFree(ref_xn); cudaFree(ref_act);
    for (int r = 0; r < 2; ++r) {
        check_cuda(cudaSetDevice(r), "dev");
        cudaFree(d_x[r]); cudaFree(d_p[r]); cudaFree(d_xn[r]); cudaFree(d_act[r]);
        cudaFree(d_w[r]); cudaFree(d_wn[r]); cudaFree(d_npost[r]); cudaFree(d_nextw[r]);
        cudaStreamDestroy(st[r]);
    }
    return fails ? 1 : 0;
}
