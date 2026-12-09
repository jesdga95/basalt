// tests/models/qwen4exp/kernels/gdn_commit_fuse_bench.cpp - what a commit folded into the next window's recurrence
// would cost, at Qwen4-35B-A3B's GDN geometry over its 30 GDN layers (synthetic, GPU, no model).
//
//     build/gdn_commit_fuse_bench
//
// Batch (segments of their own states, one per slot): the window's recurrence (dec_gdn_gates + dec_gdn_rec_seg_split)
// at `t` rows a segment and at t + k rows (k replayed rows ahead of the window's own), and the commit of k kept rows
// (gdn_commit_layers_seg). Solo: dec_gdn_rec at t and t + k rows, and gdn_commit_layers of k rows. Each as a CUDA
// graph over the layers, its states past what the L2 holds; microseconds a window and the state's GB/s. The fold saves
// the commit's read of the state and adds the replayed rows' cost: saving ~ commit / 2 - (rec(t + k) - rec(t)).
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int N = 2048, HK = 16, HV = 32, S = 128, C = 2 * HK * S + HV * S, ZV = HV * S, NL = 30;
constexpr size_t SF = (size_t) S * HV * S + (size_t) C * 3;   // a layer's state and conv history, floats
constexpr float EPS = 1e-6f;

#define CK(x)                                                                                    \
    do {                                                                                         \
        const cudaError_t e_ = (x);                                                              \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("CUDA %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

template<typename V> V* upload(const std::vector<V>& h) {
    V* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(V) + 64));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice));
    return d;
}
std::vector<float> randn(size_t n, float sd, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
float* dev_randn(size_t n, float sd, std::mt19937& rng) { return upload(randn(n, sd, rng)); }
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One layer's constants, shared by every layer (the bench reads states, not weights).
struct Consts {
    float *conv_w, *dt, *ssm_a, *gamma;
    uint16_t *wa, *wb;
};
Consts make_consts(std::mt19937& rng) {
    Consts k{};
    k.conv_w = dev_randn((size_t) C * 4, 0.5f, rng);
    std::vector<float> dt = randn(HV, 1.f, rng), sa(HV), gm(S);
    for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
    for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
    k.dt = upload(dt); k.ssm_a = upload(sa); k.gamma = upload(gm);
    std::vector<uint16_t> a((size_t) HV * N), b((size_t) HV * N);
    std::normal_distribution<float> nd(0.f, 0.03f);
    for (auto& v : a) v = bf16(nd(rng));
    for (auto& v : b) v = bf16(nd(rng));
    k.wa = upload(a); k.wb = upload(b);
    return k;
}

// A window's rows: activations, the per-layer saved rows the commit reads, outputs.
struct Rows {
    int R;
    float *x, *z, *o, *y, *gates, *qL, *hL, *gL, *bL;
    void* yq;
};
Rows make_rows(int R, std::mt19937& rng) {
    Rows w{};
    w.R = R;
    w.x = dev_randn((size_t) R * N, 1.f, rng);
    w.z = dev_randn((size_t) R * ZV, 1.f, rng);
    w.qL = dev_randn((size_t) NL * R * C, 1.f, rng);
    CK(cudaMalloc(&w.o, (size_t) R * ZV * 4)); CK(cudaMalloc(&w.y, (size_t) R * ZV * 4));
    CK(cudaMalloc(&w.gates, (size_t) 2 * R * HV * 4));
    CK(cudaMalloc(&w.hL, (size_t) NL * R * C * 4));
    CK(cudaMalloc(&w.gL, (size_t) NL * R * HV * 4)); CK(cudaMalloc(&w.bL, (size_t) NL * R * HV * 4));
    CK(cudaMalloc(&w.yq, native_q8_1_bytes(ZV, R)));
    return w;
}
void free_rows(Rows& w) {
    for (void* p : {(void*) w.x, (void*) w.z, (void*) w.o, (void*) w.y, (void*) w.gates, (void*) w.qL, (void*) w.hL,
                    (void*) w.gL, (void*) w.bL, w.yq})
        CK(cudaFree(p));
}
DecRecArgs rec_args(const Consts& k, const Rows& w, int l) {
    DecRecArgs a;
    a.qkv = w.qL + (size_t) l * w.R * C; a.conv_w = k.conv_w; a.x = w.x; a.w_alpha = k.wa; a.w_beta = k.wb;
    a.dt = k.dt; a.ssm_a = k.ssm_a; a.z = w.z; a.gamma = k.gamma;
    a.h = w.hL + (size_t) l * w.R * C; a.gate = w.gL + (size_t) l * w.R * HV; a.beta = w.bL + (size_t) l * w.R * HV;
    a.o = w.o; a.y = w.y; a.yq = w.yq; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
    return a;
}

// us a launch of `body` captured once, the mean of REPS graph launches after warm-up
template<class F> double graph_us(cudaStream_t s, F&& body) {
    cudaGraph_t gr;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    body();
    CK(cudaStreamEndCapture(s, &gr));
    CK(cudaGraphInstantiate(&ge, gr, 0));
    for (int w = 0; w < 3; ++w) CK(cudaGraphLaunch(ge, s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    constexpr int REPS = 20;
    CK(cudaEventRecord(e0, s));
    for (int r = 0; r < REPS; ++r) CK(cudaGraphLaunch(ge, s));
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(gr));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return ms * 1000.0 / REPS;
}

// The segments' window recurrence at t rows a segment, every layer.
double batch_rec_us(cudaStream_t s, const Consts& k, float* st, int nseg, int t, std::mt19937& rng) {
    const int R = nseg * t;
    Rows w = make_rows(R, rng);
    std::vector<SegRow> rows((size_t) R);
    for (int g = 0; g < nseg; ++g)
        for (int j = 0; j < t; ++j) rows[(size_t) (g * t + j)] = SegRow{st + (size_t) g * NL * SF, g * t, j, t, t, g, 100 + j, nullptr};
    SegRow* d_rows = upload(rows);
    const double us = graph_us(s, [&] {
        for (int l = 0; l < NL; ++l) {
            const DecRecArgs a = rec_args(k, w, l);
            dec_gdn_gates(a, R, w.gates, s);
            dec_gdn_rec_seg_split(a, d_rows, (size_t) l * SF, R, t, R, s, nullptr, 0, 0, w.gates);
        }
    });
    CK(cudaFree(d_rows));
    free_rows(w);
    return us;
}

// The segments' commit of `keep` of a window's t rows a segment, every layer in one launch.
double batch_commit_us(cudaStream_t s, float* st, int nseg, int t, int keep, std::mt19937& rng) {
    const int R = nseg * t;
    Rows w = make_rows(R, rng);
    CK(cudaMemcpy(w.hL, w.qL, (size_t) NL * R * C * 4, cudaMemcpyDeviceToDevice));
    std::vector<float> gb = randn((size_t) NL * R * HV, 0.3f, rng);
    for (auto& v : gb) v = 1.f / (1.f + std::exp(-v));
    CK(cudaMemcpy(w.gL, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w.bL, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice));
    std::vector<SegRow> rows((size_t) R);
    for (int g = 0; g < nseg; ++g)
        for (int j = 0; j < t; ++j) rows[(size_t) (g * t + j)] = SegRow{st + (size_t) g * NL * SF, g * t, j, t, keep, g, 100 + j, nullptr};
    SegRow* d_rows = upload(rows);
    GdnCommitSeg a;
    a.rows = d_rows; a.state_off = 0; a.state_stride = SF; a.h_stride = (size_t) R * C; a.gb_stride = (size_t) R * HV;
    a.h = w.hL; a.qkv = w.qL; a.gate = w.gL; a.beta = w.bL;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = NL; a.n_rows = R; a.single_in_place = 1;
    const double us = graph_us(s, [&] { gdn_commit_layers_seg(a, s, 32); });
    CK(cudaFree(d_rows));
    free_rows(w);
    return us;
}

double solo_rec_us(cudaStream_t s, const Consts& k, float* st, int t, std::mt19937& rng) {
    Rows w = make_rows(t, rng);
    const double us = graph_us(s, [&] {
        for (int l = 0; l < NL; ++l) {
            DecRecArgs a = rec_args(k, w, l);
            a.state = st + (size_t) l * SF;
            dec_gdn_rec(a, t, s);
        }
    });
    free_rows(w);
    return us;
}

double solo_commit_us(cudaStream_t s, float* st, int keep, std::mt19937& rng) {
    Rows w = make_rows(keep, rng);
    CK(cudaMemcpy(w.hL, w.qL, (size_t) NL * keep * C * 4, cudaMemcpyDeviceToDevice));
    std::vector<float> gb = randn((size_t) NL * keep * HV, 0.3f, rng);
    for (auto& v : gb) v = 1.f / (1.f + std::exp(-v));
    CK(cudaMemcpy(w.gL, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w.bL, gb.data(), gb.size() * 4, cudaMemcpyHostToDevice));
    int32_t* d_keep = upload(std::vector<int32_t>{keep});
    GdnCommitLayers a;
    a.state = st; a.h = w.hL; a.qkv = w.qL; a.gate = w.gL; a.beta = w.bL;
    a.state_stride = SF; a.h_stride = (size_t) keep * C; a.gb_stride = (size_t) keep * HV;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = NL; a.n_keep = d_keep;
    const double us = graph_us(s, [&] { gdn_commit_layers(a, s, 32, 8); });
    CK(cudaFree(d_keep));
    free_rows(w);
    return us;
}

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    if (p.major < 9) { std::printf("gdn_commit_fuse_bench: needs thread-block clusters\n"); return 77; }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::mt19937 rng(31);
    const Consts k = make_consts(rng);
    const double slot_mb = (double) NL * SF * 4 / 1e6;
    std::printf("gdn_commit_fuse_bench: %s, %d GDN layers, %.1f MB of state a slot\n", p.name, NL, slot_mb);
    constexpr int kMaxSeg = 32;
    float* st = dev_randn((size_t) kMaxSeg * NL * SF, 0.1f, rng);
    std::printf("| slots | rows t | kept k | rec(t) us | rec(t+k) us | +rows us | commit(k) us | commit GB/s | saving us |\n");
    std::printf("|---|---|---|---|---|---|---|---|---|\n");
    for (const int nseg : {8, 16, 32})
        for (const auto& [t, keep] : {std::pair{2, 1}, std::pair{2, 2}, std::pair{3, 2}}) {
            const double r0 = batch_rec_us(s, k, st, nseg, t, rng), r1 = batch_rec_us(s, k, st, nseg, t + keep, rng);
            const double cm = batch_commit_us(s, st, nseg, t, keep, rng);
            std::printf("| %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %.0f | %.1f |\n", nseg, t, keep, r0, r1, r1 - r0, cm,
                        2.0 * nseg * slot_mb * 1e3 / cm, cm / 2 - (r1 - r0));
        }
    for (const auto& [t, keep] : {std::pair{4, 3}, std::pair{5, 4}}) {
        const double r0 = solo_rec_us(s, k, st, t, rng), r1 = solo_rec_us(s, k, st, t + keep, rng);
        const double cm = solo_commit_us(s, st, keep, rng);
        std::printf("| solo | %d | %d | %.1f | %.1f | %.1f | %.1f | %.0f | %.1f |\n", t, keep, r0, r1, r1 - r0, cm,
                    2.0 * slot_mb * 1e3 / cm, cm / 2 - (r1 - r0));
    }
    std::printf("gdn_commit_fuse_bench done\n");
    CK(cudaFree(st));
    return 0;
}
