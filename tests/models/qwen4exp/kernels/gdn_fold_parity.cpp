// tests/models/qwen4exp/kernels/gdn_fold_parity.cpp - the window recurrence with each segment's pending rows folded in
// (dec_gdn_rec_seg_split_fold) against the commit of those rows (gdn_commit_layers_seg) followed by the window
// (dec_gdn_rec_seg_split), bitwise, at Qwen4-35B-A3B's GDN geometry (synthetic, GPU, no model).
//
//     build/gdn_fold_parity [--bench]
//
// A case is a previous window of k + 1 rows a segment, whose first k rows are kept (the pending rows), and a next
// window of t rows a segment. The reference commits the kept rows on one copy of the states and runs the next window
// on it. The fold starts from a copy with the committed conv history and the recurrence state from before the commit,
// and is given the kept rows packed from the previous window's h, gate and beta. Recurrence state, conv history and
// the window's o, y and yq must match bit for bit, with the window writing a one-row segment's state and without.
// Every call takes the verifier's tables: a segment table of first rows and a fold table indexed like it.
//
// --bench: the fold against the window alone and the commit (full and conv history only), as CUDA graphs over the 30
// GDN layers, microseconds a window.
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int N = 2048, HK = 16, HV = 32, S = 128, C = 2 * HK * S + HV * S, ZV = HV * S, NL = 30;
constexpr size_t SR = (size_t) S * HV * S;     // a layer's recurrence state, floats
constexpr size_t SF = SR + (size_t) C * 3;     // and its conv history
constexpr size_t PL = (size_t) kFoldMaxK * (HK * S + HV * S + 2 * HV);   // a layer's pending rows, floats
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
    CK(cudaDeviceSynchronize());   // the default stream's copies do not order with the test's non-blocking stream
    return d;
}
template<typename V> std::vector<V> download(const V* d, size_t n) {
    std::vector<V> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(V), cudaMemcpyDeviceToHost));
    return h;
}
std::vector<float> randn(size_t n, float sd, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
float* dev_randn(size_t n, float sd, std::mt19937& rng) { return upload(randn(n, sd, rng)); }
float* dev_copy(const float* src, size_t n) {
    float* d = nullptr;
    CK(cudaMalloc(&d, n * 4));
    CK(cudaMemcpy(d, src, n * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    return d;
}
uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// One layer's constants, shared by every layer.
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

// A window's rows over `nl` layers: activations, the per-layer rows the window saves (the commit's input), outputs.
struct Rows {
    int R, nl;
    float *x, *z, *o, *y, *gates, *qL, *hL, *gL, *bL;
    void* yq;
};
Rows make_rows(int R, int nl, std::mt19937& rng) {
    Rows w{};
    w.R = R; w.nl = nl;
    w.x = dev_randn((size_t) R * N, 1.f, rng);
    w.z = dev_randn((size_t) R * ZV, 1.f, rng);
    w.qL = dev_randn((size_t) nl * R * C, 1.f, rng);
    CK(cudaMalloc(&w.o, (size_t) R * ZV * 4)); CK(cudaMalloc(&w.y, (size_t) R * ZV * 4));
    CK(cudaMalloc(&w.gates, (size_t) 2 * R * HV * 4));
    CK(cudaMalloc(&w.hL, (size_t) nl * R * C * 4));
    CK(cudaMalloc(&w.gL, (size_t) nl * R * HV * 4)); CK(cudaMalloc(&w.bL, (size_t) nl * R * HV * 4));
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

// The verifier's segment table (its segf_) for a window of n[g] rows in segment g (n_keep[g] of them kept), segment g's
// states at st + g * nl * SF: each segment's first row, then entries that are no segment (j = 1) up to the window's rows.
std::vector<SegRow> seg_rows(float* st, int nl, const std::vector<int>& n, const std::vector<int>& n_keep) {
    std::vector<SegRow> rows;
    int row0 = 0;
    for (size_t g = 0; g < n.size(); ++g) {
        rows.push_back(SegRow{st + g * nl * SF, row0, 0, n[g], n_keep[g], (int32_t) g, 100, nullptr});
        row0 += n[g];
    }
    while ((int) rows.size() < row0) {
        rows.push_back(SegRow{});
        rows.back().j = 1;
    }
    return rows;
}

// The fold table beside it: one entry per segment, segment g's pending rows at p + g * nl * PL.
std::vector<GdnFoldSeg> fold_rows(const float* p, int nl, const std::vector<int>& k, int n_rows) {
    std::vector<GdnFoldSeg> f((size_t) n_rows);
    for (size_t g = 0; g < k.size(); ++g) f[g] = GdnFoldSeg{p + g * nl * PL, k[g]};
    return f;
}

GdnCommitSeg commit_args(const SegRow* d_rows, const Rows& w, int nl, int n_rows) {
    GdnCommitSeg a;
    a.rows = d_rows; a.state_off = 0; a.state_stride = SF; a.h_stride = (size_t) w.R * C; a.gb_stride = (size_t) w.R * HV;
    a.h = w.hL; a.qkv = w.qL; a.gate = w.gL; a.beta = w.bL;
    a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = nl; a.n_rows = n_rows; a.single_in_place = 0;
    return a;
}

size_t count_diff(const float* a, const float* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i) d += std::memcmp(a + i, b + i, 4) != 0;
    return d;
}

// One case over `nl` layers: k[g] pending rows and t[g] window rows in segment g. Returns the mismatches.
size_t run_case(cudaStream_t s, const Consts& cs, const char* name, const std::vector<int>& k, const std::vector<int>& t,
                bool in_place, std::mt19937& rng) {
    constexpr int nl = 4;
    const int nseg = (int) k.size();
    const size_t nst = (size_t) nseg * nl * SF;
    float* st0 = dev_randn(nst, 0.1f, rng);

    // the previous window, its rows saved into w1 (it reads the states and writes none)
    std::vector<int> n1(nseg);
    for (int g = 0; g < nseg; ++g) n1[g] = k[g] + 1;
    const int R1 = [&] { int r = 0; for (int v : n1) r += v; return r; }();
    const int max1 = *std::max_element(n1.begin(), n1.end());
    Rows w1 = make_rows(R1, nl, rng);
    float* scratch = dev_copy(st0, nst);
    SegRow* rows1 = upload(seg_rows(scratch, nl, n1, k));
    for (int l = 0; l < nl; ++l) {
        const DecRecArgs a = rec_args(cs, w1, l);
        dec_gdn_gates(a, R1, w1.gates, s);
        dec_gdn_rec_seg_split(a, rows1, (size_t) l * SF, R1, max1, R1, s, nullptr, 0, 0, w1.gates);
    }
    CK(cudaStreamSynchronize(s));

    // the reference's states: the kept rows committed
    float* sa = dev_copy(st0, nst);
    SegRow* rows1a = upload(seg_rows(sa, nl, n1, k));
    gdn_commit_layers_seg(commit_args(rows1a, w1, nl, R1), s, 32);
    CK(cudaStreamSynchronize(s));
    // the fold's states: that conv history, the recurrence state before the commit
    float* sb = dev_copy(sa, nst);
    for (int g = 0; g < nseg; ++g)
        for (int l = 0; l < nl; ++l) {
            const size_t off = ((size_t) g * nl + l) * SF;
            CK(cudaMemcpy(sb + off, st0 + off, SR * 4, cudaMemcpyDeviceToDevice));
        }
    CK(cudaDeviceSynchronize());
    const size_t committed = count_diff(download(sa, nst).data(), download(st0, nst).data(), nst);

    // the pending rows packed from the previous window's h, gate and beta: per segment, per layer k | v | gate | beta
    const std::vector<float> h1 = download(w1.hL, (size_t) nl * R1 * C), g1 = download(w1.gL, (size_t) nl * R1 * HV),
                             b1 = download(w1.bL, (size_t) nl * R1 * HV);
    std::vector<float> P((size_t) nseg * nl * PL, 0.f);
    for (int g = 0, row0 = 0; g < nseg; row0 += n1[g], ++g)
        for (int l = 0; l < nl; ++l) {
            float* p = P.data() + ((size_t) g * nl + l) * PL;
            float *pk = p, *pv = pk + (size_t) kFoldMaxK * HK * S, *pg = pv + (size_t) kFoldMaxK * HV * S, *pb = pg + kFoldMaxK * HV;
            for (int j = 0; j < k[g]; ++j) {
                const size_t row = (size_t) l * R1 + row0 + j;
                std::memcpy(pk + (size_t) j * HK * S, h1.data() + row * C + HK * S, (size_t) HK * S * 4);
                std::memcpy(pv + (size_t) j * HV * S, h1.data() + row * C + 2 * HK * S, (size_t) HV * S * 4);
                std::memcpy(pg + (size_t) j * HV, g1.data() + row * HV, HV * 4);
                std::memcpy(pb + (size_t) j * HV, b1.data() + row * HV, HV * 4);
            }
        }
    float* d_p = upload(P);

    // the next window on both
    const int R2 = [&] { int r = 0; for (int v : t) r += v; return r; }();
    const int max2 = *std::max_element(t.begin(), t.end());
    Rows w2 = make_rows(R2, nl, rng);
    SegRow* rows2a = upload(seg_rows(sa, nl, t, t));
    SegRow* rows2b = upload(seg_rows(sb, nl, t, t));
    GdnFoldSeg* d_fold = upload(fold_rows(d_p, nl, k, R2));
    const size_t nyq = native_q8_1_bytes(ZV, R2);
    size_t out_diff = 0;
    for (int l = 0; l < nl; ++l) {
        DecRecArgs a = rec_args(cs, w2, l);
        a.single_in_place = in_place;
        dec_gdn_gates(a, R2, w2.gates, s);
        dec_gdn_rec_seg_split(a, rows2a, (size_t) l * SF, R2, max2, R2, s, nullptr, 0, 0, w2.gates);
        CK(cudaStreamSynchronize(s));   // the stream does not order with the default stream's copies
        const std::vector<float> oa = download(w2.o, (size_t) R2 * ZV), ya = download(w2.y, (size_t) R2 * ZV);
        const std::vector<uint8_t> qa = download((const uint8_t*) w2.yq, nyq);
        CK(cudaMemsetAsync(w2.o, 0xff, (size_t) R2 * ZV * 4, s)); CK(cudaMemsetAsync(w2.y, 0xff, (size_t) R2 * ZV * 4, s));
        CK(cudaMemsetAsync(w2.yq, 0xff, nyq, s));
        dec_gdn_gates(a, R2, w2.gates, s);
        dec_gdn_rec_seg_split_fold(a, rows2b, (size_t) l * SF, R2, max2, R2, s, w2.gates, d_fold, (size_t) l * PL);
        CK(cudaStreamSynchronize(s));
        out_diff += count_diff(oa.data(), download(w2.o, (size_t) R2 * ZV).data(), (size_t) R2 * ZV);
        out_diff += count_diff(ya.data(), download(w2.y, (size_t) R2 * ZV).data(), (size_t) R2 * ZV);
        const std::vector<uint8_t> qb = download((const uint8_t*) w2.yq, nyq);
        for (size_t i = 0; i < nyq; ++i) out_diff += qa[i] != qb[i];
    }
    CK(cudaStreamSynchronize(s));
    const std::vector<float> ha = download(sa, nst), hb = download(sb, nst);
    size_t rec_diff = 0, conv_diff = 0;
    for (size_t i = 0; i < (size_t) nseg * nl; ++i) {
        rec_diff += count_diff(ha.data() + i * SF, hb.data() + i * SF, SR);
        conv_diff += count_diff(ha.data() + i * SF + SR, hb.data() + i * SF + SR, SF - SR);
    }
    std::string ks, ts;
    for (int g = 0; g < nseg; ++g) { ks += (g ? "," : "") + std::to_string(k[g]); ts += (g ? "," : "") + std::to_string(t[g]); }
    const bool ok = rec_diff == 0 && conv_diff == 0 && out_diff == 0;
    std::printf("%-5s %-12s k={%s} t={%s} %s: committed %zu floats, mismatches state %zu conv %zu outputs %zu\n",
                ok ? "PASS" : "FAIL", name, ks.c_str(), ts.c_str(), in_place ? "in-place" : "read-only", committed, rec_diff,
                conv_diff, out_diff);
    for (void* p : {(void*) st0, (void*) scratch, (void*) rows1, (void*) sa, (void*) rows1a, (void*) sb, (void*) d_p,
                    (void*) rows2a, (void*) rows2b, (void*) d_fold})
        CK(cudaFree(p));
    free_rows(w1);
    free_rows(w2);
    return rec_diff + conv_diff + out_diff;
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

// nseg segments, t window rows and k pending rows each, over the 30 layers: the window, the fold, the commit of k
// rows (state and conv history), and the conv history's commit alone.
void bench(cudaStream_t s, const Consts& cs, int nseg, int t, int k, std::mt19937& rng) {
    float* st = dev_randn((size_t) nseg * NL * SF, 0.1f, rng);
    const int R = nseg * t;
    Rows w = make_rows(R, NL, rng);
    std::vector<float> P((size_t) nseg * NL * PL);
    {
        std::normal_distribution<float> nk(0.f, 1.f / std::sqrt((float) S)), nv(0.f, 1.f);
        std::uniform_real_distribution<float> ug(-0.5f, -0.01f), ub(0.2f, 0.8f);
        for (size_t i = 0; i < (size_t) nseg * NL; ++i) {
            float* p = P.data() + i * PL;
            for (int j = 0; j < kFoldMaxK * HK * S; ++j) p[j] = nk(rng);
            p += (size_t) kFoldMaxK * HK * S;
            for (int j = 0; j < kFoldMaxK * HV * S; ++j) p[j] = nv(rng);
            p += (size_t) kFoldMaxK * HV * S;
            for (int j = 0; j < kFoldMaxK * HV; ++j) p[j] = ug(rng);
            p += (size_t) kFoldMaxK * HV;
            for (int j = 0; j < kFoldMaxK * HV; ++j) p[j] = ub(rng);
        }
    }
    float* d_p = upload(P);
    SegRow* rows = upload(seg_rows(st, NL, std::vector<int>(nseg, t), std::vector<int>(nseg, k)));
    GdnFoldSeg* d_fold = upload(fold_rows(d_p, NL, std::vector<int>(nseg, k), R));
    const double rec = graph_us(s, [&] {
        for (int l = 0; l < NL; ++l) {
            const DecRecArgs a = rec_args(cs, w, l);
            dec_gdn_gates(a, R, w.gates, s);
            dec_gdn_rec_seg_split(a, rows, (size_t) l * SF, R, t, R, s, nullptr, 0, 0, w.gates);
        }
    });
    const double fo = graph_us(s, [&] {
        for (int l = 0; l < NL; ++l) {
            const DecRecArgs a = rec_args(cs, w, l);
            dec_gdn_gates(a, R, w.gates, s);
            dec_gdn_rec_seg_split_fold(a, rows, (size_t) l * SF, R, t, R, s, w.gates, d_fold, (size_t) l * PL);
        }
    });
    // the commit reads the window's saved rows: k <= t of them a segment
    CK(cudaMemcpy(w.hL, w.qL, (size_t) NL * R * C * 4, cudaMemcpyDeviceToDevice));
    CK(cudaDeviceSynchronize());
    const double cm = graph_us(s, [&] { gdn_commit_layers_seg(commit_args(rows, w, NL, R), s, 32); });
    // conv history only: one-row segments the window wrote in place
    std::vector<SegRow> r1;
    for (int g = 0; g < nseg; ++g) r1.push_back(SegRow{st + (size_t) g * NL * SF, g * t, 0, 1, k, g, 100, nullptr});
    SegRow* d_r1 = upload(r1);
    GdnCommitSeg ca = commit_args(d_r1, w, NL, nseg);
    ca.single_in_place = 1;
    const double cv = graph_us(s, [&] { gdn_commit_layers_seg(ca, s, 32); });
    std::printf("| %d | %d | %d | %.1f | %.1f | %.1f | %.1f | %.1f | %.1f |\n", nseg, t, k, rec, fo, fo - rec, cm, cv,
                cm - cv - (fo - rec));
    for (void* p : {(void*) st, (void*) d_p, (void*) rows, (void*) d_fold, (void*) d_r1}) CK(cudaFree(p));
    free_rows(w);
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    if (p.major < 9) { std::printf("gdn_fold_parity: needs thread-block clusters\n"); return 77; }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    std::mt19937 rng(37);
    const Consts cs = make_consts(rng);
    std::printf("gdn_fold_parity: %s\n", p.name);
    size_t bad = 0;
    for (const bool in_place : {false, true}) {
        bad += run_case(s, cs, "k=0", {0, 0, 0}, {2, 3, 1}, in_place, rng);
        bad += run_case(s, cs, "k=8->t=1", {8, 8}, {1, 1}, in_place, rng);
        bad += run_case(s, cs, "t>1", {2, 3, 1}, {3, 2, 4}, in_place, rng);
        bad += run_case(s, cs, "mixed", {0, 8, 1, 5, 3, 2}, {1, 4, 2, 1, 8, 16}, in_place, rng);
    }
    if (do_bench) {
        std::printf("| slots | rows t | pending k | window us | fold us | +fold us | commit us | conv-only commit us | saving us |\n");
        std::printf("|---|---|---|---|---|---|---|---|---|\n");
        for (const int nseg : {8, 16, 32})
            for (const auto [t, k] : {std::pair{2, 1}, std::pair{2, 2}, std::pair{3, 2}}) bench(s, cs, nseg, t, k, rng);
    }
    std::printf("gdn_fold_parity %s\n", bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 1;
}
