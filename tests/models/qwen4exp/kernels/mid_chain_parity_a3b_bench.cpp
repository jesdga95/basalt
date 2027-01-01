// tests/models/qwen4exp/kernels/mid_chain_parity_a3b_bench.cpp - mid_chain_parity --a3b-bench (see mid_chain_parity.cpp).
#include "mid_chain_parity.hpp"

#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/kernels/stamps.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/pdl.hpp"

#include <algorithm>
#include <random>
#include <vector>

namespace mid_chain_parity_test {

// --a3b-bench: the mid chain at Qwen4-35B-A3B's widths (2048 wide, 32 GDN value heads, Q6_K projections), cold weights (48
// distinct layers, more than L2 holds), plain launches in a graph: the whole chain, its projection pair alone (the weight
// stream without the recurrence), today's dense_tc_pair, and dense_tc over the same bytes as one projection; then the chain's
// phase times from its stamps.  Timing only: the inputs are random and nothing is compared.  `ty` is the three
// projections' type: Q6_K, or the int8-row form (--i8), which also times the output projection in the chain against the
// chain without it followed by dense_tc, and has no stamping instance. tq: another type for the qkv projection (--qkv),
// so that the kernel with run-time types runs; then neither the one-projection launch nor the stamps.
int a3b_bench(int ty, int tq) {
    namespace Q = basalt::models::qwen4exp;
    Q::active_shape_index_ref() = Q::kA3bShape;
    const int N = 2048, HV = 32, HK = 16, S = 128, C = 2 * HK * S + HV * S, ZV = HV * S, NQ = C, NZ = ZV, NO_IN = ZV, NO = N;
    const int TM = K::kMidChainMaxT, NL = 48, reps = 20;
    K::mid_chain_init();
    K::mid_chain_ready(N, tq, ty, ty);
    K::mid_chain_ready(N, tq, ty, ty, true);
    std::mt19937 rng(23);
    auto zf = [&](size_t n) { return upload(std::vector<float>(n)); };
    float *qkv = zf((size_t) TM * C), *z = zf((size_t) TM * ZV), *hh = zf((size_t) TM * C), *gate = zf(TM * HV), *beta = zf(TM * HV);
    float *yrec = zf((size_t) TM * ZV), *bo = zf((size_t) TM * 2560), *x = upload(randn((size_t) TM * N, 1.f, rng)), *ycat = zf((size_t) TM * (NQ + NZ));
    uint8_t* xq = upload(std::vector<uint8_t>((size_t) TM * (ZV / 32) * 36));
    uint8_t* yq = upload(std::vector<uint8_t>((size_t) TM * (ZV / 32) * 36));
    {   // q8_1 rows with finite scales: a half scale and sum, then 32 int8 values, per block
        std::vector<uint8_t> h((size_t) TM * (N / 32) * 36);
        for (size_t k = 0; k < h.size(); k += 36) {
            const uint16_t d = sane_half(rng), sm = sane_half(rng);
            std::memcpy(&h[k], &d, 2); std::memcpy(&h[k + 2], &sm, 2);
            for (int i = 4; i < 36; ++i) h[k + i] = (uint8_t) (rng() & 0xff);
        }
        CK(cudaMemcpy(xq, h.data(), h.size(), cudaMemcpyHostToDevice));
    }
    struct L3 { uint8_t *wq, *wz, *wo, *wcat; size_t wcat_bytes; K::DecRecArgs rec; };
    std::vector<L3> ls(NL);
    for (auto& l : ls) {
        auto hq = rand_weights_host(tq, NQ, N, rng), hz = rand_weights_host(ty, NZ, N, rng);
        l.wq = upload(hq); l.wz = upload(hz); l.wo = upload(rand_weights_host(ty, NO, NO_IN, rng));
        hq.insert(hq.end(), hz.begin(), hz.end());
        l.wcat = upload(hq);
        l.wcat_bytes = hq.size();
        K::DecRecArgs& a = l.rec;
        a.state = upload(randn((size_t) S * HV * S + (size_t) C * 3, 0.1f, rng));
        a.conv_w = upload(randn((size_t) C * 4, 0.5f, rng));
        std::vector<float> sa(HV), gm(S);
        for (auto& v : sa) v = -std::exp(randn(1, 1.f, rng)[0]);
        for (auto& v : gm) v = 1.f + randn(1, 0.1f, rng)[0];
        a.dt = upload(randn(HV, 1.f, rng)); a.ssm_a = upload(sa); a.gamma = upload(gm);
        std::vector<uint16_t> wa((size_t) HV * N), wb((size_t) HV * N);
        std::normal_distribution<float> nd3(0.f, 0.03f);
        for (auto& v : wa) v = bf16(nd3(rng));
        for (auto& v : wb) v = bf16(nd3(rng));
        a.w_alpha = upload(wa); a.w_beta = upload(wb);
        a.qkv = qkv; a.x = x; a.z = z; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = 1e-6f;
        a.h = hh; a.gate = gate; a.beta = beta; a.y = yrec; a.yq = yq;
    }
    auto margs = [&](const L3& l, int T, int ord) {
        K::MidChainArgs a;
        a.T = T; a.xq = xq; a.wq = l.wq; a.wz = l.wz; a.wo = l.wo; a.type_q = tq; a.type_z = a.type_o = ty;
        a.rec = l.rec; a.bo = bo; a.ord = ord;
        a.out = K::mid_chain_out_exact(ty, l.wo, ZV, N);
        return a;
    };
    if (!K::mid_chain_supported(margs(ls[0], 1, 0))) { std::printf("a3b bench: the mid chain does not take this shape\n"); return 1; }
    const double pair_mb = (double) (ls[0].wcat_bytes) / 1e6;
    std::printf("Qwen4-35B-A3B mid chain (types %d/%d pair %.2f MB a layer, out in the chain: %s), cold: %d distinct layers, plain launches in a graph, %d reps\n",
                tq, ty, pair_mb, margs(ls[0], 1, 0).out ? "yes" : "no", NL, reps);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    enum { kChain, kPair, kOldPair, kDense, kChainOut, kChainThenDense, kUnfused, kModes };
    const char* names[] = {"mid_chain (pair + recurrence)", "mid_chain pair only", "dense_tc_pair (today's pair kernel)", "dense_tc, same bytes as one projection",
                           "mid_chain, output projection in it", "mid_chain without it, then dense_tc", "dense_tc_pair, dec_gdn_rec, dense_tc"};
    std::printf("  T   %-40s us/layer   GB/s of the pair's bytes\n", "");
    const bool dense_ok = tq == ty && K::dense_tc_supported(ty, N, NQ + NZ, ls[0].wcat);
    for (const int T : {1, 2, 3, 4, 5, 6, 7, 8}) {
        for (int m = 0; m < kModes; ++m) {
            if (m == kDense && !dense_ok) { std::printf("  %d   %-40s (dense_tc does not take this shape)\n", T, names[m]); continue; }
            if ((m == kChainOut || m == kChainThenDense) && ty != K::kNativeI8Row) continue;
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < NL; ++i) {
                K::PdlScope ps(false);
                if (m == kChain || m == kPair || m == kChainOut || m == kChainThenDense) {
                    K::MidChainArgs a = margs(ls[i], T, i);
                    a.pair_only = m == kPair;
                    if (m == kChainOut) a.out = true;
                    if (m == kChainThenDense) a.out = false;
                    K::mid_chain(a, s);
                    if (m == kChainThenDense) K::dense_tc(ty, ls[i].wo, yq, bo, ZV, NO, T, s);
                } else if (m == kOldPair) {
                    K::dense_tc_pair(tq, ls[i].wq, qkv, NQ, ty, ls[i].wz, z, NZ, xq, N, T, s);
                } else if (m == kUnfused) {
                    K::dense_tc_pair(tq, ls[i].wq, qkv, NQ, ty, ls[i].wz, z, NZ, xq, N, T, s);
                    K::dec_gdn_rec(ls[i].rec, T, s);
                    K::dense_tc(ty, ls[i].wo, yq, bo, ZV, NO, T, s);
                } else {
                    K::dense_tc(ty, ls[i].wcat, xq, ycat, N, NQ + NZ, T, s);
                }
            }
            CK(cudaStreamEndCapture(s, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, s));
            CK(cudaStreamSynchronize(s));
            CK(cudaEventRecord(e0, s));
            for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(e1, s));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double us = 1e3 * ms / reps / NL;
            std::printf("  %d   %-40s %8.2f   %7.1f\n", T, names[m], us, pair_mb * 1e3 / us);
            CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        }
    }
    if (ty == K::kNativeI8Row || tq != ty || !K::kKernelStamps) {   // no stamping instance for the int8-row form
        const cudaError_t e = cudaDeviceSynchronize();
        std::printf("a3b bench: %s\n", cudaGetErrorString(e));
        return e == cudaSuccess ? 0 : 1;
    }
    // the phase times of the stamping instance: us from the first CTA's pass of the wait; median over the layers
    int dev = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const int P = K::kMidStampPts, CT = K::kMidStampCtas, E_WAIT = 1, E_PAIR_END = 13;
    unsigned long long* sd;
    CK(cudaMalloc(&sd, (size_t) NL * CT * P * 8));
    std::printf("phase times (stamps, cold, plain launches; us after the first CTA's wait, median over layers; CTA first/median/last):\n");
    std::printf("  T  mode        pair-end f/m/l          last stamp of any CTA\n");
    for (const int T : {1, 3, 8}) {
        for (int pairo = 0; pairo < 2; ++pairo) {
            CK(cudaMemset(sd, 0, (size_t) NL * CT * P * 8));
            for (int i = 0; i < NL; ++i) {
                K::PdlScope ps(false);
                K::MidChainArgs a = margs(ls[i], T, i);
                a.pair_only = pairo == 1;
                a.stamps = sd;
                K::mid_chain(a, s);
            }
            CK(cudaStreamSynchronize(s));
            std::vector<unsigned long long> h((size_t) NL * CT * P);
            CK(cudaMemcpy(h.data(), sd, h.size() * 8, cudaMemcpyDeviceToHost));
            std::vector<double> pf, pm, pl, endv;
            for (int l = 0; l < NL; ++l) {
                unsigned long long w0 = ~0ull, last = 0;
                std::vector<double> pe;
                for (int c = 0; c < std::min(sms, CT); ++c) {
                    const unsigned long long* r = &h[((size_t) l * CT + c) * P];
                    if (r[E_WAIT]) w0 = std::min(w0, r[E_WAIT]);
                    for (int k = 0; k < P; ++k) last = std::max(last, r[k]);
                }
                for (int c = 0; c < std::min(sms, CT); ++c) {
                    const unsigned long long* r = &h[((size_t) l * CT + c) * P];
                    if (r[E_PAIR_END] && w0 != ~0ull) pe.push_back((r[E_PAIR_END] - w0) / 1e3);
                }
                if (pe.empty() || w0 == ~0ull) continue;
                std::sort(pe.begin(), pe.end());
                pf.push_back(pe.front()); pm.push_back(pe[pe.size() / 2]); pl.push_back(pe.back()); endv.push_back((last - w0) / 1e3);
            }
            auto med = [](std::vector<double> v) { if (v.empty()) return -1.0; std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
            std::printf("  %d  %-10s  %6.1f/%6.1f/%6.1f     %6.1f   (%zu layers stamped)\n", T, pairo ? "pair only" : "chain", med(pf), med(pm), med(pl),
                        med(endv), pf.size());
        }
    }
    const cudaError_t e = cudaDeviceSynchronize();
    std::printf("a3b bench: %s\n", cudaGetErrorString(e));
    return e == cudaSuccess ? 0 : 1;
}
}  // namespace mid_chain_parity_test
