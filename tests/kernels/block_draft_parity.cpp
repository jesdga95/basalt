// tests/kernels/block_draft_parity.cpp - gdn_block_draft and moe::block_coreset against a reference's saved cases,
// which block_draft_cases.py writes from the checkpoint's own PyTorch functions.
//   block_draft_parity CASES.bin
// CASES: int32 count, then per case int32 {T, C, H, h_k, h_v, E, K}, float top_p, then the arrays in the order read below.
#include "basalt/kernels/block_draft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace basalt::kernels;

template <class V>
static V* get(std::FILE* f, size_t n, std::vector<V>* host = nullptr) {
    std::vector<V> h(n);
    if (std::fread(h.data(), sizeof(V), n, f) != n) { std::fprintf(stderr, "short case file\n"); std::exit(2); }
    V* d = nullptr;
    if (cudaMalloc((void**) &d, n * sizeof(V)) != cudaSuccess) std::exit(2);
    cudaMemcpy(d, h.data(), n * sizeof(V), cudaMemcpyHostToDevice);
    if (host) *host = std::move(h);
    return d;
}

int main(int argc, char** argv) {
    std::FILE* f = argc > 1 ? std::fopen(argv[1], "rb") : nullptr;
    if (!f) { std::printf("no case file: skipped\n"); return 77; }
    int n = 0, bad = 0;
    if (std::fread(&n, 4, 1, f) != 1) return 2;
    for (int c = 0; c < n; ++c) {
        int32_t d[7];
        float top_p;
        if (std::fread(d, 4, 7, f) != 7 || std::fread(&top_p, 4, 1, f) != 1) return 2;
        const int T = d[0], C = d[1], H = d[2], hv = d[4], E = d[5], K = d[6], S = 128;
        DecRecArgs a;
        GdnBlockWeights w;
        std::vector<float> state, want, logits, masked;
        a.C = C; a.n_embd = H; a.h_k = d[3]; a.h_v = hv; a.eps = 1e-6f; a.gate_act = GdnGate::Silu;
        a.state = get<float>(f, (size_t) S * hv * S + (size_t) C * 3, &state);
        a.qkv = get<float>(f, (size_t) T * C);
        a.conv_w = get<float>(f, (size_t) C * 4);
        w.conv_right = get<float>(f, (size_t) C * 3);
        a.x = get<float>(f, (size_t) T * H);
        a.w_alpha = get<uint16_t>(f, (size_t) hv * H);
        a.dt = get<float>(f, hv);
        a.ssm_a = get<float>(f, hv);
        a.z = get<float>(f, (size_t) T * hv * S);
        a.gamma = get<float>(f, S);
        w.logit_scale = get<float>(f, hv);
        w.history_bias = get<float>(f, hv);
        w.history_c = get<float>(f, hv);
        a.y = get<float>(f, (size_t) T * hv * S, &want);   // the reference's output, overwritten by the kernel's
        float* l = get<float>(f, (size_t) T * (E + 1), &logits);
        get<float>(f, (size_t) T * (E + 1), &masked);
        gdn_block_draft(a, w, T, nullptr);
        moe::block_coreset(l, E + 1, T, E, K, top_p, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return 2;
        std::vector<float> y(want.size()), after(state.size()), lg(logits.size());
        cudaMemcpy(y.data(), a.y, y.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(after.data(), a.state, after.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(lg.data(), l, lg.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0, num = 0, den = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const double e = std::fabs((double) y[i] - want[i]);
            worst = std::max(worst, e); num += e * e; den += (double) want[i] * want[i];
        }
        int flips = 0, kept = 0;
        for (size_t i = 0; i < lg.size(); ++i) {
            const bool cut = lg[i] < -1e29f, ref = masked[i] < -1e29f;
            flips += cut != ref || (!cut && lg[i] != logits[i]);
            kept += !cut;
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < 200; ++i) gdn_block_draft(a, w, T, nullptr);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        const bool ok = rel < 1e-5 && flips == 0 && after == state;
        bad += !ok;
        std::printf("case %d T=%d: rel L2 %.2e, max abs %.2e, coreset keeps %d of %d with %d wrong, state %s, %.1f us: %s\n", c, T, rel,
                    worst, kept / T - 1, E, flips, after == state ? "untouched" : "CHANGED", ms * 1000 / 200, ok ? "ok" : "FAILED");
    }
    return bad ? 1 : 0;
}
