// The loop adapter's kernels (kernels/loop_adapter.hpp) against an FP64 CPU transcription of
// iamwavecut/ninfer-all's tools/reference/qwen4_exp_loop.py (entry, mixer, gated low-rank update, LoopCD, the GDN
// gates) and the looped schedule's state ordinals.  Synthetic tensors, GPU, no model.
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

std::mt19937 rng(1234);
std::vector<float> rnd(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}
float* dev(const std::vector<float>& v) {
    float* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(float));
    cudaMemcpy(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> host(const float* d, size_t n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}
int fails = 0;
void check(const char* what, const std::vector<float>& got, const std::vector<double>& want) {
    double worst = 0.0, scale = 1e-30;
    for (size_t i = 0; i < want.size(); ++i) {
        worst = std::max(worst, std::fabs((double) got[i] - want[i]));
        scale = std::max(scale, std::fabs(want[i]));
    }
    const double rel = worst / scale;
    const bool ok = rel < 2e-5;
    std::printf("%-28s max |err| %.3g (%.3g of max |ref|) %s\n", what, worst, rel, ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

constexpr double kEps = 1e-6;
// per-stream RMS of a [S][H] row
double rms(const float* x, int H) {
    double s = 0.0;
    for (int i = 0; i < H; ++i) s += (double) x[i] * x[i];
    return std::sqrt(s / H + kEps);
}

}  // namespace

int main() {
    const int N = 256, HC = 4, HD = N * HC, ER = 16, MR = 8, LR = 4, T = 5, PASSES = 3;
    // ---- a synthetic adapter: entry, two mixers (core steps 0 and 2 of 3), one update, scratch
    LoopAdapter la;
    la.passes = PASSES;
    la.core_start = 4;
    la.core_end = 7;
    la.n_embd = N;
    la.hc = HC;
    la.hc_dim = HD;
    la.entry_rank = ER;
    la.mixer_rank = MR;
    la.chunk = 2;   // smaller than T: the chunk loop is exercised
    const auto ns_w = rnd(HD, 0.3f), na_w = rnd(HD, 0.3f), ea = rnd((size_t) ER * 2 * HD, 0.02f), eb = rnd((size_t) HD * ER, 0.1f);
    la.entry_norm_s = dev(ns_w); la.entry_norm_a = dev(na_w); la.entry_a = dev(ea); la.entry_b = dev(eb);
    std::vector<std::vector<float>> tgs, gm;
    for (int p = 1; p < PASSES; ++p) {
        auto g = rnd(HD, 0.5f);
        for (float& v : g) v = std::tanh(v);
        tgs.push_back(g);
        gm.push_back(rnd(HD, 0.5f));
        la.entry_pass.push_back({dev(tgs.back()), dev(gm.back())});
    }
    la.mixers.resize(3);
    const auto mn = rnd(HD, 0.3f), ma = rnd((size_t) MR * HD, 0.03f), mb = rnd((size_t) HD * MR, 0.1f);
    std::vector<std::vector<float>> mg, mdk;
    for (int step : {0, 2}) {
        LoopAdapter::Mixer& m = la.mixers[(size_t) step];
        m.norm = dev(mn); m.a = dev(ma); m.b = dev(mb);
        for (int p = 1; p < PASSES; ++p) {
            mg.push_back(rnd(HD, 0.2f));
            mdk.push_back(rnd(HD, 0.05f));
            m.pass.push_back({dev(mg.back()), dev(mdk.back())});
        }
    }
    cudaMalloc(&la.tmp, (size_t) la.chunk * 128 * 4);
    cudaMalloc(&la.tmp_side, (size_t) la.chunk * 128 * 4);
    cudaMalloc(&la.ws_s, (size_t) la.chunk * HD * 4);
    cudaMalloc(&la.ws_a, (size_t) la.chunk * HD * 4);
    cudaMalloc(&la.ws_rms, (size_t) la.chunk * HC * 4);
    loop_adapter_install(la);

    const auto anchor = rnd((size_t) T * HD), state = rnd((size_t) T * HD, 2.0f);
    float *d_anchor = dev(anchor), *d_state = dev(state), *d_out = nullptr;
    cudaMalloc(&d_out, (size_t) T * HD * 4);

    // ---- entry, pass 2 (p - 1 = 1)
    {
        const int p = 2;
        loop_entry(d_anchor, d_state, d_out, p, T, nullptr);
        std::vector<double> want((size_t) T * HD);
        for (int t = 0; t < T; ++t) {
            std::vector<double> ns(HD), na(HD), ra(HC);
            for (int c = 0; c < HC; ++c) {
                const float* s = &state[(size_t) t * HD + c * N];
                const float* a = &anchor[(size_t) t * HD + c * N];
                const double rs = rms(s, N), r_a = rms(a, N);
                ra[c] = r_a;
                for (int i = 0; i < N; ++i) {
                    ns[c * N + i] = s[i] / rs * ns_w[c * N + i];
                    na[c * N + i] = a[i] / r_a * na_w[c * N + i];
                }
            }
            std::vector<double> h(ER, 0.0);
            for (int r = 0; r < ER; ++r)
                for (int k = 0; k < HD; ++k) h[r] += ns[k] * ea[(size_t) r * 2 * HD + k] + na[k] * ea[(size_t) r * 2 * HD + HD + k];
            for (int j = 0; j < HD; ++j) {
                double d = 0.0;
                for (int r = 0; r < ER; ++r) d += h[r] * eb[(size_t) j * ER + r];
                const double a = anchor[(size_t) t * HD + j], s_hat = ns[j] * ra[j / N];
                want[(size_t) t * HD + j] = a + tgs[p - 1][j] * (s_hat - a) + gm[p - 1][j] * d;
            }
        }
        check("workspace entry", host(d_out, (size_t) T * HD), want);
    }
    // ---- mixer before core step 2, pass 1: x = the entry's output above, src = state
    {
        const int p = 1, step = 2;
        auto x0 = host(d_out, (size_t) T * HD);
        loop_mixer(d_out, d_state, p, step, T, nullptr);
        const auto& g = mg[2 + (p - 1)];   // step 2's tables follow step 0's (two passes each)
        const auto& dk = mdk[2 + (p - 1)];
        std::vector<double> want((size_t) T * HD);
        for (int t = 0; t < T; ++t) {
            std::vector<double> u(HD);
            for (int c = 0; c < HC; ++c) {
                const float* s = &state[(size_t) t * HD + c * N];
                const double rs = rms(s, N);
                for (int i = 0; i < N; ++i) u[c * N + i] = s[i] / rs * mn[c * N + i];
            }
            std::vector<double> h(MR, 0.0);
            for (int r = 0; r < MR; ++r)
                for (int k = 0; k < HD; ++k) h[r] += u[k] * ma[(size_t) r * HD + k];
            for (int j = 0; j < HD; ++j) {
                double d = 0.0;
                for (int r = 0; r < MR; ++r) d += h[r] * mb[(size_t) j * MR + r];
                const double x = x0[(size_t) t * HD + j];
                want[(size_t) t * HD + j] = x + dk[j] * x + g[j] * d;
            }
        }
        check("cross-pass mixer", host(d_out, (size_t) T * HD), want);
        // a core step without a mixer leaves x alone
        auto before = host(d_out, (size_t) T * HD);
        loop_mixer(d_out, d_state, p, 1, T, nullptr);
        std::vector<double> same(before.begin(), before.end());
        check("no mixer at step 1", host(d_out, (size_t) T * HD), same);
    }
    // ---- a low-rank update with strided rows
    {
        const int in = 384, out = 200, xld = 400, yld = 260;
        const auto A = rnd((size_t) LR * in, 0.05f), B = rnd((size_t) out * LR, 0.5f);
        const auto x = rnd((size_t) T * xld), y = rnd((size_t) T * yld);
        LoopLora l{dev(A), dev(B), in, out, LR};
        float* dy = dev(y);
        loop_lora_add(dev(x), xld, dy, yld, &l, T, false, nullptr);
        std::vector<double> want(y.begin(), y.end());
        for (int t = 0; t < T; ++t) {
            std::vector<double> h(LR, 0.0);
            for (int r = 0; r < LR; ++r)
                for (int k = 0; k < in; ++k) h[r] += (double) x[(size_t) t * xld + k] * A[(size_t) r * in + k];
            for (int o = 0; o < out; ++o) {
                double d = 0.0;
                for (int r = 0; r < LR; ++r) d += h[r] * B[(size_t) o * LR + r];
                want[(size_t) t * yld + o] += d;
            }
        }
        check("low-rank update", host(dy, (size_t) T * yld), want);
    }
    // ---- LoopCD over the whole stack
    {
        const float w = 0.15f;
        loop_cd(d_state, d_anchor, d_out, w, T, nullptr);
        std::vector<double> want((size_t) T * HD);
        for (int t = 0; t < T; ++t) {
            const float* m = &state[(size_t) t * HD];
            const float* r = &anchor[(size_t) t * HD];
            std::vector<double> o(HD);
            for (int j = 0; j < HD; ++j) o[j] = m[j] + w * ((double) m[j] - r[j]);
            double so = 0.0;
            for (double v : o) so += v * v;
            const double scale = rms(m, HD) / std::sqrt(so / HD + kEps);
            for (int j = 0; j < HD; ++j) want[(size_t) t * HD + j] = o[j] * scale;
        }
        check("LoopCD-Hidden", host(d_out, (size_t) T * HD), want);
    }
    // ---- the GDN gates
    {
        const int HV = 48;
        const auto al = rnd((size_t) T * HV, 3.0f), be = rnd((size_t) T * HV, 3.0f), dt = rnd(HV), sa = rnd(HV);
        float *g = nullptr, *b = nullptr;
        cudaMalloc(&g, (size_t) T * HV * 4);
        cudaMalloc(&b, (size_t) T * HV * 4);
        loop_gdn_ab(dev(al), dev(be), dev(dt), dev(sa), g, b, HV, T, nullptr);
        std::vector<double> wg((size_t) T * HV), wb((size_t) T * HV);
        for (int i = 0; i < T * HV; ++i) {
            const double a = (double) al[i] + dt[i % HV];
            wg[i] = (a > 20.0 ? a : std::log1p(std::exp(a))) * sa[i % HV];
            wb[i] = 1.0 / (1.0 + std::exp(-(double) be[i]));
        }
        check("GDN gate", host(g, (size_t) T * HV), wg);
        check("GDN beta", host(b, (size_t) T * HV), wb);
    }
    // ---- the schedule: 10 layers, QSA every 4th (3, 7), core 4..6, 3 passes
    {
        const auto s = loop_schedule(10, 4, 0, 10);
        bool ok = s.size() == 10 + 2 * 3;
        // the extra passes' ordinals follow the base ones: 8 GDN (0..7), 2 QSA (0..1)
        const int64_t want_g[] = {8, 9, 10, 11, 12, 13}, want_q = -1;
        int k = 0;
        for (const LoopStep& x : s)
            if (x.pass > 0) ok = ok && x.gdn_slot == want_g[k++] && x.qsa_slot == want_q;
        ok = ok && s[3].save_anchor_after && s[6].save_exit_after && s[7].entry_before && s[7].mixer_before &&
             !s[8].mixer_before && s[9].mixer_before && s[9].save_exit_after && s[12].save_exit_after && s[15].layer == 9;
        ok = ok && loop_extra_gdn_slots(0, 10, 4) == 6 && loop_extra_qsa_slots(0, 10, 4) == 0;
        std::printf("%-28s %s\n", "schedule", ok ? "ok" : "FAIL");
        fails += ok ? 0 : 1;
        loop_adapter_install(LoopAdapter{});
        const auto b = loop_schedule(10, 4, 0, 10);
        const bool base_ok = b.size() == 10 && b[3].qsa_slot == 0 && b[9].gdn_slot == 7 && !b[3].save_anchor_after;
        std::printf("%-28s %s\n", "schedule without adapter", base_ok ? "ok" : "FAIL");
        fails += base_ok ? 0 : 1;
    }
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { std::printf("CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
    std::printf(fails == 0 ? "PASS\n" : "FAIL (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
