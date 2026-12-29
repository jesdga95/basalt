// tests/models/qwen4exp/kernels/loop_ops_parity.cpp
// Parity and invariance tests for Looped-Qwen4-35B-A3B CUDA kernels and schedule builder.

#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using basalt::kernels::LoopAdapter;
using basalt::kernels::LoopStep;

constexpr int64_t kHC = 4;
constexpr int64_t kN = 2048;
constexpr int64_t kD = kHC * kN;
constexpr int64_t kRank = 128;
constexpr float kEps = 1e-6f;

uint16_t f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::abort();
    }
    return p;
}

template <typename T>
void h2d(T* dst, const std::vector<T>& src) {
    if (cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy H2D failed\n");
        std::abort();
    }
}

template <typename T>
std::vector<T> d2h(const T* src, size_t n) {
    std::vector<T> out(n);
    if (cudaMemcpy(out.data(), src, n * sizeof(T), cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpy D2H failed\n");
        std::abort();
    }
    return out;
}

bool check_close(const char* name, const std::vector<float>& got, const std::vector<double>& ref,
                 double max_abs_tol, double max_rel_tol) {
    double max_abs = 0.0, max_rel = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g)) {
            std::fprintf(stderr, "[FAIL] %s: non-finite at %zu\n", name, i);
            return false;
        }
        const double ad = std::abs(g - r);
        const double rd = ad / std::max(1.0, std::abs(r));
        if (ad > max_abs) { max_abs = ad; worst_i = i; }
        if (rd > max_rel) max_rel = rd;
    }
    const bool ok = (max_abs <= max_abs_tol) || (max_rel <= max_rel_tol);
    std::printf("[%s] %s: max_abs=%.3e (tol %.3e) max_rel=%.3e (tol %.3e) worst@%zu\n",
                ok ? "PASS" : "FAIL", name, max_abs, max_abs_tol, max_rel, max_rel_tol, worst_i);
    return ok;
}

bool test_schedule() {
    std::vector<LoopStep> steps;
    int64_t gdn = 0, qsa = 0;
    std::string err;
    if (!LoopAdapter::build_schedule(40, 4, 12, 28, 3, {15, 19, 23, 27}, steps, gdn, qsa, err)) {
        std::fprintf(stderr, "[FAIL] schedule T=3: %s\n", err.c_str());
        return false;
    }
    if ((int64_t) steps.size() != 72 || gdn != 54 || qsa != 18) {
        std::fprintf(stderr, "[FAIL] schedule T=3 counts: steps=%zu gdn=%lld qsa=%lld\n",
                     steps.size(), (long long) gdn, (long long) qsa);
        return false;
    }
    if (!LoopAdapter::build_schedule(40, 4, 12, 28, 2, {15, 19, 23, 27}, steps, gdn, qsa, err)) {
        std::fprintf(stderr, "[FAIL] schedule T=2: %s\n", err.c_str());
        return false;
    }
    if ((int64_t) steps.size() != 56 || gdn != 42 || qsa != 14) {
        std::fprintf(stderr, "[FAIL] schedule T=2 counts: steps=%zu gdn=%lld qsa=%lld\n",
                     steps.size(), (long long) gdn, (long long) qsa);
        return false;
    }
    std::printf("[PASS] schedule invariants T=2 (56/42/14) and T=3 (72/54/18)\n");
    return true;
}

}  // namespace

int main() {
    int ndev = 0;
    const cudaError_t found = cudaGetDeviceCount(&ndev);
    if (found == cudaErrorNoDevice || found == cudaErrorInsufficientDriver || (found == cudaSuccess && ndev == 0)) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (found != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(found));
        return 1;
    }
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rand_f = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float& x : v) x = nd(rng) * scale;
        return v;
    };
    auto rand_bf16 = [&](size_t n, float scale = 0.1f) {
        std::vector<uint16_t> v(n);
        for (uint16_t& x : v) x = f32_to_bf16(nd(rng) * scale);
        return v;
    };

    bool all_ok = test_schedule();

    // 1. Test loop_hc_flush
    {
        const int64_t T = 64;
        auto R = rand_f(T * kD), bo = rand_f(T * kN), inj = rand_f(T * kHC);
        std::vector<double> ref(T * kD);
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t h = 0; h < kHC; ++h) {
                const double g = 2.0 / (1.0 + std::exp(-static_cast<double>(inj[t * kHC + h]) / static_cast<double>(kHC)));
                for (int64_t d = 0; d < kN; ++d) {
                    const size_t i = (size_t) ((t * kHC + h) * kN + d);
                    ref[i] = static_cast<double>(R[i]) + static_cast<double>(bo[t * kN + d]) * g;
                }
            }
        }
        float *dR = dalloc<float>(T * kD), *dbo = dalloc<float>(T * kN), *dinj = dalloc<float>(T * kHC);
        h2d(dR, R); h2d(dbo, bo); h2d(dinj, inj);
        basalt::kernels::loop_hc_flush(dR, dbo, dinj, kHC, kN, T, nullptr);
        cudaDeviceSynchronize();
        all_ok &= check_close("loop_hc_flush(T=64)", d2h(dR, T * kD), ref, 1e-5, 1e-5);
        cudaFree(dR); cudaFree(dbo); cudaFree(dinj);
    }

    // 2. Test WorkspaceEntry (T=1, T=8) + bit-exact T=1 vs T=8 invariance
    {
        LoopAdapter la;
        la.hc_ = kHC; la.hidden_size_ = kN; la.rank_ = kRank; la.num_passes_ = 2; la.delta_rms_match_ = true;
        auto na_w = rand_f(kD, 1.0f), ns_w = rand_f(kD, 1.0f);
        auto gs = rand_f(kD, 0.5f), gm = rand_f(kD, 0.5f);
        auto ea = rand_bf16(kRank * 2 * kD, 0.05f), eb = rand_bf16(kD * kRank, 0.05f);

        la.d_entry_norm_a = dalloc<float>(kD); h2d(la.d_entry_norm_a, na_w);
        la.d_entry_norm_s = dalloc<float>(kD); h2d(la.d_entry_norm_s, ns_w);
        la.d_entry_a = dalloc<uint16_t>(kRank * 2 * kD); h2d(la.d_entry_a, ea);
        la.d_entry_b = dalloc<uint16_t>(kD * kRank); h2d(la.d_entry_b, eb);
        la.d_entry_gs_tanh.assign(2, nullptr); la.d_entry_gm_eff.assign(2, nullptr);
        la.d_entry_gs_tanh[1] = dalloc<float>(kD); h2d(la.d_entry_gs_tanh[1], gs);
        la.d_entry_gm_eff[1] = dalloc<float>(kD); h2d(la.d_entry_gm_eff[1], gm);

        const int T = 8;
        auto anchor = rand_f(T * kD), mprev = rand_f(T * kD);
        float *da = dalloc<float>(T * kD), *ds = dalloc<float>(T * kD), *dout = dalloc<float>(T * kD);
        float *dcat = dalloc<float>(T * 2 * kD), *dmid = dalloc<float>(T * kRank),
              *ddelta = dalloc<float>(T * kD), *drms = dalloc<float>(T * 2 * kHC);
        h2d(da, anchor); h2d(ds, mprev);

        basalt::kernels::loop_apply_workspace_entry_decode(la, 1, da, ds, dout, dcat, dmid, ddelta, drms, T, nullptr);
        cudaDeviceSynchronize();
        auto got8 = d2h(dout, T * kD);

        // CPU FP64 reference
        std::vector<double> ref(T * kD);
        for (int t = 0; t < T; ++t) {
            std::vector<double> cat(2 * kD, 0.0), ra(kHC, 0.0), rs(kHC, 0.0);
            for (int64_t h = 0; h < kHC; ++h) {
                double sa = 0.0, ss = 0.0;
                for (int64_t d = 0; d < kN; ++d) {
                    const double va = anchor[(t * kHC + h) * kN + d];
                    const double vs = mprev[(t * kHC + h) * kN + d];
                    sa += va * va; ss += vs * vs;
                }
                ra[h] = std::sqrt(sa / kN + kEps);
                rs[h] = std::sqrt(ss / kN + kEps);
                for (int64_t d = 0; d < kN; ++d) {
                    const size_t wi = (size_t) (h * kN + d);
                    const double ns = (mprev[(t * kHC + h) * kN + d] / rs[h]) * ns_w[wi];
                    const double na = (anchor[(t * kHC + h) * kN + d] / ra[h]) * na_w[wi];
                    cat[wi] = ns;
                    cat[kD + wi] = na;
                }
            }
            std::vector<double> mid(kRank, 0.0);
            for (int64_t r = 0; r < kRank; ++r) {
                double acc = 0.0;
                for (int64_t i = 0; i < 2 * kD; ++i) acc += cat[i] * bf16_to_f32(ea[r * 2 * kD + i]);
                mid[r] = acc;
            }
            std::vector<double> delta(kD, 0.0);
            for (int64_t o = 0; o < kD; ++o) {
                double acc = 0.0;
                for (int64_t r = 0; r < kRank; ++r) acc += mid[r] * bf16_to_f32(eb[o * kRank + r]);
                delta[o] = acc;
            }
            for (int64_t h = 0; h < kHC; ++h) {
                double sd = 0.0;
                for (int64_t d = 0; d < kN; ++d) sd += delta[h * kN + d] * delta[h * kN + d];
                const double rd = std::sqrt(sd / kN + kEps);
                const double dscale = ra[h] / rd;
                for (int64_t d = 0; d < kN; ++d) {
                    const size_t wi = (size_t) (h * kN + d);
                    const double a = anchor[(t * kHC + h) * kN + d];
                    const double shat = (mprev[(t * kHC + h) * kN + d] / rs[h]) * ns_w[wi] * ra[h];
                    ref[t * kD + wi] = a + gs[wi] * (shat - a) + gm[wi] * (delta[wi] * dscale);
                }
            }
        }
        all_ok &= check_close("workspace_entry_decode(T=8, delta_rms_match=1)", got8, ref, 1e-3, 1e-3);

        // Bit-exact T=1 vs T=8 invariance at every row
        double max_inv_diff = 0.0;
        for (int t = 0; t < T; ++t) {
            basalt::kernels::loop_apply_workspace_entry_decode(
                la, 1, da + t * kD, ds + t * kD, dout, dcat, dmid, ddelta, drms, 1, nullptr);
            cudaDeviceSynchronize();
            auto got1 = d2h(dout, kD);
            for (int64_t i = 0; i < kD; ++i) {
                const double d = std::abs((double) got1[i] - (double) got8[t * kD + i]);
                max_inv_diff = std::max(max_inv_diff, std::isfinite(d) ? d : HUGE_VAL);   // a NaN must not pass
            }
        }
        const bool inv_ok = (max_inv_diff == 0.0);
        std::printf("[%s] workspace_entry T=1 vs T=8 invariance: max_diff=%.3e\n", inv_ok ? "PASS" : "FAIL", max_inv_diff);
        all_ok &= inv_ok;

        cudaFree(da); cudaFree(ds); cudaFree(dout);
        cudaFree(dcat); cudaFree(dmid); cudaFree(ddelta); cudaFree(drms);
    }

    // 3. Test CrossPassMixer (T=8) + T=1 invariance
    {
        LoopAdapter la;
        la.hc_ = kHC; la.hidden_size_ = kN; la.rank_ = kRank; la.num_passes_ = 2; la.delta_rms_match_ = true;
        auto nw = rand_f(kD, 1.0f), g = rand_f(kD, 0.5f), kp = rand_f(kD, 1.0f);
        auto ma = rand_bf16(kRank * kD, 0.05f), mb = rand_bf16(kD * kRank, 0.05f);
        la.d_mix_norm.push_back(dalloc<float>(kD)); h2d(la.d_mix_norm[0], nw);
        la.d_mix_a.push_back(dalloc<uint16_t>(kRank * kD)); h2d(la.d_mix_a[0], ma);
        la.d_mix_b.push_back(dalloc<uint16_t>(kD * kRank)); h2d(la.d_mix_b[0], mb);
        la.d_mix_gamma_eff.assign(2, {nullptr}); la.d_mix_one_plus_dkappa_eff.assign(2, {nullptr});
        la.d_mix_gamma_eff[1][0] = dalloc<float>(kD); h2d(la.d_mix_gamma_eff[1][0], g);
        la.d_mix_one_plus_dkappa_eff[1][0] = dalloc<float>(kD); h2d(la.d_mix_one_plus_dkappa_eff[1][0], kp);

        const int T = 8;
        auto x = rand_f(T * kD), mprev = rand_f(T * kD);
        float *dx = dalloc<float>(T * kD), *ds = dalloc<float>(T * kD);
        float *du = dalloc<float>(T * kD), *dmid = dalloc<float>(T * kRank), *ddelta = dalloc<float>(T * kD);
        h2d(dx, x); h2d(ds, mprev);

        // Test in-place R_out == x
        basalt::kernels::loop_apply_mixer_decode(la, 1, 0, dx, ds, dx, du, dmid, ddelta, T, nullptr);
        cudaDeviceSynchronize();
        auto got8 = d2h(dx, T * kD);

        std::vector<double> ref(T * kD);
        for (int t = 0; t < T; ++t) {
            std::vector<double> u(kD, 0.0);
            for (int64_t h = 0; h < kHC; ++h) {
                double ss = 0.0;
                for (int64_t d = 0; d < kN; ++d) ss += mprev[(t * kHC + h) * kN + d] * mprev[(t * kHC + h) * kN + d];
                const double rs = std::sqrt(ss / kN + kEps);
                for (int64_t d = 0; d < kN; ++d) {
                    const size_t wi = (size_t) (h * kN + d);
                    u[wi] = (mprev[(t * kHC + h) * kN + d] / rs) * nw[wi];
                }
            }
            std::vector<double> mid(kRank, 0.0), delta(kD, 0.0);
            for (int64_t r = 0; r < kRank; ++r) {
                double acc = 0.0;
                for (int64_t i = 0; i < kD; ++i) acc += u[i] * bf16_to_f32(ma[r * kD + i]);
                mid[r] = acc;
            }
            for (int64_t o = 0; o < kD; ++o) {
                double acc = 0.0;
                for (int64_t r = 0; r < kRank; ++r) acc += mid[r] * bf16_to_f32(mb[o * kRank + r]);
                delta[o] = acc;
            }
            for (int64_t h = 0; h < kHC; ++h) {
                double sx = 0.0, sd = 0.0;
                for (int64_t d = 0; d < kN; ++d) {
                    sx += x[(t * kHC + h) * kN + d] * x[(t * kHC + h) * kN + d];
                    sd += delta[h * kN + d] * delta[h * kN + d];
                }
                const double dscale = std::sqrt(sx / kN + kEps) / std::sqrt(sd / kN + kEps);
                for (int64_t d = 0; d < kN; ++d) {
                    const size_t wi = (size_t) (h * kN + d);
                    ref[t * kD + wi] = kp[wi] * x[t * kD + wi] + g[wi] * (delta[wi] * dscale);
                }
            }
        }
        all_ok &= check_close("mixer_decode(T=8, inplace, delta_rms_match=1)", got8, ref, 1e-3, 1e-3);

        double max_inv_diff = 0.0;
        for (int t = 0; t < T; ++t) {
            h2d(dx, x);
            basalt::kernels::loop_apply_mixer_decode(la, 1, 0, dx + t * kD, ds + t * kD, dx + t * kD, du, dmid, ddelta, 1, nullptr);
            cudaDeviceSynchronize();
            auto got1 = d2h(dx + t * kD, kD);
            for (int64_t i = 0; i < kD; ++i) {
                const double d = std::abs((double) got1[i] - (double) got8[t * kD + i]);
                max_inv_diff = std::max(max_inv_diff, std::isfinite(d) ? d : HUGE_VAL);   // a NaN must not pass
            }
        }
        const bool inv_ok = (max_inv_diff == 0.0);
        std::printf("[%s] mixer T=1 vs T=8 invariance: max_diff=%.3e\n", inv_ok ? "PASS" : "FAIL", max_inv_diff);
        all_ok &= inv_ok;

        cudaFree(dx); cudaFree(ds); cudaFree(du); cudaFree(dmid); cudaFree(ddelta);
    }

    // 4. Test loop_cd_hidden with outlier channels
    {
        const int64_t T = 16;
        auto mp = rand_f(T * kD), mr = rand_f(T * kD);
        // Inject massive outliers on a few channels
        mp[7] = 50.0f;
        mp[kN + 13] = -75.0f;
        mp[5 * kD + 100] = 120.0f;

        const float omega = 0.15f;
        const float thresh = 8.0f;
        std::vector<double> ref(T * kD);
        for (int64_t th = 0; th < T * kHC; ++th) {
            double sm = 0.0;
            for (int64_t d = 0; d < kN; ++d) sm += mp[th * kN + d] * mp[th * kN + d];
            const double lim = thresh * std::sqrt(sm / kN + kEps);
            double cnt = 0.0, ref_s = 0.0, src_s = 0.0;
            std::vector<bool> keep(kN);
            std::vector<double> hcd(kN);
            for (int64_t d = 0; d < kN; ++d) {
                const double mf = mp[th * kN + d];
                keep[d] = std::abs(mf) <= lim;
                if (keep[d]) {
                    hcd[d] = mf + omega * (mf - mr[th * kN + d]);
                    cnt += 1.0;
                    ref_s += mf * mf;
                    src_s += hcd[d] * hcd[d];
                }
            }
            const double scale = cnt > 0.0 ? std::sqrt(ref_s / cnt + kEps) / std::sqrt(src_s / cnt + kEps) : 1.0;
            for (int64_t d = 0; d < kN; ++d) {
                ref[th * kN + d] = keep[d] ? (hcd[d] * scale) : mp[th * kN + d];
            }
        }

        float *dmp = dalloc<float>(T * kD), *dmr = dalloc<float>(T * kD);
        h2d(dmp, mp); h2d(dmr, mr);
        basalt::kernels::loop_cd_hidden(dmp, dmr, dmp, kHC, kN, T, omega, true, thresh, kEps, nullptr);
        cudaDeviceSynchronize();
        all_ok &= check_close("loop_cd_hidden(T=16, outlier_guard)", d2h(dmp, T * kD), ref, 1e-4, 1e-4);
        cudaFree(dmp); cudaFree(dmr);
    }

    return all_ok ? 0 : 1;
}
