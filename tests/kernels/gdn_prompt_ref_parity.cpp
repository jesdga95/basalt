// tests/kernels/gdn_prompt_ref_parity.cpp - the prompt path's GDN against an INDEPENDENT FP64 reference.
//
// The existing test (gdn_prompt_hv_parity.cpp) compares a run at 64 value heads with a run at 32: it
// catches a kernel that is wrong at one width and right at the other, but it CANNOT catch a fault
// that is wrong at BOTH widths, and it says nothing about the absolute accuracy of either.  This
// test implements the gated delta rule from its definition -- the recurrent form, one token at a
// time, in double precision -- and compares the kernel's y (the recurrence's output) and its
// carried state against it.
//
// The recurrent form is the DEFINITION of the layer; the chunked form the kernel implements is an
// algebraically equivalent rearrangement of it.  So the reference is written in the recurrent form
// and the kernel is judged against it: the reference is not a transcription of the kernel's chunked
// algebra, which is what makes it an independent check.
//
// The value-head count is the model's GDN width (32 for the 35B, 64 for the 122B), and it is the
// 122B's width that has no reference at all today.
//
// Exit 77 without a GPU.
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HK = 16, S = 128, CK = 16;

// the repo's own GDN thresholds (tests/models/qwen4exp/prefill/gdn_chunk_parity.cu): the chunked form
// rounds q/k and the state update's Delta to BF16, so an exact match is not expected.
constexpr double kRms = 1e-2, kWorst = 1.5e-2;

/// A value rounded to BF16, the way the kernel rounds its q/k before the products (round to nearest
/// even).  The reference rounds the SAME inputs, so the diff that remains is the kernel's algebra
/// and not its input precision.
double bf16(double x) {
    const float f = (float) x;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (double) f;   // inf/nan
    const uint32_t round = 0x7fffu + ((u >> 16) & 1u);
    u += round;
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return (double) r;
}

/// A float's BF16 bit pattern, and the float it reads back as.
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    return (uint16_t) (u >> 16);
}
float bf16_from_bits(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------- the reference

/// The gated delta rule, one token at a time, in double precision.
///
/// Per token t and value head h, with the state S_h of shape [key(128)][value(128)]:
///     k_t  <- the L2-normalised key row of head (h % HK),  q_t likewise
///     g_t  <- exp(gate[t,h]),  b_t <- beta[t,h]
///     S_h <- g_t * S_h + k_t (b_t (v_t - g_t S_h^T k_t))^T
///     y_t <- S_h^T q_t / sqrt(S)
///
/// This is the convention the repo's qwen4exp chunked-GDN parity pins against a double-precision CPU
/// reference (tests/models/qwen4exp/prefill/gdn_chunk_parity.cu's cpu_head), so it is not a new
/// reading: the decay multiplies the state INSIDE the update, the delta uses the DECAYED state, and
/// the output carries the 1/sqrt(S) scale.
///
/// The kernel's chunked form computes the same recurrence, rearranged to run 16 tokens at a time on
/// the tensor cores; this is the recurrence itself.
///
/// `bf16_in` says the activations arrive as BF16 (the NVFP4 dense stack's path), so q, k and v are
/// read as BF16 and the reference rounds them the same way the kernel does.
void reference_recurrence(const std::vector<float>& h,      // [T][C]
                           const std::vector<float>& gate,   // [T][hv]
                           const std::vector<float>& beta,   // [T][hv]
                           const std::vector<float>& state0, // [S][hv][S], the kernel's layout
                           double eps, int T, int hv, bool bf16_in,
                           std::vector<double>& y_out,       // [T][hv*S]
                           std::vector<double>& st_out) {    // [S][hv][S]
    const int C = 2 * HK * S + hv * S;
    y_out.assign((size_t) T * hv * S, 0.0);
    st_out.assign((size_t) S * hv * S, 0.0);
    const double inv_sqrt_S = 1.0 / std::sqrt((double) S);
    // the activations as the kernel reads them: BF16 when the path is the BF16 one
    auto act = [&](float x) { return bf16_in ? bf16((double) x) : (double) x; };

    // the state, held here as [value head][key][value] (one head's block is contiguous); the kernel's
    // own layout is [key(S)][value head][value(S)], and it is converted at the end
    std::vector<double> st((size_t) S * hv * S, 0.0);
    for (int r = 0; r < S; ++r)
        for (int head = 0; head < hv; ++head)
            for (int c = 0; c < S; ++c)
                st[((size_t) head * S + r) * S + c] = (double) state0[((size_t) r * hv + head) * S + c];

    for (int t = 0; t < T; ++t) {
        for (int head = 0; head < hv; ++head) {
            const int qh = head % HK;
            // the key head's q and k rows for this token, L2-normalised (the kernel's eps)
            double q[S], k[S];
            double qs = 0.0, ks = 0.0;
            for (int i = 0; i < S; ++i) {
                q[i] = act(h[(size_t) t * C + qh * S + i]);
                k[i] = act(h[(size_t) t * C + (HK + qh) * S + i]);
                qs += q[i] * q[i];
                ks += k[i] * k[i];
            }
            const double qi = 1.0 / std::sqrt(qs + eps);
            const double ki = 1.0 / std::sqrt(ks + eps);
            for (int i = 0; i < S; ++i) {
                q[i] = bf16(q[i] * qi);
                k[i] = bf16(k[i] * ki);
            }

            const double g = std::exp((double) gate[(size_t) t * hv + head]);
            const double b = (double) beta[(size_t) t * hv + head];

            // this head's state, [key][value]
            double* s = &st[(size_t) head * S * S];
            // the delta: d = beta * (v - g * S^T k), per value column
            double delta[S];
            for (int c = 0; c < S; ++c) {
                double kv = 0.0;
                for (int r = 0; r < S; ++r) kv += s[(size_t) r * S + c] * k[r];
                const double vt = act(h[(size_t) t * C + 2 * HK * S + head * S + c]);
                delta[c] = (vt - g * kv) * b;
            }
            // the update and the output, per value column
            for (int c = 0; c < S; ++c) {
                double o = 0.0;
                for (int r = 0; r < S; ++r) {
                    double& sc = s[(size_t) r * S + c];
                    sc = g * sc + k[r] * delta[c];
                    o += sc * q[r];
                }
                y_out[((size_t) t * hv + head) * S + c] = o * inv_sqrt_S;
            }
        }
    }
    // the kernel's state layout is [key(S)][value head][value(S)]
    for (int r = 0; r < S; ++r)
        for (int head = 0; head < hv; ++head)
            for (int c = 0; c < S; ++c)
                st_out[((size_t) r * hv + head) * S + c] = st[((size_t) head * S + r) * S + c];
}
// ---------------------------------------------------------------- the harness

std::mt19937 rng(1234);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S0;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

struct Data {
    int T, hv;
    std::vector<float> ab, dt, a, qkv, z, conv_w, gamma, state0;
};

/// The data for one run.  The SAME data is given to the kernel and to the reference.
Data make_data(int T, int hv) {
    Data d;
    d.T = T;
    d.hv = hv;
    const int C = 2 * HK * S + hv * S, VD = hv * S;
    d.ab.resize((size_t) T * 2 * hv);
    for (auto& x : d.ab) x = 0.25f * nd(rng);
    d.dt.resize(hv);
    d.a.resize(hv);
    for (int h = 0; h < hv; ++h) {
        d.dt[h] = -3.f + 0.1f * nd(rng);
        d.a[h] = -1.f + 0.05f * nd(rng);
    }
    d.qkv.resize((size_t) T * C);
    for (auto& x : d.qkv) x = nd(rng);
    d.z.resize((size_t) T * VD);
    for (auto& x : d.z) x = nd(rng);
    d.conv_w.resize((size_t) C * 4);   // the kernel reads the taps as w[c * 4 + k]
    for (auto& x : d.conv_w) x = 0.5f * nd(rng);
    d.gamma.resize(S);
    for (auto& x : d.gamma) x = 1.f + 0.05f * nd(rng);
    d.state0.resize((size_t) S * hv * S);
    for (auto& x : d.state0) x = 0.05f * nd(rng);
    return d;
}

/// The gates and the beta, computed the way the kernel's gdn_gates does (so the reference and the
/// kernel see the same numbers, and a fault in the gates is not blamed on the recurrence).
void gates_ref(const std::vector<float>& ab, const std::vector<float>& dt, const std::vector<float>& a, int T, int hv,
               std::vector<float>& gate, std::vector<float>& beta) {
    gate.assign((size_t) T * hv, 0.f);
    beta.assign((size_t) T * hv, 0.f);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < hv; ++h) {
            const float abv = ab[(size_t) t * 2 * hv + h];
            const float dtv = ab[(size_t) t * 2 * hv + hv + h];
            // softplus(ab + dt) * ssm_a
            const float x = abv + dt[h];
            const float sp = std::log1p(std::exp(x));
            gate[(size_t) t * hv + h] = sp * a[h];
            beta[(size_t) t * hv + h] = 1.f / (1.f + std::exp(-dtv));
        }
}

/// The 4-tap causal conv + SiLU, computed on the host so the reference sees the same h the kernel does.
void conv_ref(const std::vector<float>& hist0, const std::vector<float>& qkv, const std::vector<float>& conv_w, int T, int hv,
              std::vector<float>& h_out) {
    const int C = 2 * HK * S + hv * S;
    std::vector<float> hist = hist0;
    h_out.assign((size_t) T * C, 0.f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            // the taps: h[t] = sum_k w[c][k] * x[t - k], with the history for t < 0
            float acc = 0.f;
            for (int k = 0; k < 4; ++k) {
                const float x = (t - k >= 0) ? qkv[(size_t) (t - k) * C + c] : hist[(size_t) (3 - (k - t)) * C + c];
                acc += conv_w[(size_t) c * 4 + k] * x;
            }
            h_out[(size_t) t * C + c] = acc / (1.f + std::exp(-acc));   // SiLU
        }
        // the history moves: the last three inputs
        for (int c = 0; c < C; ++c) {
            hist[(size_t) 2 * C + c] = hist[(size_t) 1 * C + c];
            hist[(size_t) 1 * C + c] = hist[(size_t) 0 * C + c];
            hist[(size_t) 0 * C + c] = qkv[(size_t) t * C + c];
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (cudaFree(0) != cudaSuccess) {
        std::printf("gdn_prompt_ref_parity: no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S0);
    setvbuf(stdout, nullptr, _IONBF, 0);

    // argv[1] = the value-head count (32 = the 35B, 64 = the 122B), argv[2] = the token count
    int hv = argc > 1 ? std::atoi(argv[1]) : 64;
    const std::vector<int> Ts = argc > 2 ? std::vector<int>{std::atoi(argv[2])} : std::vector<int>{16, 17, 18, 19, 20, 33, 65};
    if (hv != 32 && hv != 48 && hv != 64) {
        std::printf("gdn_prompt_ref_parity: %d value heads is not a width the kernels have\n", hv);
        return 2;
    }

    const float eps = 1e-6f;
    // Two arms, because the recurrence is a TEMPLATE on the activation type (recurrence_impl<In, HV>),
    // and the NVFP4 dense stack -- the 122B's path -- calls the BF16 one (gdn_recurrence_bf16,
    // src/dense/forward.cpp).  The float arm is the same recurrence with FP32 activations.  They are
    // DIFFERENT kernels, so the reference has to be run against each with the activations it will see.
    for (int arm = 0; arm < 2; ++arm) {
        const bool bf16_arm = arm == 1;
        for (int T : Ts) {
            const Data d = make_data(T, hv);
            const int C = 2 * HK * S + hv * S, VD = hv * S;

            // the gates and the conv, from the kernels (so the reference and the kernel see the same h)
            float* d_ab = up(d.ab);
            float* d_dt = up(d.dt);
            float* d_a = up(d.a);
            float* d_qkv = up(d.qkv);
            float* d_z = up(d.z);
            float* d_conv = up(d.conv_w);
            std::vector<float> hist0((size_t) C * 3, 0.5f);
            float* d_hist = up(hist0);
            float* d_gate = up(std::vector<float>((size_t) T * hv, 0.f));
            float* d_beta = up(std::vector<float>((size_t) T * hv, 0.f));
            float* d_h = up(std::vector<float>((size_t) T * C, 0.f));
            float* d_y = up(std::vector<float>((size_t) T * VD, 0.f));
            float* d_state = up(d.state0);
            float* d_gamma = up(d.gamma);
            size_t work_bytes = gdn_work_bytes(T, hv);
            void* d_work = nullptr;
            cudaMalloc(&d_work, work_bytes);
            cudaMemset(d_work, 0, work_bytes);

            gdn_gates(d_ab, d_dt, d_a, d_gate, d_beta, T, S0, hv);
            uint16_t* d_h16 = nullptr;
            if (bf16_arm) {
                // the BF16 arm: the activations arrive as BF16, exactly as the NVFP4 dense stack hands them over
                std::vector<uint16_t> qkv16(d.qkv.size()), z16(d.z.size());
                for (size_t i = 0; i < d.qkv.size(); ++i) qkv16[i] = bf16_bits(d.qkv[i]);
                for (size_t i = 0; i < d.z.size(); ++i) z16[i] = bf16_bits(d.z[i]);
                uint16_t* d_qkv16 = up(qkv16);
                uint16_t* d_z16 = up(z16);
                d_h16 = up(std::vector<uint16_t>((size_t) T * C, 0));
                gdn_conv(d_hist, d_qkv16, d_conv, d_h16, T, S0, hv);
                gdn_recurrence_bf16(d_state, d_h16, d_gate, d_beta, d_z16, d_gamma, eps, d_work, d_y, T, S0,
                                    GdnGate::Sigmoid, nullptr, nullptr, nullptr, nullptr, hv);
                cudaFree(d_qkv16);
                cudaFree(d_z16);
            } else {
                gdn_conv(d_hist, d_qkv, d_conv, d_h, T, S0, hv);
                gdn_recurrence(d_state, d_h, d_gate, d_beta, d_z, d_gamma, eps, d_work, d_y, nullptr, T, S0, GdnGate::Sigmoid,
                               nullptr, nullptr, nullptr, hv);
            }
            cudaStreamSynchronize(S0);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) {
                std::printf("  hv=%d T=%d (%s): the kernels failed: %s\n", hv, T, bf16_arm ? "bf16" : "fp32",
                            cudaGetErrorString(err));
                ++fails;
                continue;
            }
            auto grab = [&](const float* dp, size_t n) {
                std::vector<float> v(n);
                cudaMemcpy(v.data(), dp, n * sizeof(float), cudaMemcpyDeviceToHost);
                return v;
            };
            // the h the recurrence actually read: FP32 in the float arm, BF16-rounded in the BF16 arm
            std::vector<float> h;
            if (bf16_arm) {
                std::vector<uint16_t> h16((size_t) T * C);
                cudaMemcpy(h16.data(), d_h16, h16.size() * 2, cudaMemcpyDeviceToHost);
                h.resize(h16.size());
                for (size_t i = 0; i < h16.size(); ++i) h[i] = bf16_from_bits(h16[i]);
            } else {
                h = grab(d_h, (size_t) T * C);
            }
            const std::vector<float> y = grab(d_y, (size_t) T * VD);
            const std::vector<float> st = grab(d_state, (size_t) S * hv * S);

            // the reference, on the SAME h (the conv is not what this test is about) and the same state
            std::vector<double> yref, stref;
            reference_recurrence(h, grab(d_gate, (size_t) T * hv), grab(d_beta, (size_t) T * hv), d.state0, eps, T, hv, bf16_arm,
                                 yref, stref);

        // the diff: the repo's own metric (tests/models/qwen4exp/prefill/gdn_chunk_parity.cu's compare):
        // the relative RMS, and the worst absolute difference over the LARGEST reference magnitude --
        // a plain max-relative is meaningless here, because a value near zero has a huge relative
        // error for an absolute difference that is itself negligible.
        auto diff_stats = [](const std::vector<float>& x, const std::vector<double>& r) {
            double d2 = 0, r2 = 0, dm = 0, rm = 0;
            for (size_t i = 0; i < x.size() && i < r.size(); ++i) {
                if (!std::isfinite(x[i]) || !std::isfinite(r[i]))
                    return std::make_pair(std::numeric_limits<double>::quiet_NaN(),
                                          std::numeric_limits<double>::quiet_NaN());
                const double d = (double) x[i] - r[i];
                d2 += d * d;
                r2 += r[i] * r[i];
                dm = std::max(dm, std::fabs(d));
                rm = std::max(rm, std::fabs(r[i]));
            }
            return std::make_pair(r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2), rm > 0 ? dm / rm : dm);
        };
        const auto ey = diff_stats(y, yref);
        const auto es = diff_stats(st, stref);
        // and the plain absolute numbers, for the report
        double max_abs_y = 0, sum_abs_y = 0, max_abs_s = 0, sum_abs_s = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const double ad = std::fabs((double) y[i] - yref[i]);
            max_abs_y = std::max(max_abs_y, ad);
            sum_abs_y += ad;
        }
        for (size_t i = 0; i < st.size(); ++i) {
            const double ad = std::fabs((double) st[i] - stref[i]);
            max_abs_s = std::max(max_abs_s, ad);
            sum_abs_s += ad;
        }
        const double mean_abs_y = sum_abs_y / (double) y.size();
        const double mean_abs_s = sum_abs_s / (double) st.size();
        std::printf("  hv=%-3d T=%-4d %-4s y: rms %.3e worst %.3e max_abs %.3e mean_abs %.3e   state: rms %.3e worst %.3e max_abs %.3e mean_abs %.3e\n",
                    hv, T, bf16_arm ? "bf16" : "fp32", ey.first, ey.second, max_abs_y, mean_abs_y, es.first, es.second, max_abs_s,
                    mean_abs_s);

        // the kernel rounds q/k to BF16 and the state update's Delta to BF16, so an exact match is not
        // expected; the repo's own GDN thresholds are rms 1e-2 and worst 1.5e-2.
        const bool ok = ey.first < kRms && ey.second < kWorst && es.first < kRms && es.second < kWorst;
        if (!ok) {
            std::printf("      MISMATCH at %d value heads, T=%d (%s)\n", hv, T, bf16_arm ? "bf16" : "fp32");
            ++fails;
        }

        cudaFree(d_ab); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_conv);
        cudaFree(d_hist); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_h); cudaFree(d_y); cudaFree(d_state);
        cudaFree(d_gamma); cudaFree(d_work);
        }
    }
    cudaStreamDestroy(S0);
    if (fails) {
        std::printf("gdn_prompt_ref_parity: %d mismatches\n", fails);
        return 1;
    }
    std::printf("gdn_prompt_ref_parity: the recurrence matches the fp64 reference\n");
    return 0;
}
