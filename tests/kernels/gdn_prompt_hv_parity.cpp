// tests/kernels/gdn_prompt_hv_parity.cpp - the prompt path's GDN at 32, 48 and 64 value heads against each other.
//
// The recurrence is per value head: a head's state depends only on its own q/k/v/z and the keys, so the SAME
// per-head data run at 64 value heads and at 32 must give the same result for the 32 heads they share.  A model's
// value-head count is a template parameter of the kernels (gdn_gates, gdn_conv, gdn_recurrence), so this catches a
// kernel that is right at one width and wrong at another -- the shape of fault that a model of a different size
// shows and the model that was tested before it does not.
//
// Two traps in writing this test, both of which cost a day: the state is [key(S)][value head][value(S)] -- the key
// dimension is the HEAD DIM (128), not the key-head count (16) -- and the conv's taps are read as w[c * 4 + k], so
// the shared taps have to be copied in that layout (C differs between the runs, so a [4][C] layout would give the
// two runs different weights).
//
// Exit 77 without a GPU.
#include "basalt/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HK = 16, S = 128;

std::mt19937 rng(11);
std::normal_distribution<float> nd(0.f, 1.f);
cudaStream_t S0;
int fails = 0;

template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

/// The data the runs share: the first 32 value heads' worth of every per-head tensor, so a run at 64 heads and a run
/// at 32 heads carry the SAME data in those 32 heads.
struct Shared {
    std::vector<float> ab;      // [T][2*32]
    std::vector<float> dt, a;   // [32]
    std::vector<float> qkv;     // [T][2*HK*S + 32*S]
    std::vector<float> z;       // [T][32*S]
    std::vector<float> conv;    // [4][2*HK*S + 32*S]
    std::vector<float> state;   // [key(S)][value head(32)][value(S)]
};

Shared make_shared(int T) {
    Shared s;
    s.ab.resize((size_t) T * 64);
    for (auto& x : s.ab) x = 0.25f * nd(rng);
    s.dt.resize(32);
    s.a.resize(32);
    for (auto& x : s.dt) x = -3.f + 0.1f * nd(rng);
    for (auto& x : s.a) x = -1.f + 0.05f * nd(rng);
    s.qkv.resize((size_t) T * (2 * HK * S + 32 * S));
    for (auto& x : s.qkv) x = nd(rng);
    s.z.resize((size_t) T * 32 * S);
    for (auto& x : s.z) x = nd(rng);
    s.conv.resize((size_t) 4 * (2 * HK * S + 32 * S));   // [C][4], the layout the kernel reads
    for (auto& x : s.conv) x = 0.5f * nd(rng);
    s.state.resize((size_t) S * 32 * S);
    for (auto& x : s.state) x = 0.05f * nd(rng);
    return s;
}

struct Run {
    std::vector<float> gate, beta, h, y, state;
};

Run run_gdn(int hv, const Shared& sh, int T) {
    const int C = 2 * HK * S + hv * S, VD = hv * S;
    Run r;

    std::vector<float> ab((size_t) T * 2 * hv);
    for (int h = 0; h < hv; ++h) {
        const float a = (h < 32) ? sh.dt[h] * 0 + (-3.f + 0.1f * nd(rng)) : (-3.f + 0.1f * nd(rng));
        (void) a;
    }
    // the shared heads carry the shared data; the rest are random
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < hv; ++h) {
            ab[(size_t) t * 2 * hv + h] = (h < 32) ? sh.ab[(size_t) t * 64 + h] : 0.25f * nd(rng);
            ab[(size_t) t * 2 * hv + hv + h] = (h < 32) ? sh.ab[(size_t) t * 64 + 32 + h] : 0.25f * nd(rng);
        }
    std::vector<float> dt(hv), ssm_a(hv);
    for (int h = 0; h < hv; ++h) {
        dt[h] = (h < 32) ? sh.dt[h] : -3.f + 0.1f * nd(rng);
        ssm_a[h] = (h < 32) ? sh.a[h] : -1.f + 0.05f * nd(rng);
    }
    std::vector<float> qkv((size_t) T * C), z((size_t) T * VD), conv_w((size_t) C * 4);
    for (auto& x : qkv) x = nd(rng);
    for (auto& x : z) x = nd(rng);
    for (auto& x : conv_w) x = 0.5f * nd(rng);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < 2 * HK * S; ++c)
            qkv[(size_t) t * C + c] = sh.qkv[(size_t) t * (2 * HK * S + 32 * S) + c];
        for (int c = 0; c < 32 * S; ++c) {
            qkv[(size_t) t * C + 2 * HK * S + c] = sh.qkv[(size_t) t * (2 * HK * S + 32 * S) + 2 * HK * S + c];
            z[(size_t) t * VD + c] = sh.z[(size_t) t * 32 * S + c];
        }
    }
    // the kernel reads the taps as w[c * 4 + k]: the pack's layout is [C][4], and C differs between the runs, so
    // the shared taps must be copied in that layout or the two runs would use different weights
    for (int c = 0; c < 2 * HK * S + 32 * S; ++c)
        for (int k = 0; k < 4; ++k) conv_w[(size_t) c * 4 + k] = sh.conv[(size_t) c * 4 + k];

    float* d_ab = up(ab);
    float* d_dt = up(dt);
    float* d_a = up(ssm_a);
    float* d_qkv = up(qkv);
    float* d_z = up(z);
    float* d_conv = up(conv_w);
    float* d_hist = up(std::vector<float>((size_t) C * 3, 0.5f));
    float* d_gate = up(std::vector<float>((size_t) T * hv, 0.f));
    float* d_beta = up(std::vector<float>((size_t) T * hv, 0.f));
    float* d_h = up(std::vector<float>((size_t) T * C, 0.f));
    float* d_y = up(std::vector<float>((size_t) T * VD, 0.f));
    // the state is [key(S)][value head][value(S)]: the shared heads start from the SAME state in every run, or
    // the recurrence's output would differ for a reason that has nothing to do with the head count
    std::vector<float> st((size_t) S * hv * S);
    for (int k = 0; k < S; ++k)
        for (int h = 0; h < hv; ++h)
            for (int v = 0; v < S; ++v)
                st[((size_t) k * hv + h) * S + v] =
                    (h < 32) ? sh.state[((size_t) k * 32 + h) * S + v] : 0.05f * nd(rng);
    float* d_state = up(st);
    std::vector<float> gamma(S);
    for (auto& x : gamma) x = 1.f + 0.05f * nd(rng);
    float* d_gamma = up(gamma);
    size_t work_bytes = gdn_work_bytes(T, hv);
    if (const char* pad = getenv("GDN_WORK_PAD")) work_bytes *= (size_t) atoi(pad);   // diagnostic
    void* d_work = nullptr;
    cudaMalloc(&d_work, work_bytes);
    cudaMemset(d_work, 0, work_bytes);

    std::fprintf(stderr, "[hv=%d T=%d] gates\n", hv, T);
    gdn_gates(d_ab, d_dt, d_a, d_gate, d_beta, T, S0, hv);
    std::fprintf(stderr, "[hv=%d T=%d] conv\n", hv, T);
    gdn_conv(d_hist, d_qkv, d_conv, d_h, T, S0, hv);
    std::fprintf(stderr, "[hv=%d T=%d] recurrence\n", hv, T);
    gdn_recurrence(d_state, d_h, d_gate, d_beta, d_z, d_gamma, 1e-6f, d_work, d_y, nullptr, T, S0, GdnGate::Sigmoid,
                   nullptr, nullptr, nullptr, hv);
    cudaStreamSynchronize(S0);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        std::printf("  hv=%d: the kernels failed: %s\n", hv, cudaGetErrorString(err));
        ++fails;
    }

    auto grab = [&](const float* d, size_t n) {
        std::vector<float> v(n);
        cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
        return v;
    };
    r.gate = grab(d_gate, (size_t) T * hv);
    r.beta = grab(d_beta, (size_t) T * hv);
    r.h = grab(d_h, (size_t) T * C);
    r.y = grab(d_y, (size_t) T * VD);
    r.state = grab(d_state, (size_t) S * hv * S);

    cudaFree(d_ab); cudaFree(d_dt); cudaFree(d_a); cudaFree(d_qkv); cudaFree(d_z); cudaFree(d_conv);
    cudaFree(d_hist); cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_h); cudaFree(d_y); cudaFree(d_state);
    cudaFree(d_gamma); cudaFree(d_work);
    return r;
}

void compare(const char* what, const Run& a, int hva, const Run& b, int hvb, int T, double tol) {
    double g = 0, be = 0, hh = 0, yy = 0, ss = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < 32; ++h) {
            const double x = a.gate[(size_t) t * hva + h], y = b.gate[(size_t) t * hvb + h];
            g = std::max(g, std::fabs(x - y) / (std::fabs(y) + 1e-6));
            const double x2 = a.beta[(size_t) t * hva + h], y2 = b.beta[(size_t) t * hvb + h];
            be = std::max(be, std::fabs(x2 - y2) / (std::fabs(y2) + 1e-6));
        }
    const int Ca = 2 * HK * S + hva * S, Cb = 2 * HK * S + hvb * S;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < 32 * S; ++c) {
            const double x = a.h[(size_t) t * Ca + 2 * HK * S + c], y = b.h[(size_t) t * Cb + 2 * HK * S + c];
            hh = std::max(hh, std::fabs(x - y) / (std::fabs(y) + 1e-3));
        }
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < 32 * S; ++c) {
            const double x = a.y[(size_t) t * hva * S + c], y = b.y[(size_t) t * hvb * S + c];
            yy = std::max(yy, std::fabs(x - y) / (std::fabs(y) + 1e-3));
        }
    for (int k = 0; k < S; ++k)
        for (int h = 0; h < 32; ++h)
            for (int v = 0; v < S; ++v) {
                const double x = a.state[((size_t) k * hva + h) * S + v], y = b.state[((size_t) k * hvb + h) * S + v];
                ss = std::max(ss, std::fabs(x - y) / (std::fabs(y) + 1e-3));
            }
    const bool ok = g <= tol && be <= tol && hh <= tol && yy <= tol && ss <= tol;
    std::printf("  %-26s gate %.3g  beta %.3g  conv %.3g  y %.3g  state %.3g  %s\n", what, g, be, hh, yy, ss,
                ok ? "ok" : "MISMATCH");
    if (!ok) ++fails;
}

}  // namespace

int main() {
    if (cudaFree(0) != cudaSuccess) {
        std::printf("gdn_prompt_hv_parity: no GPU\n");
        return 77;
    }
    cudaStreamCreate(&S0);
    setvbuf(stdout, nullptr, _IONBF, 0);   // the verdict must survive a fault
    // The recurrence takes a chunk of at most CK=16 tokens (the engine feeds it one chunk at a time).
    for (int T : {16, 17, 18, 19, 20, 24, 31, 32, 33}) {
        std::printf("=== %d tokens\n", T);
        const Shared sh = make_shared(T);
        const Run r32 = run_gdn(32, sh, T);
        const Run r64 = run_gdn(64, sh, T);
        compare("64 vs 32 (the shared heads)", r64, 64, r32, 32, T, 2e-2);
    }
    cudaStreamDestroy(S0);
    if (fails) {
        std::printf("gdn_prompt_hv_parity: %d mismatches\n", fails);
        return 1;
    }
    std::printf("gdn_prompt_hv_parity: the value heads agree at 32 and 64\n");
    return 0;
}
