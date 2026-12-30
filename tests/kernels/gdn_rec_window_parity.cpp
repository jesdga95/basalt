// tests/kernels/gdn_rec_window_parity.cpp - dec_gdn_rec's window of rows against a longer window of rows: the rows both
// windows hold must come out bitwise the same.  A window of at most kSegMaxT rows takes the per-segment kernel, a
// longer one the tree kernel, and each must run the width's own kernel (n_embd / 256 blocks) or the longer window reads
// past the end of the rows it was given.
//
// Exit 77 without a GPU.
#include "basalt/kernels/gdn_window.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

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
std::vector<float> randn(size_t n, float sd) {
    std::vector<float> v(n);
    for (auto& x : v) x = sd * nd(rng);
    return v;
}
std::vector<uint16_t> randbf(size_t n, float sd) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) {
        const float f = sd * nd(rng);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        x = (uint16_t) (u >> 16);
    }
    return v;
}
void* zeros(size_t bytes) {
    void* d = nullptr;
    cudaMalloc(&d, bytes);
    cudaMemset(d, 0xff, bytes);   // unwritten bytes compare too
    return d;
}
bool same(const char* what, const void* a, const void* b, size_t bytes) {
    std::vector<unsigned char> x(bytes), y(bytes);
    cudaStreamSynchronize(S0);
    cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost);
    size_t d = 0;
    for (size_t i = 0; i < bytes; ++i) d += x[i] != y[i];
    if (d) std::printf("  %s: %zu bytes differ\n", what, d);
    return d == 0;
}

struct Geo {
    int n_embd, h_k, h_v;
};

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    cudaStreamCreate(&S0);
    // the widths dec_gdn_rec is built for, with the value heads each of them is used with
    const Geo geos[] = {{2048, 16, 32}, {2560, 16, 32}, {3072, 16, 64}, {5120, 16, 48}};
    // a window of kSegMaxT rows against a window of more rows: the rows both hold must match bitwise
    const int short_rows = kSegMaxT, long_rows = kSegMaxT + 4;
    for (const Geo& g : geos) {
        const int SS = 128, C = 2 * g.h_k * SS + g.h_v * SS, VD = g.h_v * SS, E = g.n_embd;
        const size_t sf = (size_t) SS * g.h_v * SS + (size_t) C * 3;
        // the same inputs for both windows: the state, the projections and the weights
        float* state = up(randn(sf, 0.05f));
        DecRecArgs a;
        a.state = state;
        a.qkv = up(randn((size_t) long_rows * C, 1.f));
        a.conv_w = up(randn((size_t) C * 4, 0.5f));
        a.x = up(randn((size_t) long_rows * E, 1.f));
        a.w_alpha = up(randbf((size_t) g.h_v * E, 0.02f));
        a.w_beta = up(randbf((size_t) g.h_v * E, 0.02f));
        a.dt = up(randn(g.h_v, 0.5f));
        a.ssm_a = up(randn(g.h_v, 0.5f));
        a.z = up(randn((size_t) long_rows * VD, 1.f));
        a.gamma = up(randn(SS, 1.f));
        a.C = C; a.n_embd = E; a.h_k = g.h_k; a.h_v = g.h_v; a.eps = 1e-6f;
        // two windows, each with its own outputs
        float *h[2], *gate[2], *beta[2], *y[2], *o[2];
        uint16_t* y16[2];
        void* yq[2];
        for (int p = 0; p < 2; ++p) {
            const int rows = p == 0 ? short_rows : long_rows;
            h[p] = (float*) zeros((size_t) rows * C * 4);
            gate[p] = (float*) zeros((size_t) rows * g.h_v * 4);
            beta[p] = (float*) zeros((size_t) rows * g.h_v * 4);
            y[p] = (float*) zeros((size_t) rows * VD * 4);
            o[p] = (float*) zeros((size_t) rows * VD * 4);   // dec_gdn_rec's raw output where it runs as two launches
            y16[p] = (uint16_t*) zeros((size_t) rows * VD * 2);
            yq[p] = zeros((size_t) rows * (VD / 32) * 36);
        }
        for (int p = 0; p < 2; ++p) {
            const int rows = p == 0 ? short_rows : long_rows;
            a.h = h[p]; a.gate = gate[p]; a.beta = beta[p]; a.y = y[p]; a.o = o[p]; a.y16 = y16[p]; a.yq = yq[p];
            dec_gdn_rec(a, rows, S0);
        }
        bool ok = cudaStreamSynchronize(S0) == cudaSuccess;
        // the short window's rows must match the long window's first rows
        ok = same("h", h[0], h[1], (size_t) short_rows * C * 4) && ok;
        ok = same("gate", gate[0], gate[1], (size_t) short_rows * g.h_v * 4) && ok;
        ok = same("beta", beta[0], beta[1], (size_t) short_rows * g.h_v * 4) && ok;
        ok = same("y", y[0], y[1], (size_t) short_rows * VD * 4) && ok;
        ok = same("y16", y16[0], y16[1], (size_t) short_rows * VD * 2) && ok;
        ok = same("yq", yq[0], yq[1], (size_t) short_rows * (VD / 32) * 36) && ok;
        std::printf("n_embd %d, %d value heads, %d rows against %d: %s\n", E, g.h_v, short_rows, long_rows,
                    ok ? "bitwise" : "FAIL");
        if (!ok) ++fails;
        for (int p = 0; p < 2; ++p) {
            cudaFree(h[p]); cudaFree(gate[p]); cudaFree(beta[p]); cudaFree(y[p]); cudaFree(o[p]); cudaFree(y16[p]); cudaFree(yq[p]);
        }
        for (void* p : {(void*) state, (void*) a.qkv, (void*) a.conv_w, (void*) a.x, (void*) a.w_alpha, (void*) a.w_beta,
                        (void*) a.dt, (void*) a.ssm_a, (void*) a.z, (void*) a.gamma})
            cudaFree(p);
    }
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
