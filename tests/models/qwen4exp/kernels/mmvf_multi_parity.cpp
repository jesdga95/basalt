// tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, plus CPU single-row exact-tree
// and double-precision references over decode and batch window widths, strided layouts, non-multiple rows, and edge values.
//   mmvf_multi_parity [iters]
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
float bf162f(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        c += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    return c;
}

// Host exact-tree mirror of bf16_f32_mmvf_kernel<BS> for bitwise verification of T=1 fast paths.
float cpu_mmvf_row(const float* x, const uint16_t* row, int n_in) {
    const int bs = k::mmvf_block_size(n_in);
    const int nw = bs / 32;
    const int npairs = n_in / 2;
    float wsum[8] = {};
    for (int warp = 0; warp < nw; ++warp) {
        float lane_v[32];
        for (int lane = 0; lane < 32; ++lane) {
            const int t = warp * 32 + lane;
            float acc = 0.0f;
            for (int pair = t; pair < npairs; pair += bs) {
                const float w0 = bf162f(row[2 * pair]);
                const float w1 = bf162f(row[2 * pair + 1]);
                acc = std::fmaf(w0, x[2 * pair], acc);
                acc = std::fmaf(w1, x[2 * pair + 1], acc);
            }
            lane_v[lane] = acc;
        }
        for (int off = 16; off > 0; off >>= 1) {
            float nxt[32];
            for (int lane = 0; lane < 32; ++lane) nxt[lane] = lane_v[lane] + lane_v[lane ^ off];
            std::memcpy(lane_v, nxt, sizeof(lane_v));
        }
        wsum[warp] = lane_v[0];
    }
    if (nw == 1) return wsum[0];
    float q[8];
    for (int i = 0; i < 8; ++i) q[i] = i < nw ? (wsum[i] + 0.0f) : 0.0f;
    if (nw == 2) return q[0] + q[1];
    if (nw <= 4) return (q[0] + q[2]) + (q[1] + q[3]);
    return ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
}

double cpu_dot_fp64(const float* x, const uint16_t* row, int n_in) {
    double s = 0.0;
    for (int i = 0; i < n_in; ++i) s += (double) bf162f(row[i]) * (double) x[i];
    return s;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 256;
    int bad = 0;
    for (const int n_in : {768, 2048, 3072, 4096, 512}) {
        std::vector<int> outs = {32, 128, 257, 512};
        if (n_in == 768) outs = {33, 257, 769, 3072, 3073};
        else if (n_in == 3072) outs = {96, 144, 257, 768, 769};
        else if (n_in == 2048) outs = {32, 48, 128, 257, 512, 2048};
        for (const int n_out : outs) {
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            // Verify T=1 output bitwise against the host exact-tree reference and against FP64 reference.
            for (int r = 0; r < n_out; ++r) {
                const float exact = cpu_mmvf_row(x.data(), w.data() + (size_t) r * n_in, n_in);
                if (std::memcmp(&ref[r], &exact, 4) != 0) {
                    std::printf("host exact mismatch n_in %d n_out %d row %d: got %.9g want %.9g\n", n_in, n_out, r, ref[r], exact);
                    ++bad;
                    break;
                }
                const double d64 = cpu_dot_fp64(x.data(), w.data() + (size_t) r * n_in, n_in);
                if (std::abs((double) ref[r] - d64) > 1e-4 * std::max(1.0, std::abs(d64))) {
                    std::printf("fp64 mismatch n_in %d n_out %d row %d: got %.9g fp64 %.9g\n", n_in, n_out, r, ref[r], d64);
                    ++bad;
                    break;
                }
            }
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
                if (d) { std::printf("multi n_in %d n_out %d n_tok %d: %zu outputs differ\n", n_in, n_out, n_tok, d); ++bad; }
                if (n_out >= 2 && (n_in == 2048 || n_in == 4096 || n_in == 512)) {
                    std::vector<int> splits = {n_out / 2};
                    if (n_out == 257) { splits.push_back(256); splits.push_back(127); }
                    for (const int n0 : splits) {
                        const int n1 = n_out - n0;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
                        size_t dp = 0;
                        for (int t = 0; t < n_tok; ++t) {
                            dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                            dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
                        }
                        if (dp) { std::printf("pair n_in %d n0 %d n1 %d n_tok %d: %zu rows differ\n", n_in, n0, n1, n_tok, dp); ++bad; }
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            // Strided ldx/ldy + tail guard sentinel check on decode/batch token counts.
            if (n_in == 768 || n_in == 2048 || n_in == 3072) {
                const int ldx = n_in + 16;
                const int ldy = n_out + 7;
                const int nt = 13;
                std::vector<float> xs((size_t) nt * ldx, 0.f);
                for (int t = 0; t < nt; ++t) std::memcpy(&xs[(size_t) t * ldx], &x[(size_t) t * n_in], (size_t) n_in * 4);
                const float sentinel = -1234.5f;
                std::vector<float> ys_init((size_t) nt * ldy, sentinel);
                float *dxs = dalloc<float>(xs.size()), *dys = dalloc<float>(ys_init.size());
                ck(cudaMemcpy(dxs, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice), "up xs");
                ck(cudaMemcpy(dys, ys_init.data(), ys_init.size() * 4, cudaMemcpyHostToDevice), "up ys");
                k::bf16_gemv_fp32_mmvf_multi(dxs, ldx, dw, dys, ldy, n_in, n_out, nt, nullptr);
                const std::vector<float> gs = down(dys, ys_init.size());
                size_t ds = 0, dg = 0;
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < n_out; ++r)
                        ds += std::memcmp(&gs[(size_t) t * ldy + r], &ref[(size_t) t * n_out + r], 4) != 0;
                    for (int r = n_out; r < ldy; ++r)
                        dg += std::memcmp(&gs[(size_t) t * ldy + r], &sentinel, 4) != 0;
                }
                if (ds || dg) { std::printf("strided n_in %d n_out %d: diff=%zu guard=%zu\n", n_in, n_out, ds, dg); ++bad; }
                cudaFree(dxs); cudaFree(dys);
            }
            if (n_in == 2048 && (n_out == 128 || n_out == 257 || n_out == 512)) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                for (const int n_tok : {64, 110, 240}) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.1f us\n", n_in, n_out, n_tok, 1000.0 * ms / iters);
                    if (n_out == 257) {
                        const int n0 = 256, n1 = 1;
                        float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                        cudaEventRecord(a);
                        for (int i = 0; i < iters; ++i)
                            k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                        cudaEventRecord(b);
                        cudaEventSynchronize(b);
                        cudaEventElapsedTime(&ms, a, b);
                        std::printf("pair  n_in %d n0 256 n1 1 n_tok %d: %.1f us\n", n_in, n_tok, 1000.0 * ms / iters);
                        cudaFree(y0); cudaFree(y1);
                    }
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    // Edge values: signed zero, +/-inf, NaN across fast-path input widths.
    for (const int n_in : {768, 2048, 3072}) {
        const int n_out = 17, n_tok = 6;
        std::vector<uint16_t> w((size_t) n_out * n_in, f2bf16(0.f));
        std::vector<float> x((size_t) n_tok * n_in, 0.f);
        w[0] = f2bf16(-0.f);
        x[0] = -0.f;
        w[(size_t) 1 * n_in + 3] = f2bf16(1.f);
        x[(size_t) 1 * n_in + 3] = std::numeric_limits<float>::infinity();
        w[(size_t) 2 * n_in + 5] = f2bf16(-1.f);
        x[(size_t) 2 * n_in + 5] = std::numeric_limits<float>::infinity();
        w[(size_t) 3 * n_in + 7] = f2bf16(1.f);
        x[(size_t) 3 * n_in + 7] = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < n_in; ++i) {
            w[(size_t) 4 * n_in + i] = f2bf16((i & 1) ? -0.5f : 0.5f);
            x[(size_t) 4 * n_in + i] = 1.f;
        }
        uint16_t* dw = dalloc<uint16_t>(w.size());
        float* dx = dalloc<float>(x.size());
        float *dy = dalloc<float>((size_t) n_tok * n_out), *dref = dalloc<float>((size_t) n_tok * n_out);
        ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up ew");
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up ex");
        for (int t = 0; t < n_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
        k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
        const std::vector<float> ref = down(dref, (size_t) n_tok * n_out);
        const std::vector<float> got = down(dy, (size_t) n_tok * n_out);
        const size_t d = ndiff(got, ref);
        if (d) { std::printf("edge n_in %d: %zu outputs differ\n", n_in, d); ++bad; }
        for (int t = 0; t < n_tok; ++t) {
            for (int r = 0; r < n_out; ++r) {
                const float exact = cpu_mmvf_row(&x[(size_t) t * n_in], &w[(size_t) r * n_in], n_in);
                const float g = got[(size_t) t * n_out + r];
                if (std::isnan(exact)) { if (!std::isnan(g)) { ++bad; } }
                else if (std::memcmp(&g, &exact, 4) != 0) {
                    std::printf("edge host mismatch n_in %d t=%d r=%d: got %.9g want %.9g\n", n_in, t, r, g, exact);
                    ++bad;
                }
            }
        }
        cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
