// tests/kernels/mmvq_mx_parity.cu - the tensor-core products of MXFP8 (type 46), BF16 (type 30), and F16 (type 1)
// matrices, against exact references on the host (synthetic, at DeepSeek-V4.1's and Qwen4's projection shapes; GPU,
// no model):
//
//   native_mmvq 46/30/1   every output against the double-precision sum of the exact weight values times the exact Q8_1
//                         values the GPU quantized (tolerance: fp32 accumulation, 2^-20 of the sum of magnitudes); every
//                         column of a T-column call bitwise equal to its single-column call, T from 1 to 40
//   prefill::mmq 46       MMQ's MXFP8 product (prefill/moe_mxfp8.hpp's GEMM) against the double-precision sum over the
//                         activation planes the GPU wrote, decoded (bound: one fp32 rounding per 128-value K step); quantize's row map; the clamped SwiGLU's planes
//                         against the SwiGLU of the rows, within E4M3's rounding
//
//     build/mmvq_mx_parity [--bench]    --bench: decode GB/s (one and eight columns) and prompt TFLOPS at the model's shapes
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace mmq = basalt::prefill::mmq;
using basalt::kernels::native_mmvq;
using basalt::kernels::native_mxfp8_mmvq_grouped;
using basalt::kernels::native_mxfp8_mmvq_pair;
using basalt::kernels::native_quantize_q8_1;

int failures = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "mmvq_mx_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
void check(bool ok, const std::string& what) {
    std::printf("  %-78s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) ++failures;
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return NAN;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double bf16(uint16_t u) {
    const uint32_t b = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
double half_lo(const uint8_t* p) {
    uint16_t u;
    std::memcpy(&u, p, 2);
    __half_raw r;
    r.x = u;
    return (double) __half2float(__half(r));
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(T)), "malloc");
    if (!h.empty()) ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
template <class T>
std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return h;
}

// A matrix of `rows` x `cols` in type 46 (block_mxfp8 rows) or 30 (BF16 rows), and its exact values.
struct Matrix {
    int type, rows, cols;
    std::vector<uint8_t> bytes;
    std::vector<double> v;   // [rows][cols]
};
Matrix make_matrix(int type, int rows, int cols, uint32_t seed) {
    Matrix m{type, rows, cols, {}, {}};
    std::mt19937 rng(seed);
    m.v.resize((size_t) rows * cols);
    if (type == 46) {
        const size_t rb = (size_t) cols / 128 * 132;
        m.bytes.resize(rb * rows);
        for (int r = 0; r < rows; ++r)
            for (int b = 0; b < cols / 128; ++b) {
                uint8_t* blk = m.bytes.data() + r * rb + (size_t) b * 132;
                for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 8);
                for (int k = 0; k < 128; ++k) {
                    uint8_t c = (uint8_t) rng();
                    if ((c & 0x7F) == 0x7F) c = 0x38;
                    blk[4 + k] = c;
                    m.v[(size_t) r * cols + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
                }
            }
    } else if (type == 1) {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        m.bytes.resize((size_t) rows * cols * 2);
        for (size_t i = 0; i < (size_t) rows * cols; ++i) {
            const __half h = __float2half_rn(nd(rng));
            const uint16_t b = __half_as_ushort(h);
            std::memcpy(m.bytes.data() + 2 * i, &b, 2);
            m.v[i] = (double) __half2float(h);
        }
    } else {
        std::normal_distribution<float> nd(0.0f, 0.02f);
        m.bytes.resize((size_t) rows * cols * 2);
        for (size_t i = 0; i < (size_t) rows * cols; ++i) {
            float f = nd(rng);
            uint32_t u;
            std::memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t) (u >> 16);
            std::memcpy(m.bytes.data() + 2 * i, &b, 2);
            m.v[i] = bf16(b);
        }
    }
    return m;
}

// --------------------------------------------------------------------------- native_mmvq
__global__ void sweep_kernel(const uint4* p, size_t n, unsigned* sink) {
    uint4 a{};
    for (size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = p[i];
        a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w;
    }
    if ((a.x ^ a.y ^ a.z ^ a.w) == 0x9E3779B9u) *sink = 1;
}

// The time of one call with L2 cold (a 256 MiB buffer read before it: clean lines, none of the call's), the median of
// `reps`.
template <class F>
double cold_us(F&& call, cudaStream_t s, int reps = 15) {
    static void* flush = nullptr;
    const size_t fb = (size_t) 256 << 20;
    if (!flush) {
        ck(cudaMalloc(&flush, fb + 16), "malloc flush");
        ck(cudaMemset(flush, 1, fb + 16), "flush fill");
    }
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    std::vector<double> t;
    for (int i = 0; i < reps + 2; ++i) {
        sweep_kernel<<<1024, 256, 0, s>>>((const uint4*) flush, fb / 16, (unsigned*) ((char*) flush + fb));
        cudaEventRecord(a, s);
        call();
        cudaEventRecord(b, s);
        ck(cudaEventSynchronize(b), "bench");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, a, b);
        if (i >= 2) t.push_back(1e3 * ms);
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

void native_case(const Matrix& m, int max_cols, bool bench, uint64_t frozen = 0) {
    const int n_in = m.cols, n_out = m.rows;
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(7 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    // The frozen case uses exact binary fractions independent of the standard library's normal distribution.
    for (float& f : x) f = frozen ? (int(rng() % 2049) - 1024) * (1.0f / 512) : nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qrow * max_cols);
    // the activations' exact values
    std::vector<double> xv((size_t) max_cols * n_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * n_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    const char* tn = m.type == 46 ? "MXFP8" : m.type == 1 ? "F16" : "BF16";
    // single columns: the references
    std::vector<std::vector<float>> single(max_cols);
    double worst = 0.0, worst_abs = 0.0;
    for (int c = 0; c < max_cols; ++c) {
        native_mmvq(m.type, d_w, (const uint8_t*) d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        single[c] = host(d_y1, n_out);
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const double diff = std::fabs((double) single[c][r] - sum);
            const double err = diff / std::max(mag, 1e-30);
            worst_abs = std::max(worst_abs, std::isfinite(single[c][r]) ? diff : 1e9);
            worst = std::max(worst, std::isfinite(single[c][r]) ? err : 1e9);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "%s [%d x %d] vs exact, %d cols (abs %.2e, rel %.2e)", tn, n_out, n_in,
                  max_cols, worst_abs, worst);
    check(worst < std::ldexp(1.0, -20), what);
    if (frozen) {
        uint64_t hash = 14695981039346656037ULL;
        for (const auto& col : single) {
            for (float f : col) {
                uint32_t word;
                std::memcpy(&word, &f, sizeof word);
                hash = (hash ^ word) * 1099511628211ULL;
            }
        }
        std::snprintf(what, sizeof what, "%s [%d x %d]: frozen single-column output", tn, n_out, n_in);
        check(hash == frozen, what);
        // A dependent product may prefetch weights but must wait for fresh activations.
        for (int cols : {1, 4}) {
            if (cols > max_cols) continue;
            ck(cudaMemsetAsync(d_q, 0, qrow * cols, s), "clear input");
            const basalt::kernels::PdlScope scope(true, true);
            native_quantize_q8_1(d_x, d_q, n_in, cols, s);
            native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, cols, s);
            ck(cudaStreamSynchronize(s), "dependent product");
            const auto y = host(d_y, (size_t) n_out * cols);
            bool equal = true;
            for (int c = 0; c < cols; ++c)
                equal &= std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), sizeof(float) * n_out) == 0;
            std::snprintf(what, sizeof what, "%s [%d x %d]: producer and %d-column product", tn, n_out, n_in, cols);
            check(equal, what);
        }
    }
    bool same = true;
    for (int T : {2, 3, 4, 6, 8, 9, 16, 17, 31, 33, 40}) {
        if (T > max_cols) continue;
        native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s);
        const std::vector<float> y = host(d_y, (size_t) n_out * T);
        for (int c = 0; c < T && same; ++c) same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
    }
    std::snprintf(what, sizeof what, "%s [%d x %d]: T-column calls bitwise equal to single-column calls", tn, n_out, n_in);
    check(same, what);
    if (m.type == 46) {
#include "mmvq_mx_parity_packed.inc"
    }
    if (m.type == 30 || m.type == 1) {
        // 8-byte-aligned (non-16-byte-aligned) pointer fallback must match 16-byte-aligned path bit for bit
        uint8_t* d_w8 = nullptr;
        ck(cudaMalloc(&d_w8, m.bytes.size() + 8), "malloc w8");
        ck(cudaMemcpy(d_w8 + 8, m.bytes.data(), m.bytes.size(), cudaMemcpyHostToDevice), "upload w8");
        bool align_same = true;
        for (int T : {1, 6, 9, 16, 33}) {
            if (T > max_cols) continue;
            native_mmvq(m.type, d_w8 + 8, d_q, d_y, n_in, n_out, T, s);
            const std::vector<float> y = host(d_y, (size_t) n_out * T);
            for (int c = 0; c < T && align_same; ++c)
                align_same = std::memcmp(y.data() + (size_t) c * n_out, single[c].data(), 4 * n_out) == 0;
        }
        cudaFree(d_w8);
        std::snprintf(what, sizeof what, "%s [%d x %d]: 8-byte-aligned weights bitwise equal to 16-byte-aligned", tn,
                      n_out, n_in);
        check(align_same, what);
    }
    if (bench) {
        for (int T : {1, 6, 8}) {
            if (T > max_cols) continue;
            const double us = cold_us([&] { native_mmvq(m.type, d_w, d_q, d_y, n_in, n_out, T, s); }, s);
            std::printf("  bench %-5s [%6d x %5d] T=%d  %8.1f us  %7.1f GB/s of weights (L2 cold)\n", tn, n_out, n_in, T,
                        us, (double) m.bytes.size() / (us * 1e3));
        }
    }
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}

void pair_case(int n_out, int n_in, int max_cols, bool bench) {
    const Matrix m0 = make_matrix(46, n_out, n_in, 21 + n_out);
    const Matrix m1 = make_matrix(46, n_out, n_in, 31 + n_out);
    if (bench) max_cols = std::max(max_cols, 8);
    std::mt19937 rng(17 + n_in);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) max_cols * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * max_cols), "malloc q");
    float *d_y0 = nullptr, *d_y1 = nullptr, *d_r0 = nullptr, *d_r1 = nullptr;
    const size_t ybytes = sizeof(float) * (size_t) n_out * max_cols;
    ck(cudaMalloc(&d_y0, ybytes), "malloc y0");
    ck(cudaMalloc(&d_y1, ybytes), "malloc y1");
    ck(cudaMalloc(&d_r0, ybytes), "malloc r0");
    ck(cudaMalloc(&d_r1, ybytes), "malloc r1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, n_in, max_cols, s);
    bool same = true;
    for (int T : {1, 2, 6, 8, 9, 16, 17, 32, 40}) {
        if (T > max_cols) continue;
        native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, s);
        native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, s);
        native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0, d_y1, n_in, n_out, T, s);
        const size_t n = (size_t) n_out * T;
        const std::vector<float> r0 = host(d_r0, n), r1 = host(d_r1, n), y0 = host(d_y0, n), y1 = host(d_y1, n);
        same = same && std::memcmp(r0.data(), y0.data(), 4 * n) == 0 && std::memcmp(r1.data(), y1.data(), 4 * n) == 0;
    }
    char what[160];
    std::snprintf(what, sizeof what, "MXFP8 pair 2x[%d x %d] (T<=%d): bitwise equal to two native_mmvq calls", n_out,
                  n_in, max_cols);
    check(same, what);
    if (bench) {
        const double bytes = 2.0 * (double) m0.bytes.size();
        for (int T : {1, 6, 8}) {
            const double us_sep = cold_us(
                [&] {
                    native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, s);
                    native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, s);
                },
                s);
            const double us_pair = cold_us(
                [&] { native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_y0, d_y1, n_in, n_out, T, s); }, s);
            std::printf("  bench PAIR  2x[%4d x %4d] T=%d  sep %6.1f us (%6.1f GB/s)  pair %6.1f us (%6.1f GB/s, %.2fx)\n",
                        n_out, n_in, T, us_sep, bytes / (us_sep * 1e3), us_pair, bytes / (us_pair * 1e3),
                        us_sep / us_pair);
        }
    }
    cudaFree(d_w0);
    cudaFree(d_w1);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y0);
    cudaFree(d_y1);
    cudaFree(d_r0);
    cudaFree(d_r1);
    cudaStreamDestroy(s);
}

void grouped_case(int n_groups, int n_out, int n_in, int max_cols, bool bench) {
    if (bench) max_cols = std::max(max_cols, 16);
    const Matrix m = make_matrix(46, n_groups * n_out, n_in, 100 + n_groups * 17 + n_out);
    std::mt19937 rng(70 + n_in + n_groups);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int total_in = n_groups * n_in, total_out = n_groups * n_out;
    std::vector<float> x((size_t) max_cols * total_in);
    for (float& f : x) f = nd(rng);
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    const size_t qgrp = basalt::kernels::native_q8_1_bytes(n_in, 1);
    const size_t wgrp = m.bytes.size() / (size_t) n_groups;
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qgrp * (size_t) n_groups * max_cols), "malloc q");
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) total_out * max_cols), "malloc y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    native_quantize_q8_1(d_x, d_q, total_in, max_cols, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> q = host((const uint8_t*) d_q, qgrp * (size_t) n_groups * max_cols);
    std::vector<double> xv((size_t) max_cols * total_in);
    for (int c = 0; c < max_cols; ++c)
        for (int b = 0; b < total_in / 32; ++b) {
            const uint8_t* blk = q.data() + ((size_t) c * n_groups * (n_in / 32) + b) * 36;
            const double d = half_lo(blk);
            for (int k = 0; k < 32; ++k) xv[(size_t) c * total_in + 32 * b + k] = d * (int8_t) blk[4 + k];
        }
    std::vector<std::vector<float>> single(max_cols, std::vector<float>(total_out));
    for (int c = 0; c < max_cols; ++c) {
        for (int g = 0; g < n_groups; ++g) {
            native_mmvq(46, d_w + (size_t) g * wgrp,
                        (const uint8_t*) d_q + ((size_t) c * n_groups + g) * qgrp, d_y1, n_in, n_out, 1, s);
            const auto yh = host(d_y1, n_out);
            std::copy(yh.begin(), yh.end(), single[c].begin() + (size_t) g * n_out);
        }
    }
    bool same = true;
    double ref_max_abs = 0.0, ref_max_rel = 0.0;
    double cpu_max_abs = 0.0, cpu_max_rel = 0.0;
    for (int T : {1, 2, 3, 6, 8, 9, 16, 17, 31, 32, 33, 40}) {
        if (T > max_cols) continue;
        native_mxfp8_mmvq_grouped(d_w, d_q, d_y, n_in, n_out, n_groups, T, s);
        const std::vector<float> y = host(d_y, (size_t) total_out * T);
        for (int c = 0; c < T; ++c) {
            const float* yc = y.data() + (size_t) c * total_out;
            if (std::memcmp(yc, single[c].data(), 4 * (size_t) total_out) != 0) same = false;
            for (int i = 0; i < total_out; ++i) {
                const double ad = std::fabs((double) yc[i] - (double) single[c][i]);
                ref_max_abs = std::max(ref_max_abs, ad);
                ref_max_rel = std::max(ref_max_rel, ad / std::max(std::fabs((double) single[c][i]), 1e-30));
            }
        }
        if (T == max_cols || (T == 8 && max_cols >= 8)) {
            const int row_step = std::max(1, n_out / 32);
            for (int c = 0; c < T; ++c)
                for (int g = 0; g < n_groups; ++g)
                    for (int r = 0; r < n_out; r += row_step) {
                        double sum = 0.0, mag = 0.0;
                        const size_t wrow = (size_t) (g * n_out + r) * n_in;
                        const size_t xoff = (size_t) c * total_in + (size_t) g * n_in;
                        for (int k = 0; k < n_in; ++k) {
                            const double p = m.v[wrow + k] * xv[xoff + k];
                            sum += p;
                            mag += std::fabs(p);
                        }
                        const float got = y[(size_t) c * total_out + (size_t) g * n_out + r];
                        const double ad = std::isfinite(got) ? std::fabs((double) got - sum) : 1e9;
                        cpu_max_abs = std::max(cpu_max_abs, ad);
                        cpu_max_rel = std::max(cpu_max_rel, ad / std::max(mag, 1e-30));
                    }
        }
    }
    char what[192];
    std::snprintf(what, sizeof what,
                  "MXFP8 grouped %dx[%d x %d]: bitwise vs single (max abs %.1e rel %.1e)",
                  n_groups, n_out, n_in, ref_max_abs, ref_max_rel);
    check(same, what);
    std::snprintf(what, sizeof what,
                  "MXFP8 grouped %dx[%d x %d] vs fp64 CPU (max abs %.2e, rel %.2e)",
                  n_groups, n_out, n_in, cpu_max_abs, cpu_max_rel);
    check(cpu_max_rel < std::ldexp(1.0, -20), what);
    if (bench) {
        for (int T : {1, 2, 4, 6, 8, 16}) {
            if (T > max_cols) continue;
            const double us_g = cold_us([&] {
                native_mxfp8_mmvq_grouped(d_w, d_q, d_y, n_in, n_out, n_groups, T, s);
            }, s);
            const double us_s = cold_us([&] {
                for (int c = 0; c < T; ++c)
                    for (int g = 0; g < n_groups; ++g)
                        native_mmvq(46, d_w + (size_t) g * wgrp,
                                    (const uint8_t*) d_q + ((size_t) c * n_groups + g) * qgrp,
                                    d_y + (size_t) c * total_out + (size_t) g * n_out, n_in, n_out, 1, s);
            }, s);
            std::printf("  bench MXFP8 grouped %dx[%4d x %4d] T=%2d  %6.1f us (%6.1f GB/s) vs fallback %6.1f us (%6.1f GB/s, %.2fx)\n",
                        n_groups, n_out, n_in, T, us_g, (double) m.bytes.size() / (us_g * 1e3),
                        us_s, (double) m.bytes.size() / (us_s * 1e3), us_s / us_g);
        }
    }
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}

// --------------------------------------------------------------------------- prefill::mmq 46
size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * cols + 15) & ~(size_t) 15; }

void mmq_case(int rows, int cols, int T, bool bench) {
    const Matrix m = make_matrix(46, rows, cols, 11 + rows);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * cols);
    for (float& f : x) f = nd(rng);
    std::vector<int32_t> ident(T), rev(T), bounds{0, T};
    for (int i = 0; i < T; ++i) ident[i] = i, rev[i] = T - 1 - i;
    uint8_t* d_w = dev(m.bytes);
    float* d_x = dev(x);
    int32_t *d_ident = dev(ident), *d_rev = dev(rev), *d_bounds = dev(bounds);
    const size_t qb = mmq::q8_bytes(T, cols);
    void *d_q = nullptr, *d_q2 = nullptr;
    ck(cudaMalloc(&d_q, qb), "malloc q");
    ck(cudaMalloc(&d_q2, qb), "malloc q2");
    float* d_y = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) T * rows), "malloc y");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    char what[160];
    check(mmq::supported(46) && mmq::fits(46, rows) && qb >= basalt::prefill::mxfp8::act_bytes(T, cols),
          "mmq: MXFP8 supported, fits, q8 buffers hold its planes");
    mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
    mmq::quantize(d_x, d_rev, d_q2, 46, cols, cols, T, s);
    ck(cudaStreamSynchronize(s), "quantize");
    const std::vector<uint8_t> act = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    const std::vector<uint8_t> act2 = host((const uint8_t*) d_q2, basalt::prefill::mxfp8::act_bytes(T, cols));
    const uint8_t* sc = act.data() + scale_off(T, cols);
    const uint8_t* sc2 = act2.data() + scale_off(T, cols);
    bool mapped = true;
    for (int r = 0; r < T && mapped; ++r)
        mapped = std::memcmp(act2.data() + (size_t) r * cols, act.data() + (size_t) rev[r] * cols, cols) == 0 &&
                 std::memcmp(sc2 + (size_t) r * (cols / 32), sc + (size_t) rev[r] * (cols / 32), cols / 32) == 0;
    check(mapped, "mmq quantize: row r of the planes is row ids[r] of x");
    mmq::Context ctx;
    mmq::Product p;
    p.w = d_w;
    p.type = 46;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = m.bytes.size();
    p.n = 1;
    p.xq = d_q;
    p.bounds = d_bounds;
    p.ids = d_ident;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = d_y;
    p.ld_dst = rows;
    ctx.run(p, s);
    ck(cudaStreamSynchronize(s), "run");
    const std::vector<float> y = host(d_y, (size_t) T * rows);
    double worst = 0.0;
    for (int t = 0; t < T; t += std::max(1, T / 37))
        for (int r = 0; r < rows; r += 7) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < cols; ++k) {
                const double a = e4m3(act[(size_t) t * cols + k]) * ue8m0(sc[(size_t) t * (cols / 32) + k / 32]);
                const double pr = m.v[(size_t) r * cols + k] * a;
                sum += pr;
                mag += std::fabs(pr);
            }
            const double v = y[(size_t) t * rows + r];
            worst = std::max(worst, std::isfinite(v) ? std::fabs(v - sum) / std::max(mag, 1e-30) : 1e9);
        }
    // fp32 accumulation once per 128-value K step of the GEMM: cols / 128 roundings of at most 2^-24 of the running sum
    const double tol = (cols / 128 + 1) * std::ldexp(1.0, -23);
    std::snprintf(what, sizeof what, "mmq MXFP8 [%d x %d] x %d rows vs exact sums over its planes (worst %.2e, bound %.1e)",
                  rows, cols, T, worst, tol);
    check(worst < tol, what);
    // the clamped SwiGLU's planes: gate/up [T][2 cols] -> h [T][cols]
    std::vector<float> gu((size_t) T * 2 * cols);
    for (float& f : gu) f = 4.0f * nd(rng);
    float* d_gu = dev(gu);
    const float limit = 10.0f;
    mmq::swiglu_clamped_quantize(d_gu, nullptr, d_q, 46, T, cols, limit, s);
    ck(cudaStreamSynchronize(s), "swiglu");
    const std::vector<uint8_t> hs = host((const uint8_t*) d_q, basalt::prefill::mxfp8::act_bytes(T, cols));
    double hw = 0.0;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < cols; ++k) {
            const double g = std::min<double>(gu[(size_t) t * 2 * cols + k], limit);
            const double u = std::clamp<double>(gu[(size_t) t * 2 * cols + cols + k], -limit, limit);
            const double h = g / (1.0 + std::exp(-g)) * u;
            const double sb = ue8m0(hs[scale_off(T, cols) + (size_t) t * (cols / 32) + k / 32]);
            const double got = e4m3(hs[(size_t) t * cols + k]) * sb;
            hw = std::max(hw, std::fabs(got - h) / (std::fabs(h) * 0.0625 + sb * std::ldexp(1.0, -9) + 1e-30));
        }
    std::snprintf(what, sizeof what, "mmq MXFP8 clamped SwiGLU planes within E4M3 rounding of h (worst %.2f of it)", hw);
    check(hw <= 1.0001, what);
    if (bench) {
        mmq::quantize(d_x, nullptr, d_q, 46, cols, cols, T, s);
        const double sec = 1e-6 * cold_us([&] { ctx.run(p, s); }, s, 9);
        std::printf("  bench mmq MXFP8 [%6d x %5d] x %5d rows  %8.1f us  %6.1f TFLOPS\n", rows, cols, T, sec * 1e6,
                    2.0 * T * rows * cols / sec / 1e12);
    }
    cudaFree(d_gu);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_ident);
    cudaFree(d_rev);
    cudaFree(d_bounds);
    cudaFree(d_q);
    cudaFree(d_q2);
    cudaFree(d_y);
    cudaStreamDestroy(s);
}

void capture_case() {
    const int n_out = 512, n_in = 5120, T = 6;
    const Matrix m0 = make_matrix(46, n_out, n_in, 41);
    const Matrix m1 = make_matrix(46, n_out, n_in, 42);
    std::mt19937 rng(43);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * n_in);
    for (float& f : x) f = nd(rng);
    uint8_t *d_w0 = dev(m0.bytes), *d_w1 = dev(m1.bytes);
    float* d_x = dev(x);
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    void* d_q = nullptr;
    ck(cudaMalloc(&d_q, qrow * T), "malloc q");
    const size_t n = (size_t) n_out * T;
    const size_t ybytes = sizeof(float) * n;
    float *d_r0 = nullptr, *d_r1 = nullptr, *d_y0 = nullptr, *d_p0 = nullptr, *d_p1 = nullptr;
    ck(cudaMalloc(&d_r0, ybytes), "malloc r0");
    ck(cudaMalloc(&d_r1, ybytes), "malloc r1");
    ck(cudaMalloc(&d_y0, ybytes), "malloc y0");
    ck(cudaMalloc(&d_p0, ybytes), "malloc p0");
    ck(cudaMalloc(&d_p1, ybytes), "malloc p1");
    cudaStream_t st = nullptr, br = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream st");
    ck(cudaStreamCreateWithFlags(&br, cudaStreamNonBlocking), "stream br");
    ck(cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming), "event ev0");
    ck(cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming), "event ev1");

    native_quantize_q8_1(d_x, d_q, n_in, T, st);
    ck(cudaStreamSynchronize(st), "quantize");

    const struct {
        cudaStreamCaptureMode mode;
        const char* name;
    } modes[] = {
        {cudaStreamCaptureModeGlobal, "Global"},
        {cudaStreamCaptureModeThreadLocal, "ThreadLocal"},
        {cudaStreamCaptureModeRelaxed, "Relaxed"},
    };
    std::vector<std::vector<float>> cap_y0, cap_p0, cap_p1;
    std::vector<std::string> cap_notes;
    cap_y0.resize(3);
    cap_p0.resize(3);
    cap_p1.resize(3);
    cap_notes.resize(3);
    for (size_t mi = 0; mi < 3; ++mi) {
        const auto& mc = modes[mi];
        ck(cudaMemsetAsync(d_y0, 0, ybytes, st), "zero y0");
        ck(cudaMemsetAsync(d_p0, 0, ybytes, st), "zero p0");
        ck(cudaMemsetAsync(d_p1, 0, ybytes, st), "zero p1");
        ck(cudaStreamSynchronize(st), "zero sync");

        std::string note;
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(st, mc.mode) == cudaSuccess) {
            try {
                native_mmvq(46, d_w0, d_q, d_y0, n_in, n_out, T, st);
                if (cudaEventRecord(ev0, st) != cudaSuccess || cudaStreamWaitEvent(br, ev0, 0) != cudaSuccess) {
                    throw std::runtime_error("fork event failed");
                }
                native_mxfp8_mmvq_pair(d_w0, d_w1, d_q, d_p0, d_p1, n_in, n_out, T, br);
                if (cudaEventRecord(ev1, br) != cudaSuccess || cudaStreamWaitEvent(st, ev1, 0) != cudaSuccess) {
                    throw std::runtime_error("join event failed");
                }
                const cudaError_t ce = cudaStreamEndCapture(st, &g);
                if (ce != cudaSuccess) {
                    note = std::string("end capture: ") + cudaGetErrorString(ce);
                } else {
                    const cudaError_t ci = cudaGraphInstantiateWithFlags(&ge, g, 0);
                    if (ci != cudaSuccess) {
                        note = std::string("instantiate: ") + cudaGetErrorString(ci);
                    } else if (cudaGraphLaunch(ge, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess) {
                        note = std::string("replay: ") + cudaGetErrorString(cudaGetLastError());
                    } else {
                        cap_y0[mi] = host(d_y0, n);
                        cap_p0[mi] = host(d_p0, n);
                        cap_p1[mi] = host(d_p1, n);
                    }
                }
            } catch (const std::exception& ex) {
                note = ex.what();
                cudaGraph_t junk = nullptr;
                (void) cudaStreamEndCapture(st, &junk);
                if (junk) cudaGraphDestroy(junk);
            }
        } else {
            note = std::string("begin capture: ") + cudaGetErrorString(cudaGetLastError());
        }
        if (ge) cudaGraphExecDestroy(ge);
        if (g) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        cap_notes[mi] = note;
    }

    // Plain (non-capturing) reference after capture exercises the cudaStreamGetDevice path too.
    native_mmvq(46, d_w0, d_q, d_r0, n_in, n_out, T, st);
    native_mmvq(46, d_w1, d_q, d_r1, n_in, n_out, T, st);
    ck(cudaStreamSynchronize(st), "plain ref");
    const std::vector<float> r0 = host(d_r0, n), r1 = host(d_r1, n);

    for (size_t mi = 0; mi < 3; ++mi) {
        const auto& mc = modes[mi];
        std::string note = cap_notes[mi];
        bool ok = false;
        if (note.empty()) {
            ok = std::memcmp(cap_y0[mi].data(), r0.data(), ybytes) == 0 &&
                 std::memcmp(cap_p0[mi].data(), r0.data(), ybytes) == 0 &&
                 std::memcmp(cap_p1[mi].data(), r1.data(), ybytes) == 0;
            if (!ok) note = "output mismatch";
        }
        char what[160];
        if (note.empty()) {
            std::snprintf(what, sizeof what, "MXFP8 graph capture (%s, direct + forked pair): bitwise equal", mc.name);
        } else {
            std::snprintf(what, sizeof what, "MXFP8 graph capture (%s): %s", mc.name, note.c_str());
        }
        check(ok, what);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaStreamDestroy(st);
    cudaStreamDestroy(br);
    cudaFree(d_w0);
    cudaFree(d_w1);
    cudaFree(d_x);
    cudaFree(d_q);
    cudaFree(d_r0);
    cudaFree(d_r1);
    cudaFree(d_y0);
    cudaFree(d_p0);
    cudaFree(d_p1);
}

void edge_scale_case() {
    // Exercise UE8M0 edge exponents (0x00 subnormal 2^-127, 0xFF NaN -> 0, 0x7F -> 1) and full int8 range [-128, 127].
    const int n_in = 4096, n_out = 64, T = 6;
    Matrix m{46, n_out, n_in, {}, {}};
    const size_t rb = (size_t) n_in / 128 * 132;
    m.bytes.resize(rb * n_out);
    m.v.resize((size_t) n_out * n_in);
    const uint8_t edge_sc[4] = {0x00u, 0xFFu, 0x7Fu, 0x7Bu};
    std::mt19937 rng(314);
    for (int r = 0; r < n_out; ++r) {
        for (int b = 0; b < n_in / 128; ++b) {
            uint8_t* blk = m.bytes.data() + (size_t) r * rb + (size_t) b * 132;
            for (int s = 0; s < 4; ++s) blk[s] = edge_sc[(r + b + s) & 3];
            for (int k = 0; k < 128; ++k) {
                uint8_t c = (uint8_t) ((r * 13 + b * 7 + k) & 0xFFu);
                if ((c & 0x7F) == 0x7F) c = 0x38;
                blk[4 + k] = c;
                m.v[(size_t) r * n_in + 128 * b + k] = e4m3(c) * ue8m0(blk[k / 32]);
            }
        }
    }
    // Sweep synthetic Q8_1 blocks directly so every int8 value [-128, 127] appears.
    const size_t qrow = basalt::kernels::native_q8_1_bytes(n_in, 1);
    std::vector<uint8_t> q(qrow * T, 0);
    std::vector<double> xv((size_t) T * n_in);
    const uint16_t d_one = 0x3C00u;   // fp16 1.0
    for (int c = 0; c < T; ++c) {
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = q.data() + c * qrow + (size_t) b * 36;
            std::memcpy(blk, &d_one, 2);
            for (int k = 0; k < 32; ++k) {
                const int8_t iv = (int8_t) ((c * 53 + b * 32 + k) - 128);
                blk[4 + k] = (uint8_t) iv;
                xv[(size_t) c * n_in + 32 * b + k] = (double) iv;
            }
        }
    }
    uint8_t* d_w = dev(m.bytes);
    uint8_t* d_q = dev(q);
    float *d_y = nullptr, *d_y1 = nullptr;
    ck(cudaMalloc(&d_y, sizeof(float) * (size_t) n_out * T), "malloc edge y");
    ck(cudaMalloc(&d_y1, sizeof(float) * (size_t) n_out), "malloc edge y1");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "edge stream");
    native_mmvq(46, d_w, d_q, d_y, n_in, n_out, T, s);
    const std::vector<float> y = host(d_y, (size_t) n_out * T);
    double worst = 0.0;
    bool same = true;
    for (int c = 0; c < T; ++c) {
        native_mmvq(46, d_w, d_q + c * qrow, d_y1, n_in, n_out, 1, s);
        const std::vector<float> y1 = host(d_y1, n_out);
        if (std::memcmp(y.data() + (size_t) c * n_out, y1.data(), 4 * (size_t) n_out) != 0) same = false;
        for (int r = 0; r < n_out; ++r) {
            double sum = 0.0, mag = 0.0;
            for (int k = 0; k < n_in; ++k) {
                const double p = m.v[(size_t) r * n_in + k] * xv[(size_t) c * n_in + k];
                sum += p;
                mag += std::fabs(p);
            }
            const float got = y[(size_t) c * n_out + r];
            const double err = std::isfinite(got) ? std::fabs((double) got - sum) / std::max(mag, 1e-30) : 1e9;
            worst = std::max(worst, err);
        }
    }
    char what[160];
    std::snprintf(what, sizeof what, "MXFP8 UE8M0 edge scales (0x00/0xFF) + full int8 range (rel %.2e)", worst);
    check(same && worst < std::ldexp(1.0, -20), what);
    cudaFree(d_w);
    cudaFree(d_q);
    cudaFree(d_y);
    cudaFree(d_y1);
    cudaStreamDestroy(s);
}

// Reference device relu2 + q8_1 matching the unfused two-kernel path (same tanhf and q8_1 rounding).
__global__ void ref_relu2_q8_1_kernel(const float* __restrict__ x, uint8_t* __restrict__ q, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float r = 0.0f;
    if (xi > 0.0f) { const float v = fmaxf(cap * tanhf(xi / cap), 0.0f); r = v * v; }
    float am = fabsf(r), sum = r;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float raw_d = am * (1.0f / 127.0f);
    const float d = fabsf(raw_d) > 65504.0f ? copysignf(65504.0f, raw_d) : raw_d;
    const float s = fabsf(sum) > 65504.0f ? copysignf(65504.0f, sum) : sum;
    uint8_t* blk = q + (size_t) (i >> 5) * 36;
    if ((threadIdx.x & 31) == 0) *reinterpret_cast<__half2*>(blk) = __halves2half2(__float2half(d), __float2half(s));
    const float qv = am == 0.0f ? 0.0f : rintf(r / d);
    blk[4 + (threadIdx.x & 31)] = (uint8_t) (int8_t) fminf(fmaxf(qv, -127.0f), 127.0f);
}

void ext_parity_cases() {
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "ext stream");
    auto rand_x = [](int n, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> x(n);
        for (float& v : x) v = nd(rng);
        return x;
    };
    // 1. paired_mmvq + full32 (unpaired & paired) + strided across every paired K width {2048, 4096, 6144, 12288}.
    for (int K : {2048, 4096, 6144, 12288}) {
        const int M = 3072;
        const size_t qrow = (size_t) (K / 32) * 36;
        auto m = make_matrix(46, M, K, 41 + K / 1024);
        auto x = rand_x(K * 32, 42 + K / 1024);
        for (int c = 0; c < 32; ++c)
            for (int i = 0; i < K; ++i)
                if ((i + c) % 3 == 0) x[(size_t) c * K + i] = 0.0f;
        uint8_t* dw = dev(m.bytes), *dw_p = dev(m.bytes);
        uint8_t* dq = nullptr, *scr = nullptr;
        float* dx = dev(x), *dy0 = nullptr, *dy1 = nullptr;
        const size_t scr_b = std::max(m.bytes.size() + 4, (size_t) K * 36);
        ck(cudaMalloc(&dq, qrow * 32), "ext dq");
        ck(cudaMalloc(&scr, scr_b), "ext scr");
        ck(cudaMalloc(&dy0, (size_t) M * 32 * 4), "ext dy0");
        ck(cudaMalloc(&dy1, (size_t) M * 32 * 4), "ext dy1");
        native_quantize_q8_1(dx, dq, K, 32, s);
        bool packed = false;
        check(basalt::kernels::native_mxfp8_pairs(dw_p, K, scr, scr_b, packed) && packed,
              "native_mxfp8_pairs [3072 x K]: pack");
        bool pair_ok = true;
        for (int nc : {1, 4, 8, 16, 32}) {
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, nc, s);
            basalt::kernels::native_mxfp8_paired_mmvq(dw_p, dq, dy1, K, nc, s);
            ck(cudaStreamSynchronize(s), "pair sync");
            const auto a = host(dy0, (size_t) M * nc), b = host(dy1, (size_t) M * nc);
            pair_ok &= std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        }
        check(pair_ok, "native_mxfp8_paired_mmvq [3072 x K]: bitwise exact (1..32)");
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 32, s);
        const auto ref32 = host(dy0, (size_t) M * 32);
        if (K != 12288) {
            bool f32_u = basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s);
            ck(cudaStreamSynchronize(s), "full32 u");
            f32_u &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
            check(f32_u, "native_mxfp8_full32 [3072 x K]: unpaired bitwise exact");
        } else {
            check(!basalt::kernels::native_mxfp8_full32(dw, dq, dy1, K, M, false, scr, scr_b, s),
                  "native_mxfp8_full32 [3072 x 12288]: unpaired cleanly declined");
        }
        bool f32_p = basalt::kernels::native_mxfp8_full32(dw_p, dq, dy1, K, M, true, scr, scr_b, s);
        ck(cudaStreamSynchronize(s), "full32 p");
        f32_p &= std::memcmp(ref32.data(), host(dy1, (size_t) M * 32).data(), (size_t) M * 32 * 4) == 0;
        check(f32_p, "native_mxfp8_full32 [3072 x K]: paired bitwise exact");
        if (K == 4096) {
            auto bad = m.bytes;
            bad[4] = 0x7f;
            uint8_t* dbad = dev(bad);
            bool pbad = true;
            check(basalt::kernels::native_mxfp8_pairs(dbad, K, scr, scr_b, pbad) && !pbad &&
                      host(dbad, bad.size()) == bad,
                  "native_mxfp8_pairs: non-finite E4M3 rejected untouched");
            ck(cudaFree(dbad), "f");
        }
        const int ld = M + 64;
        float* ds = nullptr;
        ck(cudaMalloc(&ds, (size_t) ld * 4 * 4), "strided ds");
        ck(cudaMemset(ds, 0x55, (size_t) ld * 4 * 4), "strided fill");
        basalt::kernels::native_mxfp8_mmvq(dw, dq, dy0, K, M, 4, s);
        basalt::kernels::native_mxfp8_mmvq_strided(dw, dq, ds, K, M, ld, 4, s);
        const auto a = host(dy0, (size_t) M * 4), b = host(ds, (size_t) ld * 4);
        bool sok = true;
        for (int c = 0; c < 4 && sok; ++c)
            sok = std::memcmp(a.data() + (size_t) c * M, b.data() + (size_t) c * ld, M * 4) == 0;
        check(sok, "native_mxfp8_mmvq_strided [3072 x K]: matches contiguous");
        ck(cudaFree(ds), "f"); ck(cudaFree(dy1), "f"); ck(cudaFree(dy0), "f");
        ck(cudaFree(scr), "f"); ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw_p), "f");
        ck(cudaFree(dw), "f");
    }
    // 2. fused relu2_q8_1 bitwise identical to native_mxfp8_mmvq + device relu2_q8_1 across [2048/4096/6144 x 3072].
    for (int M : {2048, 4096, 6144}) {
        const int K = 3072;
        const size_t qrow = (size_t) (K / 32) * 36, orow = (size_t) (M / 32) * 36;
        auto m = make_matrix(46, M, K, 43 + M / 1024);
        auto x = rand_x(K * 16, 44 + M / 1024);
        uint8_t* dw = dev(m.bytes), *dq = nullptr, *qo0 = nullptr, *qo1 = nullptr;
        float* dx = dev(x), *dy = nullptr;
        ck(cudaMalloc(&dq, qrow * 16), "r dq");
        ck(cudaMalloc(&dy, (size_t) M * 16 * 4), "r dy");
        ck(cudaMalloc(&qo0, orow * 16), "r qo0");
        ck(cudaMalloc(&qo1, orow * 16), "r qo1");
        native_quantize_q8_1(dx, dq, K, 16, s);
        bool ok = true;
        for (int nc : {1, 4, 8, 9, 16}) {
            const int64_t n = (int64_t) M * nc;
            basalt::kernels::native_mxfp8_mmvq(dw, dq, dy, K, M, nc, s);
            ref_relu2_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, s>>>(dy, qo0, n, 30.f);
            basalt::kernels::native_mxfp8_mmvq_relu2_q8_1(dw, dq, qo1, K, M, nc, 30.f, s);
            ck(cudaStreamSynchronize(s), "r sync");
            ok &= host(qo0, orow * nc) == host(qo1, orow * nc);
        }
        check(ok, "native_mxfp8_mmvq_relu2_q8_1 [M x 3072]: bitwise exact vs mmvq + relu2_q8_1 (1..16)");
        ck(cudaFree(qo1), "f"); ck(cudaFree(qo0), "f"); ck(cudaFree(dy), "f");
        ck(cudaFree(dq), "f"); ck(cudaFree(dx), "f"); ck(cudaFree(dw), "f");
    }
    ck(cudaStreamDestroy(s), "ext stream destroy");
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mmvq_mx_parity: no GPU\n");
        return 77;
    }
    std::printf("native_mmvq MXFP8 / BF16 / F16 (tensor cores, Q8_1 activations)\n");
    capture_case();
    // DeepSeek-V4.1's projections: q_a [1280 x 5120], kv [512 x 5120], sh_down [5120 x 2304], q_b [32768 x 1280],
    // o_b [5120 x 8192], and multi-wave long-K [6144 x 5120] covering 8/16/32-warp and 8/16-row dispatches.
    edge_scale_case();
    // Mistral 5 Nano's shared up projection. Nine columns also exercise the general two-tile loop.
    native_case(make_matrix(46, 4096, 3072, 16), 9, false, 0xbd55a2ab3fcffc45ULL);
    // The mixer output and the down projections. K=1536 uses 16 warps (frozen hash) when 192 blocks fit in 3*sms;
    // K=4096 and K=6144 switch from 8-row to 16-row tiles past four columns.
    cudaDeviceProp prop{};
    const bool k1536_16w = cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.multiProcessorCount >= 64;
    native_case(make_matrix(46, 3072, 1536, 15), 9, false, k1536_16w ? 0x88ee3991b5bb9a72ULL : 0ULL);
    native_case(make_matrix(46, 3072, 4096, 17), 9, false, 0x28cd5b5d19cbc9c3ULL);
    native_case(make_matrix(46, 3072, 6144, 22), 9, false);
    native_case(make_matrix(46, 3072, 12288, 20), 9, false, 0x4e87363ef64baf9dULL);
    ext_parity_cases();
    native_case(make_matrix(46, 1280, 5120, 1), 40, bench);
    native_case(make_matrix(46, 512, 5120, 2), 17, bench);
    native_case(make_matrix(46, 5120, 2304, 11), 17, bench);     // 16-warp single-wave path with non-multiple-of-16 nb tail
    native_case(make_matrix(46, 6144, 5120, 12), 17, false);     // 16-warp multi-wave long-K path (nb >= 160)
    native_case(make_matrix(46, 4096, 1280, 3), 17, bench);
    native_case(make_matrix(46, 512, 1024, 3), 64, false);        // the packed path across partial column tiles up to 64
    native_case(make_matrix(46, 3072, 4096, 5), 64, false);       // the widths and depths of the model's dense products, up to 64 columns
    native_case(make_matrix(46, 3072, 1536, 6), 64, false);
    native_case(make_matrix(46, 4608, 3072, 7), 64, false);
    native_case(make_matrix(46, 18432, 3072, 8), 64, false);
    native_case(make_matrix(46, 256, 4224, 8), 17, false);       // 32-warp / 8-row path with non-multiple-of-32 block tail
    native_case(make_matrix(46, 256, 512, 20), 33, false);       // single-chunk n_in = 512 (< 3-stage prologue) across ct=1,2,4
    native_case(make_matrix(30, 1024, 5120, 4), 33, bench);
    native_case(make_matrix(30, 128, 160, 9), 17, false);        // short-K BF16 (nb < 128)
    native_case(make_matrix(30, 256, 4192, 10), 17, false);      // 32-warp BF16 with non-multiple-of-32 block tail
    native_case(make_matrix(1, 1024, 5120, 24), 33, bench);      // 32-warp F16 (nb >= 128)
    native_case(make_matrix(1, 128, 160, 25), 17, false);        // short-K F16 (nb < 128)
    native_case(make_matrix(1, 256, 4192, 26), 17, false);       // 32-warp F16 with non-multiple-of-32 block tail
    native_case(make_matrix(1, 8192, 2048, 27), 17, bench);      // Qwen4 GDN qkv / QSA q shape
    native_case(make_matrix(1, 2048, 4096, 28), 17, bench);      // Qwen4 GDN out / QSA output shape
    pair_case(2304, 5120, 40, bench);                             // shared-expert gate + up (16-warp CT<=2, 8-warp CT=4)
    pair_case(512, 256, 33, false);                               // 8-warp pair path across CT=1,2,4
    grouped_case(3, 64, 256, 40, false);
    grouped_case(8, 1024, 4096, 33, bench);
    if (bench) {
        native_case(make_matrix(46, 32768, 1280, 5), 1, true);
        native_case(make_matrix(46, 5120, 8192, 6), 1, true);
        native_case(make_matrix(46, 25600, 6144, 13), 1, true);  // multi-wave long-K (engram_kv shape)
        native_case(make_matrix(30, 129280, 5120, 7), 1, true);   // the output head
        // Mistral 5 Nano's decode projections: gdp_in, gdp_out, shared up, shared down, sdsa qkv, dense up
        native_case(make_matrix(46, 18432, 3072, 14), 1, true);
        native_case(make_matrix(46, 3072, 1536, 15), 1, true);
        native_case(make_matrix(46, 4096, 3072, 16), 1, true);
        native_case(make_matrix(46, 3072, 2048, 21), 1, true);
        native_case(make_matrix(46, 3072, 4096, 17), 1, true);
        native_case(make_matrix(46, 3072, 6144, 22), 1, true);
        native_case(make_matrix(46, 4608, 3072, 18), 1, true);
        native_case(make_matrix(46, 12288, 3072, 19), 1, true);
    }
    std::printf("prefill::mmq MXFP8 (FP8 block-scaled tensor cores, MXFP8 activations)\n");
    mmq_case(1280, 5120, 300, false);
    mmq_case(512, 2304, 77, false);
    if (bench) {
        mmq_case(1280, 5120, 4096, true);
        mmq_case(5120, 8192, 4096, true);
        mmq_case(32768, 1280, 4096, true);
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
