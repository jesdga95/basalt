// tests/kernels/dense_mul1_parity.cpp - the dense EXL3 (mul1) projections shared by hy4flash and deepseek41
// (exl3_kernels.hpp): dense_mul1_gemm (window / small calls) and dense_mul1_to_q8 + prefill::q8::gemm (prompt calls),
// with the dense blob layout trellis output-major (tile (kt, nt) at nt * (K/16) + kt, 8 k2 uint16 a tile), suh fp16
// [K], svh fp16 [rows_p], rows_p = round_up(n_out, 128).
//
//     dense_mul1_parity [--bench]
//
// The reference is the format's decoder in double: exl3_dequant_inner re-reads the output-major trellis (the dense
// layout is the expert matrices' layout), the normalized 128-point Hadamard transforms and the fp16 vectors.  Per case
// (deepseek41's dense geometries, k2 12 and 16, a 64-row tail):
//   (a) dense_mul1_gemm against the reference (scratch sized for 64 rows, exercising the min(R, kDenseMul1Rows) check)
//   (b) dense_mul1_to_q8 + prefill::q8::quantize + prefill::q8::gemm against the reference
//   (c) one strided call (ld_x = 2K, ld_y = 2 n_out): y rows [0, n_out) bitwise equal the packed run, guards untouched
// NMSE = sum (a - b)^2 / sum b^2, cos = a.b / (|a||b|).
// --bench prints microbench lines for the decode geometries (k2 12 and 16, R = 4): dense_mul1_gemm and
// dense_mul1_to_q8 + prefill::q8::gemm each as microseconds per call with the achieved GB/s or TFLOP/s.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
namespace q8 = basalt::prefill::q8;
using exl3_reference::get_f16;
using exl3_reference::hadamard_d;
using exl3_reference::put_f16;

#define CK(x) do { if ((x) != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

namespace {

constexpr int kR = 4;
constexpr int kScratchRows = 64;   // the shared deepseek41 scratch is sized for 64 rows; R = 4 must fit in it
// Pass limits set from the measured figures (run log m1-parity.log, R = 4): dense_mul1_gemm NMSE 6.3e-14 .. 7.0e-14,
// cos 1.0000000; dense_mul1_to_q8 + q8::gemm NMSE 7.4e-5 .. 4.6e-4, cos >= 0.99977.  Limits sit ~5x above the measured
// worst case, never tighter than measured.
constexpr double kGemmNmse = 5e-13, kGemmCos = 0.99999;
constexpr double kQ8Nmse = 2.5e-3, kQ8Cos = 0.998;

struct Acc {
    double se = 0, sd = 0, dot = 0, sa = 0;
    void add(double a, double b) { se += (a - b) * (a - b); sd += b * b; dot += a * b; sa += a * a; }
    double nmse() const { return sd > 0 ? se / sd : (se > 0 ? 1e9 : 0.0); }
    double cos() const { return sa > 0 && sd > 0 ? dot / std::sqrt(sa * sd) : 0.0; }
};

int g_fail = 0;
void report(const std::string& what, const Acc& a, double nmse_max, double cos_min) {
    const bool pass = a.nmse() < nmse_max && a.cos() > cos_min;
    if (!pass) ++g_fail;
    std::printf("  %-30s NMSE=%.6g cos=%.7f (limit NMSE<%.4g cos>%.6f) %s\n", what.c_str(), a.nmse(), a.cos(),
                nmse_max, cos_min, pass ? "PASS" : "FAIL");
}

struct Arenas {
    std::vector<void*> v;
    ~Arenas() { for (void* p : v) cudaFree(p); }
    void* take(size_t bytes) {
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        v.push_back(p);
        return p;
    }
};

// a dense EXL3 blob: output-major random tiles, then suh fp16 [K] (small), svh fp16 [rows_p] (near 1)
std::vector<uint8_t> make_blob(int K, int rows_p, int k2, std::mt19937& rng) {
    const size_t tb = (size_t) K * (size_t) rows_p * (size_t) k2 / 16;
    std::vector<uint8_t> b(tb + 2 * ((size_t) K + (size_t) rows_p));
    for (size_t i = 0; i < tb; ++i) b[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    uint8_t* v = b.data() + tb;
    for (int i = 0; i < K; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * su(rng));
    for (int i = 0; i < rows_p; ++i, v += 2) put_f16(v, ((rng() & 1) ? -1.f : 1.f) * sv(rng));
    return b;
}

// y[r][j] = (H_out (inner (H_in (suh * x_r))) * svh)[j], in double; inner [rows_p][K] from exl3_dequant_inner
std::vector<double> reference(const std::vector<uint8_t>& blob, int K, int n_out, int rows_p, int k2,
                              const std::vector<float>& x) {
    const size_t tb = (size_t) K * (size_t) rows_p * (size_t) k2 / 16;
    std::vector<float> inner((size_t) rows_p * (size_t) K);
    cpu::exl3_dequant_inner(cpu::kExl3TypeBase + k2, blob.data(), K, rows_p, inner.data());
    const uint8_t* suh = blob.data() + tb;
    const uint8_t* svh = suh + 2 * K;
    std::vector<double> y((size_t) kR * (size_t) n_out), xr((size_t) K), o((size_t) rows_p);
    for (int r = 0; r < kR; ++r) {
        for (int i = 0; i < K; ++i) xr[(size_t) i] = (double) x[(size_t) r * K + i] * get_f16(suh, i);
        hadamard_d(xr.data(), K);
        for (int ro = 0; ro < rows_p; ++ro) {
            const float* w = inner.data() + (size_t) ro * K;
            double s = 0;
            for (int i = 0; i < K; ++i) s += (double) w[i] * xr[(size_t) i];
            o[(size_t) ro] = s;
        }
        hadamard_d(o.data(), rows_p);
        for (int j = 0; j < n_out; ++j) y[(size_t) r * n_out + j] = o[(size_t) j] * get_f16(svh, j);
    }
    return y;
}

Acc compare(const std::vector<float>& got, const std::vector<double>& ref, int ld) {
    Acc a;
    for (int r = 0; r < kR; ++r)
        for (int j = 0; j < ld; ++j) a.add((double) got[(size_t) r * ld + j], ref[(size_t) r * ld + j]);
    return a;
}

float guard_bits_to_float(uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return f; }
uint32_t float_to_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

struct Case {
    int K, n_out, k2, rows_p;
    bool strided = false;
};

void run_case(const Case& c) {
    const int K = c.K, n_out = c.n_out, k2 = c.k2, rows_p = c.rows_p;
    const std::string tag = "K=" + std::to_string(K) + " n_out=" + std::to_string(n_out) +
                            " rows_p=" + std::to_string(rows_p) + " k2=" + std::to_string(k2);
    std::printf("[%s]\n", tag.c_str());
    if (rows_p != (int) k::dense_exl3_rows_padded(n_out)) { std::printf("  bad rows_p\n"); ++g_fail; return; }
    std::mt19937 rng(1234 + (unsigned) K + (unsigned) n_out + (unsigned) k2);
    const std::vector<uint8_t> blob = make_blob(K, rows_p, k2, rng);
    if (blob.size() != k::dense_exl3_blob_bytes(K, rows_p, k2)) { std::printf("  blob size\n"); ++g_fail; return; }
    std::vector<float> x((size_t) kR * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    for (int r = 0; r < kR; ++r) x[(size_t) r * K + 700] = 60.f + (float) r;   // a dominant component
    const std::vector<double> ref = reference(blob, K, n_out, rows_p, k2, x);

    Arenas ar;
    const size_t blob_bytes = blob.size();
    void* blob_d = ar.take(blob_bytes);
    CK(cudaMemcpy(blob_d, blob.data(), blob_bytes, cudaMemcpyHostToDevice));
    float* x_d = (float*) ar.take((size_t) kR * K * sizeof(float));
    CK(cudaMemcpy(x_d, x.data(), (size_t) kR * K * sizeof(float), cudaMemcpyHostToDevice));

    // (a) dense_mul1_gemm with the 64-row scratch (min(R, kDenseMul1Rows) check) and packed strides
    const size_t sc_bytes = k::dense_mul1_scratch_bytes(kScratchRows, K, n_out);
    void* sc_d = ar.take(sc_bytes);
    float* y_d = (float*) ar.take((size_t) kR * n_out * sizeof(float));
    CK(cudaMemset(y_d, 0, (size_t) kR * n_out * sizeof(float)));
    k::dense_mul1_gemm(blob_d, x_d, y_d, K, n_out, kR, k2, sc_d, sc_bytes, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> y((size_t) kR * n_out);
    CK(cudaMemcpy(y.data(), y_d, (size_t) kR * n_out * sizeof(float), cudaMemcpyDeviceToHost));
    report(tag + " dense_mul1_gemm", compare(y, ref, n_out), kGemmNmse, kGemmCos);

    // (b) prompt path: dense_mul1_to_q8 then prefill::q8::quantize + gemm
    const size_t q8_bytes = k::dense_q8_scratch_bytes(n_out, K);
    void* q8_d = ar.take(q8_bytes);
    const int8_t* codes = (const int8_t*) q8_d;
    const uint16_t* scales = (const uint16_t*) ((const char*) q8_d + k::dense_q8_scales_offset(n_out, K));
    const size_t act_bytes = q8::act_bytes(kR, K);
    void* act_d = ar.take(act_bytes);
    float* dst_d = (float*) ar.take((size_t) kR * n_out * sizeof(float));
    k::dense_mul1_to_q8(blob_d, q8_d, q8_bytes, K, n_out, k2, nullptr);
    q8::quantize(x_d, kR, K, K, act_d, nullptr);
    q8::gemm(codes, scales, n_out, K, act_d, kR, dst_d, n_out, q8::Epilogue::Store, nullptr);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<float> yq((size_t) kR * n_out);
    CK(cudaMemcpy(yq.data(), dst_d, (size_t) kR * n_out * sizeof(float), cudaMemcpyDeviceToHost));
    report(tag + " dense_mul1_to_q8+q8gemm", compare(yq, ref, n_out), kQ8Nmse, kQ8Cos);

    // validation: too-small scratch for R rows, and strides below the matrix widths, throw invalid_argument
    {
        const size_t two = k::dense_mul1_scratch_bytes(2, K, n_out);
        void* small_d = ar.take(two);
        bool thrown = false;
        try { k::dense_mul1_gemm(blob_d, x_d, y_d, K, n_out, kR, k2, small_d, two, nullptr); }
        catch (const std::invalid_argument&) { thrown = true; }
        bool ld_x_thrown = false, ld_y_thrown = false;
        try { k::dense_mul1_gemm(blob_d, x_d, y_d, K, n_out, kR, k2, sc_d, sc_bytes, nullptr, K - 1, 0); }
        catch (const std::invalid_argument&) { ld_x_thrown = true; }
        try { k::dense_mul1_gemm(blob_d, x_d, y_d, K, n_out, kR, k2, sc_d, sc_bytes, nullptr, 0, n_out - 1); }
        catch (const std::invalid_argument&) { ld_y_thrown = true; }
        const bool ok_all = thrown && ld_x_thrown && ld_y_thrown;
        if (!ok_all) ++g_fail;
        std::printf("  %-30s scratch=%d ld_x=%d ld_y=%d %s\n", (tag + " validation").c_str(), (int) thrown,
                    (int) ld_x_thrown, (int) ld_y_thrown, ok_all ? "PASS" : "FAIL");
    }

    // (c) strided call: x [R][2K] with sentinel guard tail, y [R][2*n_out] all sentinel
    if (c.strided) {
        const int lx = 2 * K, ly = 2 * n_out;
        const uint32_t gx = 0x5a5a5a5au, gy = 0xa5a5a5a5u;
        std::vector<float> xs((size_t) kR * lx);
        for (int r = 0; r < kR; ++r) {
            for (int i = 0; i < K; ++i) xs[(size_t) r * lx + i] = x[(size_t) r * K + i];
            for (int i = K; i < lx; ++i) xs[(size_t) r * lx + i] = guard_bits_to_float(gx);
        }
        std::vector<float> ys((size_t) kR * ly, guard_bits_to_float(gy));
        float* xs_d = (float*) ar.take((size_t) kR * lx * sizeof(float));
        float* ys_d = (float*) ar.take((size_t) kR * ly * sizeof(float));
        CK(cudaMemcpy(xs_d, xs.data(), (size_t) kR * lx * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ys_d, ys.data(), (size_t) kR * ly * sizeof(float), cudaMemcpyHostToDevice));
        k::dense_mul1_gemm(blob_d, xs_d, ys_d, K, n_out, kR, k2, sc_d, sc_bytes, nullptr, lx, ly);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(ys.data(), ys_d, (size_t) kR * ly * sizeof(float), cudaMemcpyDeviceToHost));
        bool rows_ok = true, guard_ok = true;
        for (int r = 0; r < kR; ++r) {
            for (int j = 0; j < n_out; ++j) {
                if (float_to_bits(ys[(size_t) r * ly + j]) != float_to_bits(y[(size_t) r * n_out + j]))
                    rows_ok = false;
            }
            for (int j = n_out; j < ly; ++j)
                if (float_to_bits(ys[(size_t) r * ly + j]) != gy) guard_ok = false;
        }
        const bool pass = rows_ok && guard_ok;
        if (!pass) ++g_fail;
        std::printf("  %-30s rows_bitwise=%d guard_untouched=%d %s\n", (tag + " strided ld_x=2K ld_y=2n_out").c_str(),
                    (int) rows_ok, (int) guard_ok, pass ? "PASS" : "FAIL");
    }
}

// Mean microseconds per call of fn: fixed warm-up, then a fixed iteration count, cudaEvent timing.
double bench_us(const std::function<void()>& fn, int warm = 20, int iters = 200) {
    for (int i = 0; i < warm; ++i) fn();
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0 * (double) ms / iters;
}

// Microbench line: us/call, GB/s over the bytes moved and TFLOP/s over the multiply-add operations (ops = 0 prints
// the GB/s only).
void bench_line(const char* name, double us, double bytes, double ops) {
    const double gbs = bytes / (us * 1e-6) / 1e9;
    if (ops > 0) {
        std::printf("bench %-36s %8.2f us/call  %7.1f GB/s (%.2f MB moved)  %6.1f TFLOP/s\n", name, us, gbs,
                    bytes / 1e6, ops / (us * 1e-6) / 1e12);
    } else {
        std::printf("bench %-36s %8.2f us/call  %7.1f GB/s (%.2f MB moved)\n", name, us, gbs, bytes / 1e6);
    }
}

// --bench: the decode geometries (k2 12 and 16) at the parity fixture's R = kR.
void run_bench() {
    const Case cases[] = {
        {5120, 1280, 12, 1280},
        {5120, 2304, 16, 2304},
    };
    for (const Case& c : cases) {
        const int K = c.K, n_out = c.n_out, k2 = c.k2;
        const std::string tag = "K=" + std::to_string(K) + " n_out=" + std::to_string(n_out) + " k2=" +
                                std::to_string(k2) + " R=" + std::to_string(kR);
        std::mt19937 rng(4321 + (unsigned) K + (unsigned) n_out + (unsigned) k2);
        const std::vector<uint8_t> blob = make_blob(K, c.rows_p, k2, rng);
        std::vector<float> x((size_t) kR * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
        Arenas ar;
        void* blob_d = ar.take(blob.size());
        CK(cudaMemcpy(blob_d, blob.data(), blob.size(), cudaMemcpyHostToDevice));
        float* x_d = (float*) ar.take((size_t) kR * K * sizeof(float));
        CK(cudaMemcpy(x_d, x.data(), (size_t) kR * K * sizeof(float), cudaMemcpyHostToDevice));

        const size_t sc_bytes = k::dense_mul1_scratch_bytes(kScratchRows, K, n_out);
        void* sc_d = ar.take(sc_bytes);
        float* y_d = (float*) ar.take((size_t) kR * n_out * sizeof(float));
        const double us_g = bench_us([&] { k::dense_mul1_gemm(blob_d, x_d, y_d, K, n_out, kR, k2, sc_d, sc_bytes, nullptr); });
        bench_line((tag + " dense_mul1_gemm").c_str(), us_g, (double) blob.size(), 2.0 * K * n_out * kR);

        const size_t q8_bytes = k::dense_q8_scratch_bytes(n_out, K);
        void* q8_d = ar.take(q8_bytes);
        const int8_t* codes = (const int8_t*) q8_d;
        const uint16_t* scales = (const uint16_t*) ((const char*) q8_d + k::dense_q8_scales_offset(n_out, K));
        void* act_d = ar.take(q8::act_bytes(kR, K));
        float* dst_d = (float*) ar.take((size_t) kR * n_out * sizeof(float));
        const double us_dq =
            bench_us([&] { k::dense_mul1_to_q8(blob_d, q8_d, q8_bytes, K, n_out, k2, nullptr); });
        bench_line((tag + " dense_mul1_to_q8").c_str(), us_dq, (double) blob.size() + (double) q8_bytes, 0.0);
        q8::quantize(x_d, kR, K, K, act_d, nullptr);
        const double us_q8 =
            bench_us([&] { q8::gemm(codes, scales, n_out, K, act_d, kR, dst_d, n_out, q8::Epilogue::Store, nullptr); });
        const double q8_w_bytes = (double) n_out * K + (double) (K / 32) * n_out * 2;
        bench_line((tag + " q8::gemm").c_str(), us_q8, q8_w_bytes, 2.0 * kR * K * n_out);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) { std::printf("no CUDA device\n"); return 77; }
    const Case cases[] = {
        {5120, 1280, 12, 1280},
        {1280, 1024, 12, 1024},
        {4096, 1024, 12, 1024, true},
        {1280, 4096, 12, 4096},
        {5120, 2304, 16, 2304},
        {2304, 5120, 16, 5120},
        {5120, 576, 12, 640},
    };
    for (const Case& c : cases) run_case(c);
    std::printf("%s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) run_bench();
    return g_fail ? 1 : 0;
}
