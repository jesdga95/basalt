// tests/models/museglimmer/stq_dense_parity.cu - GPU parity and microbenchmark for Muse Glimmer's dense STQ-Trellis
// (PAIR1) decode kernels:
//   - all 21 even rates n = 24..64 against double-precision CPU reference and SIMD CPU reference
//   - all 5 Muse Glimmer geometries (8704x6656, 6656x4096, 19968x6656, 6656x19968, 4096x6656) at n = 40, 48, 56, 64
//   - bitwise row identity across T = 1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64 and neighbor row perturbations
//   - SwiGLU epilogue (BF16 + FP32) and full fused MLP (gate+up+SwiGLU+down) parity and T-invariance
//   - mixed-rate fused MLP (the -v2 packs' gate/up/down rates): dual vs fallback gate+up launches, FP64 parity, T-invariance
//   - W18 (18-bit codeword window, rates 44..64): decode parity, T-invariance, and a same-rate W16/W18 dual fused MLP
//   - CUDA graph capture and replay bitwise identity
//   - optional --bench microbenchmark comparing STQ decode GB/s and us/call against NVFP4 wgemm
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace mg = basalt::models::museglimmer;
namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace wg = basalt::kernels::wgemm;
namespace nvfp4p = basalt::kernels::nvfp4p;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

void need_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct HostStqMat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh, svh;
    int64_t rows = 0, K = 0;
    int rate_n = 0;
    int window = 16;
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void fill_random(int64_t r, int64_t k, int n, uint32_t seed, int win = 16) {
        rows = r;
        K = k;
        rate_n = n;
        window = win;
        std::mt19937 rng(seed);
        const size_t tbytes = (size_t) rows * (size_t) K * (size_t) rate_n / 128u;
        trellis.resize(tbytes);
        for (size_t i = 0; i < tbytes; i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
        }
        std::uniform_real_distribution<float> sd(0.25f, 1.5f);
        suh.resize((size_t) K);
        svh.resize((size_t) rows);
        for (int64_t i = 0; i < K; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            suh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
        for (int64_t i = 0; i < rows; ++i) {
            const float v = (rng() & 1 ? 1.f : -1.f) * sd(rng);
            svh[(size_t) i] = basalt::kernels::f16_from_f32(v);
        }
    }

    void upload() {
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc trellis");
        need_cuda(cudaMalloc(&d_suh, suh.size() * 2), "malloc suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy trellis");
        need_cuda(cudaMemcpy(d_suh, suh.data(), suh.size() * 2, cudaMemcpyHostToDevice), "copy suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy svh");
    }

    sk::StqDenseMat dev() const { return {d_trellis, d_suh, d_svh, rows, K, rate_n, window}; }

    ~HostStqMat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

// Dense EXL3 (mul1 codebook) matrix: pair-major trellis [rows/32][K/16][2][4 k2] u32, n_parts suh[K] fp16, svh[rows].
struct HostMul1Mat {
    std::vector<uint8_t> trellis;
    std::vector<uint16_t> suh_all, svh;
    int64_t rows = 0, K = 0;
    int k2 = 12, n_parts = 1;
    int part_end[4] = {};
    uint8_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;

    void fill_random(int64_t r, int64_t k, int k2_, uint32_t seed, const std::vector<int>& part_rows = {}) {
        rows = r;
        K = k;
        k2 = k2_;
        n_parts = part_rows.empty() ? 1 : (int) part_rows.size();
        std::mt19937 rng(seed);
        const size_t tbytes = (size_t) rows * (size_t) K * (size_t) k2 / 16u;
        trellis.resize(tbytes);
        for (size_t i = 0; i < tbytes; i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, std::min<size_t>(4, tbytes - i));
        }
        std::uniform_real_distribution<float> sd(0.25f, 1.5f);
        suh_all.resize((size_t) n_parts * (size_t) K);
        svh.resize((size_t) rows);
        for (uint16_t& v : suh_all) v = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (uint16_t& v : svh) v = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        int acc = 0;
        for (int i = 0; i < 4; ++i) {
            if (i < n_parts) {
                acc += part_rows.empty() ? (int) rows : part_rows[(size_t) i];
                part_end[i] = acc;
            } else {
                part_end[i] = 0;
            }
        }
    }

    void upload() {
        need_cuda(cudaMalloc(&d_trellis, trellis.size()), "malloc mul1 trellis");
        need_cuda(cudaMalloc(&d_suh, suh_all.size() * 2), "malloc mul1 suh");
        need_cuda(cudaMalloc(&d_svh, svh.size() * 2), "malloc mul1 svh");
        need_cuda(cudaMemcpy(d_trellis, trellis.data(), trellis.size(), cudaMemcpyHostToDevice), "copy mul1 trellis");
        need_cuda(cudaMemcpy(d_suh, suh_all.data(), suh_all.size() * 2, cudaMemcpyHostToDevice), "copy mul1 suh");
        need_cuda(cudaMemcpy(d_svh, svh.data(), svh.size() * 2, cudaMemcpyHostToDevice), "copy mul1 svh");
    }

    sk::StqDenseMat dev() const {
        sk::StqDenseMat m;
        m.trellis = d_trellis;
        m.suh = d_suh;
        m.svh = d_svh;
        m.rows = rows;
        m.K = K;
        m.rate_n = 0;
        m.window = 16;
        m.k2 = k2;
        m.n_parts = n_parts;
        for (int i = 0; i < n_parts && i < 4; ++i) m.suh_parts[i] = d_suh + (size_t) i * (size_t) K;
        for (int i = 0; i < 4; ++i) m.part_end[i] = part_end[i];
        return m;
    }

    ~HostMul1Mat() {
        if (d_trellis) cudaFree(d_trellis);
        if (d_suh) cudaFree(d_suh);
        if (d_svh) cudaFree(d_svh);
    }
};

// CPU f64 reference for a dense EXL3 matrix with n_parts suh parts: each part's rows are a contiguous band-pair slice of
// the pair-major trellis (parts start at multiples of 128 rows).
void mul1_ref_f64(const HostMul1Mat& m, const float* x, int ld_x, int nt, float* y, int ld_y) {
    const int n = 8 * m.k2;
    const int kt_n = (int) (m.K / 16);
    for (int part = 0; part < m.n_parts; ++part) {
        const int r0 = part ? m.part_end[part - 1] : 0, r1 = m.part_end[part];
        const int pr = r1 - r0;
        const size_t off = (size_t) (r0 / 32) * (size_t) kt_n * (size_t) n * 4u;
        const size_t bytes = (size_t) (pr / 32) * (size_t) kt_n * (size_t) n * 4u;
        std::vector<uint8_t> slice(m.trellis.begin() + (ptrdiff_t) off, m.trellis.begin() + (ptrdiff_t) (off + bytes));
        for (int t = 0; t < nt; ++t)
            cpu::stq_dense_ref_f64(cpu::kDenseExl3TypeBase + m.k2, slice.data(),
                                   m.suh_all.data() + (size_t) part * (size_t) m.K, m.svh.data() + r0, (int) m.K, pr,
                                   x + (size_t) t * (size_t) ld_x, ld_x, 1,
                                   y + (size_t) t * (size_t) ld_y + r0, (int) ld_y);
    }
}

struct ErrorStats {
    double agg_rel = 0.0;
    double max_abs = 0.0;
    double max_rel = 0.0;
};

ErrorStats compare_vecs(const float* got, const float* ref, size_t n) {
    double sum_e2 = 0.0, sum_r2 = 0.0;
    double max_abs = 0.0, max_rel = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = got[i], r = ref[i];
        const double d = std::fabs(g - r);
        sum_e2 += d * d;
        sum_r2 += r * r;
        max_abs = std::max(max_abs, d);
        if (std::fabs(r) > 1e-2) max_rel = std::max(max_rel, d / std::fabs(r));
    }
    return {sum_r2 > 0.0 ? std::sqrt(sum_e2 / sum_r2) : 0.0, max_abs, max_rel};
}

std::vector<float> make_inputs(int T, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

std::vector<uint16_t> to_bf16(const std::vector<float>& x, std::vector<float>& rounded) {
    std::vector<uint16_t> out(x.size());
    rounded.resize(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const __nv_bfloat16 b = __float2bfloat16_rn(x[i]);
        out[i] = __bfloat16_as_ushort(b);
        rounded[i] = __bfloat162float(b);
    }
    return out;
}

void test_all_rates(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int rows = 256, K = 256, T = 4;
    const int type_base = cpu::kStqPairTypeBase;
    const std::vector<float> x = make_inputs(T, K, 101);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
    std::vector<float> y_gpu((size_t) T * rows), y_f64((size_t) T * rows), y_cpu((size_t) T * rows);
    double worst_f64 = 0.0, worst_cpu = 0.0;
    for (int n = 24; n <= 64; n += 2) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (200 + n));
        m.upload();
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync");
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy y");
        const int tid = type_base + (n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, T,
                                y_cpu.data(), rows);
        const ErrorStats e64 = compare_vecs(y_gpu.data(), y_f64.data(), y_gpu.size());
        const ErrorStats ec = compare_vecs(y_gpu.data(), y_cpu.data(), y_gpu.size());
        worst_f64 = std::max(worst_f64, e64.agg_rel);
        worst_cpu = std::max(worst_cpu, ec.agg_rel);
        if (e64.agg_rel >= 1.0e-3 || ec.agg_rel >= 1.2e-3) {
            std::printf("  rate n=%d: agg_rel vs f64=%.3e, vs cpu=%.3e (max_abs=%.3e)\n", n, e64.agg_rel, ec.agg_rel, e64.max_abs);
        }
    }
    check(worst_f64 < 1.0e-3 && worst_cpu < 1.2e-3,
          "all 21 PAIR1 rates (24..64) match CPU f64 (worst=" + std::to_string(worst_f64) + ") and CPU SIMD (worst=" +
              std::to_string(worst_cpu) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

void test_geometries_and_t_identity(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    struct Geo {
        const char* name;
        int64_t rows, K;
        int rate_n;
    };
    const Geo geos[] = {
        {"attn_qgkv 8704x6656 n=56", 8704, 6656, 56},
        {"attn_o    6656x4096 n=48", 6656, 4096, 48},
        {"ffn_gate  19968x6656 n=40", 19968, 6656, 40},
        {"ffn_down  6656x19968 n=48", 6656, 19968, 48},
        {"q_only    4096x6656 n=64", 4096, 6656, 64},
    };
    const int Ts[] = {1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64};

    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (1000 + gi * 17));
        m.upload();

        const std::vector<float> x64 = make_inputs(64, g.K, (uint32_t) (2000 + gi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_y = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_y, (size_t) 64 * (size_t) g.rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // Reference on T = 2 rows against CPU f64 + CPU SIMD (covering K = 19968 too!).
        std::vector<float> y_t2((size_t) 2 * (size_t) g.rows);
        std::vector<float> y_f64((size_t) 2 * (size_t) g.rows), y_cpu((size_t) 2 * (size_t) g.rows);
        sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, 2, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync t2");
        need_cuda(cudaMemcpy(y_t2.data(), d_y, y_t2.size() * 4, cudaMemcpyDeviceToHost), "copy t2");
        const int tid = cpu::kStqPairTypeBase + (g.rate_n - 24) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows, x64_bf.data(),
                               (int) g.K, 2, y_f64.data(), (int) g.rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K, (int) g.rows,
                                x64_bf.data(), (int) g.K, 2, y_cpu.data(), (int) g.rows);
        const ErrorStats e64 = compare_vecs(y_t2.data(), y_f64.data(), y_t2.size());
        const ErrorStats ec = compare_vecs(y_t2.data(), y_cpu.data(), y_t2.size());
        check(e64.agg_rel < 1.0e-3 && ec.agg_rel < 1.2e-3,
              std::string(g.name) + ": vs f64 agg_rel=" + std::to_string(e64.agg_rel) +
                  " max_abs=" + std::to_string(e64.max_abs) + " max_rel=" + std::to_string(e64.max_rel) +
                  " vs cpu agg_rel=" + std::to_string(ec.agg_rel) + " max_abs=" + std::to_string(ec.max_abs) +
                  " max_rel=" + std::to_string(ec.max_rel));

        // Reference solo row for EVERY position 0..63 via T = 1.
        std::vector<float> solo_all((size_t) 64 * (size_t) g.rows);
        for (int t = 0; t < 64; ++t) {
            sk::stq_dense_gemm(m.dev(), d_x16 + (size_t) t * (size_t) g.K, true, d_y, g.rows, 1, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync solo");
            need_cuda(cudaMemcpy(solo_all.data() + (size_t) t * (size_t) g.rows, d_y, (size_t) g.rows * 4,
                                 cudaMemcpyDeviceToHost),
                      "copy solo");
        }

        bool all_bits_match = true;
        int first_bad_T = 0;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * (size_t) g.rows);
            sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, g.rows, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync T");
            need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "copy T");
            if (std::memcmp(yT.data(), solo_all.data(), yT.size() * 4) != 0) {
                all_bits_match = false;
                if (!first_bad_T) first_bad_T = T;
            }
        }
        check(all_bits_match, std::string(g.name) + ": bitwise row identity across T=1..64" +
                                  (first_bad_T ? " (first diff at T=" + std::to_string(first_bad_T) + ")" : ""));

        cudaFree(d_x16);
        cudaFree(d_y);
    }
}

void test_swiglu_mlp_and_graph(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 3001);
    mup.fill_random(F, E, 48, 3002);
    mdown.fill_random(E, F, 40, 3003);
    mgate.upload();
    mup.upload();
    mdown.upload();

    const std::vector<float> x64 = make_inputs(64, E, 3100);
    std::vector<float> x64_bf;
    const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

    uint16_t *d_x16 = nullptr, *d_act_h = nullptr;
    float *d_yf = nullptr, *d_ym = nullptr;
    need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
    need_cuda(cudaMalloc(&d_act_h, (size_t) 64 * F * 2), "malloc act_h");
    need_cuda(cudaMalloc(&d_yf, (size_t) 64 * F * 4), "malloc yf");
    need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
    need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

    // SwiGLU parity (T = 4) vs FP64 reference.
    sk::stq_dense_swiglu(mgate.dev(), mup.dev(), d_x16, true, d_act_h, d_yf, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync swiglu");
    std::vector<float> h_gpu(4 * F), g_ref(4 * F), u_ref(4 * F), h_ref(4 * F);
    std::vector<uint16_t> h_bf16(4 * F);
    need_cuda(cudaMemcpy(h_gpu.data(), d_yf, h_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy h_gpu");
    need_cuda(cudaMemcpy(h_bf16.data(), d_act_h, h_bf16.size() * 2, cudaMemcpyDeviceToHost), "copy h_bf16");
    const int tid48 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tid40 = cpu::kStqPairTypeBase + (40 - 24) / 2;
    cpu::stq_dense_ref_f64(tid48, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4, g_ref.data(), F);
    cpu::stq_dense_ref_f64(tid48, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4, u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i) h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    const ErrorStats es = compare_vecs(h_gpu.data(), h_ref.data(), h_ref.size());
    bool bf_ok = true;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        if (h_bf16[i] != __bfloat16_as_ushort(__float2bfloat16_rn(h_gpu[i]))) { bf_ok = false; break; }
    }
    check(es.agg_rel < 1.0e-3 && bf_ok, "stq_dense_swiglu parity vs f64 (agg_rel=" + std::to_string(es.agg_rel) + ") & exact BF16 pack");

    // Full fused MLP parity + T-invariance across T = 1, 4, 16, 64.
    std::vector<float> mlp_ref(4 * E);
    cpu::stq_dense_ref_f64(tid40, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4, mlp_ref.data(), E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp4");
    std::vector<float> mlp4(4 * E);
    need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mlp4");
    const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
    check(em.agg_rel < 1.5e-3, "stq_dense_mlp fused parity vs f64 (agg_rel=" + std::to_string(em.agg_rel) + ")");

    // Compare row 0..3 across T = 1, 16, 64.
    std::vector<float> mlp1(E), mlp16(16 * E), mlp64(64 * E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 1, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp1");
    need_cuda(cudaMemcpy(mlp1.data(), d_ym, E * 4, cudaMemcpyDeviceToHost), "copy mlp1");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp16");
    need_cuda(cudaMemcpy(mlp16.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy mlp16");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 64, sc, st);
    need_cuda(cudaStreamSynchronize(st), "sync mlp64");
    need_cuda(cudaMemcpy(mlp64.data(), d_ym, 64 * E * 4, cudaMemcpyDeviceToHost), "copy mlp64");
    const bool mlp_t_eq = std::memcmp(mlp1.data(), mlp4.data(), E * 4) == 0 &&
                          std::memcmp(mlp4.data(), mlp16.data(), 4 * E * 4) == 0 &&
                          std::memcmp(mlp16.data(), mlp64.data(), 16 * E * 4) == 0;
    check(mlp_t_eq, "stq_dense_mlp bitwise row identity across T=1, 4, 16, 64");

    // CUDA Graph capture + replay must match direct launch bit-for-bit.
    sk::stq_dense_prepare_device();
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    need_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 16, sc, st);
    need_cuda(cudaStreamEndCapture(st, &graph), "end capture");
    need_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");
    need_cuda(cudaMemsetAsync(d_ym, 0, 16 * E * 4, st), "zero ym");
    need_cuda(cudaGraphLaunch(exec, st), "graph launch");
    need_cuda(cudaStreamSynchronize(st), "sync graph");
    std::vector<float> mlp16_gr(16 * E);
    need_cuda(cudaMemcpy(mlp16_gr.data(), d_ym, 16 * E * 4, cudaMemcpyDeviceToHost), "copy graph");
    check(std::memcmp(mlp16_gr.data(), mlp16.data(), 16 * E * 4) == 0, "CUDA graph capture & replay bit-identical");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    cudaFree(d_x16);
    cudaFree(d_act_h);
    cudaFree(d_yf);
    cudaFree(d_ym);
}

// Mixed-rate fused MLP (the -v2 packs' gate/up/down rates): a same-bucket pair runs the dual gate+up launch, an
// across-bucket pair the fallback's one launch per matrix; both against the FP64 reference and across T.
void test_mixed_rate_mlp(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 512, F = 1024;
    struct Mixed {
        const char* name;
        int gate_n, up_n, down_n;
    };
    const Mixed mixed[] = {
        {"mixed 54/60/60", 54, 60, 60},   // one Dyn bucket: dual gate+up, static down 60
        {"mixed 40/48/54", 40, 48, 54},   // across buckets: separate gate/up launches, static down 54
    };
    const int Ts[] = {1, 4, 16, 32, 64};
    for (size_t mi = 0; mi < sizeof(mixed) / sizeof(mixed[0]); ++mi) {
        const Mixed& mx = mixed[mi];
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, mx.gate_n, (uint32_t) (4000 + 3 * mi));
        mup.fill_random(F, E, mx.up_n, (uint32_t) (4001 + 3 * mi));
        mdown.fill_random(E, F, mx.down_n, (uint32_t) (4002 + 3 * mi));
        mgate.upload();
        mup.upload();
        mdown.upload();

        const std::vector<float> x64 = make_inputs(64, E, (uint32_t) (4100 + mi));
        std::vector<float> x64_bf;
        const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);

        uint16_t* d_x16 = nullptr;
        float* d_ym = nullptr;
        need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "malloc x16");
        need_cuda(cudaMalloc(&d_ym, (size_t) 64 * E * 4), "malloc ym");
        need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "copy x16");

        // FP64 reference at T = 4: gate and up at their own rates, SwiGLU in f64, down from the f64 activations.
        std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E);
        const int tg = cpu::kStqPairTypeBase + (mx.gate_n - 24) / 2;
        const int tu = cpu::kStqPairTypeBase + (mx.up_n - 24) / 2;
        const int td = cpu::kStqPairTypeBase + (mx.down_n - 24) / 2;
        cpu::stq_dense_ref_f64(tg, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4,
                               g_ref.data(), F);
        cpu::stq_dense_ref_f64(tu, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4,
                               u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        cpu::stq_dense_ref_f64(td, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4,
                               mlp_ref.data(), E);

        std::vector<float> mlp4(4 * E);
        sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync mixed mlp4");
        need_cuda(cudaMemcpy(mlp4.data(), d_ym, mlp4.size() * 4, cudaMemcpyDeviceToHost), "copy mixed mlp4");
        const ErrorStats em = compare_vecs(mlp4.data(), mlp_ref.data(), mlp_ref.size());
        check(em.agg_rel < 1.5e-3, std::string(mx.name) + ": stq_dense_mlp parity vs f64 (agg_rel=" +
                                     std::to_string(em.agg_rel) + ")");

        // Bitwise row identity across T = 1, 4, 16, 32, 64: row t of a larger T equals row t of the smaller ones.
        std::vector<float> prev;
        bool t_eq = true;
        for (int T : Ts) {
            std::vector<float> yT((size_t) T * E);
            sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mixed T");
            need_cuda(cudaMemcpy(yT.data(), d_ym, yT.size() * 4, cudaMemcpyDeviceToHost), "copy mixed T");
            if (!prev.empty() && std::memcmp(prev.data(), yT.data(), prev.size() * 4) != 0) t_eq = false;
            prev.swap(yT);
        }
        check(t_eq, std::string(mx.name) + ": stq_dense_mlp bitwise row identity across T=1, 4, 16, 32, 64");

        cudaFree(d_x16);
        cudaFree(d_ym);
    }
}

// Gate+up over a grid wide enough for ws32's band pairs: every rate those launches take, one rate for both matrices and
// mixed ones, against the FP64 reference and bitwise against the T = 1..8 kernel's rows.
void test_wide_dual_rows(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int E = 1024, F = 19968, T0 = 4;
    std::vector<std::pair<int, int>> rates = {{36, 42}, {42, 36}, {54, 60}, {60, 54}, {44, 64}};
    for (int n = 38; n <= 64; n += 2) rates.push_back({n, n});
    const std::vector<float> x = make_inputs(32, E, 4300);
    std::vector<float> x_bf;
    const std::vector<uint16_t> x_u16 = to_bf16(x, x_bf);
    uint16_t* d_x16 = nullptr;
    float* d_h = nullptr;
    need_cuda(cudaMalloc(&d_x16, x_u16.size() * 2), "malloc wide x16");
    need_cuda(cudaMalloc(&d_h, (size_t) 32 * F * 4), "malloc wide h");
    need_cuda(cudaMemcpy(d_x16, x_u16.data(), x_u16.size() * 2, cudaMemcpyHostToDevice), "copy wide x16");
    double worst = 0.0;
    bool t_eq = true;
    for (const auto& [ng, nu] : rates) {
        HostStqMat gate, up;
        gate.fill_random(F, E, ng, (uint32_t) (4400 + ng));
        up.fill_random(F, E, nu, (uint32_t) (4500 + nu));
        gate.upload();
        up.upload();
        std::vector<float> g_ref((size_t) T0 * F), u_ref((size_t) T0 * F), h_ref((size_t) T0 * F), prev;
        cpu::stq_dense_ref_f64(cpu::kStqPairTypeBase + (ng - 24) / 2, gate.trellis.data(), gate.suh.data(),
                               gate.svh.data(), E, F, x_bf.data(), E, T0, g_ref.data(), F);
        cpu::stq_dense_ref_f64(cpu::kStqPairTypeBase + (nu - 24) / 2, up.trellis.data(), up.suh.data(), up.svh.data(),
                               E, F, x_bf.data(), E, T0, u_ref.data(), F);
        for (size_t i = 0; i < h_ref.size(); ++i)
            h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        for (int T : {T0, 17, 25, 32}) {
            sk::stq_dense_swiglu(gate.dev(), up.dev(), d_x16, true, nullptr, d_h, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync wide");
            std::vector<float> h((size_t) T * F);
            need_cuda(cudaMemcpy(h.data(), d_h, h.size() * 4, cudaMemcpyDeviceToHost), "copy wide");
            if (T > T0 && std::memcmp(prev.data(), h.data(), prev.size() * 4) != 0) t_eq = false;
            worst = std::max(worst, (double) compare_vecs(h.data(), h_ref.data(), h_ref.size()).agg_rel);
            prev.swap(h);
        }
    }
    check(worst < 1.0e-3, "wide gate+up at every ws32 rate vs f64 (worst agg_rel=" + std::to_string(worst) + ")");
    check(t_eq, "wide gate+up bitwise row identity across T=4, 17, 25, 32");
    cudaFree(d_x16);
    cudaFree(d_h);
}

// W18 (18-bit codeword window, rates 44..64, type ids 217..227): decode parity against the f64 reference, bitwise
// row identity across T, and a same-rate W16/W18 dual gate+up fused MLP (the dual's two matrices differ only in
// window, so cw_mask and cw_mask1 differ).
void test_w18(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int rows = 256, K = 256, E = 512, F = 1024;
    const int Ts[] = {1, 4, 16, 32, 64};

    // Single-matrix parity for every W18 rate; row identity across T for n = 48 (a static hot rate).
    const std::vector<float> x = make_inputs(64, K, 601);
    float *d_x = nullptr, *d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "w18 malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) 64 * rows * 4), "w18 malloc y");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "w18 copy x");
    double worst = 0.0;
    bool t_eq = true;
    std::vector<float> prev;
    for (int n : {44, 48, 56, 64}) {
        HostStqMat m;
        m.fill_random(rows, K, n, (uint32_t) (610 + n), 18);
        m.upload();
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "w18 sync");
        std::vector<float> y4((size_t) 4 * rows), y_f64((size_t) 4 * rows);
        need_cuda(cudaMemcpy(y4.data(), d_y, y4.size() * 4, cudaMemcpyDeviceToHost), "w18 copy y");
        const int tid = cpu::kStqPairW18TypeBase + (n - 44) / 2;
        cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh.data(), m.svh.data(), K, rows, x.data(), K, 4, y_f64.data(),
                               rows);
        worst = std::max(worst, compare_vecs(y4.data(), y_f64.data(), y4.size()).agg_rel);
        if (n == 48) {
            for (int T : Ts) {
                std::vector<float> yT((size_t) T * rows);
                sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "w18 sync T");
                need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "w18 copy T");
                if (!prev.empty() && std::memcmp(prev.data(), yT.data(), prev.size() * 4) != 0) t_eq = false;
                prev.swap(yT);
            }
        }
    }
    check(worst < 1.0e-3, "W18 rates 44..64 match CPU f64 (worst=" + std::to_string(worst) + ")");
    check(t_eq, "W18 stq_dense_gemm bitwise row identity across T=1, 4, 16, 32, 64");
    cudaFree(d_x);
    cudaFree(d_y);

    // Fused MLP: gate W16 n=48 + up W18 n=48 (a same-rate dual whose cw_mask differs), down W18 n=44.
    HostStqMat mgate, mup, mdown;
    mgate.fill_random(F, E, 48, 620, 16);
    mup.fill_random(F, E, 48, 621, 18);
    mdown.fill_random(E, F, 44, 622, 18);
    mgate.upload();
    mup.upload();
    mdown.upload();
    const std::vector<float> x64 = make_inputs(4, E, 630);
    std::vector<float> x64_bf;
    const std::vector<uint16_t> x64_u16 = to_bf16(x64, x64_bf);
    uint16_t* d_x16 = nullptr;
    float* d_ym = nullptr;
    need_cuda(cudaMalloc(&d_x16, x64_u16.size() * 2), "w18 mlp x16");
    need_cuda(cudaMalloc(&d_ym, (size_t) 4 * E * 4), "w18 mlp y");
    need_cuda(cudaMemcpy(d_x16, x64_u16.data(), x64_u16.size() * 2, cudaMemcpyHostToDevice), "w18 mlp copy");
    const int tg16 = cpu::kStqPairTypeBase + (48 - 24) / 2;
    const int tu18 = cpu::kStqPairW18TypeBase + (48 - 44) / 2;
    const int td18 = cpu::kStqPairW18TypeBase + (44 - 44) / 2;
    std::vector<float> g_ref(4 * F), u_ref(4 * F), h_ref(4 * F), mlp_ref(4 * E);
    cpu::stq_dense_ref_f64(tg16, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), E, F, x64_bf.data(), E, 4,
                           g_ref.data(), F);
    cpu::stq_dense_ref_f64(tu18, mup.trellis.data(), mup.suh.data(), mup.svh.data(), E, F, x64_bf.data(), E, 4,
                           u_ref.data(), F);
    for (size_t i = 0; i < h_ref.size(); ++i)
        h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
    cpu::stq_dense_ref_f64(td18, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), F, E, h_ref.data(), F, 4,
                           mlp_ref.data(), E);
    std::vector<float> mlp_out(4 * E);
    sk::stq_dense_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x16, true, d_ym, E, 4, sc, st);
    need_cuda(cudaStreamSynchronize(st), "w18 mlp sync");
    need_cuda(cudaMemcpy(mlp_out.data(), d_ym, mlp_out.size() * 4, cudaMemcpyDeviceToHost), "w18 mlp copy");
    const ErrorStats em = compare_vecs(mlp_out.data(), mlp_ref.data(), mlp_out.size());
    check(em.agg_rel < 1.5e-3,
          "W16/W18 same-rate dual fused MLP parity vs f64 (agg_rel=" + std::to_string(em.agg_rel) + ")");
    cudaFree(d_x16);
    cudaFree(d_ym);
}

// Isolated regression test for fused attn_merge + stq_in(attn_o) + stq_dense_gemm_prepped, including multi-chunk
// attn_rows (stq_r0 / stq_T) at T = 33 > kRows (16) and exact 32-bit row identity across T = 1, 16, 33.
void test_attn_merge_stq_fusion(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    constexpr int H = 8, KV = 2, HD = mg::kHeadDim, qd = H * HD, E = 512, T_MAX = 33, CAP = 128;
    HostStqMat mo;
    mo.fill_random(E, qd, 48, 5001);
    mo.upload();

    std::mt19937 rng(5100);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) T_MAX * qd), gate((size_t) T_MAX * qd);
    for (float& v : q) v = nd(rng) * 0.25f;
    for (float& v : gate) v = nd(rng);
    std::vector<__half> kc((size_t) CAP * KV * HD), vc((size_t) CAP * KV * HD);
    for (size_t i = 0; i < kc.size(); ++i) {
        kc[i] = __float2half_rn(nd(rng));
        vc[i] = __float2half_rn(nd(rng));
    }
    std::vector<int32_t> pos(T_MAX);
    for (int t = 0; t < T_MAX; ++t) pos[t] = 32 + t;

    float *d_q = nullptr, *d_gate = nullptr, *d_scr = nullptr, *d_y = nullptr;
    uint16_t *d_kc = nullptr, *d_vc = nullptr, *d_act = nullptr;
    int32_t* d_pos = nullptr;
    const size_t scr_bytes = mg::attn_scratch_floats(mg::kRows, H, HD) * sizeof(float);
    need_cuda(cudaMalloc(&d_q, q.size() * 4), "attn_stq q");
    need_cuda(cudaMalloc(&d_gate, gate.size() * 4), "attn_stq gate");
    need_cuda(cudaMalloc(&d_scr, scr_bytes), "attn_stq scr");
    need_cuda(cudaMalloc(&d_y, (size_t) T_MAX * E * 4), "attn_stq y");
    need_cuda(cudaMalloc(&d_kc, kc.size() * 2), "attn_stq kc");
    need_cuda(cudaMalloc(&d_vc, vc.size() * 2), "attn_stq vc");
    need_cuda(cudaMalloc(&d_act, (size_t) T_MAX * qd * 2), "attn_stq act");
    need_cuda(cudaMalloc(&d_pos, pos.size() * 4), "attn_stq pos");
    need_cuda(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "cp q");
    need_cuda(cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice), "cp gate");
    need_cuda(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice), "cp kc");
    need_cuda(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice), "cp vc");
    need_cuda(cudaMemcpy(d_pos, pos.data(), pos.size() * 4, cudaMemcpyHostToDevice), "cp pos");

    auto run_attn = [&](int T, bool fused, int row_offset) {
        for (int r0 = 0; r0 < T; r0 += mg::kRows) {
            const int n = std::min(mg::kRows, T - r0);
            mg::Attn a{};
            a.q = d_q + (size_t) (row_offset + r0) * qd;
            a.pos = d_pos + row_offset + r0;
            a.gate = d_gate + (size_t) (row_offset + r0) * qd;
            a.ld_gate = qd;
            a.sh = {H, KV, HD, 0, 0};
            a.kv_type = mg::KvType::F16;
            a.kv.c[0] = {d_kc, d_vc, CAP, 0, 0};
            a.max_keys = CAP;
            a.scratch = d_scr;
            a.act = d_act + (size_t) r0 * qd;
            if (fused) {
                a.stq_suh = mo.d_suh;
                a.stq_hi = sc.act_hi;
                a.stq_inv = sc.act_inv;
                a.stq_r0 = r0;
                a.stq_T = T;
            }
            mg::attn_decode(a, n, st);
        }
        if (fused) sk::stq_dense_gemm_prepped(mo.dev(), d_y, E, T, sc, st);
        else sk::stq_dense_gemm(mo.dev(), d_act, true, d_y, E, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync attn_stq");
        std::vector<float> out((size_t) T * E);
        need_cuda(cudaMemcpy(out.data(), d_y, out.size() * 4, cudaMemcpyDeviceToHost), "cp attn_stq y");
        return out;
    };

    const std::vector<float> ref33 = run_attn(T_MAX, false, 0);
    const std::vector<float> fus33 = run_attn(T_MAX, true, 0);
    const std::vector<float> fus16 = run_attn(16, true, 0);
    const ErrorStats es = compare_vecs(fus33.data(), ref33.data(), ref33.size());
    check(es.agg_rel < 4.0e-3,
          "attn_merge+stq_in fused vs unfused BF16 parity at T=33 (agg_rel=" + std::to_string(es.agg_rel) + ")");

    // Every row 0..32 of chunked T=33 must equal its solo T=1 fused run bit-for-bit, and rows 0..15 must equal T=16.
    bool bit_ok = std::memcmp(fus16.data(), fus33.data(), (size_t) 16 * E * 4) == 0;
    for (int t = 0; t < T_MAX && bit_ok; ++t) {
        const std::vector<float> solo = run_attn(1, true, t);
        if (std::memcmp(solo.data(), fus33.data() + (size_t) t * E, (size_t) E * 4) != 0) bit_ok = false;
    }
    check(bit_ok, "attn_merge+stq_in+gemm_prepped bitwise row identity across T=1, 16, 33 (chunked stq_r0)");

    cudaFree(d_q);
    cudaFree(d_gate);
    cudaFree(d_scr);
    cudaFree(d_y);
    cudaFree(d_kc);
    cudaFree(d_vc);
    cudaFree(d_act);
    cudaFree(d_pos);
}

void test_dense_exl3(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    // 1. Small k2 = 8 and 12: GPU decode vs the f64 and CPU SIMD references (types 224+k2).
    {
        constexpr int rows = 256, K = 256, T = 4;
        const std::vector<float> x = make_inputs(T, K, 301);
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "malloc y");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x");
        std::vector<float> y_gpu((size_t) T * rows), y_f64((size_t) T * rows), y_cpu((size_t) T * rows);
        for (int k2 : {8, 12}) {
            HostMul1Mat m;
            m.fill_random(rows, K, k2, (uint32_t) (310 + k2));
            m.upload();
            sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "sync mul1");
            need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy mul1 y");
            const int tid = cpu::kDenseExl3TypeBase + k2;
            cpu::stq_dense_ref_f64(tid, m.trellis.data(), m.suh_all.data(), m.svh.data(), K, rows, x.data(), K, T,
                                   y_f64.data(), rows);
            cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, m.trellis.data(), m.suh_all.data(), m.svh.data(), K, rows,
                                    x.data(), K, T, y_cpu.data(), rows);
            const ErrorStats e64 = compare_vecs(y_gpu.data(), y_f64.data(), y_gpu.size());
            const ErrorStats ec = compare_vecs(y_gpu.data(), y_cpu.data(), y_gpu.size());
            check(e64.agg_rel < 1.0e-3 && ec.agg_rel < 1.2e-3,
                  "dense EXL3 k2=" + std::to_string(k2) + " 256x256 T=4: GPU vs CPU f64 (agg_rel=" +
                      std::to_string(e64.agg_rel) + ") and CPU SIMD (" + std::to_string(ec.agg_rel) + ")");
        }
        cudaFree(d_x);
        cudaFree(d_y);
    }
    // 2. Muse Glimmer attn_o geometry 6656x4096 k2=12: f64 parity at T=4 and bitwise row identity across T=1, 4, 16
    //    (the T <= 8 band-pair kernel against the T >= 9 weight-stationary kernel).
    {
        const int64_t rows = 6656, K = 4096;
        HostMul1Mat m;
        m.fill_random(rows, K, 12, 321);
        m.upload();
        const std::vector<float> x = make_inputs(16, K, 322);
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x2");
        need_cuda(cudaMalloc(&d_y, (size_t) 16 * (size_t) rows * 4), "malloc y2");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x2");
        std::vector<float> y16((size_t) 16 * rows), y4((size_t) 4 * rows), y1(rows);
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 16, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync y16");
        need_cuda(cudaMemcpy(y16.data(), d_y, y16.size() * 4, cudaMemcpyDeviceToHost), "copy y16");
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync y4");
        need_cuda(cudaMemcpy(y4.data(), d_y, y4.size() * 4, cudaMemcpyDeviceToHost), "copy y4");
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 1, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync y1");
        need_cuda(cudaMemcpy(y1.data(), d_y, y1.size() * 4, cudaMemcpyDeviceToHost), "copy y1");
        std::vector<float> y_f64((size_t) 4 * rows);
        mul1_ref_f64(m, x.data(), (int) K, 4, y_f64.data(), (int) rows);
        const ErrorStats e64 = compare_vecs(y4.data(), y_f64.data(), y_f64.size());
        check(e64.agg_rel < 1.0e-3,
              "dense EXL3 attn_o 6656x4096 k2=12 T=4: vs CPU f64 (agg_rel=" + std::to_string(e64.agg_rel) + ")");
        check(std::memcmp(y16.data(), y4.data(), y4.size() * 4) == 0 &&
                  std::memcmp(y16.data(), y1.data(), y1.size() * 4) == 0,
              "dense EXL3 attn_o k2=12: bitwise row identity across T=1, 4, 16 (t8 and ws kernels)");
        cudaFree(d_x);
        cudaFree(d_y);
    }
    // 3. Hybrid attn_qgkv 8704x6656 k2=12 n_parts=4 (q, attn-gate, k, v suh parts): the output rows of each part use that
    //    part's suh and activation slot; parity per suh part against f64, and ditto across T=1, 4, 16.
    {
        const int64_t rows = 8704, K = 6656;
        HostMul1Mat m;
        m.fill_random(rows, K, 12, 331, {4096, 4096, 256, 256});
        m.upload();
        const std::vector<float> x = make_inputs(16, K, 332);
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x3");
        need_cuda(cudaMalloc(&d_y, (size_t) 16 * (size_t) rows * 4), "malloc y3");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x3");
        std::vector<float> y16((size_t) 16 * rows), y4((size_t) 4 * rows), y1(rows);
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 16, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync qgkv16");
        need_cuda(cudaMemcpy(y16.data(), d_y, y16.size() * 4, cudaMemcpyDeviceToHost), "copy qgkv16");
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 4, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync qgkv4");
        need_cuda(cudaMemcpy(y4.data(), d_y, y4.size() * 4, cudaMemcpyDeviceToHost), "copy qgkv4");
        sk::stq_dense_gemm(m.dev(), d_x, false, d_y, rows, 1, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync qgkv1");
        need_cuda(cudaMemcpy(y1.data(), d_y, y1.size() * 4, cudaMemcpyDeviceToHost), "copy qgkv1");
        std::vector<float> y_f64((size_t) 4 * rows);
        mul1_ref_f64(m, x.data(), (int) K, 4, y_f64.data(), (int) rows);
        const ErrorStats e64 = compare_vecs(y4.data(), y_f64.data(), y_f64.size());
        check(e64.agg_rel < 1.0e-3,
              "dense EXL3 attn_qgkv 8704x6656 k2=12 n_parts=4 T=4: vs CPU f64 per suh part (agg_rel=" +
                  std::to_string(e64.agg_rel) + ")");
        check(std::memcmp(y16.data(), y4.data(), y4.size() * 4) == 0 &&
                  std::memcmp(y16.data(), y1.data(), y1.size() * 4) == 0,
              "dense EXL3 attn_qgkv n_parts=4: bitwise row identity across T=1, 4, 16");
        cudaFree(d_x);
        cudaFree(d_y);
    }
    // 4. Dual mul1 gate+up SwiGLU (256x256 k2=12): the same-k2 dual launch path.
    {
        constexpr int rows = 256, K = 256, T = 4;
        HostMul1Mat g, u;
        g.fill_random(rows, K, 12, 341);
        u.fill_random(rows, K, 12, 342);
        g.upload();
        u.upload();
        const std::vector<float> x = make_inputs(T, K, 343);
        float *d_x = nullptr, *d_act = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "malloc x4");
        need_cuda(cudaMalloc(&d_act, (size_t) T * rows * 2), "malloc act4");
        need_cuda(cudaMalloc(&d_y, (size_t) T * rows * 4), "malloc y4");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x4");
        sk::stq_dense_swiglu(g.dev(), u.dev(), d_x, false, (uint16_t*) d_act, d_y, T, sc, st);
        need_cuda(cudaStreamSynchronize(st), "sync swiglu mul1");
        std::vector<float> y_gpu((size_t) T * rows), g_ref((size_t) T * rows), u_ref((size_t) T * rows);
        need_cuda(cudaMemcpy(y_gpu.data(), d_y, y_gpu.size() * 4, cudaMemcpyDeviceToHost), "copy swiglu y");
        mul1_ref_f64(g, x.data(), K, T, g_ref.data(), rows);
        mul1_ref_f64(u, x.data(), K, T, u_ref.data(), rows);
        std::vector<float> ref((size_t) T * rows);
        for (size_t i = 0; i < ref.size(); ++i)
            ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
        const ErrorStats e = compare_vecs(y_gpu.data(), ref.data(), ref.size());
        check(e.agg_rel < 2.0e-3,
              "dense EXL3 mul1 dual gate+up stq_dense_swiglu T=4: vs CPU f64 (agg_rel=" + std::to_string(e.agg_rel) + ")");
        cudaFree(d_x);
        cudaFree(d_act);
        cudaFree(d_y);
    }
}

void run_bench(const sk::StqDecodeScratch& sc, cudaStream_t st) {
    std::printf("\n=== Dense STQ PAIR1 Decode Microbenchmark (vs NVFP4 wgemm) ===\n");
    struct Case {
        const char* name;
        int64_t rows, K;
    };
    const Case cases[] = {
        {"attn_qgkv 8704x6656", 8704, 6656},
        {"attn_o    6656x4096", 6656, 4096},
        {"ffn_gate  19968x6656", 19968, 6656},
        {"ffn_down  6656x19968", 6656, 19968},
    };
    // Row-width curve, including both sides of the ws16/ws32 and single/double-weight-pass edges (T=17, 33).
    const int Ts[] = {1, 4, 8, 16, 17, 24, 32, 33, 48, 64};
    uint16_t* d_x16 = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x16, (size_t) 64 * 19968 * 2), "bench x16");
    need_cuda(cudaMalloc(&d_y, (size_t) 64 * 19968 * 4), "bench y");
    need_cuda(cudaMemset(d_x16, 0x3c, (size_t) 64 * 19968 * 2), "init x16");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    need_cuda(cudaEventCreate(&e0), "e0");
    need_cuda(cudaEventCreate(&e1), "e1");

    // Also prepare NVFP4 wgemm baseline workspace: the slice count is not monotone in rows x K, so size it over
    // every case (a card with more SMs can pick more slices for a smaller matrix than the largest one).
    wg::Workspace ws{};
    {
        for (const Case& c : cases) {
            wg::Call wc{};
            wc.fmt = wg::Format::Nvfp4;
            wc.K = c.K;
            wc.m[0] = {nullptr, c.rows, nullptr, nullptr, c.rows};
            wc.n = 1;
            std::size_t p = 0, t = 0;
            wg::workspace_need(wc, p, t);
            ws.partial_floats = std::max(ws.partial_floats, p);
            ws.tickets_n = std::max(ws.tickets_n, t);
        }
        if (ws.tickets_n) {
            need_cuda(cudaMalloc(&ws.partial, ws.partial_floats * 4), "ws partial");
            need_cuda(cudaMalloc(&ws.tickets, ws.tickets_n * 4), "ws tickets");
            need_cuda(cudaMemset(ws.tickets, 0, ws.tickets_n * 4), "ws zero");
        }
    }
    float* d_scale = nullptr;
    need_cuda(cudaMalloc(&d_scale, 4), "scale");
    const float one = 1.0f;
    need_cuda(cudaMemcpy(d_scale, &one, 4, cudaMemcpyHostToDevice), "copy scale");

    for (const Case& c : cases) {
        // NVFP4 baseline.
        const size_t nv_bytes = (size_t) nvfp4p::bytes(c.rows, c.K);
        uint8_t* d_nv = nullptr;
        need_cuda(cudaMalloc(&d_nv, nv_bytes), "nv");
        need_cuda(cudaMemset(d_nv, 0x11, nv_bytes), "nv init");
        wg::Call wc{};
        wc.fmt = wg::Format::Nvfp4;
        wc.K = c.K;
        wc.m[0] = {d_nv, c.rows, d_scale, d_y, c.rows};
        wc.n = 1;
        std::printf("\n%s (NVFP4 %.1f MiB):\n", c.name, (double) nv_bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaStreamSynchronize(st), "warm nv");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "r0");
            for (int it = 0; it < kIter; ++it) wg::gemm(wc, d_x16, T, ws, st);
            need_cuda(cudaEventRecord(e1, st), "r1");
            need_cuda(cudaEventSynchronize(e1), "sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  NVFP4  T=%2d: %7.1f us  (%5.1f GB/s)\n", T, us, (double) nv_bytes / (us * 1e3));
        }
        cudaFree(d_nv);

        for (int n : {40, 48, 56, 60, 64}) {
            HostStqMat m;
            m.fill_random(c.rows, c.K, n, (uint32_t) (9000 + n));
            m.upload();
            const double bytes = (double) (m.trellis.size() + m.suh.size() * 2 + m.svh.size() * 2);
            for (int T : Ts) {
                for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaStreamSynchronize(st), "warm stq");
                constexpr int kIter = 40;
                need_cuda(cudaEventRecord(e0, st), "r0");
                for (int it = 0; it < kIter; ++it) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, c.rows, T, sc, st);
                need_cuda(cudaEventRecord(e1, st), "r1");
                need_cuda(cudaEventSynchronize(e1), "sync");
                float ms = 0.f;
                need_cuda(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                const double us = (double) ms * 1e3 / kIter;
                std::printf("  STQ%2d  T=%2d: %7.1f us  (%5.1f GB/s, %.2f bpw)\n", n, T, us, bytes / (us * 1e3), n / 16.0);
            }
        }
    }

    // Fused MLP (dual gate+up, SwiGLU, down), the per-layer path used by Muse Glimmer decode: one rate for all three,
    // and gate and up at their own rates.
    for (const auto& [ng, nu] : {std::pair<int, int>{56, 56}, {54, 60}}) {
        HostStqMat gate, up, down;
        gate.fill_random(19968, 6656, ng, 9101);
        up.fill_random(19968, 6656, nu, 9102);
        down.fill_random(6656, 19968, 56, 9103);
        gate.upload();
        up.upload();
        down.upload();
        const double bytes = (double) (gate.trellis.size() + up.trellis.size() + down.trellis.size() +
                                       (gate.suh.size() + up.suh.size() + down.suh.size() +
                                        gate.svh.size() + up.svh.size() + down.svh.size()) * 2);
        std::printf("\nFused MLP gate+up+swiglu+down (rates %d/%d/56, %.1f MiB):\n", ng, nu, bytes / (1024.0 * 1024.0));
        for (int T : Ts) {
            for (int w = 0; w < 5; ++w)
                sk::stq_dense_mlp(gate.dev(), up.dev(), down.dev(), d_x16, true, d_y, 6656, T, sc, st);
            need_cuda(cudaStreamSynchronize(st), "warm mlp");
            constexpr int kIter = 40;
            need_cuda(cudaEventRecord(e0, st), "mlp r0");
            for (int it = 0; it < kIter; ++it)
                sk::stq_dense_mlp(gate.dev(), up.dev(), down.dev(), d_x16, true, d_y, 6656, T, sc, st);
            need_cuda(cudaEventRecord(e1, st), "mlp r1");
            need_cuda(cudaEventSynchronize(e1), "mlp sync");
            float ms = 0.f;
            need_cuda(cudaEventElapsedTime(&ms, e0, e1), "mlp elapsed");
            const double us = (double) ms * 1e3 / kIter;
            std::printf("  MLP%d/%d  T=%2d: %7.1f us  (%5.1f GB/s)\n", ng, nu, T, us, bytes / (us * 1e3));
        }
    }

    // Dense EXL3 mul1 decode (k2 8 and 12): the codebook path of stq_dense_gemm (T <= 8 band-pair, T >= 9 ws).
    {
        struct Mul1Case {
            const char* name;
            int64_t rows, K;
        };
        const Mul1Case mcases[] = {
            {"attn_o 6656x4096", 6656, 4096},
            {"ffn_gate 19968x6656", 19968, 6656},
        };
        const int mTs[] = {1, 8, 9, 32};
        for (const Mul1Case& mc : mcases) {
            for (int k2 : {8, 12}) {
                HostMul1Mat m;
                m.fill_random(mc.rows, mc.K, k2, (uint32_t) (9300 + k2));
                m.upload();
                const double bytes = (double) (m.trellis.size() + (m.suh_all.size() + m.svh.size()) * 2);
                std::printf("\nEXL3 mul1 k2=%d %s (%.1f MiB):\n", k2, mc.name, bytes / (1024.0 * 1024.0));
                for (int T : mTs) {
                    for (int w = 0; w < 5; ++w) sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, mc.rows, T, sc, st);
                    need_cuda(cudaStreamSynchronize(st), "warm mul1");
                    constexpr int kIter = 40;
                    need_cuda(cudaEventRecord(e0, st), "mul1 r0");
                    for (int it = 0; it < kIter; ++it)
                        sk::stq_dense_gemm(m.dev(), d_x16, true, d_y, mc.rows, T, sc, st);
                    need_cuda(cudaEventRecord(e1, st), "mul1 r1");
                    need_cuda(cudaEventSynchronize(e1), "mul1 sync");
                    float ms = 0.f;
                    need_cuda(cudaEventElapsedTime(&ms, e0, e1), "mul1 elapsed");
                    const double us = (double) ms * 1e3 / kIter;
                    std::printf("  EXL3%2d T=%2d: %7.1f us  (%5.1f GB/s)\n", k2, T, us, bytes / (us * 1e3));
                }
            }
        }
    }

    if (ws.partial) cudaFree(ws.partial);
    if (ws.tickets) cudaFree(ws.tickets);
    cudaFree(d_scale);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_x16);
    cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");
    sk::stq_dense_prepare_device();

    const size_t sc_bytes = sk::stq_decode_scratch_bytes(64, 19968, 19968);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    sk::StqDecodeScratch sc;
    sk::stq_decode_scratch_init(sc, sc_buf, 64, 19968, 19968);
    // dense EXL3 packs: 4 suh slots (K*slots <= max_k = max(4*max(E, qd), F)) and a dense head (vocab_rows <= max_out)
    const size_t sc4_bytes = sk::stq_decode_scratch_bytes(64, 26624, 202112);
    void* sc4_buf = nullptr;
    need_cuda(cudaMalloc(&sc4_buf, sc4_bytes), "malloc scratch4");
    sk::StqDecodeScratch sc4;
    sk::stq_decode_scratch_init(sc4, sc4_buf, 64, 26624, 202112);

    test_all_rates(sc, st);
    test_geometries_and_t_identity(sc, st);
    test_swiglu_mlp_and_graph(sc, st);
    test_mixed_rate_mlp(sc, st);
    test_wide_dual_rows(sc, st);
    test_w18(sc, st);
    test_attn_merge_stq_fusion(sc, st);
    test_dense_exl3(sc4, st);
    if (bench) run_bench(sc, st);

    cudaFree(sc4_buf);
    cudaFree(sc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
