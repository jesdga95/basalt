// tests/kernels/fp8_a8_gemm_test.cu - the plain FP8 W8A8 product (fp8_a8_gemm_f32, NInfer's TMA GEMM) at the shape of
// the qwen4exp prompt path's hyper-connection down product: k 8192 (four streams of 2048), 256 rows, up to 16743 tokens.
// Synthetic E4M3 codes (every finite code), FP32 token scales, BF16 row scales; one token all zero.
// Each check fails the test:
//   - every output of the short calls and sampled tokens of the long one against a CPU product: the sum of the codes'
//     products is exact in double, so the bound is the GPU's FP32 accumulation, its two scale products and the tile
//     epilogue's BF16 staging;
//   - the zero token's outputs are +0;
//   - a token's outputs are the same bits at every call length (the token tiers Thin, Mid and Narrow, a partial tile);
//   - nothing past the last token is written;
//   - the longest call repeated beside copy traffic on another stream (host-to-device and device-to-device) keeps its
//     quiet bits, through the public entry and through a 64 x 128 schedule that runs two CTAs a SM: a stage refilled
//     before every consumer's shared reads completed shows up only under such timing.
// `hash` lines give an FNV-1a hash of each call's output for comparing builds.
// --stress N: that repeat count (default 100; 0 only with --bench, which skips the repeat).  --bench: the call timed at
// 200, 300, 1024, 4096 and 16743 tokens, us a call.  --tiers (with --bench): at each of those lengths, tile schedules
// timed through the same launcher, each checked bitwise against the public entry.  Exit 77 without a GPU.
#include "basalt/kernels/fp8_gemm.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
namespace bk = basalt::kernels;
namespace ft = basalt::kernels::fp8_tma;

constexpr int K = 8192, ROWS = 256, TMAX = 16743, GUARD = 64, ZERO_TOKEN = 5;
constexpr uint32_t SENTINEL = 0x7fc0dead;

int failures = 0;
#define FAIL(...)                                  \
    do {                                           \
        if (failures < 20) {                       \
            std::printf("FAIL " __VA_ARGS__);      \
            std::printf("\n");                     \
        }                                          \
        ++failures;                                \
    } while (0)

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fp8_a8_gemm_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float e4m3f(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float bf16f(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ ((const uint8_t*) p)[i]) * 1099511628211ull;
    return h;
}

template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

struct Inputs {
    std::vector<uint8_t> x, w;
    std::vector<float> xs, xf, wf;
    std::vector<uint16_t> ws;
};

Inputs make_inputs() {
    Inputs in;
    std::mt19937_64 rng(0x8a3d);
    auto code = [&] {
        for (;;) {
            const uint8_t c = (uint8_t) (rng() & 0xff);
            if ((c & 0x7f) != 0x7f) return c;   // the two NaN codes
        }
    };
    in.x.resize((size_t) TMAX * K);
    in.w.resize((size_t) ROWS * K);
    for (auto& c : in.x) c = code();
    for (auto& c : in.w) c = code();
    std::fill_n(in.x.begin() + (size_t) ZERO_TOKEN * K, K, (uint8_t) 0);
    std::uniform_real_distribution<float> u(0.25f, 4.0f);
    in.xs.resize(TMAX);
    for (auto& s : in.xs) s = u(rng) / 448.0f;
    in.ws.resize(ROWS);
    for (auto& s : in.ws) s = bf16_of(u(rng) / 448.0f);
    in.xf.resize(in.x.size());
    in.wf.resize(in.w.size());
    for (size_t i = 0; i < in.x.size(); ++i) in.xf[i] = e4m3f(in.x[i]);
    for (size_t i = 0; i < in.w.size(); ++i) in.wf[i] = e4m3f(in.w[i]);
    return in;
}

// out[t][r] against the exact product: the FP32 accumulation of K products (K u sum|p|), the two scale products and the
// BF16 staging (half an ulp of BF16: at most 2^-8 of the staged value)
void check_ref(const Inputs& in, const std::vector<float>& out, const std::vector<int>& tokens, int T, double& worst) {
    std::vector<double> wr((size_t) tokens.size(), 0.0);
    std::vector<int> bad((size_t) tokens.size(), 0);
    parallel((int) tokens.size(), [&](int i) {
        const int t = tokens[(size_t) i];
        const float* xr = &in.xf[(size_t) t * K];
        for (int r = 0; r < ROWS; ++r) {
            const float* w = &in.wf[(size_t) r * K];
            double s = 0.0, a = 0.0;
            for (int k = 0; k < K; ++k) {
                const double p = (double) xr[k] * (double) w[k];
                s += p;
                a += std::fabs(p);
            }
            const double sc = (double) in.xs[(size_t) t] * (double) bf16f(in.ws[(size_t) r]);
            const double ref = s * sc;
            const double u_acc = BASALT_CUDA_CC >= 100 ? std::ldexp(1.0, -24) : std::ldexp(1.0, -22);
            const double acc = (K * u_acc * a * sc) * (1.0 + std::ldexp(1.0, -8));
            const double tol = acc + std::ldexp(1.0, -8) * (std::fabs(ref) + acc) * 1.01 + 1e-30;
            const double got = out[(size_t) t * ROWS + r];
            const double e = std::fabs(got - ref) / tol;
            if (!(e <= 1.0)) ++bad[(size_t) i];
            wr[(size_t) i] = std::max(wr[(size_t) i], e);
        }
    });
    for (size_t i = 0; i < tokens.size(); ++i) {
        worst = std::max(worst, wr[i]);
        if (bad[i]) FAIL("T %d: token %d has %d outputs past the bound (worst %.3g of the bound)", T, tokens[i], bad[i], wr[i]);
    }
}

// a tile schedule run through the fp8_tma launcher, as fp8_a8_gemm_f32 runs its tiers
struct F32Out {
    float* data;
    std::int32_t rows;
    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[static_cast<std::int64_t>(token) * rows + row] = value;
    }
};

// us a call: the best of three rounds of 20
template <typename F> double time_us(F f, cudaEvent_t a, cudaEvent_t b) {
    double best = 1e30;
    for (int round = 0; round < 3; ++round) {
        ck(cudaEventRecord(a), "record");
        for (int i = 0; i < 20; ++i) f();
        ck(cudaEventRecord(b), "record");
        ck(cudaEventSynchronize(b), "sync");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "elapsed");
        best = std::min(best, 1000.0 * ms / 20.0);
    }
    return best;
}

#if BASALT_CUDA_CC >= 120
struct Bench {
    ft::Fp8A8Operands p;
    float* y;
    const std::vector<float>& ref;   // the public entry's outputs at the longest call: a T-token call's are its leading ones
    cudaEvent_t a, b;
    template <class S> void run(const char* name) {
        constexpr auto kernel = ft::fp8_a8_tma_mma_kernel<S, false, F32Out, ft::LinearIdentityEpilogue, false, ft::Fp8IdentityRows>;
        constexpr int bytes = ft::fp8_tma_scratch_bytes<S, ft::LinearIdentityEpilogue> + S::kBarrierBytes;
        cudaFuncAttributes at{};
        ck(cudaFuncGetAttributes(&at, kernel), "attributes");
        ck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes), "smem attribute");
        int per_sm = 0;
        ck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, S::kThreads, bytes), "occupancy");
        const int T = p.tokens, ctas = ROWS / S::kBlockRows * ((T + S::kBlockTokens - 1) / S::kBlockTokens);
        if (per_sm == 0) {
            std::printf("tier T %5d %-26s regs %3d local %3zu B, smem %6d B, %3d threads: does not fit an SM\n", T, name,
                        at.numRegs, (size_t) at.localSizeBytes, bytes, S::kThreads);
            return;
        }
        const auto launch = [&] { ft::launch_fp8_a8_tma_mma<S>(p, F32Out{y, ROWS}, ft::LinearIdentityEpilogue{}, nullptr); };
        ck(cudaMemset(y, 0xff, (size_t) T * ROWS * 4), "memset");
        launch();
        ck(cudaDeviceSynchronize(), "tier run");
        std::vector<float> got((size_t) T * ROWS);
        ck(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost), "download");
        const bool same = std::memcmp(got.data(), ref.data(), got.size() * 4) == 0;
        if (!same) FAIL("tier T %d %s: output differs from the public entry's", T, name);
        const double us = time_us(launch, a, b);
        std::printf("tier T %5d %-26s regs %3d local %3zu B, smem %6d B, %3d threads, %d a SM, %4d CTAs: %7.1f us, %s\n", T,
                    name, at.numRegs, (size_t) at.localSizeBytes, bytes, S::kThreads, per_sm, ctas, us,
                    same ? "bitwise" : "DIFFERS");
    }
};
#endif

}  // namespace

// a --stress count: decimal digits only, at most 1000000; -1 otherwise
static int stress_count(const char* s) {
    long v = 0;
    if (*s == '\0') return -1;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || (v = v * 10 + (*s - '0')) > 1000000) return -1;
    }
    return (int) v;
}

int main(int argc, char** argv) {
    bool bench = false, tiers = false, stress_given = false, bad_args = false;
    int stress = 100;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--bench")) bench = true;
        else if (!std::strcmp(argv[i], "--tiers")) tiers = true;
        else if (!std::strcmp(argv[i], "--stress") && i + 1 < argc && !stress_given) {
            stress = stress_count(argv[++i]);
            stress_given = true;
            bad_args |= stress < 0;
        } else {
            bad_args = true;
        }
    }
    if (bad_args || (stress == 0 && !bench)) {
        std::printf("usage: %s [--stress N] [--bench [--tiers]]  (N a whole count of at least 1; 0 with --bench)\n",
                    argv[0]);
        return 2;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("fp8_a8_gemm_test: no CUDA device, skipped\n");
        return 77;
    }
    const Inputs in = make_inputs();
    uint8_t *dx = nullptr, *dw = nullptr;
    float *dxs = nullptr, *dy = nullptr;
    uint16_t* dws = nullptr;
    ck(cudaMalloc(&dx, in.x.size()), "malloc");
    ck(cudaMalloc(&dw, in.w.size()), "malloc");
    ck(cudaMalloc(&dxs, in.xs.size() * 4), "malloc");
    ck(cudaMalloc(&dws, in.ws.size() * 2), "malloc");
    ck(cudaMalloc(&dy, (size_t) (TMAX + GUARD) * ROWS * 4), "malloc");
    ck(cudaMemcpy(dx, in.x.data(), in.x.size(), cudaMemcpyHostToDevice), "upload");
    ck(cudaMemcpy(dw, in.w.data(), in.w.size(), cudaMemcpyHostToDevice), "upload");
    ck(cudaMemcpy(dxs, in.xs.data(), in.xs.size() * 4, cudaMemcpyHostToDevice), "upload");
    ck(cudaMemcpy(dws, in.ws.data(), in.ws.size() * 2, cudaMemcpyHostToDevice), "upload");

    bk::Fp8A8Gemm g;
    g.x = dx;
    g.x_scales = dxs;
    g.w = dw;
    g.w_scales = dws;
    g.rows = ROWS;
    g.k = K;
    auto run = [&](int T) {
        std::vector<uint32_t> fill((size_t) (TMAX + GUARD) * ROWS, SENTINEL);
        ck(cudaMemcpy(dy, fill.data(), fill.size() * 4, cudaMemcpyHostToDevice), "sentinel");
        g.tokens = T;
        bk::fp8_a8_gemm_f32(g, dy, nullptr);
        ck(cudaDeviceSynchronize(), "gemm");
        std::vector<float> out((size_t) (TMAX + GUARD) * ROWS);
        ck(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost), "download");
        long long past = 0;
        for (size_t i = (size_t) T * ROWS; i < out.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &out[i], 4);
            past += u != SENTINEL;
        }
        if (past) FAIL("T %d: %lld values written past the last token", T, past);
        return out;
    };

    // the long call first: every shorter call's tokens are its leading tokens
    const std::vector<float> full = run(TMAX);
    const std::vector<int> lens = {1, 20, 33, 200, 300, 4096, TMAX};
    double worst = 0.0;
    for (const int T : lens) {
        const std::vector<float> out = T == TMAX ? full : run(T);
        std::vector<int> tokens;
        if (T <= 300) {
            for (int t = 0; t < T; ++t) tokens.push_back(t);
        } else if (T == TMAX) {
            for (int t = 0; t < T - 200; t += 53) tokens.push_back(t);
            for (int t = T - 200; t < T; ++t) tokens.push_back(t);
        }
        if (!tokens.empty()) check_ref(in, out, tokens, T, worst);
        for (int r = 0; r < ROWS && T > ZERO_TOKEN; ++r) {
            const float v = out[(size_t) ZERO_TOKEN * ROWS + r];
            if (v != 0.0f || std::signbit(v)) FAIL("T %d: the zero token's row %d is %.9g", T, r, (double) v);
        }
        if (T != TMAX && std::memcmp(out.data(), full.data(), (size_t) T * ROWS * 4) != 0)
            FAIL("T %d: the leading tokens' outputs differ from the %d-token call's", T, TMAX);
        std::printf("hash T %5d k %d rows %d: %016llx\n", T, K, ROWS, (unsigned long long) fnv(out.data(), (size_t) T * ROWS * 4));
    }
    std::printf("ok: CPU product, worst error %.3f of the bound; zero token; same bits at every call length; nothing past "
                "the last token\n", worst);

    if (stress == 0) std::printf("skip: the copy-traffic repeat (--stress 0)\n");
    if (stress > 0) {
        cudaStream_t s1 = nullptr, s2 = nullptr;
        ck(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "stream");
        ck(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "stream");
        const size_t nb = (size_t) 64 << 20;
        void *host = nullptr, *d1 = nullptr, *d2 = nullptr;
        ck(cudaHostAlloc(&host, nb, cudaHostAllocDefault), "host alloc");
        ck(cudaMalloc(&d1, nb), "malloc");
        ck(cudaMalloc(&d2, nb), "malloc");
        std::memset(host, 0x5a, nb);
        const size_t n = (size_t) TMAX * ROWS;
        std::vector<float> out(n);
        g.tokens = TMAX;
        const ft::Fp8A8Operands p{dx, dxs, dw, reinterpret_cast<const __nv_bfloat16*>(dws), ROWS, K, TMAX};
        const auto repeat = [&](const char* name, auto call) {
            int differ = 0;
            size_t first = n;
            for (int i = 0; i < stress; ++i) {
                for (int c = 0; c < 4; ++c) {
                    ck(cudaMemcpyAsync(d1, host, nb, cudaMemcpyHostToDevice, s2), "copy");
                    ck(cudaMemcpyAsync(d2, d1, nb, cudaMemcpyDeviceToDevice, s2), "copy");
                }
                ck(cudaMemsetAsync(dy, 0xff, n * 4, s1), "memset");
                call();
                ck(cudaStreamSynchronize(s1), "gemm beside copies");
                ck(cudaMemcpy(out.data(), dy, n * 4, cudaMemcpyDeviceToHost), "download");
                ck(cudaStreamSynchronize(s2), "copies");
                if (std::memcmp(out.data(), full.data(), n * 4) == 0) continue;
                ++differ;
                for (size_t j = 0; j < n && first == n; ++j)
                    if (std::memcmp(&out[j], &full[j], 4) != 0) first = j;
            }
            if (differ)
                FAIL("%s: %d of %d calls (%d tokens) beside copy traffic differ from the quiet call, first at token %zu row %zu",
                     name, differ, stress, TMAX, first / ROWS, first % ROWS);
            else
                std::printf("ok: %s, %d calls (%d tokens) beside copy traffic, every one the quiet call's bits\n", name,
                            stress, TMAX);
        };
        repeat("fp8_a8_gemm_f32", [&] { bk::fp8_a8_gemm_f32(g, dy, s1); });
#if BASALT_CUDA_CC >= 120
        repeat("64x128 2x4 two CTAs a SM", [&] {
            ft::launch_fp8_a8_tma_mma<ft::Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 2, 2>>(p, F32Out{dy, ROWS},
                                                                                       ft::LinearIdentityEpilogue{}, s1);
        });
#else
        (void) p;
#endif
        cudaFree(d1);
        cudaFree(d2);
        cudaFreeHost(host);
        cudaStreamDestroy(s1);
        cudaStreamDestroy(s2);
    }

    if (bench) {
        cudaEvent_t a, b;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&b), "event");
        for (const int T : {200, 300, 1024, 4096, TMAX}) {
            g.tokens = T;
            const double us = time_us([&] { bk::fp8_a8_gemm_f32(g, dy, nullptr); }, a, b);
            std::printf("bench fp8_a8_gemm_f32 T %d k %d rows %d: %.1f us a call (%.0f TFLOP/s)\n", T, K, ROWS, us,
                        2.0 * T * K * ROWS / us * 1e-6);
            if (!tiers) continue;
#if BASALT_CUDA_CC >= 120
            Bench bt{{dx, dxs, dw, reinterpret_cast<const __nv_bfloat16*>(dws), ROWS, K, T}, dy, full, a, b};
            using ft::Fp8A8TmaMmaSchedule;
            using R = ft::Fp8MmaRaster;
            bt.run<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>>("Mid 64x128 k128 2x4 x3");
            bt.run<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>>("Bulk 128x128 k128 2x4");
            bt.run<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1, R::RowFast>>("128x128 k128 2x4 row-fast");
            bt.run<Fp8A8TmaMmaSchedule<64, 256, 128, 1, 8, 2, 1>>("64x256 k128 1x8");
            bt.run<Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 1>>("64x128 k128 1x4 token-fast");
            bt.run<Fp8A8TmaMmaSchedule<64, 128, 128, 1, 4, 2, 1, R::RowFast>>("64x128 k128 1x4 row-fast");
#endif
        }
    }
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dxs);
    cudaFree(dws);
    cudaFree(dy);
    if (failures) {
        std::printf("fp8_a8_gemm_test: %d failures\n", failures);
        return 1;
    }
    std::printf("fp8_a8_gemm_test: passed\n");
    return 0;
}
