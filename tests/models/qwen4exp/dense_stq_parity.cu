// tests/models/qwen4exp/dense_stq_parity.cu - GPU parity for qwen4exp's dense STQ-Trellis (meta.dense_stq) prompt
// path:
//   - the prompt GEMM at qwen4exp's projection shapes (ssm_out-like and ffn-down-like, W16 and W18) against the
//     double-precision CPU reference, with FP32 and BF16 input rows, in the FP16 and MXFP8 prompt modes
//   - stq_store_epilogue's three i8 modes (Store, Add, StoreBF16) with their own output row stride (ldy), against
//     host references; h_to_f's FP16 -> FP32 widening (the STQ path's FP16 input rows) bitwise
//   - the prompt path's kStqPromptChunk chunk split (M = 600 as 512 + 88) bitwise against the solo M = 512 /
//     M = 88 runs, for the GEMM and the fused prompt MLP, plus the MLP's f64 parity
//   - decode T = 1..16 row identity (bitwise) and f64 parity
//   - the shared expert's scalar gate step (shared_expert_apply_gate) against the FP64 dot reference
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/stq_dense.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::core {
struct WeightTableFixture {
    static void put(WeightTable& t, const std::string& name, int64_t ne0, int64_t ne1) {
        WeightRef r;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        t.table_[name] = r;
    }
};
}  // namespace basalt::core

namespace sk = basalt::kernels;
namespace cpu = basalt::kernels::cpu;
namespace pf = basalt::prefill;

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

// A random PAIR1 matrix on the device (stq_dense.hpp's StqDenseMat): the trellis bytes, then suh[K] and svh[rows]
// fp16 scales.  window is 16 (any even rate 24..64) or 18 (W18, rates 44..64).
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
        for (int64_t i = 0; i < K; ++i)
            suh[(size_t) i] = sk::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int64_t i = 0; i < rows; ++i)
            svh[(size_t) i] = sk::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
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

// The CPU f64 reference's type id for a rate/window pair.
int ref_tid(int rate_n, int window) {
    return window == 18 ? cpu::kStqPairW18TypeBase + (rate_n - 44) / 2 : cpu::kStqPairTypeBase + (rate_n - 24) / 2;
}

double agg_rel_err(const float* got, const float* ref, size_t n) {
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) got[i] - (double) ref[i];
        e2 += d * d;
        r2 += (double) ref[i] * (double) ref[i];
    }
    return r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
}

std::vector<float> make_inputs(int M, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) M * (size_t) K);
    for (float& v : x) v = nd(rng);
    return x;
}

// Rounds x to BF16 (the bits a kernel reading BF16 rows sees) and returns the rounded values as floats.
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

// The prompt GEMM at qwen4exp's projection shapes: ssm_out-like (out = embd, in = the GDN value width) and
// ffn-down-like (out = embd, in = the FFN width), W16 and W18, FP32 and BF16 input rows, FP16 and MXFP8 modes.
void test_gemm_parity(const sk::StqPromptScratch& sc, cudaStream_t st) {
    struct Geo {
        const char* name;
        int64_t rows, K;
        int rate_n, window;
    };
    const Geo geos[] = {
        {"ssm_out-like 2560x6144 W16 n=48", 2560, 6144, 48, 16},
        {"ssm_out-like 2048x4096 W18 n=56", 2048, 4096, 56, 18},
        {"ffn_down-like 2560x640 W16 n=48", 2560, 640, 48, 16},
        {"ffn_down-like 2048x512 W18 n=48", 2048, 512, 48, 18},
    };
    constexpr int M = 17;
    const sk::StqPromptMode modes[] = {sk::StqPromptMode::Fp16, sk::StqPromptMode::Mxfp8All};
    const char* mnames[] = {"fp16", "mxfp8"};
    const double tols[] = {2e-3, 6e-2};
    for (size_t gi = 0; gi < sizeof(geos) / sizeof(geos[0]); ++gi) {
        const Geo& g = geos[gi];
        HostStqMat m;
        m.fill_random(g.rows, g.K, g.rate_n, (uint32_t) (9100 + gi * 19), g.window);
        m.upload();
        for (int mi = 0; mi < 2; ++mi) {
            sk::stq_set_prompt_mode(modes[mi]);
            std::vector<float> y_ref((size_t) M * (size_t) g.rows);
            // FP32 rows in.
            const std::vector<float> x = make_inputs(M, g.K, (uint32_t) (9000 + gi * 31 + mi * 7));
            float *d_x = nullptr, *d_y = nullptr;
            need_cuda(cudaMalloc(&d_x, x.size() * 4), "gemm malloc x");
            need_cuda(cudaMalloc(&d_y, (size_t) M * (size_t) g.rows * 4), "gemm malloc y");
            need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "gemm copy x");
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, g.rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "gemm sync");
            std::vector<float> y((size_t) M * (size_t) g.rows);
            need_cuda(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost), "gemm copy y");
            cpu::stq_dense_ref_f64(ref_tid(g.rate_n, g.window), m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K,
                                   (int) g.rows, x.data(), (int) g.K, M, y_ref.data(), (int) g.rows);
            const double rel = agg_rel_err(y.data(), y_ref.data(), y.size());
            check(rel < tols[mi],
                  std::string("[") + mnames[mi] + " fp32 ] " + g.name + " vs CPU f64 (agg_rel=" + std::to_string(rel) + ")");
            cudaFree(d_x);
            cudaFree(d_y);
            // BF16 rows in (the prompt path's BF16 image): the kernel reads the rounded rows, so the reference
            // runs on them.
            std::vector<float> x64 = make_inputs(M, g.K, (uint32_t) (9200 + gi * 31 + mi * 7));
            std::vector<float> x_round;
            const std::vector<uint16_t> x_u16 = to_bf16(x64, x_round);
            need_cuda(cudaMalloc(&d_x, x_u16.size() * 2), "gemm malloc x16");
            need_cuda(cudaMalloc(&d_y, (size_t) M * (size_t) g.rows * 4), "gemm malloc y");
            need_cuda(cudaMemcpy(d_x, x_u16.data(), x_u16.size() * 2, cudaMemcpyHostToDevice), "gemm copy x16");
            sk::stq_prompt_gemm(m.dev(), d_x, true, d_y, g.rows, M, sc, st);
            need_cuda(cudaStreamSynchronize(st), "gemm sync bf16");
            std::vector<float> y2((size_t) M * (size_t) g.rows);
            need_cuda(cudaMemcpy(y2.data(), d_y, y2.size() * 4, cudaMemcpyDeviceToHost), "gemm copy y bf16");
            cpu::stq_dense_ref_f64(ref_tid(g.rate_n, g.window), m.trellis.data(), m.suh.data(), m.svh.data(), (int) g.K,
                                   (int) g.rows, x_round.data(), (int) g.K, M, y_ref.data(), (int) g.rows);
            const double rel2 = agg_rel_err(y2.data(), y_ref.data(), y2.size());
            check(rel2 < tols[mi],
                  std::string("[") + mnames[mi] + " bf16 ] " + g.name + " vs CPU f64 (agg_rel=" + std::to_string(rel2) + ")");
            cudaFree(d_x);
            cudaFree(d_y);
        }
    }
}

// stq_store_epilogue: i8's three modes on the product's rows, the output's row stride its own (ldy > rows):
// Store writes the rows, Add adds them (one RN add), StoreBF16 rounds them to BF16 rows; the stride's padding
// columns are left alone.
void test_epilogue(cudaStream_t st) {
    constexpr int64_t rows = 256, ldy = 320, M = 5;
    std::vector<float> y((size_t) M * rows);
    {
        std::mt19937 rng(9500);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : y) v = nd(rng);
    }
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_y, y.size() * 4), "epi malloc y");
    need_cuda(cudaMemcpy(d_y, y.data(), y.size() * 4, cudaMemcpyHostToDevice), "epi copy y");

    // Store: the product's rows land verbatim.
    {
        std::vector<float> dst((size_t) M * ldy, 7.0f);
        float* d_dst = nullptr;
        need_cuda(cudaMalloc(&d_dst, dst.size() * 4), "epi malloc dst");
        need_cuda(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice), "epi copy dst");
        pf::stq_store_epilogue(d_y, d_dst, pf::i8::Epilogue::Store, rows, ldy, M, st);
        need_cuda(cudaStreamSynchronize(st), "epi sync store");
        need_cuda(cudaMemcpy(dst.data(), d_dst, dst.size() * 4, cudaMemcpyDeviceToHost), "epi copy dst back");
        bool ok = true;
        for (int64_t t = 0; t < M && ok; ++t)
            for (int64_t r = 0; r < ldy; ++r) {
                const float want = r < rows ? y[(size_t) t * rows + r] : 7.0f;
                if (std::memcmp(&dst[(size_t) t * ldy + r], &want, 4) != 0) { ok = false; break; }
            }
        check(ok, "stq_store_epilogue Store: rows verbatim, ldy padding untouched");
        cudaFree(d_dst);
    }
    // Add: one RN add onto what is there (the host's + is the same IEEE RN add as the kernel's __fadd_rn).
    {
        std::vector<float> init((size_t) M * ldy);
        for (size_t i = 0; i < init.size(); ++i) init[i] = 1.0f + 0.001f * (float) i;
        std::vector<float> dst = init;
        float* d_dst = nullptr;
        need_cuda(cudaMalloc(&d_dst, dst.size() * 4), "epi malloc dst");
        need_cuda(cudaMemcpy(d_dst, init.data(), init.size() * 4, cudaMemcpyHostToDevice), "epi copy dst");
        pf::stq_store_epilogue(d_y, d_dst, pf::i8::Epilogue::Add, rows, ldy, M, st);
        need_cuda(cudaStreamSynchronize(st), "epi sync add");
        need_cuda(cudaMemcpy(dst.data(), d_dst, dst.size() * 4, cudaMemcpyDeviceToHost), "epi copy dst back");
        bool ok = true;
        for (int64_t t = 0; t < M && ok; ++t)
            for (int64_t r = 0; r < ldy; ++r) {
                const size_t o = (size_t) t * ldy + r;
                const float want = r < rows ? init[o] + y[(size_t) t * rows + r] : init[o];
                if (std::memcmp(&dst[o], &want, 4) != 0) { ok = false; break; }
            }
        check(ok, "stq_store_epilogue Add: one RN add onto the output, ldy padding untouched");
        cudaFree(d_dst);
    }
    // StoreBF16: nearest-even BF16 rows (i8_gemm.hpp's mode).
    {
        std::vector<uint16_t> dst((size_t) M * ldy, 0xBEEF);
        uint16_t* d_dst = nullptr;
        need_cuda(cudaMalloc(&d_dst, dst.size() * 2), "epi malloc dst16");
        need_cuda(cudaMemcpy(d_dst, dst.data(), dst.size() * 2, cudaMemcpyHostToDevice), "epi copy dst16");
        pf::stq_store_epilogue(d_y, d_dst, pf::i8::Epilogue::StoreBF16, rows, ldy, M, st);
        need_cuda(cudaStreamSynchronize(st), "epi sync bf16");
        need_cuda(cudaMemcpy(dst.data(), d_dst, dst.size() * 2, cudaMemcpyDeviceToHost), "epi copy dst16 back");
        bool ok = true;
        for (int64_t t = 0; t < M && ok; ++t)
            for (int64_t r = 0; r < ldy; ++r) {
                const size_t o = (size_t) t * ldy + r;
                const uint16_t want =
                    r < rows ? __bfloat16_as_ushort(__float2bfloat16_rn(y[(size_t) t * rows + r])) : (uint16_t) 0xBEEF;
                if (dst[o] != want) { ok = false; break; }
            }
        check(ok, "stq_store_epilogue StoreBF16: nearest-even BF16 rows, ldy padding untouched");
        cudaFree(d_dst);
    }
    cudaFree(d_y);
}

// h_to_f widens FP16 rows to FP32 (the STQ path's FP16 input rows): exactly the host conversion's bits, on
// random values and the exact edges (zero, subnormals, the max normal, the infinities).
void test_h_to_f(cudaStream_t st) {
    constexpr int64_t n = 4096;
    std::vector<uint16_t> bits((size_t) n);
    {
        std::mt19937 rng(9550);
        std::uniform_real_distribution<float> ud(-4.0f, 4.0f);
        for (int64_t i = 0; i < n; ++i) bits[(size_t) i] = sk::f16_from_f32(ud(rng));
    }
    const uint16_t edges[] = {0x0000, 0x0001, 0x0080, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0x8000, 0x8001, 0xFC00};
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); ++i) bits[i] = edges[i];
    uint16_t* d_x = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, bits.size() * 2), "h2f malloc x");
    need_cuda(cudaMalloc(&d_y, bits.size() * 4), "h2f malloc y");
    need_cuda(cudaMemcpy(d_x, bits.data(), bits.size() * 2, cudaMemcpyHostToDevice), "h2f copy x");
    pf::h_to_f(d_x, d_y, n, st);
    need_cuda(cudaStreamSynchronize(st), "h2f sync");
    std::vector<float> got((size_t) n);
    need_cuda(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "h2f copy y");
    bool ok = true;
    for (int64_t i = 0; i < n && ok; ++i) {
        const float want = __half2float(__ushort_as_half(bits[(size_t) i]));
        if (std::memcmp(&got[(size_t) i], &want, 4) != 0) ok = false;
    }
    check(ok, "h_to_f: FP16 rows widened to FP32, bits equal the host conversion");
    cudaFree(d_x);
    cudaFree(d_y);
}

// The prompt path runs a chunk longer than kStqPromptChunk in steps of it (the kernels are row-invariant: the
// split's bits are the one call's): M = 600 as 512 + 88 must equal the solo M = 512 / M = 88 runs, bitwise,
// for the GEMM and the fused MLP; the MLP also runs against the CPU f64 reference.
void test_chunk_split(const sk::StqPromptScratch& sc, cudaStream_t st) {
    constexpr int64_t kSplit = 512;   // kStqPromptChunk
    constexpr int M = 600;
    const sk::StqPromptMode modes[] = {sk::StqPromptMode::Fp16, sk::StqPromptMode::Mxfp8All};
    const char* mnames[] = {"fp16", "mxfp8"};

    // GEMM: rows = 640, K = 512.
    {
        constexpr int64_t rows = 640, K = 512;
        HostStqMat m;
        m.fill_random(rows, K, 48, 9600);
        m.upload();
        const std::vector<float> x = make_inputs(M, K, 9601);
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "split malloc x");
        need_cuda(cudaMalloc(&d_y, (size_t) M * (size_t) rows * 4), "split malloc y");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "split copy x");
        for (int mi = 0; mi < 2; ++mi) {
            sk::stq_set_prompt_mode(modes[mi]);
            // solo: each chunk on its own, into its own buffer
            std::vector<float> ref((size_t) M * (size_t) rows);
            std::vector<float> pa((size_t) kSplit * (size_t) rows), pb((size_t) (M - kSplit) * (size_t) rows);
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, (int) kSplit, sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync gemm a");
            need_cuda(cudaMemcpy(pa.data(), d_y, pa.size() * 4, cudaMemcpyDeviceToHost), "split copy gemm a");
            std::memcpy(ref.data(), pa.data(), pa.size() * 4);
            sk::stq_prompt_gemm(m.dev(), d_x + (size_t) kSplit * (size_t) K, false, d_y, rows, (int) (M - kSplit), sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync gemm b");
            need_cuda(cudaMemcpy(pb.data(), d_y, pb.size() * 4, cudaMemcpyDeviceToHost), "split copy gemm b");
            std::memcpy(ref.data() + (size_t) kSplit * (size_t) rows, pb.data(), pb.size() * 4);
            // split: the two calls into one buffer at their row offsets (the path's chunk loop)
            std::vector<float> got((size_t) M * (size_t) rows);
            sk::stq_prompt_gemm(m.dev(), d_x, false, d_y, rows, (int) kSplit, sc, st);
            sk::stq_prompt_gemm(m.dev(), d_x + (size_t) kSplit * (size_t) K,
                                false, d_y + (size_t) kSplit * (size_t) rows, rows, (int) (M - kSplit), sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync gemm split");
            need_cuda(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "split copy gemm split");
            check(std::memcmp(got.data(), ref.data(), got.size() * 4) == 0,
                  std::string("[") + mnames[mi] +
                      "] gemm: M=600 as 512+88 bitwise vs solo M=512 / M=88");
        }
        cudaFree(d_x);
        cudaFree(d_y);
    }
    // Fused MLP: E = 512, F = 640.
    {
        constexpr int64_t E = 512, F = 640;
        HostStqMat mgate, mup, mdown;
        mgate.fill_random(F, E, 48, 9610);
        mup.fill_random(F, E, 48, 9611);
        mdown.fill_random(E, F, 48, 9612);
        mgate.upload();
        mup.upload();
        mdown.upload();
        const std::vector<float> x = make_inputs(M, E, 9613);
        float *d_x = nullptr, *d_y = nullptr;
        need_cuda(cudaMalloc(&d_x, x.size() * 4), "split malloc xm");
        need_cuda(cudaMalloc(&d_y, (size_t) M * (size_t) E * 4), "split malloc ym");
        need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "split copy xm");
        const int tid = ref_tid(48, 16);
        for (int mi = 0; mi < 2; ++mi) {
            sk::stq_set_prompt_mode(modes[mi]);
            // split: the two calls into one buffer at their row offsets
            std::vector<float> got((size_t) M * (size_t) E);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, (int) kSplit, sc, st);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) kSplit * (size_t) E, false,
                               d_y + (size_t) kSplit * (size_t) E, E, (int) (M - kSplit), sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync mlp");
            need_cuda(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "split copy mlp");
            // solo, for the bitwise gate
            std::vector<float> ref((size_t) M * (size_t) E);
            std::vector<float> pa((size_t) kSplit * (size_t) E), pb((size_t) (M - kSplit) * (size_t) E);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x, false, d_y, E, (int) kSplit, sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync mlp a");
            need_cuda(cudaMemcpy(pa.data(), d_y, pa.size() * 4, cudaMemcpyDeviceToHost), "split copy mlp a");
            std::memcpy(ref.data(), pa.data(), pa.size() * 4);
            sk::stq_prompt_mlp(mgate.dev(), mup.dev(), mdown.dev(), d_x + (size_t) kSplit * (size_t) E, false, d_y, E,
                               (int) (M - kSplit), sc, st);
            need_cuda(cudaStreamSynchronize(st), "split sync mlp b");
            need_cuda(cudaMemcpy(pb.data(), d_y, pb.size() * 4, cudaMemcpyDeviceToHost), "split copy mlp b");
            std::memcpy(ref.data() + (size_t) kSplit * (size_t) E, pb.data(), pb.size() * 4);
            check(std::memcmp(got.data(), ref.data(), got.size() * 4) == 0,
                  std::string("[") + mnames[mi] +
                      "] mlp: M=600 as 512+88 bitwise vs solo M=512 / M=88");
            // f64 parity on the first 2 rows: h = silu(gate*x) * up*x, then down
            const double tol = mi == 0 ? 2e-3 : 8e-2;
            std::vector<float> g_ref(2 * F), u_ref(2 * F), h_ref(2 * F), y_ref(2 * E);
            cpu::stq_dense_ref_f64(tid, mgate.trellis.data(), mgate.suh.data(), mgate.svh.data(), (int) E, (int) F,
                                   x.data(), (int) E, 2, g_ref.data(), (int) F);
            cpu::stq_dense_ref_f64(tid, mup.trellis.data(), mup.suh.data(), mup.svh.data(), (int) E, (int) F, x.data(),
                                   (int) E, 2, u_ref.data(), (int) F);
            for (size_t i = 0; i < h_ref.size(); ++i)
                h_ref[i] = (float) (((double) g_ref[i] / (1.0 + std::exp(-(double) g_ref[i]))) * (double) u_ref[i]);
            cpu::stq_dense_ref_f64(tid, mdown.trellis.data(), mdown.suh.data(), mdown.svh.data(), (int) F, (int) E,
                                   h_ref.data(), (int) F, 2, y_ref.data(), (int) E);
            const double rel = agg_rel_err(got.data(), y_ref.data(), y_ref.size());
            check(rel < tol, std::string("[") + mnames[mi] +
                                 "] mlp: fused vs CPU f64, first 2 rows (agg_rel=" + std::to_string(rel) + ")");
        }
        cudaFree(d_x);
        cudaFree(d_y);
    }
}

// Decode (T = 1..64, always FP16): every row's bits are independent of T - T = 1..16 against the solo T = 1
// runs - and against the CPU f64 reference.
void test_decode_t_invariance(const sk::StqDecodeScratch& dsc, cudaStream_t st) {
    constexpr int64_t rows = 640, K = 1280;
    HostStqMat m;
    m.fill_random(rows, K, 48, 9700);
    m.upload();
    std::vector<float> x64 = make_inputs(16, K, 9701);
    std::vector<float> x_round;
    const std::vector<uint16_t> x_u16 = to_bf16(x64, x_round);
    uint16_t* d_x = nullptr;
    float* d_y = nullptr;
    need_cuda(cudaMalloc(&d_x, x_u16.size() * 2), "dec malloc x");
    need_cuda(cudaMalloc(&d_y, (size_t) 16 * (size_t) rows * 4), "dec malloc y");
    need_cuda(cudaMemcpy(d_x, x_u16.data(), x_u16.size() * 2, cudaMemcpyHostToDevice), "dec copy x");

    // solo: one row at a time
    std::vector<float> solo((size_t) 16 * (size_t) rows);
    for (int t = 0; t < 16; ++t) {
        sk::stq_dense_gemm(m.dev(), d_x + (size_t) t * (size_t) K, true, d_y, rows, 1, dsc, st);
        need_cuda(cudaStreamSynchronize(st), "dec sync solo");
        need_cuda(cudaMemcpy(solo.data() + (size_t) t * rows, d_y, (size_t) rows * 4, cudaMemcpyDeviceToHost),
                  "dec copy solo");
    }
    bool bits_ok = true;
    int bad_T = 0;
    for (int T = 1; T <= 16; ++T) {
        std::vector<float> yT((size_t) T * (size_t) rows);
        sk::stq_dense_gemm(m.dev(), d_x, true, d_y, rows, T, dsc, st);
        need_cuda(cudaStreamSynchronize(st), "dec sync T");
        need_cuda(cudaMemcpy(yT.data(), d_y, yT.size() * 4, cudaMemcpyDeviceToHost), "dec copy T");
        if (std::memcmp(yT.data(), solo.data(), yT.size() * 4) != 0) {
            bits_ok = false;
            if (!bad_T) bad_T = T;
        }
    }
    check(bits_ok, std::string("decode: bitwise row identity across T=1..16") +
                       (bad_T ? " (first diff at T=" + std::to_string(bad_T) + ")" : ""));
    // f64 parity (BF16 rows in: the reference runs on the rounded values)
    std::vector<float> y2((size_t) 2 * (size_t) rows), y_ref((size_t) 2 * (size_t) rows);
    sk::stq_dense_gemm(m.dev(), d_x, true, d_y, rows, 2, dsc, st);
    need_cuda(cudaStreamSynchronize(st), "dec sync t2");
    need_cuda(cudaMemcpy(y2.data(), d_y, y2.size() * 4, cudaMemcpyDeviceToHost), "dec copy t2");
    cpu::stq_dense_ref_f64(ref_tid(48, 16), m.trellis.data(), m.suh.data(), m.svh.data(), (int) K, (int) rows,
                           x_round.data(), (int) K, 2, y_ref.data(), (int) rows);
    const double rel = agg_rel_err(y2.data(), y_ref.data(), y2.size());
    check(rel < 2e-3, "decode vs CPU f64 (agg_rel=" + std::to_string(rel) + ")");
    cudaFree(d_x);
    cudaFree(d_y);
}

// The shared expert's scalar gate step on its own (shared_expert_apply_gate): g = the FP32 rows' dot with the
// BF16 gate weight, out *= sigmoid(g) - against the FP64 dot reference.
void test_gate(cudaStream_t st) {
    constexpr int64_t N = 2048;
    constexpr int n_tok = 8;
    const std::vector<float> x = make_inputs(n_tok, N, 9800);
    std::vector<float> init((size_t) n_tok * N);
    {
        std::mt19937 rng(9801);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : init) v = nd(rng);
    }
    std::vector<float> gw64((size_t) N);
    {
        std::mt19937 rng(9802);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float& v : gw64) v = nd(rng);
    }
    std::vector<float> gw_round;
    const std::vector<uint16_t> gw = to_bf16(gw64, gw_round);   // the BF16 weight row the kernel reads
    float *d_x = nullptr, *d_out = nullptr, *d_g = nullptr;
    uint16_t* d_gw = nullptr;
    need_cuda(cudaMalloc(&d_x, x.size() * 4), "gate malloc x");
    need_cuda(cudaMalloc(&d_out, init.size() * 4), "gate malloc out");
    need_cuda(cudaMalloc(&d_g, (size_t) n_tok * 4), "gate malloc g");
    need_cuda(cudaMalloc(&d_gw, gw.size() * 2), "gate malloc gw");
    need_cuda(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "gate copy x");
    need_cuda(cudaMemcpy(d_out, init.data(), init.size() * 4, cudaMemcpyHostToDevice), "gate copy out");
    need_cuda(cudaMemcpy(d_gw, gw.data(), gw.size() * 2, cudaMemcpyHostToDevice), "gate copy gw");
    bool ran = true;
    try {
        basalt::kernels::shared_expert_apply_gate(d_x, d_gw, d_g, d_out, N, n_tok, st, nullptr);
    } catch (const std::exception& e) {
        ran = false;
        std::printf("shared_expert_apply_gate threw: %s\n", e.what());
    }
    need_cuda(cudaStreamSynchronize(st), "gate sync");
    std::vector<float> g_got((size_t) n_tok), out_got((size_t) n_tok * N);
    need_cuda(cudaMemcpy(g_got.data(), d_g, g_got.size() * 4, cudaMemcpyDeviceToHost), "gate copy g");
    need_cuda(cudaMemcpy(out_got.data(), d_out, out_got.size() * 4, cudaMemcpyDeviceToHost), "gate copy out");
    // FP64 references: g = the dot of the FP32 rows with the BF16 weight (as floats), out = init * sigmoid(g)
    std::vector<double> g_ref((size_t) n_tok);
    double g_max = 0.0, out_max = 0.0;
    for (int t = 0; t < n_tok; ++t) {
        double s = 0.0;
        for (int64_t i = 0; i < N; ++i) s += (double) x[(size_t) t * N + i] * (double) gw_round[(size_t) i];
        g_ref[(size_t) t] = s;
        g_max = std::max(g_max, std::fabs((double) g_got[(size_t) t] - s));
    }
    for (size_t i = 0; i < out_got.size(); ++i) {
        const int t = (int) (i / (size_t) N);
        const double sig = 1.0 / (1.0 + std::exp(-g_ref[(size_t) t]));
        out_max = std::max(out_max, std::fabs((double) out_got[i] - (double) init[i] * sig));
    }
    check(ran && g_max < 1e-4 && out_max < 1e-4,
          "scalar gate: g and out vs the FP64 reference (max_abs g=" + std::to_string(g_max) + ", out=" +
              std::to_string(out_max) + ")");
    cudaFree(d_x);
    cudaFree(d_out);
    cudaFree(d_g);
    cudaFree(d_gw);
}

// Verifies that dense STQ prefill allocations (yn, stq_out, stq_x, stq_scr) are accounted per card in
// Prefill::bytes_needed, carved inside a borrowed prompt region, and surface retryable "do not fit" errors
// when a requested chunk exceeds a constrained budget while a smaller chunk fits.
void test_prefill_stq_budget_and_retry(cudaStream_t st) {
    using basalt::prefill::Prefill;
    basalt::core::ModelGeometry g;
    g.native_dense = false;
    g.adapter_rank = 0;
    g.dense_stq = true;
    g.dense_stq_max_in = 6144;
    g.dense_stq_max_out = 10240;
    g.dense_stq_max_ff = 640;
    basalt::core::ModelGeometry g_plain = g;
    g_plain.dense_stq = false;
    g_plain.dense_stq_max_in = 0;
    g_plain.dense_stq_max_out = 0;
    g_plain.dense_stq_max_ff = 0;

    basalt::core::SessionState ss;
    basalt::core::QsaState qs;
    qs.max_cells = 4096;
    qs.kv_int8 = true;
    ss.qsa_states = &qs;

    basalt::core::WeightTable wt;
    basalt::core::WeightTableFixture::put(wt, "blk.0.ssm_out.weight", 6144, 2560);
    basalt::core::WeightTableFixture::put(wt, "blk.0.attn_qkv.weight", 2560, 10240);
    basalt::core::WeightTableFixture::put(wt, "blk.0.ffn_gate_shexp.weight", 2560, 640);
    wt.set_stq("blk.0.ssm_out.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);
    wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);
    wt.set_stq("blk.0.ffn_gate_shexp.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);

    const uint64_t need_256_plain = Prefill::bytes_needed(g_plain, ss, 256);
    const uint64_t need_256_stq = Prefill::bytes_needed(g, ss, 256, false, &wt, 0, g.n_layers);
    const uint64_t need_1024_plain = Prefill::bytes_needed(g_plain, ss, 1024);
    const uint64_t need_1024_stq = Prefill::bytes_needed(g, ss, 1024, false, &wt, 0, g.n_layers);
    const uint64_t need_256_c0 = Prefill::bytes_needed(g, ss, 256, false, &wt, 0, 24);
    const uint64_t need_256_c1 = Prefill::bytes_needed(g, ss, 256, false, &wt, 24, 48);

    check(need_256_stq > need_256_plain && need_1024_stq > need_1024_plain && need_1024_stq > need_256_stq,
          "prefill budget: STQ bytes_needed exceeds plain and grows with chunk");
    check(need_256_c0 == need_256_stq && need_256_c1 == need_256_plain,
          "prefill budget: per-card WeightTable scan isolates STQ card from non-STQ split stage");

    // Simulated constrained VRAM budget with 512 MiB headroom (mirrors serve/prompt.cpp own_fits):
    // fits 1024 only without STQ accounting, so accounting for STQ steps down from 1024 to 256.
    constexpr uint64_t kHeadroom = 512ull << 20;
    const uint64_t tight_free = need_1024_plain + kHeadroom;
    int64_t chosen = 0;
    for (int64_t c : {int64_t{1024}, int64_t{512}, int64_t{256}}) {
        if (Prefill::bytes_needed(g, ss, c, false, &wt, 0, g.n_layers) + kHeadroom <= tight_free) {
            chosen = c;
            break;
        }
    }
    check(need_1024_stq + kHeadroom > tight_free && chosen > 0 && chosen < 1024,
          "prefill budget: constrained headroom steps chunk down when STQ buffers push 1024 over budget");

    // Borrowed prompt region sized for 256 tokens (with STQ), too small for 1024 tokens:
    // init(1024) must fail with retryable "do not fit", then reset + init(256) and relayout(256) must succeed.
    void* borrow = nullptr;
    need_cuda(cudaMalloc(&borrow, need_256_stq), "malloc borrowed STQ prompt region");
    Prefill pf;
    std::string err;
    const bool big_ok = pf.init(wt, g, ss, nullptr, nullptr, nullptr, 1024, st, err, borrow, need_256_stq);
    check(!big_ok && err.find("do not fit") != std::string::npos,
          "prefill borrowed retry: 1024 chunk fails with retryable 'do not fit' (" + err + ")");
    pf.reset();
    (void) cudaGetLastError();
    err.clear();
    const bool small_ok = pf.init(wt, g, ss, nullptr, nullptr, nullptr, 256, st, err, borrow, need_256_stq);
    check(small_ok, "prefill borrowed retry: smaller 256 chunk fits same borrowed region (" + err + ")");
    err.clear();
    const bool rel_ok = pf.relayout(256, borrow, need_256_stq, err);
    check(rel_ok, "prefill borrowed relayout: 256 chunk rebinds STQ buffers inside borrowed region");
    err.clear();
    const uint64_t short_bytes = need_256_plain;   // fits plain 256, too small for STQ 256
    const bool rel_short = pf.relayout(256, borrow, short_bytes, err);
    check(!rel_short && err.find("do not fit") != std::string::npos,
          "prefill borrowed relayout: plain-sized borrow rejects STQ 256 with 'do not fit'");
    pf.reset();

    // Split stage [24, 48) with no STQ tensors fits inside the smaller non-STQ borrowed region, while stage [0, 24)
    // with STQ tensors rejects it with retryable "do not fit".
    Prefill pf_c1;
    pf_c1.set_stage(24, 48, nullptr);
    err.clear();
    const bool c1_ok = pf_c1.init(wt, g, ss, nullptr, nullptr, nullptr, 256, st, err, borrow, need_256_c1);
    check(c1_ok, "prefill split stage [24,48): non-STQ card fits plain-sized borrowed region (" + err + ")");
    pf_c1.reset();

    Prefill pf_c0;
    Prefill pf_next;
    pf_c0.set_stage(0, 24, &pf_next);
    err.clear();
    const bool c0_plain_ok = pf_c0.init(wt, g, ss, nullptr, nullptr, nullptr, 256, st, err, borrow, need_256_c1);
    check(!c0_plain_ok && err.find("do not fit") != std::string::npos,
          "prefill split stage [0,24): STQ card rejects plain-sized borrow with 'do not fit'");
    pf_c0.reset();

    cudaFree(borrow);
    ss.qsa_states = nullptr;
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no CUDA device\n");
        return 77;
    }

    sk::stq_dense_prepare_device();
    cudaStream_t st = nullptr;
    need_cuda(cudaStreamCreate(&st), "create stream");

    // the prompt scratch, carved for the path's kStqPromptChunk rows and the widest input / gate-up rows the
    // tests run; the decode scratch for T <= 16 and the decode geometry (K = 2 x 640, out rows 640)
    const sk::StqPromptMode prev_mode = sk::stq_prompt_mode();
    const size_t sc_bytes = sk::stq_prompt_scratch_bytes(512, 6144, 640);
    void* sc_buf = nullptr;
    need_cuda(cudaMalloc(&sc_buf, sc_bytes), "malloc scratch");
    sk::StqPromptScratch sc;
    sk::stq_prompt_scratch_init(sc, sc_buf, 512, 6144, 640);
    const size_t dsc_bytes = sk::stq_decode_scratch_bytes(16, 1280, 640);
    void* dsc_buf = nullptr;
    need_cuda(cudaMalloc(&dsc_buf, dsc_bytes), "malloc decode scratch");
    sk::StqDecodeScratch dsc;
    sk::stq_decode_scratch_init(dsc, dsc_buf, 16, 1280, 640);

    test_gemm_parity(sc, st);
    test_epilogue(st);
    test_h_to_f(st);
    test_chunk_split(sc, st);
    test_decode_t_invariance(dsc, st);
    test_gate(st);
    test_prefill_stq_budget_and_retry(st);

    sk::stq_set_prompt_mode(prev_mode);
    cudaFree(sc_buf);
    cudaFree(dsc_buf);
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}