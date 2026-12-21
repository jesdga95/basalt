// prefill_mmq_relu2_test - mmq::relu2_clamped_quantize (fused squared ReLU with the Mistral 5 soft clamp + MMQ q8_1
// quantization) against two oracles: (1) mmq::quantize applied to the CPU-computed relu2 values, and (2) the decoded
// q8_1 blocks against the CPU reference itself. Covers the three q8_1 scale layouts the down-weight types select
// (IQ2_XXS: D4, IQ1_S: DS4, Q2_K: D2S6), a column count that is not a multiple of the 512-value MMQ row padding
// (4000), the limit <= 0 unclamped form and the clamp itself. Prints a microbench line (microseconds per call,
// GB/s of activations read). Exit 77 without a CUDA device.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

// Mirror of llama.cpp's block_q8_1_mmq (QK8_1_MMQ = 128 values, 128 int8 + 16 bytes of scales/sums).
struct Block {
    union {
        float d4[4];
        __half2 ds4[4];
        __half d2s6[8];
    } u;
    int8_t qs[128];
};
static_assert(sizeof(Block) == 144, "block_q8_1_mmq is 16 + 128 bytes");

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

enum Layout { D4 = 0, DS4 = 1, D2S6 = 2 };

float ref_relu2(float u, float limit) {
    const float r = limit > 0.f ? std::max(limit * std::tanh(u / limit), 0.f) : std::max(u, 0.f);
    return r * r;
}

// Decode MMQ q8_1 blocks to `rows x padded` floats (padded = pad512(n_ff)).
std::vector<float> decode(const std::vector<uint8_t>& buf, int rows, int64_t n_ff, int layout) {
    const int64_t padded = pad512(n_ff), nblocks = padded / 128;
    const Block* blocks = reinterpret_cast<const Block*>(buf.data());
    std::vector<float> out((size_t) rows * (size_t) padded, 0.f);
    for (int r = 0; r < rows; ++r) {
        for (int64_t kb = 0; kb < nblocks; ++kb) {
            const Block& blk = blocks[kb * rows + r];
            for (int i = 0; i < 128; ++i) {
                const int sub = i / 32;
                float d;
                if (layout == D4) d = blk.u.d4[sub];
                else if (layout == DS4) d = __half2float(__low2half(blk.u.ds4[sub]));
                else d = __half2float(blk.u.d2s6[sub < 2 ? 0 : 1]);
                out[(size_t) r * (size_t) padded + (size_t) kb * 128 + (size_t) i] = d * (float) blk.qs[i];
            }
        }
    }
    return out;
}

struct Result {
    double rel_rms_ref = 0, rel_rms_quant = 0;
    float max_abs_diff_ref = 0;
    bool padding_zero = true;
};

Result run_case(ggml_type t, int layout, int rows, int64_t n_ff, float limit, std::mt19937& rng) {
    const int64_t padded = pad512(n_ff);
    std::vector<float> x((size_t) rows * (size_t) n_ff);
    std::normal_distribution<float> nd(0.f, 12.f);
    for (float& v : x) v = nd(rng);

    std::vector<float> xref((size_t) rows * (size_t) n_ff);
    for (size_t i = 0; i < x.size(); ++i) xref[i] = ref_relu2(x[i], limit);

    const size_t qbytes = basalt::prefill::mmq::q8_bytes(rows, n_ff);
    Dev dx(x.size() * 4), dxref(xref.size() * 4), dqfused(qbytes), dqref(qbytes);
    ck(cudaMemset(dqfused.p, 0, qbytes), "memset fused");
    ck(cudaMemset(dqref.p, 0, qbytes), "memset ref");
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(dxref.p, xref.data(), xref.size() * 4, cudaMemcpyHostToDevice), "xref");

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    basalt::prefill::mmq::relu2_clamped_quantize((const float*) dx.p, dqfused.p, (int) t, rows, n_ff, limit, st);
    basalt::prefill::mmq::quantize((const float*) dxref.p, nullptr, dqref.p, (int) t, n_ff, n_ff, rows, st);
    ck(cudaStreamSynchronize(st), "sync");

    std::vector<uint8_t> fused(qbytes), refq(qbytes);
    ck(cudaMemcpy(fused.data(), dqfused.p, qbytes, cudaMemcpyDeviceToHost), "fused");
    ck(cudaMemcpy(refq.data(), dqref.p, qbytes, cudaMemcpyDeviceToHost), "ref");

    const std::vector<float> yf = decode(fused, rows, n_ff, layout);
    const std::vector<float> yr = decode(refq, rows, n_ff, layout);

    Result res;
    double num = 0, den = 0, numq = 0, denq = 0;
    for (int r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < padded; ++c) {
            const size_t idx = (size_t) r * (size_t) padded + (size_t) c;
            const double b = c < n_ff ? (double) xref[(size_t) r * (size_t) n_ff + (size_t) c] : 0.0;
            const double a = yf[idx];
            const double d = a - b;
            num += d * d;
            den += b * b;
            res.max_abs_diff_ref = std::max(res.max_abs_diff_ref, (float) std::fabs(d));
            const double dq = (double) yf[idx] - (double) yr[idx];
            numq += dq * dq;
            denq += (double) yr[idx] * (double) yr[idx];
            if (c >= n_ff) {
                const int64_t kb = c / 128, i = c % 128;
                const Block& blk = reinterpret_cast<const Block*>(fused.data())[kb * rows + r];
                if (blk.qs[i] != 0) res.padding_zero = false;
            }
        }
    }
    res.rel_rms_ref = std::sqrt(num / std::max(den, 1e-30));
    res.rel_rms_quant = std::sqrt(numq / std::max(denq, 1e-30));
    ck(cudaStreamDestroy(st), "destroy");
    return res;
}

void microbench(ggml_type t, int rows, int64_t n_ff) {
    const size_t qbytes = basalt::prefill::mmq::q8_bytes(rows, n_ff);
    std::vector<float> x((size_t) rows * (size_t) n_ff, 1.0f);
    Dev dx(x.size() * 4), dq(qbytes);
    ck(cudaMemcpy(dx.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "stream");
    basalt::prefill::mmq::relu2_clamped_quantize((const float*) dx.p, dq.p, (int) t, rows, n_ff, 16.f, st);
    ck(cudaStreamSynchronize(st), "warm");
    const int reps = 200;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, st);
    for (int i = 0; i < reps; ++i)
        basalt::prefill::mmq::relu2_clamped_quantize((const float*) dx.p, dq.p, (int) t, rows, n_ff, 16.f, st);
    cudaEventRecord(e1, st);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    const double us = 1e3 * ms / reps;
    const double read_bytes = (double) rows * (double) n_ff * 4.0;
    const double write_bytes = (double) rows * (double) pad512(n_ff) * (144.0 / 128.0);
    std::printf("microbench relu2_clamped_quantize %d x %lld (%s): %.1f us/call, %.0f GB/s (%.1f MB read + %.1f MB write)\n",
                rows, (long long) n_ff, ggml_type_name(t), us, (read_bytes + write_bytes) / (us * 1e-6) / 1e9,
                read_bytes / 1e6, write_bytes / 1e6);
    cudaStreamDestroy(st);
}

}  // namespace

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::built() || !mmq::supported(GGML_TYPE_IQ2_XXS) || !mmq::supported(GGML_TYPE_IQ1_S) ||
        !mmq::supported(GGML_TYPE_Q2_K)) {
        std::printf("MMQ does not cover IQ2_XXS / IQ1_S / Q2_K in this build\n");
        return 1;
    }
    std::mt19937 rng(11);
    bool ok = true;
    struct Case {
        ggml_type t;
        int layout;
        const char* name;
    };
    for (const Case& c : {Case{GGML_TYPE_IQ2_XXS, D4, "IQ2_XXS/D4"}, Case{GGML_TYPE_IQ1_S, DS4, "IQ1_S/DS4"},
                          Case{GGML_TYPE_Q2_K, D2S6, "Q2_K/D2S6"}}) {
        for (float limit : {16.0f, 0.0f}) {
            for (int64_t n_ff : {4096, 4000}) {
                const Result r = run_case(c.t, c.layout, 37, n_ff, limit, rng);
                // q8_1 keeps a scale per 32 values and int8 codes: ~5-8e-3 relative RMS is the format's own rounding.
                // Against mmq::quantize the unclamped form is bitwise (0.00e+00); the clamped form differs only where
                // tanhf on the GPU and tanh on the CPU round a value across an int8 boundary (~3e-4).
                const bool pass = r.rel_rms_ref < 2e-2 && r.rel_rms_quant < 1e-3 && r.padding_zero;
                ok = ok && pass;
                std::printf("%s n_ff=%lld limit=%.0f: rel RMS vs CPU ref %.2e (max abs %.3f), vs mmq::quantize %.2e, "
                            "padding %s  %s\n",
                            c.name, (long long) n_ff, limit, r.rel_rms_ref, r.max_abs_diff_ref, r.rel_rms_quant,
                            r.padding_zero ? "zero" : "NONZERO", pass ? "ok" : "FAIL");
            }
        }
    }
    microbench(GGML_TYPE_IQ2_XXS, 128, 4096);
    return ok ? 0 : 1;
}
