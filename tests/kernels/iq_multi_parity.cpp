// tests/kernels/iq_multi_parity.cpp - the IQ kernels that decode each weight part once for every
// column / entry, against the older kernels that decode it again per column.  Synthetic blocks, no model.
//
//     build/iq_multi_parity            the checks (a ctest; needs the GPU)
//     build/iq_multi_parity --bench    the checks, then old/new timings of both paths
//
// (1) iq_mmvq, every format it takes, ncols 1..8 and 11 (the > 8 split): the new output must be BITWISE equal to
//     the old one (iq_set_old_kernels), and within float rounding of a double reference built from the GPU's own
//     dequantizer (validated against gguf-py by iq_parity) and the dequantized q8_1 activations - a gross-error
//     guard, not the contract.
// (2) native_expert_grouped, every gate/up format with the down formats: groups of 0..11 entries (more than a pass
//     of GRP_NC), unused grid rows (cap_groups > groups), scattered destinations; bitwise, new vs old, the rows it
//     must not write included.  The UD file's down formats (MXFP4, IQ3_S) at its real 5120 x 2304 also run
//     against a double reference of the whole expert: dequantized weights, the kernel's own q8_1-rounded
//     activations, SwiGLU and its q8_1 rounding redone on the host.
//
// NVFP4 blocks come in three scale profiles (narrow; pack-like block values with 2e-5..2e-4 tails; pack-like with scale
// bytes 0x7F, 0xFF, bit 7 set, 0 and subnormals), all of which every path must decode alike.
//
// MXFP4 blocks take E8M0 scale bytes in the packs' range (118..123), and the double reference dequantizes its
// down weights with basalt::dequantize_mxfp4.  Its GPU dequantizer is also checked bitwise against that host port
// at the E8M0 exponent edges.
//
// Random bytes are valid codes for every format here (all grid indices are in range); only the fp16 block scales
// are set, small enough that the grouped path's SwiGLU output keeps a finite fp16 q8_1 scale.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "iq_multi_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 5: return "Q4_0";
        case 6: return "Q5_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 19: return "IQ1_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 30: return "Q2_K";
        case 42: return "Q2_0";
        case 40: return "NVFP4";
        case 39: return "MXFP4";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 5 || t == 6 || t == 20 || t == 7 || t == 8 || t == 39 ? 32 : t == 42 || t == 40 ? 64 : 256; }
// A UE4M3 sub-block scale byte.  Profile 0: exponent 1..4 (small blocks).  Profile 1: exponent 6..14, block values in
// the hundreds as the packs' are (their tails are 1e-5..1e-4).  Profile 2: profile 1 with the odd bytes mixed in: 0x7F
// (the NaN code, decoded as 0), the sign bit set (ignored), zero and subnormals.
uint8_t nvfp4_scale_byte(int prof, std::mt19937& rng) {
    if (prof == 0) return (uint8_t) (((1 + rng() % 4) << 3) | (rng() & 7));
    const uint8_t v = (uint8_t) (((6 + rng() % 9) << 3) | (rng() & 7));
    if (prof == 1) return v;
    switch (rng() % 8) {
        case 0: return 0x7F;
        case 1: return (uint8_t) (v | 0x80);
        case 2: return 0xFF;
        case 3: return 0x00;
        case 4: return (uint8_t) (rng() & 7);   // subnormal
        default: return v;
    }
}
// The FP32 tail scale: profile 0 in 0.5 .. 2, else log-uniform in 2e-5 .. 2e-4 (what the packs carry).
float nvfp4_tail_scale(int prof, std::mt19937& rng) {
    if (prof == 0) return std::uniform_real_distribution<float>(0.5f, 2.0f)(rng);
    return 2e-5f * std::exp(std::uniform_real_distribution<float>(0.0f, std::log(10.0f))(rng));
}
// The NVFP4 scale profile of the blob being made (-1: a random one per matrix)
int g_nv_profile = -1;
// NVFP4 experts end in {s_gate, s_up, s_down, 0}: FP32 scales
void append_nvfp4_tail(std::vector<uint8_t>& b, std::mt19937& rng) {
    const int prof = g_nv_profile >= 0 ? g_nv_profile : 0;
    const float t[4] = {nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), nvfp4_tail_scale(prof, rng), 0.0f};
    const uint8_t* p = (const uint8_t*) t;
    b.insert(b.end(), p, p + sizeof t);
}

// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 3);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 39) {
            w[o] = (uint8_t) (118 + rng() % 6);   // MXFP4: an E8M0 scale byte, 2^-10 .. 2^-5 like the packs'
        } else if (t == 40) {
            // NVFP4: four UE4M3 sub-block scales (profiles in nvfp4_scale_byte)
            const int prof = g_nv_profile >= 0 ? g_nv_profile : (int) (rng() % 3);
            for (int j = 0; j < 4; ++j) w[o + j] = nvfp4_scale_byte(prof, rng);
        } else if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of the four scale words (bytes 48..55); nibble 3 carries the
            // sign and the exponent's top bits: 0x1 / 0x2 (or 0x9 / 0xA) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) == 0 ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 10) {
            // Q2_K: the fp16 {d, dmin} pair is the LAST four bytes of the 84-byte block
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + bs - 4 + 2 * j], &h, 2);
            }
        } else if (t == 11) {
            // Q3_K: the fp16 d is the LAST two bytes of the 110-byte block
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + bs - 2], &h, 2);
        } else if (t == 12 || t == 13 || t == 7) {
            // K-quants and Q5_1: two fp16 scales {d, dmin} / {d, m}, small so SwiGLU keeps a finite fp16 q8_1 scale
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + 2 * j], &h, 2);
            }
        } else if (t == 14) {
            // Q6_K: the fp16 scale d is the LAST two bytes of the 210-byte block (bytes 0..1 are ql data)
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + bs - 2], &h, 2);
        } else {
            const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | (ex(rng) << 10) | man(rng));   // 2^-13 .. 2^-6
            std::memcpy(&w[o], &h, 2);
        }
    }
    return w;
}

std::vector<float> random_x(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = nd(rng);
    return x;
}

// The MXFP4 down rows' weights for the double reference: basalt::dequantize_mxfp4 (the host port of ggml's
// dequantize_row_mxfp4 the CPU tier uses), one 17-byte block at a time
std::vector<float> mxfp4_dequant_host(const uint8_t* w, int64_t rows, int64_t n) {
    std::vector<float> v((size_t) rows * n);
    for (int64_t b = 0; b < rows * (n / 32); ++b)
        basalt::dequantize_mxfp4(w + (size_t) b * 17, v.data() + (size_t) b * 32);
    return v;
}

// The GPU MXFP4 dequantizer against the host port at the E8M0 exponent edges: blocks whose scale byte takes each
// of 0, 1, 2, 3, 127, 128, 253, 254, 255 (the denormal codes, the unit scale and the top of the range, where 255
// decodes to the largest finite fp32, 2^127, in both), several blocks each with random 4-bit codes, compared bitwise.
void check_mxfp4_edge_scales(cudaStream_t s, std::mt19937& rng) {
    const uint8_t exps[] = {0, 1, 2, 3, 127, 128, 253, 254, 255};
    const int per = 8, n_blocks = (int) (sizeof exps / sizeof *exps) * per;
    std::vector<uint8_t> w((size_t) n_blocks * 17);
    std::uniform_int_distribution<int> byte(0, 255);
    for (int b = 0; b < n_blocks; ++b) {
        w[(size_t) b * 17] = exps[b / per];
        for (int j = 1; j < 17; ++j) w[(size_t) b * 17 + j] = (uint8_t) byte(rng);
    }
    const int64_t n = (int64_t) n_blocks * 32;
    uint8_t* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "edge w");
    float* dwf = dalloc<float>((size_t) n);
    k::iq_dequant_f32(39, dw, n, dwf, s);
    ck(cudaStreamSynchronize(s), "edge dequant");
    std::vector<float> got((size_t) n);
    ck(cudaMemcpy(got.data(), dwf, got.size() * 4, cudaMemcpyDeviceToHost), "edge got");
    const auto want = mxfp4_dequant_host(w.data(), 1, n);
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
    std::printf("MXFP4    E8M0 edge exponents 0,1,2,3,127,128,253,254,255: GPU dequantizer vs host port: %zu of %zu "
                "values differ\n", diff, got.size());
    if (diff != 0) ++g_fail;
    cudaFree(dw);
    cudaFree(dwf);
}

// q8_1 blocks (fp16 scale, fp16 sum, 32 int8) back to floats
std::vector<double> dequant_q8_1(const std::vector<uint8_t>& q, size_t n) {
    std::vector<double> v(n);
    for (size_t b = 0; b < n / 32; ++b) {
        uint16_t dh;
        std::memcpy(&dh, &q[b * 36], 2);
        const double d = k::f32_from_f16(dh);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = d * (int8_t) q[b * 36 + 4 + i];
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ (1) iq_mmvq
void check_mmvq(int t, int n_in, int n_out, cudaStream_t s, std::mt19937& rng) {
    const auto w = random_rows(t, n_out, n_in, rng);
    uint8_t* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
    // the double reference's weights: the GPU dequantizer (iq_parity checks it against gguf-py)
    float* dwf = dalloc<float>((size_t) n_out * n_in);
    k::iq_dequant_f32(t, dw, (int64_t) n_out * n_in, dwf, s);
    std::vector<float> wf((size_t) n_out * n_in);
    ck(cudaMemcpy(wf.data(), dwf, wf.size() * 4, cudaMemcpyDeviceToHost), "wf");
    const int max_cols = 11;
    const auto x = random_x((size_t) max_cols * n_in, rng);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_bytes = (size_t) max_cols * (n_in / 32) * 36;
    uint8_t* dxq = dalloc<uint8_t>(xq_bytes);
    k::quantize_q8_1_rows(dx, max_cols, n_in, dxq, s);
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const auto xd = dequant_q8_1(xq, (size_t) max_cols * n_in);
    float* dy_old = dalloc<float>((size_t) max_cols * n_out);
    float* dy_new = dalloc<float>((size_t) max_cols * n_out);
    std::vector<float> y_old((size_t) max_cols * n_out), y_new(y_old.size());
    const int cols[] = {1, 2, 3, 4, 5, 6, 7, 8, 11};
    int bad = 0;
    double worst = 0.0;
    for (int nc : cols) {
        ck(cudaMemset(dy_old, 0xFF, y_old.size() * 4), "memset");
        ck(cudaMemset(dy_new, 0xFF, y_new.size() * 4), "memset");
        k::iq_set_old_kernels(true);
        k::iq_mmvq(t, dw, dxq, dy_old, n_in, n_out, nc, s);
        k::iq_set_old_kernels(false);
        k::iq_mmvq(t, dw, dxq, dy_new, n_in, n_out, nc, s);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y_old.data(), dy_old, y_old.size() * 4, cudaMemcpyDeviceToHost), "y_old");
        ck(cudaMemcpy(y_new.data(), dy_new, y_new.size() * 4, cudaMemcpyDeviceToHost), "y_new");
        size_t diff = 0;
        for (size_t i = 0; i < y_old.size(); ++i) diff += std::memcmp(&y_old[i], &y_new[i], 4) != 0;
        double num = 0, den = 0;
        bool finite = true;
        for (int c = 0; c < nc; ++c)
            for (int r = 0; r < n_out; ++r) {
                double acc = 0;
                for (int i = 0; i < n_in; ++i) acc += (double) wf[(size_t) r * n_in + i] * xd[(size_t) c * n_in + i];
                const float g = y_new[(size_t) c * n_out + r];
                finite = finite && std::isfinite(g);
                num += std::fabs(g - acc);
                den += std::fabs(acc);
            }
        const double rel = num / (den + 1e-30);
        worst = std::max(worst, rel);
        if (diff != 0 || !finite || !(rel < 1e-2)) {
            std::printf("  %-8s %5d x %5d  ncols %2d: %zu outputs differ from the old kernel, ref rel %.2e%s  FAIL\n",
                        name_of(t), n_out, n_in, nc, diff, rel, finite ? "" : ", non-finite");
            ++bad;
        }
    }
    std::printf("%-8s type %2d  %5d x %5d  iq_mmvq ncols 1..8, 11: %s (ref rel <= %.2e)\n", name_of(t), t, n_out, n_in,
                bad ? "FAIL" : "bitwise equal to the old kernel", worst);
    g_fail += bad;
    cudaFree(dw); cudaFree(dwf); cudaFree(dx); cudaFree(dxq); cudaFree(dy_old); cudaFree(dy_new);
}

#include "iq_multi_grouped_cases.inc"
// ------------------------------------------------------------------------------------------------ --bench
float time_ms(cudaStream_t s, int it, const auto& fn) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    fn();
    cudaEventRecord(e0, s);
    for (int i = 0; i < it; ++i) fn();
    cudaEventRecord(e1, s);
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / it;
}

// ------------------------------------------------------------------------------------------------ --diag-residency
// Cache-residency A/B at a FIXED shape: same m, n, cols, launch geometry. One weight buffer fits in the 48 MB L2;
// rotating through nbuf buffers whose combined footprint exceeds L2 forces DRAM streaming. If the rotating run
// drops toward the large-K numbers, the K=4096-vs-large-K gap is cache residency, not loop length or decode.
void diag_residency(cudaStream_t s, std::mt19937& rng) {
    const int cols = 16, it = 24;
    for (int ty : {12, 21}) {   // Q4_K, IQ3_S
        const int m = 6656, n = 4096, nbuf = 8;
        const auto w0 = random_rows(ty, m, n, rng);
        std::vector<uint8_t*> dw(nbuf);
        for (int b = 0; b < nbuf; ++b) {
            const auto w = random_rows(ty, m, n, rng);
            dw[b] = dalloc<uint8_t>(w.size());
            ck(cudaMemcpy(dw[b], w.data(), w.size(), cudaMemcpyHostToDevice), "residency weights");
        }
        auto x = random_x((size_t) cols * n, rng);
        for (float& v : x) v *= 0.125f;
        auto* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "residency activations");
        const size_t stride = (size_t) (n / 32) * 36;
        auto* q = dalloc<uint8_t>(cols * stride);
        k::quantize_q8_1_rows(dx, cols, n, q, s);
        auto* out = dalloc<float>((size_t) m * cols);
        auto single = [&] { k::iq_mmvq(ty, dw[0], q, out, n, m, cols, s, true); };
        int idx = 0;
        auto rotate = [&] { k::iq_mmvq(ty, dw[idx++ % nbuf], q, out, n, m, cols, s, true); };
        const float s1 = time_ms(s, it, single), s2 = time_ms(s, it, single);
        const float r1 = time_ms(s, it, rotate), r2 = time_ms(s, it, rotate);
        std::printf("residency %s M=%d K=%d nbuf=%d (%.1f MiB each): single %.4f/%.4f ms -> %.0f GB/s | rotate %.4f/%.4f ms -> %.0f GB/s\n",
                    name_of(ty), m, n, nbuf, (double) w0.size() / 1048576.0, s1, s2, (double) w0.size() / (0.5f * (s1 + s2) * 1e6),
                    r1, r2, (double) w0.size() / (0.5f * (r1 + r2) * 1e6));
        for (auto* p : dw) cudaFree(p);
        cudaFree(out); cudaFree(q); cudaFree(dx);
    }
    // Clean large-K re-measure on an idle GPU (the numbers behind the L2-vs-DRAM comparison).
    for (int ty : {12, 21}) {
        const int m = 6656, n = 19968;
        const auto w = random_rows(ty, m, n, rng);
        auto* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "large-K weights");
        auto x = random_x((size_t) cols * n, rng);
        for (float& v : x) v *= 0.125f;
        auto* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "large-K activations");
        const size_t stride = (size_t) (n / 32) * 36;
        auto* q = dalloc<uint8_t>(cols * stride);
        k::quantize_q8_1_rows(dx, cols, n, q, s);
        auto* out = dalloc<float>((size_t) m * cols);
        auto mma = [&] { k::iq_mmvq(ty, dw, q, out, n, m, cols, s, true); };
        const float b1 = time_ms(s, it, mma), b2 = time_ms(s, it, mma);
        std::printf("large-K %s M=%d K=%d (%.1f MiB): %.4f/%.4f ms -> %.0f GB/s\n", name_of(ty), m, n,
                    (double) w.size() / 1048576.0, b1, b2, (double) w.size() / (0.5f * (b1 + b2) * 1e6));
        cudaFree(dw); cudaFree(out); cudaFree(q); cudaFree(dx);
    }
}

// ------------------------------------------------------------------------------------------------ --diag-ncu
// NCU target: ONLY the Large-K 16-column MMA calls (M=6656, K=19968), warmup + 4 launches each,
// no graph capture, so --launch-count captures the real spec shape. No parity checks. Types:
// Q4_K (control), IQ3_S, IQ3_XXS, IQ2_XS, IQ2_S, IQ2_XXS, IQ1_S, IQ1_M.
void diag_ncu(cudaStream_t s, std::mt19937& rng) {
    const int cols = 16;
    for (int ty : {12, 21, 18, 17, 22, 16, 19, 29}) {
        const int m = 6656, n = 19968;
        const auto w = random_rows(ty, m, n, rng);
        auto* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "ncu weights");
        auto x = random_x((size_t) cols * n, rng);
        for (float& v : x) v *= 0.125f;
        auto* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ncu activations");
        const size_t stride = (size_t) (n / 32) * 36;
        auto* q = dalloc<uint8_t>(cols * stride);
        k::quantize_q8_1_rows(dx, cols, n, q, s);
        auto* out = dalloc<float>((size_t) m * cols);
        auto mma = [&] { k::iq_mmvq(ty, dw, q, out, n, m, cols, s, true); };
        mma();  // warmup
        for (int i = 0; i < 4; ++i) mma();
        ck(cudaStreamSynchronize(s), "ncu synchronize");
        std::printf("diag-ncu %s M=%d K=%d done\n", name_of(ty), m, n);
        cudaFree(dw); cudaFree(out); cudaFree(q); cudaFree(dx);
    }
}

// ------------------------------------------------------------------------------------------------ --diag-ablate
// Decode-cost ablation at the Large-K 16-column shape for every grid-LUT type (plus Q4_K as a non-grid
// control). Run the same binary built WITHOUT -DBASALT_ABLATE_DECODE (baseline) and WITH it (every decode
// function's loads stubbed with address-derived dummy values, outputs preserved): the GB/s ratio measures
// what the decode loads cost each type. Requires an idle GPU; prints ms + GB/s per type.
void diag_ablate(cudaStream_t s, std::mt19937& rng) {
    const int cols = 16, it = 24;
    for (int ty : {12, 21, 18, 17, 22, 16, 19, 29}) {
        const int m = 6656, n = 19968;
        const auto w = random_rows(ty, m, n, rng);
        auto* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "ablate weights");
        auto x = random_x((size_t) cols * n, rng);
        for (float& v : x) v *= 0.125f;
        auto* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "ablate activations");
        const size_t stride = (size_t) (n / 32) * 36;
        auto* q = dalloc<uint8_t>(cols * stride);
        k::quantize_q8_1_rows(dx, cols, n, q, s);
        auto* out = dalloc<float>((size_t) m * cols);
        auto mma = [&] { k::iq_mmvq(ty, dw, q, out, n, m, cols, s, true); };
        const float b1 = time_ms(s, it, mma), b2 = time_ms(s, it, mma);
        std::printf("ablate %s M=%d K=%d (%.1f MiB): %.4f/%.4f ms -> %.0f GB/s\n", name_of(ty), m, n,
                    (double) w.size() / 1048576.0, b1, b2, (double) w.size() / (0.5f * (b1 + b2) * 1e6));
        cudaFree(dw); cudaFree(out); cudaFree(q); cudaFree(dx);
    }
}

// ------------------------------------------------------------------------------------------------ --diag-mt2
// All-rows double-reference check for IQ3_S at M=2560 K=1024, ncols=16 (MT=2, NT=2): the prefetch
// path (m3_decode_complete on mt == 1, h == 0, rows 16..23 of each 32-row tile) is invisible to
// check_muse_mma's 8-row sample, so verify every row here.
void diag_mt2(cudaStream_t s, std::mt19937& rng) {
    const int ty = 21, m = 2560, n = 1024, cols = 16;
    const auto w = random_rows(ty, m, n, rng);
    auto* dw = dalloc<uint8_t>(w.size());
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "mt2 weights");
    auto x = random_x((size_t) cols * n, rng);
    for (float& v : x) v *= 0.125f;
    auto* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "mt2 activations");
    const size_t stride = (size_t) (n / 32) * 36;
    auto* q = dalloc<uint8_t>(cols * stride);
    k::quantize_q8_1_rows(dx, cols, n, q, s);
    auto* out = dalloc<float>((size_t) m * cols);
    const auto before = k::iq_mmvq_mma_launches();
    k::iq_mmvq(ty, dw, q, out, n, m, cols, s, true);
    ck(cudaStreamSynchronize(s), "mt2 synchronize");
    std::printf("mt2 dispatched=%d (launches +%ld)\n", k::iq_mmvq_mma_launches() == before + 1,
                (long) (k::iq_mmvq_mma_launches() - before));
    auto* deq = dalloc<float>((size_t) m * n);
    k::iq_dequant_f32(ty, dw, (int64_t) m * n, deq, s);
    std::vector<float> weights((size_t) m * n);
    std::vector<uint8_t> activations(cols * stride);
    std::vector<float> got((size_t) m * cols);
    ck(cudaMemcpyAsync(weights.data(), deq, weights.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "mt2 dequant");
    ck(cudaMemcpyAsync(activations.data(), q, activations.size(), cudaMemcpyDeviceToHost, s), "mt2 q8");
    ck(cudaMemcpyAsync(got.data(), out, got.size() * sizeof(float), cudaMemcpyDeviceToHost, s), "mt2 output");
    ck(cudaStreamSynchronize(s), "mt2 readback");
    const auto xq = dequant_q8_1(activations, (size_t) cols * n);
    double cpu_abs = 0.0, cpu_rel = 0.0, peak = 0.0;
    for (float v : got) peak = std::max(peak, std::abs((double) v));
    for (int c = 0; c < cols; ++c)
        for (int r = 0; r < m; ++r) {
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += weights[(size_t) r * n + i] * xq[(size_t) c * n + i];
            const double err = std::abs(sum - got[(size_t) c * m + r]);
            cpu_abs = std::max(cpu_abs, err);
            cpu_rel = std::max(cpu_rel, err / std::max(0.01, std::abs(sum)));
        }
    const bool ok = cpu_abs < std::max(0.002, peak * 0.004);
    std::printf("diag-mt2 IQ3_S M=%d K=%d n=%d all-rows double_abs=%.7g double_rel=%.7g peak=%.4g %s\n",
                m, n, cols, cpu_abs, cpu_rel, peak, ok ? "PASS" : "FAIL");
    if (!ok) ++g_fail;
    cudaFree(deq); cudaFree(out); cudaFree(q); cudaFree(dx); cudaFree(dw);
}

#include "iq_multi_muse.hpp"

void bench(cudaStream_t s, std::mt19937& rng) {
    std::printf("\n--bench: microseconds per call, old (per-column decode) / new (decode once), idle GPU assumed\n");
    const int n_in = 2560, n_out = 8192, it = 200;
    for (int t : {16, 17, 18, 21, 22, 29, 12, 13, 7, 8}) {
        const auto w = random_rows(t, n_out, n_in, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * n_in, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (n_in / 32) * 36);
        k::quantize_q8_1_rows(dx, 8, n_in, dxq, s);
        float* dy = dalloc<float>((size_t) 8 * n_out);
        std::printf("%-8s iq_mmvq %d x %d:", name_of(t), n_out, n_in);
        for (int nc = 1; nc <= 8; ++nc) {
            float us[2];
            for (int old = 1; old >= 0; --old) {
                k::iq_set_old_kernels(old != 0);
                us[old] = 1e3f * time_ms(s, it, [&] { k::iq_mmvq(t, dw, dxq, dy, n_in, n_out, nc, s); });
            }
            std::printf("  %d: %.1f/%.1f", nc, us[1], us[0]);
        }
        std::printf("\n");
        k::iq_set_old_kernels(false);
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy);
    }
    // the verify window's shape: 2560 x 640 experts, 16 groups of m entries each
    // (GB/s: the 16 experts' bytes once per call, at the new kernel's time)
    for (auto [gu, dt] : {std::pair<int, int>{16, 42}, {17, 42}, {18, 42}, {21, 42}, {22, 42}, {29, 42}, {40, 40},
                          {12, 7}, {12, 8}, {13, 8}, {8, 8}, {21, 8}, {23, 8}}) {   // NVFP4, Q4_K_XL and Q8_0 pairs
        std::printf("%-8s/%-5s grouped, 16 groups of m entries:", name_of(gu), name_of(dt));
        std::string gbs;
        for (int m : {1, 2, 3, 4, 8}) {
            Grouped G(gu, dt, 2560, 640, std::vector<int>(16, m), 8, rng);
            float us[2];
            for (int old = 1; old >= 0; --old)
                us[old] = 1e3f * time_ms(s, 50, [&] { G.run(old != 0, s); });
            std::printf("  m=%d: %.1f/%.1f", m, us[1], us[0]);
            char b[32];
            std::snprintf(b, sizeof b, " %.0f", 16.0 * (double) G.L.bytes / (us[0] * 1e3));
            gbs += b;
        }
        std::printf("   GB/s (new):%s\n", gbs.c_str());
    }
    std::printf("NVFP4 grouped, 16 groups of m entries, 2816 x 704:");
    for (int m : {1, 2, 3, 4, 8}) {
        Grouped G(40, 40, 2816, 704, std::vector<int>(16, m), 8, rng);
        float us[2];
        for (int old = 1; old >= 0; --old)
            us[old] = 1e3f * time_ms(s, 50, [&] { G.run(old != 0, s); });
        std::printf("  m=%d: %.1f/%.1f (%.0f GB/s)", m, us[1], us[0], 16.0 * (double) G.L.bytes / (us[0] * 1e3));
    }
    std::printf("\n");
    // the UD file's real expert pairs at its real shape 5120 x 2304 (GB/s as in the loop above)
    for (auto [gu, dt] : {std::pair<int, int>{16, 39}, {17, 39}, {22, 39}, {18, 21}}) {
        std::printf("%-8s/%-5s grouped, 16 groups of m entries, 5120 x 2304:", name_of(gu), name_of(dt));
        std::string gbs;
        for (int m : {1, 2, 3, 4, 8}) {
            Grouped G(gu, dt, 5120, 2304, std::vector<int>(16, m), 8, rng);
            float us[2];
            for (int old = 1; old >= 0; --old)
                us[old] = 1e3f * time_ms(s, 50, [&] { G.run(old != 0, s); });
            std::printf("  m=%d: %.1f/%.1f", m, us[1], us[0]);
            char b[32];
            std::snprintf(b, sizeof b, " %.0f", 16.0 * (double) G.L.bytes / (us[0] * 1e3));
            gbs += b;
        }
        std::printf("   GB/s (new):%s\n", gbs.c_str());
    }
}

// both q8_1 activation quantizers (quantize_q8_1_rows and native_quantize_q8_1) against a host transcription
// of the formula: every finite block bit for bit; a block whose sum (or scale) overflows fp16 is stored
// finite (the largest half, its sign), with its values in the int8 range.
void check_q8_1_finite(cudaStream_t s, std::mt19937& rng) {
    const int n = 2560, rows = 3, nb = n / 32;
    std::vector<float> x = random_x((size_t) rows * n, rng);
    for (int i = 0; i < 32; ++i) x[(size_t) 5 * 32 + i] = 3000.0f;                  // sum 96,000: overflowed
    for (int i = 0; i < 32; ++i) x[(size_t) 9 * 32 + i] = i == 3 ? -70000.0f : 0.5f;   // sum -69,984.5
    for (int i = 0; i < 32; ++i) x[(size_t) 13 * 32 + i] = 2000.0f + i;            // sum 64,496: finite, kept
    x[(size_t) n + 40] = 2.0e7f;                                                    // amax / 127 overflowed too
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    uint8_t* dq = dalloc<uint8_t>((size_t) rows * nb * 36);
    for (int path = 0; path < 2; ++path) {
        if (path == 0) k::quantize_q8_1_rows(dx, rows, n, dq, s);
        else k::native_quantize_q8_1(dx, dq, n, rows, s);
        ck(cudaStreamSynchronize(s), "quantize");
        std::vector<uint8_t> got((size_t) rows * nb * 36);
        ck(cudaMemcpy(got.data(), dq, got.size(), cudaMemcpyDeviceToHost), "q");
        int same = 0, clamped = 0, bad = 0;
        for (int b = 0; b < rows * nb; ++b) {
            const float* v = x.data() + (size_t) b * 32;
            float lane[32], amax = 0.0f;
            for (int i = 0; i < 32; ++i) { lane[i] = v[i]; amax = std::max(amax, std::fabs(v[i])); }
            for (int o = 16; o > 0; o >>= 1) {   // the warp's butterfly: every lane ends with the same sum
                float nx[32];
                for (int i = 0; i < 32; ++i) nx[i] = lane[i] + lane[i ^ o];
                std::memcpy(lane, nx, sizeof lane);
            }
            const float d = amax / 127.0f, sum = lane[0];
            const uint8_t* g = got.data() + (size_t) b * 36;
            uint16_t gd, gs;
            std::memcpy(&gd, g, 2);
            std::memcpy(&gs, g + 2, 2);
            const uint16_t od = k::f16_from_f32(d), os = k::f16_from_f32(sum);
            const bool finite_before = (od & 0x7c00) != 0x7c00 && (os & 0x7c00) != 0x7c00;
            if (finite_before) {
                uint8_t want[36];
                std::memcpy(want, &od, 2);
                std::memcpy(want + 2, &os, 2);
                for (int i = 0; i < 32; ++i)   // CUDA's roundf: half away from zero, as std::round
                    want[4 + i] = (uint8_t) (int8_t) (amax == 0.0f ? 0.0f : std::round(v[i] / d));
                // native_mmvq.cu is built with --use_fast_math (its divisions are approximate): there the sum must be
                // the same bits, the scale within one fp16 step and each value within one step
                bool near = path == 1 && gs == os && std::abs((int) gd - (int) od) <= 1;
                for (int i = 0; near && i < 32; ++i) near = std::abs((int) (int8_t) g[4 + i] - (int) (int8_t) want[4 + i]) <= 1;
                if (std::memcmp(want, g, 36) == 0 || near) ++same;
                else { ++bad; std::printf("  q8_1 path %d block %d: changed although it was finite\n", path, b); }
            } else {
                const float fd = k::f32_from_f16(gd), fs = k::f32_from_f16(gs);
                bool ok = std::isfinite(fd) && std::isfinite(fs) && fd > 0.0f &&
                          ((os & 0x7c00) != 0x7c00 ? gs == os : std::fabs(fs) == 65504.0f && (fs < 0) == (sum < 0));
                for (int i = 0; i < 32; ++i) ok = ok && (int8_t) g[4 + i] >= -127;
                if (ok) ++clamped;
                else { ++bad; std::printf("  q8_1 path %d block %d: d %g sum %g not finite and clamped\n", path, b, fd, fs); }
            }
        }
        std::printf("q8_1 finite (%s): %d finite blocks as before, %d overflowed blocks clamped finite%s\n",
                    path == 0 ? "quantize_q8_1_rows" : "native_quantize_q8_1", same, clamped, bad ? "  FAIL" : "");
        g_fail += bad + (clamped != 3);
    }
    cudaFree(dx);
    cudaFree(dq);
}

// Production-envelope checks for the cp.async MXFP4 grouped paths, including the staged 768 x 4096 kernels,
// across empty (ng = 0), single-group (ng = 1), over-provisioned cap_groups (48), group-stride wraparound
// (grid_groups < ng), PDL on/off, and batch/token-position invariance, bitwise against both v1 and old kernels.
void check_mxfp4_cpasync_envelope(cudaStream_t s, std::mt19937& rng) {
    struct Cfg {
        int64_t H, FF;
        float clamp, gcap, ucap;
    };
    const Cfg cfgs[] = {
        {5120, 2304, 10.0f, 0.0f, 0.0f},
        {2048, 2048, 0.0f, 4.0f, 25.0f},
        {768, 4096, 10.0f, 0.0f, 0.0f},
    };
    for (const auto& c : cfgs) {
        const auto L = [&] {
            auto l = k::native_expert_layout(39, 39, c.H, c.FF, c.clamp);
            l.gate_softcap = c.gcap;
            l.up_softcap = c.ucap;
            return l;
        }();
        constexpr int kMaxG = 16, kCapG = 48, kTok = 8;
        std::vector<uint8_t*> blobs(kMaxG);
        std::vector<unsigned long long> hptr(kMaxG);
        for (int g = 0; g < kMaxG; ++g) {
            auto wg = random_rows(39, c.FF, c.H, rng);
            auto wu = random_rows(39, c.FF, c.H, rng);
            auto wd = random_rows(39, c.H, c.FF, rng);
            blobs[g] = dalloc<uint8_t>(L.bytes);
            ck(cudaMemcpy(blobs[g], wg.data(), wg.size(), cudaMemcpyHostToDevice), "mxfp4 g");
            ck(cudaMemcpy(blobs[g] + L.up_off, wu.data(), wu.size(), cudaMemcpyHostToDevice), "mxfp4 u");
            ck(cudaMemcpy(blobs[g] + L.down_off, wd.data(), wd.size(), cudaMemcpyHostToDevice), "mxfp4 d");
            hptr[g] = reinterpret_cast<unsigned long long>(blobs[g]);
        }
        const auto x = random_x((size_t) kTok * c.H, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "mxfp4 x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) kTok * (c.H / 32) * 36);
        k::quantize_q8_1_rows(dx, kTok, c.H, dxq, s);

        struct Case {
            const char* tag;
            std::vector<int> counts;
            int cap_g;
            int grid_g;
            bool dep;
        };
        const Case cases[] = {
            {"ng=0", {}, 8, 0, true},
            {"ng=1", {1}, 8, 0, true},
            {"ng=1_hot", {4}, 1, 0, true},
            {"ng=1_hot_padded", {4}, 8, 0, true},
            {"ng=1_eight", {8}, 1, 0, true},
            {"ng=1_eight_padded", {8}, 3, 0, true},
            {"ng=2_hot", {4, 4}, 2, 0, true},
            {"ng=3_hot", {4, 4, 4}, 3, 0, true},
            {"ng=4_hot", {4, 4, 4, 4}, 4, 0, true},
            {"ng=16_gy=48_pdl", {1, 2, 1, 0, 3, 1, 7, 1, 2, 1, 6, 1, 1, 2, 1, 4}, kCapG, 0, true},
            {"ng=16_gy=48_nopdl", {1, 2, 1, 0, 3, 1, 7, 1, 2, 1, 6, 1, 1, 2, 1, 4}, kCapG, 0, false},
            // Block row 0 visits groups 0, 4 (empty), 8. Racecheck catches an undrained copy even if the bits match.
            {"ng=12_stride4", {1, 2, 3, 1, 0, 6, 7, 1, 2, 1, 4, 2}, 12, 4, true},
            {"ng=12_stride4_nopdl", {1, 2, 3, 1, 0, 6, 7, 1, 2, 1, 4, 2}, 12, 4, false},
        };
        for (const auto& cs : cases) {
            const int ng = (int) cs.counts.size();
            std::vector<int32_t> hst(ng + 1), hdst, htok;
            int cur = 0;
            for (int g = 0; g < ng; ++g) {
                hst[g] = cur;
                for (int j = 0; j < cs.counts[g]; ++j) {
                    hdst.push_back(cur);
                    htok.push_back((g * 3 + j) % kTok);
                    ++cur;
                }
            }
            hst[ng] = cur;
            const int cap_e = std::max(1, cur + 3);
            unsigned long long* dptr = dalloc<unsigned long long>(std::max(1, ng));
            int32_t* dstart = dalloc<int32_t>(ng + 1);
            int32_t* dn = dalloc<int32_t>(1);
            int32_t* ddst = dalloc<int32_t>(cap_e);
            int32_t* dtok = dalloc<int32_t>(cap_e);
            if (ng > 0) ck(cudaMemcpy(dptr, hptr.data(), (size_t) ng * 8, cudaMemcpyHostToDevice), "ptr");
            ck(cudaMemcpy(dstart, hst.data(), (size_t) (ng + 1) * 4, cudaMemcpyHostToDevice), "start");
            ck(cudaMemcpy(dn, &ng, 4, cudaMemcpyHostToDevice), "ng");
            if (cur > 0) {
                ck(cudaMemcpy(ddst, hdst.data(), (size_t) cur * 4, cudaMemcpyHostToDevice), "dst");
                ck(cudaMemcpy(dtok, htok.data(), (size_t) cur * 4, cudaMemcpyHostToDevice), "tok");
            }
            uint8_t* dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(cap_e, c.FF));
            const size_t nout = (size_t) cap_e * c.H;
            float* dout = dalloc<float>(nout);

            auto run_mode = [&](bool old_k, bool v1_k) {
                ck(cudaMemset(dout, 0xFF, nout * 4), "nan");
                const bool prev_dep = k::native_grouped_set_dependents(cs.dep);
                k::iq_set_old_kernels(old_k);
                k::native_grouped_set_v1(v1_k);
                if (c.clamp > 0.0f) {
                    k::native_expert_grouped_clamped(L, c.clamp, dptr, dstart, dn, ddst, dtok, cs.cap_g, cap_e, dxq,
                                                     dscr, dout, s, cs.grid_g);
                } else {
                    k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, cs.cap_g, cap_e, dxq, dscr, dout, s,
                                             cs.grid_g);
                }
                k::native_grouped_set_v1(false);
                k::iq_set_old_kernels(false);
                k::native_grouped_set_dependents(prev_dep);
                ck(cudaStreamSynchronize(s), "sync");
                std::vector<float> res(nout);
                ck(cudaMemcpy(res.data(), dout, nout * 4, cudaMemcpyDeviceToHost), "copy");
                return res;
            };
            const auto ref_old = run_mode(true, false);
            const auto ref_v1 = run_mode(false, true);
            const auto got = run_mode(false, false);
            size_t d_old = 0, d_v1 = 0;
            for (size_t i = 0; i < nout; ++i) {
                d_old += std::memcmp(&ref_old[i], &got[i], 4) != 0;
                d_v1 += std::memcmp(&ref_v1[i], &got[i], 4) != 0;
            }
            const bool ok = d_old == 0 && d_v1 == 0;
            std::printf("MXFP4    /MXFP4   %5lld x %4lld  envelope %-18s: %s\n", (long long) c.H, (long long) c.FF,
                        cs.tag, ok ? "bitwise vs old & v1" : "FAIL");
            if (!ok) {
                std::printf("  diff vs old=%zu vs v1=%zu\n", d_old, d_v1);
                ++g_fail;
            }
            cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
            cudaFree(dscr); cudaFree(dout);
        }

        // Token-position and window-width invariance: the same token at position 0 (T=1) vs position 5 (T=6) vs 7 (T=8)
        {
            unsigned long long* dptr = dalloc<unsigned long long>(1);
            int32_t* dstart = dalloc<int32_t>(2);
            int32_t* dn = dalloc<int32_t>(1);
            int32_t* ddst = dalloc<int32_t>(kTok);
            int32_t* dtok = dalloc<int32_t>(kTok);
            uint8_t* dscr = dalloc<uint8_t>(k::native_expert_scratch_bytes(kTok, c.FF));
            float* dout = dalloc<float>((size_t) kTok * c.H);
            const int32_t one = 1;
            ck(cudaMemcpy(dptr, hptr.data(), 8, cudaMemcpyHostToDevice), "inv ptr");
            ck(cudaMemcpy(dn, &one, 4, cudaMemcpyHostToDevice), "inv ng");

            auto run_pos = [&](int T, int pos) {
                std::vector<int32_t> st = {0, T}, dst(T), tok(T);
                for (int i = 0; i < T; ++i) {
                    dst[i] = i;
                    tok[i] = (i == pos) ? 3 : ((i + 1) % kTok);
                }
                ck(cudaMemcpy(dstart, st.data(), 8, cudaMemcpyHostToDevice), "inv st");
                ck(cudaMemcpy(ddst, dst.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "inv dst");
                ck(cudaMemcpy(dtok, tok.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "inv tok");
                if (c.clamp > 0.0f)
                    k::native_expert_grouped_clamped(L, c.clamp, dptr, dstart, dn, ddst, dtok, 1, T, dxq, dscr, dout, s);
                else
                    k::native_expert_grouped(L, dptr, dstart, dn, ddst, dtok, 1, T, dxq, dscr, dout, s);
                ck(cudaStreamSynchronize(s), "inv sync");
                std::vector<float> row((size_t) c.H);
                ck(cudaMemcpy(row.data(), dout + (size_t) pos * c.H, row.size() * 4, cudaMemcpyDeviceToHost), "inv out");
                return row;
            };
            const auto r1 = run_pos(1, 0);
            const auto r6 = run_pos(6, 5);
            const auto r8 = run_pos(8, 7);
            size_t d6 = 0, d8 = 0;
            for (size_t i = 0; i < (size_t) c.H; ++i) {
                d6 += std::memcmp(&r1[i], &r6[i], 4) != 0;
                d8 += std::memcmp(&r1[i], &r8[i], 4) != 0;
            }
            const bool ok = d6 == 0 && d8 == 0;
            std::printf("MXFP4    /MXFP4   %5lld x %4lld  batch/position invariance: %s\n", (long long) c.H,
                        (long long) c.FF, ok ? "bitwise invariant (T=1,6,8)" : "FAIL");
            if (!ok) ++g_fail;
            cudaFree(dptr); cudaFree(dstart); cudaFree(dn); cudaFree(ddst); cudaFree(dtok);
            cudaFree(dscr); cudaFree(dout);
        }
        for (auto* b : blobs) cudaFree(b);
        cudaFree(dx);
        cudaFree(dxq);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool do_bench = argc > 1 && std::string(argv[1]) == "--bench";
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(18);
    if (argc > 1 && std::string(argv[1]) == "--diag-residency") {
        diag_residency(s, rng);
        cudaStreamDestroy(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--diag-ncu") {
        diag_ncu(s, rng);
        cudaStreamDestroy(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--diag-ablate") {
        diag_ablate(s, rng);
        cudaStreamDestroy(s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--diag-mt2") {
        diag_mt2(s, rng);
        cudaStreamDestroy(s);
        return g_fail ? 1 : 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--muse") {
        for (int t : {12, 13, 18, 21, 23, 14, 17, 22, 8, 6, 7, 20, 39, 42, 16, 19, 29, 10, 11, 40}) {
            check_muse_mma(t, 6656, 19968, s, rng, true);
            check_muse_mma(t, 19968, 6656, s, rng, true);
            check_muse_mma(t, 4096, 6656, s, rng, true);
            check_muse_mma(t, 256, 6656, s, rng, true);
            check_muse_mma(t, 6656, 4096, s, rng, true);
        }
        cudaStreamDestroy(s);
        return g_fail ? 1 : 0;
    }
    for (int t : {12, 13, 18, 21, 23, 14, 17, 22, 16, 19, 29, 10, 11, 40, 6, 7, 8, 20, 39, 42}) {
        check_muse_mma(t, 67, 1024, s, rng, false);        // (67+31)/32 = 3 < sms: MT=1, NT=2
        check_muse_mma(t, 2560, 1024, s, rng, false);      // aligned tile 32: MT=2, NT=2, FAST_CP16=true
        check_muse_mma(t, 2565, 1024, s, rng, false);      // n_out tail: MT=2, NT=2, FAST_CP16=false fallback
        check_muse_mma(t, 2560, 1024, s, rng, false, 4);   // unaligned W: MT=2, NT=2, FAST_CP16=false fallback
    }
    for (int t : {16, 17, 18, 20, 21, 22, 23, 29, 42, 39, 40, 12, 13, 7, 8, 6, 19, 10, 11}) {
        check_mmvq(t, 2560, 67, s, rng);   // the model's n_embd; 67 rows: a partial block of 4 rows
        check_mmvq(t, 1024, 5, s, rng);
    }
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42}) {
        for (int dt : {20, 42}) check_grouped(gu, dt, 2560, 640, s, rng);   // the model's shape
        check_grouped(gu, 23, 1024, 512, s, rng);                           // IQ4_XS down needs n_ff % 256 == 0
    }
    for (auto [gu, dt] : {std::pair<int, int>{12, 7}, {12, 8}, {13, 8}, {13, 7}, {8, 8},
                          {21, 8}, {23, 8}}) {   // the Q4_K_XL and Q8_0 pairs, i-quant gate/up with Q8_0 down
        check_grouped(gu, dt, 2560, 640, s, rng);
        check_grouped(gu, dt, 1024, 512, s, rng);
    }
    check_grouped(40, 40, 2560, 640, s, rng);                               // NVFP4: its own pair, with the scale tail
    check_grouped(40, 40, 1024, 512, s, rng);
    for (int gu : {16, 18}) check_grouped(gu, 39, 2560, 640, s, rng);       // MXFP4 down at the small n_ff
    check_grouped(18, 39, 1024, 512, s, rng);                               // and the generic down path
    check_grouped(18, 39, 5120, 2304, s, rng);
    // the UD file's real pairs at its real expert shape: bitwise, and against the double reference
    for (auto [gu, dt] : {std::pair<int, int>{16, 39}, {17, 39}, {22, 39}, {18, 21}, {22, 21}})
        check_grouped_ref(gu, dt, 5120, 2304, s, rng);
    check_grouped(39, 39, 5120, 2304, s, rng);                               // MXFP4 gate/up + down at 5120 x 2304
    check_grouped_ref(39, 39, 5120, 2304, s, rng);
    check_grouped(39, 39, 2048, 2048, s, rng);                               // MXFP4 gate/up + down at 2048 x 2048
    check_grouped_ref(39, 39, 2048, 2048, s, rng);
    check_grouped_ref(39, 39, 768, 4096, s, rng);
    check_mxfp4_cpasync_envelope(s, rng);
    check_mxfp4_edge_scales(s, rng);   // the MXFP4 dequantizer at the E8M0 exponent edges
    check_mmvq(21, 2304, 67, s, rng);                                       // IQ3_S rows at the down row length
    check_q8_1_finite(s, rng);
    auto staged_rng = rng;
    check_grouped(16, 39, 5120, 2304, s, staged_rng);   // IQ2_XXS gate/up with 160 Q8_1 blocks per row
    check_grouped(39, 39, 768, 4096, s, staged_rng);   // staged MXFP4 rows, including the aligned last eight bytes
    check_grouped(40, 40, 2816, 704, s, staged_rng);   // NVFP4 rows of 176 and 44 calls, neither a whole pass of the 32 lanes
    check_grouped_ref(40, 40, 2816, 704, s, staged_rng);
    if (do_bench) bench(s, rng);
    std::printf("iq_multi_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
