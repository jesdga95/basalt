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
// (3) iq_mmvq's IQ3_S columns on the tensor-core kernel (MMVQ_MMA, turned on here where the device has it)
//     against the old kernel, bitwise; with MMVQ_MMA=1 in the environment (1) takes it as well.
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
#include "iq_multi_reference.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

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
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 40: return "NVFP4";
        case 39: return "MXFP4";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 7: return "Q5_1";
        case 8: return "Q8_0";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 8 || t == 39 ? 32 : t == 42 || t == 40 ? 64 : 256; }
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
        } else if (t == 12 || t == 13 || t == 7) {
            // K-quants and Q5_1: two fp16 scales {d, dmin} / {d, m}, small so SwiGLU keeps a finite fp16 q8_1 scale
            for (int j = 0; j < 2; ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + byte(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + 2 * j], &h, 2);
            }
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
    const auto want = iq_reference::mxfp4_dequant_host(w.data(), 1, n);
    size_t diff = 0;
    for (size_t i = 0; i < got.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
    std::printf("MXFP4    E8M0 edge exponents 0,1,2,3,127,128,253,254,255: GPU dequantizer vs host port: %zu of %zu "
                "values differ\n", diff, got.size());
    if (diff != 0) ++g_fail;
    cudaFree(dw);
    cudaFree(dwf);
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
    const int max_cols = 17;
    const auto x = random_x((size_t) max_cols * n_in, rng);
    float* dx = dalloc<float>(x.size());
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    const size_t xq_bytes = (size_t) max_cols * (n_in / 32) * 36;
    uint8_t* dxq = dalloc<uint8_t>(xq_bytes);
    k::quantize_q8_1_rows(dx, max_cols, n_in, dxq, s);
    std::vector<uint8_t> xq(xq_bytes);
    ck(cudaMemcpy(xq.data(), dxq, xq_bytes, cudaMemcpyDeviceToHost), "xq");
    const auto xd = iq_reference::dequant_q8_1(xq, (size_t) max_cols * n_in);
    float* dy_old = dalloc<float>((size_t) max_cols * n_out);
    float* dy_new = dalloc<float>((size_t) max_cols * n_out);
    std::vector<float> y_old((size_t) max_cols * n_out), y_new(y_old.size());
    const int cols[] = {1, 2, 3, 4, 5, 6, 7, 8, 11, 16, 17};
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
    std::printf("%-8s type %2d  %5d x %5d  iq_mmvq ncols 1..8, 11, 16, 17: %s (ref rel <= %.2e)\n", name_of(t), t, n_out, n_in,
                bad ? "FAIL" : "bitwise equal to the old kernel", worst);
    g_fail += bad;
    cudaFree(dw); cudaFree(dwf); cudaFree(dx); cudaFree(dxq); cudaFree(dy_old); cudaFree(dy_new);
}

// (3) MMVQ_MMA: iq_mmvq's IQ3_S columns on the tensor-core kernel, turned on here where the device has it,
// against the old per-column kernel (iq_set_old_kernels, which the tensor-core path never takes), bitwise; with row
// tails, both block sizes and weights / activations off their 4- and 16-byte alignment independently or together. Every
// call must take the tensor-core kernel (its launch counter), or the check checked nothing.
void check_mmvq_mma(cudaStream_t s, std::mt19937& rng) {
    if (!k::iq_mmvq_mma_available()) {
        std::printf("IQ3_S    tensor-core iq_mmvq (MMVQ_MMA): not available on this device or build "
                    "(needs int8 tensor cores): skipped\n");
        return;
    }
    const bool env = k::iq_mmvq_mma();
    struct Shape { int n_in, n_out, w_off, x_off; };
    const Shape shapes[] = {{2560, 6144, 0, 0}, {2560, 67, 0, 0}, {1024, 5, 0, 0}, {5120, 300, 0, 0},
                            {512, 6000, 0, 0},  {2560, 1000, 2, 4},
                            // Same projection, all combinations of the two independent staging decisions.
                            {6656, 256, 0, 0},  {6656, 256, 2, 0}, {6656, 256, 0, 4}, {6656, 256, 2, 4}};
    for (const Shape& sh : shapes) {
        const auto w = random_rows(21, sh.n_out, sh.n_in, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size() + 16);
        ck(cudaMemcpy(dw + sh.w_off, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * sh.n_in, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (sh.n_in / 32) * 36 + 16);
        k::quantize_q8_1_rows(dx, 8, sh.n_in, dxq + sh.x_off, s);
        float* dy_old = dalloc<float>((size_t) 8 * sh.n_out);
        float* dy_new = dalloc<float>((size_t) 8 * sh.n_out);
        std::vector<uint32_t> y_old((size_t) 8 * sh.n_out), y_new(y_old.size());
        // The old kernel computes one column at a time. Compare each suffix with that fixed reference:
        // the same last token moves from column 1 through column 7 as the window grows.
        ck(cudaMemsetAsync(dy_old, 0xFF, y_old.size() * 4, s), "memset");
        k::iq_set_old_kernels(true);
        k::iq_mmvq(21, dw + sh.w_off, dxq + sh.x_off, dy_old, sh.n_in, sh.n_out, 8, s);
        k::iq_set_old_kernels(false);
        ck(cudaStreamSynchronize(s), "sync");
        ck(cudaMemcpy(y_old.data(), dy_old, y_old.size() * 4, cudaMemcpyDeviceToHost), "y_old");
        const size_t col_bytes = (size_t) (sh.n_in / 32) * 36;   // a multiple of 16, preserving x_off
        int bad = 0;
        for (int nc = 2; nc <= 8; ++nc) {
            const int first = 8 - nc;
            ck(cudaMemsetAsync(dy_new, 0xFE, y_new.size() * 4, s), "memset");
            k::iq_set_mmvq_mma(true);
            const long before = k::iq_mmvq_mma_launches();
            k::iq_mmvq(21, dw + sh.w_off, dxq + sh.x_off + first * col_bytes, dy_new, sh.n_in, sh.n_out, nc, s);
            const long launches = k::iq_mmvq_mma_launches() - before;
            k::iq_set_mmvq_mma(env);
            ck(cudaStreamSynchronize(s), "sync");
            ck(cudaMemcpy(y_new.data(), dy_new, y_new.size() * 4, cudaMemcpyDeviceToHost), "y_new");
            size_t diff = 0;
            bool finite = true;
            for (size_t i = 0; i < (size_t) nc * sh.n_out; ++i) {   // the columns written (the rest keep their fills)
                diff += y_old[(size_t) first * sh.n_out + i] != y_new[i];
                float f;
                std::memcpy(&f, &y_new[i], 4);
                finite = finite && std::isfinite(f);
            }
            for (size_t i = (size_t) nc * sh.n_out; i < y_new.size(); ++i)   // and nothing past them
                diff += y_new[i] != 0xFEFEFEFEu;
            if (diff != 0 || !finite || launches != 1) {
                std::printf("  IQ3_S    %5d x %5d  ncols %d w+%d x+%d: %zu outputs differ from the old kernel%s%s  FAIL\n",
                            sh.n_out, sh.n_in, nc, sh.w_off, sh.x_off, diff,
                            finite ? "" : ", non-finite", launches == 1 ? "" : ", the tensor-core kernel did not run");
                ++bad;
            }
        }
        std::printf("IQ3_S    type 21  %5d x %5d  tensor-core iq_mmvq ncols 2..8 w+%d x+%d: %s\n", sh.n_out, sh.n_in,
                    sh.w_off, sh.x_off, bad ? "FAIL" : "bitwise equal to the old kernel");
        g_fail += bad;
        cudaFree(dw); cudaFree(dx); cudaFree(dxq); cudaFree(dy_old); cudaFree(dy_new);
    }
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

// Compare every column against a one-column call, including the last partial tile and untouched row padding.
void check_aligned_iq3(int t, int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 16;
    auto w = random_rows(t, N, K, rng);
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::iq_mmvq(t, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::iq3_mmvq_aligned(t, dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0 || !std::isfinite(expected);
            }
    }
    // Sample rows across the matrix against independently dequantized CPU weights.
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3(name_of(t), t, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::iq3_mmvq_aligned(t, dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::iq3_mmvq_aligned(t, dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::iq3_mmvq_aligned(t, dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::iq3_mmvq_aligned(t, dw, q, dy, K, N, 8, N - 1, s);
    bad += k::iq3_mmvq_aligned(t, dw, q, dy, K - 256, N, 8, ld, s);
    bad += k::iq3_mmvq_aligned(22, dw, q, dy, K, N, 8, ld, s);
    std::printf("%s aligned %d x %d, strided vs single: %d discrepancies\n", name_of(t), N, K, bad);
    if (bad) ++g_fail;
    if (profile) {
        for (int nc : {8, 16}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::iq_mmvq(t, dw, q + c * stride, dy + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::iq3_mmvq_aligned(t, dw, q, dy, K, N, nc, N, s); });
            std::printf("%s %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        name_of(t), N, K, nc, base, us, w.size() / (1e3 * us));
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

// IQ2_XS on the tensor-core kernel (two m16n8k16 MMAs per 32-value sub-block, one per 16-value scale
// half), against single-column iq_mmvq: bitwise, plus the CPU double reference.
void check_aligned_iq2xs(int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 17;
    auto w = random_rows(17, N, K, rng);
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::iq_mmvq(17, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::iq2xs_mmvq_aligned(dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0 || !std::isfinite(expected);
            }
    }
    // Sample rows across the matrix against independently dequantized CPU weights.
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3("IQ2_XS", 17, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::iq2xs_mmvq_aligned(dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::iq2xs_mmvq_aligned(dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::iq2xs_mmvq_aligned(dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::iq2xs_mmvq_aligned(dw, q, dy, K, N, 8, N - 1, s);
    bad += k::iq2xs_mmvq_aligned(dw, q, dy, K - 256, N, 8, ld, s);
    std::printf("IQ2_XS aligned %d x %d, strided vs single: %d discrepancies\n", N, K, bad);
    if (bad) ++g_fail;
    if (profile) {
        for (int nc : {8, 16}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::iq_mmvq(17, dw, q + c * stride, dy + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::iq2xs_mmvq_aligned(dw, q, dy, K, N, nc, N, s); });
            std::printf("IQ2_XS %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        N, K, nc, base, us, w.size() / (1e3 * us));
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

void check_aligned_iq2s(int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 17;
    auto w = random_rows(22, N, K, rng);
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::iq_mmvq(22, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::iq2s_mmvq_aligned(dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0 || !std::isfinite(expected);
            }
    }
    // Sample rows across the matrix against independently dequantized CPU weights.
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3("IQ2_S", 22, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::iq2s_mmvq_aligned(dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::iq2s_mmvq_aligned(dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::iq2s_mmvq_aligned(dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::iq2s_mmvq_aligned(dw, q, dy, K, N, 8, N - 1, s);
    bad += k::iq2s_mmvq_aligned(dw, q, dy, K - 256, N, 8, ld, s);
    std::printf("IQ2_S aligned %d x %d, strided vs single: %d discrepancies\n", N, K, bad);
    if (bad) ++g_fail;
    if (profile) {
        for (int nc : {8, 16}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::iq_mmvq(22, dw, q + c * stride, dy + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::iq2s_mmvq_aligned(dw, q, dy, K, N, nc, N, s); });
            std::printf("IQ2_S %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        N, K, nc, base, us, w.size() / (1e3 * us));
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

// Q4_K on the tensor-core kernel vs the scalar native_mmvq at ncols 1.  The accumulation order
// differs, so the comparison is a tolerance, not bitwise; the CPU double reference is the gold check.
void check_aligned_q4k(int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 17;
    auto w = random_rows(12, N, K, rng);
    // random_rows leaves dmin (bytes 2..3 of each block) unseeded; keep it a small fp16 like d.
    std::uniform_int_distribution<int> ex(2, 8), man(0, 1023), sgn(0, 3);
    const size_t bs = k::iq_row_bytes(12, 256);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + ex(rng) % 4) << 10) | man(rng));
        std::memcpy(&w[o + 2], &h, 2);
    }
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::native_mmvq(12, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    double worst = 0.0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::q4k_mmvq_aligned(dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        double num = 0, den = 0;
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += !std::isfinite(got[c * ld + r]);
                if (ran && c < nc && r < N) {
                    num += std::fabs((double) got[c * ld + r] - expected);
                    den += std::fabs((double) expected);
                } else {
                    bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0;
                }
            }
        worst = std::max(worst, num / (den + 1e-30));
        if (num >= 1e-2 * (den + 1e-30)) ++bad;
    }
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3("Q4_K", 12, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::q4k_mmvq_aligned(dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::q4k_mmvq_aligned(dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::q4k_mmvq_aligned(dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::q4k_mmvq_aligned(dw, q, dy, K, N, 8, N - 1, s);
    bad += k::q4k_mmvq_aligned(dw, q, dy, K - 256, N, 8, ld, s);
    std::printf("Q4_K aligned %d x %d, strided vs single: %d discrepancies, ref rel <= %.2e\n", N, K, bad, worst);
    if (bad) ++g_fail;
    if (profile) {
        for (int nc : {8, 16}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::native_mmvq(12, dw, q + c * stride, dy + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::q4k_mmvq_aligned(dw, q, dy, K, N, nc, N, s); });
            std::printf("Q4_K %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        N, K, nc, base, us, w.size() / (1e3 * us));
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

// Q5_K on the tensor-core kernel vs the scalar native_mmvq at ncols 1.  Same tolerance
// structure as Q4_K; the CPU double reference is the gold check.
void check_aligned_q5k(int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 17;
    auto w = random_rows(13, N, K, rng);
    // random_rows leaves dmin (bytes 2..3 of each block) unseeded; keep it a small fp16 like d.
    std::uniform_int_distribution<int> ex(2, 8), man(0, 1023), sgn(0, 3);
    const size_t bs = k::iq_row_bytes(13, 256);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + ex(rng) % 4) << 10) | man(rng));
        std::memcpy(&w[o + 2], &h, 2);
    }
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::native_mmvq(13, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    double worst = 0.0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::q5k_mmvq_aligned(dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        double num = 0, den = 0;
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += !std::isfinite(got[c * ld + r]);
                if (ran && c < nc && r < N) {
                    num += std::fabs((double) got[c * ld + r] - expected);
                    den += std::fabs((double) expected);
                } else {
                    bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0;
                }
            }
        worst = std::max(worst, num / (den + 1e-30));
        if (num >= 1e-2 * (den + 1e-30)) ++bad;
    }
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3("Q5_K", 13, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::q5k_mmvq_aligned(dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::q5k_mmvq_aligned(dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::q5k_mmvq_aligned(dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::q5k_mmvq_aligned(dw, q, dy, K, N, 8, N - 1, s);
    bad += k::q5k_mmvq_aligned(dw, q, dy, K - 256, N, 8, ld, s);
    std::printf("Q5_K aligned %d x %d, strided vs single: %d discrepancies, ref rel <= %.2e\n", N, K, bad, worst);
    if (bad) ++g_fail;
    if (profile) {
        // Larger column counts (prefill-like windows) need their own X and output buffers.
        auto* q64 = dalloc<uint8_t>(stride * 64);
        auto* dy64 = dalloc<float>(64 * N);
        for (int c = 0; c < 64; ++c)
            ck(cudaMemcpyAsync(q64 + c * stride, q + (c % cols) * stride, stride, cudaMemcpyDeviceToDevice, s),
               "q64 copy");
        for (int nc : {8, 16, 32, 64}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::native_mmvq(13, dw, q64 + c * stride, dy64 + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::q5k_mmvq_aligned(dw, q64, dy64, K, N, nc, N, s); });
            std::printf("Q5_K %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        N, K, nc, base, us, w.size() / (1e3 * us));
        }
        cudaFree(q64); cudaFree(dy64);
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

// Q6_K on the tensor-core kernel vs the scalar native_mmvq at ncols 1.  Same tolerance
// structure as Q4_K/Q5_K; the CPU double reference is the gold check.
void check_aligned_q6k(int K, int N, cudaStream_t s, std::mt19937& rng, bool profile) {
    if (!k::iq_mmvq_mma_available()) return;
    const int ld = N + 11, cols = 17;
    auto w = random_rows(14, N, K, rng);
    // random_rows seeds bytes 0..1 (ql data for Q6_K); d is the LAST 2 bytes of the block.
    std::uniform_int_distribution<int> ex(2, 8), man(0, 1023), sgn(0, 3);
    const size_t bs = k::iq_row_bytes(14, 256);
    for (size_t o = 0; o < w.size(); o += bs) {
        const uint16_t h = (uint16_t) ((sgn(rng) == 0 ? 0x8000 : 0) | ((2 + ex(rng) % 4) << 10) | man(rng));
        std::memcpy(&w[o + bs - 2], &h, 2);
    }
    auto x = random_x(cols * K, rng);
    std::copy_n(x.begin(), K, x.begin() + 9 * K);
    auto* dw = dalloc<uint8_t>(w.size());
    auto* dx = dalloc<float>(x.size());
    const size_t stride = K / 32 * 36;
    auto* q = dalloc<uint8_t>(stride * cols);
    auto* dy = dalloc<float>(cols * ld);
    ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "aligned weights");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "aligned inputs");
    k::quantize_q8_1_rows(dx, cols, K, q, s);
    std::vector<float> ref(cols * N), got(cols * ld);
    for (int c = 0; c < cols; ++c) k::native_mmvq(14, dw, q + c * stride, dy + c * N, K, N, 1, s);
    ck(cudaStreamSynchronize(s), "aligned reference");
    ck(cudaMemcpy(ref.data(), dy, ref.size() * 4, cudaMemcpyDeviceToHost), "aligned reference");
    int bad = 0;
    double worst = 0.0;
    for (int nc : {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17}) {
        ck(cudaMemsetAsync(dy, 0, got.size() * 4, s), "aligned clear");
        const bool ran = k::q6k_mmvq_aligned(dw, q, dy, K, N, nc, ld, s);
        bad += ran != (nc > 1);
        ck(cudaStreamSynchronize(s), "aligned sync");
        ck(cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost), "aligned result");
        double num = 0, den = 0;
        for (int c = 0; c < cols; ++c)
            for (int r = 0; r < ld; ++r) {
                const float expected = ran && c < nc && r < N ? ref[c * N + r] : 0.f;
                bad += !std::isfinite(got[c * ld + r]);
                if (ran && c < nc && r < N) {
                    num += std::fabs((double) got[c * ld + r] - expected);
                    den += std::fabs((double) expected);
                } else {
                    bad += std::memcmp(&expected, &got[c * ld + r], 4) != 0;
                }
            }
        worst = std::max(worst, num / (den + 1e-30));
        if (num >= 1e-2 * (den + 1e-30)) ++bad;
    }
    std::vector<uint8_t> q8(stride * cols);
    ck(cudaMemcpy(q8.data(), q, q8.size(), cudaMemcpyDeviceToHost), "aligned q8");
    if (!iq_reference::check_iq3("Q6_K", 14, K, N, cols, ld, w, q8, got)) ++bad;
    bad += k::q6k_mmvq_aligned(dw + 2, q, dy, K, N, 8, ld, s);
    bad += k::q6k_mmvq_aligned(dw, q + 4, dy, K, N, 8, ld, s);
    bad += k::q6k_mmvq_aligned(dw, q, dy, K, N - 1, 8, ld, s);
    bad += k::q6k_mmvq_aligned(dw, q, dy, K, N, 8, N - 1, s);
    bad += k::q6k_mmvq_aligned(dw, q, dy, K - 256, N, 8, ld, s);
    std::printf("Q6_K aligned %d x %d, strided vs single: %d discrepancies, ref rel <= %.2e\n", N, K, bad, worst);
    if (bad) ++g_fail;
    if (profile) {
        for (int nc : {8, 16}) {
            float base = 1e3f * time_ms(s, 100, [&] {
                for (int c = 0; c < nc; c += 8) k::native_mmvq(14, dw, q + c * stride, dy + c * N, K, N, 8, s);
            });
            float us = 1e3f * time_ms(s, 100, [&] { k::q6k_mmvq_aligned(dw, q, dy, K, N, nc, N, s); });
            std::printf("Q6_K %d x %d, %d columns: %.2f / %.2f us, %.1f GB/s (unique weights)\n",
                        N, K, nc, base, us, w.size() / (1e3 * us));
        }
    }
    cudaFree(dw); cudaFree(dx); cudaFree(q); cudaFree(dy);
}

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
    if (k::iq_mmvq_mma_available()) {   // the dense gate's shape: decode-once dp4a / tensor-core
        const bool env = k::iq_mmvq_mma();
        const int gi = 2560, go = 6144;
        const auto w = random_rows(21, go, gi, rng);
        uint8_t* dw = dalloc<uint8_t>(w.size());
        ck(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice), "w");
        const auto x = random_x((size_t) 8 * gi, rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        uint8_t* dxq = dalloc<uint8_t>((size_t) 8 * (gi / 32) * 36);
        k::quantize_q8_1_rows(dx, 8, gi, dxq, s);
        float* dy = dalloc<float>((size_t) 8 * go);
        std::printf("IQ3_S    iq_mmvq %d x %d, dp4a / tensor-core:", go, gi);
        for (int nc = 2; nc <= 8; ++nc) {
            float us[2];
            for (int mma = 0; mma < 2; ++mma) {
                k::iq_set_mmvq_mma(mma == 1);
                us[mma] = 1e3f * time_ms(s, it, [&] { k::iq_mmvq(21, dw, dxq, dy, gi, go, nc, s); });
            }
            std::printf("  %d: %.1f/%.1f", nc, us[0], us[1]);
        }
        std::printf("\n");
        k::iq_set_mmvq_mma(env);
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
    for (int t : {16, 17, 18, 20, 21, 22, 23, 29, 42, 39, 40, 12, 13, 7, 8}) {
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
    check_mmvq_mma(s, rng);
    check_q8_1_finite(s, rng);
    auto staged_rng = rng;
    check_grouped(16, 39, 5120, 2304, s, staged_rng);   // IQ2_XXS gate/up with 160 Q8_1 blocks per row
    check_grouped(39, 39, 768, 4096, s, staged_rng);   // staged MXFP4 rows, including the aligned last eight bytes
    for (int t : {18, 21}) {
        check_aligned_iq3(t, 6656, 19968, s, rng, do_bench);
        check_aligned_iq3(t, 6656, 32, s, rng, do_bench);
    }
    check_aligned_iq3(21, 19968, 6656, s, rng, do_bench);
    check_aligned_iq3(21, 4096, 6656, s, rng, do_bench);
    check_aligned_iq2xs(5120, 2304, s, rng, do_bench);
    check_aligned_iq2xs(512, 32, s, rng, do_bench);
    check_aligned_iq2xs(6656, 19968, s, rng, do_bench);
    check_aligned_iq2s(5120, 2304, s, rng, do_bench);
    check_aligned_iq2s(512, 32, s, rng, do_bench);
    check_aligned_iq2s(6656, 19968, s, rng, do_bench);
    check_aligned_q4k(6656, 256, s, rng, do_bench);   // the Ora pack's K-quant shape
    check_aligned_q4k(512, 32, s, rng, do_bench);
    check_aligned_q5k(6656, 256, s, rng, do_bench);
    check_aligned_q5k(512, 32, s, rng, do_bench);
    check_aligned_q6k(6656, 256, s, rng, do_bench);
    check_aligned_q6k(512, 32, s, rng, do_bench);
    if (do_bench) bench(s, rng);
    std::printf("iq_multi_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}
