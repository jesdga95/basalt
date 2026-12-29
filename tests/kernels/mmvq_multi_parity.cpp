// tests/kernels/mmvq_multi_parity.cpp - native_mmvq's columns against single-column calls, tested bitwise.
//
//     build/mmvq_multi_parity
//
// WHY IT EXISTS.  include/basalt/kernels/native_mmvq.hpp says that every column is bitwise equal to a single-column call,
// and `include/basalt/models/qwen4exp/decode/verify.hpp` counts that among the reasons the verify window produces what greedy decode
// would, bit for bit.  `iq_parity` compares against a float64 reference at 2e-2, which cannot see a difference between
// one column and T columns.
//
// WHAT IT COMPARES.  The SAME Q8_1 bytes: one T-column call against T single-column calls, each reading column j
// from the same buffer (the header: "its Q8_1 blocks at j * n_in / 32").  The quantization is shared, so the only
// thing under test is how the columns are laid out.
//
// THE DATA.  The weights are random bytes, except each block's fp16 scales (`d`, and `dmin` where the format has
// one), which are rewritten as normal fp16 values in +-[2^-10, 2^-5): random bytes there would put inf and NaN in
// the outputs, and on the GPU every NaN comes out as the same canonical bit pattern, so a NaN output compares equal
// whatever operations produced it and proves nothing.  With finite scales and finite normal activations (the
// precondition the header puts on the input) every output is finite, and a non-finite one fails the test.
//
// THE NEGATIVE CONTROL.  The same comparison after one activation code of the last column has changed by one must find a
// difference in that column and in no other, or the test has no power and its pass means nothing.
//
//     build/mmvq_multi_parity [--bench]      --bench: Q4_K and Q5_K timed by columns, and the one-column Q8_0 kernel
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Case {
    const char* name;
    int type;          // stable GGML type id, from the list in native_mmvq.hpp
    int n_in;
    int n_out;
    int block_elems;   // elements per weight block
    int block_bytes;
    int scale_at[2];   // byte offsets of the block's fp16 scales in native_mmvq.cu's block structs; -1 = none
};

// the types a head or a projection can have in this model
const Case CASES[] = {
    {"Q4_0", 2, 2048, 512, 32, 18, {0, -1}},          // Q40Block: half d
    {"Q8_0", 8, 2048, 512, 32, 34, {0, -1}},          // Q80Block: half d
    {"Q4_K", 12, 2048, 512, 256, 144, {0, 2}},        // Q4KBlock: half2 dm
    {"Q5_K", 13, 2048, 512, 256, 176, {0, 2}},        // Q5KBlock: half2 dm
    {"Q6_K", 14, 2048, 512, 256, 210, {208, -1}},     // Q6KBlock: half d after ql, qh, scales
    {"Q6_K short", 14, 1280, 8187, 256, 210, {208, -1}},   // rows of 5 blocks, enough of them for the staged kernel
    {"Q4_K short", 12, 1280, 8187, 256, 144, {0, 2}},      // the same for Q4_K and Q5_K
    {"Q5_K short", 13, 1280, 8187, 256, 176, {0, 2}},
    {"Q4_K 9 blocks", 12, 2304, 5117, 256, 144, {0, 2}},
    {"Q5_K 9 blocks", 13, 2304, 5117, 256, 176, {0, 2}},
    {"Q5_K 24 blocks", 13, 6144, 5117, 256, 176, {0, 2}},
    {"IQ4_XS", 23, 4096, 512, 256, 136, {0, -1}},     // IQ4XSBlock: half d
    {"Q5_K wide", 13, 4096, 2048, 256, 176, {0, 2}},
};

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

const int WIDTHS[] = {1, 2, 3, 4, 5, 6, 7, 8};

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// What one case found: the outputs that differ bit for bit, the non-finite ones, and whether the control (the last
// column's activation changed by one code) moved that column alone.
struct Found {
    long long diff = 0, nonfinite = 0;
    bool control = false;
};

bool compare(const Case& c, int T, cudaStream_t s, Found& found) {
    if (!basalt::kernels::native_mmvq_supported(c.type)) return false;

    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);   // Q8_1 bytes of ONE column
    const std::size_t qall = basalt::kernels::native_q8_1_bytes(c.n_in, T);
    if (qall != qcol * (std::size_t) T) {
        std::printf("%-12s T=%d: the Q8_1 bytes of T columns (%zu) are not T times those of one (%zu): the test "
                    "assumes contiguous columns and they are not\n", c.name, T, qall, qcol);
        return false;
    }

    std::mt19937 rng(1234u + (unsigned) c.type * 97u + (unsigned) T);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const std::size_t n_blocks = (std::size_t) c.n_out * (std::size_t) (c.n_in / c.block_elems);
    if (n_blocks * (std::size_t) c.block_bytes != wbytes) {
        std::printf("%-12s T=%d: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq expects\n", c.name,
                    T, n_blocks, c.block_bytes, wbytes);
        return false;
    }
    for (std::size_t k = 0; k < n_blocks; ++k)
        for (int at : c.scale_at)
            if (at >= 0) {
                const uint16_t h = sane_half(rng);
                std::memcpy(&w[k * (std::size_t) c.block_bytes + (std::size_t) at], &h, 2);
            }
    std::vector<float> x((std::size_t) T * c.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);

    void* dw = nullptr;
    void* xq = nullptr;
    float* dx = nullptr;
    float* dmulti = nullptr;
    float* dsingle = nullptr;
    const std::size_t ybytes = (std::size_t) T * c.n_out * 4;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc w") || !ck(cudaMalloc(&xq, qall), "malloc xq") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc x") || !ck(cudaMalloc(&dmulti, ybytes), "malloc multi") ||
        !ck(cudaMalloc(&dsingle, ybytes), "malloc single"))
        return false;
    if (!ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return false;

    // ONE quantization, shared by both paths: the quantization is not under test
    basalt::kernels::quantize_q8_1_rows(dx, T, c.n_in, xq, s);
    if (!ck(cudaStreamSynchronize(s), "quantize")) return false;

    try {
        basalt::kernels::native_mmvq(c.type, dw, xq, dmulti, c.n_in, c.n_out, T, s);
        for (int j = 0; j < T; ++j)
            basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + (std::size_t) j * qcol,
                                         dsingle + (std::size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("%-12s T=%d: %s\n", c.name, T, e.what());
        return false;
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return false;

    std::vector<uint32_t> a((std::size_t) T * c.n_out), b(a.size());
    if (!ck(cudaMemcpy(a.data(), dmulti, ybytes, cudaMemcpyDeviceToHost), "read multi") ||
        !ck(cudaMemcpy(b.data(), dsingle, ybytes, cudaMemcpyDeviceToHost), "read single"))
        return false;

    // the control: code 0 of the last column's first block, one off
    uint8_t* const code = (uint8_t*) xq + (std::size_t) (T - 1) * qcol + 4;
    uint8_t v = 0;
    if (!ck(cudaMemcpy(&v, code, 1, cudaMemcpyDeviceToHost), "read a code")) return false;
    v ^= 1;
    if (!ck(cudaMemcpy(code, &v, 1, cudaMemcpyHostToDevice), "write a code")) return false;
    basalt::kernels::native_mmvq(c.type, dw, xq, dmulti, c.n_in, c.n_out, T, s);
    std::vector<uint32_t> moved(a.size());
    if (!ck(cudaStreamSynchronize(s), "control") || !ck(cudaMemcpy(moved.data(), dmulti, ybytes, cudaMemcpyDeviceToHost), "read control"))
        return false;

    const std::size_t last = (std::size_t) (T - 1) * c.n_out;
    long long in_last = 0, elsewhere = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        found.nonfinite += !std::isfinite(fa) || !std::isfinite(fb);
        found.diff += a[i] != b[i];
        (i >= last ? in_last : elsewhere) += moved[i] != b[i];
    }
    found.control = in_last > 0 && elsewhere == 0;
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(dmulti); cudaFree(dsingle);
    return true;
}

struct Totals {
    long long checked = 0, diff = 0, nonfinite = 0;
    int powerless = 0;   // calls whose control did not move the last column alone
};

int sweep(cudaStream_t s, Totals& t) {
    std::printf("%-14s %3s %10s %10s %10s\n", "type", "T", "outputs", "bits diff", "nonfinite");
    int bad = 0;
    for (const Case& c : CASES)
        for (int T : WIDTHS) {
            Found f;
            if (!compare(c, T, s, f)) { ++bad; continue; }
            const long long n = (long long) T * c.n_out;
            t.checked += n;
            t.diff += f.diff;
            t.nonfinite += f.nonfinite;
            t.powerless += !f.control;
            std::printf("%-14s %3d %10lld %10lld %10lld  %s%s\n", c.name, T, n, f.diff, f.nonfinite, f.diff == 0 ? "ok" : "FAIL",
                        f.control ? "" : ", the control did not move its column alone");
            bad += f.diff != 0;
        }
    return bad;
}

// The Q4_K and Q5_K kernels' time per call by columns, at the shapes a decode window reads whole matrices of (weights
// cycled past L2, as a window reads each matrix once).
void bench_k45(cudaStream_t s) {
    namespace k = basalt::kernels;
    struct { const char* name; int type, n_in, n_out; } shapes[] = {
        {"Q4_K", 12, 1280, 32768}, {"Q5_K", 13, 2304, 5120}, {"Q5_K", 13, 6144, 25600}};
    std::printf("\n=== --bench: Q4_K and Q5_K, us per call by columns (weights cycled past L2) ===\n");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const auto& g : shapes) {
        const std::size_t stride = (k::native_mmvq_weight_bytes(g.type, g.n_in, g.n_out) + 255) / 256 * 256;
        const int copies = std::max<int>(2, (int) ((256u << 20) / stride)), N = copies * 4;
        uint8_t *dw = nullptr, *dq = nullptr;
        float *dx = nullptr, *dy = nullptr;
        if (!ck(cudaMalloc(&dw, stride * copies), "malloc") || !ck(cudaMalloc(&dq, k::native_q8_1_bytes(g.n_in, 8)), "malloc") ||
            !ck(cudaMalloc(&dx, (std::size_t) g.n_in * 8 * 4), "malloc") || !ck(cudaMalloc(&dy, (std::size_t) g.n_out * 8 * 4), "malloc"))
            return;
        cudaMemset(dw, 0x11, stride * copies);
        cudaMemset(dx, 0, (std::size_t) g.n_in * 8 * 4);
        k::quantize_q8_1_rows(dx, 8, g.n_in, dq, s);
        std::printf("%s %5d -> %5d:", g.name, g.n_in, g.n_out);
        for (int T = 1; T <= 8; ++T) {
            for (int r = 0; r < copies; ++r) k::native_mmvq(g.type, dw + stride * r, dq, dy, g.n_in, g.n_out, T, s);
            cudaEventRecord(e0, s);
            for (int r = 0; r < N; ++r) k::native_mmvq(g.type, dw + stride * (r % copies), dq, dy, g.n_in, g.n_out, T, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  T%d %.1f", T, 1000.0 * ms / N);
        }
        std::printf("\n");
        cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(dy);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// ---- the one-column Q8_0 kernel at the draft chain's projection and head shapes, and short rows (the small-K
// layout): bitwise equal to column 0 of a two-column call and to the cache-streaming variant
// (native_q8_0_mmvq_stream), and within float rounding of a float64 reference on the same bytes
struct Q80Geom {
    int n_in, n_out;
};
const Q80Geom Q80_GEOMS[] = {{2560, 12288}, {2560, 40525}, {6144, 2560}, {2560, 512}, {2560, 2048}, {512, 640},
                            {992, 7}, {1024, 130}, {2560, 1}};

double half_to_double(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : std::ldexp((double) (m + 1024), e - 25);
    return (h >> 15) ? -v : v;
}

bool compare_q80(const Q80Geom& g, cudaStream_t s) {
    namespace k = basalt::kernels;
    constexpr int Q8_0 = 8, BYTES = 34;
    const std::size_t wbytes = k::native_mmvq_weight_bytes(Q8_0, g.n_in, g.n_out);
    const std::size_t qcol = k::native_q8_1_bytes(g.n_in, 1);
    std::mt19937 rng(4242u + (unsigned) g.n_in + (unsigned) g.n_out);
    std::vector<uint8_t> w(wbytes);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (std::size_t b = 0; b < wbytes / BYTES; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[b * BYTES], &h, 2);
    }
    std::vector<float> x((std::size_t) 2 * g.n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int i = 0; i < g.n_in; ++i) x[i] = x[g.n_in + i] = nd(rng);
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *y1 = nullptr, *y2 = nullptr, *y3 = nullptr;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc") || !ck(cudaMalloc(&dq, 2 * qcol), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&y1, (std::size_t) g.n_out * 4), "malloc") ||
        !ck(cudaMalloc(&y2, (std::size_t) 2 * g.n_out * 4), "malloc") || !ck(cudaMalloc(&y3, (std::size_t) g.n_out * 4), "malloc"))
        return false;
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(y1, 0xff, (std::size_t) g.n_out * 4);
    cudaMemset(y2, 0xfe, (std::size_t) 2 * g.n_out * 4);
    cudaMemset(y3, 0xfd, (std::size_t) g.n_out * 4);
    k::quantize_q8_1_rows(dx, 2, g.n_in, dq, s);
    k::native_mmvq(Q8_0, dw, dq, y1, g.n_in, g.n_out, 1, s);
    k::native_mmvq(Q8_0, dw, dq, y2, g.n_in, g.n_out, 2, s);
    k::native_q8_0_mmvq_stream(dw, dq, y3, g.n_in, g.n_out, s);
    std::vector<uint8_t> xq(2 * qcol);
    std::vector<float> a(g.n_out), b(2 * (std::size_t) g.n_out), c(g.n_out);
    const bool ok_copy = ck(cudaStreamSynchronize(s), "mmvq") &&
                         ck(cudaMemcpy(xq.data(), dq, 2 * qcol, cudaMemcpyDeviceToHost), "read") &&
                         ck(cudaMemcpy(a.data(), y1, a.size() * 4, cudaMemcpyDeviceToHost), "read") &&
                         ck(cudaMemcpy(b.data(), y2, b.size() * 4, cudaMemcpyDeviceToHost), "read") &&
                         ck(cudaMemcpy(c.data(), y3, c.size() * 4, cudaMemcpyDeviceToHost), "read");
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(y1); cudaFree(y2); cudaFree(y3);
    if (!ok_copy) return false;
    long long diff = 0, diff_stream = 0;
    double worst = 0.0, scale = 0.0;
    const int nb = g.n_in / 32;
    for (int r = 0; r < g.n_out; ++r) {
        double ref = 0.0;
        for (int blk = 0; blk < nb; ++blk) {
            const uint8_t* wb = &w[((std::size_t) r * nb + blk) * BYTES];
            const uint8_t* xb = &xq[(std::size_t) blk * 36];
            uint16_t hw, hx;
            std::memcpy(&hw, wb, 2);
            std::memcpy(&hx, xb, 2);
            long long dot = 0;
            for (int i = 0; i < 32; ++i) dot += (long long) (int8_t) wb[2 + i] * (int8_t) xb[4 + i];
            ref += half_to_double(hw) * half_to_double(hx) * (double) dot;
        }
        uint32_t ua, ub, uc;
        std::memcpy(&ua, &a[r], 4);
        std::memcpy(&ub, &b[r], 4);
        std::memcpy(&uc, &c[r], 4);
        diff += ua != ub;
        diff_stream += ua != uc;
        worst = std::max(worst, std::fabs((double) a[r] - ref));
        scale = std::max(scale, std::fabs(ref));
    }
    const bool ok = diff == 0 && diff_stream == 0 && worst <= 1e-4 * (scale + 1e-30);
    std::printf("Q8_0 T=1 %5d x %5d: %lld differ from the two-column call, %lld from the streamed variant, max abs err "
                "%.3e of %.3e  %s\n", g.n_in, g.n_out, diff, diff_stream, worst, scale, ok ? "ok" : "FAIL");
    return ok;
}

int q80_section(cudaStream_t s) {
    std::printf("\n=== Q8_0 one column ===\n");
    int bad = 0;
    for (const Q80Geom& g : Q80_GEOMS) bad += !compare_q80(g, s);
    return bad;
}

// ---- native_q8_0_mmvq_segments: row ranges of one matrix with their own inputs in one launch, bitwise against a
// native_mmvq call per range, at Inkling 2's attention projection (q 6552 rows, k and v 1056 each, n_in 2304: the q range
// ends inside a 16-row tile) and at T = 1..8 (every kernel the calls take: one-row, columns, multi, tensor cores)
int q80_segments_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== Q8_0 segments ===\n");
    constexpr int Q8_0 = 8, BYTES = 34, N_IN = 2304;
    const int rows0[3] = {0, 6552, 7608}, nout[3] = {6552, 1056, 1056}, total = 8664;
    const std::size_t wbytes = k::native_mmvq_weight_bytes(Q8_0, N_IN, total), row_bytes = wbytes / total;
    const std::size_t qcol = k::native_q8_1_bytes(N_IN, 1);
    std::mt19937 rng(777u);
    std::vector<uint8_t> w(wbytes);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (std::size_t b = 0; b < wbytes / BYTES; ++b) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[b * BYTES], &h, 2);
    }
    std::vector<float> x((std::size_t) 3 * 8 * N_IN);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    uint8_t *dw = nullptr, *dq = nullptr;
    float *dx = nullptr, *ya = nullptr, *yb = nullptr;
    const std::size_t ybytes = (std::size_t) 8 * total * 4;
    if (!ck(cudaMalloc(&dw, wbytes), "malloc") || !ck(cudaMalloc(&dq, 3 * 8 * qcol), "malloc") ||
        !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&ya, ybytes), "malloc") ||
        !ck(cudaMalloc(&yb, ybytes), "malloc"))
        return 1;
    cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    k::quantize_q8_1_rows(dx, 3 * 8, N_IN, dq, s);
    int bad = 0;
    for (int T = 1; T <= 8; ++T) {
        cudaMemset(ya, 0xff, ybytes);
        cudaMemset(yb, 0xfe, ybytes);
        k::Q80Segments sg;
        sg.n = 3;
        std::size_t yoff = 0;
        for (int i = 0; i < 3; ++i) {
            sg.row0[i] = rows0[i];
            sg.n_out[i] = nout[i];
            sg.x[i] = dq + (std::size_t) i * 8 * qcol;
            sg.y[i] = ya + yoff;
            k::native_mmvq(Q8_0, dw + rows0[i] * row_bytes, sg.x[i], yb + yoff, N_IN, nout[i], T, s);
            yoff += (std::size_t) T * nout[i];
        }
        k::native_q8_0_mmvq_segments(dw, sg, N_IN, T, s);
        std::vector<float> a(yoff), b(yoff);
        if (!ck(cudaStreamSynchronize(s), "segments") || !ck(cudaMemcpy(a.data(), ya, yoff * 4, cudaMemcpyDeviceToHost), "read") ||
            !ck(cudaMemcpy(b.data(), yb, yoff * 4, cudaMemcpyDeviceToHost), "read"))
            return bad + 1;
        long long diff = 0, nonfinite = 0;
        for (std::size_t i = 0; i < yoff; ++i) {
            diff += std::memcmp(&a[i], &b[i], 4) != 0;
            nonfinite += !std::isfinite(a[i]);
        }
        const bool ok = diff == 0 && nonfinite == 0;
        bad += !ok;
        std::printf("Q8_0 segments T=%d (6552 + 1056 + 1056 rows of %d): %lld of %zu differ from a call per range, %lld non-finite  %s\n",
                    T, N_IN, diff, yoff, nonfinite, ok ? "ok" : "FAIL");
    }
    cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(ya); cudaFree(yb);
    return bad;
}

// ---- native_q8_0_mmvq_heads: n_heads block-diagonal Q8_0 products in one launch, bitwise against a call per head at
// the two per-head geometries GLM-5.3-Flash's MLA uses (k_b: 64 heads of 512 rows over 256 inputs, v_b: 64 heads of
// 256 rows over 512), and head 0 against a float64 reference over the dequantized weights.
int q80_heads_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== Q8_0 heads ===\n");
    constexpr int Q8_0 = 8, BYTES = 34;
    struct Geom { int n_in, n_out, heads; };
    const Geom geoms[2] = {{256, 512, 64}, {512, 256, 64}};
    int bad = 0;
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Geom& g : geoms) {
        const std::size_t nodes = (std::size_t) g.n_out * g.heads;
        const std::size_t wbytes = k::native_mmvq_weight_bytes(Q8_0, g.n_in, nodes);
        const std::size_t row_bytes = wbytes / nodes;
        std::vector<uint8_t> w(wbytes);
        for (auto& v : w) v = (uint8_t) (rng() & 0xff);
        for (std::size_t b = 0; b < wbytes / BYTES; ++b) {
            const uint16_t h = sane_half(rng);
            std::memcpy(&w[b * BYTES], &h, 2);
        }
        std::vector<float> x((std::size_t) g.heads * g.n_in);
        for (auto& v : x) v = nd(rng);
        uint8_t *dw = nullptr, *dq = nullptr;
        float *dx = nullptr, *ya = nullptr, *yb = nullptr;
        const std::size_t ybytes = nodes * 4, qbytes = k::native_q8_1_bytes(g.n_in, g.heads);
        if (!ck(cudaMalloc(&dw, wbytes), "malloc") || !ck(cudaMalloc(&dq, qbytes), "malloc") ||
            !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&ya, ybytes), "malloc") ||
            !ck(cudaMalloc(&yb, ybytes), "malloc"))
            return bad + 1;
        cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        k::quantize_q8_1_rows(dx, g.heads, g.n_in, dq, s);
        cudaMemset(ya, 0xff, ybytes);
        cudaMemset(yb, 0xfe, ybytes);
        const std::size_t qrow = k::native_q8_1_bytes(g.n_in, 1);
        for (int h = 0; h < g.heads; ++h)
            k::native_mmvq(Q8_0, dw + (std::size_t) h * g.n_out * row_bytes, dq + (std::size_t) h * qrow,
                           yb + (std::size_t) h * g.n_out, g.n_in, g.n_out, 1, s);
        k::native_q8_0_mmvq_heads(dw, dq, ya, g.n_in, g.n_out, g.heads, s);
        std::vector<float> a(nodes), b(nodes);
        std::vector<uint8_t> xq(qrow);   // head 0's q8_1 row, so the reference dequantizes what the kernel read
        if (!ck(cudaStreamSynchronize(s), "heads") ||
            !ck(cudaMemcpy(a.data(), ya, ybytes, cudaMemcpyDeviceToHost), "read") ||
            !ck(cudaMemcpy(b.data(), yb, ybytes, cudaMemcpyDeviceToHost), "read") ||
            !ck(cudaMemcpy(xq.data(), dq, qrow, cudaMemcpyDeviceToHost), "read"))
            return bad + 1;
        long long diff = 0, nonfinite = 0;
        for (std::size_t i = 0; i < nodes; ++i) {
            diff += std::memcmp(&a[i], &b[i], 4) != 0;
            nonfinite += !std::isfinite(a[i]);
        }
        // head 0 against the dequantized weights dotted with the dequantized activation, in double
        double worst = 0, scale = 0;
        for (int r = 0; r < g.n_out; ++r) {
            const uint8_t* wr = w.data() + (std::size_t) r * row_bytes;
            double ref = 0;
            for (int b = 0; b < g.n_in / 32; ++b) {
                const uint8_t* wb = wr + (std::size_t) b * BYTES;
                const uint8_t* xb = &xq[(std::size_t) b * 36];
                uint16_t hw, hx;
                std::memcpy(&hw, wb, 2);
                std::memcpy(&hx, xb, 2);
                long long dot = 0;
                for (int i = 0; i < 32; ++i) dot += (long long) (int8_t) wb[2 + i] * (int8_t) xb[4 + i];
                ref += half_to_double(hw) * half_to_double(hx) * (double) dot;
            }
            worst = std::max(worst, std::fabs((double) a[(std::size_t) r] - ref));
            scale = std::max(scale, std::fabs(ref));
        }
        const bool ok = diff == 0 && nonfinite == 0 && worst <= 1e-4 * (scale + 1e-30);
        bad += !ok;
        std::printf("Q8_0 heads n_in %d, %d x %d: %lld of %zu differ from a call per head, %lld non-finite, head 0 max "
                    "abs err %.3e of %.3e  %s\n", g.n_in, g.n_out, g.heads, diff, nodes, nonfinite, worst, scale,
                    ok ? "ok" : "FAIL");
        cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(ya); cudaFree(yb);
    }
    return bad;
}

// ---- Q8_0 MMA edge cases: minimum K (nb = 32), odd nb (33: unaligned row stride and partial last 8-block tile),
// 4-byte aligned weight pointer (16B-unaligned base), and head-sized n_out >= 65536 (T = 4..8, non-16-multiple rows),
// each compared bitwise against single-column calls.
int q80_mma_edges_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== Q8_0 MMA edge cases ===\n");
    constexpr int Q8_0 = 8, BYTES = 34;
    struct Edge { int n_in, n_out, w_off, t_lo, t_hi; const char* tag; };
    const Edge edges[] = {
        {1024,   517, 0, 7, 8, "min-K nb=32"},
        {1056,   517, 0, 7, 8, "odd nb=33"},
        {1280,   517, 4, 7, 8, "4B-aligned w"},
        {2048, 65553, 0, 4, 8, "head >=65536"},
    };
    int bad = 0;
    std::mt19937 rng(9001u);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const Edge& e : edges) {
        const std::size_t wbytes = k::native_mmvq_weight_bytes(Q8_0, e.n_in, e.n_out);
        const std::size_t qcol = k::native_q8_1_bytes(e.n_in, 1);
        std::vector<uint8_t> w(wbytes);
        for (auto& v : w) v = (uint8_t) (rng() & 0xff);
        for (std::size_t b = 0; b < wbytes / BYTES; ++b) {
            const uint16_t h = sane_half(rng);
            std::memcpy(&w[b * BYTES], &h, 2);
        }
        std::vector<float> x((std::size_t) e.t_hi * e.n_in);
        for (auto& v : x) v = nd(rng);
        uint8_t *dw = nullptr, *dq = nullptr;
        float *dx = nullptr, *ya = nullptr, *yb = nullptr;
        const std::size_t ybytes = (std::size_t) e.t_hi * e.n_out * 4;
        if (!ck(cudaMalloc(&dw, wbytes + e.w_off), "malloc") || !ck(cudaMalloc(&dq, (std::size_t) e.t_hi * qcol), "malloc") ||
            !ck(cudaMalloc(&dx, x.size() * 4), "malloc") || !ck(cudaMalloc(&ya, ybytes), "malloc") ||
            !ck(cudaMalloc(&yb, ybytes), "malloc"))
            return bad + 1;
        cudaMemcpy(dw + e.w_off, w.data(), wbytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        k::quantize_q8_1_rows(dx, e.t_hi, e.n_in, dq, s);
        for (int c = 0; c < e.t_hi; ++c)
            k::native_mmvq(Q8_0, dw + e.w_off, dq + (std::size_t) c * qcol, yb + (std::size_t) c * e.n_out, e.n_in, e.n_out, 1, s);
        for (int T = e.t_lo; T <= e.t_hi; ++T) {
            const std::size_t n = (std::size_t) T * e.n_out;
            cudaMemset(ya, 0xff, n * 4);
            k::native_mmvq(Q8_0, dw + e.w_off, dq, ya, e.n_in, e.n_out, T, s);
            std::vector<float> a(n), b(n);
            if (!ck(cudaStreamSynchronize(s), "q80 mma edge") ||
                !ck(cudaMemcpy(a.data(), ya, n * 4, cudaMemcpyDeviceToHost), "read") ||
                !ck(cudaMemcpy(b.data(), yb, n * 4, cudaMemcpyDeviceToHost), "read"))
                return bad + 1;
            long long diff = 0, nonfinite = 0;
            for (std::size_t i = 0; i < n; ++i) {
                diff += std::memcmp(&a[i], &b[i], 4) != 0;
                nonfinite += !std::isfinite(a[i]);
            }
            const bool ok = diff == 0 && nonfinite == 0;
            bad += !ok;
            std::printf("Q8_0 MMA %-13s %4d x %5d T=%d: %lld of %zu differ bitwise, %lld non-finite  %s\n",
                        e.tag, e.n_in, e.n_out, T, diff, n, nonfinite, ok ? "ok" : "FAIL");
        }
        cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(ya); cudaFree(yb);
    }
    return bad;
}

// The one-column Q8_0 kernel's time per call and its weight bytes' rate, at the shapes above (warm L2 excluded by
// cycling through enough distinct weights).
void bench_q80(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== --bench: Q8_0 one column, us per call (weights cycled past L2) ===\n");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const Q80Geom& g : Q80_GEOMS) {
        const std::size_t wbytes = k::native_mmvq_weight_bytes(8, g.n_in, g.n_out);
        const std::size_t stride = (wbytes + 255) / 256 * 256;   // every copy aligned
        const int copies = std::max<int>(2, (int) ((256u << 20) / stride));
        uint8_t* dw = nullptr;
        uint8_t* dq = nullptr;
        float *dx = nullptr, *dy = nullptr;
        if (!ck(cudaMalloc(&dw, stride * copies), "malloc") || !ck(cudaMalloc(&dq, k::native_q8_1_bytes(g.n_in, 1)), "malloc") ||
            !ck(cudaMalloc(&dx, (std::size_t) g.n_in * 4), "malloc") || !ck(cudaMalloc(&dy, (std::size_t) g.n_out * 4), "malloc"))
            return;
        cudaMemset(dw, 0x11, stride * copies);
        cudaMemset(dx, 0, (std::size_t) g.n_in * 4);
        k::quantize_q8_1_rows(dx, 1, g.n_in, dq, s);
        for (int r = 0; r < copies; ++r) k::native_mmvq(8, dw + stride * r, dq, dy, g.n_in, g.n_out, 1, s);
        const int N = copies * 4;
        double us[2] = {0, 0};
        for (int v = 0; v < 2; ++v) {   // plain, streamed
            cudaEventRecord(e0, s);
            for (int r = 0; r < N; ++r) {
                if (v == 0) k::native_mmvq(8, dw + stride * (r % copies), dq, dy, g.n_in, g.n_out, 1, s);
                else k::native_q8_0_mmvq_stream(dw + stride * (r % copies), dq, dy, g.n_in, g.n_out, s);
            }
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            us[v] = 1000.0 * ms / N;
        }
        std::printf("%5d -> %5d: %7.2f us  %6.0f GB/s, streamed %7.2f us (%.1f MB)\n", g.n_in, g.n_out, us[0],
                    wbytes / us[0] / 1e3, us[1], wbytes / 1e6);
        cudaFree(dw); cudaFree(dq); cudaFree(dx); cudaFree(dy);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) do_bench |= std::string(argv[i]) == "--bench";
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;

    Totals t;
    const int bad = sweep(s, t);
    const int bad_q80 = q80_section(s) + q80_segments_section(s) + q80_heads_section(s) + q80_mma_edges_section(s);
    if (do_bench) { bench_k45(s); bench_q80(s); }

    std::printf("\n%lld outputs compared, %lld differ bitwise, %lld non-finite\n", t.checked, t.diff, t.nonfinite);
    if (t.nonfinite != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %lld non-finite outputs from finite scales and activations: the bit comparison "
                    "is only meaningful on finite outputs.\n", t.nonfinite);
        return 1;
    }
    if (bad_q80 != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d one-column Q8_0 case(s) differ from the two-column call or the "
                    "float64 reference, or segmented launch(es) from a call per range.\n", bad_q80);
        return 1;
    }
    if (bad != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d case(s) differ from single-column calls or did not run. If they differ, "
                    "the sentence in native_mmvq.hpp does not hold, and neither does the bit-exactness verify.hpp claims.\n", bad);
        return 1;
    }
    if (t.powerless != 0) {
        std::printf("\nmmvq_multi_parity: FAILED (no power). In %d call(s) a changed activation code of the last column did not "
                    "move that column alone, so their pass above proves nothing.\n", t.powerless);
        return 1;
    }
    std::printf("\nmmvq_multi_parity: ok. Every column is bitwise equal to a single-column call, and one changed code moves its "
                "own column alone.\n");
    return 0;
}
