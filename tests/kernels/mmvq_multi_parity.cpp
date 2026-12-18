// tests/kernels/mmvq_multi_parity.cpp - the multi_exact contract of native_mmvq, tested bitwise.
//
//     build/mmvq_multi_parity
//
// WHY IT EXISTS.  `include/basalt/kernels/native_mmvq.hpp` says of `native_mmvq_set_multi_exact`:
//
//     "true (default): the ncols == 1 layout, every column bitwise equal to a single-column call"
//
// and `include/basalt/models/qwen4exp/decode/verify.hpp` counts "multi-column MMVQ in exact mode" among the reasons the verify window
// produces what greedy decode would, bit for bit.  Nothing tested that sentence: `iq_parity` calls `native_mmvq`
// with two columns and compares against a float64 reference at 2e-2, which cannot see a difference between one
// column and T columns.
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
// THE NEGATIVE CONTROL.  The same comparison with `multi_exact` off must find differences, or the test has no power
// and its pass means nothing.  Where it has power depends on T: in `native_mmvq.cu` the generic layout uses
// `NW = NCOLS <= 4 ? 4 : 2` warps, and with `WARPS = 4` and `BPI = F::BPI * NW / WARPS` it coincides with the
// exact layout at T <= 4.  So the control is ASSERTED on T > 4 for every case, and at T <= 4 its silence is
// reported as that coincidence rather than skipped.  The control needs a row long enough for the two layouts to
// group blocks differently: IQ4_XS takes 16 blocks per iteration with 4 warps and 8 with 2, so at n_in = 2048 (8
// blocks of 256) each thread holds at most one block in both layouts and they coincide; its case uses n_in = 4096.
//
// THE TENSOR-CORE PATH (MMVQ_MMA).  Where the device runs it, IQ4_XS calls with T > 1 in exact mode take
// native_iq4_xs_mma_kernel.  The last section turns it on with native_mmvq_set_mma and compares, on the same Q8_1
// bytes, its T-column call against the exact dp4a multi-column kernel (the setter off) and against T single-column
// calls (the ncols == 1 kernel, which the tensor-core path never replaces), bitwise, over row tails, rows of 1, 10,
// 16, 24 and 48 blocks, both block sizes the launcher picks, and weights / activations off their 8- and 16-byte
// alignment; the launch counter must move on every tensor-core call, or the check checked nothing.  With
// MMVQ_MMA=1 in the environment the sweeps above take it for their IQ4_XS case as well.
//
//     build/mmvq_multi_parity [--bench]      --bench: the dp4a and tensor-core kernels timed at the model's shapes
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
    {"IQ4_XS", 23, 4096, 512, 256, 136, {0, -1}},     // IQ4XSBlock: half d; n_in 4096, see THE NEGATIVE CONTROL
    {"Q5_K wide", 13, 4096, 2048, 256, 176, {0, 2}},
};

// a normal fp16 in +-[2^-10, 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

// T = 4 is the last width where the two layouts coincide, T = 5 the first where they differ
const int WIDTHS[] = {1, 2, 3, 4, 5, 6, 8};
constexpr int COINCIDE_MAX_T = 4;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

// Returns the number of outputs that differ bit for bit; counts the non-finite outputs and the differences on
// outputs that are finite in both paths.
long long compare(const Case& c, int T, cudaStream_t s, long long& nonfinite, long long& diff_finite, bool& ran) {
    ran = false;
    if (!basalt::kernels::native_mmvq_supported(c.type)) return -1;

    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out);
    const std::size_t qcol = basalt::kernels::native_q8_1_bytes(c.n_in, 1);   // Q8_1 bytes of ONE column
    const std::size_t qall = basalt::kernels::native_q8_1_bytes(c.n_in, T);
    if (qall != qcol * (std::size_t) T) {
        std::printf("%-12s T=%d: the Q8_1 bytes of T columns (%zu) are not T times those of one (%zu): the test "
                    "assumes contiguous columns and they are not\n", c.name, T, qall, qcol);
        return -1;
    }

    std::mt19937 rng(1234u + (unsigned) c.type * 97u + (unsigned) T);
    std::vector<uint8_t> w(wbytes);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const std::size_t n_blocks = (std::size_t) c.n_out * (std::size_t) (c.n_in / c.block_elems);
    if (n_blocks * (std::size_t) c.block_bytes != wbytes) {
        std::printf("%-12s T=%d: %zu blocks of %d bytes are not the %zu weight bytes native_mmvq expects\n", c.name,
                    T, n_blocks, c.block_bytes, wbytes);
        return -1;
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
        return -1;
    if (!ck(cudaMemcpy(dw, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return -1;

    // ONE quantization, shared by both paths: the quantization is not under test
    basalt::kernels::quantize_q8_1_rows(dx, T, c.n_in, xq, s);
    if (!ck(cudaStreamSynchronize(s), "quantize")) return -1;

    try {
        basalt::kernels::native_mmvq(c.type, dw, xq, dmulti, c.n_in, c.n_out, T, s);
        for (int j = 0; j < T; ++j)
            basalt::kernels::native_mmvq(c.type, dw, (const uint8_t*) xq + (std::size_t) j * qcol,
                                         dsingle + (std::size_t) j * c.n_out, c.n_in, c.n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("%-12s T=%d: %s\n", c.name, T, e.what());
        return -1;
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return -1;

    std::vector<uint32_t> a((std::size_t) T * c.n_out), b(a.size());
    if (!ck(cudaMemcpy(a.data(), dmulti, ybytes, cudaMemcpyDeviceToHost), "read multi") ||
        !ck(cudaMemcpy(b.data(), dsingle, ybytes, cudaMemcpyDeviceToHost), "read single"))
        return -1;

    long long diff = 0;
    nonfinite = 0;
    diff_finite = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        const bool both_finite = std::isfinite(fa) && std::isfinite(fb);
        if (!both_finite) ++nonfinite;
        if (a[i] != b[i]) {
            ++diff;
            if (both_finite) ++diff_finite;
        }
    }
    cudaFree(dw); cudaFree(xq); cudaFree(dx); cudaFree(dmulti); cudaFree(dsingle);
    ran = true;
    return diff;
}

struct Totals {
    long long checked = 0, diff = 0, diff_finite = 0, nonfinite = 0;   // all widths
    long long diff_finite_wide = 0;                                     // T > COINCIDE_MAX_T only
    int powerless_cases = 0;   // cases where the control found no difference at any T > COINCIDE_MAX_T
};

int sweep(bool exact, cudaStream_t s, Totals& t) {
    basalt::kernels::native_mmvq_set_multi_exact(exact);
    if (basalt::kernels::native_mmvq_multi_exact() != exact) {
        std::printf("native_mmvq_multi_exact() does not reflect what was set\n");
        return 1;
    }
    std::printf("\n=== multi_exact %s ===\n", exact ? "ON (the default)" : "off (negative control)");
    std::printf("%-12s %3s %10s %10s %14s %10s\n", "type", "T", "outputs", "bits diff", "finite diff", "nonfinite");
    int bad = 0;
    for (const Case& c : CASES) {
        long long case_wide = 0;
        for (int T : WIDTHS) {
            long long nf = 0, dfin = 0;
            bool ran = false;
            const long long diff = compare(c, T, s, nf, dfin, ran);
            if (!ran) { ++bad; continue; }
            const long long n = (long long) T * c.n_out;
            t.checked += n;
            t.diff += diff;
            t.diff_finite += dfin;
            t.nonfinite += nf;
            if (T > COINCIDE_MAX_T) { t.diff_finite_wide += dfin; case_wide += dfin; }
            const char* verdict;
            if (exact) verdict = diff == 0 ? "ok" : "FAIL";
            else if (dfin > 0) verdict = "control sees it";
            else verdict = T <= COINCIDE_MAX_T ? "layouts coincide here (NW = 4)" : "no power at this T";
            std::printf("%-12s %3d %10lld %10lld %14lld %10lld  %s\n", c.name, T, n, diff, dfin, nf, verdict);
            if (exact && diff != 0) ++bad;
        }
        if (!exact && case_wide == 0) ++t.powerless_cases;
    }
    return bad;
}

// ---- the tensor-core path
struct MmaCase {
    int n_in, n_out;
};
// row tails (n_out % 16, % 32), 1 / 10 / 16 / 24 / 48 blocks per row, and n_out large enough for 32-row blocks
const MmaCase MMA_CASES[] = {
    {256, 40}, {2560, 1000}, {4096, 520}, {6144, 2560}, {12288, 300}, {512, 8200}, {2560, 10240},
};
constexpr int IQ4XS = 23, IQ4XS_BYTES = 136;

struct Buffers {
    uint8_t* w = nullptr;   // the weights at w + w_off
    uint8_t* xq = nullptr;  // the Q8_1 bytes at xq + x_off
    float* x = nullptr;
    float* y_mma = nullptr;
    float* y_old = nullptr;
    float* y_one = nullptr;
    Buffers() = default;
    Buffers(const Buffers&) = delete;
    Buffers& operator=(const Buffers&) = delete;
    ~Buffers() {
        cudaFree(w); cudaFree(xq); cudaFree(x); cudaFree(y_mma); cudaFree(y_old); cudaFree(y_one);
    }
};

// random IQ4_XS weights with sane fp16 scales and normal activations, quantized once; offsets in bytes (multiples of 4)
bool fill(Buffers& b, int n_in, int n_out, int T, int w_off, int x_off, unsigned seed, cudaStream_t s) {
    const std::size_t wbytes = basalt::kernels::native_mmvq_weight_bytes(IQ4XS, n_in, n_out);
    const std::size_t qall = basalt::kernels::native_q8_1_bytes(n_in, T);
    const std::size_t ybytes = (std::size_t) T * n_out * 4;
    std::mt19937 rng(seed);
    std::vector<uint8_t> w(wbytes);
    for (auto& v : w) v = (uint8_t) (rng() & 0xff);
    for (std::size_t k = 0; k < wbytes / IQ4XS_BYTES; ++k) {
        const uint16_t h = sane_half(rng);
        std::memcpy(&w[k * IQ4XS_BYTES], &h, 2);
    }
    std::vector<float> x((std::size_t) T * n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    if (!ck(cudaMalloc(&b.w, wbytes + 16), "malloc w") || !ck(cudaMalloc(&b.xq, qall + 16), "malloc xq") ||
        !ck(cudaMalloc(&b.x, x.size() * 4), "malloc x") || !ck(cudaMalloc(&b.y_mma, ybytes), "malloc y") ||
        !ck(cudaMalloc(&b.y_old, ybytes), "malloc y") || !ck(cudaMalloc(&b.y_one, ybytes), "malloc y"))
        return false;
    if (!ck(cudaMemcpy(b.w + w_off, w.data(), wbytes, cudaMemcpyHostToDevice), "copy w") ||
        !ck(cudaMemcpy(b.x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy x"))
        return false;
    // the outputs start as three different byte patterns: an output a path does not write cannot compare equal
    if (!ck(cudaMemset(b.y_mma, 0xff, ybytes), "memset") || !ck(cudaMemset(b.y_old, 0xfe, ybytes), "memset") ||
        !ck(cudaMemset(b.y_one, 0xfd, ybytes), "memset"))
        return false;
    basalt::kernels::quantize_q8_1_rows(b.x, T, n_in, b.xq + x_off, s);
    return ck(cudaStreamSynchronize(s), "quantize");
}

long long count_diff(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b, long long& nonfinite) {
    long long diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        float fa, fb;
        std::memcpy(&fa, &a[i], 4);
        std::memcpy(&fb, &b[i], 4);
        if (!std::isfinite(fa) || !std::isfinite(fb)) ++nonfinite;
        diff += a[i] != b[i];
    }
    return diff;
}

// One case: the tensor-core call against the dp4a multi-column call and T single-column calls.  False on a
// difference, a non-finite output, a call that did not take the tensor-core kernel, or an error.
bool compare_mma(const MmaCase& c, int T, int w_off, int x_off, cudaStream_t s) {
    namespace k = basalt::kernels;
    Buffers b;
    if (!fill(b, c.n_in, c.n_out, T, w_off, x_off, 777u + (unsigned) c.n_in * 3u + (unsigned) c.n_out + (unsigned) T,
              s))
        return false;
    const uint8_t* w = b.w + w_off;
    const uint8_t* xq = b.xq + x_off;
    const std::size_t qcol = k::native_q8_1_bytes(c.n_in, 1);
    long launches = 0;
    try {
        k::native_mmvq_set_mma(true);
        const long before = k::native_mmvq_mma_launches();
        k::native_mmvq(IQ4XS, w, xq, b.y_mma, c.n_in, c.n_out, T, s);
        launches = k::native_mmvq_mma_launches() - before;
        k::native_mmvq_set_mma(false);
        k::native_mmvq(IQ4XS, w, xq, b.y_old, c.n_in, c.n_out, T, s);
        for (int j = 0; j < T; ++j)
            k::native_mmvq(IQ4XS, w, xq + (std::size_t) j * qcol, b.y_one + (std::size_t) j * c.n_out, c.n_in,
                           c.n_out, 1, s);
    } catch (const std::exception& e) {
        std::printf("IQ4_XS %5d x %5d T=%d: %s\n", c.n_in, c.n_out, T, e.what());
        return false;
    }
    if (!ck(cudaStreamSynchronize(s), "mmvq")) return false;
    const std::size_t n = (std::size_t) T * c.n_out;
    std::vector<uint32_t> ym(n), yo(n), y1(n);
    if (!ck(cudaMemcpy(ym.data(), b.y_mma, n * 4, cudaMemcpyDeviceToHost), "read") ||
        !ck(cudaMemcpy(yo.data(), b.y_old, n * 4, cudaMemcpyDeviceToHost), "read") ||
        !ck(cudaMemcpy(y1.data(), b.y_one, n * 4, cudaMemcpyDeviceToHost), "read"))
        return false;
    long long nonfinite = 0;
    const long long d_old = count_diff(ym, yo, nonfinite);
    const long long d_one = count_diff(ym, y1, nonfinite);
    const bool ok = launches == 1 && d_old == 0 && d_one == 0 && nonfinite == 0;
    std::printf("IQ4_XS %5d x %5d T=%d%s: %7zu outputs, %lld differ from the dp4a multi-column call, %lld from the "
                "single-column calls, %lld non-finite%s  %s\n", c.n_in, c.n_out, T,
                w_off || x_off ? " (off-aligned)" : "", n, d_old, d_one, nonfinite,
                launches == 1 ? "" : ", the tensor-core kernel did not run", ok ? "ok" : "FAIL");
    return ok;
}

int mma_section(cudaStream_t s) {
    namespace k = basalt::kernels;
    std::printf("\n=== tensor-core IQ4_XS (MMVQ_MMA) ===\n");
    if (!k::native_mmvq_mma_available()) {
        std::printf("not available on this device or build (needs int8 tensor cores): skipped\n");
        return 0;
    }
    const bool env = k::native_mmvq_mma();
    int bad = 0;
    for (const MmaCase& c : MMA_CASES) {
        for (int T = 2; T <= 8; ++T) bad += !compare_mma(c, T, 0, 0, s);
        for (int T : {3, 8}) bad += !compare_mma(c, T, 4, 4, s);   // the 4-byte copies
    }
    k::native_mmvq_set_mma(env);
    return bad;
}

void bench(cudaStream_t s) {
    namespace k = basalt::kernels;
    if (!k::native_mmvq_mma_available()) {
        std::printf("\n--bench: the tensor-core kernel is not available here\n");
        return;
    }
    const bool env = k::native_mmvq_mma();
    const MmaCase shapes[] = {{2560, 10240}, {6144, 2560}, {2560, 12288}};
    std::printf("\n=== --bench: IQ4_XS us per call, dp4a exact / tensor-core ===\n");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const MmaCase& c : shapes) {
        std::printf("%5d -> %5d:", c.n_in, c.n_out);
        for (int T = 2; T <= 8; ++T) {
            Buffers b;
            if (!fill(b, c.n_in, c.n_out, T, 0, 0, 99u, s)) break;
            float us[2] = {0, 0};
            for (int mma = 0; mma < 2; ++mma) {
                k::native_mmvq_set_mma(mma == 1);
                constexpr int N = 200;
                for (int r = 0; r < 20; ++r) k::native_mmvq(IQ4XS, b.w, b.xq, b.y_old, c.n_in, c.n_out, T, s);
                cudaEventRecord(e0, s);
                for (int r = 0; r < N; ++r) k::native_mmvq(IQ4XS, b.w, b.xq, b.y_old, c.n_in, c.n_out, T, s);
                cudaEventRecord(e1, s);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                us[mma] = 1000.0f * ms / N;
            }
            std::printf("  T%d %.1f/%.1f", T, us[0], us[1]);
        }
        std::printf("\n");
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    k::native_mmvq_set_mma(env);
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

// Multi-matrix int8-row parity and microbench: fused calls match single-column calls bit for bit
// across ncols = 1..16 and agree with a float64 reference.
int i8row_multi_section(cudaStream_t s) {
    std::mt19937 rng(0x51a8c0deu);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f), sdist(0.01f, 0.25f);
    struct Shape { int n_in, n_out, n_mats; };
    const Shape shapes[] = {{2048, 512, 2}, {512, 2048, 2}, {2048, 527, 3}};
    const int ts[] = {1, 2, 3, 4, 6, 8, 12, 16};
    int bad = 0;
    double worst_abs = 0.0, worst_rel = 0.0;
    for (const Shape& sh : shapes) {
        const int max_t = 16;
        const size_t w_bytes = (size_t) sh.n_out * sh.n_in + (size_t) sh.n_out * sizeof(float);
        const size_t q_stride = (size_t) (sh.n_in / 32) * 36;
        std::vector<float> hx((size_t) max_t * sh.n_in);
        for (float& v : hx) v = fdist(rng);
        float* dx = nullptr; uint8_t* dq = nullptr;
        if (!ck(cudaMalloc(&dx, hx.size() * sizeof(float)), "i8m dx") ||
            !ck(cudaMalloc(&dq, (size_t) max_t * q_stride), "i8m dq")) return 1;
        cudaMemcpyAsync(dx, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice, s);
        basalt::kernels::native_quantize_q8_1(dx, dq, sh.n_in, max_t, s);
        std::vector<std::vector<uint8_t>> hw(sh.n_mats, std::vector<uint8_t>(w_bytes));
        std::vector<void*> dw(sh.n_mats, nullptr);
        std::vector<float*> dy_m(sh.n_mats, nullptr), dy_1(sh.n_mats, nullptr);
        for (int m = 0; m < sh.n_mats; ++m) {
            auto* codes = reinterpret_cast<int8_t*>(hw[m].data());
            for (size_t i = 0; i < (size_t) sh.n_out * sh.n_in; ++i) codes[i] = (int8_t) idist(rng);
            auto* sc = reinterpret_cast<float*>(hw[m].data() + (size_t) sh.n_out * sh.n_in);
            for (int r = 0; r < sh.n_out; ++r) sc[r] = sdist(rng);
            cudaMalloc(&dw[m], w_bytes);
            cudaMalloc(&dy_m[m], (size_t) max_t * sh.n_out * sizeof(float));
            cudaMalloc(&dy_1[m], (size_t) max_t * sh.n_out * sizeof(float));
            cudaMemcpyAsync(dw[m], hw[m].data(), w_bytes, cudaMemcpyHostToDevice, s);
        }
        for (int m = 0; m < sh.n_mats; ++m)
            for (int c = 0; c < max_t; ++c)
                basalt::kernels::native_i8row_mmvq(dw[m], dq + (size_t) c * q_stride, dy_1[m] + (size_t) c * sh.n_out, sh.n_in, sh.n_out, 1, s);
        cudaStreamSynchronize(s);
        std::vector<std::vector<float>> ref(sh.n_mats, std::vector<float>((size_t) max_t * sh.n_out));
        for (int m = 0; m < sh.n_mats; ++m)
            cudaMemcpy(ref[m].data(), dy_1[m], ref[m].size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int T : ts) {
            basalt::kernels::I8RowMat mats[3]{};
            for (int m = 0; m < sh.n_mats; ++m) mats[m] = {dw[m], dy_m[m], sh.n_out};
            basalt::kernels::native_i8row_mmvq_multi(mats, sh.n_mats, dq, sh.n_in, T, s);
            cudaStreamSynchronize(s);
            for (int m = 0; m < sh.n_mats; ++m) {
                std::vector<float> got((size_t) T * sh.n_out);
                cudaMemcpy(got.data(), dy_m[m], got.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < got.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &got[i], 4); std::memcpy(&b, &ref[m][i], 4);
                    if (!std::isfinite(got[i]) || a != b) { ++bad; break; }
                }
            }
            if (T == 8) {
                const auto* codes = reinterpret_cast<const int8_t*>(hw[0].data());
                const auto* sc = reinterpret_cast<const float*>(hw[0].data() + (size_t) sh.n_out * sh.n_in);
                for (int r = 0; r < std::min(sh.n_out, 32); ++r) {
                    double dref = 0.0;
                    for (int k = 0; k < sh.n_in; ++k) dref += (double) codes[(size_t) r * sh.n_in + k] * (double) hx[k];
                    dref *= (double) sc[r];
                    const double err = std::fabs((double) ref[0][r] - dref);
                    worst_abs = std::max(worst_abs, err);
                    if (std::fabs(dref) > 1.0) worst_rel = std::max(worst_rel, err / std::fabs(dref));
                }
            }
        }
        for (int m = 0; m < sh.n_mats; ++m) { cudaFree(dw[m]); cudaFree(dy_m[m]); cudaFree(dy_1[m]); }
        cudaFree(dx); cudaFree(dq);
    }
    std::printf("i8row multi parity: %s (bad=%d, vs fp64 max_abs=%.3e max_rel=%.3e)\n", bad == 0 ? "PASS" : "FAIL", bad, worst_abs, worst_rel);
    return bad;
}

void bench_i8row_multi(cudaStream_t s) {
    const int ts[] = {4, 6, 8, 12, 16};
    const int n_in = 2048, n_out = 512, N = 400;
    const size_t wb = (size_t) n_out * n_in + (size_t) n_out * sizeof(float);
    const size_t qs = (size_t) (n_in / 32) * 36;
    void *w0 = nullptr, *w1 = nullptr; uint8_t* dq = nullptr; float *y0 = nullptr, *y1 = nullptr;
    cudaMalloc(&w0, wb); cudaMalloc(&w1, wb); cudaMalloc(&dq, 16 * qs);
    cudaMalloc(&y0, (size_t) 16 * n_out * 4); cudaMalloc(&y1, (size_t) 16 * n_out * 4);
    cudaMemset(w0, 0, wb); cudaMemset(w1, 0, wb); cudaMemset(dq, 0, 16 * qs);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::printf("\n--- i8row multi bench: 2x[%d x %d] ---\n", n_out, n_in);
    for (int T : ts) {
        basalt::kernels::I8RowMat mats[2] = {{w0, y0, n_out}, {w1, y1, n_out}};
        for (int i = 0; i < 20; ++i) basalt::kernels::native_i8row_mmvq_multi(mats, 2, dq, n_in, T, s);
        cudaStreamSynchronize(s);
        cudaEventRecord(e0, s);
        for (int i = 0; i < N; ++i) basalt::kernels::native_i8row_mmvq_multi(mats, 2, dq, n_in, T, s);
        cudaEventRecord(e1, s); cudaEventSynchronize(e1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / N;
        std::printf("  i8row 2x[%d x %d] T=%2d: %6.2f us  %6.1f GB/s\n", n_out, n_in, T, us, (2.0 * wb) / us / 1e3);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(w0); cudaFree(w1); cudaFree(dq); cudaFree(y0); cudaFree(y1);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) do_bench |= std::string(argv[i]) == "--bench";
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;

    Totals on, off;
    const int bad = sweep(true, s, on);
    const int bad_off = sweep(false, s, off);
    basalt::kernels::native_mmvq_set_multi_exact(true);   // back to the default
    const int bad_mma = mma_section(s);
    const int bad_q80 = q80_section(s) + q80_segments_section(s) + q80_heads_section(s) + q80_mma_edges_section(s) + i8row_multi_section(s);
    if (do_bench) { bench(s); bench_q80(s); bench_i8row_multi(s); }

    std::printf("\nmulti_exact on:   %lld outputs compared, %lld differ bitwise, %lld non-finite\n",
                on.checked, on.diff, on.nonfinite);
    std::printf("multi_exact off:  %lld outputs compared, %lld differ bitwise (%lld on finite outputs, %lld at T > %d)\n",
                off.checked, off.diff, off.diff_finite, off.diff_finite_wide, COINCIDE_MAX_T);

    if (on.nonfinite != 0 || off.nonfinite != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %lld non-finite outputs from finite scales and activations: the "
                    "bit comparison is only meaningful on finite outputs.\n", on.nonfinite + off.nonfinite);
        return 1;
    }
    if (bad_q80 != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d one-column Q8_0 case(s) differ from the two-column call or the "
                    "float64 reference, or segmented launch(es) from a call per range.\n", bad_q80);
        return 1;
    }
    if (bad_mma != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d tensor-core IQ4_XS case(s) differ from the dp4a kernels, have "
                    "non-finite outputs, did not take the tensor-core kernel or did not run.\n", bad_mma);
        return 1;
    }
    if (bad != 0 || bad_off != 0) {
        std::printf("\nmmvq_multi_parity: FAILED. %d case(s) with multi_exact on differ from single-column calls "
                    "or did not run, %d case(s) did not run with it off. If they differ, the sentence in "
                    "native_mmvq.hpp does not hold, and neither does the bit-exactness verify.hpp claims.\n",
                    bad, bad_off);
        return 1;
    }
    // THE NEGATIVE CONTROL, asserted where it can see something: past T = 4 the generic layout is a different one,
    // so if it still finds no difference the comparison cannot tell the layouts apart and the pass proves nothing.
    if (off.powerless_cases != 0) {
        std::printf("\nmmvq_multi_parity: FAILED (no power). In %d case(s) no output differs with multi_exact off at "
                    "any T > %d, where the generic layout is not the exact one: for those cases this comparison "
                    "cannot tell the two layouts apart, so their pass above proves nothing.\n", off.powerless_cases,
                    COINCIDE_MAX_T);
        return 1;
    }
    std::printf("\nmmvq_multi_parity: ok. With multi_exact on every column is bitwise equal to a single-column "
                "call; with it off the control finds differences at T > %d in every case, so the comparison has "
                "power.\n",
                COINCIDE_MAX_T);
    return 0;
}
