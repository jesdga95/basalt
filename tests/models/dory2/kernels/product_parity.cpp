// tests/models/dory2/kernels/product_parity.cpp - the window GEMM's products at the model's shapes against a double-precision
// CPU reference: NVFP4 as planes, NVFP4 and MXFP8 expanded to BF16 (expand.hpp); the expansion exact (or counted), each row
// bitwise equal to its own single-row call, the padding untouched, scale_rows once.
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "models/dory2/kernels/expand.hpp"
#include "models/dory2/matrix.hpp"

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

using basalt::models::dory2::expand_bf16;
using basalt::models::dory2::kTypeMxfp8;
using basalt::models::dory2::kTypeNvfp4;
using basalt::models::dory2::packed_bytes;
using basalt::models::dory2::scale_rows;
namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

constexpr double kBound = 1e-5;  // relative to sum |w x|: the tensor cores sum in fp32 (window_gemm_parity allows 5e-5)
constexpr int kTmax = 128;
constexpr float kSentinel = -777.0f;
const int kTs[] = {1, 8, 9, 16, 17, 33, 49, 64, 65, 128};
int g_failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

#define CUDA_OK(x)                                                                              \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);        \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

template <typename T>
T* dev_alloc(size_t n) {
    T* p = nullptr;
    CUDA_OK(cudaMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    return p;
}

template <typename T>
T* dev_upload(const std::vector<T>& h) {
    T* p = dev_alloc<T>(h.size());
    CUDA_OK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Host bf16: round to nearest even, and back.
uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf16_value(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float bf16_round(float f) { return bf16_value(bf16_bits(f)); }

// Random weight bytes in valid ranges: positive E4M3 scales (exponent 1..14), MXFP8 exponents dlo..dhi, codes any value
// except the E4M3 NaN pattern.
std::vector<uint8_t> random_matrix(int type, int64_t K, int64_t rows, int dlo, int dhi, std::mt19937& rng) {
    const size_t bytes = packed_bytes(type, K, rows);
    const int bsize = type == kTypeNvfp4 ? 36 : 132;
    std::vector<uint8_t> w(bytes);
    std::uniform_int_distribution<int> any(0, 255), e_nv(1, 14), mant(0, 7), e_mx(dlo, dhi);
    for (size_t b = 0; b < bytes / bsize; ++b) {
        uint8_t* blk = &w[b * bsize];
        for (int s = 0; s < 4; ++s) {
            blk[s] = type == kTypeNvfp4 ? (uint8_t) ((e_nv(rng) << 3) | mant(rng)) : (uint8_t) e_mx(rng);
        }
        for (int i = 4; i < bsize; ++i) {
            uint8_t c = (uint8_t) any(rng);
            if (type == kTypeMxfp8 && (c & 0x7F) == 0x7F) c = 0x7E;
            blk[i] = c;
        }
    }
    return w;
}

// Reference decoders, written from the header's text.
double e2m1(int n) {
    static const double t[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    const double v = t[n & 7];
    return (n & 8) ? -v : v;
}

double e4m3(int b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return (b & 0x80) ? -v : v;
}

// Weight (r, i) of the matrix, decoded without scale.
double weight(int type, const uint8_t* w, int64_t K, int64_t r, int64_t i) {
    const int64_t values = type == kTypeNvfp4 ? 64 : 128, bsize = type == kTypeNvfp4 ? 36 : 132;
    const uint8_t* blk = w + (r * (K / values) + i / values) * bsize;
    const int64_t v = i % values, s = v / (values / 4);
    if (type == kTypeNvfp4) {
        const int64_t j = v % 16;
        const uint8_t byte = blk[4 + 8 * s + (j % 8)];
        return e2m1(j < 8 ? (byte & 15) : (byte >> 4)) * e4m3(blk[s]);
    }
    return e4m3(blk[4 + v]) * std::ldexp(1.0, (int) blk[s] - 127);
}

// ref[t * rows + r] = sum_i w x, mag = sum |w x|, over kTmax rows of xb ([kTmax][ldx], bf16 values); the weights are the
// decode rounded to bf16 (exact but the underflow case); threads split the output rows.
void reference(int type, const uint8_t* w, const std::vector<float>& xb, int64_t ldx, int64_t K, int64_t rows,
               std::vector<double>& ref, std::vector<double>& mag) {
    ref.assign((size_t) kTmax * rows, 0.0);
    mag.assign((size_t) kTmax * rows, 0.0);
    const unsigned nt = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned k = 0; k < nt; ++k) {
        pool.emplace_back([&, k] {
            std::vector<double> wr((size_t) K);
            for (int64_t r = k; r < rows; r += nt) {
                for (int64_t i = 0; i < K; ++i) wr[i] = (double) bf16_round((float) weight(type, w, K, r, i));
                for (int t = 0; t < kTmax; ++t) {
                    double s = 0.0, a = 0.0;
                    for (int64_t i = 0; i < K; ++i) {
                        const double p = wr[i] * (double) xb[(size_t) t * ldx + i];
                        s += p;
                        a += std::fabs(p);
                    }
                    ref[(size_t) t * rows + r] = s;
                    mag[(size_t) t * rows + r] = a;
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}

// Returns the worst relative error over the Ts; `same` false on any bitwise difference against the single-row calls.
double run_case(int type, bool planes, int64_t K, int64_t rows, int dlo, int dhi, bool tiny, std::mt19937& rng, bool& same) {
    const std::vector<uint8_t> blocks = random_matrix(type, K, rows, dlo, dhi, rng);
    std::uniform_real_distribution<float> scale_d(0.5f, 2.0f);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> coin(0.0f, 1.0f);
    const float scale = scale_d(rng);
    const int64_t ldx = K + 37, ldy = rows + 11;

    std::vector<float> xh((size_t) kTmax * ldx, 0.0f), xb(xh.size(), 0.0f);
    for (int t = 0; t < kTmax; ++t)
        for (int64_t i = 0; i < K; ++i) {
            const float v = coin(rng) < 0.1f ? 0.0f : normal(rng);
            xh[(size_t) t * ldx + i] = v;
            xb[(size_t) t * ldx + i] = bf16_round(v);
        }

    uint8_t* d_blocks = dev_upload(blocks);
    float* d_x = dev_upload(xh);
    float* d_scale = dev_upload(std::vector<float>{scale});
    uint8_t* d_w = nullptr;
    int32_t* d_inexact = dev_alloc<int32_t>(1);
    const char* tag = type == kTypeNvfp4 ? (planes ? "nvfp4-planes" : "nvfp4-bf16") : (planes ? "mxfp8-planes" : "mxfp8-bf16");
    wg::Call proto;
    proto.K = K;
    proto.n = 1;
    proto.epi = wg::Epilogue::Store;
    if (planes && type == kTypeMxfp8) {
        d_w = dev_alloc<uint8_t>((size_t) rows * K / 32 * 34);
        CUDA_OK(cudaMemset(d_inexact, 0, 4));
        wg::mxfp8_planes(d_blocks, rows, K, d_w, d_inexact, nullptr);
        int32_t inexact = -1;
        CUDA_OK(cudaMemcpy(&inexact, d_inexact, 4, cudaMemcpyDeviceToHost));
        expect(inexact == 0, "MXFP8 planes exact");
        proto.fmt = wg::Format::Mxfp8;
    } else if (planes) {
        d_w = dev_alloc<uint8_t>(np::bytes(rows, K));
        np::from_blocks(d_blocks, rows, K, d_w, nullptr);
        proto.fmt = wg::Format::Nvfp4;
    } else {
        d_w = dev_alloc<uint8_t>((size_t) rows * K * 2);
        expect(expand_bf16(type, d_blocks, rows, K, reinterpret_cast<uint16_t*>(d_w), d_inexact, nullptr), "expand accepts");
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<uint16_t> got((size_t) rows * K);
        int32_t inexact = -1;
        CUDA_OK(cudaMemcpy(got.data(), d_w, got.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(&inexact, d_inexact, 4, cudaMemcpyDeviceToHost));
        int64_t bits_diff = 0, inexact_host = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t i = 0; i < K; ++i) {
                const float f = (float) weight(type, blocks.data(), K, r, i);
                const uint16_t want = bf16_bits(f);
                bits_diff += got[(size_t) r * K + i] != want;
                inexact_host += bf16_value(want) != f;
            }
        std::printf("  expand %-12s K %5lld rows %5lld: bits differing %lld, inexact device %d host %lld\n", tag,
                    (long long) K, (long long) rows, (long long) bits_diff, inexact, (long long) inexact_host);
        expect(bits_diff == 0, "expansion equals the decoder rounded to bf16");
        expect(inexact == inexact_host, "inexact count equals the host count");
        if (tiny) expect(inexact > 0, "underflow case counts inexact values");
        else expect(inexact == 0, "expansion exact");
        proto.fmt = wg::Format::Bf16;
    }
    proto.m[0].w = d_w;
    proto.m[0].rows = rows;
    proto.m[0].scale = d_scale;
    proto.m[0].ld_y = ldy;

    size_t p = 0, tk = 0;
    wg::workspace_need(proto, p, tk);
    wg::Workspace ws;
    ws.partial_floats = 2 * p;   // two groups of kRows, the most any T here takes
    ws.tickets_n = 2 * tk;
    ws.partial = dev_alloc<float>(ws.partial_floats);
    ws.tickets = dev_alloc<int32_t>(ws.tickets_n);
    CUDA_OK(cudaMemset(ws.tickets, 0, std::max<size_t>(1, ws.tickets_n) * sizeof(int32_t)));
    void* act = dev_alloc<uint8_t>(2 * wg::act_bytes(K));
    void* act1 = dev_alloc<uint8_t>(wg::act_bytes(K));
    wg::pack(d_x, ldx, K, kTmax, act, nullptr);

    // The single-row outputs of every row: the reference for the bitwise check.
    float* d_y1 = dev_alloc<float>((size_t) kTmax * rows);
    for (int t = 0; t < kTmax; ++t) {
        wg::pack(d_x + (int64_t) t * ldx, ldx, K, 1, act1, nullptr);
        wg::Call c1 = proto;
        c1.m[0].y = d_y1 + (int64_t) t * rows;
        c1.m[0].ld_y = rows;
        wg::gemm(c1, act1, 1, ws, nullptr);
    }
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> y1((size_t) kTmax * rows);
    CUDA_OK(cudaMemcpy(y1.data(), d_y1, y1.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<double> ref, mag;
    reference(type, blocks.data(), xb, ldx, K, rows, ref, mag);

    float* d_y = dev_alloc<float>((size_t) kTmax * ldy);
    const std::vector<float> sentinel((size_t) kTmax * ldy, kSentinel);
    double worst = 0.0;
    same = true;
    for (int T : kTs) {
        CUDA_OK(cudaMemcpy(d_y, sentinel.data(), sentinel.size() * sizeof(float), cudaMemcpyHostToDevice));
        wg::Call c = proto;
        c.m[0].y = d_y;
        wg::gemm(c, act, T, ws, nullptr);
        CUDA_OK(cudaDeviceSynchronize());
        std::vector<float> yh((size_t) kTmax * ldy);
        CUDA_OK(cudaMemcpy(yh.data(), d_y, yh.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t)
            for (int64_t r = 0; r < rows; ++r) {
                const float got = yh[(size_t) t * ldy + r];
                const double want = scale * ref[(size_t) t * rows + r];
                const double bound = scale * mag[(size_t) t * rows + r];
                worst = std::max(worst, std::fabs((double) got - want) / std::max(bound, 1e-30));
                uint32_t a, b;
                const float one = y1[(size_t) t * rows + r];
                std::memcpy(&a, &got, 4);
                std::memcpy(&b, &one, 4);
                if (a != b) same = false;
            }
        for (int t = 0; t < T; ++t)
            for (int64_t cpad = rows; cpad < ldy; ++cpad)
                expect(yh[(size_t) t * ldy + cpad] == kSentinel, "padding untouched");
    }
    std::printf("%-12s K %5lld rows %5lld worst rel %.3g %s\n", tag, (long long) K, (long long) rows, worst,
                same ? "bitwise ok" : "BITWISE DIFF");
    expect(worst <= kBound, "relative error within bound");

    for (void* q : {(void*) d_blocks, (void*) d_x, (void*) d_scale, (void*) d_w, (void*) d_inexact, (void*) d_y1, (void*) d_y,
                    (void*) ws.partial, (void*) ws.tickets, act, act1})
        CUDA_OK(cudaFree(q));
    return worst;
}

// scale_rows: n rows of `rows` columns scaled by the device scalar, the padding untouched.
void check_scale_rows() {
    const int64_t n = 5, rows = 7, ldy = 10;
    std::vector<float> h((size_t) n * ldy);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 1.5f + (float) i;
    float* d_y = dev_upload(h);
    float* d_s = dev_upload(std::vector<float>{0.25f});
    expect(scale_rows(d_y, ldy, rows, (int) n, d_s, nullptr), "scale_rows accepts");
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<float> g(h.size());
    CUDA_OK(cudaMemcpy(g.data(), d_y, g.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int64_t t = 0; t < n; ++t)
        for (int64_t r = 0; r < ldy; ++r) {
            const size_t i = (size_t) t * ldy + r;
            const float want = r < rows ? h[i] * 0.25f : h[i];
            expect(g[i] == want, "scale_rows: rows scaled, padding untouched");
        }
    std::printf("scale_rows checked\n");
    CUDA_OK(cudaFree(d_y));
    CUDA_OK(cudaFree(d_s));
}

// mxfp8_planes counts the nonzero codes of a block whose exponent may leave bf16's normal range, and only those.
void check_mxfp8_range() {
    std::vector<uint8_t> h(2 * 132, 0x38);   // one row of 256 values, every code 1.0
    for (int b = 0; b < 2; ++b)
        for (int s = 0; s < 4; ++s) h[(size_t) b * 132 + s] = 127;
    h[132 + 2] = 5;             // values 192..223
    h[132 + 4 + 64] = 0x80;     // one of them -0: no value to lose
    uint8_t* d_b = dev_upload(h);
    uint8_t* d_p = dev_alloc<uint8_t>(256 / 32 * 34);
    int32_t* d_n = dev_upload(std::vector<int32_t>{0});
    wg::mxfp8_planes(d_b, 1, 256, d_p, d_n, nullptr);
    int32_t n = -1;
    CUDA_OK(cudaMemcpy(&n, d_n, 4, cudaMemcpyDeviceToHost));
    expect(n == 31, "MXFP8 planes count the values out of range");
    for (void* q : {(void*) d_b, (void*) d_p, (void*) d_n}) CUDA_OK(cudaFree(q));
    // one row of zero codes, block 0 with exponent d: an inf scale (255) counts its 32 codes, d 0 counts none
    for (uint8_t d : {uint8_t(255), uint8_t(0)}) {
        std::vector<uint8_t> z(2 * 132, 0);
        z[0] = d;
        uint8_t* z_b = dev_upload(z);
        uint8_t* z_p = dev_alloc<uint8_t>(256 / 32 * 34);
        int32_t* z_n = dev_upload(std::vector<int32_t>{0});
        wg::mxfp8_planes(z_b, 1, 256, z_p, z_n, nullptr);
        int32_t zn = -1;
        CUDA_OK(cudaMemcpy(&zn, z_n, 4, cudaMemcpyDeviceToHost));
        expect(zn == (d == 255 ? 32 : 0), "MXFP8 planes count the zero codes of an inf or zero scale");
        for (void* q : {(void*) z_b, (void*) z_p, (void*) z_n}) CUDA_OK(cudaFree(q));
    }
}

}  // namespace

int main() {
    basalt::kernels::PdlScope pdl(true);   // as a decode window launches them
    check_scale_rows();
    check_mxfp8_range();

    struct Shape {
        int64_t K, rows;
    };
    const Shape shapes[] = {{3072, 96}, {3072, 288}, {3072, 3072}, {3072, 9216}, {12288, 3072}, {256, 3072}};
    std::mt19937 rng(20261224);
    double worst_planes = 0.0, worst_nv = 0.0, worst_mx = 0.0, worst_mxp = 0.0;
    bool all_same = true;
    for (const Shape& sh : shapes) {
        bool same = true;
        if (sh.rows % 128 == 0) {
            worst_planes = std::max(worst_planes, run_case(kTypeNvfp4, true, sh.K, sh.rows, 1, 0, false, rng, same));
            all_same &= same;
        }
        worst_nv = std::max(worst_nv, run_case(kTypeNvfp4, false, sh.K, sh.rows, 1, 0, false, rng, same));
        all_same &= same;
        worst_mxp = std::max(worst_mxp, run_case(kTypeMxfp8, true, sh.K, sh.rows, 115, 135, false, rng, same));
        all_same &= same;
        worst_mx = std::max(worst_mx, run_case(kTypeMxfp8, false, sh.K, sh.rows, 115, 135, false, rng, same));
        all_same &= same;
    }
    // MXFP8 exponents 1..4: the values fall below bf16's normal range, so the expansion must count them.
    bool same_tiny = true;
    const double worst_tiny = run_case(kTypeMxfp8, false, 3072, 96, 1, 4, true, rng, same_tiny);
    all_same &= same_tiny;

    std::printf("worst relative error (vs sum |w x|): NVFP4 planes %.3g, NVFP4 bf16 %.3g, MXFP8 planes %.3g, "
                "MXFP8 bf16 %.3g, underflow %.3g, bound %.0e\n",
                worst_planes, worst_nv, worst_mxp, worst_mx, worst_tiny, kBound);
    expect(all_same, "every row bitwise equal to its single-row call");
    if (g_failures) {
        std::printf("FAILED: %d\n", g_failures);
        return 1;
    }
    std::printf("product parity OK\n");
    return 0;
}
