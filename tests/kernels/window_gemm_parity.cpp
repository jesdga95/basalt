// tests/kernels/window_gemm_parity.cpp - a decode window's products (window_gemm.hpp) at Qwen3.8-27B widths, FP8 E4M3 and
// NVFP4 planes: against a double-precision reference on the fp16-packed activations, each row of a window bitwise the
// same whatever the window's rows (1..16) and whatever the other rows hold, the Add, AddBf16 and SwiGLU epilogues, a call of
// several matrices, an F8 matrix with a scale per row (the head's; its leading rows alone too, as the block drafter reads
// them), and the fused packs against rms_norm_rows / attn_gate followed by pack.  A block drafter's BF16 projections rounded
// at load (Q8_0 to Q8 planes, and on to NVFP4 planes) at the Qwen4 DFlash 2 widths, against the BF16 product, and its
// rounded feed-forward chain (SwiGLU bf16 rows into down) against the double chain.
// --bench: us per call and GB/s of weights, the weights rotated through copies larger than L2 (--bench-dflash2: the
// Qwen4 DFlash 2 drafter's products in each format).  Exit 77 without a GPU.
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace np = basalt::kernels::nvfp4p;

namespace {

std::mt19937 rng(7);
int fails = 0;
constexpr int R = wg::kRows;

float e4m3(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float) v;
}
float e2m1(unsigned n) {
    static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (n & 8) ? -mag[n & 7] : mag[n & 7];
}
float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t bf16_of(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
template <class T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc(&d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

std::vector<float> bf16_rows(const void* act, size_t n) {
    const auto h = down((const uint16_t*) act, n);
    std::vector<float> f(n);
    for (size_t i = 0; i < n; ++i) f[i] = bf16f(h[i]);
    return f;
}

// a matrix's bytes and its values as the reference reads them
struct Mat {
    wg::Format fmt;
    int64_t rows, K;
    std::vector<uint8_t> bytes;
    float value(int64_t r, int64_t k) const {
        if (fmt == wg::Format::F8) return e4m3(bytes[(size_t) r * K + k]);
        if (fmt == wg::Format::Bf16) return bf16f((uint16_t) (bytes[((size_t) r * K + k) * 2] | (bytes[((size_t) r * K + k) * 2 + 1] << 8)));
        const uint8_t code = bytes[(size_t) r * (K / 2) + k / 2];
        const uint8_t sc = bytes[np::scale_offset(rows, K) + (size_t) np::scale_index(r, k / 16, K)];
        return e2m1((k & 1) ? code >> 4 : code & 15) * e4m3(sc);
    }
};
Mat make_mat(wg::Format fmt, int64_t rows, int64_t K) {
    Mat m{fmt, rows, K, {}};
    if (fmt == wg::Format::Bf16) {
        std::normal_distribution<float> nd;
        m.bytes.resize((size_t) rows * K * 2);
        for (size_t i = 0; i < (size_t) rows * K; ++i) {
            const uint16_t b = bf16_of(0.05f * nd(rng));
            m.bytes[2 * i] = (uint8_t) b;
            m.bytes[2 * i + 1] = (uint8_t) (b >> 8);
        }
    } else if (fmt == wg::Format::F8) {
        m.bytes.resize((size_t) rows * K);
        for (auto& b : m.bytes) {
            b = (uint8_t) rng();
            if ((b & 0x7f) == 0x7f) b = 0;   // no NaN
        }
    } else {
        m.bytes.resize(np::bytes(rows, K));
        const size_t so = np::scale_offset(rows, K);
        for (size_t i = 0; i < so; ++i) m.bytes[i] = (uint8_t) rng();
        for (size_t i = so; i < m.bytes.size(); ++i) m.bytes[i] = (uint8_t) (rng() % 0x7f);   // positive, finite, subnormals too
    }
    return m;
}

struct Shape {
    wg::Format fmt;
    int64_t rows, K;
    const char* name;
};
const Shape kShapes[] = {{wg::Format::F8, 10240, 5120, "F8 GDN qkv 10240x5120"}, {wg::Format::F8, 6144, 5120, "F8 GDN z 6144x5120"},
                         {wg::Format::F8, 5120, 6144, "F8 out 5120x6144"},       {wg::Format::F8, 12288, 5120, "F8 attn q 12288x5120"},
                         {wg::Format::F8, 1024, 5120, "F8 attn k 1024x5120"},    {wg::Format::Nvfp4, 17408, 5120, "FP4 gate 17408x5120"},
                         {wg::Format::Nvfp4, 5120, 17408, "FP4 down 5120x17408"},
                         {wg::Format::Bf16, 256, 5120, "BF16 selector 256x5120"}};

wg::Workspace ws;
void need(const wg::Call& c, int groups = 1) {   // groups: of kRows rows each
    size_t p, t;
    wg::workspace_need(c, p, t);
    p *= (size_t) groups;
    t *= (size_t) groups;
    if (p > ws.partial_floats || t > ws.tickets_n) {
        cudaDeviceSynchronize();
        cudaFree(ws.partial);
        cudaFree(ws.tickets);
        ws.partial_floats = std::max(ws.partial_floats, p);
        ws.tickets_n = std::max(ws.tickets_n, t);
        cudaMalloc(&ws.partial, std::max<size_t>(ws.partial_floats, 1) * 4);
        cudaMalloc(&ws.tickets, ws.tickets_n * 4);
        cudaMemset(ws.tickets, 0, ws.tickets_n * 4);
    }
}

std::vector<float> make_x(int64_t K) {
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t) R * K);
    for (int t = 0; t < R; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) t * K + k] = std::ldexp(1.0f, (3 * t) % 20 - 10) * nd(rng);
    x[(size_t) 3 * K + 17] = 3.0e4f;
    return x;
}

// max |y - ref| / sum |w x| over a sample of rows (ref in double on the packed activations)
double check_ref(const Mat& m, const std::vector<float>& hx, const std::vector<float>& fac, const std::vector<float>& y,
                 int64_t ld, double scale, int T) {
    double worst = 0;
    const int64_t step = m.rows > 4096 ? 13 : 1;
    for (int t = 0; t < T; ++t)
        for (int64_t r = 0; r < m.rows; r += step) {
            double s = 0, sa = 0;
            for (int64_t k = 0; k < m.K; ++k) {
                const double p = (double) m.value(r, k) * (double) hx[(size_t) t * m.K + k];
                s += p;
                sa += std::fabs(p);
            }
            s *= fac[t] * scale;
            sa *= fac[t] * scale;
            worst = std::max(worst, std::fabs(y[(size_t) t * ld + r] - s) / std::max(sa, 1e-30));
        }
    return worst;
}

void parity(const Shape& sh) {
    const Mat m = make_mat(sh.fmt, sh.rows, sh.K);
    const auto x = make_x(sh.K);
    uint8_t* d_w = up(m.bytes);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(sh.K));
    float *d_y, *d_y2, *d_sc;
    cudaMalloc(&d_y, (size_t) R * sh.rows * 4);
    cudaMalloc(&d_y2, (size_t) R * sh.rows * 4);
    d_sc = up(std::vector<float>{0.03f});
    wg::Call c;
    c.fmt = sh.fmt;
    c.K = sh.K;
    c.m[0] = {d_w, sh.rows, d_sc, d_y, sh.rows};
    need(c);
    wg::pack(d_x, sh.K, sh.K, R, act, nullptr);
    wg::gemm(c, act, R, ws, nullptr);
    const auto y16 = down(d_y, (size_t) R * sh.rows);
    const auto hx = bf16_rows(act, (size_t) R * sh.K);
    const std::vector<float> fac(R, 1.0f);
    const double worst = check_ref(m, hx, fac, y16, sh.rows, 0.03, R);
    const bool ok = worst < 5e-5;
    std::printf("%-24s vs double: max |err| / sum|w x| %.3g%s\n", sh.name, worst, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    int diff = 0;
    std::normal_distribution<float> nd;
    for (int T = 1; T <= R; ++T) {
        std::vector<float> x2 = x;
        for (int t = T; t < R; ++t)
            for (int64_t k = 0; k < sh.K; ++k) x2[(size_t) t * sh.K + k] = 1e3f * nd(rng);
        float* d_x2 = up(x2);
        wg::pack(d_x2, sh.K, sh.K, T, act, nullptr);
        cudaMemset(d_y2, 0xFF, (size_t) R * sh.rows * 4);
        c.m[0].y = d_y2;
        wg::gemm(c, act, T, ws, nullptr);
        const auto yt = down(d_y2, (size_t) R * sh.rows);
        diff += std::memcmp(yt.data(), y16.data(), (size_t) T * sh.rows * 4) != 0;
        for (size_t i = (size_t) T * sh.rows; i < yt.size(); ++i) diff += !std::isnan(yt[i]);   // rows past T untouched
        cudaFree(d_x2);
    }
    std::printf("%-24s rows bitwise at T = 1..32: %s\n", sh.name, diff ? "DIFFER  FAIL" : "yes");
    if (diff) ++fails;
    const std::vector<float> base((size_t) R * sh.rows, 0.5f);
    cudaMemcpy(d_y2, base.data(), base.size() * 4, cudaMemcpyHostToDevice);
    wg::pack(d_x, sh.K, sh.K, R, act, nullptr);
    c.epi = wg::Epilogue::Add;
    wg::gemm(c, act, R, ws, nullptr);
    const auto ya = down(d_y2, (size_t) R * sh.rows);
    int bad = 0;
    for (size_t i = 0; i < ya.size(); ++i) bad += std::fabs(ya[i] - (0.5 + (double) y16[i])) > 1e-6 * (1.0 + std::fabs((double) y16[i]));
    std::printf("%-24s Add epilogue: %s\n", sh.name, bad ? "WRONG  FAIL" : "ok");
    if (bad) ++fails;
    {   // AddBf16: BF16 rows plus the product, the add in fp32, rounded once
        std::vector<uint16_t> b16((size_t) R * sh.rows);
        for (size_t i = 0; i < b16.size(); ++i) b16[i] = bf16_of(0.25f * nd(rng));
        uint16_t* d_b16 = up(b16);
        c.epi = wg::Epilogue::AddBf16;
        c.m[0].y = nullptr;
        c.m[0].y16 = d_b16;
        wg::gemm(c, act, R, ws, nullptr);
        const auto yb = down(d_b16, b16.size());
        int bad16 = 0;
        for (size_t i = 0; i < yb.size(); ++i) bad16 += yb[i] != bf16_of(bf16f(b16[i]) + y16[i]);
        std::printf("%-24s AddBf16 epilogue == bf16(x + W y): %s\n", sh.name, bad16 ? "NO  FAIL" : "yes");
        if (bad16) ++fails;
        cudaFree(d_b16);
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y2); cudaFree(d_sc);
}

// gate and up as one SwiGLU call against the two products and the formula; rows bitwise across T
void parity_swiglu(int64_t rows, int64_t K) {
    const Mat g = make_mat(wg::Format::Nvfp4, rows, K), u = make_mat(wg::Format::Nvfp4, rows, K);
    const auto x = make_x(K);
    uint8_t *d_g = up(g.bytes), *d_u = up(u.bytes);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float *d_yg, *d_yu, *d_h, *d_sg, *d_su;
    cudaMalloc(&d_yg, (size_t) R * rows * 4);
    cudaMalloc(&d_yu, (size_t) R * rows * 4);
    cudaMalloc(&d_h, (size_t) R * rows * 4);
    d_sg = up(std::vector<float>{0.02f});
    d_su = up(std::vector<float>{0.05f});
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.n = 2;
    c.epi = wg::Epilogue::SwiGLU;
    c.m[0] = {d_g, rows, d_sg, d_h, rows};
    c.m[1] = {d_u, rows, d_su, nullptr, rows};
    void* d_h16;
    cudaMalloc(&d_h16, wg::act_bytes(rows));
    c.act_out = d_h16;
    need(c);
    wg::gemm(c, act, R, ws, nullptr);
    const auto h16 = down(d_h, (size_t) R * rows);
    {   // the bf16 rows the SwiGLU epilogue leaves for the down product: h rounded
        const auto hb = down((const uint16_t*) d_h16, (size_t) R * rows);
        int bad = 0;
        for (size_t i = 0; i < hb.size(); ++i) bad += hb[i] != bf16_of(h16[i]);
        std::printf("%-24s SwiGLU bf16 rows == bf16(h): %s\n", "FP4 gate+up", bad ? "NO  FAIL" : "yes");
        if (bad) ++fails;
    }
    const auto hx = bf16_rows(act, (size_t) R * K);
    const std::vector<float> fac(R, 1.0f);
    double worst = 0;
    for (int t = 0; t < R; ++t)
        for (int64_t r = 0; r < rows; r += 29) {
            double sg = 0, su = 0, ag = 0, au = 0;
            for (int64_t k = 0; k < K; ++k) {
                const double xv = hx[(size_t) t * K + k];
                sg += g.value(r, k) * xv;
                su += u.value(r, k) * xv;
                ag += std::fabs(g.value(r, k) * xv);
                au += std::fabs(u.value(r, k) * xv);
            }
            const double gv = sg * fac[t] * 0.02, uv = su * fac[t] * 0.05;
            const double ref = gv / (1.0 + std::exp(-gv)) * uv;
            const double tol = (ag * fac[t] * 0.02 * std::fabs(uv) + au * fac[t] * 0.05 * std::max(std::fabs(gv), 1.0)) + 1e-30;
            worst = std::max(worst, std::fabs(h16[(size_t) t * rows + r] - ref) / tol);
        }
    const bool ok = worst < 5e-5;
    std::printf("%-24s SwiGLU vs double: %.3g%s\n", "FP4 gate+up", worst, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    int diff = 0;
    for (int T : {1, 3, 8, 9, 16, 17, 32}) {
        cudaMemset(d_h, 0xFF, (size_t) R * rows * 4);
        wg::gemm(c, act, T, ws, nullptr);
        const auto ht = down(d_h, (size_t) R * rows);
        diff += std::memcmp(ht.data(), h16.data(), (size_t) T * rows * 4) != 0;
    }
    std::printf("%-24s SwiGLU rows bitwise across T: %s\n", "FP4 gate+up", diff ? "DIFFER  FAIL" : "yes");
    if (diff) ++fails;
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_x); cudaFree(act); cudaFree(d_yg); cudaFree(d_yu); cudaFree(d_h);
    cudaFree(d_sg); cudaFree(d_su); cudaFree(d_h16);
}

// Q8_0 blocks laid out as Q8 planes (q8_planes) against a double reference on code x scale (each rounded to bf16 in the
// kernel: within bf16 rounding); rows bitwise at any T
void parity_q8(int64_t rows, int64_t K) {
    std::vector<uint8_t> blk((size_t) rows * K / 32 * 34);
    std::normal_distribution<float> nd;
    for (size_t b = 0; b < blk.size() / 34; ++b) {
        const __half d = __float2half(0.01f * (1.0f + 0.5f * nd(rng)));
        std::memcpy(&blk[b * 34], &d, 2);
        for (int k = 0; k < 32; ++k) blk[b * 34 + 2 + k] = (uint8_t) (int8_t) (rng() % 255 - 127);
    }
    uint8_t* d_blk = up(blk);
    uint8_t* d_pl;
    cudaMalloc(&d_pl, blk.size());
    wg::q8_planes(d_blk, rows, K, d_pl, nullptr);
    const auto x = make_x(K);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float *d_y, *d_y2;
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    cudaMalloc(&d_y2, (size_t) R * rows * 4);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call c;
    c.fmt = wg::Format::Q8;
    c.K = K;
    c.m[0] = {d_pl, rows, nullptr, d_y, rows};
    need(c);
    wg::gemm(c, act, R, ws, nullptr);
    const auto y = down(d_y, (size_t) R * rows);
    const auto hx = bf16_rows(act, (size_t) R * K);
    double worst = 0;
    for (int t = 0; t < R; ++t)
        for (int64_t r = 0; r < rows; r += 7) {
            double sum = 0, sa = 0;
            for (int64_t k = 0; k < K; ++k) {
                const size_t b = ((size_t) r * K + k) / 32;
                __half d;
                std::memcpy(&d, &blk[b * 34], 2);
                const double w = (double) (int8_t) blk[b * 34 + 2 + k % 32] * (double) __half2float(d);
                sum += w * hx[(size_t) t * K + k];
                sa += std::fabs(w * hx[(size_t) t * K + k]);
            }
            worst = std::max(worst, std::fabs(y[(size_t) t * rows + r] - sum) / std::max(sa, 1e-30));
        }
    int diff = 0;
    for (int T : {1, 5, 8, 9, 16, 17, 32}) {
        cudaMemset(d_y2, 0, (size_t) R * rows * 4);
        c.m[0].y = d_y2;
        wg::gemm(c, act, T, ws, nullptr);
        diff += std::memcmp(down(d_y2, (size_t) T * rows).data(), y.data(), (size_t) T * rows * 4) != 0;
    }
    const bool ok = worst < 1e-2 && diff == 0;   // each weight rounds to bf16 (code x bf16 scale)
    std::printf("%-24s vs double (bf16 weights): %.3g; rows bitwise across T: %s%s\n", "Q8 5120x5120", worst, diff ? "NO" : "yes",
                ok ? "" : "  FAIL");
    if (!ok) ++fails;
    cudaFree(d_blk); cudaFree(d_pl); cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y2);
}

// q, k, v as one call: each matrix against the reference
void parity_multi() {
    const int64_t K = 5120;
    const Mat q = make_mat(wg::Format::F8, 12288, K), k = make_mat(wg::Format::F8, 1024, K), v = make_mat(wg::Format::F8, 1024, K);
    const auto x = make_x(K);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    wg::pack(d_x, K, K, R, act, nullptr);
    const Mat* ms[3] = {&q, &k, &v};
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = K;
    c.n = 3;
    uint8_t* dw[3];
    float* dy[3];
    for (int i = 0; i < 3; ++i) {
        dw[i] = up(ms[i]->bytes);
        cudaMalloc(&dy[i], (size_t) R * ms[i]->rows * 4);
        c.m[i] = {dw[i], ms[i]->rows, nullptr, dy[i], ms[i]->rows};
    }
    need(c);
    wg::gemm(c, act, R, ws, nullptr);
    const auto hx = bf16_rows(act, (size_t) R * K);
    const std::vector<float> fac(R, 1.0f);
    double worst = 0;
    for (int i = 0; i < 3; ++i) worst = std::max(worst, check_ref(*ms[i], hx, fac, down(dy[i], (size_t) R * ms[i]->rows), ms[i]->rows, 1.0, R));
    const bool ok = worst < 5e-5;
    std::printf("%-24s vs double: %.3g%s\n", "F8 q,k,v in one call", worst, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    for (int i = 0; i < 3; ++i) { cudaFree(dw[i]); cudaFree(dy[i]); }
    cudaFree(d_x); cudaFree(act);
}

// norm_pack against rms_norm_rows followed by pack, bit for bit
void parity_packs() {
    const int64_t K = 5120;
    const auto x = make_x(K);
    std::vector<float> w(K);
    std::normal_distribution<float> nd;
    for (auto& v : w) v = 1.0f + 0.1f * nd(rng);
    float *d_x = up(x), *d_w = up(w), *d_xn, *d_xn2;
    cudaMalloc(&d_xn, (size_t) R * K * 4);
    cudaMalloc(&d_xn2, (size_t) R * K * 4);
    void *a1, *a2;
    cudaMalloc(&a1, wg::act_bytes(K));
    cudaMalloc(&a2, wg::act_bytes(K));
    basalt::kernels::rms_norm_rows(d_x, d_w, d_xn, R, K, 1e-6f, nullptr);
    wg::pack(d_xn, K, K, R, a1, nullptr);
    wg::norm_pack(d_x, d_w, 1e-6f, K, R, a2, d_xn2, nullptr);
    const auto b1 = down((const uint8_t*) a1, wg::act_bytes(K)), b2 = down((const uint8_t*) a2, wg::act_bytes(K));
    const auto n1 = down(d_xn, (size_t) R * K), n2 = down(d_xn2, (size_t) R * K);
    const bool ok = b1 == b2 && std::memcmp(n1.data(), n2.data(), n1.size() * 4) == 0;
    std::printf("%-24s norm_pack == rms_norm_rows + pack: %s\n", "packs", ok ? "yes" : "NO  FAIL");
    if (!ok) ++fails;
    {   // the same from BF16 rows (the residual)
        std::vector<uint16_t> x16(x.size());
        for (size_t i = 0; i < x.size(); ++i) x16[i] = bf16_of(x[i]);
        uint16_t* d_x16 = up(x16);
        basalt::kernels::rms_norm_rows(d_x16, d_w, d_xn, R, K, 1e-6f, nullptr);
        wg::pack(d_xn, K, K, R, a1, nullptr);
        wg::norm_pack(d_x16, d_w, 1e-6f, K, R, a2, d_xn2, nullptr);
        const auto c1 = down((const uint8_t*) a1, wg::act_bytes(K)), c2 = down((const uint8_t*) a2, wg::act_bytes(K));
        const auto m1 = down(d_xn, (size_t) R * K), m2 = down(d_xn2, (size_t) R * K);
        const bool ok16 = c1 == c2 && std::memcmp(m1.data(), m2.data(), m1.size() * 4) == 0;
        std::printf("%-24s norm_pack (BF16 rows) == rms_norm_rows + pack: %s\n", "packs", ok16 ? "yes" : "NO  FAIL");
        if (!ok16) ++fails;
        cudaFree(d_x16);
    }
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_xn); cudaFree(d_xn2); cudaFree(a1); cudaFree(a2);
}

// An F8 matrix with a scale per row: against the double reference (row r scaled by its own), rows bitwise across T, its
// leading rows alone against the reference too, and every row's scale equal to the tensor scale bitwise the tensor-scale
// product
void parity_row_scales(int64_t rows, int64_t K) {
    const Mat m = make_mat(wg::Format::F8, rows, K);
    const auto x = make_x(K);
    std::vector<float> rs((size_t) rows);
    std::uniform_real_distribution<float> ud(-12.0f, -4.0f);
    for (float& v : rs) v = std::exp2(ud(rng));
    uint8_t* d_w = up(m.bytes);
    float* d_x = up(x);
    float* d_rs = up(rs);
    float* d_sc = up(std::vector<float>{0.03f});
    float* d_rs1 = up(std::vector<float>((size_t) rows, 0.03f));
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float *d_y, *d_y2;
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    cudaMalloc(&d_y2, (size_t) R * rows * 4);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = K;
    c.m[0] = {d_w, rows, nullptr, d_y, rows};
    c.m[0].row_scales = d_rs;
    need(c);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::gemm(c, act, R, ws, nullptr);
    const auto y = down(d_y, (size_t) R * rows);
    const auto hx = bf16_rows(act, (size_t) R * K);
    auto ref_worst = [&](const std::vector<float>& yy, int64_t n) {   // rows 0..n-1 of yy ([R][n])
        double worst = 0;
        for (int t = 0; t < R; ++t)
            for (int64_t r = 0; r < n; r += 7) {
                double s = 0, sa = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const double p = (double) m.value(r, k) * (double) hx[(size_t) t * K + k];
                    s += p;
                    sa += std::fabs(p);
                }
                worst = std::max(worst, std::fabs(yy[(size_t) t * n + r] - s * rs[(size_t) r]) / std::max(sa * rs[(size_t) r], 1e-30));
            }
        return worst;
    };
    const double worst = ref_worst(y, rows);
    const bool ok = worst < 5e-5;
    std::printf("%-24s vs double: max |err| / sum|w x| %.3g%s\n", "F8 row scales", worst, ok ? "" : "  FAIL");
    if (!ok) ++fails;
    int diff = 0;
    std::normal_distribution<float> nd;
    for (int T = 1; T <= R; ++T) {
        std::vector<float> x2 = x;
        for (int t = T; t < R; ++t)
            for (int64_t k = 0; k < K; ++k) x2[(size_t) t * K + k] = 1e3f * nd(rng);
        float* d_x2 = up(x2);
        wg::pack(d_x2, K, K, T, act, nullptr);
        cudaMemset(d_y2, 0xFF, (size_t) R * rows * 4);
        c.m[0].y = d_y2;
        wg::gemm(c, act, T, ws, nullptr);
        const auto yt = down(d_y2, (size_t) R * rows);
        diff += std::memcmp(yt.data(), y.data(), (size_t) T * rows * 4) != 0;
        cudaFree(d_x2);
    }
    std::printf("%-24s rows bitwise at T = 1..32: %s\n", "F8 row scales", diff ? "DIFFER  FAIL" : "yes");
    if (diff) ++fails;
    wg::pack(d_x, K, K, R, act, nullptr);
    const int64_t lead = rows / 2;   // the leading rows alone, written at their own stride
    c.m[0] = {d_w, lead, nullptr, d_y2, lead};
    c.m[0].row_scales = d_rs;
    wg::gemm(c, act, R, ws, nullptr);
    const double wl = ref_worst(down(d_y2, (size_t) R * lead), lead);
    std::printf("%-24s leading rows alone vs double: %.3g%s\n", "F8 row scales", wl, wl < 5e-5 ? "" : "  FAIL");
    if (wl >= 5e-5) ++fails;
    c.m[0] = {d_w, rows, d_sc, d_y, rows};
    wg::gemm(c, act, R, ws, nullptr);
    const auto ys = down(d_y, (size_t) R * rows);
    c.m[0] = {d_w, rows, nullptr, d_y2, rows};
    c.m[0].row_scales = d_rs1;
    wg::gemm(c, act, R, ws, nullptr);
    const auto yr = down(d_y2, (size_t) R * rows);
    const bool same = std::memcmp(ys.data(), yr.data(), ys.size() * 4) == 0;
    std::printf("%-24s equal row scales == tensor scale bitwise: %s\n", "F8 row scales", same ? "yes" : "NO  FAIL");
    if (!same) ++fails;
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_rs); cudaFree(d_sc); cudaFree(d_rs1); cudaFree(act); cudaFree(d_y); cudaFree(d_y2);
}

// BF16 weights (rows x K) rounded as the block drafter rounds them at load: Q8_0 (quantize_bf16_q8_0) as Q8 planes, and those
// Q8_0 blocks on to NVFP4 planes (from_q8).  Each product against the double product of (a) the BF16 weights, the rounding's
// cost, and (b) the rounded weights' own values (Q8: within the kernel's bf16 rounding of code x scale); rows bitwise
// across T, past kRows too.
void parity_drafter_rounding(int64_t rows, int64_t K, const char* name) {
    std::normal_distribution<float> nd;
    std::vector<uint16_t> w16((size_t) rows * K);
    for (size_t i = 0; i < w16.size(); ++i) w16[i] = bf16_of(0.02f * nd(rng) * (i % 97 == 0 ? 8.0f : 1.0f));   // a few outliers
    std::vector<uint8_t> blk((size_t) rows * (K / 32) * 34);
    basalt::core::quantize_bf16_q8_0(w16.data(), w16.size(), blk.data());
    uint8_t* d_blk = up(blk);
    uint8_t *d_q8, *d_fp4;
    float* d_sc;
    cudaMalloc(&d_q8, blk.size());
    cudaMalloc(&d_fp4, np::bytes(rows, K));
    cudaMalloc(&d_sc, 16);
    wg::q8_planes(d_blk, rows, K, d_q8, nullptr);
    np::from_q8(d_blk, rows, K, d_fp4, d_sc, nullptr);
    Mat fp4{wg::Format::Nvfp4, rows, K, down((const uint8_t*) d_fp4, np::bytes(rows, K))};
    const float gs = down(d_sc, 1)[0];
    const int TT = 3 * R + 5;   // a commit's rows: several groups
    std::vector<float> x((size_t) TT * K);
    for (int t = 0; t < TT; ++t)
        for (int64_t k = 0; k < K; ++k) x[(size_t) t * K + k] = std::ldexp(1.0f, t % 7 - 3) * nd(rng);
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, (size_t) TT * K * 2);
    wg::pack(d_x, K, K, TT, act, nullptr);
    const auto hx = bf16_rows(act, (size_t) TT * K);
    float *d_y, *d_y2;
    cudaMalloc(&d_y, (size_t) TT * rows * 4);
    cudaMalloc(&d_y2, (size_t) TT * rows * 4);
    // the BF16 weights through the window gemm's BF16 path (the drafter's opt-out) on the same rows
    uint16_t* d_w16 = up(w16);
    float* d_yb;
    cudaMalloc(&d_yb, (size_t) TT * rows * 4);
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = K;
        c.m[0] = {(const uint8_t*) d_w16, rows, nullptr, d_yb, rows};
        need(c, (TT + R - 1) / R);
        wg::gemm(c, act, TT, ws, nullptr);
    }
    const auto yb = down(d_yb, (size_t) TT * rows);
    auto q8v = [&](int64_t r, int64_t k) {
        const size_t b = ((size_t) r * K + k) / 32;
        __half d;
        std::memcpy(&d, &blk[b * 34], 2);
        return (double) (int8_t) blk[b * 34 + 2 + k % 32] * (double) __half2float(d);
    };
    for (wg::Format f : {wg::Format::Q8, wg::Format::Nvfp4}) {
        wg::Call c;
        c.fmt = f;
        c.K = K;
        c.m[0] = {f == wg::Format::Q8 ? d_q8 : d_fp4, rows, f == wg::Format::Q8 ? nullptr : d_sc, d_y, rows};
        need(c, (TT + R - 1) / R);
        wg::gemm(c, act, TT, ws, nullptr);
        const auto y = down(d_y, (size_t) TT * rows);
        double vs_bf16 = 0, vs_own = 0, rms_e = 0, rms_y = 0, bf_gpu = 0, vs_bf_gpu = 0;
        int nonfinite = 0;   // every returned value, not only the sampled ones
        for (size_t i = 0; i < y.size(); ++i) nonfinite += !std::isfinite(y[i]) + !std::isfinite(yb[i]);
        for (int t = 0; t < TT; t += 5)
            for (int64_t r = 0; r < rows; r += 11) {
                double sb = 0, so = 0, sa = 0;
                for (int64_t k = 0; k < K; ++k) {
                    const double xv = hx[(size_t) t * K + k];
                    const double wb = bf16f(w16[(size_t) r * K + k]);
                    sb += wb * xv;
                    sa += std::fabs(wb * xv);
                    so += (f == wg::Format::Q8 ? q8v(r, k) : (double) fp4.value(r, k) * gs) * xv;
                }
                const double yv = y[(size_t) t * rows + r];
                const double ybv = yb[(size_t) t * rows + r];
                bf_gpu = std::max(bf_gpu, std::fabs(ybv - sb) / std::max(sa, 1e-30));
                vs_bf_gpu = std::max(vs_bf_gpu, std::fabs(yv - ybv) / std::max(sa, 1e-30));
                vs_bf16 = std::max(vs_bf16, std::fabs(yv - sb) / std::max(sa, 1e-30));
                vs_own = std::max(vs_own, std::fabs(yv - so) / std::max(sa, 1e-30));
                rms_e += (yv - sb) * (yv - sb);
                rms_y += sb * sb;
            }
        int diff = 0;
        for (int T : {1, 8, 9, R, R + 1, 2 * R + 3}) {
            cudaMemset(d_y2, 0xFF, (size_t) TT * rows * 4);
            c.m[0].y = d_y2;
            wg::gemm(c, act, T, ws, nullptr);
            diff += std::memcmp(down(d_y2, (size_t) T * rows).data(), y.data(), (size_t) T * rows * 4) != 0;
        }
        const bool fp = f == wg::Format::Nvfp4;
        // the rounding's cost bounds: Q8_0 half a step of 1/127 of a block's largest value, NVFP4 E2M1 steps
        const bool ok = nonfinite == 0 && vs_own < (fp ? 5e-5 : 1e-2) && vs_bf16 < (fp ? 0.25 : 1e-2) && bf_gpu < 5e-5 &&
                        diff == 0;
        std::printf("%-24s %s: vs BF16 max %.3g (rms %.3g), vs the BF16 path %.3g (that path vs double %.3g), vs own values "
                    "%.3g; rows bitwise across T to %d: %s%s\n", name, fp ? "NVFP4" : "Q8", vs_bf16,
                    std::sqrt(rms_e / std::max(rms_y, 1e-30)), vs_bf_gpu, bf_gpu, vs_own, 2 * R + 3, diff ? "NO" : "yes",
                    ok ? "" : "  FAIL");
        if (!ok) ++fails;
    }
    cudaFree(d_blk); cudaFree(d_q8); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y2);
    cudaFree(d_w16); cudaFree(d_yb);
}

// The block drafter's feed-forward as it runs rounded: gate and up (ff x N) as one NVFP4 SwiGLU call whose bf16 rows (and no
// fp32 h) feed down (N x ff), each matrix rounded from its BF16 through Q8_0 with its own scale.  Against the double chain
// on the rounded values (h rounded to bf16 as the epilogue rounds it); the output's rows bitwise across the block's rows.
void parity_drafter_ffn(int64_t N, int64_t ff) {
    std::normal_distribution<float> nd;
    struct Rounded {
        Mat m;
        uint8_t* d = nullptr;
        float* sc = nullptr;
        float gs = 0;
    };
    auto rounded = [&](int64_t rows, int64_t K) {
        std::vector<uint16_t> w16((size_t) rows * K);
        for (auto& v : w16) v = bf16_of(0.03f * nd(rng));
        std::vector<uint8_t> blk((size_t) rows * (K / 32) * 34);
        basalt::core::quantize_bf16_q8_0(w16.data(), w16.size(), blk.data());
        uint8_t* d_blk = up(blk);
        Rounded o;
        cudaMalloc(&o.d, np::bytes(rows, K));
        cudaMalloc(&o.sc, 16);
        np::from_q8(d_blk, rows, K, o.d, o.sc, nullptr);
        o.m = Mat{wg::Format::Nvfp4, rows, K, down((const uint8_t*) o.d, np::bytes(rows, K))};
        o.gs = down(o.sc, 1)[0];
        cudaFree(d_blk);
        return o;
    };
    const Rounded g = rounded(ff, N), u = rounded(ff, N), dn = rounded(N, ff);
    const int B = 16;   // a block's rows
    std::vector<float> x((size_t) B * N);
    for (auto& v : x) v = nd(rng);
    float* d_x = up(x);
    void *act, *h16;
    cudaMalloc(&act, wg::act_bytes(N));
    cudaMalloc(&h16, wg::act_bytes(ff));
    float* d_y;
    cudaMalloc(&d_y, (size_t) B * N * 4);
    wg::pack(d_x, N, N, B, act, nullptr);
    wg::Call cs;
    cs.fmt = wg::Format::Nvfp4;
    cs.K = N;
    cs.n = 2;
    cs.epi = wg::Epilogue::SwiGLU;
    cs.m[0] = {g.d, ff, g.sc, nullptr, ff};
    cs.m[1] = {u.d, ff, u.sc, nullptr, ff};
    cs.act_out = h16;
    wg::Call cd;
    cd.fmt = wg::Format::Nvfp4;
    cd.K = ff;
    cd.m[0] = {dn.d, N, dn.sc, d_y, N};
    need(cs);
    need(cd);
    auto run = [&](int T) {
        wg::gemm(cs, act, T, ws, nullptr);
        wg::gemm(cd, h16, T, ws, nullptr);
        return down(d_y, (size_t) T * N);
    };
    const auto y = run(B);
    const auto hx = bf16_rows(act, (size_t) B * N);
    double worst = 0;
    int nonfinite = 0;   // every returned value, not only the sampled ones
    for (float v : y) nonfinite += !std::isfinite(v);
    std::vector<double> hb((size_t) ff);
    for (int t = 0; t < B; t += 3) {
        for (int64_t j = 0; j < ff; ++j) {
            double sg = 0, su = 0;
            for (int64_t k = 0; k < N; ++k) {
                const double xv = hx[(size_t) t * N + k];
                sg += (double) g.m.value(j, k) * xv;
                su += (double) u.m.value(j, k) * xv;
            }
            const double gv = sg * g.gs, uv = su * u.gs;
            hb[(size_t) j] = bf16f(bf16_of((float) (gv / (1.0 + std::exp(-gv)) * uv)));
        }
        for (int64_t r = 0; r < N; r += 7) {
            double s = 0, a = 0;
            for (int64_t j = 0; j < ff; ++j) {
                const double w = (double) dn.m.value(r, j) * dn.gs;
                s += w * hb[(size_t) j];
                a += std::fabs(w * hb[(size_t) j]);
            }
            const double yv = y[(size_t) t * N + r];
            worst = std::max(worst, std::fabs(yv - s) / std::max(a, 1e-30));
        }
    }
    int diff = 0;
    for (int T : {1, 2, 5, 8, 9, 15}) {
        cudaMemset(d_y, 0xFF, (size_t) B * N * 4);
        diff += std::memcmp(run(T).data(), y.data(), (size_t) T * N * 4) != 0;
    }
    // h's bf16 rounding can land a near-boundary value one step apart from the double chain's
    const bool ok = nonfinite == 0 && worst < 4e-3 && diff == 0;
    std::printf("%-24s gate+up SwiGLU -> down, NVFP4 rounded: vs double %.3g; rows bitwise across T: %s%s\n",
                "drafter ffn 2048/6144", worst, diff ? "NO" : "yes", ok ? "" : "  FAIL");
    if (!ok) ++fails;
    for (const Rounded* r : {&g, &u, &dn}) { cudaFree(r->d); cudaFree(r->sc); }
    cudaFree(d_x); cudaFree(act); cudaFree(h16); cudaFree(d_y);
}

void bench_call(const char* name, wg::Format fmt, int64_t rows, int64_t K, bool swiglu, bool random = false,
                std::initializer_list<int> Ts = {1, 8, 16, 32, 48, 64}) {
    const size_t wb = fmt == wg::Format::F8 ? (size_t) rows * K : fmt == wg::Format::Bf16 ? (size_t) rows * K * 2
                      : fmt == wg::Format::Q8 ? (size_t) rows * K / 32 * 34 : np::bytes(rows, K);
    const size_t per = swiglu ? 2 * wb : wb;
    const int copies = (int) std::max<size_t>(2, (512u << 20) / per + 1);
    std::vector<uint8_t*> d_w((size_t) copies * (swiglu ? 2 : 1));
    std::vector<uint8_t> hw;
    if (random) {   // random codes (NVFP4: UE4M3 scales 0x30..0x3f after them), as a model's weights toggle
        hw.resize(wb);
        for (auto& b : hw) b = (uint8_t) rng();
        if (fmt == wg::Format::Nvfp4)
            for (size_t i = (size_t) rows * K / 2; i < wb; ++i) hw[i] = (uint8_t) (0x30 + (hw[i] & 15));
    }
    for (auto& p : d_w) {
        cudaMalloc(&p, wb);
        if (random) cudaMemcpy(p, hw.data(), wb, cudaMemcpyHostToDevice);
        else cudaMemset(p, 0x31, wb);
    }
    std::vector<float> x((size_t) R * K, 0.5f);
    if (random) {
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : x) v = nd(rng);
    }
    float* d_x = up(x);
    void* act;
    cudaMalloc(&act, wg::act_bytes(K));
    float* d_y;
    cudaMalloc(&d_y, (size_t) R * rows * 4);
    wg::pack(d_x, K, K, R, act, nullptr);
    wg::Call c;
    c.fmt = fmt;
    c.K = K;
    if (swiglu) {
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
    }
    auto set = [&](int i) {
        if (swiglu) {
            c.m[0] = {d_w[2 * i], rows, nullptr, d_y, rows};
            c.m[1] = {d_w[2 * i + 1], rows, nullptr, nullptr, rows};
        } else {
            c.m[0] = {d_w[i], rows, nullptr, d_y, rows};
        }
    };
    set(0);
    need(c);
    {
        size_t p, t;
        wg::workspace_need(c, p, t);
        std::printf("%-24s tiles %zu, slices %zu\n", name, t, p ? p / R / (swiglu ? 2 * rows : rows) : 1);
    }
    basalt::kernels::PdlScope pdl(true);   // as a decode window launches them
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int T : Ts) {
        int it = 0;
        for (int i = 0; i < copies; ++i) {
            set(it++ % copies);
            wg::gemm(c, act, T, ws, nullptr);
        }
        const int n = 6 * copies;
        cudaEventRecord(e0);
        for (int i = 0; i < n; ++i) {
            set(it++ % copies);
            wg::gemm(c, act, T, ws, nullptr);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / n;
        const double flop = 2.0 * (double) rows * (double) K * T * (swiglu ? 2 : 1);
        std::printf("%-24s %6.1f MB  T=%2d %7.1f us (%5.0f GB/s, %5.1f TFLOPS)\n", name, per / 1e6, T, us, per / us / 1e3, flop / us / 1e6);
    }
    for (auto p : d_w) cudaFree(p);
    cudaFree(d_x); cudaFree(act); cudaFree(d_y);
}

// --hashes: a hash of every output of a set of calls (NVFP4 at Muse Glimmer's and Qwen3.8-27B's widths and its head, its
// SwiGLU pair with the bf16 rows, the Add, AddBf16 and three-matrix calls; F8, BF16 and Q8 too) at T = 1..16 and
// wider windows, fixed seeds: two builds whose lists match give the same bits.
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
void hashes() {
    struct H { wg::Format fmt; int64_t rows, K; int n; wg::Epilogue epi; const char* name; };
    const H hs[] = {{wg::Format::Nvfp4, 8704, 6656, 1, wg::Epilogue::Store, "fp4 qgkv"},
                    {wg::Format::Nvfp4, 6656, 4096, 1, wg::Epilogue::Store, "fp4 o"},
                    {wg::Format::Nvfp4, 19968, 6656, 2, wg::Epilogue::SwiGLU, "fp4 gate+up"},
                    {wg::Format::Nvfp4, 6656, 19968, 1, wg::Epilogue::Store, "fp4 down"},
                    {wg::Format::Nvfp4, 1024, 6656, 1, wg::Epilogue::Store, "fp4 drafter kv"},
                    {wg::Format::Nvfp4, 202112, 6656, 1, wg::Epilogue::Store, "fp4 head"},
                    {wg::Format::Nvfp4, 17408, 5120, 2, wg::Epilogue::SwiGLU, "fp4 27B gate+up"},
                    {wg::Format::Nvfp4, 5120, 17408, 1, wg::Epilogue::Add, "fp4 27B down add"},
                    {wg::Format::Nvfp4, 5120, 6144, 1, wg::Epilogue::AddBf16, "fp4 out addbf16"},
                    {wg::Format::Nvfp4, 2048, 5120, 3, wg::Epilogue::Store, "fp4 three"},
                    {wg::Format::Nvfp4, 128, 2048, 1, wg::Epilogue::Store, "fp4 128 rows"},
                    {wg::Format::F8, 10240, 5120, 1, wg::Epilogue::Store, "f8 qkv"},
                    {wg::Format::Bf16, 256, 5120, 1, wg::Epilogue::Store, "bf16 selector"},
                    {wg::Format::Q8, 6144, 2048, 1, wg::Epilogue::Store, "q8 gate"}};
    std::normal_distribution<float> nd(0.f, 1.f);
    for (const H& h : hs) {
        rng.seed(11);
        std::vector<Mat> mats;
        std::vector<uint8_t*> dw;
        for (int i = 0; i < h.n; ++i) {
            mats.push_back(make_mat(h.fmt == wg::Format::Q8 ? wg::Format::F8 : h.fmt, h.rows, h.K));
            if (h.fmt == wg::Format::Q8) {   // Q8 planes: int8 codes, then fp16 scales per 32
                Mat& m = mats.back();
                m.bytes.resize((size_t) h.rows * h.K + (size_t) h.rows * (h.K / 32) * 2);
                for (size_t j = (size_t) h.rows * h.K; j < m.bytes.size(); j += 2) { m.bytes[j] = (uint8_t) rng(); m.bytes[j + 1] = 0x20; }
            }
            dw.push_back(up(mats.back().bytes));
        }
        std::vector<float> x((size_t) R * h.K);
        for (auto& v : x) v = nd(rng);
        float* d_x = up(x);
        void* act;
        cudaMalloc(&act, wg::act_bytes(h.K));
        wg::pack(d_x, h.K, h.K, R, act, nullptr);
        const int64_t outs = h.epi == wg::Epilogue::SwiGLU ? 1 : h.n;
        float* d_y;
        cudaMalloc(&d_y, (size_t) outs * R * h.rows * 4);
        uint16_t* d_y16;
        cudaMalloc(&d_y16, (size_t) R * h.rows * 2);
        uint16_t* d_h;
        cudaMalloc(&d_h, (size_t) R * h.rows * 2);
        std::vector<float> y0((size_t) outs * R * h.rows);
        for (auto& v : y0) v = nd(rng);
        std::vector<uint16_t> y16((size_t) R * h.rows);
        for (auto& v : y16) v = bf16_of(nd(rng));
        float sc = 0.75f;
        float* d_sc = up(std::vector<float>{sc});
        wg::Call c;
        c.fmt = h.fmt;
        c.K = h.K;
        c.n = h.n;
        c.epi = h.epi;
        for (int i = 0; i < h.n; ++i)
            c.m[i] = {dw[(size_t) i], h.rows, i == 0 ? d_sc : nullptr, d_y + (h.epi == wg::Epilogue::SwiGLU ? 0 : (size_t) i * R * h.rows), h.rows};
        if (h.epi == wg::Epilogue::SwiGLU) c.act_out = d_h;
        if (h.epi == wg::Epilogue::AddBf16) c.m[0].y16 = d_y16;
        need(c, 1);
        std::printf("%-18s", h.name);
        for (int T : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64}) {
            cudaMemcpy(d_y, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_y16, y16.data(), y16.size() * 2, cudaMemcpyHostToDevice);
            cudaMemset(d_h, 0, (size_t) R * h.rows * 2);
            if (h.fmt == wg::Format::F8 && T > 16) continue;
            wg::gemm(c, act, T, ws, nullptr);
            uint64_t hv = fnv(down(d_y, y0.size()).data(), y0.size() * 4);
            hv = fnv(down(d_y16, y16.size()).data(), y16.size() * 2, hv);
            hv = fnv(down(d_h, (size_t) R * h.rows).data(), (size_t) R * h.rows * 2, hv);
            std::printf(" %d:%016llx", T, (unsigned long long) hv);
        }
        std::printf("\n");
        for (auto p : dw) cudaFree(p);
        cudaFree(d_x); cudaFree(act); cudaFree(d_y); cudaFree(d_y16); cudaFree(d_h); cudaFree(d_sc);
    }
}

// Muse Glimmer's four layer products at T rows, back to back over 16 layers' random weights (more than L2), for
// `seconds`: us per layer (a card at its power cap runs at the clock this load sets).
void bench_layer(int T, double seconds) {
    struct M { int64_t rows, K; bool swiglu; };
    const M ms[] = {{8704, 6656, false}, {6656, 4096, false}, {19968, 6656, true}, {6656, 19968, false}};
    constexpr int L = 16;
    std::vector<uint8_t*> w;
    std::vector<wg::Call> calls;
    void* act;
    const int64_t Kmax = 19968;
    cudaMalloc(&act, wg::act_bytes(Kmax));
    std::vector<float> x((size_t) R * Kmax);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    float* d_x = up(x);
    wg::pack(d_x, Kmax, Kmax, R, act, nullptr);
    float* d_y;
    cudaMalloc(&d_y, (size_t) R * 19968 * 4);
    for (int l = 0; l < L; ++l)
        for (const M& m : ms) {
            const size_t wb = np::bytes(m.rows, m.K);
            std::vector<uint8_t> hw(wb);
            for (auto& b : hw) b = (uint8_t) rng();
            for (size_t i = (size_t) m.rows * m.K / 2; i < wb; ++i) hw[i] = (uint8_t) (0x30 + (hw[i] & 15));
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = m.K;
            for (int j = 0; j < (m.swiglu ? 2 : 1); ++j) {
                uint8_t* d;
                cudaMalloc(&d, wb);
                cudaMemcpy(d, hw.data(), wb, cudaMemcpyHostToDevice);
                w.push_back(d);
                c.m[j] = {d, m.rows, nullptr, j == 0 ? d_y : nullptr, m.rows};
            }
            if (m.swiglu) {
                c.n = 2;
                c.epi = wg::Epilogue::SwiGLU;
            }
            need(c);
            calls.push_back(c);
        }
    basalt::kernels::PdlScope pdl(true);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const auto& c : calls) wg::gemm(c, act, T, ws, nullptr);
    cudaEventRecord(e0);
    int layers = 0;
    float ms_total = 0;
    while (ms_total < seconds * 1000.0) {
        for (int r = 0; r < 20; ++r)
            for (const auto& c : calls) wg::gemm(c, act, T, ws, nullptr);
        layers += 20 * L;
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms_total, e0, e1);
    }
    std::printf("glimmer layer T=%d: %.1f us a layer (%d layers)\n", T, 1000.0 * ms_total / layers, layers);
    for (auto p : w) cudaFree(p);
    cudaFree(act); cudaFree(d_x); cudaFree(d_y);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench27") == 0) {
        bench_call("FP4 GDN qkv 10240x5120", wg::Format::Nvfp4, 10240, 5120, false);
        bench_call("FP4 out 5120x6144", wg::Format::Nvfp4, 5120, 6144, false);
        bench_call("FP4 gate+up SwiGLU", wg::Format::Nvfp4, 17408, 5120, true);
        bench_call("FP4 down 5120x17408", wg::Format::Nvfp4, 5120, 17408, false);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--hashes") == 0) {
        hashes();
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench-layer") == 0) {   // T, seconds
        bench_layer(argc > 2 ? std::atoi(argv[2]) : 16, argc > 3 ? std::atof(argv[3]) : 10.0);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench-glimmer") == 0) {   // Muse Glimmer's layer, random weights, a solo window
        const int reps = argc > 2 ? std::atoi(argv[2]) : 1;
        for (int i = 0; i < reps; ++i) {
            bench_call("FP4 qgkv 8704x6656", wg::Format::Nvfp4, 8704, 6656, false, true, {8, 16});
            bench_call("FP4 o 6656x4096", wg::Format::Nvfp4, 6656, 4096, false, true, {8, 16});
            bench_call("FP4 gate+up 19968x6656", wg::Format::Nvfp4, 19968, 6656, true, true, {8, 16});
            bench_call("FP4 down 6656x19968", wg::Format::Nvfp4, 6656, 19968, false, true, {8, 16});
        }
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench-dflash2") == 0) {   // Qwen4 DFlash 2: width 2048, ff 6144, 5 taps
        const struct { const char* name; int64_t rows, K; } mats[] = {
            {"gate", 6144, 2048}, {"down", 2048, 6144}, {"q", 2048, 2048}, {"kv", 256, 2048}, {"conv", 512, 2048}, {"fc", 2048, 10240}};
        const struct { wg::Format f; const char* name; } fmts[] = {
            {wg::Format::Bf16, "BF16"}, {wg::Format::Q8, "Q8"}, {wg::Format::F8, "F8"}, {wg::Format::Nvfp4, "FP4"}};
        for (const auto& fm : fmts)
            for (const auto& m : mats) {
                char nm[64];
                std::snprintf(nm, sizeof nm, "%s %s %lldx%lld", fm.name, m.name, (long long) m.rows, (long long) m.K);
                bench_call(nm, fm.f, m.rows, m.K, false);
            }
        bench_call("FP4 gate+up SwiGLU 6144", wg::Format::Nvfp4, 6144, 2048, true);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (const Shape& sh : kShapes) bench_call(sh.name, sh.fmt, sh.rows, sh.K, false);
        bench_call("FP4 gate+up SwiGLU", wg::Format::Nvfp4, 17408, 5120, true);
        bench_call("FP4 head 248320x5120", wg::Format::Nvfp4, 248320, 5120, false);
        bench_call("F8 head 248320x5120", wg::Format::F8, 248320, 5120, false);
        bench_call("Q8 gate 17408x5120", wg::Format::Q8, 17408, 5120, false);
        return 0;
    }
    for (const Shape& sh : kShapes) parity(sh);
    parity_swiglu(17408, 5120);
    parity_multi();
    parity_row_scales(8192, 5120);
    parity_q8(5120, 5120);
    parity_drafter_rounding(6144, 2048, "drafter gate 6144x2048");
    parity_drafter_rounding(2048, 6144, "drafter down 2048x6144");
    parity_drafter_ffn(2048, 6144);
    parity_packs();
    std::printf("%s\n", fails ? "FAILED" : "all passed");
    return fails ? 1 : 0;
}
