// tests/kernels/qwen4_mx8_prefill_parity.cpp - the qwen4exp prompt path's MXFP8 expert sequence (prefill/expert_mx8.cpp)
// at the Qwen4-35B-A3B shape (hidden 2048, expert width 512) on prefill::mxfp8's kernels, against a double-precision
// CPU reference. One flush of five experts (0, 1, 67, 130 and 300 rows) whose rows start at row 100 of 700, blob
// addresses from write_table, gate/up gathering tokens:
//
//   - quantize_tokens: every code and scale is the CPU's rounding (UE8M0 bringing the block's largest magnitude within
//     448, E4M3 to nearest, ties to even).
//   - gate/up + SwiGLU into FP32 H: against double on the kernel's own activation planes.
//   - quantize_range: the flush's rows of H are the CPU's rounding of the kernel's H; rows outside it untouched.
//   - down into FP32 Dm rows: against double on the kernel's H planes; rows outside the flush untouched.
//   - the same experts as two batches (3 + 2, the flat path's batch edges) give bitwise the same Dm rows.
//   - --bench: a chunk of 8192 tokens x 8 over 256 experts in two batches of 128, TOP/s.
// Exit 77 without a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
constexpr int H = 2048, F = 512;
constexpr size_t kGu = (size_t) 2 * F * (H / 128) * 132, kDn = (size_t) H * (F / 128) * 132, kBlob = kGu + kDn;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qwen4_mx8_prefill_parity: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
double ue8m0(uint8_t u) { return std::ldexp(1.0, (int) u - 127); }

// the CPU's MXFP8 rounding of one 32-value block: (scale byte, codes)
void quant_block(const float* x, uint8_t& sb, uint8_t* q) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    sb = 0;
    float inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        uint32_t bits;
        std::memcpy(&bits, &ratio, 4);
        int e = (int) ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0 ? 1 : 0);
        e = std::max(-127, std::min(127, e));
        sb = (uint8_t) (e + 127);
        const uint32_t ib = sb == 0 ? 0x7F000000u : (uint32_t) (254 - sb) << 23;
        std::memcpy(&inv, &ib, 4);
    }
    for (int i = 0; i < 32; ++i) {
        // to nearest in magnitude, ties to the even code, the sign kept (a value rounding to zero is a signed zero)
        const float v = x[i] * inv;
        const double a = std::fabs((double) v);
        int best = 0;
        double bd = 1e30;
        for (int c = 0; c < 0x7F; ++c) {
            const double d = std::fabs(e4m3((uint8_t) c) - a);
            if (d < bd || (d == bd && (c & 1) == 0)) { bd = d; best = c; }
        }
        if (a > 448.0) best = 0x7E;   // saturating
        q[i] = (uint8_t) (best | (std::signbit(v) ? 0x80 : 0));
    }
}

void fill_blob(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i < kBlob / 132; ++i) {
        uint8_t* blk = b + i * 132;
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 4);
        for (int k = 4; k < 132; ++k) {
            uint8_t c = (uint8_t) rng();
            if ((c & 0x7F) == 0x7F) c = 0x38;
            blk[k] = c;
        }
    }
}

// a row of `cols` activations (planes) times a weight row (132-byte blocks), in double
// `abs_sum` (optional): the sum of the terms' magnitudes, which bounds the FP32 accumulation's error
double dot(const uint8_t* ac, const uint8_t* as, const uint8_t* w, int cols, double* abs_sum = nullptr) {
    double sum = 0.0, mag = 0.0;
    for (int b = 0; b < cols / 128; ++b)
        for (int sb = 0; sb < 4; ++sb) {
            double part = 0.0, part_mag = 0.0;
            for (int k = 0; k < 32; ++k) {
                const double t = e4m3(ac[b * 128 + sb * 32 + k]) * e4m3(w[b * 132 + 4 + sb * 32 + k]);
                part += t;
                part_mag += std::fabs(t);
            }
            const double sc = ue8m0(as[b * 4 + sb]) * ue8m0(w[b * 132 + sb]);
            sum += part * sc;
            mag += part_mag * sc;
        }
    if (abs_sum) *abs_sum = mag;
    return sum;
}

size_t soff(int64_t rows, int64_t cols) { return ((size_t) rows * cols + 15) & ~(size_t) 15; }

struct Dev {
    unsigned long long* blobs;
    int32_t* blk;
};

// the flush: expert_mx8.cpp's mx8_products, the table first
void products(const mx::BlobTable& t, const Dev& d, const int32_t* bounds, int64_t max_rows, const void* xa, int64_t tokens,
              const int32_t* src, float* hf, void* ha, int64_t rows_total, float* dm) {
    mx::write_table(t, d.blobs, nullptr);
    mx::plan_blocks(bounds, t.n, d.blk, nullptr);
    const int64_t blocks = mx::max_blocks(max_rows, t.n);
    mx::Product gu;
    gu.blobs = d.blobs; gu.w_rows = 2 * F; gu.w_cols = H; gu.n = t.n; gu.act = xa; gu.act_rows = tokens;
    gu.bounds = bounds; gu.blk_off = d.blk; gu.blocks = blocks; gu.ids = src; gu.dst = hf; gu.ld_dst = F; gu.swiglu = true;
    mx::run(gu, nullptr);
    mx::quantize_range(hf, F, F, ha, rows_total, bounds, bounds + t.n, max_rows, nullptr);
    mx::Product dn;
    dn.blobs = d.blobs; dn.w_off = kGu; dn.w_rows = H; dn.w_cols = F; dn.n = t.n; dn.act = ha; dn.act_rows = rows_total;
    dn.bounds = bounds; dn.blk_off = d.blk; dn.blocks = blocks; dn.dst = dm; dn.ld_dst = H;
    mx::run(dn, nullptr);
}

int bench() {
    const int T = 8192, K = 8, P = T * K, E = 256;
    uint8_t* w;
    ck(cudaMalloc(&w, (size_t) E * kBlob), "blobs");
    ck(cudaMemset(w, 0x38, (size_t) E * kBlob), "fill");
    float *x, *hf, *dm;
    void *xa, *ha;
    ck(cudaMalloc(&x, (size_t) T * H * 4), "x"); ck(cudaMemset(x, 0, (size_t) T * H * 4), "x0");
    ck(cudaMalloc(&hf, (size_t) P * F * 4), "hf"); ck(cudaMalloc(&dm, (size_t) P * H * 4), "dm");
    ck(cudaMalloc(&xa, mx::act_bytes(T, H)), "xa"); ck(cudaMalloc(&ha, mx::act_bytes(P, F)), "ha");
    std::vector<int32_t> hb(E + 1), src(P);
    for (int j = 0; j <= E; ++j) hb[j] = j * (P / E);
    for (int i = 0; i < P; ++i) src[i] = i % T;
    int32_t *db, *ds;
    Dev d;
    ck(cudaMalloc(&db, (E + 1) * 4), "b"); ck(cudaMalloc(&ds, P * 4), "s");
    ck(cudaMalloc(&d.blobs, mx::kTableMax * 8), "t"); ck(cudaMalloc(&d.blk, (mx::kTableMax + 1) * 4), "k");
    ck(cudaMemcpy(db, hb.data(), (E + 1) * 4, cudaMemcpyHostToDevice), "b");
    ck(cudaMemcpy(ds, src.data(), P * 4, cudaMemcpyHostToDevice), "s");
    auto layer = [&] {
        mx::quantize_tokens(x, T, H, H, xa, nullptr);
        for (int e0 = 0; e0 < E; e0 += mx::kTableMax) {
            mx::BlobTable t;
            t.n = mx::kTableMax;
            for (int i = 0; i < t.n; ++i) t.blob[i] = w + (size_t) (e0 + i) * kBlob;
            products(t, d, db + e0, P, xa, T, ds, hf, ha, P, dm);
        }
    };
    layer();
    ck(cudaDeviceSynchronize(), "warm");
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < 10; ++i) layer();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    ms /= 10.0f;
    const double ops = 2.0 * P * 3.0 * F * H;
    std::printf("MXFP8 experts, %d tokens x %d over %d experts (two batches): %.2f ms per layer, %.1f TOP/s\n", T, K, E, ms,
                ops / (ms * 1e9));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int maj = 0, min_ = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&min_, cudaDevAttrComputeCapabilityMinor, 0);
    if (maj * 10 + min_ < 120) {
        std::printf("qwen4_mx8_prefill_parity: sm_120+ required for block-scaled mma, skipped\n");
        return 77;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench();

    const int n = 5, tokens = 200, row0 = 100, rows_total = 700;
    const int counts[n] = {0, 1, 67, 130, 300};
    std::vector<int32_t> bounds(n + 1);
    bounds[0] = row0;
    for (int j = 0; j < n; ++j) bounds[j + 1] = bounds[j] + counts[j];
    const int rows = bounds[n] - row0;
    std::mt19937 rng(41);
    // blobs at uneven offsets of one buffer (the table, not a stride, places them)
    const size_t gap = 4096 + 48;
    std::vector<uint8_t> hw((size_t) n * (kBlob + gap));
    for (int j = 0; j < n; ++j) fill_blob(hw.data() + (size_t) j * (kBlob + gap) + (j % 2) * 16, rng);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::vector<float> hx((size_t) tokens * H);
    for (float& v : hx) v = nd(rng);
    for (int t = 0; t < tokens; ++t) hx[(size_t) t * H + rng() % H] *= 20.0f;   // outliers
    std::vector<int32_t> src(rows_total, 0);
    for (int r = row0; r < bounds[n]; ++r) src[r] = (int32_t) (rng() % tokens);

    uint8_t* dw; float *dx, *dhf, *ddm; void *dxa, *dha; int32_t *dbounds, *dsrc;
    Dev d;
    ck(cudaMalloc(&dw, hw.size()), "w"); ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMalloc(&dx, hx.size() * 4), "x"); ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMalloc(&dhf, (size_t) rows_total * F * 4), "hf");
    ck(cudaMalloc(&ddm, (size_t) rows_total * H * 4), "dm");
    ck(cudaMalloc(&dxa, mx::act_bytes(tokens, H)), "xa");
    ck(cudaMalloc(&dha, mx::act_bytes(rows_total, F)), "ha");
    ck(cudaMalloc(&dbounds, (n + 1) * 4), "bounds");
    ck(cudaMemcpy(dbounds, bounds.data(), (n + 1) * 4, cudaMemcpyHostToDevice), "bounds");
    ck(cudaMalloc(&dsrc, rows_total * 4), "src"); ck(cudaMemcpy(dsrc, src.data(), rows_total * 4, cudaMemcpyHostToDevice), "src");
    ck(cudaMalloc(&d.blobs, mx::kTableMax * 8), "table"); ck(cudaMalloc(&d.blk, (mx::kTableMax + 1) * 4), "blk");
    // sentinels: rows outside the flush must keep them
    ck(cudaMemset(dhf, 0x7F, (size_t) rows_total * F * 4), "hf0");
    ck(cudaMemset(ddm, 0x7F, (size_t) rows_total * H * 4), "dm0");
    ck(cudaMemset(dha, 0x5A, mx::act_bytes(rows_total, F)), "ha0");

    mx::BlobTable t;
    t.n = n;
    for (int j = 0; j < n; ++j) t.blob[j] = dw + (size_t) j * (kBlob + gap) + (j % 2) * 16;
    mx::quantize_tokens(dx, tokens, H, H, dxa, nullptr);
    products(t, d, dbounds, rows, dxa, tokens, dsrc, dhf, dha, rows_total, ddm);
    ck(cudaDeviceSynchronize(), "run");

    std::vector<uint8_t> xa(mx::act_bytes(tokens, H)), ha(mx::act_bytes(rows_total, F));
    std::vector<float> hf((size_t) rows_total * F), dm((size_t) rows_total * H);
    ck(cudaMemcpy(xa.data(), dxa, xa.size(), cudaMemcpyDeviceToHost), "xa");
    ck(cudaMemcpy(ha.data(), dha, ha.size(), cudaMemcpyDeviceToHost), "ha");
    ck(cudaMemcpy(hf.data(), dhf, hf.size() * 4, cudaMemcpyDeviceToHost), "hf");
    ck(cudaMemcpy(dm.data(), ddm, dm.size() * 4, cudaMemcpyDeviceToHost), "dm");
    int fails = 0;

    // activations: the CPU's rounding, bit for bit
    int bad_q = 0;
    for (int tk = 0; tk < tokens; ++tk)
        for (int b = 0; b < H / 32; ++b) {
            uint8_t sb, q[32];
            quant_block(&hx[(size_t) tk * H + b * 32], sb, q);
            bad_q += sb != xa[soff(tokens, H) + (size_t) tk * (H / 32) + b];
            bad_q += std::memcmp(q, &xa[(size_t) tk * H + b * 32], 32) != 0;
        }
    std::printf("  quantize_tokens: %d blocks differ from the CPU's rounding  %s\n", bad_q, bad_q ? "FAIL" : "ok");
    fails += bad_q != 0;

    // gate/up + SwiGLU (the kernel's sigmoid is a fast form: 1e-3 of the row's largest |h|)
    double hmax = 0, herr = 0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w = hw.data() + (size_t) j * (kBlob + gap) + (j % 2) * 16;
        for (int r = bounds[j]; r < bounds[j + 1]; r += 3) {
            const int tk = src[r];
            for (int c = 0; c < F; ++c) {
                const double g = dot(&xa[(size_t) tk * H], &xa[soff(tokens, H) + (size_t) tk * (H / 32)], w + (size_t) c * (H / 128) * 132, H);
                const double u = dot(&xa[(size_t) tk * H], &xa[soff(tokens, H) + (size_t) tk * (H / 32)],
                                     w + (size_t) (F + c) * (H / 128) * 132, H);
                const double ref = g / (1.0 + std::exp(-g)) * u;
                hmax = std::max(hmax, std::fabs(ref));
                herr = std::max(herr, std::fabs(ref - hf[(size_t) r * F + c]));
            }
        }
    }
    const bool h_ok = herr <= 1e-3 * hmax && std::isfinite(herr);
    std::printf("  gate_up + SwiGLU (FP32 H) vs double: max abs %.3e, max |ref| %.3e  %s\n", herr, hmax, h_ok ? "ok" : "FAIL");
    fails += !h_ok;

    // H planes: the flush's rows are the CPU's rounding of the kernel's H; the others keep the sentinel
    int bad_h = 0, touched = 0;
    for (int r = 0; r < rows_total; ++r) {
        const bool in = r >= row0 && r < bounds[n];
        for (int b = 0; b < F / 32; ++b) {
            const uint8_t* code = &ha[(size_t) r * F + b * 32];
            const uint8_t s = ha[soff(rows_total, F) + (size_t) r * (F / 32) + b];
            if (in) {
                uint8_t sb, q[32];
                quant_block(&hf[(size_t) r * F + b * 32], sb, q);
                bad_h += sb != s || std::memcmp(q, code, 32) != 0;
            } else {
                touched += s != 0x5A || code[0] != 0x5A || code[31] != 0x5A;
            }
        }
    }
    std::printf("  quantize_range: %d blocks differ in the flush, %d outside it written  %s\n", bad_h, touched,
                bad_h || touched ? "FAIL" : "ok");
    fails += bad_h != 0 || touched != 0;

    // down: against double on the kernel's H planes; rows outside untouched. The e4m3 products and the power-of-two
    // scales are exact in FP32, so the kernel's error is its FP32 sums': at most 32 adds inside a block and F / 32
    // across blocks, each off by at most one unit in the last place (2^-23 relative, allowing truncating adds), of a
    // running sum no larger than the terms' magnitudes summed. The check is that worst case per output.
    double derr = 0;   // the largest error as a fraction of its bound
    int dm_touched = 0;
    uint32_t sentinel;
    std::memset(&sentinel, 0x7F, 4);
    const double ulp_adds = (32.0 + F / 32.0) * std::ldexp(1.0, -23);
    for (int j = 0; j < n; ++j) {
        const uint8_t* w = hw.data() + (size_t) j * (kBlob + gap) + (j % 2) * 16 + kGu;
        for (int r = bounds[j]; r < bounds[j + 1]; r += 2)
            for (int c = 0; c < H; c += 5) {
                double mag = 0.0;
                const double ref = dot(&ha[(size_t) r * F], &ha[soff(rows_total, F) + (size_t) r * (F / 32)],
                                       w + (size_t) c * (F / 128) * 132, F, &mag);
                const double bound = ulp_adds * mag + 1e-30;
                derr = std::max(derr, std::fabs(ref - dm[(size_t) r * H + c]) / bound);
            }
    }
    for (int r = 0; r < rows_total; ++r) {
        if (r >= row0 && r < bounds[n]) continue;
        uint32_t u;
        std::memcpy(&u, &dm[(size_t) r * H], 4);
        dm_touched += u != sentinel;
    }
    const bool d_ok = derr <= 1.0 && dm_touched == 0;
    std::printf("  down (FP32 Dm) vs double: max error %.3f of the FP32 sum bound, rows outside the flush written %d  %s\n",
                derr, dm_touched,
                d_ok ? "ok" : "FAIL");
    fails += !d_ok;

    // the same experts in two batches (3 + 2): bitwise the same rows
    {
        float* dm2;
        ck(cudaMalloc(&dm2, (size_t) rows_total * H * 4), "dm2");
        mx::BlobTable a, b;
        a.n = 3; b.n = 2;
        for (int j = 0; j < 3; ++j) a.blob[j] = t.blob[j];
        for (int j = 0; j < 2; ++j) b.blob[j] = t.blob[3 + j];
        products(a, d, dbounds, bounds[3] - row0, dxa, tokens, dsrc, dhf, dha, rows_total, dm2);
        products(b, d, dbounds + 3, bounds[n] - bounds[3], dxa, tokens, dsrc, dhf, dha, rows_total, dm2);
        ck(cudaDeviceSynchronize(), "split");
        std::vector<float> dmb((size_t) rows_total * H);
        ck(cudaMemcpy(dmb.data(), dm2, dmb.size() * 4, cudaMemcpyDeviceToHost), "dm2");
        const bool same = !std::memcmp(&dm[(size_t) row0 * H], &dmb[(size_t) row0 * H], (size_t) rows * H * 4);
        std::printf("  two batches (3 + 2) vs one: Dm rows %s\n", same ? "bitwise equal" : "DIFFER");
        fails += !same;
        cudaFree(dm2);
    }
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
