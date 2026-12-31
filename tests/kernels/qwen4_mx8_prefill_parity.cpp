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
//   - fused swiglu_act vs unfused dst + quantize_range (plain SwiGLU, softcap, GELU): bitwise identical H planes
//     (including sentinels outside the flush) and bitwise identical Dm rows; batch-split (3 + 2), single-row position
//     invariance, and full kTableMax=256 batch parity.
//   - --bench: a chunk of 8192 tokens x 8 over 256 experts (kTableMax=256), unfused vs fused swiglu_act, us and TFLOP/s.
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

struct FloatCheck {
    int nonfinite = 0;
    bool nonzero = false;
};

FloatCheck check_finite_f32(const float* p, size_t n) {
    FloatCheck c;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) ++c.nonfinite;
        else if (p[i] != 0.0f) c.nonzero = true;
    }
    return c;
}

struct MxCheck {
    int nan_codes = 0;
    int nan_scales = 0;
    bool nonzero = false;
};

MxCheck check_valid_mxfp8(const uint8_t* ha, int64_t rows_total, int64_t cols, int r0, int r1) {
    MxCheck c;
    const size_t sc_base = soff(rows_total, cols);
    const int64_t nsb = cols / 32;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row_c = ha + (size_t) r * (size_t) cols;
        for (int64_t k = 0; k < cols; ++k) {
            const uint8_t b = row_c[k];
            if ((b & 0x7F) == 0x7F) ++c.nan_codes;
            else if ((b & 0x7F) != 0) c.nonzero = true;
        }
        const uint8_t* row_s = ha + sc_base + (size_t) r * (size_t) nsb;
        for (int64_t b = 0; b < nsb; ++b) {
            if (row_s[b] == 0xFF) ++c.nan_scales;
            else if (row_s[b] != 0) c.nonzero = true;
        }
    }
    return c;
}

int check_mxfp8_outside_sentinel(const uint8_t* ha, int64_t rows_total, int64_t cols, int r0, int r1, uint8_t sent) {
    int touched = 0;
    const size_t sc_base = soff(rows_total, cols);
    const int64_t nsb = cols / 32;
    for (int r = 0; r < rows_total; ++r) {
        if (r >= r0 && r < r1) continue;
        const uint8_t* row_c = ha + (size_t) r * (size_t) cols;
        for (int64_t k = 0; k < cols; ++k) touched += row_c[k] != sent;
        const uint8_t* row_s = ha + sc_base + (size_t) r * (size_t) nsb;
        for (int64_t b = 0; b < nsb; ++b) touched += row_s[b] != sent;
    }
    return touched;
}

bool mxfp8_active_equal(const uint8_t* a, const uint8_t* b, int64_t rows_total, int64_t cols, int r0, int r1) {
    const size_t sc_base = soff(rows_total, cols);
    const int64_t nsb = cols / 32;
    const size_t n_rows = (size_t) (r1 - r0);
    return std::memcmp(a + (size_t) r0 * (size_t) cols, b + (size_t) r0 * (size_t) cols, n_rows * (size_t) cols) == 0 &&
           std::memcmp(a + sc_base + (size_t) r0 * (size_t) nsb, b + sc_base + (size_t) r0 * (size_t) nsb,
                       n_rows * (size_t) nsb) == 0;
}

int check_f32_outside_sentinel(const float* buf, int64_t rows_total, int64_t cols, int r0, int r1, uint8_t sent_byte) {
    uint32_t sent;
    std::memset(&sent, sent_byte, 4);
    int touched = 0;
    for (int r = 0; r < rows_total; ++r) {
        if (r >= r0 && r < r1) continue;
        for (int64_t c = 0; c < cols; ++c) {
            uint32_t u;
            std::memcpy(&u, &buf[(size_t) r * (size_t) cols + (size_t) c], 4);
            touched += u != sent;
        }
    }
    return touched;
}

struct Dev {
    unsigned long long* blobs;
    int32_t* blk;
};

// the flush: expert_mx8.cpp's mx8_products, the table first
void products(const mx::BlobTable& t, const Dev& d, const int32_t* bounds, int64_t max_rows, const void* xa, int64_t tokens,
              const int32_t* src, float* hf, void* ha, int64_t rows_total, float* dm, bool fused = false) {
    mx::write_table(t, d.blobs, nullptr);
    mx::plan_blocks(bounds, t.n, d.blk, nullptr);
    const int64_t blocks = mx::max_blocks(max_rows, t.n);
    mx::Product gu;
    gu.blobs = d.blobs; gu.w_rows = 2 * F; gu.w_cols = H; gu.n = t.n; gu.act = xa; gu.act_rows = tokens;
    gu.bounds = bounds; gu.blk_off = d.blk; gu.blocks = blocks; gu.ids = src; gu.swiglu = true;
    if (fused) {
        gu.swiglu_act = ha; gu.swiglu_rows = rows_total;
        mx::run(gu, nullptr);
    } else {
        gu.dst = hf; gu.ld_dst = F;
        mx::run(gu, nullptr);
        mx::quantize_range(hf, F, F, ha, rows_total, bounds, bounds + t.n, max_rows, nullptr);
    }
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
    ck(cudaMalloc(&x, (size_t) T * H * 4), "x");
    // Deterministic non-zero activations (with per-token outliers) so block_scale runs with amax > 0 on every block.
    std::vector<float> hx((size_t) T * H);
    {
        constexpr size_t kSeedLen = 16384;
        std::vector<float> pat(kSeedLen);
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (float& v : pat) {
            v = nd(rng);
            if (std::fabs(v) < 1e-3f) v = 0.125f;
        }
        for (int t = 0; t < T; ++t) {
            const size_t base = ((size_t) t * 257u) % kSeedLen;
            for (int c = 0; c < H; ++c) hx[(size_t) t * H + c] = pat[(base + (size_t) c) % kSeedLen];
            hx[(size_t) t * H + (size_t) ((t * 131) % H)] *= 16.0f;
        }
    }
    ck(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x_fill");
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
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "ev_a"); ck(cudaEventCreate(&b), "ev_b");
    int bench_fails = 0;
    auto run_mode = [&](const char* label, bool fused) {
        auto layer = [&] {
            mx::quantize_tokens(x, T, H, H, xa, nullptr);
            for (int e0 = 0; e0 < E; e0 += mx::kTableMax) {
                mx::BlobTable t;
                t.n = std::min(mx::kTableMax, E - e0);
                for (int i = 0; i < t.n; ++i) t.blob[i] = w + (size_t) (e0 + i) * kBlob;
                products(t, d, db + e0, P, xa, T, ds, hf, ha, P, dm, fused);
            }
        };
        auto gu_only = [&] {
            for (int e0 = 0; e0 < E; e0 += mx::kTableMax) {
                mx::BlobTable t;
                t.n = std::min(mx::kTableMax, E - e0);
                for (int i = 0; i < t.n; ++i) t.blob[i] = w + (size_t) (e0 + i) * kBlob;
                mx::write_table(t, d.blobs, nullptr);
                mx::plan_blocks(db + e0, t.n, d.blk, nullptr);
                mx::Product gu;
                gu.blobs = d.blobs; gu.w_rows = 2 * F; gu.w_cols = H; gu.n = t.n; gu.act = xa; gu.act_rows = T;
                gu.bounds = db + e0; gu.blk_off = d.blk; gu.blocks = mx::max_blocks(P, t.n); gu.ids = ds;
                gu.swiglu = true;
                if (fused) {
                    gu.swiglu_act = ha; gu.swiglu_rows = P;
                    mx::run(gu, nullptr);
                } else {
                    gu.dst = hf; gu.ld_dst = F;
                    mx::run(gu, nullptr);
                    mx::quantize_range(hf, F, F, ha, P, db + e0, db + e0 + t.n, P, nullptr);
                }
            }
        };
        layer();
        ck(cudaDeviceSynchronize(), "warm");
        ck(cudaEventRecord(a), "rec_gu_a");
        for (int i = 0; i < 10; ++i) gu_only();
        ck(cudaEventRecord(b), "rec_gu_b");
        ck(cudaEventSynchronize(b), "sync_gu_b");
        float gu_ms = 0.0f;
        ck(cudaEventElapsedTime(&gu_ms, a, b), "el_gu");
        if (!std::isfinite(gu_ms) || gu_ms <= 0.0f) {
            std::printf("  invalid bench elapsed time (gu %s): %.6f ms FAIL\n", label, gu_ms);
            ++bench_fails;
            return;
        }
        gu_ms /= 10.0f;
        const double gu_ops = 2.0 * P * 2.0 * F * H;
        std::printf("MXFP8 gate_up+swiglu+quant (%s), %dx%d/%d (kTableMax=%d): %.1f us, %.1f TFLOP/s\n",
                    label, T, K, E, mx::kTableMax, gu_ms * 1000.0f, gu_ops / (gu_ms * 1e9));

        ck(cudaEventRecord(a), "rec_layer_a");
        for (int i = 0; i < 10; ++i) layer();
        ck(cudaEventRecord(b), "rec_layer_b");
        ck(cudaEventSynchronize(b), "sync_layer_b");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a, b), "el_layer");
        if (!std::isfinite(ms) || ms <= 0.0f) {
            std::printf("  invalid bench elapsed time (layer %s): %.6f ms FAIL\n", label, ms);
            ++bench_fails;
            return;
        }
        ms /= 10.0f;
        const double ops = 2.0 * P * 3.0 * F * H;
        std::printf("MXFP8 experts (%s), %d tokens x %d over %d experts (kTableMax=%d): %.1f us (%.2f ms) per layer, %.1f TFLOP/s\n",
                    label, T, K, E, mx::kTableMax, ms * 1000.0f, ms, ops / (ms * 1e9));
    };
    // ABBA ordering to avoid clock/thermal bias between unfused and fused modes.
    run_mode("unfused_A1", false);
    run_mode("fused_swiglu_mx8_B1", true);
    run_mode("fused_swiglu_mx8_B2", true);
    run_mode("unfused_A2", false);
    ck(cudaEventDestroy(a), "ev_da"); ck(cudaEventDestroy(b), "ev_db");
    ck(cudaFree(w), "fw"); ck(cudaFree(x), "fx"); ck(cudaFree(hf), "fhf"); ck(cudaFree(dm), "fdm");
    ck(cudaFree(xa), "fxa"); ck(cudaFree(ha), "fha");
    ck(cudaFree(db), "fdb"); ck(cudaFree(ds), "fds"); ck(cudaFree(d.blobs), "fblobs"); ck(cudaFree(d.blk), "fblk");
    return bench_fails ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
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
    const FloatCheck hf_chk = check_finite_f32(&hf[(size_t) row0 * F], (size_t) rows * F);
    int h_ref_nonfinite = 0;
    double hmax = 0.0, herr = 0.0;
    for (int j = 0; j < n; ++j) {
        const uint8_t* w = hw.data() + (size_t) j * (kBlob + gap) + (j % 2) * 16;
        for (int r = bounds[j]; r < bounds[j + 1]; r += 3) {
            const int tk = src[r];
            for (int c = 0; c < F; ++c) {
                const double g = dot(&xa[(size_t) tk * H], &xa[soff(tokens, H) + (size_t) tk * (H / 32)], w + (size_t) c * (H / 128) * 132, H);
                const double u = dot(&xa[(size_t) tk * H], &xa[soff(tokens, H) + (size_t) tk * (H / 32)],
                                     w + (size_t) (F + c) * (H / 128) * 132, H);
                const double ref = g / (1.0 + std::exp(-g)) * u;
                const double got = hf[(size_t) r * F + c];
                if (!std::isfinite(ref) || !std::isfinite(got)) {
                    ++h_ref_nonfinite;
                    continue;
                }
                const double abs_ref = std::fabs(ref), abs_err = std::fabs(ref - got);
                if (abs_ref > hmax) hmax = abs_ref;
                if (abs_err > herr) herr = abs_err;
            }
        }
    }
    const bool h_ok = hf_chk.nonfinite == 0 && hf_chk.nonzero && h_ref_nonfinite == 0 &&
                      std::isfinite(herr) && hmax > 0.0 && herr <= 1e-3 * hmax;
    std::printf("  gate_up + SwiGLU (FP32 H) vs double: max abs %.3e, max |ref| %.3e, rel %.3e, nonfinite %d  %s\n",
                herr, hmax, hmax > 0.0 ? herr / hmax : 0.0, hf_chk.nonfinite + h_ref_nonfinite, h_ok ? "ok" : "FAIL");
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
    const MxCheck ha_chk = check_valid_mxfp8(ha.data(), rows_total, F, row0, bounds[n]);
    const bool ha_ok = bad_h == 0 && touched == 0 && ha_chk.nan_codes == 0 && ha_chk.nan_scales == 0 && ha_chk.nonzero;
    std::printf("  quantize_range: %d blocks differ in the flush, %d outside written, nan(c/s)=%d/%d  %s\n",
                bad_h, touched, ha_chk.nan_codes, ha_chk.nan_scales, ha_ok ? "ok" : "FAIL");
    fails += !ha_ok;

    // down: against double on the kernel's H planes; rows outside untouched. The e4m3 products and the power-of-two
    // scales are exact in FP32, so the kernel's error is its FP32 sums': at most 32 adds inside a block and F / 32
    // across blocks, each off by at most one unit in the last place (2^-23 relative, allowing truncating adds), of a
    // running sum no larger than the terms' magnitudes summed. The check is that worst case per output.
    const FloatCheck dm_chk = check_finite_f32(&dm[(size_t) row0 * H], (size_t) rows * H);
    int d_ref_nonfinite = 0;
    double derr = 0.0, d_max_abs = 0.0, d_max_ref = 0.0;
    const double ulp_adds = (32.0 + F / 32.0) * std::ldexp(1.0, -23);
    for (int j = 0; j < n; ++j) {
        const uint8_t* w = hw.data() + (size_t) j * (kBlob + gap) + (j % 2) * 16 + kGu;
        for (int r = bounds[j]; r < bounds[j + 1]; r += 2)
            for (int c = 0; c < H; c += 5) {
                double mag = 0.0;
                const double ref = dot(&ha[(size_t) r * F], &ha[soff(rows_total, F) + (size_t) r * (F / 32)],
                                       w + (size_t) c * (F / 128) * 132, F, &mag);
                const double got = dm[(size_t) r * H + c];
                if (!std::isfinite(ref) || !std::isfinite(got)) {
                    ++d_ref_nonfinite;
                    continue;
                }
                const double abs_ref = std::fabs(ref), abs_err = std::fabs(ref - got);
                const double ratio = abs_err / (ulp_adds * mag + 1e-30);
                if (abs_ref > d_max_ref) d_max_ref = abs_ref;
                if (abs_err > d_max_abs) d_max_abs = abs_err;
                if (ratio > derr) derr = ratio;
            }
    }
    const int dm_touched = check_f32_outside_sentinel(dm.data(), rows_total, H, row0, bounds[n], 0x7F);
    const double d_max_rel = d_max_ref > 0.0 ? d_max_abs / d_max_ref : 0.0;
    const bool d_ok = dm_chk.nonfinite == 0 && dm_chk.nonzero && d_ref_nonfinite == 0 &&
                      std::isfinite(derr) && derr <= 1.0 && dm_touched == 0;
    std::printf("  down (FP32 Dm) vs double: max abs %.3e, max |ref| %.3e, max rel %.3e (%.3f of FP32 sum bound), outside written %d, nonfinite %d  %s\n",
                d_max_abs, d_max_ref, d_max_rel, derr, dm_touched, dm_chk.nonfinite + d_ref_nonfinite,
                d_ok ? "ok" : "FAIL");
    fails += !d_ok;

    // the same experts in two batches (3 + 2): bitwise the same rows
    {
        float* dm2;
        ck(cudaMalloc(&dm2, (size_t) rows_total * H * 4), "dm2");
        ck(cudaMemset(dm2, 0x3C, (size_t) rows_total * H * 4), "dm2_0");
        mx::BlobTable a, b;
        a.n = 3; b.n = 2;
        for (int j = 0; j < 3; ++j) a.blob[j] = t.blob[j];
        for (int j = 0; j < 2; ++j) b.blob[j] = t.blob[3 + j];
        products(a, d, dbounds, bounds[3] - row0, dxa, tokens, dsrc, dhf, dha, rows_total, dm2);
        products(b, d, dbounds + 3, bounds[n] - bounds[3], dxa, tokens, dsrc, dhf, dha, rows_total, dm2);
        ck(cudaDeviceSynchronize(), "split");
        std::vector<float> dmb((size_t) rows_total * H);
        ck(cudaMemcpy(dmb.data(), dm2, dmb.size() * 4, cudaMemcpyDeviceToHost), "dm2");
        const bool same = !std::memcmp(&dm[(size_t) row0 * H], &dmb[(size_t) row0 * H], (size_t) rows * H * 4) &&
                          check_f32_outside_sentinel(dmb.data(), rows_total, H, row0, bounds[n], 0x3C) == 0;
        std::printf("  two batches (3 + 2) vs one: Dm rows %s\n", same ? "bitwise equal" : "DIFFER");
        fails += !same;
        ck(cudaFree(dm2), "fdm2");
    }
    // fused SwiGLU -> MXFP8 planes: distinct sentinels (0xA5/0x3C vs unfused 0x5A/0x7F) so a no-op cannot pass,
    // 0-ULP bitwise identical active ha planes and Dm rows (and untouched outside sentinels), plus batch-split (3 + 2),
    // single-row position invariance, softcap/GELU variants, non-GATHER, and full kTableMax=256 batch
    {
        void* dha_f;
        float* ddm_f;
        ck(cudaMalloc(&dha_f, mx::act_bytes(rows_total, F)), "ha_f");
        ck(cudaMalloc(&ddm_f, (size_t) rows_total * H * 4), "dm_f");
        ck(cudaMemset(dha_f, 0xA5, mx::act_bytes(rows_total, F)), "ha_f0");
        ck(cudaMemset(ddm_f, 0x3C, (size_t) rows_total * H * 4), "dm_f0");
        products(t, d, dbounds, rows, dxa, tokens, dsrc, nullptr, dha_f, rows_total, ddm_f, true);
        ck(cudaDeviceSynchronize(), "fused");
        std::vector<uint8_t> ha_f(mx::act_bytes(rows_total, F));
        std::vector<float> dm_f((size_t) rows_total * H);
        ck(cudaMemcpy(ha_f.data(), dha_f, ha_f.size(), cudaMemcpyDeviceToHost), "ha_f");
        ck(cudaMemcpy(dm_f.data(), ddm_f, dm_f.size() * 4, cudaMemcpyDeviceToHost), "dm_f");
        const MxCheck haf_chk = check_valid_mxfp8(ha_f.data(), rows_total, F, row0, bounds[n]);
        const FloatCheck dmf_chk = check_finite_f32(&dm_f[(size_t) row0 * H], (size_t) rows * H);
        const bool same_ha = mxfp8_active_equal(ha.data(), ha_f.data(), rows_total, F, row0, bounds[n]) &&
                             check_mxfp8_outside_sentinel(ha_f.data(), rows_total, F, row0, bounds[n], 0xA5) == 0 &&
                             haf_chk.nan_codes == 0 && haf_chk.nan_scales == 0 && haf_chk.nonzero;
        const bool same_dm = std::memcmp(&dm[(size_t) row0 * H], &dm_f[(size_t) row0 * H], (size_t) rows * H * 4) == 0 &&
                             check_f32_outside_sentinel(dm_f.data(), rows_total, H, row0, bounds[n], 0x3C) == 0 &&
                             dmf_chk.nonfinite == 0 && dmf_chk.nonzero;
        std::printf("  fused swiglu_act vs unfused: ha planes %s, Dm rows %s\n",
                    same_ha ? "bitwise equal (0-ULP)" : "DIFFER",
                    same_dm ? "bitwise equal (0-ULP)" : "DIFFER");
        fails += (!same_ha || !same_dm);

        // batch-split (3 + 2) in fused mode: distinct sentinels, bitwise identical active ha and Dm
        ck(cudaMemset(dha_f, 0xA5, mx::act_bytes(rows_total, F)), "ha_fs0");
        ck(cudaMemset(ddm_f, 0x3C, (size_t) rows_total * H * 4), "dm_fs0");
        mx::BlobTable ta, tb;
        ta.n = 3; tb.n = 2;
        for (int j = 0; j < 3; ++j) ta.blob[j] = t.blob[j];
        for (int j = 0; j < 2; ++j) tb.blob[j] = t.blob[3 + j];
        products(ta, d, dbounds, bounds[3] - row0, dxa, tokens, dsrc, nullptr, dha_f, rows_total, ddm_f, true);
        products(tb, d, dbounds + 3, bounds[n] - bounds[3], dxa, tokens, dsrc, nullptr, dha_f, rows_total, ddm_f, true);
        ck(cudaDeviceSynchronize(), "fused split");
        ck(cudaMemcpy(ha_f.data(), dha_f, ha_f.size(), cudaMemcpyDeviceToHost), "ha_fs");
        ck(cudaMemcpy(dm_f.data(), ddm_f, dm_f.size() * 4, cudaMemcpyDeviceToHost), "dm_fs");
        const bool split_ok = mxfp8_active_equal(ha.data(), ha_f.data(), rows_total, F, row0, bounds[n]) &&
                              check_mxfp8_outside_sentinel(ha_f.data(), rows_total, F, row0, bounds[n], 0xA5) == 0 &&
                              std::memcmp(&dm[(size_t) row0 * H], &dm_f[(size_t) row0 * H], (size_t) rows * H * 4) == 0 &&
                              check_f32_outside_sentinel(dm_f.data(), rows_total, H, row0, bounds[n], 0x3C) == 0;
        std::printf("  fused two batches (3 + 2) vs one: ha & Dm %s\n", split_ok ? "bitwise equal" : "DIFFER");
        fails += !split_ok;

        // position/batch-width invariance: one row from expert 4 at row 0 of a 1-row batch matches full flush bit for bit
        const int probe_e = 4, probe_r = bounds[probe_e] + 173, probe_tk = src[probe_r];
        int32_t* db1; int32_t* ds1; void* dha1; float* ddm1;
        const int32_t hb1[2] = {0, 1}, hs1[1] = {probe_tk};
        ck(cudaMalloc(&db1, 8), "b1"); ck(cudaMemcpy(db1, hb1, 8, cudaMemcpyHostToDevice), "b1");
        ck(cudaMalloc(&ds1, 4), "s1"); ck(cudaMemcpy(ds1, hs1, 4, cudaMemcpyHostToDevice), "s1");
        ck(cudaMalloc(&dha1, mx::act_bytes(1, F)), "ha1"); ck(cudaMalloc(&ddm1, (size_t) H * 4), "dm1");
        ck(cudaMemset(dha1, 0xA5, mx::act_bytes(1, F)), "ha1_0");
        ck(cudaMemset(ddm1, 0x3C, (size_t) H * 4), "dm1_0");
        mx::BlobTable t1; t1.n = 1; t1.blob[0] = t.blob[probe_e];
        products(t1, d, db1, 1, dxa, tokens, ds1, nullptr, dha1, 1, ddm1, true);
        ck(cudaDeviceSynchronize(), "fused solo");
        std::vector<uint8_t> ha1(mx::act_bytes(1, F)); std::vector<float> dm1(H);
        ck(cudaMemcpy(ha1.data(), dha1, ha1.size(), cudaMemcpyDeviceToHost), "ha1");
        ck(cudaMemcpy(dm1.data(), ddm1, dm1.size() * 4, cudaMemcpyDeviceToHost), "dm1");
        const MxCheck ha1_chk = check_valid_mxfp8(ha1.data(), 1, F, 0, 1);
        const FloatCheck dm1_chk = check_finite_f32(dm1.data(), H);
        const bool inv_ok = ha1_chk.nan_codes == 0 && ha1_chk.nan_scales == 0 && ha1_chk.nonzero &&
                            dm1_chk.nonfinite == 0 && dm1_chk.nonzero &&
                            std::memcmp(ha1.data(), &ha[(size_t) probe_r * F], F) == 0 &&
                            std::memcmp(&ha1[soff(1, F)], &ha[soff(rows_total, F) + (size_t) probe_r * (F / 32)], F / 32) == 0 &&
                            std::memcmp(dm1.data(), &dm[(size_t) probe_r * H], (size_t) H * 4) == 0;
        std::printf("  fused position/batch invariance (1 row vs %d-row flush): %s\n", rows, inv_ok ? "bitwise equal" : "DIFFER");
        fails += !inv_ok;
        ck(cudaFree(db1), "fb1"); ck(cudaFree(ds1), "fs1"); ck(cudaFree(dha1), "fha1"); ck(cudaFree(ddm1), "fdm1");

        // softcap and GELU modes: distinct sentinels (0x5A vs 0xA5), bitwise equal active rows, outside untouched
        auto check_variant = [&](const char* name, bool gelu, float cg, float cu) {
            void *du, *df;
            ck(cudaMalloc(&du, mx::act_bytes(rows_total, F)), "vu");
            ck(cudaMalloc(&df, mx::act_bytes(rows_total, F)), "vf");
            ck(cudaMemset(dhf, 0x7F, (size_t) rows_total * F * 4), "vhf0");
            ck(cudaMemset(du, 0x5A, mx::act_bytes(rows_total, F)), "vu0");
            ck(cudaMemset(df, 0xA5, mx::act_bytes(rows_total, F)), "vf0");
            mx::write_table(t, d.blobs, nullptr);
            mx::plan_blocks(dbounds, t.n, d.blk, nullptr);
            mx::Product g;
            g.blobs = d.blobs; g.w_rows = 2 * F; g.w_cols = H; g.n = t.n; g.act = dxa; g.act_rows = tokens;
            g.bounds = dbounds; g.blk_off = d.blk; g.blocks = mx::max_blocks(rows, t.n); g.ids = dsrc;
            g.swiglu = true; g.gelu = gelu; g.gate_softcap = cg; g.up_softcap = cu;
            g.dst = dhf; g.ld_dst = F;
            mx::run(g, nullptr);
            mx::quantize_range(dhf, F, F, du, rows_total, dbounds, dbounds + t.n, rows, nullptr);
            g.dst = nullptr; g.ld_dst = 0; g.swiglu_act = df; g.swiglu_rows = rows_total;
            mx::run(g, nullptr);
            ck(cudaDeviceSynchronize(), name);
            std::vector<uint8_t> hu(mx::act_bytes(rows_total, F)), hf_v(mx::act_bytes(rows_total, F));
            ck(cudaMemcpy(hu.data(), du, hu.size(), cudaMemcpyDeviceToHost), "hu");
            ck(cudaMemcpy(hf_v.data(), df, hf_v.size(), cudaMemcpyDeviceToHost), "hf_v");
            const MxCheck vu_chk = check_valid_mxfp8(hu.data(), rows_total, F, row0, bounds[n]);
            const MxCheck vf_chk = check_valid_mxfp8(hf_v.data(), rows_total, F, row0, bounds[n]);
            const bool ok = vu_chk.nan_codes == 0 && vu_chk.nan_scales == 0 && vu_chk.nonzero &&
                            vf_chk.nan_codes == 0 && vf_chk.nan_scales == 0 && vf_chk.nonzero &&
                            mxfp8_active_equal(hu.data(), hf_v.data(), rows_total, F, row0, bounds[n]) &&
                            check_mxfp8_outside_sentinel(hu.data(), rows_total, F, row0, bounds[n], 0x5A) == 0 &&
                            check_mxfp8_outside_sentinel(hf_v.data(), rows_total, F, row0, bounds[n], 0xA5) == 0;
            std::printf("  fused swiglu_act (%s) vs unfused: ha planes %s\n", name, ok ? "bitwise equal" : "DIFFER");
            fails += !ok;
            ck(cudaFree(du), "fvu"); ck(cudaFree(df), "fvf");
        };
        check_variant("softcap 15", false, 15.0f, 15.0f);
        check_variant("gelu", true, 0.0f, 0.0f);

        // non-GATHER (ids == nullptr) fused swiglu_act vs unfused: distinct sentinels, exercises gemm_kernel<false, true, false>
        {
            const int32_t hbn[4] = {0, 1, 68, 198};
            const int rn = hbn[3];
            int32_t* dbn; void *du, *df;
            ck(cudaMalloc(&dbn, 16), "bn"); ck(cudaMemcpy(dbn, hbn, 16, cudaMemcpyHostToDevice), "bn");
            ck(cudaMalloc(&du, mx::act_bytes(rn, F)), "ngu"); ck(cudaMalloc(&df, mx::act_bytes(rn, F)), "ngf");
            ck(cudaMemset(dhf, 0x7F, (size_t) rn * F * 4), "nghf0");
            ck(cudaMemset(du, 0x5A, mx::act_bytes(rn, F)), "ngu0");
            ck(cudaMemset(df, 0xA5, mx::act_bytes(rn, F)), "ngf0");
            mx::BlobTable tn; tn.n = 3;
            for (int j = 0; j < 3; ++j) tn.blob[j] = t.blob[j];
            mx::write_table(tn, d.blobs, nullptr);
            mx::plan_blocks(dbn, tn.n, d.blk, nullptr);
            mx::Product g;
            g.blobs = d.blobs; g.w_rows = 2 * F; g.w_cols = H; g.n = tn.n; g.act = dxa; g.act_rows = tokens;
            g.bounds = dbn; g.blk_off = d.blk; g.blocks = mx::max_blocks(rn, tn.n); g.swiglu = true;
            g.dst = dhf; g.ld_dst = F;
            mx::run(g, nullptr);
            mx::quantize_range(dhf, F, F, du, rn, dbn, dbn + tn.n, rn, nullptr);
            g.dst = nullptr; g.ld_dst = 0; g.swiglu_act = df; g.swiglu_rows = rn;
            mx::run(g, nullptr);
            ck(cudaDeviceSynchronize(), "non-gather");
            std::vector<uint8_t> hu(mx::act_bytes(rn, F)), hf_v(mx::act_bytes(rn, F));
            ck(cudaMemcpy(hu.data(), du, hu.size(), cudaMemcpyDeviceToHost), "ngu");
            ck(cudaMemcpy(hf_v.data(), df, hf_v.size(), cudaMemcpyDeviceToHost), "ngf");
            const MxCheck ngu_chk = check_valid_mxfp8(hu.data(), rn, F, 0, rn);
            const MxCheck ngf_chk = check_valid_mxfp8(hf_v.data(), rn, F, 0, rn);
            const bool ng_ok = ngu_chk.nan_codes == 0 && ngu_chk.nan_scales == 0 && ngu_chk.nonzero &&
                               ngf_chk.nan_codes == 0 && ngf_chk.nan_scales == 0 && ngf_chk.nonzero &&
                               mxfp8_active_equal(hu.data(), hf_v.data(), rn, F, 0, rn);
            std::printf("  fused swiglu_act (non-GATHER) vs unfused: ha planes %s\n", ng_ok ? "bitwise equal" : "DIFFER");
            fails += !ng_ok;
            ck(cudaFree(dbn), "fbn"); ck(cudaFree(du), "fngu"); ck(cudaFree(df), "fngf");
        }

        // full kTableMax (256 experts in one write_table + run): distinct sentinels, fused vs unfused bitwise equal
        const int E256 = mx::kTableMax;
        std::vector<int32_t> hb256(E256 + 1, 0);
        for (int j = 0; j < E256; ++j) hb256[j + 1] = hb256[j] + (j % 3);   // 0, 1, 2 rows per expert
        const int r256 = hb256[E256];
        std::vector<int32_t> hs256(r256);
        for (int i = 0; i < r256; ++i) hs256[i] = i % tokens;
        int32_t *db256, *ds256; float *dhf256, *ddm_u256, *ddm_f256; void *dha_u256, *dha_f256;
        ck(cudaMalloc(&db256, (E256 + 1) * 4), "b256");
        ck(cudaMemcpy(db256, hb256.data(), (E256 + 1) * 4, cudaMemcpyHostToDevice), "b256");
        ck(cudaMalloc(&ds256, r256 * 4), "s256");
        ck(cudaMemcpy(ds256, hs256.data(), r256 * 4, cudaMemcpyHostToDevice), "s256");
        ck(cudaMalloc(&dhf256, (size_t) r256 * F * 4), "hf256");
        ck(cudaMalloc(&ddm_u256, (size_t) r256 * H * 4), "dmu256");
        ck(cudaMalloc(&ddm_f256, (size_t) r256 * H * 4), "dmf256");
        ck(cudaMalloc(&dha_u256, mx::act_bytes(r256, F)), "hau256");
        ck(cudaMalloc(&dha_f256, mx::act_bytes(r256, F)), "haf256");
        ck(cudaMemset(dhf256, 0x7F, (size_t) r256 * F * 4), "hf256_0");
        ck(cudaMemset(ddm_u256, 0x7F, (size_t) r256 * H * 4), "dmu256_0");
        ck(cudaMemset(ddm_f256, 0x3C, (size_t) r256 * H * 4), "dmf256_0");
        ck(cudaMemset(dha_u256, 0x5A, mx::act_bytes(r256, F)), "hau256_0");
        ck(cudaMemset(dha_f256, 0xA5, mx::act_bytes(r256, F)), "haf256_0");
        mx::BlobTable t256; t256.n = E256;
        for (int j = 0; j < E256; ++j) t256.blob[j] = t.blob[j % n];
        products(t256, d, db256, r256, dxa, tokens, ds256, dhf256, dha_u256, r256, ddm_u256, false);
        products(t256, d, db256, r256, dxa, tokens, ds256, nullptr, dha_f256, r256, ddm_f256, true);
        ck(cudaDeviceSynchronize(), "kTableMax=256");
        std::vector<uint8_t> hau256(mx::act_bytes(r256, F)), haf256(mx::act_bytes(r256, F));
        std::vector<float> dmu256((size_t) r256 * H), dmf256((size_t) r256 * H);
        ck(cudaMemcpy(hau256.data(), dha_u256, hau256.size(), cudaMemcpyDeviceToHost), "hau256");
        ck(cudaMemcpy(haf256.data(), dha_f256, haf256.size(), cudaMemcpyDeviceToHost), "haf256");
        ck(cudaMemcpy(dmu256.data(), ddm_u256, dmu256.size() * 4, cudaMemcpyDeviceToHost), "dmu256");
        ck(cudaMemcpy(dmf256.data(), ddm_f256, dmf256.size() * 4, cudaMemcpyDeviceToHost), "dmf256");
        const MxCheck hau256_chk = check_valid_mxfp8(hau256.data(), r256, F, 0, r256);
        const MxCheck haf256_chk = check_valid_mxfp8(haf256.data(), r256, F, 0, r256);
        const FloatCheck dmu256_chk = check_finite_f32(dmu256.data(), dmu256.size());
        const FloatCheck dmf256_chk = check_finite_f32(dmf256.data(), dmf256.size());
        const bool ok256 = hau256_chk.nan_codes == 0 && hau256_chk.nan_scales == 0 && hau256_chk.nonzero &&
                           haf256_chk.nan_codes == 0 && haf256_chk.nan_scales == 0 && haf256_chk.nonzero &&
                           dmu256_chk.nonfinite == 0 && dmu256_chk.nonzero &&
                           dmf256_chk.nonfinite == 0 && dmf256_chk.nonzero &&
                           mxfp8_active_equal(hau256.data(), haf256.data(), r256, F, 0, r256) &&
                           std::memcmp(dmu256.data(), dmf256.data(), dmu256.size() * 4) == 0;
        std::printf("  kTableMax=%d single batch (%d rows): fused vs unfused %s\n", E256, r256,
                    ok256 ? "bitwise equal" : "DIFFER");
        fails += !ok256;
        ck(cudaFree(db256), "fb256"); ck(cudaFree(ds256), "fs256"); ck(cudaFree(dhf256), "fhf256");
        ck(cudaFree(ddm_u256), "fdmu256"); ck(cudaFree(ddm_f256), "fdmf256");
        ck(cudaFree(dha_u256), "fhau256"); ck(cudaFree(dha_f256), "fhaf256");
        ck(cudaFree(dha_f), "fhaf");
        ck(cudaFree(ddm_f), "fdmf");
    }
    ck(cudaFree(dw), "fdw"); ck(cudaFree(dx), "fdx"); ck(cudaFree(dhf), "fdhf"); ck(cudaFree(ddm), "fddm");
    ck(cudaFree(dxa), "fdxa"); ck(cudaFree(dha), "fdha"); ck(cudaFree(dbounds), "fdbounds");
    ck(cudaFree(dsrc), "fdsrc"); ck(cudaFree(d.blobs), "fdblobs"); ck(cudaFree(d.blk), "fdblk");
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
