// tests/kernels/moe_mxfp8_nvfp4_test.cpp - parity of the NVFP4 prompt path (W4A8 and native FP4 two-term) against
// double-precision CPU references at the real Mistral 5 Nano expert geometry (latent 768, n_ff_exp 4096), plus batch
// width / token position invariance. --cpu-only runs the CPU reference self-checks without touching a GPU.
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace mx = basalt::prefill::mxfp8;

namespace {
int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

double e4m3_d(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 7;
    if (e == 15 && m == 7) return 0.0;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + (double) m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}
// UE4M3 scale byte: bit 7 ignored, 0x7F as 0 (the whole scale, not the ggml half convention).
double ue4m3_d(uint8_t b) {
    const uint8_t v = b & 0x7Fu;
    if (v == 0x7Fu) return 0.0;
    const int e = v >> 3, m = v & 7;
    return e == 0 ? (double) m / 512.0 : std::ldexp(1.0 + (double) m / 8.0, e - 7);
}
double ue8m0_d(uint8_t u) { return u == 255 ? 0.0 : std::ldexp(1.0, (int) u - 127); }
double e2m1_d(unsigned c) {
    static const double v[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (c & 8u) ? -v[c & 7u] : v[c & 7u];
}
double relu2_d(double y, double cap) {
    const double c = std::max(cap * std::tanh(y / cap), 0.0);
    return c * c;
}

// NVFP4 row [cols]: 64-value blocks of 36 bytes: 4 UE4M3 scales then 32 code bytes; sub-block s (16 values) reads
// qs[8 s + j], low nibble value j, high nibble value j + 8.
std::vector<double> nvfp4_row_d(const uint8_t* row, int cols) {
    std::vector<double> out((size_t) cols);
    for (int b = 0; b < cols / 64; ++b) {
        const uint8_t* p = row + (size_t) b * 36;
        for (int s = 0; s < 4; ++s) {
            const double sc = ue4m3_d(p[s]);
            const uint8_t* q = p + 4 + 8 * s;
            for (int j = 0; j < 8; ++j) {
                out[(size_t) b * 64 + s * 16 + j] = e2m1_d(q[j] & 15u) * sc;
                out[(size_t) b * 64 + s * 16 + 8 + j] = e2m1_d(q[j] >> 4) * sc;
            }
        }
    }
    return out;
}

// MXFP8 activation plane row: codes [rows][cols], scales [rows][cols/32] after the aligned code region.
std::vector<double> mxfp8_row_d(const uint8_t* planes, int64_t rows, int cols, int64_t r) {
    const size_t soff = ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15;
    const uint8_t* codes = planes + (size_t) r * cols;
    const uint8_t* scales = planes + soff + (size_t) r * (cols / 32);
    std::vector<double> out((size_t) cols);
    for (int b = 0; b < cols / 32; ++b) {
        const double sc = ue8m0_d(scales[b]);
        for (int k = 0; k < 32; ++k) out[(size_t) b * 32 + k] = e4m3_d(codes[(size_t) b * 32 + k]) * sc;
    }
    return out;
}

// FP4 activation plane row (one or two terms): codes [rows][cols/2 or cols], scales [rows][cols/16 or cols/8].
std::vector<double> fp4_planes_row_d(const uint8_t* planes, int64_t rows, int cols, bool two, int64_t r) {
    const size_t code_row = (size_t) (two ? cols : cols / 2);
    const size_t scale_row = (size_t) (two ? cols / 8 : cols / 16);
    const size_t soff = ((size_t) rows * code_row + 15) & ~(size_t) 15;
    const uint8_t* codes = planes + (size_t) r * code_row;
    const uint8_t* scales = planes + soff + (size_t) r * scale_row;
    std::vector<double> out((size_t) cols, 0.0);
    const int nkt = cols / 128;
    for (int kt = 0; kt < nkt; ++kt) {
        for (int term = 0; term < (two ? 2 : 1); ++term) {
            const int ka = two ? 2 * kt + term : kt;
            for (int sub = 0; sub < 8; ++sub) {
                const double sc = ue4m3_d(scales[(size_t) ka * 8 + sub]);
                const uint8_t* q = codes + (size_t) ka * 64 + sub * 8;
                for (int j = 0; j < 8; ++j) {
                    out[(size_t) kt * 128 + sub * 16 + j] += e2m1_d(q[j] & 15u) * sc;
                    out[(size_t) kt * 128 + sub * 16 + 8 + j] += e2m1_d(q[j] >> 4) * sc;
                }
            }
        }
    }
    return out;
}

// Random NVFP4 [rows, cols] matrix with realistic UE4M3 scales (normal exponents 2..6) and all E2M1 codes.
void fill_nvfp4(uint8_t* dst, int rows, int cols, uint64_t seed) {
    uint64_t x = seed * 0x9E3779B97F4A7C15ull + 1;
    auto rnd = [&]() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return x;
    };
    for (int64_t i = 0; i < (int64_t) rows * (cols / 64); ++i) {
        uint8_t* p = dst + (size_t) i * 36;
        for (int s = 0; s < 4; ++s) p[s] = (uint8_t) (((2 + (rnd() % 5)) << 3) | (rnd() & 7));
        for (int k = 0; k < 32; ++k) p[4 + k] = (uint8_t) (rnd() >> 24);
    }
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

int cpu_selftest() {
    // Hand-built 64-value NVFP4 block: scale bytes 1.0 (0x38), 0.5 (0x30), 2.0 (0x40), 0.25 (0x28).
    uint8_t block[36] = {};
    const uint8_t sc[4] = {0x38, 0x30, 0x40, 0x28};
    for (int s = 0; s < 4; ++s) block[s] = sc[s];
    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < 8; ++j) {
            // low nibble value j (e.g. code 2 -> 1.0), high nibble value j + 8 (code 4 -> 2.0)
            block[4 + 8 * s + j] = (uint8_t) (((j & 1) ? 0x6u : 0x2u) | (((j & 1) ? 0x2u : 0x4u) << 4));
        }
    }
    const auto row = nvfp4_row_d(block, 64);
    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < 8; ++j) {
            const double low = (j & 1) ? 4.0 : 1.0;   // code 6 -> 4.0, code 2 -> 1.0
            const double high = (j & 1) ? 1.0 : 2.0;  // code 2 -> 1.0, code 4 -> 2.0
            CHECK(std::fabs(row[s * 16 + j] - low * ue4m3_d(sc[s])) < 1e-12);
            CHECK(std::fabs(row[s * 16 + 8 + j] - high * ue4m3_d(sc[s])) < 1e-12);
        }
    }
    CHECK(std::fabs(ue4m3_d(0x38) - 1.0) < 1e-12);
    CHECK(ue4m3_d(0x7F) == 0.0);
    CHECK(ue4m3_d(0x80) == 0.0);   // bit 7 ignored
    CHECK(ue8m0_d(127) == 1.0);
    CHECK(e2m1_d(7) == 6.0 && e2m1_d(15) == -6.0);

    // MXFP8 plane row: one 32-value code block with scale 1.0, E4M3 bytes 0x38 = 1.0.
    std::vector<uint8_t> mxp(32 + 16, 0);
    for (int k = 0; k < 32; ++k) mxp[k] = 0x38;
    mxp[32] = 127;
    const auto mr = mxfp8_row_d(mxp.data(), 1, 32, 0);
    CHECK(mr.size() == 32 && std::fabs(mr[0] - 1.0) < 1e-12 && std::fabs(mr[31] - 1.0) < 1e-12);

    // Two-term FP4 plane row: one 128-value k-tile (term 1 at code bytes 0..63, term 2 at 64..127; scales after
    // align16(1 * 128) = 128: term 1 scales at 128..135, term 2 at 136..143).
    std::vector<uint8_t> fp4(128 + 16, 0);
    const size_t soff = 128;
    fp4[0] = 0x22;          // ka = 0, sub-block 0, byte j = 0: low code 2 (1.0), high code 2 (1.0)
    fp4[64] = 0x22;         // ka = 1 (term 2), sub-block 0, byte j = 0
    fp4[soff + 0] = 0x38;   // term 1 scale sub-block 0 = 1.0
    fp4[soff + 8] = 0x30;   // term 2 scale sub-block 0 = 0.5
    // Values 0 and 8 each receive 1.0 from term 1 and 0.5 from term 2 = 1.5.
    const auto fr = fp4_planes_row_d(fp4.data(), 1, 128, true, 0);
    CHECK(std::fabs(fr[0] - 1.5) < 1e-12 && std::fabs(fr[8] - 1.5) < 1e-12);

    CHECK(std::fabs(relu2_d(2.0, 16.0) - std::pow(16.0 * std::tanh(2.0 / 16.0), 2.0)) < 1e-12);
    CHECK(relu2_d(-3.0, 16.0) == 0.0);
    return g_fail;
}

struct ModeResult {
    std::vector<float> up_h;   // dequantized H planes [pairs][F]
    std::vector<float> down;   // down output [pairs][H]
    std::vector<uint8_t> h_planes_raw;
    size_t h_row_bytes = 0;
    double up_max_abs = 0, up_max_rel = 0, up_rel_rms = 0;
    double dn_max_abs = 0, dn_max_rel = 0, dn_rel_rms = 0;
    bool pos_ok = false;
};

int run_mode(bool native, bool two, size_t stride, int NE,
             const std::vector<int32_t>& hb, const std::vector<int32_t>& hid, const int32_t* d_b, const int32_t* d_blk,
             const int32_t* d_ids, const unsigned long long* d_up, const unsigned long long* d_dn,
             const unsigned long long* d_up1, const unsigned long long* d_dn1, int single_expert,
             const int32_t* d_b1, const int32_t* d_blk1, const int32_t* d_ids1, const float* hx,
             const std::vector<uint8_t>& hblobs_host, ModeResult& out) {
    const int H = 768, F = 4096, tokens = 31;
    const int pairs = (int) hid.size();
    const float cap = 16.0f;
    const float g_h = cap * cap / (6.0f * 448.0f);
    const int up_bytes = F * (H / 64) * 36, dn_bytes = H * (F / 64) * 36;

    float* d_x = nullptr;
    ck(cudaMalloc(&d_x, (size_t) tokens * H * 4), "malloc x");
    ck(cudaMemcpy(d_x, hx, (size_t) tokens * H * 4, cudaMemcpyHostToDevice), "copy x");

    void* d_act = nullptr;
    void* d_h = nullptr;
    size_t act_bytes, h_bytes;
    float* d_gs = nullptr;
    const int h_rows = pairs;
    if (native) {
        act_bytes = mx::fp4_act_bytes(tokens, H, two);
        h_bytes = mx::fp4_act_bytes(h_rows, F, two);
        ck(cudaMalloc(&d_act, act_bytes), "malloc fp4 act");
        ck(cudaMalloc(&d_h, h_bytes), "malloc fp4 h");
        ck(cudaMalloc(&d_gs, (size_t) tokens * 4), "malloc gs");
        mx::quantize_tokens_fp4((const float*) d_x, tokens, H, H, d_act, d_gs, nullptr, two);
    } else {
        act_bytes = mx::act_bytes(tokens, H);
        h_bytes = mx::act_bytes(h_rows, F);
        ck(cudaMalloc(&d_act, act_bytes), "malloc mx act");
        ck(cudaMalloc(&d_h, h_bytes), "malloc mx h");
        mx::quantize_tokens((const float*) d_x, tokens, H, H, d_act, nullptr);
    }
    ck(cudaMemset(d_h, 0, h_bytes), "memset h");

    mx::Product up;
    up.blobs = d_up; up.w_rows = F; up.w_cols = H; up.n = NE;
    up.act = d_act; up.act_rows = tokens; up.bounds = d_b; up.blk_off = d_blk;
    up.blocks = mx::max_blocks_w4(pairs, NE); up.ids = d_ids;
    up.relu2_act = d_h; up.relu2_rows = pairs; up.relu2_cap = cap;
    up.w_nvfp4 = true; up.tail_idx = 0; up.tail_off = up_bytes + dn_bytes;
    if (native) {
        up.w_nvfp4_fp4 = true; up.fp4_two = two;
        up.act_gs = d_gs; up.relu2_fp4 = true; up.relu2_g = g_h;
    }
    mx::run(up, nullptr);

    float* d_out = nullptr;
    ck(cudaMalloc(&d_out, (size_t) pairs * H * 4), "malloc out");
    ck(cudaMemset(d_out, 0, (size_t) pairs * H * 4), "memset out");
    mx::Product dn;
    dn.blobs = d_dn; dn.w_rows = H; dn.w_cols = F; dn.n = NE;
    dn.act = d_h; dn.act_rows = pairs; dn.bounds = d_b; dn.blk_off = d_blk;
    dn.blocks = mx::max_blocks_w4(pairs, NE); dn.ids = nullptr;
    dn.dst = d_out; dn.ld_dst = H;
    dn.w_nvfp4 = true; dn.tail_idx = 2; dn.tail_off = dn_bytes;
    if (native) {
        dn.w_nvfp4_fp4 = true; dn.fp4_two = two; dn.act_g = g_h;
    }
    mx::run(dn, nullptr);
    ck(cudaDeviceSynchronize(), "sync full");

    // Copy planes and output to host.
    std::vector<uint8_t> hact(act_bytes), hh(h_bytes);
    std::vector<float> hgs(tokens, 1.0f), hout((size_t) pairs * H);
    ck(cudaMemcpy(hact.data(), d_act, act_bytes, cudaMemcpyDeviceToHost), "copy act");
    ck(cudaMemcpy(hh.data(), d_h, h_bytes, cudaMemcpyDeviceToHost), "copy h");
    if (native) ck(cudaMemcpy(hgs.data(), d_gs, tokens * 4, cudaMemcpyDeviceToHost), "copy gs");
    ck(cudaMemcpy(hout.data(), d_out, hout.size() * 4, cudaMemcpyDeviceToHost), "copy out");

    // Dequantize the produced H planes per row; for MXFP8 this is the H plane output, for FP4 multiply by g_h.
    const double g_h_d = g_h;
    std::vector<double> got_h((size_t) pairs * F);
    for (int p = 0; p < pairs; ++p) {
        std::vector<double> row;
        if (native) row = fp4_planes_row_d(hh.data(), pairs, F, two, p);
        else row = mxfp8_row_d(hh.data(), pairs, F, p);
        for (int c = 0; c < F; ++c) got_h[(size_t) p * F + c] = row[(size_t) c] * (native ? g_h_d : 1.0);
    }

    // Activation rows for CPU reference (already quantized planes, dequantized to double).
    std::vector<std::vector<double>> xrow(tokens);
    for (int t = 0; t < tokens; ++t) {
        if (native) {
            xrow[t] = fp4_planes_row_d(hact.data(), tokens, H, two, t);
            for (double& v : xrow[t]) v *= (double) hgs[t];
        } else {
            xrow[t] = mxfp8_row_d(hact.data(), tokens, H, t);
        }
    }

    // CPU double references per expert: up H then down output over the dequantized kernel H rows.
    double up_max_abs = 0, up_max_rel = 0, up_sq = 0, up_ref_sq = 0;
    double dn_max_abs = 0, dn_max_rel = 0, dn_sq = 0, dn_ref_sq = 0;
    int nonfinite = 0;
    out.up_h.assign((size_t) pairs * F, 0.0f);
    out.down.assign((size_t) pairs * H, 0.0f);
    for (int j = 0; j < NE; ++j) {
        if (hb[j + 1] <= hb[j]) continue;
        std::vector<double> wup((size_t) F * H), wdn((size_t) H * F);
        const uint8_t* bj = hblobs_host.data() + (size_t) j * stride;
        for (int r = 0; r < F; ++r) {
            const auto row = nvfp4_row_d(bj + (size_t) r * (H / 64) * 36, H);
            std::memcpy(wup.data() + (size_t) r * H, row.data(), (size_t) H * sizeof(double));
        }
        for (int r = 0; r < H; ++r) {
            const auto row = nvfp4_row_d(bj + up_bytes + (size_t) r * (F / 64) * 36, F);
            std::memcpy(wdn.data() + (size_t) r * F, row.data(), (size_t) F * sizeof(double));
        }
        const float* tail = reinterpret_cast<const float*>(bj + up_bytes + dn_bytes);
        const double t0 = tail[0], t2 = tail[2];
        for (int p = hb[j]; p < hb[j + 1]; ++p) {
            const int tok = hid[p];
            const auto& xv = xrow[tok];
            for (int r = 0; r < F; ++r) {
                double s = 0.0;
                const double* wr = wup.data() + (size_t) r * H;
                for (int k = 0; k < H; ++k) s += xv[k] * wr[k];
                const double ref = relu2_d(s * t0, cap);
                const double got = got_h[(size_t) p * F + r];
                out.up_h[(size_t) p * F + r] = (float) got;
                if (!std::isfinite(got) || !std::isfinite(ref)) {
                    ++nonfinite;
                    continue;
                }
                const double e = std::abs(got - ref);
                up_max_abs = std::max(up_max_abs, e);
                up_max_rel = std::max(up_max_rel, e / std::max(1.0, std::abs(ref)));
                up_sq += e * e;
                up_ref_sq += ref * ref;
            }
            for (int o = 0; o < H; ++o) {
                double s = 0.0;
                const double* wr = wdn.data() + (size_t) o * F;
                for (int k = 0; k < F; ++k) s += got_h[(size_t) p * F + k] * wr[k];
                const double ref = s * t2;
                const double got = hout[(size_t) p * H + o];
                out.down[(size_t) p * H + o] = (float) got;
                if (!std::isfinite(got) || !std::isfinite(ref)) {
                    ++nonfinite;
                    continue;
                }
                const double e = std::abs(got - ref);
                dn_max_abs = std::max(dn_max_abs, e);
                dn_max_rel = std::max(dn_max_rel, e / std::max(1.0, std::abs(ref)));
                dn_sq += e * e;
                dn_ref_sq += ref * ref;
            }
        }
    }
    out.up_max_abs = up_max_abs;
    out.up_max_rel = up_max_rel;
    out.up_rel_rms = std::sqrt(up_sq / std::max(1e-30, up_ref_sq));
    out.dn_max_abs = dn_max_abs;
    out.dn_max_rel = dn_max_rel;
    out.dn_rel_rms = std::sqrt(dn_sq / std::max(1e-30, dn_ref_sq));
    out.h_planes_raw = hh;
    out.h_row_bytes = native ? (size_t) (two ? F : F / 2) : (size_t) F;
    const size_t h_code_row = out.h_row_bytes;
    const size_t h_scale_off = native
        ? (((size_t) pairs * h_code_row + 15) & ~(size_t) 15)
        : (((size_t) pairs * F + 15) & ~(size_t) 15);
    const size_t h_scale_row = native ? (size_t) (two ? F / 8 : F / 16) : (size_t) (F / 32);

    // Position invariance inside the full run: expert 2 (single_expert) has the same token at pair offsets 0 and 96.
    const int p0 = hb[single_expert], p1 = p0 + 96;
    out.pos_ok = p1 < hb[single_expert + 1] && hid[p0] == hid[p1];
    if (out.pos_ok) {
        const uint8_t* c0 = hh.data() + (size_t) p0 * h_code_row;
        const uint8_t* c1 = hh.data() + (size_t) p1 * h_code_row;
        out.pos_ok = std::memcmp(c0, c1, h_code_row) == 0 &&
                     std::memcmp(hh.data() + h_scale_off + (size_t) p0 * h_scale_row,
                                 hh.data() + h_scale_off + (size_t) p1 * h_scale_row, h_scale_row) == 0 &&
                     std::memcmp(&hout[(size_t) p0 * H], &hout[(size_t) p1 * H], (size_t) H * 4) == 0;
    }

    // Batch-width invariance: run the same single pair (expert 2, its first token) alone (n = 1, bounds {0,1}).
    {
        ck(cudaFree(d_h), "free h");
        d_h = nullptr;
        h_bytes = native ? mx::fp4_act_bytes(1, F, two) : mx::act_bytes(1, F);
        ck(cudaMalloc(&d_h, h_bytes), "malloc h1");
        ck(cudaMemset(d_h, 0, h_bytes), "memset h1");
        float* d_out1 = nullptr;
        ck(cudaMalloc(&d_out1, (size_t) H * 4), "malloc out1");
        ck(cudaMemset(d_out1, 0, (size_t) H * 4), "memset out1");
        mx::Product up1;
        up1.blobs = d_up1; up1.w_rows = F; up1.w_cols = H; up1.n = 1;
        up1.act = d_act; up1.act_rows = tokens; up1.bounds = d_b1; up1.blk_off = d_blk1;
        up1.blocks = mx::max_blocks_w4(1, 1); up1.ids = d_ids1;
        up1.relu2_act = d_h; up1.relu2_rows = 1; up1.relu2_cap = cap;
        up1.w_nvfp4 = true; up1.tail_idx = 0; up1.tail_off = up_bytes + dn_bytes;
        if (native) {
            up1.w_nvfp4_fp4 = true; up1.fp4_two = two;
            up1.act_gs = d_gs; up1.relu2_fp4 = true; up1.relu2_g = g_h;
        }
        mx::run(up1, nullptr);
        mx::Product dn1;
        dn1.blobs = d_dn1; dn1.w_rows = H; dn1.w_cols = F; dn1.n = 1;
        dn1.act = d_h; dn1.act_rows = 1; dn1.bounds = d_b1; dn1.blk_off = d_blk1;
        dn1.blocks = mx::max_blocks_w4(1, 1); dn1.ids = nullptr;
        dn1.dst = d_out1; dn1.ld_dst = H;
        dn1.w_nvfp4 = true; dn1.tail_idx = 2; dn1.tail_off = dn_bytes;
        if (native) {
            dn1.w_nvfp4_fp4 = true; dn1.fp4_two = two; dn1.act_g = g_h;
        }
        mx::run(dn1, nullptr);
        ck(cudaDeviceSynchronize(), "sync single");
        std::vector<uint8_t> hh1(h_bytes);
        std::vector<float> out1(H);
        ck(cudaMemcpy(hh1.data(), d_h, h_bytes, cudaMemcpyDeviceToHost), "copy h1");
        ck(cudaMemcpy(out1.data(), d_out1, H * 4, cudaMemcpyDeviceToHost), "copy out1");
        const uint8_t* c0 = hh.data() + (size_t) p0 * h_code_row;
        const size_t h1_scale_off = native
            ? (((size_t) h_code_row + 15) & ~(size_t) 15)
            : (((size_t) F + 15) & ~(size_t) 15);
        const bool plane_same = std::memcmp(hh1.data(), c0, h_code_row) == 0 &&
                                std::memcmp(hh1.data() + h1_scale_off,
                                            hh.data() + h_scale_off + (size_t) p0 * h_scale_row, h_scale_row) == 0;
        const bool out_same = std::memcmp(out1.data(), &hout[(size_t) p0 * H], (size_t) H * 4) == 0;
        out.pos_ok = out.pos_ok && plane_same && out_same;
        ck(cudaFree(d_h), "free h1");
        ck(cudaFree(d_out1), "free out1");
    }

    if (nonfinite) {
        std::printf("FAIL %s: %d non-finite values\n", native ? "native" : "W4A8", nonfinite);
        ++g_fail;
    }
    ck(cudaFree(d_x), "free x");
    ck(cudaFree(d_act), "free act");
    ck(cudaFree(d_gs), "free gs");
    ck(cudaFree(d_out), "free out");
    return g_fail;
}
}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--cpu-only")) {
            const int r = cpu_selftest();
            if (r == 0) std::printf("moe_mxfp8_nvfp4_test --cpu-only: PASS\n");
            return r ? 1 : 0;
        }

    if (cpu_selftest() != 0) {
        std::printf("moe_mxfp8_nvfp4_test: CPU reference self-test failed\n");
        return 1;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("moe_mxfp8_nvfp4_test: no GPU (skipped)\n");
        cudaGetLastError();
        return 77;
    }
    int cc = 0;
    if (cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || cc < 10) {
        std::printf("moe_mxfp8_nvfp4_test: no Blackwell GPU (skipped)\n");
        cudaGetLastError();
        return 77;
    }
    ck(cudaSetDevice(0), "set device");

    // Real Nano geometry: latent H = 768, expert FF F = 4096. Experts exercise 0 rows, a partial 96-token block,
    // two blocks with a repeated token across the 96 boundary, and a short tail.
    const int H = 768, F = 4096, NE = 4, tokens = 31;
    const int counts[NE] = {0, 17, 97, 3};
    std::vector<int32_t> hb(NE + 1, 0), hid;
    for (int j = 0; j < NE; ++j) hb[j + 1] = hb[j] + counts[j];
    const int pairs = hb[NE];
    hid.resize(pairs);
    uint64_t rngx = 0x123456789abcdef0ull;
    auto rndu = [&]() {
        rngx ^= rngx << 13;
        rngx ^= rngx >> 7;
        rngx ^= rngx << 17;
        return rngx;
    };
    for (int p = 0; p < pairs; ++p) hid[p] = (int32_t) (rndu() % tokens);
    const int single_expert = 2, p0 = hb[single_expert];
    const int single_token = 5;
    hid[p0] = single_token;
    hid[p0 + 96] = single_token;   // same token at block 0 row 0 and block 1 row 0

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> hx((size_t) tokens * H);
    for (float& v : hx) v = nd(rng);

    const int up_bytes = F * (H / 64) * 36, dn_bytes = H * (F / 64) * 36;
    const size_t blob_bytes = (size_t) up_bytes + dn_bytes + 16;
    const size_t stride = (blob_bytes + 15) & ~(size_t) 15;
    std::vector<uint8_t> hblobs((size_t) NE * stride, 0);
    for (int j = 0; j < NE; ++j) {
        uint8_t* bj = hblobs.data() + (size_t) j * stride;
        fill_nvfp4(bj, F, H, 100 + j);
        fill_nvfp4(bj + up_bytes, H, F, 200 + j);
        float tail[4] = {0.5f + 0.25f * j, 0.5f + 0.25f * j, 0.25f + 0.1f * j, 0.0f};
        std::memcpy(bj + up_bytes + dn_bytes, tail, 16);
    }

    uint8_t* d_blobs = nullptr;
    ck(cudaMalloc(&d_blobs, hblobs.size()), "malloc blobs");
    ck(cudaMemcpy(d_blobs, hblobs.data(), hblobs.size(), cudaMemcpyHostToDevice), "copy blobs");
    std::vector<unsigned long long> hup(NE), hdn(NE);
    for (int j = 0; j < NE; ++j) {
        hup[j] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) j * stride);
        hdn[j] = hup[j] + up_bytes;
    }
    unsigned long long *d_up = nullptr, *d_dn = nullptr, *d_up1 = nullptr, *d_dn1 = nullptr;
    ck(cudaMalloc(&d_up, NE * 8), "malloc up");
    ck(cudaMalloc(&d_dn, NE * 8), "malloc dn");
    ck(cudaMemcpy(d_up, hup.data(), NE * 8, cudaMemcpyHostToDevice), "copy up");
    ck(cudaMemcpy(d_dn, hdn.data(), NE * 8, cudaMemcpyHostToDevice), "copy dn");
    ck(cudaMalloc(&d_up1, 8), "malloc up1");
    ck(cudaMalloc(&d_dn1, 8), "malloc dn1");
    ck(cudaMemcpy(d_up1, &hup[single_expert], 8, cudaMemcpyHostToDevice), "copy up1");
    ck(cudaMemcpy(d_dn1, &hdn[single_expert], 8, cudaMemcpyHostToDevice), "copy dn1");

    int32_t* d_b = nullptr;
    int32_t* d_blk = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_b1 = nullptr;
    int32_t* d_blk1 = nullptr;
    int32_t* d_ids1 = nullptr;
    ck(cudaMalloc(&d_b, (NE + 1) * 4), "malloc b");
    ck(cudaMalloc(&d_blk, (NE + 1) * 4), "malloc blk");
    ck(cudaMalloc(&d_ids, pairs * 4), "malloc ids");
    ck(cudaMemcpy(d_b, hb.data(), (NE + 1) * 4, cudaMemcpyHostToDevice), "copy b");
    ck(cudaMemcpy(d_ids, hid.data(), pairs * 4, cudaMemcpyHostToDevice), "copy ids");
    mx::plan_blocks_w4(d_b, NE, d_blk, nullptr);
    const int32_t hb1[2] = {0, 1};
    ck(cudaMalloc(&d_b1, 8), "malloc b1");
    ck(cudaMalloc(&d_blk1, 8), "malloc blk1");
    ck(cudaMalloc(&d_ids1, 4), "malloc ids1");
    ck(cudaMemcpy(d_b1, hb1, 8, cudaMemcpyHostToDevice), "copy b1");
    ck(cudaMemcpy(d_ids1, &single_token, 4, cudaMemcpyHostToDevice), "copy ids1");
    mx::plan_blocks_w4(d_b1, 1, d_blk1, nullptr);

    ModeResult w4a8, native;
    if (run_mode(false, false, stride, NE, hb, hid, d_b, d_blk, d_ids,
                 d_up, d_dn, d_up1, d_dn1, single_expert, d_b1, d_blk1, d_ids1, hx.data(), hblobs, w4a8) ||
        run_mode(true, true, stride, NE, hb, hid, d_b, d_blk, d_ids,
                 d_up, d_dn, d_up1, d_dn1, single_expert, d_b1, d_blk1, d_ids1, hx.data(), hblobs, native)) {
        return 1;
    }

    std::printf("W4A8 NVFP4 prompt parity (H=768, F=4096, pairs=%d): up H max_abs=%.3e max_rel=%.3e rms=%.3e; "
                "down max_abs=%.3e max_rel=%.3e rms=%.3e; position/batch=%s\n",
                pairs, w4a8.up_max_abs, w4a8.up_max_rel, w4a8.up_rel_rms, w4a8.dn_max_abs, w4a8.dn_max_rel,
                w4a8.dn_rel_rms, w4a8.pos_ok ? "same bits" : "DIFFERS");
    std::printf("native FP4 two-term prompt parity: up H max_abs=%.3e max_rel=%.3e rms=%.3e; "
                "down max_abs=%.3e max_rel=%.3e rms=%.3e; position/batch=%s\n",
                native.up_max_abs, native.up_max_rel, native.up_rel_rms, native.dn_max_abs, native.dn_max_rel,
                native.dn_rel_rms, native.pos_ok ? "same bits" : "DIFFERS");

    // The up epilogue quantizes H to MXFP8 (E4M3 codes, 3 mantissa bits, so up to ~6% relative per value before
    // the block scale), while the down product is compared against the reference built from the kernel's own written
    // H planes and must match the FP32 accumulation order tightly. The old buggy W4A8 path had ~100% relative RMS
    // error in both products.
    CHECK(w4a8.up_max_rel <= 0.08 && w4a8.up_rel_rms <= 0.03 && w4a8.dn_max_rel <= 5e-3 && w4a8.dn_rel_rms <= 1e-5);
    CHECK(native.up_max_abs <= 12.0 && native.up_rel_rms <= 0.01 && native.dn_max_rel <= 5e-3 &&
          native.dn_rel_rms <= 1e-5);
    CHECK(w4a8.pos_ok && native.pos_ok);
    if (g_fail) {
        std::printf("moe_mxfp8_nvfp4_test: FAIL\n");
        return 1;
    }
    std::printf("moe_mxfp8_nvfp4_test: PASS\n");
    return 0;
}
