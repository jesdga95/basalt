// tests/kernels/exl3_mxfp8_parity.cpp - the shared PAIR1 -> MXFP8 dequantizer (exl3_dequant_pair1_mxfp8_multi) and
// the MXFP8 expert pipeline at the Qwen4-35B-A3B shape (hidden 2048, expert width 512).
//
//   - byte-size helpers against hand-calculated literals;
//   - every PAIR1 type individually (25 W16 types n = 16..64 and 11 W18 types n = 44..64);
//   - a mixed-rate, mixed-window batch of 16 experts in one launch (W16 sub-24, W16 standard and W18, including
//     different gate/up and down windows on the same expert): gate/up stacked as [gate; up] and down, compared byte
//     for byte against FP64 CPU weights quantized by the CPU block_mxfp8 rounding (UE8M0 scale + E4M3 codes);
//   - end-to-end dequantizer -> mxfp8::run(gate/up + SwiGLU) -> mxfp8::quantize_range -> mxfp8::run(down) with mixed
//     W16/W18 experts against an FP64 CPU reference.
// Exit 77 without a GPU.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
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

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {

int w18_type(int n) { return cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2; }

#define CK(x)                                                                                      \
    do {                                                                                           \
        const cudaError_t err_ = (x);                                                              \
        if (err_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "%s: CUDA error (%s): %s\n", #x, __FILE__, cudaGetErrorString(err_)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

void put_f16(uint8_t* p, float v) {
    const uint16_t b = k::f16_from_f32(v);
    std::memcpy(p, &b, 2);
}
double get_f16(const uint8_t* p, int i) {
    uint16_t b;
    std::memcpy(&b, p + 2 * i, 2);
    return (double) k::f32_from_f16(b);
}

void hadamard_d(double* v, int n) {
    for (int b0 = 0; b0 < n; b0 += 128) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const double a = v[b0 + j], c = v[b0 + j + len];
                    v[b0 + j] = a + c;
                    v[b0 + j + len] = a - c;
                }
        for (int i = 0; i < 128; ++i) v[b0 + i] /= std::sqrt(128.0);
    }
}

// W = diag(suh) H inner H diag(svh) in double, w[r * n_in + k] (row r = output).
std::vector<double> weight_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in,
                             int n_out) {
    std::vector<double> w(inner.begin(), inner.end()), col((size_t) n_out);
    for (int r = 0; r < n_out; ++r) {
        hadamard_d(w.data() + (size_t) r * n_in, n_in);
        for (int i = 0; i < n_in; ++i) w[(size_t) r * n_in + i] *= get_f16(suh, i);
    }
    for (int i = 0; i < n_in; ++i) {
        for (int r = 0; r < n_out; ++r) col[(size_t) r] = w[(size_t) r * n_in + i];
        hadamard_d(col.data(), n_out);
        for (int r = 0; r < n_out; ++r) w[(size_t) r * n_in + i] = col[(size_t) r] * get_f16(svh, r);
    }
    return w;
}

void fill_blob(const k::NativeExpertLayout& lay, int n_embd, int n_ff, uint8_t* dst, std::mt19937& rng) {
    const size_t vec_b = cpu::exl3_vec_bytes(n_embd, n_ff);
    const size_t tr = lay.bytes - vec_b;
    for (size_t i = 0; i < tr; ++i) dst[i] = (uint8_t) rng();
    uint8_t* vp = dst + tr;
    const int vn[6] = {n_embd, n_ff, n_embd, n_ff, n_ff, n_embd};
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < vn[m]; ++i, vp += 2)
            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

double e4m3(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    const double v = e == 0 ? std::ldexp((double) m, -9) : std::ldexp(1.0 + m * 0.125, e - 7);
    return (b & 0x80) ? -v : v;
}

// The CPU's MXFP8 rounding of one 32-value block: (scale byte, codes).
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

int check_sizes() {
    int failures = 0;
    auto check = [&](const char* name, size_t got, size_t want) {
        if (got != want) {
            std::printf("  %s: %zu != %zu\n", name, got, want);
            ++failures;
        }
    };
    check("down_off(2048,512)", k::exl3_mxfp8_down_off(2048, 512), 2162688u);
    check("expert_bytes(2048,512)", k::exl3_mxfp8_expert_bytes(2048, 512), 3244032u);
    check("down_off(256,128)", k::exl3_mxfp8_down_off(256, 128), 67584u);
    check("expert_bytes(256,128)", k::exl3_mxfp8_expert_bytes(256, 128), 101376u);
    check("down_off(128,128)", k::exl3_mxfp8_down_off(128, 128), 33792u);
    check("expert_bytes(128,128)", k::exl3_mxfp8_expert_bytes(128, 128), 50688u);
    std::printf("byte-size helpers: %s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}

// Compares one matrix's block_mxfp8 bytes against FP64 weights quantized by quant_block.
// The GPU FWHT accumulates in FP32 while the reference uses FP64, so an occasional value sitting within ~1e-5 of an
// E4M3 midpoint can round to the adjacent E4M3 code; check that scales match exactly and any differing code is a 1-ULP
// adjacent E4M3 code on a near-midpoint tie (at most 1 per 10,000 elements).
int compare_matrix(const uint8_t* dst, const std::vector<double>& w, int n_in, int n_out, size_t off,
                   const char* name, int expert) {
    const int nkb = n_in / 128;
    int bad_codes = 0, bad_scales = 0, near_ties = 0;
    for (int r = 0; r < n_out; ++r) {
        for (int kb = 0; kb < nkb; ++kb) {
            const uint8_t* blk = dst + off + ((size_t) r * (size_t) nkb + (size_t) kb) * 132u;
            for (int sb = 0; sb < 4; ++sb) {
                float vals[32];
                for (int j = 0; j < 32; ++j)
                    vals[j] = (float) w[(size_t) r * (size_t) n_in + (size_t) kb * 128 + (size_t) sb * 32 + (size_t) j];
                uint8_t sb_ref;
                uint8_t q_ref[32];
                quant_block(vals, sb_ref, q_ref);
                if (blk[sb] != sb_ref) ++bad_scales;
                for (int j = 0; j < 32; ++j) {
                    const uint8_t got = blk[4 + sb * 32 + j];
                    const uint8_t ref = q_ref[j];
                    if (got != ref) {
                        const bool same_sign = ((got ^ ref) & 0x80u) == 0;
                        const int mag_diff = std::abs((int) (got & 0x7Fu) - (int) (ref & 0x7Fu));
                        if (same_sign && mag_diff == 1) ++near_ties;
                        else ++bad_codes;
                    }
                }
            }
        }
    }
    const int max_ties = std::max(4, (n_in * n_out) / 10000);
    const bool fail = bad_codes > 0 || bad_scales > 0 || near_ties > max_ties;
    if (fail) {
        std::printf("  expert %d %s: %d bad codes, %d scales, %d 1-ULP ties (limit %d)\n", expert, name, bad_codes,
                    bad_scales, near_ties, max_ties);
    }
    return fail ? 1 : 0;
}

int check_experts(cudaStream_t s, const char* label, int H, int FF, const int* gu_types, const int* d_types, int n) {
    std::mt19937 rng(12345 + (unsigned) n * 97u);
    std::vector<k::NativeExpertLayout> lays((size_t) n);
    std::vector<std::vector<uint8_t>> h_blobs((size_t) n);
    std::vector<uint8_t*> d_blobs((size_t) n, nullptr), d_dst((size_t) n, nullptr);
    const size_t expert_bytes = k::exl3_mxfp8_expert_bytes(H, FF);
    for (int i = 0; i < n; ++i) {
        lays[(size_t) i] = k::exl3_expert_layout(gu_types[i], d_types[i], H, FF);
        h_blobs[(size_t) i].resize(lays[(size_t) i].bytes);
        fill_blob(lays[(size_t) i], H, FF, h_blobs[(size_t) i].data(), rng);
        CK(cudaMalloc(&d_blobs[(size_t) i], lays[(size_t) i].bytes));
        CK(cudaMemcpy(d_blobs[(size_t) i], h_blobs[(size_t) i].data(), lays[(size_t) i].bytes, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&d_dst[(size_t) i], expert_bytes));
        CK(cudaMemset(d_dst[(size_t) i], 0, expert_bytes));
    }
    k::exl3_dequant_pair1_mxfp8_multi(H, FF, gu_types, d_types, (const void* const*) d_blobs.data(), d_dst.data(), n, s);
    CK(cudaStreamSynchronize(s));

    int failures = 0;
    const size_t vec_bytes = cpu::exl3_vec_bytes(H, FF);
    for (int i = 0; i < n; ++i) {
        std::vector<uint8_t> h_dst(expert_bytes);
        CK(cudaMemcpy(h_dst.data(), d_dst[(size_t) i], expert_bytes, cudaMemcpyDeviceToHost));
        const auto& lay = lays[(size_t) i];
        const uint8_t* blob = h_blobs[(size_t) i].data();
        const uint8_t* vec = blob + lay.bytes - vec_bytes;
        std::vector<float> inner_g((size_t) H * FF), inner_u((size_t) H * FF), inner_d((size_t) FF * H);
        cpu::stq_dequant_inner(gu_types[i], blob, H, FF, inner_g.data());
        cpu::stq_dequant_inner(gu_types[i], blob + lay.up_off, H, FF, inner_u.data());
        cpu::stq_dequant_inner(d_types[i], blob + lay.down_off, FF, H, inner_d.data());
        const std::vector<double> wg = weight_d(inner_g, vec, vec + 2 * H, H, FF);
        const std::vector<double> wu = weight_d(inner_u, vec + 2 * (H + FF), vec + 2 * (2 * H + FF), H, FF);
        const std::vector<double> wd = weight_d(inner_d, vec + 4 * (H + FF), vec + 4 * (H + FF) + 2 * FF, FF, H);
        failures += compare_matrix(h_dst.data(), wg, H, FF, 0, "gate", i);
        failures += compare_matrix(h_dst.data(), wu, H, FF, (size_t) FF * (size_t) (H / 128) * 132u, "up", i);
        failures += compare_matrix(h_dst.data(), wd, FF, H, k::exl3_mxfp8_down_off(H, FF), "down", i);
    }
    if (failures) std::printf("  %s: FAIL (%d)\n", label, failures);
    for (int i = 0; i < n; ++i) {
        cudaFree(d_blobs[(size_t) i]);
        cudaFree(d_dst[(size_t) i]);
    }
    return failures;
}

int check_all_types(cudaStream_t s) {
    constexpr int H = 256, FF = 128;
    std::vector<int> types;
    for (int n = 16; n <= 22; n += 2) types.push_back(cpu::stq_pair_type_from_n(n));   // W16 sub-24
    for (int n = 24; n <= 64; n += 2) types.push_back(cpu::stq_pair_type_from_n(n));   // W16 standard
    for (int n = 44; n <= 64; n += 2) types.push_back(w18_type(n));                    // W18
    int failures = 0;
    for (int type : types) {
        const int gu_types[1] = {type}, d_types[1] = {type};
        failures += check_experts(s, "single type", H, FF, gu_types, d_types, 1);
    }
    std::printf("all %zu PAIR1 types (W16 n=16..64 + W18 n=44..64): %s\n", types.size(),
                failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}

int check_mixed_batch(cudaStream_t s) {
    constexpr int H = 256, FF = 128;
    constexpr int n = 16;
    const int gu_types[n] = {
        cpu::stq_pair_type_from_n(16), cpu::stq_pair_type_from_n(18), cpu::stq_pair_type_from_n(20),
        cpu::stq_pair_type_from_n(22), cpu::stq_pair_type_from_n(24), cpu::stq_pair_type_from_n(32),
        cpu::stq_pair_type_from_n(40), cpu::stq_pair_type_from_n(48), cpu::stq_pair_type_from_n(56),
        cpu::stq_pair_type_from_n(64), w18_type(44), w18_type(46), w18_type(48), w18_type(52),
        w18_type(56), w18_type(64),
    };
    const int d_types[n] = {
        cpu::stq_pair_type_from_n(16), cpu::stq_pair_type_from_n(18), cpu::stq_pair_type_from_n(20),
        cpu::stq_pair_type_from_n(22), cpu::stq_pair_type_from_n(26), cpu::stq_pair_type_from_n(34),
        cpu::stq_pair_type_from_n(42), cpu::stq_pair_type_from_n(50), cpu::stq_pair_type_from_n(58),
        w18_type(46), cpu::stq_pair_type_from_n(24), w18_type(48), cpu::stq_pair_type_from_n(32),
        w18_type(54), w18_type(58), w18_type(60),
    };
    const int failures = check_experts(s, "mixed batch", H, FF, gu_types, d_types, n);
    std::printf("mixed-rate/mixed-window PAIR1 -> MXFP8 batch (%d experts, gate/up stacked + down): %s\n", n,
                failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}

int check_end_to_end(cudaStream_t s) {
    constexpr int H = 2048, FF = 512, tokens = 4, n = 2;
    const int gu_types[n] = {cpu::stq_pair_type_from_n(32), w18_type(44)};
    const int d_types[n] = {w18_type(48), cpu::stq_pair_type_from_n(24)};
    const size_t expert_bytes = k::exl3_mxfp8_expert_bytes(H, FF);
    std::mt19937 rng(67890);
    std::vector<k::NativeExpertLayout> lays((size_t) n);
    std::vector<std::vector<uint8_t>> h_blobs((size_t) n);
    std::vector<uint8_t*> d_blobs((size_t) n, nullptr);
    for (int i = 0; i < n; ++i) {
        lays[(size_t) i] = k::exl3_expert_layout(gu_types[i], d_types[i], H, FF);
        h_blobs[(size_t) i].resize(lays[(size_t) i].bytes);
        fill_blob(lays[(size_t) i], H, FF, h_blobs[(size_t) i].data(), rng);
        CK(cudaMalloc(&d_blobs[(size_t) i], lays[(size_t) i].bytes));
        CK(cudaMemcpy(d_blobs[(size_t) i], h_blobs[(size_t) i].data(), lays[(size_t) i].bytes, cudaMemcpyHostToDevice));
    }
    uint8_t* d_w = nullptr;
    CK(cudaMalloc(&d_w, (size_t) n * expert_bytes));
    CK(cudaMemset(d_w, 0, (size_t) n * expert_bytes));
    uint8_t* dsts[n];
    for (int i = 0; i < n; ++i) dsts[i] = d_w + (size_t) i * expert_bytes;
    k::exl3_dequant_pair1_mxfp8_multi(H, FF, gu_types, d_types, (const void* const*) d_blobs.data(), dsts, n, s);
    CK(cudaStreamSynchronize(s));

    std::vector<float> hx((size_t) tokens * H);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : hx) v = nd(rng);
    float* d_x = nullptr;
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    void* d_xa = nullptr;
    CK(cudaMalloc(&d_xa, mx::act_bytes(tokens, H)));
    mx::quantize_tokens(d_x, tokens, H, H, d_xa, s);

    int32_t* d_bounds = nullptr;
    int32_t* d_blk = nullptr;
    CK(cudaMalloc(&d_bounds, (n + 1) * 4));
    CK(cudaMalloc(&d_blk, (n + 1) * 4));
    const int32_t h_bounds[n + 1] = {0, tokens / 2, tokens};
    CK(cudaMemcpy(d_bounds, h_bounds, (size_t) (n + 1) * 4, cudaMemcpyHostToDevice));
    mx::plan_blocks(d_bounds, n, d_blk, s);
    const int64_t blocks = mx::max_blocks(tokens, n);

    float* d_hf = nullptr;
    CK(cudaMalloc(&d_hf, (size_t) tokens * FF * 4));
    mx::Product gu;
    gu.base = d_w;
    gu.stride = expert_bytes;
    gu.w_off = 0;
    gu.w_rows = 2 * FF;
    gu.w_cols = H;
    gu.n = n;
    gu.act = d_xa;
    gu.act_rows = tokens;
    gu.bounds = d_bounds;
    gu.blk_off = d_blk;
    gu.blocks = blocks;
    gu.dst = d_hf;
    gu.ld_dst = FF;
    gu.swiglu = true;
    mx::run(gu, s);

    void* d_ha = nullptr;
    CK(cudaMalloc(&d_ha, mx::act_bytes(tokens, FF)));
    mx::quantize_range(d_hf, FF, FF, d_ha, tokens, d_bounds, d_bounds + n, tokens, s);

    float* d_dm = nullptr;
    CK(cudaMalloc(&d_dm, (size_t) tokens * H * 4));
    mx::Product dn;
    dn.base = d_w;
    dn.stride = expert_bytes;
    dn.w_off = k::exl3_mxfp8_down_off(H, FF);
    dn.w_rows = H;
    dn.w_cols = FF;
    dn.n = n;
    dn.act = d_ha;
    dn.act_rows = tokens;
    dn.bounds = d_bounds;
    dn.blk_off = d_blk;
    dn.blocks = blocks;
    dn.dst = d_dm;
    dn.ld_dst = H;
    mx::run(dn, s);
    CK(cudaStreamSynchronize(s));

    std::vector<float> h_dm((size_t) tokens * H);
    CK(cudaMemcpy(h_dm.data(), d_dm, h_dm.size() * 4, cudaMemcpyDeviceToHost));

    const size_t vec_bytes = cpu::exl3_vec_bytes(H, FF);
    std::vector<std::vector<double>> wg((size_t) n), wu((size_t) n), wd((size_t) n);
    for (int e = 0; e < n; ++e) {
        const auto& lay = lays[(size_t) e];
        const uint8_t* blob = h_blobs[(size_t) e].data();
        const uint8_t* vec = blob + lay.bytes - vec_bytes;
        std::vector<float> inner_g((size_t) H * FF), inner_u((size_t) H * FF), inner_d((size_t) FF * H);
        cpu::stq_dequant_inner(gu_types[e], blob, H, FF, inner_g.data());
        cpu::stq_dequant_inner(gu_types[e], blob + lay.up_off, H, FF, inner_u.data());
        cpu::stq_dequant_inner(d_types[e], blob + lay.down_off, FF, H, inner_d.data());
        wg[(size_t) e] = weight_d(inner_g, vec, vec + 2 * H, H, FF);
        wu[(size_t) e] = weight_d(inner_u, vec + 2 * (H + FF), vec + 2 * (2 * H + FF), H, FF);
        wd[(size_t) e] = weight_d(inner_d, vec + 4 * (H + FF), vec + 4 * (H + FF) + 2 * FF, FF, H);
    }

    double err2 = 0, ref2 = 0, max_abs = 0, max_ref = 0;
    for (int t = 0; t < tokens; ++t) {
        const int e = t < tokens / 2 ? 0 : 1;
        const float* x = hx.data() + (size_t) t * H;
        std::vector<double> h((size_t) FF);
        for (int r = 0; r < FF; ++r) {
            double sg = 0, su = 0;
            for (int i = 0; i < H; ++i) {
                sg += wg[(size_t) e][(size_t) r * H + i] * (double) x[i];
                su += wu[(size_t) e][(size_t) r * H + i] * (double) x[i];
            }
            h[(size_t) r] = (sg / (1.0 + std::exp(-sg))) * su;
        }
        for (int r = 0; r < H; ++r) {
            double s = 0;
            for (int i = 0; i < FF; ++i) s += wd[(size_t) e][(size_t) r * FF + i] * h[(size_t) i];
            const double got = h_dm[(size_t) t * H + r];
            const double d = got - s;
            err2 += d * d;
            ref2 += s * s;
            max_abs = std::max(max_abs, std::fabs(d));
            max_ref = std::max(max_ref, std::fabs(s));
        }
    }
    const double rel_l2 = std::sqrt(err2 / (ref2 + 1e-30));
    // Two E4M3-weight + E4M3-activation GEMMs through nonlinear SwiGLU accumulate ~6-8% RMS vs unquantized FP64.
    const bool ok = std::isfinite(rel_l2) && rel_l2 < 1.0e-1 && max_abs <= 0.15 * max_ref + 1e-6;
    std::printf("end-to-end 2048x512 mixed W16/W18 (%d tokens) vs FP64: rel L2 %.3e, max abs %.3e (max ref %.3e) %s\n",
                tokens, rel_l2, max_abs, max_ref, ok ? "ok" : "FAIL");

    for (int i = 0; i < n; ++i) cudaFree(d_blobs[(size_t) i]);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_xa);
    cudaFree(d_bounds);
    cudaFree(d_blk);
    cudaFree(d_hf);
    cudaFree(d_ha);
    cudaFree(d_dm);
    return ok ? 0 : 1;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    int failures = 0;
    failures += check_sizes();
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    failures += check_all_types(s);
    failures += check_mixed_batch(s);
    failures += check_end_to_end(s);
    CK(cudaStreamDestroy(s));
    std::printf("%s\n", failures ? "FAIL" : "ok");
    return failures ? 1 : 0;
}
