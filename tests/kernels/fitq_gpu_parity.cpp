// tests/kernels/fitq_gpu_parity.cpp - Synthetic parity (and optional --bench) for FITQ 2.0 CUDA kernels.
// Verifies all 15 fq codes + plain8, rot_out=1, grouped wo_a, single/multi-rate v8 experts,
// interleaved FP16 dequant, and batch/position bitwise invariance.
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

using namespace basalt::kernels;
using namespace basalt::kernels::cpu;

uint64_t splitmix64(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand_f32(uint64_t& s, float amp = 1.0f) {
    return ((float) (splitmix64(s) >> 40) / (float) (1ULL << 24) * 2.0f - 1.0f) * amp;
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<uint8_t> make_dense_blob(uint64_t& rng, int type, int n_in, int n_out, int groups, int rot_in, int rot_out) {
    const int total_out = groups * n_out;
    const size_t bytes = fitq_dense_blob_bytes(type, n_in, total_out, rot_in, rot_out);
    std::vector<uint8_t> blob(bytes, 0);
    FitqMatHeader hdr{};
    hdr.magic = kFitqMatMagic;
    hdr.rot_in = (uint16_t) rot_in;
    hdr.rot_out = (uint16_t) rot_out;
    const float unit = fitq_default_unit(type);
    std::memcpy(&hdr.unit_bits, &unit, 4);
    hdr.groups = (uint32_t) groups;
    hdr.n_out = (uint32_t) total_out;
    hdr.n_in = (uint32_t) n_in;
    std::memcpy(blob.data(), &hdr, sizeof(hdr));
    const size_t wbytes = fitq_matrix_bytes(type, n_in, total_out);
    for (size_t i = 0; i < wbytes; ++i) blob[sizeof(hdr) + i] = (uint8_t) (splitmix64(rng) & 0xFFu);
    float* sr = reinterpret_cast<float*>(blob.data() + fitq_dense_srow_off(type, n_in, total_out));
    for (int i = 0; i < total_out; ++i) sr[i] = 0.02f + 0.08f * std::fabs(rand_f32(rng));
    if (rot_in > 1) {
        uint32_t* si = reinterpret_cast<uint32_t*>(blob.data() + fitq_dense_sign_in_off(type, n_in, total_out));
        for (int i = 0; i < (n_in + 31) / 32; ++i) si[i] = (uint32_t) splitmix64(rng);
    }
    if (rot_out > 1) {
        uint32_t* so = reinterpret_cast<uint32_t*>(blob.data() + fitq_dense_sign_out_off(type, n_in, total_out, rot_in));
        for (int i = 0; i < (total_out + 31) / 32; ++i) so[i] = (uint32_t) splitmix64(rng);
    }
    return blob;
}

std::vector<uint8_t> make_expert_blob(uint64_t& rng, int gu_type, int d_type, int ne, int nf) {
    const size_t bytes = fitq_expert_blob_bytes(gu_type, d_type, ne, nf);
    std::vector<uint8_t> blob(bytes, 0);
    const size_t w_gu = fitq_matrix_bytes(gu_type, ne, 2 * nf);
    const size_t w_dn = fitq_matrix_bytes(d_type, nf, ne);
    for (size_t i = 0; i < w_gu + w_dn; ++i) blob[i] = (uint8_t) (splitmix64(rng) & 0xFFu);
    uint8_t* tail = blob.data() + w_gu + w_dn;
    size_t off = 0;
    auto put_f32 = [&](int n) {
        float* p = reinterpret_cast<float*>(tail + off);
        for (int i = 0; i < n; ++i) p[i] = 0.02f + 0.06f * std::fabs(rand_f32(rng));
        off += fitq_align16((size_t) n * 4u);
    };
    auto put_sign = [&](int n) {
        uint32_t* p = reinterpret_cast<uint32_t*>(tail + off);
        for (int i = 0; i < (n + 31) / 32; ++i) p[i] = (uint32_t) splitmix64(rng);
        off += fitq_sign_bytes(n);
    };
    put_f32(2 * nf);
    put_f32(ne);
    put_sign(ne);
    put_sign(2 * nf);
    put_sign(nf);
    put_sign(ne);
    float* units = reinterpret_cast<float*>(tail + off);
    units[0] = fitq_default_unit(gu_type);
    units[1] = fitq_default_unit(d_type);
    return blob;
}

double rel_l2(const std::vector<float>& got, const std::vector<float>& ref) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        num += d * d;
        den += (double) ref[i] * (double) ref[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

bool check_dense(int type, int n_in, int n_out, int groups, int rot_in, int rot_out, bool check_inv, int T = 17) {
    uint64_t rng = 0x123456789ABCDEFULL ^ (uint64_t) type * 131u ^ (uint64_t) (rot_out * 17 + groups * 97 + T * 7);
    auto blob = make_dense_blob(rng, type, n_in, n_out, groups, rot_in, rot_out);
    const int total_in = groups * n_in;
    const int total_out = groups * n_out;
    std::vector<float> x((size_t) T * total_in);
    for (float& v : x) v = rand_f32(rng, 0.5f);

    std::vector<float> ref((size_t) T * total_out, 0.0f);
    FitqMatHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    const float unit = fitq_default_unit(type);
    const float* sr = reinterpret_cast<const float*>(blob.data() + fitq_dense_srow_off(type, n_in, total_out));
    const uint32_t* si = rot_in > 1 ? reinterpret_cast<const uint32_t*>(blob.data() + fitq_dense_sign_in_off(type, n_in, total_out)) : nullptr;
    const uint32_t* so = rot_out > 1 ? reinterpret_cast<const uint32_t*>(blob.data() + fitq_dense_sign_out_off(type, n_in, total_out, rot_in)) : nullptr;
    for (int g = 0; g < groups; ++g) {
        const size_t woff = sizeof(hdr) + fitq_matrix_bytes(type, n_in, g * n_out);
        fitq_dense_ref_f64(type, blob.data() + woff, sr + g * n_out, unit, si, so ? (so + (g * n_out) / 32) : nullptr,
                           rot_in, rot_out, n_in, n_out, x.data() + g * n_in, total_in, T,
                           ref.data() + g * n_out, total_out);
    }

    uint8_t* d_blob = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    void* d_scr = nullptr;
    const size_t scr_bytes = fitq_dense_scratch_bytes(total_in, T);
    ck(cudaMalloc(&d_blob, blob.size()), "malloc blob");
    ck(cudaMalloc(&d_x, x.size() * 4), "malloc x");
    ck(cudaMalloc(&d_y, ref.size() * 4), "malloc y");
    ck(cudaMalloc(&d_scr, scr_bytes), "malloc scr");
    ck(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "cpy blob");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cpy x");
    if (groups == 1)
        fitq_dense_gemm(type, hdr, d_blob, d_x, d_y, n_in, n_out, T, d_scr, nullptr);
    else
        fitq_dense_grouped_gemm(type, hdr, d_blob, d_x, d_y, n_in, n_out, groups, T, d_scr, nullptr);
    std::vector<float> got(ref.size(), 0.0f);
    ck(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost), "cpy y");
    const double err = rel_l2(got, ref);
    bool ok = err < 2.5e-2;

    if (check_inv) {
        const int row_chk = std::min(9, T - 1);
        std::vector<float> got1(total_out, 0.0f);
        if (groups == 1)
            fitq_dense_gemm(type, hdr, d_blob, d_x + (size_t) row_chk * total_in, d_y, n_in, n_out, 1, d_scr, nullptr);
        else
            fitq_dense_grouped_gemm(type, hdr, d_blob, d_x + (size_t) row_chk * total_in, d_y, n_in, n_out, groups, 1,
                                    d_scr, nullptr);
        ck(cudaMemcpy(got1.data(), d_y, got1.size() * 4, cudaMemcpyDeviceToHost), "cpy y1");
        if (T <= 8) {
            if (std::memcmp(got1.data(), got.data() + (size_t) row_chk * total_out, (size_t) total_out * 4) != 0) {
                std::printf("FAIL decode bitwise invariance type=%d T=%d groups=%d rot_out=%d\n", type, T, groups, rot_out);
                ok = false;
            }
        } else {
            const std::vector<float> slice(got.begin() + (size_t) row_chk * total_out,
                                           got.begin() + (size_t) (row_chk + 1) * total_out);
            const double inv_err = rel_l2(got1, slice);
            if (inv_err > 1e-6) {
                std::printf("FAIL decode-vs-prefill invariance type=%d T=%d err=%.5e\n", type, T, inv_err);
                ok = false;
            }
            // Within prefill (NT=4/8), compare T=9 vs T=T slice bitwise when same regime.
            if (T == 70) {
                std::vector<float> got33((size_t) 33 * total_out, 0.0f);
                if (groups == 1)
                    fitq_dense_gemm(type, hdr, d_blob, d_x, d_y, n_in, n_out, 33, d_scr, nullptr);
                else
                    fitq_dense_grouped_gemm(type, hdr, d_blob, d_x, d_y, n_in, n_out, groups, 33, d_scr, nullptr);
                ck(cudaMemcpy(got33.data(), d_y, got33.size() * 4, cudaMemcpyDeviceToHost), "cpy y33");
                if (std::memcmp(got33.data() + (size_t) row_chk * total_out,
                                got.data() + (size_t) row_chk * total_out, (size_t) total_out * 4) != 0) {
                    std::printf("FAIL prefill bitwise invariance type=%d T=33 vs 70\n", type);
                    ok = false;
                }
            }
        }
    }
    cudaFree(d_blob);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_scr);
    std::printf("%s dense type=%d (%dx%d g=%d ri=%d ro=%d T=%d) rel_f64=%.5e\n",
                ok ? "PASS" : "FAIL", type, n_out, n_in, groups, rot_in, rot_out, T, err);
    return ok;
}

bool check_experts_and_dequant(int gu_type, int d_type, int ne, int nf) {
    uint64_t rng = 0xCAFEBABE1234ULL ^ (uint64_t) gu_type * 31u ^ (uint64_t) d_type * 97u;
    auto blob = make_expert_blob(rng, gu_type, d_type, ne, nf);
    const NativeExpertLayout L = fitq_expert_layout(gu_type, d_type, ne, nf);
    const int n_tok = 5;
    std::vector<float> x((size_t) n_tok * ne);
    for (float& v : x) v = rand_f32(rng, 0.4f);

    // CPU reference via fitq_gu_rows + fitq_down_rows
    NativeFmt fmt{};
    fmt.gu_type = gu_type;
    fmt.up_type = gu_type;
    fmt.d_type = d_type;
    fmt.n_embd = ne;
    fmt.n_ff = nf;
    fmt.gu_row = L.gu_row;
    fmt.up_row = L.up_row;
    fmt.d_row = L.d_row;
    fmt.up_off = L.up_off;
    fmt.down_off = L.down_off;
    fmt.bytes = L.bytes;
    fmt.tail = fitq_expert_tail_bytes(ne, nf);

    std::vector<float> ref_out((size_t) n_tok * ne, 0.0f);
    std::vector<const float*> xp(n_tok);
    std::vector<float*> ffp(n_tok), op(n_tok);
    std::vector<float> ff((size_t) n_tok * nf, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        xp[t] = x.data() + (size_t) t * ne;
        ffp[t] = ff.data() + (size_t) t * nf;
        op[t] = ref_out.data() + (size_t) t * ne;
    }
    fitq_gu_rows(Exl3Isa::scalar, fmt, blob.data(), xp.data(), n_tok, ffp.data(), 0, nf);
    fitq_down_rows(Exl3Isa::scalar, fmt, blob.data(), ffp.data(), n_tok, op.data(), 0, ne);

    uint8_t* d_blob = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t* d_start = nullptr;
    int32_t* d_ng = nullptr;
    int32_t* d_dst = nullptr;
    int32_t* d_tok = nullptr;
    float* d_x = nullptr;
    float* d_out = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_blob, blob.size()), "e blob");
    ck(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "e cpy");
    const unsigned long long h_ptr[1] = {(unsigned long long) d_blob};
    const int32_t h_start[2] = {0, n_tok};
    const int32_t h_ng[1] = {1};
    const int32_t h_idx[5] = {0, 1, 2, 3, 4};
    ck(cudaMalloc(&d_ptr, 8), "e ptr");
    ck(cudaMalloc(&d_start, 8), "e start");
    ck(cudaMalloc(&d_ng, 4), "e ng");
    ck(cudaMalloc(&d_dst, 20), "e dst");
    ck(cudaMalloc(&d_tok, 20), "e tok");
    ck(cudaMalloc(&d_x, x.size() * 4), "e x");
    ck(cudaMalloc(&d_out, ref_out.size() * 4), "e out");
    ck(cudaMalloc(&d_scr, fitq_expert_scratch_bytes(n_tok, ne, nf)), "e scr");
    ck(cudaMemcpy(d_ptr, h_ptr, 8, cudaMemcpyHostToDevice), "e cptr");
    ck(cudaMemcpy(d_start, h_start, 8, cudaMemcpyHostToDevice), "e cstart");
    ck(cudaMemcpy(d_ng, h_ng, 4, cudaMemcpyHostToDevice), "e cng");
    ck(cudaMemcpy(d_dst, h_idx, 20, cudaMemcpyHostToDevice), "e cdst");
    ck(cudaMemcpy(d_tok, h_idx, 20, cudaMemcpyHostToDevice), "e ctok");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "e cx");
    fitq_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, 1, n_tok, d_x, d_scr, d_out, nullptr, 1);
    std::vector<float> got(ref_out.size(), 0.0f);
    ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "e cout");
    const double err = rel_l2(got, ref_out);
    bool ok = err < 1e-4;

    // Interleaved FP16 dequant check (row 2r = gate r, row 2r+1 = up r).
    uint16_t* d_gu16 = nullptr;
    uint16_t* d_dn16 = nullptr;
    ck(cudaMalloc(&d_gu16, (size_t) 2 * nf * ne * 2), "dq gu");
    ck(cudaMalloc(&d_dn16, (size_t) ne * nf * 2), "dq dn");
    fitq_dequant_gu_f16(L, d_blob, d_gu16, nullptr);
    fitq_dequant_down_f16(L, d_blob, d_dn16, nullptr);
    std::vector<uint16_t> gu16((size_t) 2 * nf * ne), dn16((size_t) ne * nf);
    ck(cudaMemcpy(gu16.data(), d_gu16, gu16.size() * 2, cudaMemcpyDeviceToHost), "cpy gu16");
    ck(cudaMemcpy(dn16.data(), d_dn16, dn16.size() * 2, cudaMemcpyDeviceToHost), "cpy dn16");

    // Check dequantized GU matrix-vector product vs FP64 dense ref on token 0.
    const FitqExpertTail tl = fitq_expert_tail(blob.data() + L.bytes - fitq_expert_tail_bytes(ne, nf), ne, nf);
    std::vector<float> g_ref(nf), u_ref(nf), g_dq(nf, 0.0f), u_dq(nf, 0.0f);
    fitq_dense_ref_f64(gu_type, blob.data(), tl.gu_s_row, tl.unit_gu, tl.gu_sign_in, tl.gu_sign_out,
                       128, 128, ne, nf, x.data(), ne, 1, g_ref.data(), nf);
    fitq_dense_ref_f64(gu_type, blob.data() + L.up_off, tl.gu_s_row + nf, tl.unit_gu, tl.gu_sign_in,
                       tl.gu_sign_out + nf / 32, 128, 128, ne, nf, x.data(), ne, 1, u_ref.data(), nf);
    for (int r = 0; r < nf; ++r) {
        double ag = 0.0, au = 0.0;
        for (int c = 0; c < ne; ++c) {
            ag += (double) f32_from_f16(gu16[(size_t) (2 * r) * ne + c]) * (double) x[c];
            au += (double) f32_from_f16(gu16[(size_t) (2 * r + 1) * ne + c]) * (double) x[c];
        }
        g_dq[r] = (float) ag;
        u_dq[r] = (float) au;
    }
    const double dq_g_err = rel_l2(g_dq, g_ref);
    const double dq_u_err = rel_l2(u_dq, u_ref);
    ok = ok && (dq_g_err < 2e-3) && (dq_u_err < 2e-3);

    cudaFree(d_blob);
    cudaFree(d_ptr);
    cudaFree(d_start);
    cudaFree(d_ng);
    cudaFree(d_dst);
    cudaFree(d_tok);
    cudaFree(d_x);
    cudaFree(d_out);
    cudaFree(d_scr);
    cudaFree(d_gu16);
    cudaFree(d_dn16);
    std::printf("%s expert (%d/%d) rel_vs_cpu=%.5e dq_g=%.5e dq_u=%.5e\n",
                ok ? "PASS" : "FAIL", gu_type, d_type, err, dq_g_err, dq_u_err);
    return ok;
}

bool check_experts_v8(int ne, int nf) {
    uint64_t rng = 0x55AA12349876ULL;
    const int gu_t[3] = {kFitqTypeBase + 4, kFitqTypeBase + 6, kFitqTypeBase + 8};
    const int d_t[3] = {kFitqTypeBase + 6, kFitqTypeBase + 7, kFitqTypeBase + 9};
    const int counts[3] = {2, 1, 3};
    const int total_e = counts[0] + counts[1] + counts[2];
    const size_t tail_bytes = fitq_expert_tail_bytes(ne, nf);

    std::vector<float> x((size_t) total_e * ne);
    for (float& v : x) v = rand_f32(rng, 0.4f);
    std::vector<float> ref_out((size_t) total_e * ne, 0.0f);

    uint8_t* d_blobs[3] = {};
    unsigned long long h_ptr[3] = {};
    int32_t h_start[4] = {0, 2, 3, 6};
    uint32_t h_vec_off[3] = {}, h_dn_off[3] = {};
    int32_t h_gu_idx[3] = {0, 1, 2}, h_d_idx[3] = {0, 1, 2};
    FitqRateBucket gu_b[3] = {}, d_b[3] = {};
    std::vector<int32_t> h_dst(total_e), h_tok(total_e);
    for (int i = 0; i < total_e; ++i) { h_dst[i] = i; h_tok[i] = i; }

    for (int g = 0; g < 3; ++g) {
        auto blob = make_expert_blob(rng, gu_t[g], d_t[g], ne, nf);
        const NativeExpertLayout L = fitq_expert_layout(gu_t[g], d_t[g], ne, nf);
        NativeFmt fmt{};
        fmt.gu_type = gu_t[g]; fmt.up_type = gu_t[g]; fmt.d_type = d_t[g];
        fmt.n_embd = ne; fmt.n_ff = nf;
        fmt.gu_row = L.gu_row; fmt.up_row = L.up_row; fmt.d_row = L.d_row;
        fmt.up_off = L.up_off; fmt.down_off = L.down_off; fmt.bytes = L.bytes; fmt.tail = tail_bytes;
        const int nt = counts[g], e0 = h_start[g];
        std::vector<float> ff((size_t) nt * nf, 0.0f);
        std::vector<const float*> xp(nt);
        std::vector<float*> ffp(nt), op(nt);
        for (int t = 0; t < nt; ++t) {
            xp[t] = x.data() + (size_t) (e0 + t) * ne;
            ffp[t] = ff.data() + (size_t) t * nf;
            op[t] = ref_out.data() + (size_t) (e0 + t) * ne;
        }
        fitq_gu_rows(Exl3Isa::scalar, fmt, blob.data(), xp.data(), nt, ffp.data(), 0, nf);
        fitq_down_rows(Exl3Isa::scalar, fmt, blob.data(), ffp.data(), nt, op.data(), 0, ne);
        ck(cudaMalloc(&d_blobs[g], blob.size()), "v8 blob");
        ck(cudaMemcpy(d_blobs[g], blob.data(), blob.size(), cudaMemcpyHostToDevice), "v8 cpy");
        h_ptr[g] = (unsigned long long) d_blobs[g];
        h_vec_off[g] = (uint32_t) (L.bytes - tail_bytes);
        h_dn_off[g] = (uint32_t) L.down_off;
        gu_b[g] = {gu_t[g], g, 1, L.up_off};
        d_b[g] = {d_t[g], g, 1, 0};
    }

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gu_i = nullptr, *d_d_i = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    const int32_t h_ng[1] = {3};
    ck(cudaMalloc(&d_ptr, 24), "v8 ptr");
    ck(cudaMalloc(&d_start, 16), "v8 st");
    ck(cudaMalloc(&d_ng, 4), "v8 ng");
    ck(cudaMalloc(&d_dst, total_e * 4), "v8 dst");
    ck(cudaMalloc(&d_tok, total_e * 4), "v8 tok");
    ck(cudaMalloc(&d_vo, 12), "v8 vo");
    ck(cudaMalloc(&d_do, 12), "v8 do");
    ck(cudaMalloc(&d_gu_i, 12), "v8 gi");
    ck(cudaMalloc(&d_d_i, 12), "v8 di");
    ck(cudaMalloc(&d_x, x.size() * 4), "v8 x");
    ck(cudaMalloc(&d_out, ref_out.size() * 4), "v8 out");
    ck(cudaMalloc(&d_scr, fitq_expert_scratch_bytes(total_e, ne, nf)), "v8 scr");
    ck(cudaMemcpy(d_ptr, h_ptr, 24, cudaMemcpyHostToDevice), "v8 cptr");
    ck(cudaMemcpy(d_start, h_start, 16, cudaMemcpyHostToDevice), "v8 cst");
    ck(cudaMemcpy(d_ng, h_ng, 4, cudaMemcpyHostToDevice), "v8 cng");
    ck(cudaMemcpy(d_dst, h_dst.data(), total_e * 4, cudaMemcpyHostToDevice), "v8 cdst");
    ck(cudaMemcpy(d_tok, h_tok.data(), total_e * 4, cudaMemcpyHostToDevice), "v8 ctok");
    ck(cudaMemcpy(d_vo, h_vec_off, 12, cudaMemcpyHostToDevice), "v8 cvo");
    ck(cudaMemcpy(d_do, h_dn_off, 12, cudaMemcpyHostToDevice), "v8 cdo");
    ck(cudaMemcpy(d_gu_i, h_gu_idx, 12, cudaMemcpyHostToDevice), "v8 cgi");
    ck(cudaMemcpy(d_d_i, h_d_idx, 12, cudaMemcpyHostToDevice), "v8 cdi");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "v8 cx");

    fitq_expert_grouped_v8(ne, nf, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do,
                           d_gu_i, gu_b, 3, d_d_i, d_b, 3, total_e, d_x, d_scr, d_out, nullptr);
    std::vector<float> got(ref_out.size(), 0.0f);
    ck(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost), "v8 cout");
    const double err = rel_l2(got, ref_out);
    const bool ok = err < 1e-4;
    for (int g = 0; g < 3; ++g) cudaFree(d_blobs[g]);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_gu_i); cudaFree(d_d_i);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr);
    std::printf("%s expert_v8 (mixed 3 rates) rel_vs_cpu=%.5e\n", ok ? "PASS" : "FAIL", err);
    return ok;
}

bool check_pair_swiglu_down(int gu_type, int dn_type, int n_in, int n_ff, int rot_in, int rot_out, int T) {
    uint64_t rng = 0xA1B2C3D4ULL ^ (uint64_t) gu_type * 37u ^ (uint64_t) dn_type * 101u ^ (uint64_t) (rot_in * 7 + T * 13);
    auto g_blob = make_dense_blob(rng, gu_type, n_in, n_ff, 1, rot_in, rot_out);
    auto u_blob = make_dense_blob(rng, gu_type, n_in, n_ff, 1, rot_in, rot_out);
    // Copy g_blob's sign_in into u_blob (precondition of fitq_dense_pair_swiglu_down).
    if (rot_in > 1) {
        const size_t si_off = fitq_dense_sign_in_off(gu_type, n_in, n_ff);
        const size_t si_bytes = fitq_sign_bytes(n_in);
        std::memcpy(u_blob.data() + si_off, g_blob.data() + si_off, si_bytes);
    }
    auto d_blob = make_dense_blob(rng, dn_type, n_ff, n_in, 1, rot_in, rot_out);
    FitqMatHeader gh{}, uh{}, dh{};
    std::memcpy(&gh, g_blob.data(), sizeof(gh));
    std::memcpy(&uh, u_blob.data(), sizeof(uh));
    std::memcpy(&dh, d_blob.data(), sizeof(dh));
    std::vector<float> x((size_t) T * n_in);
    for (float& v : x) v = rand_f32(rng, 0.4f);

    uint8_t *dg = nullptr, *du = nullptr, *dd = nullptr;
    float *dx = nullptr, *dy_ref = nullptr, *dy_got = nullptr, *d_sg = nullptr, *d_su = nullptr, *d_h = nullptr;
    void *d_s1 = nullptr, *d_s2 = nullptr;
    ck(cudaMalloc(&dg, g_blob.size()), "pg");
    ck(cudaMalloc(&du, u_blob.size()), "pu");
    ck(cudaMalloc(&dd, d_blob.size()), "pd");
    ck(cudaMalloc(&dx, x.size() * 4), "px");
    ck(cudaMalloc(&dy_ref, (size_t) T * n_in * 4), "pyr");
    ck(cudaMalloc(&dy_got, (size_t) T * n_in * 4), "pyg");
    ck(cudaMalloc(&d_sg, (size_t) T * n_ff * 4), "psg");
    ck(cudaMalloc(&d_su, (size_t) T * n_ff * 4), "psu");
    ck(cudaMalloc(&d_h, (size_t) T * n_ff * 4), "ph");
    ck(cudaMalloc(&d_s1, fitq_dense_scratch_bytes(n_in, T)), "ps1");
    ck(cudaMalloc(&d_s2, fitq_dense_scratch_bytes(n_ff, T)), "ps2");
    ck(cudaMemcpy(dg, g_blob.data(), g_blob.size(), cudaMemcpyHostToDevice), "cg");
    ck(cudaMemcpy(du, u_blob.data(), u_blob.size(), cudaMemcpyHostToDevice), "cu");
    ck(cudaMemcpy(dd, d_blob.data(), d_blob.size(), cudaMemcpyHostToDevice), "cd");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cx");

    // Reference: separate fitq_dense_gemm(g), fitq_dense_gemm(u), host swiglu_clamped(10.f), fitq_dense_gemm(d).
    const float limit = 10.0f;
    fitq_dense_gemm(gu_type, gh, dg, dx, d_sg, n_in, n_ff, T, d_s1, nullptr);
    fitq_dense_gemm(gu_type, uh, du, dx, d_su, n_in, n_ff, T, d_s1, nullptr);
    std::vector<float> hg((size_t) T * n_ff), hu((size_t) T * n_ff), hh((size_t) T * n_ff);
    ck(cudaMemcpy(hg.data(), d_sg, hg.size() * 4, cudaMemcpyDeviceToHost), "chg");
    ck(cudaMemcpy(hu.data(), d_su, hu.size() * 4, cudaMemcpyDeviceToHost), "chu");
    for (size_t i = 0; i < hh.size(); ++i) {
        const float g = std::min(hg[i], limit);
        const float u = std::max(std::min(hu[i], limit), -limit);
        hh[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    ck(cudaMemcpy(d_h, hh.data(), hh.size() * 4, cudaMemcpyHostToDevice), "chh");
    fitq_dense_gemm(dn_type, dh, dd, d_h, dy_ref, n_ff, n_in, T, d_s2, nullptr);

    fitq_dense_pair_swiglu_down(gu_type, gh, dg, uh, du, dn_type, dh, dd, dx, d_sg, d_su, dy_got,
                                n_in, n_ff, T, limit, d_s1, d_s2, nullptr);

    std::vector<float> ref((size_t) T * n_in), got((size_t) T * n_in);
    ck(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost), "cyr");
    ck(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost), "cyg");
    const double err = rel_l2(got, ref);
    bool ok = err < 1e-5;
    if (T > 1 && T <= 8) {
        const int r = T - 1;
        std::vector<float> got1(n_in);
        fitq_dense_pair_swiglu_down(gu_type, gh, dg, uh, du, dn_type, dh, dd,
                                    dx + (size_t) r * n_in, d_sg, d_su, dy_got,
                                    n_in, n_ff, 1, limit, d_s1, d_s2, nullptr);
        ck(cudaMemcpy(got1.data(), dy_got, got1.size() * 4, cudaMemcpyDeviceToHost), "cyg1");
        if (std::memcmp(got1.data(), got.data() + (size_t) r * n_in, (size_t) n_in * 4) != 0) {
            std::printf("FAIL pair_swiglu_down bitwise invariance gu=%d dn=%d T=%d\n", gu_type, dn_type, T);
            ok = false;
        }
    }
    cudaFree(dg); cudaFree(du); cudaFree(dd); cudaFree(dx); cudaFree(dy_ref); cudaFree(dy_got);
    cudaFree(d_sg); cudaFree(d_su); cudaFree(d_h); cudaFree(d_s1); cudaFree(d_s2);
    std::printf("%s pair_swiglu_down (%d/%d %dx%d ri=%d ro=%d T=%d) rel=%.5e\n",
                ok ? "PASS" : "FAIL", gu_type, dn_type, n_ff, n_in, rot_in, rot_out, T, err);
    return ok;
}

bool check_grouped_then_dense(int a_type, int b_type, int group_in, int group_out, int n_groups, int final_out, int T) {
    uint64_t rng = 0xD00DBEEF123ULL ^ (uint64_t) a_type * 19u ^ (uint64_t) b_type * 41u ^ (uint64_t) T * 7u;
    const int total_in = n_groups * group_in;
    const int total_mid = n_groups * group_out;
    auto a_blob = make_dense_blob(rng, a_type, group_in, group_out, n_groups, 128, 128);
    auto b_blob = make_dense_blob(rng, b_type, total_mid, final_out, 1, 128, 128);
    FitqMatHeader ah{}, bh{};
    std::memcpy(&ah, a_blob.data(), sizeof(ah));
    std::memcpy(&bh, b_blob.data(), sizeof(bh));
    std::vector<float> x((size_t) T * total_in);
    for (float& v : x) v = rand_f32(rng, 0.4f);

    uint8_t *da = nullptr, *db = nullptr;
    float *dx = nullptr, *dmid = nullptr, *dy_ref = nullptr, *dy_got = nullptr;
    void* d_scr = nullptr;
    const size_t scr_b = std::max(fitq_dense_scratch_bytes(total_in, T), fitq_dense_scratch_bytes(total_mid, T));
    ck(cudaMalloc(&da, a_blob.size()), "ga");
    ck(cudaMalloc(&db, b_blob.size()), "gb");
    ck(cudaMalloc(&dx, x.size() * 4), "gx");
    ck(cudaMalloc(&dmid, (size_t) T * total_mid * 4), "gm");
    ck(cudaMalloc(&dy_ref, (size_t) T * final_out * 4), "gyr");
    ck(cudaMalloc(&dy_got, (size_t) T * final_out * 4), "gyg");
    ck(cudaMalloc(&d_scr, scr_b), "gscr");
    ck(cudaMemcpy(da, a_blob.data(), a_blob.size(), cudaMemcpyHostToDevice), "cga");
    ck(cudaMemcpy(db, b_blob.data(), b_blob.size(), cudaMemcpyHostToDevice), "cgb");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "cgx");

    fitq_dense_grouped_gemm(a_type, ah, da, dx, dmid, group_in, group_out, n_groups, T, d_scr, nullptr);
    fitq_dense_gemm(b_type, bh, db, dmid, dy_ref, total_mid, final_out, T, d_scr, nullptr);

    fitq_dense_grouped_then_dense(a_type, ah, da, b_type, bh, db, dx, dmid, dy_got,
                                  group_in, group_out, n_groups, final_out, T, d_scr, nullptr);

    std::vector<float> ref((size_t) T * final_out), got((size_t) T * final_out);
    ck(cudaMemcpy(ref.data(), dy_ref, ref.size() * 4, cudaMemcpyDeviceToHost), "cgyr");
    ck(cudaMemcpy(got.data(), dy_got, got.size() * 4, cudaMemcpyDeviceToHost), "cgyg");
    const bool bitwise_eq = (std::memcmp(ref.data(), got.data(), ref.size() * 4) == 0);
    const double err = rel_l2(got, ref);
    bool ok = bitwise_eq;
    if (T > 1 && T <= 8) {
        const int r = T - 1;
        std::vector<float> got1(final_out);
        fitq_dense_grouped_then_dense(a_type, ah, da, b_type, bh, db,
                                      dx + (size_t) r * total_in, dmid, dy_got,
                                      group_in, group_out, n_groups, final_out, 1, d_scr, nullptr);
        ck(cudaMemcpy(got1.data(), dy_got, got1.size() * 4, cudaMemcpyDeviceToHost), "cgyg1");
        if (std::memcmp(got1.data(), got.data() + (size_t) r * final_out, (size_t) final_out * 4) != 0) {
            std::printf("FAIL grouped_then_dense bitwise invariance T=%d\n", T);
            ok = false;
        }
    }
    cudaFree(da); cudaFree(db); cudaFree(dx); cudaFree(dmid); cudaFree(dy_ref); cudaFree(dy_got); cudaFree(d_scr);
    std::printf("%s grouped_then_dense (%d->%d g=%d %dx%d->%d T=%d) bitwise=%d rel=%.5e\n",
                ok ? "PASS" : "FAIL", a_type, b_type, n_groups, group_in, group_out, final_out, T, (int) bitwise_eq, err);
    return ok;
}

void bench_dense(int type, int n_in, int n_out, int groups, int T, const char* label, int reps = 50) {
    uint64_t rng = 0xBEEF12345678ULL ^ (uint64_t) type * 131u ^ (uint64_t) (n_in + n_out * 7 + T * 31);
    auto blob = make_dense_blob(rng, type, n_in, n_out, groups, 128, 128);
    const int total_in = groups * n_in;
    const int total_out = groups * n_out;
    std::vector<float> x((size_t) T * total_in);
    for (float& v : x) v = rand_f32(rng, 0.5f);
    FitqMatHeader hdr{};
    std::memcpy(&hdr, blob.data(), sizeof(hdr));
    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_blob, blob.size()), "bd blob");
    ck(cudaMalloc(&d_x, x.size() * 4), "bd x");
    ck(cudaMalloc(&d_y, (size_t) T * total_out * 4), "bd y");
    ck(cudaMalloc(&d_scr, fitq_dense_scratch_bytes(total_in, T)), "bd scr");
    ck(cudaMemcpy(d_blob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "bd cblob");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "bd cx");
    // Flush L2 by sizing a large buffer once or rotating copies? Keep 2 weight buffers if small enough.
    const size_t wbytes = fitq_matrix_bytes(type, n_in, total_out);
    const int n_buf = (wbytes < 96u * 1024u * 1024u) ? (int) std::max<size_t>(1, (96u * 1024u * 1024u) / wbytes) : 1;
    std::vector<uint8_t*> d_blobs(n_buf, d_blob);
    for (int i = 1; i < n_buf; ++i) {
        ck(cudaMalloc(&d_blobs[i], blob.size()), "bd blob i");
        ck(cudaMemcpy(d_blobs[i], d_blob, blob.size(), cudaMemcpyDeviceToDevice), "bd cblob i");
    }
    auto run_one = [&](int i) {
        uint8_t* b = d_blobs[i % n_buf];
        if (groups == 1)
            fitq_dense_gemm(type, hdr, b, d_x, d_y, n_in, n_out, T, d_scr, nullptr);
        else
            fitq_dense_grouped_gemm(type, hdr, b, d_x, d_y, n_in, n_out, groups, T, d_scr, nullptr);
    };
    for (int i = 0; i < 8; ++i) run_one(i);
    ck(cudaDeviceSynchronize(), "bd warm");
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "bd e0");
    ck(cudaEventCreate(&e1), "bd e1");
    ck(cudaEventRecord(e0), "bd r0");
    for (int i = 0; i < reps; ++i) run_one(i);
    ck(cudaEventRecord(e1), "bd r1");
    ck(cudaEventSynchronize(e1), "bd sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "bd elap");
    const double us = 1000.0 * (double) ms / (double) reps;
    const double gbps = (double) wbytes / (us * 1e3);
    std::printf("bench dense %-22s type=%d T=%d: %7.2f us  (%6.1f GB/s, w=%.1f MB, bufs=%d)\n",
                label, type, T, us, gbps, (double) wbytes / 1e6, n_buf);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (int i = 1; i < n_buf; ++i) cudaFree(d_blobs[i]);
    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_y); cudaFree(d_scr);
}

void bench_experts(int type, int ne, int nf, int n_active_groups, int n_pairs, const char* label, int reps = 40) {
    uint64_t rng = 0xCAFE56781234ULL ^ (uint64_t) type * 73u ^ (uint64_t) (n_active_groups * 17 + n_pairs * 31);
    const NativeExpertLayout L = fitq_expert_layout(type, type, ne, nf);
    const int n_pool = std::max(n_active_groups, 16);
    std::vector<uint8_t*> d_blobs(n_pool, nullptr);
    auto h_blob = make_expert_blob(rng, type, type, ne, nf);
    for (int i = 0; i < n_pool; ++i) {
        ck(cudaMalloc(&d_blobs[i], L.bytes), "be blob");
        ck(cudaMemcpy(d_blobs[i], h_blob.data(), L.bytes, cudaMemcpyHostToDevice), "be cblob");
    }
    std::vector<unsigned long long> h_ptr(n_active_groups);
    std::vector<int32_t> h_start(n_active_groups + 1, 0), h_dst(n_pairs), h_tok(n_pairs);
    for (int g = 0; g < n_active_groups; ++g) {
        h_ptr[g] = (unsigned long long) d_blobs[g % n_pool];
        const int c = (n_pairs / n_active_groups) + (g < (n_pairs % n_active_groups) ? 1 : 0);
        h_start[g + 1] = h_start[g] + c;
    }
    for (int p = 0; p < n_pairs; ++p) { h_dst[p] = p; h_tok[p] = p % 5; }
    std::vector<float> hx((size_t) 5 * ne);
    for (float& v : hx) v = rand_f32(rng, 0.4f);
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    ck(cudaMalloc(&d_ptr, h_ptr.size() * 8), "be ptr");
    ck(cudaMalloc(&d_start, h_start.size() * 4), "be st");
    ck(cudaMalloc(&d_ng, 4), "be ng");
    ck(cudaMalloc(&d_dst, h_dst.size() * 4), "be dst");
    ck(cudaMalloc(&d_tok, h_tok.size() * 4), "be tok");
    ck(cudaMalloc(&d_x, hx.size() * 4), "be x");
    ck(cudaMalloc(&d_out, (size_t) n_pairs * ne * 4), "be out");
    ck(cudaMalloc(&d_scr, fitq_expert_scratch_bytes(n_pairs, ne, nf)), "be scr");
    ck(cudaMemcpy(d_ptr, h_ptr.data(), h_ptr.size() * 8, cudaMemcpyHostToDevice), "be cptr");
    ck(cudaMemcpy(d_start, h_start.data(), h_start.size() * 4, cudaMemcpyHostToDevice), "be cst");
    ck(cudaMemcpy(d_ng, &n_active_groups, 4, cudaMemcpyHostToDevice), "be cng");
    ck(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, cudaMemcpyHostToDevice), "be cdst");
    ck(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice), "be ctok");
    ck(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "be cx");

    for (int i = 0; i < 6; ++i)
        fitq_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_active_groups, n_pairs, d_x, d_scr, d_out, nullptr,
                            n_active_groups);
    ck(cudaDeviceSynchronize(), "be warm");
    // Rotate active group pointers across pool slots to avoid small-L2 skew.
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    ck(cudaEventCreate(&e0), "be e0");
    ck(cudaEventCreate(&e1), "be e1");
    ck(cudaEventRecord(e0), "be r0");
    for (int i = 0; i < reps; ++i)
        fitq_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, n_active_groups, n_pairs, d_x, d_scr, d_out, nullptr,
                            n_active_groups);
    ck(cudaEventRecord(e1), "be r1");
    ck(cudaEventSynchronize(e1), "be sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "be elap");
    const double us = 1000.0 * (double) ms / (double) reps;
    const double read_bytes = (double) n_active_groups * (double) (L.bytes - fitq_expert_tail_bytes(ne, nf));
    const double gbps = read_bytes / (us * 1e3);
    std::printf("bench expert %-21s type=%d g=%2d p=%2d: %7.2f us  (%6.1f GB/s, read=%.1f MB)\n",
                label, type, n_active_groups, n_pairs, us, gbps, read_bytes / 1e6);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (auto* p : d_blobs) cudaFree(p);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr);
}

void run_bench() {
    bench_dense(kFitqTypeBase + 10, 1280, 32768, 1, 5, "wq_b_fq4", 40);
    bench_dense(kFitqTypeBase + 10, 4096, 1024, 8, 5, "wo_a_fq4", 40);
    bench_dense(kFitqTypeBase + 10, 8192, 5120, 1, 5, "wo_b_fq4", 40);
    bench_dense(kFitqTypeBase + 12, 8192, 5120, 1, 5, "wo_b_fq5", 40);
    bench_dense(kFitqTypeBase + 13, 8192, 5120, 1, 5, "wo_b_fq5p5", 40);
    bench_dense(kFitqTypeBase + 14, 8192, 5120, 1, 5, "wo_b_fq6", 40);
    bench_dense(kFitqTypeBase + 8,  5120, 4608, 1, 5, "gu_fq3", 40);
    bench_dense(kFitqTypeBase + 6,  5120, 4608, 1, 5, "gu_fq2", 40);
    bench_dense(kFitqTypeBase + 10, 8192, 5120, 1, 1, "wo_b_fq4", 40);
    bench_dense(kFitqTypeBase + 14, 8192, 5120, 1, 1, "wo_b_fq6", 40);
    bench_experts(kFitqTypeBase + 10, 5120, 2304, 10, 15, "dspark_fq4", 30);
    bench_experts(kFitqTypeBase + 8,  5120, 2304, 1, 1, "main_fq3", 60);
    bench_experts(kFitqTypeBase + 9,  5120, 2304, 1, 1, "main_fq3p5", 60);
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIP fitq_gpu_parity: no CUDA device\n");
        return 77;
    }
    if (do_bench) {
        run_bench();
        return 0;
    }
    bool ok = true;
    for (int t = kFitqTypeBase; t < kFitqTypeBase + kFitqCodeCount; ++t) {
        ok = check_dense(t, 256, 128, 1, 128, 1, t == kFitqTypeBase || t == kFitqTypeBase + 14, 5) && ok;
    }
    ok = check_dense(kFitqTypeBase + 10, 256, 128, 1, 128, 1, true, 17) && ok;
    ok = check_dense(kFitqTypeBase + 10, 256, 128, 1, 128, 1, true, 70) && ok;
    ok = check_dense(kFitqTypeBase + 14, 256, 128, 1, 128, 128, true, 17) && ok;
    ok = check_dense(kFitqTypeBase + 14, 256, 128, 1, 128, 128, true, 70) && ok;
    ok = check_dense(kFitqPlain8, 256, 128, 1, 128, 1, true, 5) && ok;
    ok = check_dense(kFitqPlain8, 256, 128, 1, 128, 1, true, 17) && ok;
    ok = check_dense(kFitqPlain8, 256, 128, 1, 128, 1, true, 70) && ok;
    ok = check_dense(kFitqPlain8, 256, 128, 1, 128, 128, true, 70) && ok;
    ok = check_dense(kFitqTypeBase + 10, 256, 128, 8, 128, 1, true, 5) && ok;
    ok = check_dense(kFitqTypeBase + 10, 256, 128, 8, 128, 1, true, 70) && ok;
    ok = check_pair_swiglu_down(kFitqTypeBase + 10, kFitqTypeBase + 10, 1024, 256, 128, 128, 1) && ok;
    ok = check_pair_swiglu_down(kFitqTypeBase + 10, kFitqTypeBase + 10, 1024, 256, 128, 128, 5) && ok;
    ok = check_pair_swiglu_down(kFitqTypeBase + 10, kFitqTypeBase + 10, 1024, 256, 128, 128, 17) && ok;
    ok = check_pair_swiglu_down(kFitqPlain8, kFitqPlain8, 1024, 256, 128, 128, 5) && ok;
    ok = check_pair_swiglu_down(kFitqTypeBase + 10, kFitqTypeBase + 10, 1024, 256, 1, 1, 5) && ok;
    ok = check_grouped_then_dense(kFitqPlain8, kFitqTypeBase + 14, 256, 128, 8, 256, 1) && ok;
    ok = check_grouped_then_dense(kFitqPlain8, kFitqTypeBase + 14, 256, 128, 8, 256, 5) && ok;
    ok = check_grouped_then_dense(kFitqPlain8, kFitqTypeBase + 14, 256, 128, 8, 256, 17) && ok;
    ok = check_experts_and_dequant(kFitqTypeBase + 4, kFitqTypeBase + 6, 256, 128) && ok;
    ok = check_experts_and_dequant(kFitqTypeBase + 10, kFitqTypeBase + 14, 256, 128) && ok;
    ok = check_experts_v8(256, 128) && ok;
    return ok ? 0 : 1;
}
