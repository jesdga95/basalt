// tests/kernels/exl3_mul1_bp_parity.cpp - standalone GPU parity check for EXL3 mul1 band-pair (K2=6,7,8)
// vs single-band launches across NWARP={5,6,8}, entry widths, and grid_groups=2 striding.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "exl3_reference.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

#define CK(x) do { const cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

std::string bpw(int k2) {
    char b[16];
    std::snprintf(b, sizeof(b), "%d.%d", k2 / 2, (k2 & 1) ? 5 : 0);
    return b;
}

void put_f16(uint8_t* p, float v) {
    const uint16_t h = __half_as_ushort(__float2half_rn(v));
    std::memcpy(p, &h, 2);
}

constexpr double kRelTol = 1e-4;
constexpr double kMaxRelTol = 1e-3;
struct Err { double max_abs = 0, rel = 0, max_rel = 0; size_t nonfinite = 0; };
Err err_of(const std::vector<float>& a, const std::vector<double>& b) {
    Err e;
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) d += std::fabs(b[i]);
    const double floor_ = 0.05 * d / (double) b.size() + 1e-30;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++e.nonfinite; continue; }
        const double x = std::fabs((double) a[i] - b[i]);
        e.max_abs = std::max(e.max_abs, x);
        e.max_rel = std::max(e.max_rel, x / std::max(std::fabs(b[i]), floor_));
        n += x;
    }
    e.rel = n / (d + 1e-30);
    return e;
}
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < kRelTol && e.max_rel < kMaxRelTol; }

// EXL3 mul1 band-pair (NBANDS = 2) vs single-band (NBANDS = 1) bit-exactness check across K2 in {6, 7, 8},
// NWARP in {5, 6, 8} geometries (1280x1024 gated, 768x4096 gateless, 4096x768 gated), entry counts covering
// NARROW, WIDE, and reuse_smem transitions (WIDE->NARROW at 12, WIDE->WIDE at 13, WIDE->WIDE->NARROW at 19),
// and grid_groups = 2 striding, plus FP64 tolerance verification.
int mul1_band_pair_gpu_check(cudaStream_t s) {
    struct Geom { int h, ff; bool gateless; const char* tag; };
    constexpr Geom kGeoms[8] = {
        {1536, 1024, false, "1536x1024-nb12-fb8"},
        {2304, 1024, false, "2304x1024-nb18-fb8"},
        {640, 1024, false, "640x1024-nb5-nw5"},
        {768, 4096, false, "768x4096-nb6-nw6"},
        {896, 1024, false, "896x1024-nb7-fb8"},
        {1024, 1024, false, "1024x1024-nb8-nw8"},
        {1280, 1024, false, "1280x1024-nb10-nw5"},
        {4096, 768, false, "4096x768-nb32-nw8"},
    };
    constexpr int kKs[3] = {6, 7, 8};
    constexpr int kNcs[8] = {1, 2, 4, 5, 8, 12, 13, 19};
    constexpr int kGroupsBp = 24;   // guarantees NBANDS=2 for all 3 geometries (pbands=32,128,24 -> 768,3072,576 >= 512)
    constexpr int kCapBp = 12 + 19 + 13 + (kGroupsBp - 3);   // max entries across single- and multi-chunk checks
    constexpr int kPoolToks = 19;
    constexpr float kCap = 16.0f;

    int failures = 0;
    std::mt19937 rng(0x1b4c0deu);
    std::uniform_real_distribution<float> xd_dist(-1.f, 1.f), su(0.02f, 0.08f), sv(0.8f, 2.0f);

    for (const Geom& gm : kGeoms) {
        const int ne = gm.h, nf = gm.ff;
        std::vector<float> h_x((size_t) kPoolToks * ne);
        for (float& v : h_x) v = xd_dist(rng) * (gm.gateless ? 2.5f : 1.0f);

        for (const int k2 : kKs) {
            const int ty = cpu::kExl3TypeBase + k2;
            cpu::NativeFmt f;
            std::string err;
            if (!cpu::native_fmt(ty, ty, ne, nf, f, err)) {
                std::printf("mul1_bp %s %s: native_fmt failed: %s\n", gm.tag, bpw(k2).c_str(), err.c_str());
                return 1;
            }
            k::NativeExpertLayout L = k::native_expert_layout(ty, ty, ne, nf);
            if (gm.gateless) {
                cpu::native_fmt_gateless(f, kCap);
                k::native_expert_gateless(L, kCap);
            }

            // Two random blobs packed contiguously (f.bytes is always a multiple of 256 B).
            std::vector<uint8_t> h_blobs(2 * f.bytes);
            const size_t tr = f.bytes - f.tail;
            for (int b = 0; b < 2; ++b) {
                uint8_t* bp = h_blobs.data() + (size_t) b * f.bytes;
                for (size_t i = 0; i < tr; ++i) bp[i] = (uint8_t) rng();
                uint8_t* vp = bp + tr;
                if (gm.gateless) {
                    const int vn[4] = {ne, nf, nf, ne};
                    for (int m = 0; m < 2; ++m)
                        for (int i = 0; i < vn[m]; ++i, vp += 2)
                            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
                    vp = bp + tr + 4 * (ne + nf);
                    for (int m = 2; m < 4; ++m)
                        for (int i = 0; i < vn[m]; ++i, vp += 2)
                            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
                } else {
                    const int vn[6] = {ne, nf, ne, nf, nf, ne};
                    for (int m = 0; m < 6; ++m)
                        for (int i = 0; i < vn[m]; ++i, vp += 2)
                            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
                }
            }

            uint8_t* d_blobs = nullptr;
            float *d_x = nullptr, *d_out1 = nullptr, *d_out2 = nullptr, *d_out_st = nullptr;
            void* d_scr = nullptr;
            unsigned long long* d_ptr = nullptr;
            int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
            CK(cudaMalloc(&d_blobs, 2 * f.bytes));
            CK(cudaMemcpy(d_blobs, h_blobs.data(), 2 * f.bytes, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_x, h_x.size() * 4));
            CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kCapBp, ne, nf)));
            CK(cudaMalloc(&d_out1, (size_t) kCapBp * ne * 4));
            CK(cudaMalloc(&d_out2, (size_t) kCapBp * ne * 4));
            CK(cudaMalloc(&d_out_st, (size_t) kCapBp * ne * 4));
            CK(cudaMalloc(&d_ptr, (size_t) kGroupsBp * 8));
            CK(cudaMalloc(&d_start, (size_t) (kGroupsBp + 1) * 4));
            CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_dst, (size_t) kCapBp * 4));
            CK(cudaMalloc(&d_tok, (size_t) kCapBp * 4));

            int bp_diff = 0, stride_diff = 0;
            uint64_t fp = 14695981039346656037ull;
            Err worst_e;
            std::vector<float> got1, got2, got_st;

            // Reference for blob 0 token 0 (FP64).
            std::vector<double> want0((size_t) ne);
            {
                const uint8_t* bp = h_blobs.data();
                const uint8_t* vb = bp + tr;
                std::vector<double> xd(h_x.begin(), h_x.begin() + ne), uu((size_t) nf), hh((size_t) nf);
                std::vector<float> u_in((size_t) nf * ne), d_in((size_t) ne * nf);
                cpu::exl3_dequant_inner(ty, bp + f.up_off, ne, nf, u_in.data());
                cpu::exl3_dequant_inner(ty, bp + f.down_off, nf, ne, d_in.data());
                if (gm.gateless) {
                    exl3_reference::matrix_d(u_in, vb, vb + 2 * ne, ne, nf, xd.data(), uu.data());
                    for (int r = 0; r < nf; ++r) {
                        const double v = std::max((double) kCap * std::tanh(uu[(size_t) r] / (double) kCap), 0.0);
                        hh[(size_t) r] = v * v;
                    }
                    exl3_reference::matrix_d(d_in, vb + 4 * (ne + nf), vb + 4 * (ne + nf) + 2 * nf, nf, ne, hh.data(), want0.data());
                } else {
                    std::vector<float> g_in((size_t) nf * ne);
                    std::vector<double> gg((size_t) nf);
                    cpu::exl3_dequant_inner(ty, bp, ne, nf, g_in.data());
                    exl3_reference::matrix_d(g_in, vb, vb + 2 * ne, ne, nf, xd.data(), gg.data());
                    exl3_reference::matrix_d(u_in, vb + 2 * (ne + nf), vb + 2 * (2 * ne + nf), ne, nf, xd.data(), uu.data());
                    for (int r = 0; r < nf; ++r) hh[(size_t) r] = gg[(size_t) r] / (1.0 + std::exp(-gg[(size_t) r])) * uu[(size_t) r];
                    exl3_reference::matrix_d(d_in, vb + 4 * (ne + nf), vb + 4 * (ne + nf) + 2 * nf, nf, ne, hh.data(), want0.data());
                }
            }

            auto upload_and_run = [&](int ng, int cap, const std::vector<int>& counts, int64_t grid_groups,
                                      float* d_out, std::vector<float>& host_out) {
                std::vector<unsigned long long> hp((size_t) ng);
                std::vector<int32_t> hs((size_t) ng + 1), hd, ht;
                for (int g = 0; g < ng; ++g) {
                    hp[(size_t) g] = (unsigned long long) (d_blobs + (size_t) (g & 1) * f.bytes);
                    hs[(size_t) g] = (int32_t) ht.size();
                    for (int j = 0; j < counts[(size_t) g]; ++j) {
                        hd.push_back((int32_t) ht.size());
                        ht.push_back(j % kPoolToks);
                    }
                }
                hs[(size_t) ng] = (int32_t) ht.size();
                const int32_t hng = ng;
                CK(cudaMemcpy(d_ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_start, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_ng, &hng, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemset(d_out, 0, (size_t) cap * ne * 4));
                k::exl3_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, ng, cap, d_x, d_scr, d_out, s,
                                       grid_groups);
                host_out.resize(ht.size() * (size_t) ne);
                CK(cudaMemcpyAsync(host_out.data(), d_out, host_out.size() * 4, cudaMemcpyDeviceToHost, s));
                CK(cudaStreamSynchronize(s));
            };

            for (const int nc : kNcs) {
                // Single group (gy = 1 -> NBANDS = 1)
                upload_and_run(1, nc, {nc}, 1, d_out1, got1);
                const auto* raw = reinterpret_cast<const uint8_t*>(got1.data());
                for (size_t bi = 0; bi < (size_t) nc * ne * 4; ++bi) fp = (fp ^ raw[bi]) * 1099511628211ull;
                // Multi-group (gy = 24 -> NBANDS = 2): group 0 has `nc` entries, groups 1..23 have 1 entry
                std::vector<int> counts(kGroupsBp, 1);
                counts[0] = nc;
                const int total_ent = nc + (kGroupsBp - 1);
                upload_and_run(kGroupsBp, total_ent, counts, kGroupsBp, d_out2, got2);
                if (std::memcmp(got1.data(), got2.data(), (size_t) nc * ne * 4) != 0) ++bp_diff;
                // Strided multi-group (gy = 2 -> NBANDS = 1 striding over 24 groups)
                upload_and_run(kGroupsBp, total_ent, counts, 2, d_out_st, got_st);
                if (std::memcmp(got2.data(), got_st.data(), (size_t) total_ent * ne * 4) != 0) ++stride_diff;
                // Check FP64 on group 0 token 0 (entry 0)
                const std::vector<float> r0(got2.begin(), got2.begin() + ne);
                const Err e = err_of(r0, want0);
                worst_e.max_abs = std::max(worst_e.max_abs, e.max_abs);
                worst_e.rel = std::max(worst_e.rel, e.rel);
                worst_e.max_rel = std::max(worst_e.max_rel, e.max_rel);
                worst_e.nonfinite += e.nonfinite;
            }

            // Also test nc = 19 on strided group > 0 (group 3, blob 1 vs blob 1 alone) to ensure reuse_smem resets cleanly
            // across groups when a single CTA processes multiple groups (gi and gi + gridDim.y).
            {
                std::vector<int> counts(kGroupsBp, 1);
                counts[0] = 12;   // WIDE -> NARROW
                counts[2] = 19;   // WIDE -> WIDE -> NARROW on same CTA row as group 0 when grid_groups = 2
                counts[4] = 13;   // WIDE -> WIDE on same CTA row
                const int total_ent = 12 + 19 + 13 + (kGroupsBp - 3);
                upload_and_run(kGroupsBp, total_ent, counts, kGroupsBp, d_out2, got2);
                upload_and_run(kGroupsBp, total_ent, counts, 2, d_out_st, got_st);
                if (std::memcmp(got2.data(), got_st.data(), (size_t) total_ent * ne * 4) != 0) ++stride_diff;
            }

            const bool ok = bp_diff == 0 && stride_diff == 0 && err_ok(worst_e);
            if (!ok) ++failures;
            std::printf("mul1 band-pair %s %s: bp_diff=%d stride_diff=%d rel=%.3e max_rel=%.3e nf=%zu fp=%016llx %s\n",
                        gm.tag, bpw(k2).c_str(), bp_diff, stride_diff, worst_e.rel, worst_e.max_rel, worst_e.nonfinite,
                        (unsigned long long) fp, ok ? "BIT-EXACT" : "FAIL");

            cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_scr); cudaFree(d_out1); cudaFree(d_out2); cudaFree(d_out_st);
            cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
        }
    }
    return failures;
}

// Gated SwiGLU EXL3 decode benchmark (`exl3_expert_grouped` with PDL) for 768x4096 (NWARP=6).
void gpu_bench_gated(int gk2, int dk2, int h, int ff, int groups, int per, cudaStream_t s) {
    const int ne = groups * per;
    const int gtype = cpu::kExl3TypeBase + gk2, dtype = cpu::kExl3TypeBase + dk2;
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gtype, dtype, h, ff, f, err)) {
        std::printf("bench gated (%dx%d): %s\n", h, ff, err.c_str());
        return;
    }
    const k::NativeExpertLayout L = k::native_expert_layout(gtype, dtype, h, ff);
    const size_t set_bytes = (size_t) groups * f.bytes;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b / 4 < set_bytes + ((size_t) 64 << 20)) {
        std::printf("bench gated (%dx%d, K2=%d/%d): skipped, %zu MiB free of %zu MiB\n",
                    h, ff, gk2, dk2, free_b >> 20, total_b >> 20);
        return;
    }
    const int rot = (int) std::max<size_t>(1, std::min<size_t>(256 / (size_t) groups + 1, free_b / 4 / set_bytes));
    uint8_t* d_blobs = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_tabs = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr;
    CK(cudaMalloc(&d_blobs, set_bytes * (size_t) rot));
    CK(cudaMalloc(&d_x, (size_t) per * (size_t) h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, h, ff)));
    CK(cudaMalloc(&d_out, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_tabs, (size_t) rot * (size_t) groups * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));

    std::mt19937 rng(0x6a7e000u + (unsigned) gk2);
    std::vector<uint8_t> h_set(set_bytes);
    std::uniform_real_distribution<float> su(0.02f, 0.08f), sv(0.8f, 2.0f);
    const size_t tr = f.bytes - f.tail;
    const int vn[6] = {h, ff, h, ff, ff, h};
    for (int g = 0; g < groups; ++g) {
        uint8_t* bp = h_set.data() + (size_t) g * f.bytes;
        for (size_t i = 0; i < tr; ++i) bp[i] = (uint8_t) rng();
        uint8_t* vp = bp + tr;
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < vn[m]; ++i, vp += 2)
                put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
    }
    for (int r = 0; r < rot; ++r)
        CK(cudaMemcpy(d_blobs + set_bytes * (size_t) r, h_set.data(), set_bytes, cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) per * (size_t) h);
    for (float& v : h_x) v = std::uniform_real_distribution<float>(-2.5f, 2.5f)(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    std::vector<unsigned long long> h_tabs((size_t) rot * (size_t) groups);
    for (int r = 0; r < rot; ++r)
        for (int g = 0; g < groups; ++g)
            h_tabs[(size_t) r * (size_t) groups + (size_t) g] =
                (unsigned long long) (d_blobs + set_bytes * (size_t) r + (size_t) g * f.bytes);
    std::vector<int32_t> h_start((size_t) groups + 1), h_dst((size_t) ne), h_tok((size_t) ne);
    for (int g = 0; g < groups; ++g) {
        h_start[(size_t) g] = g * per;
        for (int j = 0; j < per; ++j) {
            const int idx = g * per + j;
            h_dst[(size_t) idx] = idx;
            h_tok[(size_t) idx] = j;
        }
    }
    h_start[(size_t) groups] = ne;
    const int32_t h_ng = groups;
    CK(cudaMemcpy(d_tabs, h_tabs.data(), h_tabs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, h_start.data(), h_start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &h_ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time = [&](int rotations, int it) {
        auto run = [&](int i) {
            k::PdlScope pdl(true);
            k::exl3_expert_grouped(L, d_tabs + (size_t) (i % rotations) * (size_t) groups,
                                   d_start, d_ng, d_dst, d_tok, groups, ne, d_x, d_scr, d_out, s, 0);
        };
        for (int i = 0; i < 20; ++i) run(i);
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < it; ++i) run(i);
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return 1e3 * ms / it;
    };
    const double warm = time(1, 200), cold = time(rot, 200);
    const double mb = (double) set_bytes / 1e6;
    std::printf("bench gated (%dx%d, K2=%d/%d): %2d experts x %d token%s: warm %.1f us per call (%.0f GB/s), "
                "cold over %.0f MB %.1f us (%.0f GB/s) of %.1f MB weights\n",
                h, ff, gk2, dk2, groups, per, per > 1 ? "s" : "", warm, mb / warm * 1e3, mb * rot, cold, mb / cold * 1e3, mb);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_scr); cudaFree(d_out);
    cudaFree(d_tabs); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("exl3_mul1_bp_parity: no GPU\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));
    int fail = 0;
    if (bench) {
        for (const int k2 : {6, 7})
            for (const auto& [groups, per] : {std::pair<int, int>{10, 1}, {40, 1}, {40, 4}, {32, 6}})
                gpu_bench_gated(k2, k2, 768, 4096, groups, per, s);
        // Adjacent width boundary comparison around nb == 6 (nb=5: 640, nb=6: 768, nb=7: 896, nb=8: 1024, nb=12: 1536, nb=18: 2304)
        for (const int h : {640, 768, 896, 1024, 1536, 2304})
            gpu_bench_gated(6, 6, h, 1024, 40, 1, s);
    } else {
        fail = mul1_band_pair_gpu_check(s);
    }
    CK(cudaStreamDestroy(s));
    if (!bench)
        std::printf(fail ? "exl3_mul1_bp_parity: %d failed\n" : "exl3_mul1_bp_parity: all passed\n", fail);
    return fail ? 1 : 0;
}
