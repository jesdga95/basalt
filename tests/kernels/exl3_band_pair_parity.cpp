// tests/kernels/exl3_band_pair_parity.cpp - bit-exact parity for multi-rate PAIR1 band-pair kernels across
// LOW_RATE (N <= 42), FULL (N <= 64), and partitioned mixed KIND=1/KIND=2 dispatches, NWARP = 4/5/8,
// NARROW (nc <= 4), WIDE (nc = 5..8), multi-chunk (nc > 8), empty groups, and extreme activation scales.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;
namespace cpu = basalt::kernels::cpu;

#define CK(e)                                                                                      \
    do {                                                                                           \
        cudaError_t err_ = (e);                                                                    \
        if (err_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

int pair_type(int n, int window = 16) {
    return window == cpu::kStqPairW18Window ? cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2
                                             : cpu::stq_pair_type_from_n(n);
}

void put_f16(uint8_t* p, float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    uint16_t h = 0;
    if (e <= 0) h = (uint16_t) s;
    else if (e >= 31) h = (uint16_t) (s | 0x7c00u);
    else h = (uint16_t) (s | ((uint32_t) e << 10) | (m >> 13));
    std::memcpy(p, &h, 2);
}

struct CaseSpec {
    const char* name;
    int h;
    int ff;
    std::vector<int> gu_rates;
    std::vector<int> d_rates;
    std::vector<int> counts;
    bool extreme_scales;
    bool check_v8_dev;
    int window_mode;   // 0: all W16; 1: mixed W16 <=46 / W18 >=48; 2: all W18
};

int run_case(const CaseSpec& cs, uint32_t seed, cudaStream_t s) {
    constexpr float kLim = 0.5f;
    const int ng = (int) cs.counts.size();
    const int kT = 13;
    std::mt19937 rng(seed);

    std::vector<k::NativeExpertLayout> lays((size_t) ng);
    std::vector<int> gu_t((size_t) ng), d_t((size_t) ng);
    std::vector<uint8_t*> blobs((size_t) ng, nullptr);
    std::vector<unsigned long long> ptr((size_t) ng);
    std::vector<int32_t> start((size_t) ng + 1, 0), dst, tok;
    std::vector<uint32_t> vo((size_t) ng), dn_off((size_t) ng);
    const size_t vec_b = cpu::exl3_vec_bytes(cs.h, cs.ff);

    int ne = 0;
    for (int g = 0; g < ng; ++g) {
        const int gn = cs.gu_rates[(size_t) g % cs.gu_rates.size()];
        const int dn = cs.d_rates[(size_t) g % cs.d_rates.size()];
        const int gw = cs.window_mode == 2 ? 18 : (cs.window_mode == 1 ? (gn >= 48 ? 18 : 16) : 16);
        const int dw = cs.window_mode == 2 ? 18 : (cs.window_mode == 1 ? (dn >= 48 ? 18 : 16) : 16);
        gu_t[(size_t) g] = pair_type(gn, gw);
        d_t[(size_t) g] = pair_type(dn, dw);
        lays[(size_t) g] = k::exl3_expert_layout(gu_t[(size_t) g], d_t[(size_t) g], cs.h, cs.ff);

        std::vector<uint8_t> hb(lays[(size_t) g].bytes);
        const size_t tr = lays[(size_t) g].bytes - vec_b;
        for (size_t i = 0; i < tr; ++i) hb[i] = (uint8_t) rng();
        uint8_t* vp = hb.data() + tr;
        const int vn[6] = {cs.h, cs.ff, cs.h, cs.ff, cs.ff, cs.h};
        std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < vn[m]; ++i, vp += 2)
                put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));

        CK(cudaMalloc(&blobs[(size_t) g], lays[(size_t) g].bytes));
        CK(cudaMemcpy(blobs[(size_t) g], hb.data(), lays[(size_t) g].bytes, cudaMemcpyHostToDevice));
        ptr[(size_t) g] = (unsigned long long) blobs[(size_t) g];
        vo[(size_t) g] = (uint32_t) (lays[(size_t) g].bytes - vec_b);
        dn_off[(size_t) g] = (uint32_t) lays[(size_t) g].down_off;
        start[(size_t) g] = ne;
        for (int j = 0; j < cs.counts[(size_t) g]; ++j) {
            dst.push_back(ne);
            tok.push_back(j % kT);
            ++ne;
        }
    }
    start[(size_t) ng] = ne;

    std::vector<int32_t> gui((size_t) ng), di((size_t) ng);
    std::vector<k::Exl3RateBucket> gub, db;
    std::vector<bool> dg((size_t) ng, false), dd((size_t) ng, false);
    for (int g0 = 0, gp = 0, dp = 0; g0 < ng; ++g0) {
        if (!dg[(size_t) g0]) {
            const int off = gp;
            for (int g = g0; g < ng; ++g)
                if (!dg[(size_t) g] && gu_t[(size_t) g] == gu_t[(size_t) g0]) {
                    dg[(size_t) g] = true;
                    gui[(size_t) gp++] = g;
                }
            gub.push_back({gu_t[(size_t) g0], off, gp - off, lays[(size_t) g0].up_off});
        }
        if (!dd[(size_t) g0]) {
            const int off = dp;
            for (int g = g0; g < ng; ++g)
                if (!dd[(size_t) g] && d_t[(size_t) g] == d_t[(size_t) g0]) {
                    dd[(size_t) g] = true;
                    di[(size_t) dp++] = g;
                }
            db.push_back({d_t[(size_t) g0], off, dp - off, 0});
        }
    }

    std::vector<float> hx((size_t) kT * (size_t) cs.h);
    std::uniform_real_distribution<float> ux(-1.f, 1.f);
    for (int t = 0; t < kT; ++t) {
        for (int i = 0; i < cs.h; ++i) {
            float v = ux(rng);
            if (cs.extreme_scales) {
                if (t == 0) v = 0.f;
                else if (t == 1) v *= 1e-35f;
                else if (t == 2) v *= 1e-28f;
                else if (t == 3) v *= 1e18f;
                else if (t == 4) v *= 1e24f;
            }
            hx[(size_t) t * (size_t) cs.h + (size_t) i] = v;
        }
    }

    float *d_x = nullptr, *d_ref = nullptr, *d_v8 = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_st = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_ref, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMalloc(&d_v8, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, cs.h, cs.ff)));
    CK(cudaMalloc(&d_ptr, (size_t) ng * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_st, (size_t) (ng + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));
    CK(cudaMalloc(&d_vo, (size_t) ng * 4));
    CK(cudaMalloc(&d_do, (size_t) ng * 4));
    CK(cudaMalloc(&d_gui, (size_t) ng * 4));
    CK(cudaMalloc(&d_di, (size_t) ng * 4));

    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ref, 0, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMemset(d_v8, 0, (size_t) ne * (size_t) cs.h * 4));

    for (int g = 0; g < ng; ++g) {
        const int cnt = start[(size_t) g + 1] - start[(size_t) g];
        if (cnt <= 0) continue;
        const int32_t st1[2] = {0, cnt}, ng1 = 1;
        CK(cudaMemcpy(d_ptr, &ptr[(size_t) g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st, st1, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &ng1, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, dst.data() + start[(size_t) g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok.data() + start[(size_t) g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        k::exl3_expert_grouped(lays[(size_t) g], d_ptr, d_st, d_ng, d_dst, d_tok, 1, cnt, d_x, d_scr, d_ref, s, 1, kLim);
    }

    auto h2d = [](void* d, const void* h, size_t n) { CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); };
    h2d(d_ptr, ptr.data(), (size_t) ng * sizeof(unsigned long long));
    h2d(d_st, start.data(), (size_t) (ng + 1) * 4);
    h2d(d_ng, &ng, 4);
    h2d(d_dst, dst.data(), (size_t) ne * 4);
    h2d(d_tok, tok.data(), (size_t) ne * 4);
    h2d(d_vo, vo.data(), (size_t) ng * 4);
    h2d(d_do, dn_off.data(), (size_t) ng * 4);
    h2d(d_gui, gui.data(), (size_t) ng * 4);
    h2d(d_di, di.data(), (size_t) ng * 4);

    k::exl3_expert_grouped_v8(cs.h, cs.ff, d_ptr, d_st, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gub.data(),
                              (int) gub.size(), d_di, db.data(), (int) db.size(), ne, d_x, d_scr, d_v8, s, kLim);

    std::vector<float> href((size_t) ne * (size_t) cs.h), hv8((size_t) ne * (size_t) cs.h);
    CK(cudaMemcpyAsync(href.data(), d_ref, href.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hv8.data(), d_v8, hv8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    int non_finite = 0;
    for (float v : hv8)
        if (!std::isfinite(v)) ++non_finite;
    const bool ok_v8 = (non_finite == 0) && (std::memcmp(href.data(), hv8.data(), href.size() * 4) == 0);
    std::printf("%-36s (%4dx%-4d, %2d grp, %3d ent): %s\n", cs.name, cs.h, cs.ff, ng, ne,
                ok_v8 ? "BIT-EXACT ok" : "DIFFER FAIL");

    bool ok_dev = true;
    if (cs.check_v8_dev && k::exl3_expert_v8_dev_supported(cs.h, cs.ff)) {
        std::vector<k::Exl3ExpertDesc> h_descs((size_t) ng);
        for (int g = 0; g < ng; ++g)
            h_descs[(size_t) g] = k::exl3_expert_desc_pair1(gu_t[(size_t) g], d_t[(size_t) g], cs.h, cs.ff);
        std::vector<int32_t> h_eids((size_t) ne, 0);
        for (int g = 0; g < ng; ++g)
            for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) h_eids[(size_t) dst[(size_t) e]] = g;
        k::Exl3ExpertDesc* d_descs = nullptr;
        int32_t* d_eids = nullptr;
        float* d_dev = nullptr;
        CK(cudaMalloc(&d_descs, (size_t) ng * sizeof(k::Exl3ExpertDesc)));
        CK(cudaMalloc(&d_eids, (size_t) ne * 4));
        CK(cudaMalloc(&d_dev, href.size() * 4));
        h2d(d_descs, h_descs.data(), (size_t) ng * sizeof(k::Exl3ExpertDesc));
        h2d(d_eids, h_eids.data(), (size_t) ne * 4);
        CK(cudaMemset(d_dev, 0, href.size() * 4));
        {
            k::PdlScope pdl(true);
            k::exl3_expert_grouped_v8_dev(cs.h, cs.ff, d_descs, d_eids, d_ptr, d_st, d_ng, d_dst, d_tok, ng, ne, d_x,
                                          d_scr, d_dev, s, 0, kLim);
        }
        std::vector<float> hdev(href.size());
        CK(cudaMemcpyAsync(hdev.data(), d_dev, hdev.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        ok_dev = std::memcmp(href.data(), hdev.data(), href.size() * 4) == 0;
        std::printf("%-36s (%4dx%-4d, v8_dev):       %s\n", cs.name, cs.h, cs.ff,
                    ok_dev ? "BIT-EXACT ok" : "DIFFER FAIL");
        cudaFree(d_descs);
        cudaFree(d_eids);
        cudaFree(d_dev);
    }

    for (auto* p : blobs) cudaFree(p);
    cudaFree(d_x); cudaFree(d_ref); cudaFree(d_v8); cudaFree(d_scr); cudaFree(d_ptr);
    cudaFree(d_st); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_gui); cudaFree(d_di);
    return (ok_v8 && ok_dev) ? 0 : 1;
}

// Verifies 5120x2304 (NWARP=4 GU, NWARP=8 Down) against double-precision CPU reference AND bit-exact invariance
// across window widths nc = 1, 2, 4, 5, 6, 8, 11 and token positions for both LOW_RATE (N<=42) and FULL (N<=64).
int check_double_and_invariance(const char* name, int gu_n, int dn_n, uint32_t seed, cudaStream_t s,
                                int gu_w = 16, int dn_w = 16) {
    constexpr int H = 5120, FF = 2304, kMaxT = 11, kGroups = 8;
    constexpr float kLim = 0.5f;
    std::mt19937 rng(seed);
    const int gt = pair_type(gu_n, gu_w), dt = pair_type(dn_n, dn_w);
    const k::NativeExpertLayout lay = k::exl3_expert_layout(gt, dt, H, FF);
    const size_t vec_b = cpu::exl3_vec_bytes(H, FF);

    std::vector<uint8_t> hb(lay.bytes);
    const size_t tr = lay.bytes - vec_b;
    for (size_t i = 0; i < tr; ++i) hb[i] = (uint8_t) rng();
    uint8_t* vp = hb.data() + tr;
    const int vn[6] = {H, FF, H, FF, FF, H};
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < vn[m]; ++i, vp += 2)
            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));

    std::vector<float> hx((size_t) kMaxT * H);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : hx) v = nd(rng);
    for (int t = 0; t < kMaxT; ++t) hx[(size_t) t * H + 700] = 40.f + (float) t;

    // Double-precision CPU reference for token 0
    std::vector<float> ig((size_t) H * FF), iu((size_t) H * FF), id((size_t) H * FF);
    cpu::stq_dequant_inner(gt, hb.data(), H, FF, ig.data());
    cpu::stq_dequant_inner(gt, hb.data() + lay.up_off, H, FF, iu.data());
    cpu::stq_dequant_inner(dt, hb.data() + lay.down_off, FF, H, id.data());
    const uint8_t* vec = hb.data() + tr;
    std::vector<double> xd(hx.begin(), hx.begin() + H), gg(FF), uu(FF), hh(FF), want(H);
    exl3_reference::matrix_d(ig, vec, vec + 2 * H, H, FF, xd.data(), gg.data());
    exl3_reference::matrix_d(iu, vec + 2 * (H + FF), vec + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
    for (int r = 0; r < FF; ++r) {
        const double gc = std::min(gg[(size_t) r], (double) kLim);
        const double uc = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
        hh[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
    }
    exl3_reference::matrix_d(id, vec + 4 * (H + FF), vec + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data());

    // Build 8 identical-blob groups with widths {1, 2, 4, 5, 6, 8, 11, 6} placing token 0 at varied positions
    // (total_groups = 8 ensures band-pair grid >= 512 blocks on both GU and Down).
    const int widths[kGroups] = {1, 2, 4, 5, 6, 8, 11, 6};
    const int pos0[kGroups] = {0, 1, 3, 2, 5, 7, 10, 0};
    std::vector<int32_t> start(kGroups + 1, 0), dst, tok, idx(kGroups);
    std::vector<uint32_t> vo(kGroups, (uint32_t) tr), dn_off(kGroups, (uint32_t) lay.down_off);
    int ne = 0;
    for (int g = 0; g < kGroups; ++g) {
        idx[(size_t) g] = g;
        start[(size_t) g] = ne;
        for (int j = 0; j < widths[g]; ++j) {
            dst.push_back(ne);
            tok.push_back(j == pos0[g] ? 0 : (1 + (j + g) % (kMaxT - 1)));
            ++ne;
        }
    }
    start[kGroups] = ne;

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_st = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_idx = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_blob, lay.bytes));
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_out, (size_t) ne * H * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, H, FF)));
    CK(cudaMalloc(&d_ptr, kGroups * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_st, (kGroups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));
    CK(cudaMalloc(&d_vo, kGroups * 4));
    CK(cudaMalloc(&d_do, kGroups * 4));
    CK(cudaMalloc(&d_idx, kGroups * 4));

    std::vector<unsigned long long> ptr(kGroups, (unsigned long long) d_blob);
    const int32_t ng_val = kGroups;
    CK(cudaMemcpy(d_blob, hb.data(), lay.bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out, 0, (size_t) ne * H * 4));
    CK(cudaMemcpy(d_ptr, ptr.data(), kGroups * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_st, start.data(), (kGroups + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng_val, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vo.data(), kGroups * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, dn_off.data(), kGroups * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx, idx.data(), kGroups * 4, cudaMemcpyHostToDevice));

    const k::Exl3RateBucket gub{gt, 0, kGroups, lay.up_off};
    const k::Exl3RateBucket db{dt, 0, kGroups, 0};
    k::exl3_expert_grouped_v8(H, FF, d_ptr, d_st, d_ng, d_dst, d_tok, d_vo, d_do, d_idx, &gub, 1, d_idx, &db, 1, ne,
                              d_x, d_scr, d_out, s, kLim);
    std::vector<float> hout((size_t) ne * H);
    CK(cudaMemcpyAsync(hout.data(), d_out, hout.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    // Check double-precision CPU reference on group 0 (solo token 0)
    const float* solo = hout.data();
    double max_abs = 0, num = 0, den = 0, max_rel = 0;
    size_t nonfin = 0;
    for (int i = 0; i < H; ++i) den += std::fabs(want[(size_t) i]);
    const double floor_v = 0.05 * den / (double) H + 1e-30;
    for (int i = 0; i < H; ++i) {
        if (!std::isfinite(solo[i])) { ++nonfin; continue; }
        const double diff = std::fabs((double) solo[i] - want[(size_t) i]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / std::max(std::fabs(want[(size_t) i]), floor_v));
        num += diff;
    }
    const double rel = num / (den + 1e-30);
    const bool ok_ref = (nonfin == 0) && (rel < 1e-4) && (max_rel < 1e-3);

    // Check bit-exact invariance across widths {1, 2, 4, 5, 6, 8, 11} and token positions
    bool ok_inv = true;
    for (int g = 1; g < kGroups; ++g) {
        const float* row = hout.data() + (size_t) (start[(size_t) g] + pos0[g]) * H;
        if (std::memcmp(solo, row, (size_t) H * 4) != 0) ok_inv = false;
    }
    std::printf("%-36s (5120x2304 vs double): max abs %.3e rel %.3e elem rel %.3e %s | width/pos inv: %s\n", name,
                max_abs, rel, max_rel, ok_ref ? "ok" : "FAIL", ok_inv ? "BIT-EXACT ok" : "DIFFER FAIL");

    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_out); cudaFree(d_scr); cudaFree(d_ptr);
    cudaFree(d_st); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_idx);
    return (ok_ref && ok_inv) ? 0 : 1;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return 77;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    const std::vector<int> all_low = {16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 40, 42};
    const std::vector<int> all_low_rot = {32, 34, 36, 38, 40, 42, 16, 18, 20, 22, 24, 26, 28, 30};
    std::vector<int> all_25, all_25_rot, all_18, all_18_rot;
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) all_25.push_back(n);
    for (size_t i = 0; i < all_25.size(); ++i) all_25_rot.push_back(all_25[(i + 7) % all_25.size()]);
    for (int n = cpu::kStqPairW18MinN; n <= cpu::kStqPairW18MaxN; n += 2) all_18.push_back(n);
    for (size_t i = 0; i < all_18.size(); ++i) all_18_rot.push_back(all_18[(i + 5) % all_18.size()]);

    const std::vector<CaseSpec> cases = {
        // LOW_RATE (max_n <= 42) at 5120x2304 (nb = 40 -> NWARP=4, nb = 18 -> NWARP=8), NARROW + WIDE + multi-chunk + empty
        {"low-rate 5120x2304 all-14", 5120, 2304, all_low, all_low_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 2, 5, 8, 0}, false, true, false},
        // Extreme activation scales (zero, 1e-35, 1e-28, 1e18, 1e24) on LOW_RATE NWARP=4/8
        {"low-rate extreme scales", 5120, 2304, {28, 30, 34, 36, 38, 40, 42}, {42, 38, 36, 34, 30, 28, 24},
         {5, 6, 7, 8, 1, 4, 9}, true, false, false},
        // FULL / mixed (all 25 rates up to N=64) at 5120x2304: split_mixed=true (14 KIND=1 + 11 KIND=2 -> both band-pair)
        {"mixed-25 split bp+bp 5120x2304", 5120, 2304, all_25, all_25_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 5, 6, 7, 8, 3, 4, 6, 8, 11, 2, 5, 7, 9}, false, false, false},
        // Mixed split_mixed=true with 1 high-rate expert (band-pair LOW_RATE + rows_v8 fallback) + empty group
        {"mixed split bp+rows 5120x2304", 5120, 2304,
         {32, 34, 36, 38, 40, 42, 36, 38, 48}, {34, 36, 38, 40, 42, 32, 36, 38, 56},
         {0, 1, 4, 5, 6, 8, 11, 2, 7}, false, false, false},
        // Mixed split_mixed=false (2 KIND=1 + 8 KIND=2 -> single fused FULL launch)
        {"mixed fused FULL 5120x2304", 5120, 2304,
         {36, 38, 44, 46, 48, 52, 54, 56, 60, 64}, {34, 40, 48, 52, 54, 56, 60, 64, 44, 46},
         {2, 6, 1, 5, 8, 3, 7, 4, 9, 6}, false, false, false},
        // Small-grid boundary (288/320 blocks: band-pair on <=36-SM cards, rows fallback on high-SM cards) at 5120x2304 (NWARP=4/6)
        {"rows/bp boundary 5120x2304 NWARP=4/6", 5120, 2304, {34, 38}, {36, 42},
         {3, 7}, false, false, false},
        // Single-group rows fallback (144/160 blocks < 192 floor on every GPU) at 5120x2304 (exercises rows_v8<4> and <6>)
        {"rows-fallback 1grp 5120x2304 NWARP=4/6", 5120, 2304, {38}, {50},
         {4}, false, false, false},
        // LOW_RATE at 2560x640 (nb = 20 -> NWARP=4, nb = 5 -> NWARP=5)
        {"low-rate 2560x640 NWARP=4/5", 2560, 640, all_low, all_low_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 2, 6, 4, 8, 1, 5, 3, 7, 2, 6, 4, 8, 1, 5}, false, true, false},
        // LOW_RATE at 1024x384 (nb = 8 -> NWARP=4, nb = 3 -> NWARP=8)
        {"low-rate 1024x384 NWARP=4/8", 1024, 384, all_low, all_low_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 6, 2, 7, 3, 8, 4, 5, 1, 2, 6, 8, 3, 5}, false, true, false},
        // Optimized W18 band-pair: all 11 rates and mixed W16 (<=46) / W18 (>=48) batches, large grids (v8 + v8_dev).
        {"all-W18 band-pair 5120x2304", 5120, 2304, all_18, all_18_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 6, 2, 5, 8}, false, true, 2},
        {"mixed W16/W18 band-pair 5120x2304", 5120, 2304, all_25, all_25_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 6, 2, 5, 8, 3, 7, 2, 9, 4, 6, 1, 5, 8}, false, true, 1},
        {"all-W18 band-pair 2560x640", 2560, 640, all_18, all_18_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 6, 2, 5, 8}, false, true, 2},
        {"mixed W16/W18 band-pair 2560x640", 2560, 640, all_25, all_25_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 4, 6, 2, 5, 8, 3, 7, 2, 9, 4, 6, 1, 5, 8}, false, true, 1},
    };

    int failures = 0;
    for (size_t i = 0; i < cases.size(); ++i) failures += run_case(cases[i], 100u + (uint32_t) i, s);
    failures += check_double_and_invariance("low-rate n36/n38 5120x2304", 36, 38, 200u, s);
    failures += check_double_and_invariance("full n48/n56 5120x2304", 48, 56, 201u, s);
    failures += check_double_and_invariance("W18 n48/n56 5120x2304", 48, 56, 202u, s, 18, 18);
    failures += check_double_and_invariance("mixed n46/n48 5120x2304", 46, 48, 203u, s, 16, 18);
    CK(cudaStreamDestroy(s));
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
