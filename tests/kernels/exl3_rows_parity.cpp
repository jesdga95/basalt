// tests/kernels/exl3_rows_parity.cpp - bit-exact parity for single-band PAIR1 rows kernels:
// exl3_pair_rows_v8_kernel (small-grid multi-rate fallback), exl3_pair_rows_v8_dev_kernel (device-planned),
// and exl3_rows_kernel<0, N, NWARP> (single-rate multi-chunk / strided groups). Covers all 25 PAIR1 rates,
// NWARP = 4/5/8, nb < NWARP (empty warps), NARROW (nc <= 4), WIDE (nc = 5..8), multi-chunk (nc > 8),
// empty groups, negative expert ids, extreme activation scales, double-precision CPU reference, and
// width/position invariance.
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

// A hash of an output as the card wrote it: two builds whose lines match gave the same bits.
template<class V>
unsigned long long out_hash(const V& v) {
    const uint8_t* b = (const uint8_t*) v.data();
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < v.size() * sizeof(v[0]); ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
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

void fill_blob(const k::NativeExpertLayout& lay, int h, int ff, uint8_t* dst, std::mt19937& rng) {
    const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
    const size_t tr = lay.bytes - vec_b;
    for (size_t i = 0; i < tr; ++i) dst[i] = (uint8_t) rng();
    uint8_t* vp = dst + tr;
    const int vn[6] = {h, ff, h, ff, ff, h};
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int m = 0; m < 6; ++m)
        for (int i = 0; i < vn[m]; ++i, vp += 2)
            put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
}

struct CaseSpec {
    const char* name;
    int h;
    int ff;
    std::vector<int> gu_rates;
    std::vector<int> d_rates;
    std::vector<int> counts;
    int grid_groups_dev;   // 0 = full grid, >0 = stride over groups
    bool extreme_scales;
    bool inject_neg_eid;
    bool mixed_w18;    // rates <= 46 use W16, rates >= 48 use W18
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
        const int gw = cs.mixed_w18 ? (gn >= 48 ? 18 : 16) : 16;
        const int dw = cs.mixed_w18 ? (dn >= 48 ? 18 : 16) : 16;
        gu_t[(size_t) g] = pair_type(gn, gw);
        d_t[(size_t) g] = pair_type(dn, dw);
        lays[(size_t) g] = k::exl3_expert_layout(gu_t[(size_t) g], d_t[(size_t) g], cs.h, cs.ff);

        std::vector<uint8_t> hb(lays[(size_t) g].bytes);
        fill_blob(lays[(size_t) g], cs.h, cs.ff, hb.data(), rng);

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

    float *d_x = nullptr, *d_ref = nullptr, *d_v8 = nullptr, *d_dev = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_st = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr,
            *d_eids = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    k::Exl3ExpertDesc* d_descs = nullptr;

    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_ref, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMalloc(&d_v8, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMalloc(&d_dev, (size_t) ne * (size_t) cs.h * 4));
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
    CK(cudaMalloc(&d_eids, (size_t) ne * 4));
    CK(cudaMalloc(&d_descs, (size_t) ng * sizeof(k::Exl3ExpertDesc)));

    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_ref, 0, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMemset(d_v8, 0, (size_t) ne * (size_t) cs.h * 4));
    CK(cudaMemset(d_dev, 0, (size_t) ne * (size_t) cs.h * 4));

    // Reference: single-expert exl3_expert_grouped (exercises exl3_rows_kernel<0, N, NWARP>)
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

    // Bundled v8 dispatch (small grids route to exl3_pair_rows_v8_kernel)
    k::exl3_expert_grouped_v8(cs.h, cs.ff, d_ptr, d_st, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gub.data(),
                              (int) gub.size(), d_di, db.data(), (int) db.size(), ne, d_x, d_scr, d_v8, s, kLim);

    // Device-planned v8_dev dispatch (always routes to exl3_pair_rows_v8_dev_kernel)
    std::vector<k::Exl3ExpertDesc> h_descs((size_t) ng);
    for (int g = 0; g < ng; ++g)
        h_descs[(size_t) g] = k::exl3_expert_desc_pair1(gu_t[(size_t) g], d_t[(size_t) g], cs.h, cs.ff);
    std::vector<int32_t> h_eids((size_t) ne, 0);
    for (int g = 0; g < ng; ++g) {
        const int eid = (cs.inject_neg_eid && g == 0) ? -1 : g;
        for (int e = start[(size_t) g]; e < start[(size_t) g + 1]; ++e) h_eids[(size_t) dst[(size_t) e]] = eid;
    }
    h2d(d_descs, h_descs.data(), (size_t) ng * sizeof(k::Exl3ExpertDesc));
    h2d(d_eids, h_eids.data(), (size_t) ne * 4);
    const bool dev = k::exl3_expert_v8_dev_supported(cs.h, cs.ff);
    if (dev) {
        k::PdlScope pdl(true);
        k::exl3_expert_grouped_v8_dev(cs.h, cs.ff, d_descs, d_eids, d_ptr, d_st, d_ng, d_dst, d_tok, ng, ne, d_x, d_scr,
                                      d_dev, s, cs.grid_groups_dev, kLim);
    }

    std::vector<float> href((size_t) ne * (size_t) cs.h), hv8(href.size()), hdev(href.size());
    CK(cudaMemcpyAsync(href.data(), d_ref, href.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hv8.data(), d_v8, hv8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hdev.data(), d_dev, hdev.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    std::printf("  output hashes: separate %016llx bundled %016llx device-planned %016llx\n", out_hash(href), out_hash(hv8), out_hash(hdev));

    int non_finite = 0;
    for (float v : hv8)
        if (!std::isfinite(v)) ++non_finite;
    for (float v : hdev)
        if (!std::isfinite(v)) ++non_finite;

    const bool ok_v8 = (non_finite == 0) && (std::memcmp(href.data(), hv8.data(), href.size() * 4) == 0);
    bool ok_dev = (non_finite == 0);
    if (!dev) {
    } else if (cs.inject_neg_eid) {
        // Group 0 had expert id -1: skipped rows stay zero, remaining groups match bit-exact.
        const size_t skip_end = (size_t) start[1] * (size_t) cs.h;
        for (size_t i = 0; i < skip_end; ++i)
            if (hdev[i] != 0.f) ok_dev = false;
        if (std::memcmp(href.data() + skip_end, hdev.data() + skip_end, (href.size() - skip_end) * 4) != 0)
            ok_dev = false;
    } else {
        ok_dev = ok_dev && (std::memcmp(href.data(), hdev.data(), href.size() * 4) == 0);
    }
    std::printf("%-34s (%4dx%-4d, %2d grp, %3d ent): v8=%s v8_dev=%s\n", cs.name, cs.h, cs.ff, ng, ne,
                ok_v8 ? "BIT-EXACT" : "FAIL", !dev ? "not built" : ok_dev ? "BIT-EXACT" : "FAIL");

    for (auto* p : blobs) cudaFree(p);
    cudaFree(d_x); cudaFree(d_ref); cudaFree(d_v8); cudaFree(d_dev); cudaFree(d_scr); cudaFree(d_ptr);
    cudaFree(d_st); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_vo); cudaFree(d_do);
    cudaFree(d_gui); cudaFree(d_di); cudaFree(d_eids); cudaFree(d_descs);
    return (ok_v8 && ok_dev) ? 0 : 1;
}

// Verifies exl3_rows_kernel, exl3_pair_rows_v8_kernel (small grid < 512 blks), and exl3_pair_rows_v8_dev_kernel
// against a double-precision CPU reference and checks bit-exact invariance across widths {1, 2, 4, 5, 6, 8, 11}
// and varied token positions.
int check_double_and_invariance(const char* name, int h, int ff, int gu_n, int dn_n, uint32_t seed, cudaStream_t s,
                                int gu_w = 16, int dn_w = 16) {
    constexpr int kMaxT = 11;
    constexpr int kGroups = 7;
    constexpr float kLim = 0.5f;
    std::mt19937 rng(seed);
    const int gt = pair_type(gu_n, gu_w), dt = pair_type(dn_n, dn_w);
    const k::NativeExpertLayout lay = k::exl3_expert_layout(gt, dt, h, ff);
    const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
    const size_t tr = lay.bytes - vec_b;

    std::vector<uint8_t> hb(lay.bytes);
    fill_blob(lay, h, ff, hb.data(), rng);

    std::vector<float> hx((size_t) kMaxT * (size_t) h);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (float& v : hx) v = nd(rng);
    for (int t = 0; t < kMaxT; ++t) hx[(size_t) t * (size_t) h + (size_t) (h / 3)] = 35.f + (float) t;

    std::vector<float> ig((size_t) h * (size_t) ff), iu((size_t) h * (size_t) ff), id((size_t) h * (size_t) ff);
    cpu::stq_dequant_inner(gt, hb.data(), h, ff, ig.data());
    cpu::stq_dequant_inner(gt, hb.data() + lay.up_off, h, ff, iu.data());
    cpu::stq_dequant_inner(dt, hb.data() + lay.down_off, ff, h, id.data());
    const uint8_t* vec = hb.data() + tr;
    std::vector<double> xd(hx.begin(), hx.begin() + h), gg((size_t) ff), uu((size_t) ff), hh((size_t) ff),
        want((size_t) h);
    exl3_reference::matrix_d(ig, vec, vec + 2 * h, h, ff, xd.data(), gg.data());
    exl3_reference::matrix_d(iu, vec + 2 * (h + ff), vec + 2 * (2 * h + ff), h, ff, xd.data(), uu.data());
    for (int r = 0; r < ff; ++r) {
        const double gc = std::min(gg[(size_t) r], (double) kLim);
        const double uc = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
        hh[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
    }
    exl3_reference::matrix_d(id, vec + 4 * (h + ff), vec + 4 * (h + ff) + 2 * ff, ff, h, hh.data(), want.data());

    // Test both v8_dev across all 7 widths in one call AND small-grid v8 rows (ng=3 -> < 512 blks) + single-rate rows.
    const int widths[kGroups] = {1, 2, 4, 5, 6, 8, 11};
    const int pos0[kGroups] = {0, 1, 3, 2, 5, 7, 10};
    std::vector<int32_t> start(kGroups + 1, 0), dst, tok, eids;
    int ne = 0;
    for (int g = 0; g < kGroups; ++g) {
        start[(size_t) g] = ne;
        for (int j = 0; j < widths[g]; ++j) {
            dst.push_back(ne);
            tok.push_back(j == pos0[g] ? 0 : (1 + (j + g) % (kMaxT - 1)));
            eids.push_back(0);
            ++ne;
        }
    }
    start[kGroups] = ne;

    uint8_t* d_blob = nullptr;
    float *d_x = nullptr, *d_out_dev = nullptr, *d_out_rows = nullptr, *d_out_sm = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_st = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_eids = nullptr, *d_idx = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    k::Exl3ExpertDesc* d_desc = nullptr;

    CK(cudaMalloc(&d_blob, lay.bytes));
    CK(cudaMalloc(&d_x, hx.size() * 4));
    CK(cudaMalloc(&d_out_dev, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_out_rows, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_out_sm, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, h, ff)));
    CK(cudaMalloc(&d_ptr, kGroups * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_st, (kGroups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));
    CK(cudaMalloc(&d_eids, (size_t) ne * 4));
    CK(cudaMalloc(&d_idx, kGroups * 4));
    CK(cudaMalloc(&d_vo, kGroups * 4));
    CK(cudaMalloc(&d_do, kGroups * 4));
    CK(cudaMalloc(&d_desc, sizeof(k::Exl3ExpertDesc)));

    std::vector<unsigned long long> ptr(kGroups, (unsigned long long) d_blob);
    std::vector<uint32_t> vo(kGroups, (uint32_t) tr), dn_off(kGroups, (uint32_t) lay.down_off);
    std::vector<int32_t> idx = {0, 1, 2, 3, 4, 5, 6};
    const k::Exl3ExpertDesc desc = k::exl3_expert_desc_pair1(gt, dt, h, ff);
    const int32_t ng_val = kGroups;

    CK(cudaMemcpy(d_blob, hb.data(), lay.bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ptr, ptr.data(), kGroups * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_st, start.data(), (kGroups + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng_val, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_eids, eids.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_idx, idx.data(), kGroups * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vo.data(), kGroups * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, dn_off.data(), kGroups * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_desc, &desc, sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));

    // 1. Device-planned v8_dev across all 7 widths
    const bool dev = k::exl3_expert_v8_dev_supported(h, ff);
    if (dev) {
        k::PdlScope pdl(true);
        k::exl3_expert_grouped_v8_dev(h, ff, d_desc, d_eids, d_ptr, d_st, d_ng, d_dst, d_tok, kGroups, ne, d_x, d_scr,
                                      d_out_dev, s, 0, kLim);
    }
    // 2. Single-rate exl3_rows_kernel striding over all 7 groups (grid_groups = 2)
    k::exl3_expert_grouped(lay, d_ptr, d_st, d_ng, d_dst, d_tok, kGroups, ne, d_x, d_scr, d_out_rows, s, 2, kLim);

    // 3. Small-grid v8 rows fallback (ng = 3 -> <= 480 band-pair blks on 5120x2304, <= 240 on 2560x640)
    // Run groups {0, 4, 6} (widths 1, 6, 11) through exl3_pair_rows_v8_kernel
    const int32_t sm_ng = 3;
    const int32_t sm_g[3] = {0, 4, 6};
    std::vector<int32_t> sm_st(4, 0), sm_dst, sm_tok;
    int sm_ne = 0;
    for (int i = 0; i < 3; ++i) {
        sm_st[(size_t) i] = sm_ne;
        const int g = sm_g[i];
        for (int j = 0; j < widths[g]; ++j) {
            sm_dst.push_back(sm_ne);
            sm_tok.push_back(j == pos0[g] ? 0 : (1 + (j + g) % (kMaxT - 1)));
            ++sm_ne;
        }
    }
    sm_st[3] = sm_ne;
    CK(cudaMemcpy(d_st, sm_st.data(), 4 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &sm_ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, sm_dst.data(), (size_t) sm_ne * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, sm_tok.data(), (size_t) sm_ne * 4, cudaMemcpyHostToDevice));
    const k::Exl3RateBucket gub{gt, 0, 3, lay.up_off};
    const k::Exl3RateBucket db{dt, 0, 3, 0};
    k::exl3_expert_grouped_v8(h, ff, d_ptr, d_st, d_ng, d_dst, d_tok, d_vo, d_do, d_idx, &gub, 1, d_idx, &db, 1, sm_ne,
                              d_x, d_scr, d_out_sm, s, kLim);

    std::vector<float> hdev((size_t) ne * (size_t) h), hrows(hdev.size()), hsm((size_t) sm_ne * (size_t) h);
    CK(cudaMemcpyAsync(hdev.data(), d_out_dev, hdev.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hrows.data(), d_out_rows, hrows.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(hsm.data(), d_out_sm, hsm.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    std::printf("  output hashes: device-planned %016llx rows %016llx short %016llx\n", out_hash(hdev), out_hash(hrows), out_hash(hsm));

    if (!dev) hdev = hrows;   // the one-rate rows alone face the reference and the other widths
    const float* solo = hdev.data();
    double max_abs = 0, num = 0, den = 0, max_rel = 0;
    size_t nonfin = 0;
    for (int i = 0; i < h; ++i) den += std::fabs(want[(size_t) i]);
    const double floor_v = 0.05 * den / (double) h + 1e-30;
    for (int i = 0; i < h; ++i) {
        if (!std::isfinite(solo[i])) { ++nonfin; continue; }
        const double diff = std::fabs((double) solo[i] - want[(size_t) i]);
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / std::max(std::fabs(want[(size_t) i]), floor_v));
        num += diff;
    }
    const double rel = num / (den + 1e-30);
    const bool ok_ref = (nonfin == 0) && (rel < 1e-4) && (max_rel < 1e-3);

    bool ok_inv = (std::memcmp(hdev.data(), hrows.data(), hdev.size() * 4) == 0);
    for (int g = 1; g < kGroups; ++g) {
        const float* row = hdev.data() + (size_t) (start[(size_t) g] + pos0[g]) * (size_t) h;
        if (std::memcmp(solo, row, (size_t) h * 4) != 0) ok_inv = false;
    }
    for (int i = 0; i < 3; ++i) {
        const float* row = hsm.data() + (size_t) (sm_st[(size_t) i] + pos0[sm_g[i]]) * (size_t) h;
        if (std::memcmp(solo, row, (size_t) h * 4) != 0) ok_inv = false;
    }

    std::printf("%-34s (%4dx%-4d vs double): max abs %.3e rel %.3e elem rel %.3e %s | inv: %s\n", name, h, ff, max_abs,
                rel, max_rel, ok_ref ? "ok" : "FAIL", ok_inv ? "BIT-EXACT" : "FAIL");

    cudaFree(d_blob); cudaFree(d_x); cudaFree(d_out_dev); cudaFree(d_out_rows); cudaFree(d_out_sm);
    cudaFree(d_scr); cudaFree(d_ptr); cudaFree(d_st); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_eids); cudaFree(d_idx); cudaFree(d_vo); cudaFree(d_do); cudaFree(d_desc);
    return (ok_ref && ok_inv) ? 0 : 1;
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) return 77;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    std::vector<int> all_25, all_25_rot;
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) all_25.push_back(n);
    for (size_t i = 0; i < all_25.size(); ++i) all_25_rot.push_back(all_25[(i + 9) % all_25.size()]);

    const std::vector<CaseSpec> cases = {
        // DS41 geometry small-grid rows (ng <= 3 -> < 512 band-pair blocks on both GU and Down, NWARP=4/8)
        {"ds41 small-grid low g=3", 5120, 2304, {28, 36, 40}, {34, 38, 42}, {1, 6, 11}, 0, false, false, false},
        {"ds41 small-grid high g=3", 5120, 2304, {46, 56, 64}, {48, 54, 62}, {4, 5, 9}, 0, false, false, false},
        {"ds41 small-grid mixed W18", 5120, 2304, {46, 56, 64}, {48, 54, 62}, {4, 5, 9}, 0, false, false, true},
        {"ds41 small-grid empty+extreme", 5120, 2304, {32, 36, 52}, {36, 48, 64}, {0, 7, 13}, 2, true, false, false},
        {"ds41 single-expert multi-chunk", 5120, 2304, {36}, {48}, {24}, 0, false, false, false},
        // Qwen4 geometry: all 25 rates on v8_dev (NWARP=4/5), empty group, neg expert id, grid striding
        {"qwen4 all-25 v8_dev", 2560, 640, all_25, all_25_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 5, 6, 7, 8, 3, 4, 6, 8, 12, 2, 5, 7, 9, 0}, 0, false, false, false},
        {"qwen4 all-25 mixed W18 v8_dev", 2560, 640, all_25, all_25_rot,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 5, 6, 7, 8, 3, 4, 6, 8, 12, 2, 5, 7, 9, 0}, 0, false, false, true},
        {"qwen4 strided+neg-eid+extreme", 2560, 640, {24, 34, 42, 44, 56, 64}, {64, 56, 44, 42, 34, 24},
         {2, 0, 5, 8, 1, 9}, 3, true, true, false},
        {"qwen4 strided mixed W18", 2560, 640, {24, 34, 42, 44, 56, 64}, {64, 56, 44, 42, 34, 24},
         {2, 0, 5, 8, 1, 9}, 3, true, true, true},
        // Minimal geometry (nb = 1 < NWARP): exercises b0 == b1 empty-warp paths on both NARROW and WIDE
        {"nb<NWARP empty-warps 128x128", 128, 128, {24, 36, 44, 64}, {64, 44, 36, 24}, {1, 4, 5, 9}, 0, true, false,
         false},
        {"nb<NWARP empty-warps mixed W18", 128, 128, {24, 36, 44, 64}, {64, 44, 36, 24}, {1, 4, 5, 9}, 0, true, false,
         true},
        // Odd nb (NWARP = 4 GU, NWARP = 8 Down) small-grid
        {"small-grid 1024x384 NWARP=4/8", 1024, 384, {26, 38, 50, 62}, {62, 50, 38, 26}, {0, 3, 6, 10}, 2, false, false,
         false},
        {"small-grid 1024x384 mixed W18", 1024, 384, {26, 38, 50, 62}, {62, 50, 38, 26}, {0, 3, 6, 10}, 2, false, false,
         true},
    };

    int failures = 0;
    for (size_t i = 0; i < cases.size(); ++i) failures += run_case(cases[i], 300u + (uint32_t) i, s);
    failures += check_double_and_invariance("ds41 KIND=1 n36/n38", 5120, 2304, 36, 38, 400u, s);
    failures += check_double_and_invariance("ds41 KIND=2 n48/n56", 5120, 2304, 48, 56, 401u, s);
    failures += check_double_and_invariance("qwen4 KIND=1 n34/n36", 2560, 640, 34, 36, 402u, s);
    failures += check_double_and_invariance("qwen4 KIND=2 n48/n64", 2560, 640, 48, 64, 403u, s);
    failures += check_double_and_invariance("ds41 W18 n48/n56", 5120, 2304, 48, 56, 404u, s, 18, 18);
    failures += check_double_and_invariance("ds41 mixed n46/n56", 5120, 2304, 46, 56, 405u, s, 16, 18);
    failures += check_double_and_invariance("qwen4 W18 n48/n64", 2560, 640, 48, 64, 406u, s, 18, 18);
    failures += check_double_and_invariance("qwen4 mixed n46/n48", 2560, 640, 46, 48, 407u, s, 16, 18);
    // every other W18 rate through the rows kernels (below sm_90 they share one run-time loop)
    failures += check_double_and_invariance("qwen4 W18 n44/n46", 2560, 640, 44, 46, 408u, s, 18, 18);
    failures += check_double_and_invariance("qwen4 W18 n50/n52", 2560, 640, 50, 52, 409u, s, 18, 18);
    failures += check_double_and_invariance("qwen4 W18 n54/n58", 2560, 640, 54, 58, 410u, s, 18, 18);
    failures += check_double_and_invariance("qwen4 W18 n60/n62", 2560, 640, 60, 62, 411u, s, 18, 18);
    failures += check_double_and_invariance("ds41 W18 n52/n60", 5120, 2304, 52, 60, 412u, s, 18, 18);
    failures += check_double_and_invariance("ds41 W18 n58/n44", 5120, 2304, 58, 44, 413u, s, 18, 18);

    CK(cudaStreamDestroy(s));
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
