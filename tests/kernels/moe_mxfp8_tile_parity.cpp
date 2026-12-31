// tests/kernels/moe_mxfp8_tile_parity.cpp - moe_ffn.hpp's tensor-core decode tiles on MXFP8 experts (type 46: per 128
// values four UE8M0 scales of 32, then 128 E4M3 codes; blob [gate | up | down], no tail) at the Qwen4-35B-A3B geometry
// (hidden 2048, expert width 512, 256 experts, 8 used), on random codes and activations.
//
//   - gate_up_tile (W8A16): h against double precision with the activations rounded to bf16 as the kernels read them,
//     within the bf16 rounding of h, and bitwise against the expert_tile.cuh layout kernels across all pair bands.
//   - down_tile: against double precision on the kernel's own bf16 h, and bitwise against down_layout across all bands.
//   - a pair's h and y are bitwise the same alone and in windows of 2, 3, 4, 8, 31, 64 and 128 rows (every tile shape),
//     with experts spread over all 256 and crowded on 12, and under PdlScope(true) and PdlScope(true, true).
//   - empty plans (*n_groups == 0 with p.pairs > 0) across all bands, plain and under PdlScope(true), leave h and y
//     untouched without hanging or out-of-bounds reads.
//   - TP shard width F = 256: accuracy vs double precision, width invariance across all gate/up bands, and PDL parity.
//   - two calls over disjoint halves of the groups (the host-planned windows' VRAM and PCIe groups) write the same rows
//     as one call over all of them.
//   - a microbench line per window size comparing TMA tile vs expert_tile.cuh layout: us/call and expert weight GB/s.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;

namespace {
constexpr int H = 2048, F = 512, E = 256, K = 8;
std::mt19937 rng(23);
int fails = 0;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down_(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

double e4m3(unsigned c) {
    const double s = (c & 0x80) ? -1.0 : 1.0;
    const unsigned e = (c >> 3) & 15, m = c & 7;
    return s * (e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, (int) e - 7));
}

// a random MXFP8 matrix of rows x cols in type-46 rows: 132 bytes per 128 values
struct Mat {
    int rows, cols;
    std::vector<uint8_t> bytes;
    double at(int r, int c) const {
        const uint8_t* blk = &bytes[((size_t) r * (cols / 128) + c / 128) * 132];
        return e4m3(blk[4 + c % 128]) * std::ldexp(1.0, (int) blk[(c % 128) / 32] - 127);
    }
};
Mat random_mat(int rows, int cols) {
    Mat m{rows, cols, std::vector<uint8_t>((size_t) rows * (cols / 128) * 132)};
    for (size_t b = 0; b < m.bytes.size() / 132; ++b) {
        uint8_t* blk = &m.bytes[b * 132];
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (116 + rng() % 4);   // 2^-11 .. 2^-8: weights up to ~0.9
        for (int i = 4; i < 132; ++i) blk[i] = (uint8_t) ((rng() % 0x7F) | (rng() & 0x80));   // never the NaN codes
    }
    return m;
}

struct Stat {
    double max_abs = 0, sum_sq = 0, sum_ref = 0;
    int non_finite = 0;
    void add(double got, double ref) {
        if (!std::isfinite(got) || !std::isfinite(ref)) {
            ++non_finite;
            return;
        }
        const double d = std::fabs(got - ref);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
        sum_ref += ref * ref;
    }
};

bool report(const char* what, const char* vs, const Stat& s, double tol, double ref_max, bool verbose = true) {
    const double rel = s.max_abs / std::max(ref_max, 1e-30);
    const bool ok = s.non_finite == 0 && std::isfinite(s.max_abs) && std::isfinite(s.sum_sq) &&
                    std::isfinite(s.sum_ref) && std::isfinite(ref_max) && std::isfinite(rel) && rel <= tol;
    if (verbose) {
        std::printf("  %-14s vs %-30s max abs %.3e  max rel to max|ref| %.3e  rms rel %.3e  non_finite %d  %s\n",
                    what, vs, s.max_abs, rel, std::sqrt(s.sum_sq / std::max(s.sum_ref, 1e-30)), s.non_finite,
                    ok ? "ok" : "FAIL");
    }
    fails += ok ? 0 : 1;
    return ok;
}

float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const size_t mat_gu = (size_t) F * (H / 128) * 132, mat_d = (size_t) H * (F / 128) * 132;
    const size_t blob = 2 * mat_gu + mat_d;
    std::printf("MXFP8 expert tiles: hidden %d, expert width %d, %d experts, %d used; blob %zu bytes\n", H, F, E, K, blob);
    if (blob != 3244032) { std::printf("blob size FAIL\n"); return 1; }
    {   // negative self-check: NaN / Inf must fail report() rather than failing open
        Stat s_nan, s_inf;
        s_nan.add(1.0, 1.0);
        s_nan.add(std::numeric_limits<double>::quiet_NaN(), 1.0);
        s_inf.add(std::numeric_limits<double>::infinity(), 1.0);
        const int before = fails;
        const bool nan_ok = report("nan_guard", "self-check", s_nan, 1e-2, 1.0, false);
        const bool inf_ok = report("inf_guard", "self-check", s_inf, 1e-2, 1.0, false);
        const bool guard_pass =
            !nan_ok && !inf_ok && fails == before + 2 && s_nan.non_finite == 1 && s_inf.non_finite == 1;
        fails = before + (guard_pass ? 0 : 1);
        std::printf("  Stat non-finite guard (NaN/Inf): %s\n", guard_pass ? "ok" : "FAIL");
    }

    std::vector<uint8_t> hexperts((size_t) E * blob, 0);
    std::vector<Mat> gate, upm, dn;
    for (int e = 0; e < E; ++e) {
        gate.push_back(random_mat(F, H)); upm.push_back(random_mat(F, H)); dn.push_back(random_mat(H, F));
        uint8_t* b = &hexperts[(size_t) e * blob];
        std::memcpy(b, gate[e].bytes.data(), mat_gu);
        std::memcpy(b + mat_gu, upm[e].bytes.data(), mat_gu);
        std::memcpy(b + 2 * mat_gu, dn[e].bytes.data(), mat_d);
    }
    uint8_t* dexp = up(hexperts);
    moe::Experts ex{dexp, blob, E, H, F};
    ex.type = 46;

    std::vector<unsigned long long> tb(E);
    for (int e = 0; e < E; ++e) tb[(size_t) e] = (unsigned long long) (uintptr_t) (dexp + (size_t) e * blob);
    unsigned long long* dtb = up(tb);
    const int RW = 128, PW = RW * K;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gx((size_t) RW * H);
    for (float& v : gx) v = 0.05f * nd(rng);
    for (int t = 0; t < RW; ++t) gx[(size_t) t * H + rng() % H] *= 12.0f;   // a few outliers, as real activations have
    float* dgx = up(gx);
    uint16_t *xh, *th; float* ty; unsigned long long* tptr; int32_t *tst, *tng, *tdst, *ttok;
    CK(cudaMalloc(&xh, (size_t) RW * H * 2)); CK(cudaMalloc(&th, (size_t) PW * F * 2)); CK(cudaMalloc(&ty, (size_t) PW * H * 4));
    CK(cudaMalloc(&tptr, (size_t) PW * 8)); CK(cudaMalloc(&tst, (size_t) (PW + 2) * 4)); CK(cudaMalloc(&tng, 4));
    CK(cudaMalloc(&tdst, (size_t) PW * 4)); CK(cudaMalloc(&ttok, (size_t) PW * 4));

    // rows t0 .. t0 + n of gx with the choices gi: y [n * K][H], h by pair [n * K][ff]
    auto run_for = [&](const moe::Experts& ex_cur, const unsigned long long* dtb_cur, int ff_cur, int t0, int n,
                       const std::vector<int32_t>& gi, std::vector<float>& y, std::vector<float>& hp,
                       bool use_pdl = false, bool first_plain = false) {
        int32_t* dgi = up(gi);
        CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
        CK(cudaMemsetAsync(th, 0, (size_t) n * K * ff_cur * 2, nullptr));
        CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
        CK(cudaMemsetAsync(tng, 0, 4, nullptr));
        basalt::kernels::moe_plan(dgi, n, K, E, dtb_cur, tptr, tst, tng, tdst, ttok, nullptr);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
        {
            basalt::kernels::PdlScope ps(use_pdl, first_plain);
            moe::gate_up_tile(ex_cur, tp, dgx + (size_t) t0 * H, n, xh, th, nullptr);
            moe::down_tile(ex_cur, tp, th, ty, nullptr);
        }
        CK(cudaDeviceSynchronize());
        y = down_(ty, (size_t) n * K * H);
        const auto h16 = down_(th, (size_t) n * K * ff_cur);
        const auto dst = down_(tdst, (size_t) n * K);
        hp.assign((size_t) n * K * ff_cur, 0.0f);
        for (int en = 0; en < n * K; ++en)
            for (int r = 0; r < ff_cur; ++r)
                hp[(size_t) dst[(size_t) en] * ff_cur + r] = bf(h16[(size_t) en * ff_cur + basalt::kernels::xt::xh_pos(r)]);
        cudaFree(dgi);
    };
    auto run = [&](int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y, std::vector<float>& hp) {
        run_for(ex, dtb, F, t0, n, gi, y, hp);
    };
    auto choices = [&](int n, int spread) {
        std::vector<int32_t> gi((size_t) n * K);
        for (int t = 0; t < n; ++t) {
            std::vector<int> all(E);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.begin() + spread, rng);
            for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[(size_t) k];
        }
        return gi;
    };

    std::printf("tile gate_up and down (bf16 activations, tensor cores):\n");
    {   // accuracy: 12 rows against double with the activations rounded to bf16
        const int n = 12;
        const auto gi = choices(n, E);
        std::vector<float> y, hp;
        run(0, n, gi, y, hp);
        Stat sh, sy;
        double hmax = 0, ymax = 0;
        for (int p = 0; p < n * K; p += 3) {
            const int t = p / K, e = gi[(size_t) p];
            std::vector<double> xr(H);
            for (int c = 0; c < H; ++c) xr[(size_t) c] = __bfloat162float(__float2bfloat16_rn(gx[(size_t) t * H + c]));
            for (int r = 0; r < F; ++r) {
                double g = 0, u = 0;
                for (int c = 0; c < H; ++c) {
                    g += gate[e].at(r, c) * xr[(size_t) c];
                    u += upm[e].at(r, c) * xr[(size_t) c];
                }
                const double ref = g / (1 + std::exp(-g)) * u;
                hmax = std::max(hmax, std::fabs(ref));
                sh.add(hp[(size_t) p * F + r], ref);
            }
            for (int c = 0; c < H; c += 3) {
                double a = 0;
                for (int r = 0; r < F; ++r) a += dn[e].at(c, r) * hp[(size_t) p * F + r];
                ymax = std::max(ymax, std::fabs(a));
                sy.add(y[(size_t) p * H + c], a);
            }
        }
        report("gate_up_tile", "double, bf16 activations", sh, 8e-3, hmax);   // h is stored as bf16: 2^-9 of its value
        report("down_tile", "double, the kernel's bf16 h", sy, 1e-4, ymax);
    }
    {   // invariance: row 5 alone, then inside windows covering every TMA band transition
        int bad = 0;
        for (const int spread : {E, 12}) {
            const auto all = choices(RW, spread);
            std::vector<float> y1, h1;
            run(5, 1, std::vector<int32_t>(all.begin() + 5 * K, all.begin() + 6 * K), y1, h1);
            for (const auto& [t0, n] : {std::pair<int, int>{4, 2}, {3, 3}, {2, 4}, {2, 8}, {0, 31}, {0, 64}, {0, 128}}) {
                std::vector<float> yy, hh;
                run(t0, n, std::vector<int32_t>(all.begin() + (size_t) t0 * K, all.begin() + (size_t) (t0 + n) * K), yy, hh);
                const int row = 5 - t0;
                const bool same = !std::memcmp(&yy[(size_t) row * K * H], y1.data(), (size_t) K * H * 4) &&
                                  !std::memcmp(&hh[(size_t) row * K * F], h1.data(), (size_t) K * F * 4);
                std::printf("  experts from %3d, window of %3d rows, token at row %d: h and y %s\n", spread, n, row,
                            same ? "bitwise equal" : "DIFFER");
                bad += !same;
            }
        }
        fails += bad != 0;
    }
    const auto L_mx = basalt::kernels::native_expert_layout(46, 46, H, F);
    {   // bitwise parity against replaced expert_tile.cuh kernels (gate_up_layout / down_layout) across all pair bands
        std::printf("tile (TMA) vs replaced expert_tile.cuh (layout) across all pair bands:\n");
        int bad_ref = 0;
        for (const int n : {1, 2, 3, 4, 5, 16, 31, 64, 128}) {
            const auto gi = choices(n, E);
            int32_t* dgi = up(gi);
            basalt::kernels::moe_plan(dgi, n, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
            CK(cudaMemset(th, 0, (size_t) n * K * F * 2));
            CK(cudaMemset(ty, 0, (size_t) n * K * H * 4));
            moe::gate_up_tile(ex, tp, dgx, n, xh, th, nullptr);
            moe::down_tile(ex, tp, th, ty, nullptr);
            CK(cudaDeviceSynchronize());
            const auto h_tma = down_(th, (size_t) n * K * F);
            const auto y_tma = down_(ty, (size_t) n * K * H);

            CK(cudaMemset(th, 0, (size_t) n * K * F * 2));
            CK(cudaMemset(ty, 0, (size_t) n * K * H * 4));
            moe::rows_xh(L_mx, dgx, n, xh, nullptr, nullptr, 0, nullptr);
            moe::gate_up_layout(L_mx, E, tp, xh, th, nullptr);
            moe::down_layout(L_mx, E, tp, th, ty, nullptr);
            CK(cudaDeviceSynchronize());
            const auto h_ref = down_(th, (size_t) n * K * F);
            const auto y_ref = down_(ty, (size_t) n * K * H);
            const bool same_h = !std::memcmp(h_tma.data(), h_ref.data(), h_tma.size() * 2);
            const bool same_y = !std::memcmp(y_tma.data(), y_ref.data(), y_tma.size() * 4);
            double max_dy = 0.0, max_ry = 0.0;
            for (size_t i = 0; i < y_tma.size(); ++i) {
                max_dy = std::max(max_dy, (double) std::fabs(y_tma[i] - y_ref[i]));
                max_ry = std::max(max_ry, (double) std::fabs(y_ref[i]));
            }
            std::printf("  %3d rows (%4d pairs): h %s, y %s (max abs %.3e rel %.3e)\n", n, n * K,
                        same_h ? "bitwise equal" : "DIFFER", same_y ? "bitwise equal" : "DIFFER", max_dy,
                        max_dy / std::max(max_ry, 1e-30));
            bad_ref += !(same_h && same_y);
            cudaFree(dgi);
        }
        fails += bad_ref != 0;
    }
    int dev = 0, integrated = 0, sms = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
    const bool is_compact = integrated != 0 && sms > 0 && sms <= 64;
    const auto skips_rows = [&](int n) { return !is_compact && n * K <= 24; };
    {   // PDL parity: PdlScope(true) and PdlScope(true, true) must match plain bit for bit with exact pdl_count()
        std::printf("tile PDL parity (F=512, PdlScope(true) and PdlScope(true, true) vs plain):\n");
        int bad_pdl = 0;
        for (const int spread : {E, 12}) {
            const auto all = choices(RW, spread);
            for (const int n : {1, 2, 3, 4, 8, 31, 64, 128}) {
                const std::vector<int32_t> gi(all.begin(), all.begin() + (size_t) n * K);
                std::vector<float> y_plain, h_plain, y_pdl, h_pdl, y_fp, h_fp;
                run_for(ex, dtb, F, 0, n, gi, y_plain, h_plain, false, false);
                basalt::kernels::pdl_count() = 0;
                run_for(ex, dtb, F, 0, n, gi, y_pdl, h_pdl, true, false);
                const long c_pdl = basalt::kernels::pdl_count();
                basalt::kernels::pdl_count() = 0;
                run_for(ex, dtb, F, 0, n, gi, y_fp, h_fp, true, true);
                const long c_fp = basalt::kernels::pdl_count();
                const long exp_pdl = skips_rows(n) ? 2 : 3;
                const long exp_fp = exp_pdl - 1;
                const bool eq_pdl = c_pdl == exp_pdl && !std::memcmp(y_pdl.data(), y_plain.data(), y_pdl.size() * 4) &&
                                    !std::memcmp(h_pdl.data(), h_plain.data(), h_pdl.size() * 4);
                const bool eq_fp = c_fp == exp_fp && !std::memcmp(y_fp.data(), y_plain.data(), y_fp.size() * 4) &&
                                   !std::memcmp(h_fp.data(), h_plain.data(), h_fp.size() * 4);
                std::printf("  spread %3d, %3d rows (%4d pairs): PdlScope(true) %s (%ld/%ld pdl), "
                            "PdlScope(true, true) %s (%ld/%ld pdl)\n",
                            spread, n, n * K, eq_pdl ? "bitwise equal" : "DIFFER", c_pdl, exp_pdl,
                            eq_fp ? "bitwise equal" : "DIFFER", c_fp, exp_fp);
                bad_pdl += !eq_pdl + !eq_fp;
            }
        }
        fails += bad_pdl != 0;
    }
    {   // TP shard width F = 256: gate_up uses MXFP8 TMA schedules while down uses expert_tile.cuh (264 B rows)
        std::printf("tile TP shard width F=256 (accuracy, width invariance, and PDL parity):\n");
        constexpr int F256 = 256;
        const size_t mat_gu256 = (size_t) F256 * (H / 128) * 132;
        const size_t drow512 = (size_t) (F / 128) * 132, drow256 = (size_t) (F256 / 128) * 132;
        const size_t blob256 = 2 * mat_gu256 + (size_t) H * drow256;
        std::vector<uint8_t> hexp256((size_t) E * blob256, 0);
        for (int e = 0; e < E; ++e) {
            uint8_t* b = &hexp256[(size_t) e * blob256];
            std::memcpy(b, gate[e].bytes.data(), mat_gu256);
            std::memcpy(b + mat_gu256, upm[e].bytes.data(), mat_gu256);
            for (int r = 0; r < H; ++r)
                std::memcpy(b + 2 * mat_gu256 + (size_t) r * drow256, &dn[e].bytes[(size_t) r * drow512], drow256);
        }
        uint8_t* dexp256 = up(hexp256);
        moe::Experts ex256{dexp256, blob256, E, H, F256};
        ex256.type = 46;
        std::vector<unsigned long long> tb256(E);
        for (int e = 0; e < E; ++e) tb256[(size_t) e] = (unsigned long long) (uintptr_t) (dexp256 + (size_t) e * blob256);
        unsigned long long* dtb256 = up(tb256);
        const auto all256 = choices(RW, E);
        {
            const int n = 8;
            const std::vector<int32_t> gi(all256.begin(), all256.begin() + (size_t) n * K);
            std::vector<float> y256, h256;
            run_for(ex256, dtb256, F256, 0, n, gi, y256, h256);
            Stat sh, sy;
            double hmax = 0, ymax = 0;
            for (int p = 0; p < n * K; p += 3) {
                const int t = p / K, e = gi[(size_t) p];
                std::vector<double> xr(H);
                for (int c = 0; c < H; ++c) xr[(size_t) c] = __bfloat162float(__float2bfloat16_rn(gx[(size_t) t * H + c]));
                for (int r = 0; r < F256; ++r) {
                    double g = 0, u = 0;
                    for (int c = 0; c < H; ++c) {
                        g += gate[e].at(r, c) * xr[(size_t) c];
                        u += upm[e].at(r, c) * xr[(size_t) c];
                    }
                    const double ref = g / (1 + std::exp(-g)) * u;
                    hmax = std::max(hmax, std::fabs(ref));
                    sh.add(h256[(size_t) p * F256 + r], ref);
                }
                for (int c = 0; c < H; c += 3) {
                    double a = 0;
                    for (int r = 0; r < F256; ++r) a += dn[e].at(c, r) * h256[(size_t) p * F256 + r];
                    ymax = std::max(ymax, std::fabs(a));
                    sy.add(y256[(size_t) p * H + c], a);
                }
            }
            report("gate_up (F=256)", "double, bf16 activations", sh, 8e-3, hmax);
            report("down (F=256)", "double, the kernel's bf16 h", sy, 1e-4, ymax);
        }
        int bad_256 = 0;
        {
            std::vector<float> y1, h1;
            run_for(ex256, dtb256, F256, 5, 1,
                    std::vector<int32_t>(all256.begin() + 5 * K, all256.begin() + 6 * K), y1, h1);
            for (const auto& [t0, n] : {std::pair<int, int>{4, 2}, {3, 3}, {2, 4}, {2, 8}, {0, 31}, {0, 128}}) {
                std::vector<float> yy, hh;
                run_for(ex256, dtb256, F256, t0, n,
                        std::vector<int32_t>(all256.begin() + (size_t) t0 * K, all256.begin() + (size_t) (t0 + n) * K),
                        yy, hh);
                const int row = 5 - t0;
                const bool same = !std::memcmp(&yy[(size_t) row * K * H], y1.data(), (size_t) K * H * 4) &&
                                  !std::memcmp(&hh[(size_t) row * K * F256], h1.data(), (size_t) K * F256 * 4);
                std::printf("  F=256 window of %3d rows, token at row %d: h and y %s\n", n, row,
                            same ? "bitwise equal" : "DIFFER");
                bad_256 += !same;
            }
        }
        for (const int n : {1, 2, 3, 4, 8, 128}) {
            const std::vector<int32_t> gi(all256.begin(), all256.begin() + (size_t) n * K);
            std::vector<float> y_plain, h_plain, y_pdl, h_pdl, y_fp, h_fp;
            run_for(ex256, dtb256, F256, 0, n, gi, y_plain, h_plain, false, false);
            basalt::kernels::pdl_count() = 0;
            run_for(ex256, dtb256, F256, 0, n, gi, y_pdl, h_pdl, true, false);
            const long c_pdl = basalt::kernels::pdl_count();
            basalt::kernels::pdl_count() = 0;
            run_for(ex256, dtb256, F256, 0, n, gi, y_fp, h_fp, true, true);
            const long c_fp = basalt::kernels::pdl_count();
            const long exp_pdl = skips_rows(n) ? 2 : 3;
            const long exp_fp = exp_pdl - 1;
            const bool eq_pdl = c_pdl == exp_pdl && !std::memcmp(y_pdl.data(), y_plain.data(), y_pdl.size() * 4) &&
                                !std::memcmp(h_pdl.data(), h_plain.data(), h_pdl.size() * 4);
            const bool eq_fp = c_fp == exp_fp && !std::memcmp(y_fp.data(), y_plain.data(), y_fp.size() * 4) &&
                               !std::memcmp(h_fp.data(), h_plain.data(), h_fp.size() * 4);
            std::printf("  F=256 %3d rows (%4d pairs): PdlScope(true) %s (%ld/%ld pdl), "
                        "PdlScope(true, true) %s (%ld/%ld pdl)\n",
                        n, n * K, eq_pdl ? "bitwise equal" : "DIFFER", c_pdl, exp_pdl,
                        eq_fp ? "bitwise equal" : "DIFFER", c_fp, exp_fp);
            bad_256 += !eq_pdl + !eq_fp;
        }
        fails += bad_256 != 0;
        {   // empty plan (*n_groups == 0 with p.pairs > 0) for F=256: plain and PdlScope(true) leave h and y untouched
            std::printf("tile empty-plan parity (*n_groups == 0, F=256):\n");
            int32_t* zng = up(std::vector<int32_t>{0});
            int32_t* zst = up(std::vector<int32_t>{0});
            int bad_empty = 0;
            for (const int n : {1, 3, 4, 8}) {
                const moe::TilePlan tp{tptr, zst, zng, tdst, ttok, n * K};
                for (const bool use_pdl : {false, true}) {
                    CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
                    CK(cudaMemsetAsync(th, 0xA5, (size_t) n * K * F256 * 2, nullptr));
                    CK(cudaMemsetAsync(ty, 0xA5, (size_t) n * K * H * 4, nullptr));
                    basalt::kernels::pdl_count() = 0;
                    {
                        basalt::kernels::PdlScope ps(use_pdl, false);
                        moe::gate_up_tile(ex256, tp, dgx, n, xh, th, nullptr);
                        moe::down_tile(ex256, tp, th, ty, nullptr);
                    }
                    CK(cudaDeviceSynchronize());
                    const long got_pdl = basalt::kernels::pdl_count();
                    const long exp_pdl = use_pdl ? (skips_rows(n) ? 2 : 3) : 0;
                    const auto h_bytes = down_(reinterpret_cast<const uint8_t*>(th), (size_t) n * K * F256 * 2);
                    const auto y_bytes = down_(reinterpret_cast<const uint8_t*>(ty), (size_t) n * K * H * 4);
                    const bool intact = got_pdl == exp_pdl &&
                                        std::all_of(h_bytes.begin(), h_bytes.end(), [](uint8_t b) { return b == 0xA5; }) &&
                                        std::all_of(y_bytes.begin(), y_bytes.end(), [](uint8_t b) { return b == 0xA5; });
                    std::printf("  F=256 %3d rows (%4d pairs), pdl=%d: h and y %s (%ld/%ld pdl)\n", n, n * K,
                                (int) use_pdl, intact ? "untouched" : "CORRUPTED", got_pdl, exp_pdl);
                    bad_empty += !intact;
                }
            }
            fails += bad_empty != 0;
            cudaFree(zng); cudaFree(zst);
        }
        cudaFree(dtb256); cudaFree(dexp256);
    }
    {   // empty plan (*n_groups == 0 with p.pairs > 0) for F=512 across every TMA band: plain and PdlScope(true)
        std::printf("tile empty-plan parity (*n_groups == 0, F=512):\n");
        int32_t* zng = up(std::vector<int32_t>{0});
        int32_t* zst = up(std::vector<int32_t>{0});
        int bad_empty = 0;
        for (const int n : {1, 3, 4, 8, 31, 128}) {
            const moe::TilePlan tp{tptr, zst, zng, tdst, ttok, n * K};
            for (const bool use_pdl : {false, true}) {
                CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
                CK(cudaMemsetAsync(th, 0xA5, (size_t) n * K * F * 2, nullptr));
                CK(cudaMemsetAsync(ty, 0xA5, (size_t) n * K * H * 4, nullptr));
                basalt::kernels::pdl_count() = 0;
                {
                    basalt::kernels::PdlScope ps(use_pdl, false);
                    moe::gate_up_tile(ex, tp, dgx, n, xh, th, nullptr);
                    moe::down_tile(ex, tp, th, ty, nullptr);
                }
                CK(cudaDeviceSynchronize());
                const long got_pdl = basalt::kernels::pdl_count();
                const long exp_pdl = use_pdl ? (skips_rows(n) ? 2 : 3) : 0;
                const auto h_bytes = down_(reinterpret_cast<const uint8_t*>(th), (size_t) n * K * F * 2);
                const auto y_bytes = down_(reinterpret_cast<const uint8_t*>(ty), (size_t) n * K * H * 4);
                const bool intact = got_pdl == exp_pdl &&
                                    std::all_of(h_bytes.begin(), h_bytes.end(), [](uint8_t b) { return b == 0xA5; }) &&
                                    std::all_of(y_bytes.begin(), y_bytes.end(), [](uint8_t b) { return b == 0xA5; });
                std::printf("  F=512 %3d rows (%4d pairs), pdl=%d: h and y %s (%ld/%ld pdl)\n", n, n * K,
                            (int) use_pdl, intact ? "untouched" : "CORRUPTED", got_pdl, exp_pdl);
                bad_empty += !intact;
            }
        }
        fails += bad_empty != 0;
        cudaFree(zng); cudaFree(zst);
    }
    {   // the groups in two calls (first half, then the rest) against one call
        const int n = 16;
        const auto gi = choices(n, E);
        std::vector<float> y1, h1;
        run(0, n, gi, y1, h1);
        const auto th1_raw = down_(th, (size_t) n * K * F);
        const auto ng = down_(tng, 1);
        const int half = ng[0] / 2;
        std::vector<int32_t> st = down_(tst, (size_t) ng[0] + 1);
        std::vector<unsigned long long> pt = down_(tptr, (size_t) ng[0]);
        // second call's plan: groups half .. ng - 1, their starts unchanged (the entries index the same dst / tok)
        unsigned long long* p2 = up(std::vector<unsigned long long>(pt.begin() + half, pt.end()));
        int32_t* s2 = up(std::vector<int32_t>(st.begin() + half, st.end()));
        int32_t* n1 = up(std::vector<int32_t>{half});
        int32_t* n2 = up(std::vector<int32_t>{ng[0] - half});
        CK(cudaMemset(xh, 0xA5, (size_t) n * H * 2));
        CK(cudaMemset(th, 0xA5, (size_t) n * K * F * 2));
        CK(cudaMemset(ty, 0xA5, (size_t) n * K * H * 4));
        const moe::TilePlan a{tptr, tst, n1, tdst, ttok, n * K}, b{p2, s2, n2, tdst, ttok, n * K};
        moe::gate_up_tile(ex, a, dgx, n, xh, th, nullptr);
        moe::down_tile(ex, a, th, ty, nullptr);
        moe::gate_up_tile(ex, b, dgx, n, xh, th, nullptr);
        moe::down_tile(ex, b, th, ty, nullptr);
        CK(cudaDeviceSynchronize());
        const auto th2_raw = down_(th, (size_t) n * K * F);
        const auto dst = down_(tdst, (size_t) n * K);
        std::vector<float> h2((size_t) n * K * F, 0.0f);
        for (int en = 0; en < n * K; ++en)
            for (int r = 0; r < F; ++r)
                h2[(size_t) dst[(size_t) en] * F + r] = bf(th2_raw[(size_t) en * F + basalt::kernels::xt::xh_pos(r)]);
        const auto y2 = down_(ty, (size_t) n * K * H);
        const bool same_th = !std::memcmp(th1_raw.data(), th2_raw.data(), th1_raw.size() * 2);
        const bool same_h = !std::memcmp(h1.data(), h2.data(), h1.size() * 4);
        const bool same_y = !std::memcmp(y1.data(), y2.data(), y1.size() * 4);
        const bool same = same_th && same_h && same_y;
        std::printf("  %d groups in two calls (%d + %d) vs one: h %s, y %s\n", ng[0], half, ng[0] - half,
                    (same_th && same_h) ? "bitwise equal" : "DIFFER", same_y ? "bitwise equal" : "DIFFER");
        fails += !same;
        cudaFree(p2); cudaFree(s2); cudaFree(n1); cudaFree(n2);
    }

    std::printf("microbench, tile (TMA) vs layout (expert_tile.cuh), moe_plan included, per call:\n");
    for (const auto& [rows, spread] : {std::pair<int, int>{1, E}, {2, E}, {3, E}, {4, E}, {8, E}, {16, E}, {32, E}, {64, E}, {128, E}}) {
        const auto gi = choices(rows, spread);
        int32_t* dgi = up(gi);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, rows * K};
        auto fn_tma = [&] {
            basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            moe::gate_up_tile(ex, tp, dgx, rows, xh, th, nullptr);
            moe::down_tile(ex, tp, th, ty, nullptr);
        };
        auto fn_ref = [&] {
            basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            moe::rows_xh(L_mx, dgx, rows, xh, nullptr, nullptr, 0, nullptr);
            moe::gate_up_layout(L_mx, E, tp, xh, th, nullptr);
            moe::down_layout(L_mx, E, tp, th, ty, nullptr);
        };
        auto time_us = [&](auto&& fn) {
            for (int i = 0; i < 5; ++i) fn();
            cudaEvent_t a, b;
            CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
            CK(cudaEventRecord(a));
            for (int i = 0; i < 100; ++i) fn();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, a, b));
            CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
            if (!std::isfinite(ms) || ms <= 0.0f) {
                std::printf("  invalid microbench elapsed time %.6f ms FAIL\n", ms);
                std::exit(1);
            }
            return 10.0 * ms;
        };
        const double us_tma = time_us(fn_tma), us_ref = time_us(fn_ref);
        std::vector<int> d(gi.begin(), gi.end());
        std::sort(d.begin(), d.end());
        const double distinct = (double) (std::unique(d.begin(), d.end()) - d.begin());
        const double bytes = distinct * (double) blob;
        std::printf("  %3d rows (%4d pairs): TMA %7.1f us (%6.1f GB/s) | ref %7.1f us (%6.1f GB/s) | %.2fx\n", rows,
                    rows * K, us_tma, bytes / us_tma * 1e-3, us_ref, bytes / us_ref * 1e-3, us_ref / us_tma);
        cudaFree(dgi);
    }
    cudaFree(dtb); cudaFree(dgx); cudaFree(xh); cudaFree(th); cudaFree(ty); cudaFree(tptr); cudaFree(tst); cudaFree(tng);
    cudaFree(tdst); cudaFree(ttok); cudaFree(dexp);
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
