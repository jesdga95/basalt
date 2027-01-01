// tests/kernels/moe_mxfp8_tile_parity.cpp - moe_ffn.hpp's tensor-core decode tiles on MXFP8 experts (type 46: per 128
// values four UE8M0 scales of 32, then 128 E4M3 codes; blob [gate | up | down], no tail) at the Qwen4-35B-A3B geometry
// (hidden 2048, expert width 512 or its 256 tensor-parallel shard, 256 experts, 8 used), on random codes and activations.
//
//   - gate_up_tile (W8A16): h against double precision with the activations rounded to bf16 as the kernels read them,
//     within the bf16 rounding of h.
//   - down_tile: against double precision on the kernel's own bf16 h.
//   - a pair's h and y are bitwise the same alone and in windows of 2, 8, 31, 64, 127, 128 and 129 rows (every tile
//     shape and cutoff: 16, 64, 248, 512, 1016, 1024 and 1032 pairs), with experts spread over all 256 and crowded on 12.
//   - two calls over disjoint halves of the groups (the host-planned windows' VRAM and PCIe groups) write the same rows
//     as one call over all of them.
//   - a microbench line per window size: microseconds per call and the expert weight bytes read per second.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;

namespace {
constexpr int H = 2048, E = 256, K = 8;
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
    void add(double got, double ref) {
        const double d = std::fabs(got - ref);
        max_abs = std::max(max_abs, d);
        sum_sq += d * d;
        sum_ref += ref * ref;
    }
};

void report(const char* what, const char* vs, const Stat& s, double tol, double ref_max) {
    const double rel = s.max_abs / std::max(ref_max, 1e-30);
    const bool ok = rel <= tol;
    std::printf("  %-14s vs %-30s max abs %.3e  max rel to max|ref| %.3e  rms rel %.3e  %s\n", what, vs, s.max_abs, rel,
                std::sqrt(s.sum_sq / std::max(s.sum_ref, 1e-30)), ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    int F = 512;
    if (argc == 2) {
        F = std::atoi(argv[1]);
        if (F != 512 && F != 256) {
            std::printf("usage: moe_mxfp8_tile_parity [FF] (512, the default, or 256)\n");
            return 2;
        }
    } else if (argc > 2) {
        std::printf("usage: moe_mxfp8_tile_parity [FF] (512, the default, or 256)\n");
        return 2;
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const size_t mat_gu = (size_t) F * (H / 128) * 132, mat_d = (size_t) H * (F / 128) * 132;
    const size_t blob = 2 * mat_gu + mat_d;
    const size_t expected_blob = F == 512 ? 3244032u : 1622016u;
    std::printf("MXFP8 expert tiles: hidden %d, expert width %d, %d experts, %d used; blob %zu bytes\n", H, F, E, K, blob);
    if (blob != expected_blob) { std::printf("blob size FAIL\n"); return 1; }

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
    const int RW = 129, PW = RW * K;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> gx((size_t) RW * H);
    for (float& v : gx) v = 0.05f * nd(rng);
    for (int t = 0; t < RW; ++t) gx[(size_t) t * H + rng() % H] *= 12.0f;   // a few outliers, as real activations have
    float* dgx = up(gx);
    uint16_t *xh, *th; float* ty; unsigned long long* tptr; int32_t *tst, *tng, *tdst, *ttok;
    CK(cudaMalloc(&xh, (size_t) RW * H * 2)); CK(cudaMalloc(&th, (size_t) PW * F * 2)); CK(cudaMalloc(&ty, (size_t) PW * H * 4));
    CK(cudaMalloc(&tptr, (size_t) PW * 8)); CK(cudaMalloc(&tst, (size_t) (PW + 2) * 4)); CK(cudaMalloc(&tng, 4));
    CK(cudaMalloc(&tdst, (size_t) PW * 4)); CK(cudaMalloc(&ttok, (size_t) PW * 4));

    // rows t0 .. t0 + n of gx with the choices gi: y [n * K][H], h by pair [n * K][F]
    auto run = [&](int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y, std::vector<float>& hp) {
        int32_t* dgi = up(gi);
        basalt::kernels::moe_plan(dgi, n, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
        CK(cudaMemset(ty, 0, (size_t) n * K * H * 4));
        moe::gate_up_tile(ex, tp, dgx + (size_t) t0 * H, n, xh, th, nullptr);
        moe::down_tile(ex, tp, th, ty, nullptr);
        CK(cudaDeviceSynchronize());
        y = down_(ty, (size_t) n * K * H);
        const auto h16 = down_(th, (size_t) n * K * F);
        const auto dst = down_(tdst, (size_t) n * K);
        hp.assign((size_t) n * K * F, 0.0f);
        for (int en = 0; en < n * K; ++en)
            for (int r = 0; r < F; ++r) hp[(size_t) dst[(size_t) en] * F + r] = bf(h16[(size_t) en * F + basalt::kernels::xt::xh_pos(r)]);
        cudaFree(dgi);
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
    {   // invariance: row 5 alone, then inside windows of 2, 8, 31, 64, 127, 128 and 129 rows
        int bad = 0;
        for (const int spread : {E, 12}) {
            const auto all = choices(RW, spread);
            std::vector<float> y1, h1;
            run(5, 1, std::vector<int32_t>(all.begin() + 5 * K, all.begin() + 6 * K), y1, h1);
            for (const auto& [t0, n] : {std::pair<int, int>{4, 2}, {2, 8}, {0, 31}, {0, 64}, {0, 127}, {0, 128}, {0, 129}}) {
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
    {   // the groups in two calls (first half, then the rest) against one call
        const int n = 16;
        const auto gi = choices(n, E);
        std::vector<float> y1, h1;
        run(0, n, gi, y1, h1);
        const auto ng = down_(tng, 1);
        const int half = ng[0] / 2;
        std::vector<int32_t> st = down_(tst, (size_t) ng[0] + 1);
        std::vector<unsigned long long> pt = down_(tptr, (size_t) ng[0]);
        // second call's plan: groups half .. ng - 1, their starts unchanged (the entries index the same dst / tok)
        unsigned long long* p2 = up(std::vector<unsigned long long>(pt.begin() + half, pt.end()));
        int32_t* s2 = up(std::vector<int32_t>(st.begin() + half, st.end()));
        int32_t* n1 = up(std::vector<int32_t>{half});
        int32_t* n2 = up(std::vector<int32_t>{ng[0] - half});
        CK(cudaMemset(ty, 0, (size_t) n * K * H * 4));
        const moe::TilePlan a{tptr, tst, n1, tdst, ttok, n * K}, b{p2, s2, n2, tdst, ttok, n * K};
        moe::gate_up_tile(ex, a, dgx, n, xh, th, nullptr);
        moe::down_tile(ex, a, th, ty, nullptr);
        moe::gate_up_tile(ex, b, dgx, n, xh, th, nullptr);
        moe::down_tile(ex, b, th, ty, nullptr);
        CK(cudaDeviceSynchronize());
        const auto y2 = down_(ty, (size_t) n * K * H);
        const bool same = !std::memcmp(y1.data(), y2.data(), y1.size() * 4);
        std::printf("  %d groups in two calls (%d + %d) vs one: y %s\n", ng[0], half, ng[0] - half, same ? "bitwise equal" : "DIFFER");
        fails += !same;
        cudaFree(p2); cudaFree(s2); cudaFree(n1); cudaFree(n2);
    }

    std::printf("microbench, tile (moe_plan included), per call:\n");
    for (const auto& [rows, spread] : {std::pair<int, int>{1, E}, {2, E}, {4, E}, {8, E}, {16, E}, {32, E}, {64, E}, {128, E}, {129, E}}) {
        const auto gi = choices(rows, spread);
        int32_t* dgi = up(gi);
        const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, rows * K};
        auto fn = [&] {
            basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
            moe::gate_up_tile(ex, tp, dgx, rows, xh, th, nullptr);
            moe::down_tile(ex, tp, th, ty, nullptr);
        };
        for (int i = 0; i < 5; ++i) fn();
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        for (int i = 0; i < 100; ++i) fn();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        std::vector<int> d(gi.begin(), gi.end());
        std::sort(d.begin(), d.end());
        const double distinct = (double) (std::unique(d.begin(), d.end()) - d.begin());
        std::printf("  %3d rows, experts from %3d: %8.1f us  %7.1f GB/s of expert weights\n", rows, spread, 10.0 * ms,
                    distinct * blob / (10.0 * ms) * 1e-3);
        cudaFree(dgi);
    }
    cudaFree(dtb); cudaFree(dgx); cudaFree(xh); cudaFree(th); cudaFree(ty); cudaFree(tptr); cudaFree(tst); cudaFree(tng);
    cudaFree(tdst); cudaFree(ttok); cudaFree(dexp);
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
