// tests/kernels/moe_ffn_parity.cpp - the routed-expert kernels of moe_ffn.hpp at the Qwen3.6-35B-A3B geometry (hidden 2048, expert
// width 512, 256 experts, 8 used) on random weights and activations, against a CPU reference in double precision.
//
//   - top_k, router, combine, group: against their definitions on the CPU.
//   - the tensor-core gate_up and down (W4A16): against the dequantized weights with the activations rounded to f16 as the
//     kernels read them; a pair's rows are bitwise the same alone and in windows of 2 to 160 rows, under PDL, and at the
//     F=256 tensor-parallel shard width.
//   - router and top_k: a token's rows are bitwise the same in a window of 1, 8 and 12 rows and at any position in it.
//   - a microbench line per kernel: microseconds per call, and the weight bytes the pairs read per second.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;

namespace {
constexpr int H = 2048, F = 512, E = 256, K = 8;
std::mt19937 rng(11);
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

double ue4m3(unsigned c) {
    const unsigned e = c >> 3, m = c & 7;
    return e == 0 ? m / 512.0 : (8 + m) * std::ldexp(1.0, (int) e - 10);
}
const double kE2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// a random NVFP4 matrix of rows x cols: codes, UE4M3 scales; bytes in the blob's layout (blocks of 64: four scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one)
struct Mat {
    int rows, cols;
    std::vector<uint8_t> bytes;
    double scale = 1.0;                                   // the tensor scale
    double at(int r, int c) const {
        const uint8_t* blk = &bytes[((size_t) r * (cols / 64) + c / 64) * 36];
        const int sub = (c % 64) / 16, j = c % 16;
        const uint8_t b = blk[4 + 8 * sub + (j % 8)];
        return kE2m1[j < 8 ? b & 15 : b >> 4] * ue4m3(blk[sub]) * scale;
    }
};
Mat random_mat(int rows, int cols, double scale) {
    Mat m{rows, cols, std::vector<uint8_t>((size_t) rows * (cols / 64) * 36), scale};
    for (size_t b = 0; b < m.bytes.size() / 36; ++b) {
        uint8_t* blk = &m.bytes[b * 36];
        for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (40 + rng() % 70);   // moderate scales, none the NaN code
        for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
    }
    return m;
}

struct Stat {
    double max_abs = 0, max_rel = 0, sum_sq = 0, sum_ref = 0;
    void add(double got, double ref) {
        const double d = std::fabs(got - ref);
        max_abs = std::max(max_abs, d);
        sum_sq += d * d;
        sum_ref += ref * ref;
    }
    void finish(double ref_max) { max_rel = max_abs / std::max(ref_max, 1e-30); }
};

void report(const char* what, const char* vs, const Stat& s, double tol, double ref_max) {
    Stat t = s;
    t.finish(ref_max);
    const bool ok = t.max_rel <= tol;
    std::printf("  %-26s vs %-34s max abs %.3e  max rel to max|ref| %.3e  rms rel %.3e  %s\n", what, vs, t.max_abs, t.max_rel,
                std::sqrt(t.sum_sq / std::max(t.sum_ref, 1e-30)), ok ? "ok" : "FAIL");
    fails += ok ? 0 : 1;
}

float u2f(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float bf16_to_f(uint16_t b) { return u2f((uint32_t) b << 16); }

}  // namespace

int main() {
    const size_t blob = moe::blob_bytes(H, F), tail_at = moe::tail_offset(H, F);
    const size_t mat_bytes = (size_t) F * (H / 64) * 36;                  // gate (and up, and down: the same size)
    std::printf("qwen35moe expert kernels: hidden %d, expert width %d, %d experts, %d used; blob %zu bytes\n", H, F, E, K, blob);

    // ---- the experts: random matrices in the blob layout
    std::vector<uint8_t> hexperts((size_t) E * blob, 0);
    std::vector<Mat> gate, upm, dn;
    std::vector<double> sg(E), su(E), sd(E);
    for (int e = 0; e < E; ++e) {
        gate.push_back(random_mat(F, H, 0.0)); upm.push_back(random_mat(F, H, 0.0)); dn.push_back(random_mat(H, F, 0.0));
        sg[e] = 1e-3 * (0.5 + (rng() % 1000) / 1000.0);
        su[e] = 1e-3 * (0.5 + (rng() % 1000) / 1000.0);
        sd[e] = 1e-3 * (0.5 + (rng() % 1000) / 1000.0);
        gate[e].scale = sg[e]; upm[e].scale = su[e]; dn[e].scale = sd[e];
        uint8_t* b = &hexperts[(size_t) e * blob];
        std::memcpy(b, gate[e].bytes.data(), mat_bytes);
        std::memcpy(b + mat_bytes, upm[e].bytes.data(), mat_bytes);
        std::memcpy(b + 2 * mat_bytes, dn[e].bytes.data(), mat_bytes);
        const float tail[4] = {(float) sg[e], (float) su[e], (float) sd[e], 0.0f};
        std::memcpy(b + tail_at, tail, 16);
        sg[e] = tail[0]; su[e] = tail[1]; sd[e] = tail[2];
        gate[e].scale = sg[e]; upm[e].scale = su[e]; dn[e].scale = sd[e];
    }
    uint8_t* dexp = up(hexperts);
    const moe::Experts ex{dexp, blob, E, H, F};

    const int T = 12, P = T * K;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * H);
    for (float& v : x) v = nd(rng);
    for (int t = 0; t < T; ++t)                                            // a few outliers, as real activations have
        x[(size_t) t * H + rng() % H] *= 12.0f;
    std::vector<int32_t> idx((size_t) P);
    for (int t = 0; t < T; ++t) {
        std::vector<int> all(E);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < K; ++k) idx[(size_t) t * K + k] = all[(size_t) k];
    }
    float* dx = up(x);
    int32_t* didx = up(idx);

    // ---- the experts' rows the combine reads (the tile products are checked below)
    std::vector<float> y((size_t) P * H);
    for (float& v : y) v = 0.1f * nd(rng);
    float* dy = up(y);

    // ---- router and top_k
    std::printf("router (BF16 rows . x), top_k (softmax, 8 largest, renormalised):\n");
    const int RR = E + 1;
    std::vector<uint16_t> w((size_t) RR * H);
    for (uint16_t& v : w) v = (uint16_t) (f2u(0.04f * nd(rng)) >> 16);
    uint16_t* dw = up(w);
    float* dlog;
    CK(cudaMalloc(&dlog, (size_t) T * RR * 4));
    moe::router(dx, dw, T, H, RR, dlog, RR, nullptr);
    CK(cudaDeviceSynchronize());
    const auto logits = down_(dlog, (size_t) T * RR);
    Stat r_stat;
    double lmax = 0;
    for (int t = 0; t < T; ++t)
        for (int r = 0; r < RR; ++r) {
            double a = 0;
            for (int c = 0; c < H; ++c) a += (double) bf16_to_f(w[(size_t) r * H + c]) * x[(size_t) t * H + c];
            lmax = std::max(lmax, std::fabs(a));
            r_stat.add(logits[(size_t) t * RR + r], a);
        }
    report("router", "double dot", r_stat, 1e-5, lmax);
    int32_t *dtk; float* dtw;
    CK(cudaMalloc(&dtk, (size_t) T * K * 4));
    CK(cudaMalloc(&dtw, (size_t) T * K * 4));
    moe::top_k(dlog, RR, T, E, K, dtk, dtw, nullptr);
    CK(cudaDeviceSynchronize());
    const auto tk = down_(dtk, (size_t) T * K);
    const auto tw = down_(dtw, (size_t) T * K);
    Stat k_stat;
    int wrong_idx = 0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> p(E);
        double mx = -1e30, z = 0;
        for (int e = 0; e < E; ++e) mx = std::max(mx, (double) logits[(size_t) t * RR + e]);
        for (int e = 0; e < E; ++e) z += (p[e] = std::exp(logits[(size_t) t * RR + e] - mx));
        for (double& v : p) v /= z;
        std::vector<int> ord(E);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) { return p[a] > p[b]; });
        double sum = 0;
        for (int k = 0; k < K; ++k) sum += p[ord[k]];
        sum = std::max(sum, 6.103515625e-5);
        for (int k = 0; k < K; ++k) {
            wrong_idx += tk[(size_t) t * K + k] != ord[k];
            k_stat.add(tw[(size_t) t * K + k], p[ord[k]] / sum);
        }
    }
    std::printf("  top_k experts: %d of %d differ from the CPU's\n", wrong_idx, T * K);
    fails += wrong_idx != 0;
    report("top_k weights", "double softmax", k_stat, 1e-5, 1.0);

    // ---- combine
    std::printf("combine (BF16 residual + routed + sigmoid(gate) shared):\n");
    std::vector<uint16_t> res((size_t) T * H);
    for (uint16_t& v : res) v = (uint16_t) (f2u(nd(rng)) >> 16);
    std::vector<float> shared((size_t) T * H);
    for (float& v : shared) v = 0.5f * nd(rng);
    uint16_t* dres = up(res);
    float* dsh = up(shared);
    moe::combine(dres, dy, dtw, dlog + E, RR, dsh, T, K, H, nullptr);
    CK(cudaDeviceSynchronize());
    const auto out = down_(dres, (size_t) T * H);
    Stat c_stat;
    int ulp_off = 0;
    double cmax = 0;
    for (int t = 0; t < T; ++t) {
        const double sig = 1.0 / (1.0 + std::exp(-(double) logits[(size_t) t * RR + E]));
        for (int c = 0; c < H; ++c) {
            double routed = 0;
            for (int k = 0; k < K; ++k) routed += (double) tw[(size_t) t * K + k] * y[((size_t) t * K + k) * H + c];
            const double ref = (double) bf16_to_f(res[(size_t) t * H + c]) + routed + sig * shared[(size_t) t * H + c];
            const double got = bf16_to_f(out[(size_t) t * H + c]);
            c_stat.add(got, ref);
            cmax = std::max(cmax, std::fabs(ref));
            ulp_off += std::fabs(got - ref) > std::fabs(ref) * 0.00392 + 1e-5;    // half a BF16 step is at most 2^-8 of the value; 1e-5 is the float32 sum's error where terms cancel
        }
    }
    std::printf("  values more than half a BF16 step from the double reference: %d of %d\n", ulp_off, T * H);
    fails += ulp_off != 0;
    report("combine", "double, rounded once to BF16", c_stat, 2.0 / 256, cmax);

    // ---- group
    std::printf("group (pairs by expert):\n");
    int32_t *db, *dt, *dd, *de;
    CK(cudaMalloc(&db, (E + 1) * 4)); CK(cudaMalloc(&dt, P * 4)); CK(cudaMalloc(&dd, P * 4)); CK(cudaMalloc(&de, P * 4));
    moe::group(didx, T, K, E, db, dt, dd, de, nullptr);
    CK(cudaDeviceSynchronize());
    const auto bounds = down_(db, E + 1), gt = down_(dt, P), gd = down_(dd, P), ge = down_(de, P);
    std::vector<int> cnt(E, 0), seen(P, 0);
    for (int p = 0; p < P; ++p) ++cnt[(size_t) idx[(size_t) p]];
    int bad = bounds[E] != P;
    for (int e = 0; e < E; ++e) bad += bounds[e + 1] - bounds[e] != cnt[e];
    for (int i = 0; i < P; ++i) {
        bad += gt[i] != gd[i] / K || ge[i] != idx[(size_t) gd[i]];
        ++seen[(size_t) gd[i]];
    }
    for (int p = 0; p < P; ++p) bad += seen[p] != 1;
    std::printf("  runs, token rows, pairs and experts that disagree with the CPU: %d  %s\n", bad, bad ? "FAIL" : "ok");
    fails += bad != 0;

    // ---- a token's router rows do not depend on the window's width or its place in it
    std::printf("window-width invariance (token 5 alone, in 8 rows at row 3, in 12 rows at row 5; bitwise):\n");
    auto solo_rows = [&](int t0, int n, float* lg_out, int32_t* tk_out, float* tw_out) {
        float *l2, *w2; int32_t* i2;
        CK(cudaMalloc(&l2, (size_t) n * RR * 4)); CK(cudaMalloc(&w2, (size_t) n * K * 4)); CK(cudaMalloc(&i2, (size_t) n * K * 4));
        moe::router(dx + (size_t) t0 * H, dw, n, H, RR, l2, RR, nullptr);
        moe::top_k(l2, RR, n, E, K, i2, w2, nullptr);
        CK(cudaDeviceSynchronize());
        std::memcpy(lg_out, down_(l2, (size_t) n * RR).data(), (size_t) n * RR * 4);
        std::memcpy(tk_out, down_(i2, (size_t) n * K).data(), (size_t) n * K * 4);
        std::memcpy(tw_out, down_(w2, (size_t) n * K).data(), (size_t) n * K * 4);
        cudaFree(l2); cudaFree(w2); cudaFree(i2);
    };
    std::vector<float> l1(RR), w1(K);
    std::vector<int32_t> k1(K);
    solo_rows(5, 1, l1.data(), k1.data(), w1.data());
    int variants_bad = 0;
    for (const auto& [t0, n] : {std::pair<int, int>{2, 8}, {0, 12}, {5, 7}}) {
        std::vector<float> ll((size_t) n * RR), ww((size_t) n * K);
        std::vector<int32_t> kk((size_t) n * K);
        solo_rows(t0, n, ll.data(), kk.data(), ww.data());
        const int row = 5 - t0;
        const bool same = !std::memcmp(&ll[(size_t) row * RR], l1.data(), RR * 4) && !std::memcmp(&kk[(size_t) row * K], k1.data(), K * 4) &&
                          !std::memcmp(&ww[(size_t) row * K], w1.data(), K * 4);
        std::printf("  window of %2d rows, token at row %d: router and top_k rows %s\n", n, row, same ? "bitwise equal" : "DIFFER");
        variants_bad += !same;
    }
    fails += variants_bad != 0;

    // ---- the tensor-core forms (W4A16, FP32 accumulation): against double precision, and a pair's rows the same at any width
    std::printf("tile gate_up and down (f16 activations, tensor cores):\n");
    {
        std::vector<unsigned long long> tb(E);
        for (int e = 0; e < E; ++e) tb[(size_t) e] = (unsigned long long) (uintptr_t) (dexp + (size_t) e * blob);
        unsigned long long* dtb = up(tb);
        const int RW = 128, RW_EXT = 160, PW = RW_EXT * K;
        std::vector<float> gx((size_t) RW * H);
        for (float& v : gx) v = nd(rng);
        for (int t = 0; t < RW; ++t) gx[(size_t) t * H + rng() % H] *= 12.0f;
        float* dgx = up(gx);
        uint16_t *xh, *th; float* ty; unsigned long long* tptr; int32_t *tst, *tng, *tdst, *ttok;
        CK(cudaMalloc(&xh, (size_t) RW_EXT * H * 2)); CK(cudaMalloc(&th, (size_t) PW * F * 2)); CK(cudaMalloc(&ty, (size_t) PW * H * 4));
        CK(cudaMalloc(&tptr, (size_t) PW * 8)); CK(cudaMalloc(&tst, (size_t) (PW + 2) * 4)); CK(cudaMalloc(&tng, 4));
        CK(cudaMalloc(&tdst, (size_t) PW * 4)); CK(cudaMalloc(&ttok, (size_t) PW * 4));
        // rows t0 .. t0 + n of x_dev with the choices gi: y [n * K][H], h by pair [n * K][ff_cur] (unscrambled)
        auto run_for = [&](const moe::Experts& ex_cur, const unsigned long long* dtb_cur, const float* x_dev, int ff_cur,
                           int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y, std::vector<float>& hp,
                           bool pdl = false, bool first_plain = false) {
            int32_t* dgi = up(gi);
            CK(cudaMemsetAsync(xh, 0, (size_t) n * H * 2, nullptr));
            CK(cudaMemsetAsync(th, 0, (size_t) n * K * ff_cur * 2, nullptr));
            CK(cudaMemsetAsync(ty, 0, (size_t) n * K * H * 4, nullptr));
            basalt::kernels::moe_plan(dgi, n, K, E, dtb_cur, tptr, tst, tng, tdst, ttok, nullptr);
            const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, n * K};
            {
                basalt::kernels::PdlScope ps(pdl, first_plain);
                moe::gate_up_tile(ex_cur, tp, x_dev + (size_t) t0 * H, n, xh, th, nullptr);
                moe::down_tile(ex_cur, tp, th, ty, nullptr);
            }
            CK(cudaDeviceSynchronize());
            y = down_(ty, (size_t) n * K * H);
            const auto h16 = down_(th, (size_t) n * K * ff_cur);
            const auto dst = down_(tdst, (size_t) n * K);
            hp.assign((size_t) n * K * ff_cur, 0.0f);
            for (int en = 0; en < n * K; ++en)
                for (int r = 0; r < ff_cur; ++r)
                    hp[(size_t) dst[(size_t) en] * ff_cur + r] =
                        __half2float(__ushort_as_half(h16[(size_t) en * ff_cur + basalt::kernels::xt::xh_pos(r)]));
            cudaFree(dgi);
        };
        auto run = [&](int t0, int n, const std::vector<int32_t>& gi, std::vector<float>& y, std::vector<float>& hp) {
            run_for(ex, dtb, dgx, F, t0, n, gi, y, hp);
        };
        auto choices_from = [&](std::mt19937& gen, int n, int spread) {
            std::vector<int32_t> gi((size_t) n * K);
            for (int t = 0; t < n; ++t) {
                std::vector<int> all(E);
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.begin() + spread, gen);
                for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[(size_t) k];
            }
            return gi;
        };
        auto choices = [&](int n, int spread) { return choices_from(rng, n, spread); };
        // accuracy: 12 rows, against double with the activations rounded to f16 as the kernel reads them
        {
            const int n = 12;
            const auto gi = choices(n, E);
            std::vector<float> y, hp;
            run(0, n, gi, y, hp);
            Stat sh, sy;
            double hmax = 0, ymax = 0;
            for (int p = 0; p < n * K; p += 3) {
                const int t = p / K, e = gi[(size_t) p];
                std::vector<double> xr(H);
                for (int c = 0; c < H; ++c) xr[(size_t) c] = __half2float(__float2half_rn(gx[(size_t) t * H + c]));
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
            report("gate_up_tile", "double, f16 activations", sh, 2e-3, hmax);
            report("down_tile", "double, the kernel's f16 h", sy, 1e-4, ymax);
        }
        // invariance: row 5 alone, then inside windows of 8, 31, 64 and 128 rows
        int bad_t = 0;
        for (const int spread : {E, 12}) {
            const auto all = choices(RW, spread);
            std::vector<float> y1, h1;
            run(5, 1, std::vector<int32_t>(all.begin() + 5 * K, all.begin() + 6 * K), y1, h1);
            for (const auto& [t0, n] : {std::pair<int, int>{2, 8}, {0, 31}, {0, 64}, {0, 128}}) {
                std::vector<float> yy, hh;
                run(t0, n, std::vector<int32_t>(all.begin() + (size_t) t0 * K, all.begin() + (size_t) (t0 + n) * K), yy, hh);
                const int row = 5 - t0;
                const bool same = !std::memcmp(&yy[(size_t) row * K * H], y1.data(), (size_t) K * H * 4) &&
                                  !std::memcmp(&hh[(size_t) row * K * F], h1.data(), (size_t) K * F * 4);
                std::printf("  experts from %3d, window of %3d rows, token at row %d: h and y %s\n", spread, n, row, same ? "bitwise equal" : "DIFFER");
                bad_t += !same;
            }
        }
        fails += bad_t != 0;
        // counted direct-group path (max_group_entries = 8) vs general path (max_group_entries = 0): bitwise
        std::printf("tile counted direct-group (max_group_entries=8) vs general (0):\n");
        {
            int bad_d = 0;
            auto cmp_plan = [&](const char* label, const moe::TilePlan& base_tp, int rows) {
                moe::TilePlan gen_tp = base_tp, dir_tp = base_tp;
                gen_tp.max_group_entries = 0;
                dir_tp.max_group_entries = 8;
                const size_t n_pairs = (size_t) std::max(base_tp.pairs, 1);
                CK(cudaMemset(th, 0x5a, n_pairs * F * 2));
                CK(cudaMemset(ty, 0x5a, n_pairs * H * 4));
                moe::gate_up_tile(ex, gen_tp, dgx, rows, xh, th, nullptr);
                moe::down_tile(ex, gen_tp, th, ty, nullptr);
                CK(cudaDeviceSynchronize());
                const auto h_gen = down_(th, n_pairs * F);
                const auto y_gen = down_(ty, n_pairs * H);
                CK(cudaMemset(th, 0x5a, n_pairs * F * 2));
                CK(cudaMemset(ty, 0x5a, n_pairs * H * 4));
                moe::gate_up_tile(ex, dir_tp, dgx, rows, xh, th, nullptr);
                moe::down_tile(ex, dir_tp, th, ty, nullptr);
                CK(cudaDeviceSynchronize());
                const auto h_dir = down_(th, n_pairs * F);
                const auto y_dir = down_(ty, n_pairs * H);
                const bool same = (h_gen == h_dir) && (y_gen == y_dir);
                std::printf("  %-34s %s\n", label, same ? "bitwise equal" : "DIFFER");
                bad_d += !same;
            };
            // empty plan (0 groups, 0 pairs) and zero-group launched plan (0 groups, pairs=8)
            {
                const int32_t zero = 0;
                CK(cudaMemcpy(tng, &zero, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(tst, &zero, 4, cudaMemcpyHostToDevice));
                cmp_plan("empty plan (0 groups, 0 pairs)", moe::TilePlan{tptr, tst, tng, tdst, ttok, 0, 0}, 1);
                cmp_plan("zero-group launch (0 groups, p=8)", moe::TilePlan{tptr, tst, tng, tdst, ttok, 8, 0}, 1);
            }
            // single group: 1 entry and full 8 entries
            for (const int cnt : {1, 8}) {
                std::vector<unsigned long long> hp(1, tb[3]);
                std::vector<int32_t> hs = {0, cnt}, hng = {1}, hdst(cnt), htok(cnt);
                for (int i = 0; i < cnt; ++i) { hdst[i] = i; htok[i] = i; }
                CK(cudaMemcpy(tptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(tst, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(tng, hng.data(), 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(tdst, hdst.data(), cnt * 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(ttok, htok.data(), cnt * 4, cudaMemcpyHostToDevice));
                cmp_plan(cnt == 1 ? "single group (1 entry)" : "single group (8 entries)",
                         moe::TilePlan{tptr, tst, tng, tdst, ttok, cnt, 0}, cnt);
            }
            // T=1 unique, T=8 unique, T=8 repeated up to 8 entries/group, T=8 tail groups
            struct Case { const char* label; int rows; int spread; };
            for (const Case& cs : {
                     Case{"T=1 (8 unique)", 1, E},
                     Case{"T=8 (all unique)", 8, E},
                     Case{"T=8 (repeated, max 8/group)", 8, 8},
                     Case{"T=8 (tail groups, spread 12)", 8, 12}}) {
                const auto gi = choices(cs.rows, cs.spread);
                int32_t* dgi = up(gi);
                basalt::kernels::moe_plan(dgi, cs.rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
                cmp_plan(cs.label, moe::TilePlan{tptr, tst, tng, tdst, ttok, cs.rows * K, 0}, cs.rows);
                cudaFree(dgi);
            }
            // general path handles >8 entries/group cleanly
            {
                const int rows = 12;
                const auto gi = choices(rows, 12);
                int32_t* dgi = up(gi);
                basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
                const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, rows * K, 0};
                moe::gate_up_tile(ex, tp, dgx, rows, xh, th, nullptr);
                moe::down_tile(ex, tp, th, ty, nullptr);
                CK(cudaDeviceSynchronize());
                std::printf("  %-34s ok\n", "general >8 entries/group (T=12)");
                cudaFree(dgi);
            }
            fails += bad_d != 0;
        }
        auto bench_tile = [&](int rows, int spread, const std::vector<int32_t>& gi, const float* x_dev) {
            int32_t* dgi = up(gi);
            const moe::TilePlan tp{tptr, tst, tng, tdst, ttok, rows * K, 0};
            auto fn = [&] {
                basalt::kernels::moe_plan(dgi, rows, K, E, dtb, tptr, tst, tng, tdst, ttok, nullptr);
                moe::gate_up_tile(ex, tp, x_dev, rows, xh, th, nullptr);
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
            auto time1 = [&](auto&& f1) {
                for (int i = 0; i < 5; ++i) f1();
                cudaEventRecord(a);
                for (int i = 0; i < 100; ++i) f1();
                cudaEventRecord(b);
                cudaEventSynchronize(b);
                float t;
                cudaEventElapsedTime(&t, a, b);
                return 10.0 * t;
            };
            const double tg = time1([&] { moe::gate_up_tile(ex, tp, x_dev, rows, xh, th, nullptr); });
            const double td = time1([&] { moe::down_tile(ex, tp, th, ty, nullptr); });
            std::printf("  %3d rows, experts from %3d: %8.1f us  %7.1f GB/s of expert weights (gate_up %.1f us %.0f GB/s, down %.1f us %.0f GB/s)\n",
                        rows, spread, 10.0 * ms, distinct * 3 * mat_bytes / (10.0 * ms) * 1e-3, tg, distinct * 2 * mat_bytes / tg * 1e-3, td,
                        distinct * mat_bytes / td * 1e-3);
            if (rows <= 8) {
                moe::TilePlan tpd = tp;
                tpd.max_group_entries = 8;
                const double tgd = time1([&] { moe::gate_up_tile(ex, tpd, x_dev, rows, xh, th, nullptr); });
                const double tdd = time1([&] { moe::down_tile(ex, tpd, th, ty, nullptr); });
                std::printf("  %3d rows (direct max=8)   :               (gate_up %.1f us %.0f GB/s, down %.1f us %.0f GB/s)\n",
                            rows, tgd, distinct * 2 * mat_bytes / tgd * 1e-3, tdd, distinct * mat_bytes / tdd * 1e-3);
            }
            cudaEventDestroy(a); cudaEventDestroy(b);
            cudaFree(dgi);
        };
        std::printf("microbench, tile (moe_plan included), per call:\n");
        for (const auto& [rows, spread] : {std::pair<int, int>{1, E}, {2, E}, {8, E}, {16, E}, {32, E}, {64, E}, {128, E}, {64, 24}}) {
            bench_tile(rows, spread, choices(rows, spread), dgx);
        }
        // extended checks & 160-row microbench use an isolated RNG so the original microbench draws never drift
        std::mt19937 rng_ext(0x5A17C0DEu);
        std::normal_distribution<float> nd_ext(0.0f, 1.0f);
        std::vector<float> gx_ext((size_t) RW_EXT * H);
        for (float& v : gx_ext) v = nd_ext(rng_ext);
        for (int t = 0; t < RW_EXT; ++t) gx_ext[(size_t) t * H + rng_ext() % H] *= 12.0f;
        float* dgx_ext = up(gx_ext);
        bench_tile(160, E, choices_from(rng_ext, 160, E), dgx_ext);
        int dev = 0, integrated = 0, sms = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
        CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        const bool is_compact = integrated != 0 && sms > 0 && sms <= 64;
        // extended width invariance: row 5 alone vs windows of 2, 8, 31, 64, 128 and 160 rows
        std::printf("tile extended width invariance (2..160 rows, isolated RNG):\n");
        {
            int bad_ext = 0;
            for (const int spread : {E, 12}) {
                const auto all = choices_from(rng_ext, RW_EXT, spread);
                std::vector<float> y1, h1;
                run_for(ex, dtb, dgx_ext, F, 5, 1, std::vector<int32_t>(all.begin() + 5 * K, all.begin() + 6 * K), y1, h1);
                for (const auto& [t0, n] : {std::pair<int, int>{4, 2}, {2, 8}, {0, 31}, {0, 64}, {0, 128}, {0, 160}}) {
                    std::vector<float> yy, hh;
                    run_for(ex, dtb, dgx_ext, F, t0, n,
                            std::vector<int32_t>(all.begin() + (size_t) t0 * K, all.begin() + (size_t) (t0 + n) * K), yy, hh);
                    const int row = 5 - t0;
                    const bool same = !std::memcmp(&yy[(size_t) row * K * H], y1.data(), (size_t) K * H * 4) &&
                                      !std::memcmp(&hh[(size_t) row * K * F], h1.data(), (size_t) K * F * 4);
                    std::printf("  experts from %3d, window of %3d rows, token at row %d: h and y %s\n", spread, n, row,
                                same ? "bitwise equal" : "DIFFER");
                    bad_ext += !same;
                }
            }
            fails += bad_ext != 0;
        }
        // PDL parity: PdlScope(true) and PdlScope(true, true) must match plain bit for bit with exact pdl_count()
        std::printf("tile PDL parity (PdlScope(true) and PdlScope(true, true) vs plain, spread %d and 12):\n", E);
        {
            int bad_pdl = 0;
            for (const int spread : {E, 12}) {
                const auto all = choices_from(rng_ext, RW_EXT, spread);
                for (const int n : {1, 2, 8, 31, 64, 128, 160}) {
                    const std::vector<int32_t> gi(all.begin(), all.begin() + (size_t) n * K);
                    std::vector<float> y_plain, h_plain, y_pdl, h_pdl, y_fp, h_fp;
                    run_for(ex, dtb, dgx_ext, F, 0, n, gi, y_plain, h_plain, false, false);
                    basalt::kernels::pdl_count() = 0;
                    run_for(ex, dtb, dgx_ext, F, 0, n, gi, y_pdl, h_pdl, true, false);
                    const long c_pdl = basalt::kernels::pdl_count();
                    basalt::kernels::pdl_count() = 0;
                    run_for(ex, dtb, dgx_ext, F, 0, n, gi, y_fp, h_fp, true, true);
                    const long c_fp = basalt::kernels::pdl_count();
                    const long exp_pdl = (n == 1 && !is_compact) ? 2 : 3;
                    const long exp_fp = exp_pdl - 1;
                    const bool eq_pdl = c_pdl == exp_pdl && !std::memcmp(y_pdl.data(), y_plain.data(), y_plain.size() * 4) &&
                                        !std::memcmp(h_pdl.data(), h_plain.data(), h_plain.size() * 4);
                    const bool eq_fp = c_fp == exp_fp && !std::memcmp(y_fp.data(), y_plain.data(), y_plain.size() * 4) &&
                                       !std::memcmp(h_fp.data(), h_plain.data(), h_plain.size() * 4);
                    std::printf("  spread %3d, %3d rows (%4d pairs): PdlScope(true) %s (%ld/%ld pdl), "
                                "PdlScope(true, true) %s (%ld/%ld pdl)\n",
                                spread, n, n * K, eq_pdl ? "bitwise equal" : "DIFFER", c_pdl, exp_pdl,
                                eq_fp ? "bitwise equal" : "DIFFER", c_fp, exp_fp);
                    bad_pdl += !eq_pdl + !eq_fp;
                }
            }
            fails += bad_pdl != 0;
        }
        // TP shard width F = 256: accuracy vs double ref, bitwise width invariance, and PDL parity (Down256 / DownWide256)
        std::printf("tile TP shard width F=256 (accuracy, width invariance, and PDL parity):\n");
        {
            constexpr int F256 = 256;
            const size_t blob256 = moe::blob_bytes(H, F256), tail256 = moe::tail_offset(H, F256);
            const size_t mat256 = (size_t) F256 * (H / 64) * 36;
            const size_t drow512 = (size_t) (F / 64) * 36, drow256 = (size_t) (F256 / 64) * 36;
            std::vector<uint8_t> hexp256((size_t) E * blob256, 0);
            for (int e = 0; e < E; ++e) {
                uint8_t* b = &hexp256[(size_t) e * blob256];
                std::memcpy(b, gate[e].bytes.data(), mat256);
                std::memcpy(b + mat256, upm[e].bytes.data(), mat256);
                for (int r = 0; r < H; ++r)
                    std::memcpy(b + 2 * mat256 + (size_t) r * drow256, &dn[e].bytes[(size_t) r * drow512], drow256);
                const float tail[4] = {(float) sg[e], (float) su[e], (float) sd[e], 0.0f};
                std::memcpy(b + tail256, tail, 16);
            }
            uint8_t* dexp256 = up(hexp256);
            const moe::Experts ex256{dexp256, blob256, E, H, F256};
            std::vector<unsigned long long> tb256(E);
            for (int e = 0; e < E; ++e) tb256[(size_t) e] = (unsigned long long) (uintptr_t) (dexp256 + (size_t) e * blob256);
            unsigned long long* dtb256 = up(tb256);
            const auto all256 = choices_from(rng_ext, RW_EXT, E);
            {
                const int n = 8;
                const std::vector<int32_t> gi(all256.begin(), all256.begin() + (size_t) n * K);
                std::vector<float> y256, h256;
                run_for(ex256, dtb256, dgx_ext, F256, 0, n, gi, y256, h256);
                Stat sh, sy;
                double hmax = 0, ymax = 0;
                for (int p = 0; p < n * K; p += 3) {
                    const int t = p / K, e = gi[(size_t) p];
                    std::vector<double> xr(H);
                    for (int c = 0; c < H; ++c) xr[(size_t) c] = __half2float(__float2half_rn(gx_ext[(size_t) t * H + c]));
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
                report("gate_up_tile (F=256)", "double, f16 activations", sh, 2e-3, hmax);
                report("down_tile (F=256)", "double, the kernel's f16 h", sy, 1e-4, ymax);
            }
            int bad_256 = 0;
            {
                std::vector<float> y1, h1;
                run_for(ex256, dtb256, dgx_ext, F256, 5, 1,
                        std::vector<int32_t>(all256.begin() + 5 * K, all256.begin() + 6 * K), y1, h1);
                for (const auto& [t0, n] : {std::pair<int, int>{2, 8}, {0, 128}, {0, 160}}) {
                    std::vector<float> yy, hh;
                    run_for(ex256, dtb256, dgx_ext, F256, t0, n,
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
            for (const int n : {1, 8, 128, 160}) {
                const std::vector<int32_t> gi(all256.begin(), all256.begin() + (size_t) n * K);
                std::vector<float> y_plain, h_plain, y_pdl, h_pdl, y_fp, h_fp;
                run_for(ex256, dtb256, dgx_ext, F256, 0, n, gi, y_plain, h_plain, false, false);
                basalt::kernels::pdl_count() = 0;
                run_for(ex256, dtb256, dgx_ext, F256, 0, n, gi, y_pdl, h_pdl, true, false);
                const long c_pdl = basalt::kernels::pdl_count();
                basalt::kernels::pdl_count() = 0;
                run_for(ex256, dtb256, dgx_ext, F256, 0, n, gi, y_fp, h_fp, true, true);
                const long c_fp = basalt::kernels::pdl_count();
                const long exp_pdl = (n == 1 && !is_compact) ? 2 : 3;
                const long exp_fp = exp_pdl - 1;
                const bool eq_pdl = c_pdl == exp_pdl && !std::memcmp(y_pdl.data(), y_plain.data(), y_plain.size() * 4) &&
                                    !std::memcmp(h_pdl.data(), h_plain.data(), h_plain.size() * 4);
                const bool eq_fp = c_fp == exp_fp && !std::memcmp(y_fp.data(), y_plain.data(), y_plain.size() * 4) &&
                                   !std::memcmp(h_fp.data(), h_plain.data(), h_plain.size() * 4);
                std::printf("  F=256 %3d rows (%4d pairs): PdlScope(true) %s (%ld/%ld pdl), "
                            "PdlScope(true, true) %s (%ld/%ld pdl)\n",
                            n, n * K, eq_pdl ? "bitwise equal" : "DIFFER", c_pdl, exp_pdl,
                            eq_fp ? "bitwise equal" : "DIFFER", c_fp, exp_fp);
                bad_256 += !eq_pdl + !eq_fp;
            }
            fails += bad_256 != 0;
            cudaFree(dtb256); cudaFree(dexp256);
        }
        cudaFree(dgx_ext);
        cudaFree(dtb); cudaFree(dgx); cudaFree(xh); cudaFree(th); cudaFree(ty); cudaFree(tptr); cudaFree(tst); cudaFree(tng);
        cudaFree(tdst); cudaFree(ttok);
    }

    // ---- microbench: microseconds a call and the weight bytes the pairs read a second
    std::printf("microbench (RTX power limit as set on the card), per call:\n");
    auto bench = [&](const char* name, int rows, auto&& fn, double bytes) {
        for (int i = 0; i < 5; ++i) fn();
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        const int it = 200;
        for (int i = 0; i < it; ++i) fn();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms;
        cudaEventElapsedTime(&ms, a, b);
        const double us = 1000.0 * ms / it;
        std::printf("  %-10s %2d rows  %8.1f us   %s%7.1f GB/s of expert weights read\n", name, rows, us, bytes > 0 ? "" : "(not weight bound) ", bytes > 0 ? bytes / us * 1e-3 : 0.0);
    };
    for (int rows : {1, 8, 32}) {
        float* l2; int32_t* i2; float* w2;
        CK(cudaMalloc(&l2, (size_t) rows * RR * 4)); CK(cudaMemset(l2, 0, (size_t) rows * RR * 4));
        CK(cudaMalloc(&i2, (size_t) rows * K * 4)); CK(cudaMalloc(&w2, (size_t) rows * K * 4));
        bench("router", rows, [&] { moe::router(dx, dw, rows, H, RR, l2, RR, nullptr); }, 0);
        bench("top_k", rows, [&] { moe::top_k(l2, RR, rows, E, K, i2, w2, nullptr); }, 0);
        cudaFree(l2); cudaFree(i2); cudaFree(w2);
    }
    std::printf("%s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
