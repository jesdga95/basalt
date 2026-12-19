// tests/kernels/gdn_mx8_out_test.cpp - gdn_recurrence_bf16's MXFP8 output (ym: the out projection's prefill::mxfp8
// activation planes written by the closing norm) against the BF16 rows (yn16) -> bf16_to_f16 -> quantize_f16 path.
// Every code and scale byte must be the same, for 32 and 48 value heads, a whole and a ragged chunk, a chunk with edge
// values (columns past FP16's range, an all-zero head, NaN gates) and a chunk whose gamma puts blocks' largest value
// exactly on a scale boundary (448 x 2^k) and one BF16 step above it; the state and history of the two runs too.
// The planes are also checked against a CPU rounding of the same FP16 values (per 32 values the smallest power-of-two
// scale that brings the largest magnitude within 448, codes to nearest even; NaN values against the other path only),
// against frozen hashes, and, dequantized, against a CPU double reference of the gated RMS norm (from the recurrence's
// BF16 output, z and gamma): max abs and max rel. --bench: us a call of the recurrence with each output, bf16_to_f16
// (not linked here: model code) and quantize_f16, and the bytes the norm's outputs move. Exit 77 without a GPU.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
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

namespace k = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

namespace {
std::mt19937 rng(7);
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_mx8_out_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
template <class T> T* dev(const std::vector<T>& v) {
    T* d = nullptr;
    ck(cudaMalloc(&d, v.size() * sizeof(T)), "cudaMalloc");
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return d;
}
template <class T> T* dev_n(size_t n) {
    T* d = nullptr;
    ck(cudaMalloc(&d, n * sizeof(T)), "cudaMalloc");
    ck(cudaMemset(d, 0, n * sizeof(T)), "cudaMemset");
    return d;
}
std::vector<uint8_t> host(const void* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<uint8_t> h(n);
    ck(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost), "D2H");
    return h;
}
uint16_t to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return (uint16_t) (u >> 16);
}
std::vector<uint16_t> bf_rows(size_t n, float sd) {
    std::normal_distribution<float> nd(0.0f, sd);
    std::vector<uint16_t> b(n);
    for (auto& x : b) x = to_bf(nd(rng));
    return b;
}

// The E4M3 code of x (|x| saturated at 448, to nearest, ties to the even code), as __nv_cvt_float_to_fp8 rounds it.
uint8_t e4m3_cpu(float x) {
    static std::vector<float> pos;   // the 127 finite non-negative codes' values, in code order (0x00..0x7E)
    if (pos.empty())
        for (int c = 0; c < 0x7F; ++c) {
            const int e = c >> 3, m = c & 7;
            pos.push_back(e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7));
        }
    const uint8_t sign = std::signbit(x) ? 0x80 : 0;
    const float a = std::fmin(std::fabs(x), 448.0f);
    int best = 0;
    for (int c = 1; c < 0x7F; ++c) {
        const float d = std::fabs(pos[(size_t) c] - a), db = std::fabs(pos[(size_t) best] - a);
        if (d < db || (d == db && (c & 1) == 0)) best = c;
    }
    return (uint8_t) (sign | best);
}

// The planes of FP16 rows [T][VD] on the CPU: per 32 values the UE8M0 scale byte and the codes.
void planes_cpu(const std::vector<uint16_t>& f16, int64_t T, int64_t VD, std::vector<uint8_t>& out) {
    const size_t sc = mx::scale_off(T, VD);
    out.assign(sc + (size_t) T * VD / 32, 0);
    for (size_t b = 0; b < (size_t) T * VD / 32; ++b) {
        float v[32], amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            __half h;
            std::memcpy(&h, &f16[b * 32 + j], 2);
            v[j] = __half2float(h);
            if (!std::isnan(v[j])) amax = std::fmax(amax, std::fabs(v[j]));
        }
        int e = -127;   // the smallest power of two 2^e with amax / 2^e <= 448
        if (amax > 0.0f)
            while (e < 127 && std::ldexp(448.0f, e) < amax) ++e;
        const uint8_t sb = amax > 0.0f ? (uint8_t) (e + 127) : 0;
        out[sc + b] = sb;
        // an all-zero block: inv 0, so each code is that of a signed zero (0x80 for -0)
        for (int j = 0; j < 32; ++j)
            out[b * 32 + j] = amax > 0.0f ? e4m3_cpu(std::ldexp(v[j], -e)) : (uint8_t) (std::signbit(v[j]) ? 0x80 : 0);
    }
}

uint64_t fnv(const std::vector<uint8_t>& v) {
    uint64_t x = 1469598103934665603ull;
    for (uint8_t b : v) x = (x ^ b) * 1099511628211ull;
    return x;
}
double bf2d(uint16_t u) {
    const uint32_t w = (uint32_t) u << 16;
    float f;
    std::memcpy(&f, &w, 4);
    return (double) f;
}
double e4m3_val(uint8_t c) { return (double) __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) c, __NV_E4M3))); }
// frozen FNV-1a 64 of the planes (codes and scales, act_bytes) from the yn16 -> bf16_to_f16 -> quantize_f16 path at
// the base revision, per case
struct Frozen {
    int hv;
    int64_t T;
    bool edge;
    uint64_t h;
};
const Frozen kFrozen[] = {
    {32, 3840, false, 0xa199198d68face11ull}, {32, 77, false, 0x32565d538d3c4241ull},
    {48, 3840, false, 0x78278101988fa47eull}, {48, 77, false, 0x9e388092347cca44ull},
    {32, 3840, true, 0xd179950d54147a3full},  {48, 77, true, 0xda12b50469c50f67ull},
};
const uint64_t kFrozenBound[] = {0xdea809b489662121ull, 0xf5c637f5c1c5e9d3ull};   // HV 32 T 77, HV 48 T 3840

// A block whose largest value sits on a scale boundary: per aimed column, gamma set so that the column's largest
// magnitude (at one token and head) is 448 x 2^k after the norm's BF16 rounding, or 450 x 2^k (the next BF16 value),
// with 448 x 2^k at least twice the rest of its block; gamma is found by bisection, since the rows read back are
// already rounded. `want_sb`: the scale byte the block must get.
struct Aim {
    size_t i;        // the value's index in the [T][VD] rows
    float v;         // its value after the norm
    uint8_t want_sb;
};
std::vector<Aim> aim_gamma(int HV, int64_t T, const uint16_t* dq, const uint16_t* dz, const std::vector<float>& cw,
                           const std::vector<float>& gate, const std::vector<float>& beta, const std::vector<float>& st0,
                           const std::vector<float>& hist, std::vector<float>& gamma) {
    const int64_t S = 128, VD = HV * S;
    float *dcw = dev(cw), *dg = dev(gate), *db = dev(beta), *dgm = dev(gamma), *st = dev(st0), *hi = dev(hist);
    uint16_t* y = dev_n<uint16_t>((size_t) T * VD);
    uint16_t* yn = dev_n<uint16_t>((size_t) T * VD);
    float* rm = dev_n<float>(T);
    void* work = dev_n<uint8_t>(k::gdn_work_bytes(T, HV));
    std::vector<uint8_t> b;
    const auto rows = [&] {   // the norm's BF16 rows for the current gamma, from the same state and history
        ck(cudaMemcpy(dgm, gamma.data(), gamma.size() * 4, cudaMemcpyHostToDevice), "gamma");
        ck(cudaMemcpy(st, st0.data(), st0.size() * 4, cudaMemcpyHostToDevice), "state");
        ck(cudaMemcpy(hi, hist.data(), hist.size() * 4, cudaMemcpyHostToDevice), "history");
        k::gdn_recurrence_bf16(st, hi, dq, dcw, dg, db, dz, dgm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr,
                               nullptr, yn, rm, HV);
        b = host(yn, (size_t) T * VD * 2);
    };
    const auto val = [&](size_t i) { return (float) bf2d((uint16_t) (b[2 * i] | (b[2 * i + 1] << 8))); };
    rows();
    struct Plan {
        int col, dk;
        bool above;
        size_t at = 0;
        float target = 0.0f, lo = 0.0f, hi = 0.0f;
        bool done = false;
    };
    std::vector<Plan> plan = {{5, 0, false}, {40, 1, true}, {70, 2, false}, {100, 0, true}};
    std::vector<Aim> aims;
    for (Plan& a : plan) {
        const int blk = a.col / 32;
        float rest = 0.0f, best = 0.0f;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t h = 0; h < HV; ++h)
                for (int c = blk * 32; c < blk * 32 + 32; ++c) {
                    const size_t i = (size_t) t * VD + (size_t) h * S + (size_t) c;
                    const float v = std::fabs(val(i));
                    if (c != a.col) rest = std::max(rest, v);
                    else if (v > best) best = v, a.at = i;
                }
        int e = -30;
        while (std::ldexp(448.0f, e) < 2.0f * rest) ++e;
        e += a.dk;
        a.target = std::ldexp(a.above ? 450.0f : 448.0f, e);
        const float g = gamma[(size_t) a.col] * a.target / best;   // within the BF16 rounding of the aim
        a.lo = 0.98f * g;
        a.hi = 1.02f * g;
        gamma[(size_t) a.col] = g;
        aims.push_back({a.at, 0.0f, (uint8_t) (127 + e + (a.above ? 1 : 0))});
    }
    for (int it = 0; it < 40; ++it) {
        rows();
        bool all = true;
        for (Plan& a : plan) {
            if (a.done) continue;
            const float v = std::fabs(val(a.at));
            if (v == a.target) { a.done = true; continue; }
            all = false;
            (v < a.target ? a.lo : a.hi) = gamma[(size_t) a.col];
            gamma[(size_t) a.col] = 0.5f * (a.lo + a.hi);
        }
        if (all) break;
    }
    for (size_t j = 0; j < plan.size(); ++j) aims[j].v = std::signbit(val(plan[j].at)) ? -plan[j].target : plan[j].target;
    for (void* d : {(void*) dcw, (void*) dg, (void*) db, (void*) dgm, (void*) st, (void*) hi, (void*) y, (void*) yn,
                    (void*) rm, work})
        cudaFree(d);
    return aims;
}

// edge: gamma x 1e5 on columns 3 and 77 (values past FP16's range, clamped), value head 5 of every token with z = 0
// (an all-zero head: zero blocks, scale byte 0), z = NaN at a few places (NaN values in a block)
bool run(int HV, int64_t T, bool bench, bool edge, bool bound = false) {
    const int64_t S = 128, C = 2 * 16 * S + HV * S, VD = HV * S;
    const std::vector<uint16_t> qb = bf_rows((size_t) T * C, 0.5f);
    std::vector<uint16_t> zb = bf_rows((size_t) T * VD, 1.0f);
    std::vector<float> cw((size_t) C * 4), hist((size_t) C * 3), gate((size_t) T * HV), beta((size_t) T * HV),
        st0((size_t) S * HV * S), gamma(S);
    std::normal_distribution<float> nd(0.0f, 0.3f), ns(0.0f, 0.05f), ng(1.0f, 0.2f);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (auto& v : cw) v = nd(rng);
    for (auto& v : hist) v = nd(rng);
    for (size_t i = 0; i < gate.size(); ++i) { gate[i] = -0.5f * u(rng); beta[i] = u(rng); }
    for (auto& v : st0) v = ns(rng);
    for (auto& v : gamma) v = ng(rng);
    if (edge) {
        gamma[3] *= 1e5f;
        gamma[77] *= 1e5f;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < S; ++c) zb[(size_t) t * VD + 5 * S + c] = 0;
        for (int i = 0; i < 16; ++i) zb[(size_t) (rng() % (uint32_t) T) * VD + rng() % (uint32_t) VD] = 0x7FC0;
    }
    const uint16_t* dq = dev(qb);
    const uint16_t* dz = dev(zb);
    const std::vector<Aim> aims = bound ? aim_gamma(HV, T, dq, dz, cw, gate, beta, st0, hist, gamma) : std::vector<Aim>{};
    float *dcw = dev(cw), *dg = dev(gate), *db = dev(beta), *dgm = dev(gamma);
    float *s1 = dev(st0), *s2 = dev(st0), *h1 = dev(hist), *h2 = dev(hist);
    uint16_t* y = dev_n<uint16_t>((size_t) T * VD);   // the recurrence's output rows (BF16), the norm's input
    void* work = dev_n<uint8_t>(k::gdn_work_bytes(T, HV));
    // the path it replaces: BF16 rows, their FP16 copy, quantize_f16
    uint16_t* yn16 = dev_n<uint16_t>((size_t) T * VD);
    float* rowmax = dev_n<float>(T);
    k::gdn_recurrence_bf16(s1, h1, dq, dcw, dg, db, dz, dgm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr, nullptr,
                           yn16, rowmax, HV);
    std::vector<uint8_t> b = host(yn16, (size_t) T * VD * 2);
    std::vector<uint16_t> f16((size_t) T * VD);
    for (size_t i = 0; i < f16.size(); ++i) {
        const uint32_t w = (uint32_t) (b[2 * i] | (b[2 * i + 1] << 8)) << 16;
        float f;
        std::memcpy(&f, &w, 4);
        if (!std::isnan(f)) f = std::fmin(std::fmax(f, -65504.0f), 65504.0f);
        const __half h = __float2half_rn(f);
        std::memcpy(&f16[i], &h, 2);
    }
    uint16_t* x16 = dev(f16);
    const size_t pb = mx::act_bytes(T, VD);
    uint8_t* p1 = dev_n<uint8_t>(pb);
    uint8_t* p2 = dev_n<uint8_t>(pb);
    mx::quantize_f16(x16, T, VD, VD, p1, nullptr);
    // the fused path
    k::gdn_recurrence_bf16(s2, h2, dq, dcw, dg, db, dz, dgm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr, nullptr,
                           nullptr, nullptr, HV, nullptr, nullptr, p2);
    const std::vector<uint8_t> a1 = host(p1, pb), a2 = host(p2, pb);
    const size_t sc = mx::scale_off(T, VD);
    std::vector<uint8_t> ref;
    planes_cpu(f16, T, VD, ref);
    size_t bad_codes = 0, bad_scales = 0, cpu_codes = 0, cpu_scales = 0, nans = 0, clamped = 0, zero_blocks = 0;
    for (size_t i = 0; i < (size_t) T * VD; ++i) {
        bad_codes += a1[i] != a2[i];
        __half h;
        std::memcpy(&h, &f16[i], 2);
        const float fv = __half2float(h);
        if (std::isnan(fv)) { ++nans; continue; }
        clamped += std::fabs(fv) == 65504.0f;
        cpu_codes += ref[i] != a2[i];
    }
    for (size_t i = sc; i < sc + (size_t) T * VD / 32; ++i) zero_blocks += a2[i] == 0;
    for (size_t i = sc; i < sc + (size_t) T * VD / 32; ++i) {
        bad_scales += a1[i] != a2[i];
        cpu_scales += ref[i] != a2[i];
    }
    const bool same_state = host(s1, st0.size() * 4) == host(s2, st0.size() * 4) && host(h1, C * 12) == host(h2, C * 12);
    // frozen hashes of the yn16 path's planes
    const uint64_t hp = fnv(a1);
    uint64_t want = 0;
    for (const Frozen& f : kFrozen)
        if (!bound && f.hv == HV && f.T == T && f.edge == edge) want = f.h;
    if (bound) want = kFrozenBound[HV == 32 ? 0 : 1];
    // the aimed blocks: their largest FP16 value as aimed, the scale byte of the boundary (or the next one above it)
    size_t aimed = 0;
    for (const Aim& a : aims) {
        __half h;
        std::memcpy(&h, &f16[a.i], 2);
        aimed += __half2float(h) == a.v && a2[sc + a.i / 32] == a.want_sb;
    }
    // the planes dequantized against the gated RMS norm in double, from the BF16 rows the norm read (finite values)
    const std::vector<uint8_t> yb = host(y, (size_t) T * VD * 2);
    double max_abs = 0.0, max_ref = 0.0, max_rel = 0.0;
    std::vector<std::pair<double, double>> err;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t h = 0; h < HV; ++h) {
            const size_t base = (size_t) t * VD + (size_t) h * S;
            double ss = 0.0;
            for (int64_t c = 0; c < S; ++c) {
                const double o = bf2d((uint16_t) (yb[2 * (base + c)] | (yb[2 * (base + c) + 1] << 8)));
                ss += o * o;
            }
            const double inv = 1.0 / std::sqrt(ss / (double) S + 1e-6);
            for (int64_t c = 0; c < S; ++c) {
                const double o = bf2d((uint16_t) (yb[2 * (base + c)] | (yb[2 * (base + c) + 1] << 8)));
                const double zv = bf2d(zb[base + c]);
                const double ref_v = o * inv * (double) gamma[(size_t) c] * (zv / (1.0 + std::exp(-zv)));
                if (!std::isfinite(ref_v) || std::fabs(ref_v) > 65504.0) continue;   // NaN gates, clamped columns
                const size_t i = base + c;
                const double got = e4m3_val(a2[i]) * std::ldexp(1.0, (int) a2[sc + i / 32] - 127);
                err.emplace_back(std::fabs(got - ref_v), std::fabs(ref_v));
                max_abs = std::max(max_abs, std::fabs(got - ref_v));
                max_ref = std::max(max_ref, std::fabs(ref_v));
            }
        }
    for (const auto& [d, r] : err)
        if (r >= 1e-3 * max_ref) max_rel = std::max(max_rel, d / r);
    const bool ok = bad_codes == 0 && bad_scales == 0 && same_state && cpu_codes == 0 && cpu_scales == 0 && want == hp &&
                    aimed == aims.size();
    if (bound)
        std::printf("HV %d T %lld boundary: %zu / %zu aimed blocks with their largest value at 448 x 2^k (scale byte 127 + k) "
                    "or 450 x 2^k (128 + k)\n", HV, (long long) T, aimed, aims.size());
    std::printf("HV %d T %lld%s: %zu / %lld codes and %zu / %lld scale bytes differ, state and history %s; against the CPU "
                "rounding %zu codes and %zu scale bytes differ (%zu NaN, %zu clamped values, %zu zero blocks); hash "
                "%016llx %s: %s\n    vs the gated RMS norm in double (dequantized planes): max_abs %.3e, max_abs / max|ref| "
                "%.3e, max rel (|ref| >= 1e-3 max|ref|) %.3e\n",
                HV, (long long) T, edge ? " edge" : bound ? " boundary" : "", bad_codes, (long long) (T * VD), bad_scales, (long long) (T * VD / 32),
                same_state ? "the same" : "DIFFER", cpu_codes, cpu_scales, nans, clamped, zero_blocks,
                (unsigned long long) hp, want == 0 ? "NOT FROZEN" : want == hp ? "frozen OK" : "FROZEN DIFFERS",
                ok ? "OK" : "FAIL", max_abs, max_ref > 0.0 ? max_abs / max_ref : 0.0, max_rel);
    if (bench) {
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "ev");
        ck(cudaEventCreate(&e1), "ev");
        const auto time = [&](auto&& f) {
            for (int i = 0; i < 3; ++i) f();
            ck(cudaEventRecord(e0), "rec");
            for (int i = 0; i < 20; ++i) f();
            ck(cudaEventRecord(e1), "rec");
            ck(cudaEventSynchronize(e1), "sync");
            float ms = 0.0f;
            ck(cudaEventElapsedTime(&ms, e0, e1), "el");
            return 1000.0 * ms / 20;
        };
        const double us_old = time([&] {
            k::gdn_recurrence_bf16(s1, h1, dq, dcw, dg, db, dz, dgm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr,
                                   nullptr, yn16, rowmax, HV);
        });
        const double us_cv = 0.0;   // bf16_to_f16 is qwen4exp's model code, not linked here: the sum is a lower bound
        const double us_q = time([&] { mx::quantize_f16(x16, T, VD, VD, p1, nullptr); });
        const double us_new = time([&] {
            k::gdn_recurrence_bf16(s2, h2, dq, dcw, dg, db, dz, dgm, 1e-6f, work, y, T, nullptr, k::GdnGate::Silu, nullptr,
                                   nullptr, nullptr, nullptr, HV, nullptr, nullptr, p2);
        });
        // bytes the norm's outputs move: BF16 rows written; bf16_to_f16 reads and writes them; quantize_f16 reads FP16
        // rows and writes the planes; the planes written directly
        const double n = (double) T * VD, planes = (double) pb;
        const double old_bytes = 2 * n + 4 * n + 2 * n + planes, new_bytes = planes;
        const double us_old_all = us_old + us_cv + us_q;
        std::printf("| %d | %lld | %.1f | %.1f | %.1f | %.1f | %.1f | %+.1f %% | %.3f | %.3f | %.0f |\n", HV, (long long) T,
                    us_old, us_cv, us_q, us_old_all, us_new, 100.0 * (us_new - us_old_all) / us_old_all, old_bytes / 1e9,
                    new_bytes / 1e9, (2 * n + planes) / us_q * 1e-3);
    }
    return ok;
}
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("gdn_mx8_out_test: no CUDA device, skipped\n");
        return 77;
    }
    bool ok = true;
    if (bench)
        std::printf("| value heads | T | recurrence + BF16 rows us | bf16_to_f16 us (not timed) | quantize_f16 us | sum us (lower bound) | recurrence + "
                    "MXFP8 planes us | change | GB moved after the norm (BF16 path) | GB (planes) | quantize_f16 GB/s (FP16 read + planes written) |\n"
                    "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    for (int hv : {32, 48})
        for (int64_t T : {(int64_t) 3840, (int64_t) 77}) ok &= run(hv, T, bench, false);
    if (!bench) {
        ok &= run(32, 3840, false, true);
        ok &= run(48, 77, false, true);
        ok &= run(32, 77, false, false, true);
        ok &= run(48, 3840, false, false, true);
    }
    std::printf("gdn_mx8_out_test: %s\n", ok ? "all bitwise equal" : "FAILED");
    return ok ? 0 : 1;
}
