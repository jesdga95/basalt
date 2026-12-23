// tests/kernels/exl3_gpu_parity.cpp - the EXL3 experts' GPU decode and prompt kernels (exl3_kernels.hpp).
//
//     build/exl3_gpu_parity            random blobs at the model's geometry, every bitrate
//     build/exl3_gpu_parity --bench    the grouped decode kernels and the fp16 dequantizer: us per call, GB/s
//
// The reference is the format's decoder in double: exl3_dequant_inner (the fp16 codebook values), the transforms, a
// SwiGLU expert.  Per bitrate (1 .. 8 in half-bit steps, 1.5 / 2.5 / 3.5 included, at 2560 x 640):
// (a) native_expert_act_rows + native_expert_grouped within a tolerance of the reference (max abs and relative error
// printed);
// (b) an entry's result does not depend on the other entries of the call: it is bit for bit the same alone, in an
// expert's pass of any width 1 .. 8 at any position, in a call of several groups, and with one block row striding
// over the groups;
// (c) the prompt path's dequantizer against the original-basis weights in double, within an fp16 rounding;
// (d) native_expert_layout / native_expert_supported / the scratch sizes agree with native_fmt's layout.
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;
using namespace exl3_reference;

namespace {
constexpr int kMaxWidth = 8;                                      // the widest pass of one expert tested
constexpr double kRelTol = 1e-4;

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

// max abs, the aggregate L1 ratio, and the largest per-element ratio with the reference floored at 5% of its mean
// magnitude; a non-finite result counts apart (and fails)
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
constexpr double kMaxRelTol = 1e-3;   // per element
bool err_ok(const Err& e) { return e.nonfinite == 0 && e.rel < kRelTol && e.max_rel < kMaxRelTol; }

// W = diag(suh) H inner H diag(svh) in double, w[r * n_in + k] (row r = output)
std::vector<double> weight_d(const std::vector<float>& inner, const uint8_t* suh, const uint8_t* svh, int n_in, int n_out) {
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

bool fmt_of(int k2, cpu::NativeFmt& f, int dk2 = 0) {
    std::string err;
    if (dk2 == 0) dk2 = k2;
    if (!cpu::native_fmt(cpu::kExl3TypeBase + k2, cpu::kExl3TypeBase + dk2, H, FF, f, err)) {
        std::printf("%s bpw: %s\n", bpw(k2).c_str(), err.c_str());
        return false;
    }
    return true;
}

// a PAIR1 type id from its rate n and codeword window (16 or 18)
inline int pair_type(int n, int window = 16) {
    return window == cpu::kStqPairW18Window ? cpu::kStqPairW18TypeBase + (n - cpu::kStqPairW18MinN) / 2
                                             : cpu::stq_pair_type_from_n(n);
}
inline std::string pair_lab(int n, int window = 16) {
    char b[32];
    std::snprintf(b, sizeof b, "PAIR1 %sn%d", window == 18 ? "W18 " : "", n);
    return b;
}
bool fmt_pair_of_w(int n, int window, cpu::NativeFmt& f, int dn = 0, int dwindow = 16) {
    std::string err;
    if (dn == 0) {
        dn = n;
        dwindow = window;
    }
    if (!cpu::native_fmt(pair_type(n, window), pair_type(dn, dwindow), H, FF, f, err)) {
        std::printf("%s/%s: %s\n", pair_lab(n, window).c_str(), pair_lab(dn, dwindow).c_str(), err.c_str());
        return false;
    }
    return true;
}
bool fmt_pair_of(int n, cpu::NativeFmt& f, int dn = 0) { return fmt_pair_of_w(n, 16, f, dn, 16); }

using Plan = std::vector<std::pair<int, std::vector<int>>>;   // (blob index, its entries' tokens); entry i writes row i

// device buffers for `groups` blobs, `cap` entries and `nt` tokens
struct Gpu {
    cpu::NativeFmt f;
    k::NativeExpertLayout L;
    int groups = 0, cap = 0;
    uint8_t* blobs = nullptr;
    void *act = nullptr, *scr = nullptr;
    float *x = nullptr, *out = nullptr;
    uint16_t *dq_gu = nullptr, *dq_d = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *count = nullptr, *dst = nullptr, *tok = nullptr;
    Gpu(const cpu::NativeFmt& fmt, int groups_, int cap_, int nt) : f(fmt), groups(groups_), cap(cap_) {
        L = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        CK(cudaMalloc(&blobs, f.bytes * groups));
        CK(cudaMalloc(&x, (size_t) nt * H * 4));
        CK(cudaMalloc(&act, (size_t) nt * k::native_expert_act_bytes(f)));
        CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(L, cap)));
        CK(cudaMalloc(&out, (size_t) cap * H * 4));
        CK(cudaMalloc(&dq_gu, (size_t) 2 * FF * H * 2));
        CK(cudaMalloc(&dq_d, (size_t) FF * H * 2));
        CK(cudaMalloc(&ptr, (size_t) groups * 8));
        CK(cudaMalloc(&start, (size_t) (groups + 1) * 4));
        CK(cudaMalloc(&count, 4));
        CK(cudaMalloc(&dst, (size_t) cap * 4));
        CK(cudaMalloc(&tok, (size_t) cap * 4));
    }
    ~Gpu() {
        for (void* p : {(void*) blobs, act, scr, (void*) x, (void*) out, (void*) dq_gu, (void*) dq_d, (void*) ptr,
                        (void*) start, (void*) count, (void*) dst, (void*) tok})
            cudaFree(p);
    }
    // the plan's tables on the device
    void plan(const Plan& g) {
        std::vector<unsigned long long> hp;
        std::vector<int32_t> hs, hd, ht;
        for (const auto& [b, toks] : g) {
            hp.push_back((unsigned long long) (blobs + f.bytes * b));
            hs.push_back((int32_t) ht.size());
            for (const int t : toks) { hd.push_back((int32_t) ht.size()); ht.push_back(t); }
        }
        hs.push_back((int32_t) ht.size());
        const int32_t ng = (int32_t) g.size();
        CK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(start, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(count, &ng, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dst, hd.data(), hd.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tok, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
    }
    void run(const Plan& g, const float* xh, int nt, std::vector<float>& res, int64_t grid_groups, cudaStream_t s) {
        plan(g);
        size_t n = 0;
        for (const auto& b : g) n += b.second.size();
        CK(cudaMemcpy(x, xh, (size_t) nt * H * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(out, 0, (size_t) cap * H * 4));
        k::native_expert_act_rows(f, x, nt, act, s);
        k::native_expert_grouped(L, ptr, start, count, dst, tok, groups, cap, act, scr, out, s, grid_groups);
        res.resize(n * H);
        CK(cudaMemcpyAsync(res.data(), out, res.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
    }
};

struct Worst { double abs = 0, rel = 0, max_rel = 0; } g_worst;

// The reference decoder against a transcription of the stream layout that shares only the tile permutation (checked by
// its checksum against tools/convert/exl3.py) and the codebook constants: states from the tail-biting bit ring, mul1
// from its definition, tiles output-major.
int reference_checks() {
    int failures = 0;
    uint32_t psum = 0;
    for (int t = 0; t < 256; ++t) psum += (uint32_t) (t + 1) * cpu::kExl3Perm[t];
    if (psum != 4338624u) { std::printf("  tile permutation: checksum %u\n", psum); ++failures; }
    const double k_inv = (double) k::f32_from_f16(0x1eee), k_bias = (double) k::f32_from_f16(0xc931);
    std::mt19937 rng(7);
    for (const int k2 : kRates) {
        const int n_in = 32, n_out = 32, kt_n = n_in / 16;
        const size_t tile = (size_t) 16 * k2;
        std::vector<uint8_t> w((size_t) (n_out / 16) * kt_n * tile);
        for (auto& b : w) b = (uint8_t) rng();
        std::vector<float> got((size_t) n_in * n_out), want(got.size());
        cpu::exl3_dequant_inner(cpu::kExl3TypeBase + k2, w.data(), n_in, n_out, got.data());
        for (int nt = 0; nt < n_out / 16; ++nt)
            for (int kt = 0; kt < kt_n; ++kt) {
                const uint8_t* tb = w.data() + ((size_t) nt * kt_n + kt) * tile;
                auto bit = [&](int i) {   // MSB first, word 0 earliest, words little-endian
                    i %= 256 * k2 / 2;
                    uint32_t word;
                    std::memcpy(&word, tb + 4 * (i / 32), 4);
                    return (word >> (31 - i % 32)) & 1u;
                };
                for (int t = 0; t < 256; ++t) {
                    const int e = k2 % 2 == 0 ? (t + 1) * (k2 / 2) : ((t + 1) / 2) * k2 + (t % 2 == 0 ? k2 / 2 : 0);
                    uint32_t st = 0;
                    for (int i = e - 16; i < e; ++i) st = (st << 1) | bit(i + 256 * k2 / 2);
                    const uint32_t x = st * 0x83DCD12Du;
                    const int sum = (int) ((x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + (x >> 24));
                    const float v = k::f32_from_f16(k::f16_from_f32((float) ((1024 + sum) * k_inv + k_bias)));
                    want[(size_t) (16 * nt + cpu::kExl3Perm[t] % 16) * n_in + 16 * kt + cpu::kExl3Perm[t] / 16] = v;
                }
            }
        if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) {
            std::printf("  %s bpw: the reference decoder differs from the independent decode\n", bpw(k2).c_str());
            ++failures;
        }
    }
    std::printf("reference decoder vs an independent bit-ring decode (11 bitrates): %s\n", failures ? "DIFFER" : "equal");
    return failures;
}

// the independent PAIR1 decode: the bit ring, the pair codebook and the pair-major tile order, transcribed from
// Sushi's expert_exl3.zig and sharing nothing with the kernels
int pair_reference_checks() {
    int failures = 0;
    const double scale = 4096.0;
    std::mt19937 rng(11);
    for (const int window : {16, 18}) {
        const int n_lo = window == 18 ? cpu::kStqPairW18MinN : cpu::kStqPairMinN;
        for (int n = n_lo; n <= cpu::kStqPairMaxN; n += 2) {
            const int n_in = 32, n_out = 32, it = n_in / 16, ot = n_out / 16;
            const size_t tile = (size_t) 2 * n;
            std::vector<uint8_t> w((size_t) (ot / 2) * it * 2 * tile);
            for (auto& b : w) b = (uint8_t) rng();
            std::vector<float> got((size_t) n_in * n_out), want(got.size());
            cpu::stq_dequant_inner(pair_type(n, window), w.data(), n_in, n_out, got.data());
            const cpu::StqPair& p = cpu::stq_pair_row(n);
            auto bit = [&](const uint8_t* tb, int i) {   // MSB first, word 0 earliest, words little-endian
                i %= 16 * n;   // one tile is 2*n bytes = 16*n bits
                uint32_t word;
                std::memcpy(&word, tb + 4 * (i / 32), 4);
                return (word >> (31 - i % 32)) & 1u;
            };
            for (int nt = 0; nt < ot; ++nt)
                for (int kt = 0; kt < it; ++kt) {
                    const uint8_t* tb = w.data() + ((size_t) ((nt / 2) * it + kt) * 2 + (nt % 2)) * tile;
                    for (int j = 0; j < 128; ++j) {
                        const int e = ((2 * j + 2) * n) >> 4;
                        uint32_t cw = 0;
                        for (int i = e - window; i < e; ++i) cw = (cw << 1) | bit(tb, i + 16 * n);
                        const uint32_t product = cw * p.mult;
                        auto half_sum = [&](uint32_t h) {
                            const float lo = k::f32_from_f16((uint16_t) (h & 0xffffu));
                            const float hi = k::f32_from_f16((uint16_t) (h >> 16));
                            const uint16_t sum = k::f16_from_f32(lo + hi);
                            return k::f32_from_f16(k::f16_from_f32((float) (k::f32_from_f16(sum) * scale)));
                        };
                        const float w0 = half_sum(product & p.mask0);
                        const uint32_t rot = (product << p.rot) | (product >> (32 - p.rot));
                        const float w1 = half_sum(rot & p.mask1);
                        const int in = 2 * ((j / 4) % 4) + 8 * (j % 2), out = j / 16 + 8 * ((j % 4) / 2);
                        want[(size_t) (16 * nt + out) * n_in + 16 * kt + in] = w0;
                        want[(size_t) (16 * nt + out) * n_in + 16 * kt + in + 1] = w1;
                    }
                }
            if (std::memcmp(got.data(), want.data(), got.size() * 4) != 0) {
                std::printf("  PAIR1 W%d n%d: the reference decoder differs from the independent decode\n", window, n);
                ++failures;
            }
        }
    }
    std::printf("PAIR1 reference decoder vs an independent bit-ring decode (25 W16 rates + 11 W18 rates): %s\n",
                failures ? "DIFFER" : "equal");
    return failures;
}

// k2 / dk2: the mul1 bitrates; pair_n / pair_dn: the PAIR1 rates (0: the mul1 codebook), with their windows.
int gpu_parity(int k2, int dk2, cudaStream_t s, int pair_n = 0, int pair_dn = 0, int pair_w = 16, int pair_dw = 16) {
    cpu::NativeFmt f;
    if (pair_n) {
        if (!fmt_pair_of_w(pair_n, pair_w, f, pair_dn, pair_dw)) return 1;
    } else if (!fmt_of(k2, f, dk2)) {
        return 1;
    }
    const std::string lab = pair_n ? pair_lab(pair_n, pair_w) +
                                         (pair_dn != pair_n || pair_dw != pair_w ? "/" + pair_lab(pair_dn, pair_dw)
                                                                                 : "")
                                   : bpw(k2) + (dk2 != k2 ? "/" + bpw(dk2) : "");   // gate+up / down
    int failures = 0;
    // (d) the layout, support and sizes the engine reads
    {
        const auto L = k::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
        const bool ok = k::exl3_expert_supported(f.gu_type, f.d_type, H, FF) && L.bytes == f.bytes && L.up_off == f.up_off &&
                        L.down_off == f.down_off && L.gu_row == f.gu_row && L.d_row == f.d_row &&
                        k::native_expert_scratch_bytes(L, 8) >= k::exl3_expert_scratch_bytes(8, H, FF) &&
                        // the other models' check does not accept these types; this one refuses what it cannot run
                        !k::native_expert_supported(f.gu_type, f.d_type, H, FF) &&
                        !k::exl3_expert_supported(f.gu_type, 8, H, FF) && !k::exl3_expert_supported(f.gu_type, f.d_type, H + 64, FF) &&
                        k::native_expert_layout(f.gu_type, f.d_type, H, FF, 7.f).swiglu_limit == 7.f;
        if (!ok) { std::printf("  %s: GPU layout / support / sizes disagree with native_fmt\n", lab.c_str()); ++failures; }
    }
    std::mt19937 rng(200 + (unsigned) (pair_n ? 3000 + pair_n : k2));
    std::vector<uint8_t> blob[2] = {std::vector<uint8_t>(f.bytes), std::vector<uint8_t>(f.bytes)};
    Gpu g(f, 2, 2 * kMaxWidth, kMaxWidth);
    Ref ref[2];
    for (int b = 0; b < 2; ++b) {
        random_blob(f, blob[b].data(), rng);
        ref[b].decode(f, blob[b].data());
        CK(cudaMemcpy(g.blobs + f.bytes * b, blob[b].data(), f.bytes, cudaMemcpyHostToDevice));
    }
    std::vector<float> pool;
    inputs(pool, kMaxWidth, rng);
    // (a) five entries of one expert (a pass of four and one of one) and three of another (two and one)
    const Plan plan = {{0, {0, 1, 2, 0, 1}}, {1, {2, 0, 1}}};
    std::vector<double> want;
    for (const auto& [b, toks] : plan)
        for (const int t : toks) {
            want.resize(want.size() + H);
            ref[b].run(f, blob[b].data(), pool.data() + (size_t) t * H, want.data() + want.size() - H);
        }
    std::vector<float> got, one, strided;
    g.run(plan, pool.data(), kMaxWidth, got, 0, s);
    const Err e = err_of(got, want);
    const bool ok = err_ok(e);
    std::printf("%s gpu grouped vs double reference: max abs %.3e rel %.3e max element rel %.3e, %zu non-finite %s\n", lab.c_str(), e.max_abs,
                e.rel, e.max_rel, e.nonfinite, ok ? "ok" : "FAIL");
    g_worst.abs = std::max(g_worst.abs, e.max_abs);
    g_worst.rel = std::max(g_worst.rel, e.rel);
    g_worst.max_rel = std::max(g_worst.max_rel, e.max_rel);
    failures += !ok;
    // activation blocks that are zero or far below the float range's scale factors: token 0 has a zero block and a
    // block near 2^-115, token 1 is all zero, token 2 is entirely tiny (subnormal values included)
    {
        std::vector<float> sp = pool;
        for (int i = 0; i < 128; ++i) { sp[(size_t) i] = 0.f; sp[(size_t) (128 + i)] *= 3e-35f; }
        for (int i = 0; i < H; ++i) { sp[(size_t) H + i] = 0.f; sp[(size_t) 2 * H + i] = pool[(size_t) 2 * H + i] * (i % 2 ? 1e-36f : 1e-40f); }
        std::vector<double> w0(H);
        ref[0].run(f, blob[0].data(), sp.data(), w0.data());
        std::vector<float> r;
        g.run({{0, {0, 1, 2}}}, sp.data(), kMaxWidth, r, 0, s);
        const std::vector<float> r0(r.begin(), r.begin() + H);
        const Err e0 = err_of(r0, w0);
        bool z = true, tiny = true;
        for (int i = 0; i < H; ++i) {
            z = z && r[(size_t) H + i] == 0.f;
            tiny = tiny && std::isfinite(r[(size_t) 2 * H + i]) && std::fabs(r[(size_t) 2 * H + i]) < 1e-20f;
        }
        const bool tok_ok = err_ok(e0) && z && tiny;
        std::printf("%s gpu zero / tiny activation blocks: token 0 rel %.3e element rel %.3e, %zu non-finite; all-zero token %s; all-tiny token %s %s\n",
                    lab.c_str(), e0.rel, e0.max_rel, e0.nonfinite, z ? "exact zeros" : "NOT ZERO", tiny ? "finite" : "NOT FINITE",
                    tok_ok ? "ok" : "FAIL");
        failures += !tok_ok;
    }
    // (b) independence from the call's other entries, bit for bit
    g.run(plan, pool.data(), kMaxWidth, strided, 1, s);
    if (std::memcmp(strided.data(), got.data(), got.size() * 4) != 0) {
        std::printf("  %s gpu one block row striding over the groups: DIFFER\n", lab.c_str());
        ++failures;
    }
    size_t at = 0;
    for (const auto& [b, toks] : plan)
        for (const int t : toks) {
            g.run({{b, {t}}}, pool.data(), kMaxWidth, one, 0, s);
            if (std::memcmp(one.data(), got.data() + at, (size_t) H * 4) != 0) {
                std::printf("  %s gpu entry (blob %d, token %d) alone vs in the call: DIFFER\n", lab.c_str(), b, t);
                ++failures;
            }
            at += H;
        }
    // token 0 in a pass of every width at every position, the others from the pool; blob 1's entries ride along
    std::vector<float> alone;
    g.run({{0, {0}}}, pool.data(), kMaxWidth, alone, 0, s);
    int cases = 0, differ = 0;
    for (int w = 1; w <= kMaxWidth; ++w)
        for (int p = 0; p < w; ++p) {
            std::vector<int> toks((size_t) w);
            for (int i = 0; i < w; ++i) toks[(size_t) i] = i == p ? 0 : 1 + i % (kMaxWidth - 1);
            Plan pl = {{0, toks}, {1, {1, 2}}};
            g.run(pl, pool.data(), kMaxWidth, got, 0, s);
            ++cases;
            if (std::memcmp(got.data() + (size_t) p * H, alone.data(), (size_t) H * 4) != 0) {
                std::printf("  %s gpu token alone vs at %d of %d: DIFFER\n", lab.c_str(), p, w);
                ++differ;
            }
        }
    // the same floats at another row of the activations and the entries' result rows shuffled: the same bits
    {
        std::vector<float> moved = pool;
        std::memcpy(moved.data() + (size_t) (kMaxWidth - 1) * H, pool.data(), (size_t) H * 4);
        g.plan({{0, {1, kMaxWidth - 1, 2}}, {1, {3}}});
        const int32_t shuf[4] = {2, 0, 3, 1};   // entry i writes row shuf[i]
        CK(cudaMemcpy(g.dst, shuf, sizeof shuf, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(g.x, moved.data(), (size_t) kMaxWidth * H * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(g.out, 0, (size_t) g.cap * H * 4));
        k::native_expert_act_rows(f, g.x, kMaxWidth, g.act, s);
        k::native_expert_grouped(g.L, g.ptr, g.start, g.count, g.dst, g.tok, g.groups, g.cap, g.act, g.scr, g.out, s, 0);
        got.resize((size_t) 4 * H);
        CK(cudaMemcpyAsync(got.data(), g.out, got.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        if (std::memcmp(got.data() + (size_t) shuf[1] * H, alone.data(), (size_t) H * 4) != 0) {
            std::printf("  %s gpu token at another activation row and result row: DIFFER\n", lab.c_str());
            ++differ;
        }
    }
    if (differ) ++failures;
    std::printf("%s gpu token alone vs in passes of width 1..%d at every position: %d cases, %s\n", lab.c_str(),
                kMaxWidth, cases, differ ? "DIFFER" : "bit-identical");
    // (c) the prompt path's dequantizer: the original-basis weights, rounded once to fp16
    {
        const uint8_t* v = blob[0].data() + f.bytes - f.tail;
        k::exl3_dequant_gu_f16(g.L, g.blobs, g.dq_gu, s);
        k::exl3_dequant_down_f16(g.L, g.blobs, g.dq_d, s);
        std::vector<uint16_t> gu((size_t) 2 * FF * H), dn((size_t) FF * H);
        CK(cudaMemcpyAsync(gu.data(), g.dq_gu, gu.size() * 2, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(dn.data(), g.dq_d, dn.size() * 2, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const std::vector<double> wg = weight_d(ref[0].g, v, v + 2 * H, H, FF);
        const std::vector<double> wu = weight_d(ref[0].u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF);
        const std::vector<double> wd = weight_d(ref[0].d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H);
        // within an fp16 rounding of the double value (the float transforms add a little)
        size_t bad = 0;
        double worst = 0, max_abs = 0, sum_abs = 0, sum_ref = 0;
        size_t nonfinite = 0;
        auto cmp = [&](uint16_t bits, double w) {
            const double got_w = (double) k::f32_from_f16(bits), d = std::fabs(got_w - w);
            if (!std::isfinite(got_w)) { ++nonfinite; return; }
            const double ulp = std::ldexp(1.0, std::max(-14, std::ilogb(std::fabs(w) + 1e-30)) - 10);
            worst = std::max(worst, d / ulp);
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            sum_ref += std::fabs(w);
            bad += !(d <= 0.52 * ulp + 1e-7);
        };
        for (int r = 0; r < FF; ++r)
            for (int i = 0; i < H; ++i) {
                cmp(gu[(size_t) (2 * r) * H + i], wg[(size_t) r * H + i]);
                cmp(gu[(size_t) (2 * r + 1) * H + i], wu[(size_t) r * H + i]);
            }
        for (int r = 0; r < H; ++r)
            for (int i = 0; i < FF; ++i) cmp(dn[(size_t) r * FF + i], wd[(size_t) r * FF + i]);
        std::printf("%s gpu fp16 dequantizer vs the weights in double: max abs %.3e rel %.3e, worst %.3f ulp per element, %zu of %d beyond an fp16 rounding, %zu non-finite %s\n",
                    lab.c_str(), max_abs, sum_abs / (sum_ref + 1e-30), worst, bad, 3 * H * FF, nonfinite,
                    bad || nonfinite ? "FAIL" : "ok");
        failures += bad != 0 || nonfinite != 0;
    }
    return failures;
}

// the grouped decode kernels as the verify window runs them: `groups` experts of `per` entries each, distinct blobs.
// Warm: the same blobs every call.  Cold: calls rotate over a pool of blobs larger than the L2, so the weights come
// from memory.
void gpu_bench_fmt(const cpu::NativeFmt& f, const std::string& lab, int groups, int per, cudaStream_t s) {
    const int ne = groups * per;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    // a serving engine may hold the card: skip rather than abort the whole bench
    if (free_b / 4 < (size_t) groups * f.bytes + ((size_t) 64 << 20)) {
        std::printf("bench %s: skipped, %zu MiB free of %zu MiB\n", lab.c_str(), free_b >> 20, total_b >> 20);
        return;
    }
    const int rot = (int) std::max<size_t>(1, std::min<size_t>(256 / groups + 1, free_b / 4 / (f.bytes * groups)));
    Gpu g(f, groups * rot, ne, per);   // blobs [r * groups, (r + 1) * groups) are rotation r's
    std::mt19937 rng(3);
    std::vector<uint8_t> blob(f.bytes);
    Plan plan;
    for (int e = 0; e < groups; ++e) {
        random_blob(f, blob.data(), rng);
        for (int r = 0; r < rot; ++r) CK(cudaMemcpy(g.blobs + f.bytes * (size_t) (r * groups + e), blob.data(), f.bytes, cudaMemcpyHostToDevice));
        plan.push_back({e, {}});
        for (int i = 0; i < per; ++i) plan.back().second.push_back(i);
    }
    std::vector<float> x, res;
    inputs(x, per, rng);
    g.groups = groups;
    g.run(plan, x.data(), per, res, 0, s);
    // one pointer table per rotation
    std::vector<unsigned long long> tabs((size_t) rot * groups);
    for (int r = 0; r < rot; ++r)
        for (int e = 0; e < groups; ++e) tabs[(size_t) (r * groups + e)] = (unsigned long long) (g.blobs + f.bytes * (size_t) (r * groups + e));
    unsigned long long* d_tabs = nullptr;
    CK(cudaMalloc(&d_tabs, tabs.size() * 8));
    CK(cudaMemcpy(d_tabs, tabs.data(), tabs.size() * 8, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time = [&](int rotations, int it) {
        auto run = [&](int i) {
            k::native_expert_act_rows(f, g.x, per, g.act, s);
            k::native_expert_grouped(g.L, d_tabs + (size_t) (i % rotations) * groups, g.start, g.count, g.dst, g.tok, groups, ne,
                                     g.act, g.scr, g.out, s);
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
    const double mb = (double) f.bytes * groups / 1e6;
    std::printf("bench %s: %2d experts x %d token%s: warm %.1f us per call (%.0f GB/s), cold over %.0f MB %.1f us (%.0f GB/s) of %.1f MB weights\n",
                lab.c_str(), groups, per, per > 1 ? "s" : "", warm, mb / warm * 1e3, mb * rot, cold, mb / cold * 1e3, mb);
    if (groups == 1 && per == 1) {
        const int it = 200;
        for (int i = 0; i < 10; ++i) { k::exl3_dequant_gu_f16(g.L, g.blobs, g.dq_gu, s); k::exl3_dequant_down_f16(g.L, g.blobs, g.dq_d, s); }
        CK(cudaEventRecord(e0, s));
        for (int i = 0; i < it; ++i) {
            k::exl3_dequant_gu_f16(g.L, g.blobs, g.dq_gu, s);
            k::exl3_dequant_down_f16(g.L, g.blobs, g.dq_d, s);
        }
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        const double us = 1e3 * ms / it;
        std::printf("bench %s: fp16 dequantizer %.1f us per expert, %.0f GB/s of fp16 written\n", lab.c_str(), us,
                    3.0 * H * FF * 2 / (us * 1e3));
    }
    cudaFree(d_tabs);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

void gpu_bench(int k2, int groups, int per, cudaStream_t s) {
    cpu::NativeFmt f;
    if (!fmt_of(k2, f)) return;
    gpu_bench_fmt(f, bpw(k2) + " bpw", groups, per, s);
}

void gpu_bench_pair(int n, int groups, int per, cudaStream_t s) {
    cpu::NativeFmt f;
    if (!fmt_pair_of(n, f)) return;
    gpu_bench_fmt(f, pair_lab(n), groups, per, s);
}

// Clamped SwiGLU on PAIR1 GPU grouped kernel (`native_expert_grouped_clamped`) against double reference.
int pair_clamped_gpu_check(cudaStream_t s) {
    cpu::NativeFmt f;
    std::string err;
    constexpr float kLim = 0.5f;
    if (!cpu::native_fmt(pair_type(40), pair_type(26), H, FF, f, err, kLim)) {
        std::printf("pair_clamped_gpu_check: %s\n", err.c_str());
        return 1;
    }
    std::mt19937 rng(777);
    std::vector<uint8_t> blob(f.bytes);
    random_blob(f, blob.data(), rng);
    std::vector<float> x;
    inputs(x, 2, rng);
    for (float& v : x) v *= 4.0f;   // push gate/up past +-0.5

    // double reference with clamping
    std::vector<float> g((size_t) H * FF), u((size_t) H * FF), d((size_t) H * FF);
    cpu::stq_dequant_inner(f.gu_type, blob.data(), H, FF, g.data());
    cpu::stq_dequant_inner(f.gu_type, blob.data() + f.up_off, H, FF, u.data());
    cpu::stq_dequant_inner(f.d_type, blob.data() + f.down_off, FF, H, d.data());
    const uint8_t* v = blob.data() + f.bytes - f.tail;
    std::vector<double> want((size_t) 2 * H);
    for (int t = 0; t < 2; ++t) {
        std::vector<double> xd(x.begin() + (size_t) t * H, x.begin() + (size_t) (t + 1) * H), gg((size_t) FF),
            uu((size_t) FF), hh((size_t) FF);
        matrix_d(g, v, v + 2 * H, H, FF, xd.data(), gg.data());
        matrix_d(u, v + 2 * (H + FF), v + 2 * (2 * H + FF), H, FF, xd.data(), uu.data());
        for (int r = 0; r < FF; ++r) {
            const double gc = std::min(gg[(size_t) r], (double) kLim);
            const double uc = std::max(std::min(uu[(size_t) r], (double) kLim), -(double) kLim);
            hh[(size_t) r] = gc / (1.0 + std::exp(-gc)) * uc;
        }
        matrix_d(d, v + 4 * (H + FF), v + 4 * (H + FF) + 2 * FF, FF, H, hh.data(), want.data() + (size_t) t * H);
    }

    Gpu gpu(f, 1, 2, 2);
    CK(cudaMemcpy(gpu.blobs, blob.data(), f.bytes, cudaMemcpyHostToDevice));
    const Plan pl{{0, {0, 1}}};
    gpu.plan(pl);
    CK(cudaMemcpy(gpu.x, x.data(), (size_t) 2 * H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(gpu.out, 0, (size_t) 2 * H * 4));
    k::native_expert_act_rows(f, gpu.x, 2, gpu.act, s);
    k::native_expert_grouped_clamped(gpu.L, kLim, gpu.ptr, gpu.start, gpu.count, gpu.dst, gpu.tok, 1, 2, gpu.act,
                                     gpu.scr, gpu.out, s);
    std::vector<float> got((size_t) 2 * H);
    CK(cudaMemcpyAsync(got.data(), gpu.out, got.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    // also verify unclamped differs
    std::vector<float> plain;
    gpu.run(pl, x.data(), 2, plain, 0, s);
    const Err e = err_of(got, want);
    const bool diff = std::memcmp(got.data(), plain.data(), got.size() * 4) != 0;
    const bool ok = err_ok(e) && diff;
    std::printf("PAIR1 n40/n26 gpu clamped (lim=%.1f) vs double: max abs %.3e rel %.3e element rel %.3e %s\n", kLim,
                e.max_abs, e.rel, e.max_rel, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

// Multi-rate v8 bundled dispatch (`exl3_expert_grouped_v8`): mixed PAIR1 experts spanning KIND=1 (N<=42) and
// KIND=2 (N>=44), distinct (gu_type, d_type) pairs, and both NARROW (nc<=4) and wide (nc=6) entry counts
// must match separate `exl3_expert_grouped` calls bit-for-bit.
int pair_v8_grouped_check(cudaStream_t s) {
    constexpr int kG = 8, kT = 6;
    constexpr int kGuN[kG] = {24, 26, 40, 42, 44, 50, 56, 64};
    constexpr int kDnN[kG] = {26, 24, 42, 40, 56, 44, 64, 50};   // mixed KIND=1/KIND=2 and cross-paired gu/down rates
    // g0..3 W16 low rates and g4..7 W18 high rates: a mixed W16/W18 batch in one v8 launch
    constexpr int kGuW[kG] = {16, 16, 16, 16, 18, 18, 18, 18};
    constexpr int kDnW[kG] = {16, 16, 16, 16, 18, 18, 18, 18};
    constexpr float kLim = 10.0f;
    std::mt19937 rng(777);
    std::vector<float> x;
    inputs(x, kT, rng);
    const size_t vec_bytes = cpu::exl3_vec_bytes(H, FF);

    std::vector<cpu::NativeFmt> fmts(kG);
    std::vector<k::NativeExpertLayout> lays(kG);
    std::vector<std::vector<uint8_t>> h_blobs(kG);
    std::vector<uint8_t*> d_blobs(kG, nullptr);
    for (int g = 0; g < kG; ++g) {
        if (!fmt_pair_of_w(kGuN[g], kGuW[g], fmts[g], kDnN[g], kDnW[g])) return 1;
        lays[g] = k::exl3_expert_layout(fmts[g].gu_type, fmts[g].d_type, H, FF);
        h_blobs[g].resize(fmts[g].bytes);
        random_blob(fmts[g], h_blobs[g].data(), rng);
        CK(cudaMalloc(&d_blobs[g], fmts[g].bytes));
        CK(cudaMemcpy(d_blobs[g], h_blobs[g].data(), fmts[g].bytes, cudaMemcpyHostToDevice));
    }
    // Mix nc = 1, 2, 3, 4 (NARROW) and nc = 5, 6 (wide) across KIND=1 (g=0..3) and KIND=2 (g=4..7)
    const std::vector<std::vector<int>> g_toks = {
        {0, 2}, {1}, {0, 1, 2, 3, 4, 5}, {2, 4, 5},
        {0, 1, 2, 3, 4}, {3, 5}, {0, 1, 2, 3}, {4}
    };
    int kE = 0;
    for (const auto& v : g_toks) kE += (int) v.size();
    std::vector<unsigned long long> ptr(kG);
    std::vector<int32_t> start(kG + 1), dst(kE), tok(kE);
    std::vector<uint32_t> vec_off(kG), dn_off(kG);
    int ne = 0;
    for (int g = 0; g < kG; ++g) {
        ptr[g] = (unsigned long long) d_blobs[g];
        start[g] = ne;
        vec_off[g] = (uint32_t) (lays[g].bytes - vec_bytes);
        dn_off[g] = (uint32_t) lays[g].down_off;
        for (int t : g_toks[g]) {
            dst[ne] = kE - 1 - ne;   // reversed dst rows to verify ent_dst indexing
            tok[ne] = t;
            ++ne;
        }
    }
    start[kG] = ne;

    // Reference: separate `exl3_expert_grouped` call per expert
    float *d_x = nullptr, *d_out_ref = nullptr, *d_out_v8 = nullptr;
    void* d_scr = nullptr;
    CK(cudaMalloc(&d_x, (size_t) kT * H * 4));
    CK(cudaMalloc(&d_out_ref, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_out_v8, (size_t) kE * H * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(kE, H, FF)));
    CK(cudaMemcpy(d_x, x.data(), (size_t) kT * H * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0, (size_t) kE * H * 4));
    CK(cudaMemset(d_out_v8, 0, (size_t) kE * H * 4));

    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_ptr, kG * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (kG + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, kE * 4));
    CK(cudaMalloc(&d_tok, kE * 4));
    CK(cudaMalloc(&d_vo, kG * 4));
    CK(cudaMalloc(&d_do, kG * 4));
    CK(cudaMalloc(&d_gui, kG * 4));
    CK(cudaMalloc(&d_di, kG * 4));

    for (int g = 0; g < kG; ++g) {
        const int cnt = start[g + 1] - start[g];
        const int32_t st1[2] = {0, cnt}, ng1 = 1;
        CK(cudaMemcpy(d_ptr, &ptr[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_start, st1, 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ng, &ng1, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dst, dst.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok.data() + start[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
        k::exl3_expert_grouped(lays[g], d_ptr, d_start, d_ng, d_dst, d_tok, 1, cnt, d_x, d_scr, d_out_ref, s, 1, kLim);
    }

    // Bundled v8 dispatch: group by gu_type and d_type separately
    std::vector<int32_t> gu_idx, d_idx;
    std::vector<k::Exl3RateBucket> gu_b, d_b;
    bool gdone[kG] = {}, ddone[kG] = {};
    for (int g0 = 0; g0 < kG; ++g0) {
        if (!gdone[g0]) {
            const int off = (int) gu_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!gdone[g] && fmts[g].gu_type == fmts[g0].gu_type) { gdone[g] = true; gu_idx.push_back(g); }
            gu_b.push_back({fmts[g0].gu_type, off, (int) gu_idx.size() - off, lays[g0].up_off});
        }
        if (!ddone[g0]) {
            const int off = (int) d_idx.size();
            for (int g = g0; g < kG; ++g)
                if (!ddone[g] && fmts[g].d_type == fmts[g0].d_type) { ddone[g] = true; d_idx.push_back(g); }
            d_b.push_back({fmts[g0].d_type, off, (int) d_idx.size() - off, 0});
        }
    }
    const int32_t ng_all = kG;
    CK(cudaMemcpy(d_ptr, ptr.data(), kG * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, start.data(), (kG + 1) * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng_all, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vec_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, dn_off.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gui, gu_idx.data(), kG * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_di, d_idx.data(), kG * 4, cudaMemcpyHostToDevice));

    k::exl3_expert_grouped_v8(H, FF, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gu_b.data(), (int) gu_b.size(),
                              d_di, d_b.data(), (int) d_b.size(), kE, d_x, d_scr, d_out_v8, s, kLim);

    std::vector<float> h_ref((size_t) kE * H), h_v8((size_t) kE * H);
    CK(cudaMemcpyAsync(h_ref.data(), d_out_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaMemcpyAsync(h_v8.data(), d_out_v8, h_v8.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));

    const bool exact = std::memcmp(h_ref.data(), h_v8.data(), h_ref.size() * 4) == 0;
    std::printf("PAIR1 v8 bundled multi-rate (%d groups, %zu gu / %zu down buckets) vs separate: %s\n",
                kG, gu_b.size(), d_b.size(), exact ? "BIT-EXACT ok" : "DIFFER FAIL");

    // Band-pair cp.async (>= 512 blocks) and small-grid rows fallback (< 512 blocks on BOTH gu & down):
    // covers all 25 W16 PAIR1 rates (static + dynamic, KIND=1/2), nc=1..10 (NARROW/WIDE/multi-chunk), and NWARP=4/5/8,
    // plus mixed W16/W18 and all-W18 batches that stay on the optimized band-pair W18 path.
    bool exact_bp = true;
    const int cases[6][4] = {{H, FF, 25, 0}, {1024, 384, 25, 0}, {H, FF, 4, 0}, {1024, 384, 4, 0},
                             {H, FF, 25, 1}, {H, FF, 25, 2}};
    constexpr int kNR = (cpu::kStqPairMaxN - cpu::kStqPairMinN) / 2 + 1;
    constexpr int kNR18 = (cpu::kStqPairW18MaxN - cpu::kStqPairW18MinN) / 2 + 1;
    constexpr int kSmGu[4] = {24, 40, 48, 64}, kSmDn[4] = {64, 48, 40, 24}, kSmCnt[4] = {3, 6, 8, 9};
    for (int ci = 0; ci < 6; ++ci) {
        const int gH = cases[ci][0], gFF = cases[ci][1], kBGN = cases[ci][2];
        const int wmode = cases[ci][3];   // 0 W16, 1 mixed W16/W18 per rate, 2 all W18
        const bool mix_w18 = wmode == 1;
        const bool all_w18 = wmode == 2;
        std::vector<k::NativeExpertLayout> blays(kBGN);
        std::vector<uint8_t*> bblobs(kBGN, nullptr);
        std::vector<unsigned long long> bptr(kBGN);
        std::vector<int32_t> bstart(kBGN + 1), bdst, btok, bgui(kBGN), bdi(kBGN), bgu_t(kBGN), bd_t(kBGN);
        std::vector<uint32_t> bvo(kBGN), bdo(kBGN);
        std::vector<k::Exl3RateBucket> bgub, bdb;
        const size_t bvec = cpu::exl3_vec_bytes(gH, gFF);
        int bne = 0;
        for (int g = 0; g < kBGN; ++g) {
            cpu::NativeFmt bf;
            const int gn = kBGN == 4 ? kSmGu[g]
                                     : (all_w18 ? cpu::kStqPairW18MinN + 2 * (g % kNR18)
                                                : cpu::kStqPairMinN + 2 * (g % kNR));
            const int dn = kBGN == 4 ? kSmDn[g]
                                     : (all_w18 ? cpu::kStqPairW18MinN + 2 * ((g + 5) % kNR18)
                                                : cpu::kStqPairMinN + 2 * ((g + 5) % kNR));
            const int gw = all_w18 ? 18 : (mix_w18 ? (gn >= 48 ? 18 : 16) : 16);
            const int dw = all_w18 ? 18 : (mix_w18 ? (dn >= 48 ? 18 : 16) : 16);
            if (!fmt_pair_of_w(gn, gw, bf, dn, dw)) return 1;
            blays[g] = k::exl3_expert_layout(bf.gu_type, bf.d_type, gH, gFF);
            bgu_t[g] = bf.gu_type; bd_t[g] = bf.d_type;
            std::vector<uint8_t> hb(blays[g].bytes);
            const size_t tr = blays[g].bytes - bvec;
            for (size_t i = 0; i < tr; ++i) hb[i] = (uint8_t) rng();
            uint8_t* vp = hb.data() + tr;
            const int vn[6] = {gH, gFF, gH, gFF, gFF, gH};
            std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
            for (int m = 0; m < 6; ++m)
                for (int i = 0; i < vn[m]; ++i, vp += 2)
                    put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
            CK(cudaMalloc(&bblobs[g], blays[g].bytes));
            CK(cudaMemcpy(bblobs[g], hb.data(), blays[g].bytes, cudaMemcpyHostToDevice));
            bptr[g] = (unsigned long long) bblobs[g]; bstart[g] = bne;
            bvo[g] = (uint32_t) (blays[g].bytes - bvec); bdo[g] = (uint32_t) blays[g].down_off;
            const int cnt = kBGN == 4 ? kSmCnt[g] : (g == 0 ? 8 : g == 2 ? 6 : g == 7 ? 5 : g == 10 ? 7 : g == 13 ? 9 : g == 14 ? 10 : (1 + (g % 4)));
            for (int j = 0; j < cnt; ++j) { bdst.push_back(bne); btok.push_back(j % kT); ++bne; }
        }
        bstart[kBGN] = bne;
        std::vector<bool> bdg(kBGN, false), bdd(kBGN, false);
        for (int g0 = 0, gp = 0, dp = 0; g0 < kBGN; ++g0) {
            if (!bdg[g0]) {
                const int off = gp;
                for (int g = g0; g < kBGN; ++g) if (!bdg[g] && bgu_t[g] == bgu_t[g0]) { bdg[g] = true; bgui[gp++] = g; }
                bgub.push_back({bgu_t[g0], off, gp - off, blays[g0].up_off});
            }
            if (!bdd[g0]) {
                const int off = dp;
                for (int g = g0; g < kBGN; ++g) if (!bdd[g] && bd_t[g] == bd_t[g0]) { bdd[g] = true; bdi[dp++] = g; }
                bdb.push_back({bd_t[g0], off, dp - off, 0});
            }
        }
        float *bd_x = nullptr, *bd_ref = nullptr, *bd_v8 = nullptr; void* bd_scr = nullptr; unsigned long long* bd_ptr = nullptr;
        int32_t *bd_st = nullptr, *bd_ng = nullptr, *bd_dst = nullptr, *bd_tok = nullptr, *bd_gui = nullptr, *bd_di = nullptr;
        uint32_t *bd_vo = nullptr, *bd_do = nullptr;
        CK(cudaMalloc(&bd_x, (size_t) kT * gH * 4)); CK(cudaMalloc(&bd_ref, (size_t) bne * gH * 4));
        CK(cudaMalloc(&bd_v8, (size_t) bne * gH * 4)); CK(cudaMalloc(&bd_scr, k::exl3_expert_scratch_bytes(bne, gH, gFF)));
        CK(cudaMalloc(&bd_ptr, (size_t) kBGN * sizeof(unsigned long long))); CK(cudaMalloc(&bd_st, (size_t) (kBGN + 1) * 4));
        CK(cudaMalloc(&bd_ng, 4)); CK(cudaMalloc(&bd_dst, (size_t) bne * 4)); CK(cudaMalloc(&bd_tok, (size_t) bne * 4));
        CK(cudaMalloc(&bd_vo, (size_t) kBGN * 4)); CK(cudaMalloc(&bd_do, (size_t) kBGN * 4));
        CK(cudaMalloc(&bd_gui, (size_t) kBGN * 4)); CK(cudaMalloc(&bd_di, (size_t) kBGN * 4));
        std::vector<float> bx((size_t) kT * gH), hbr((size_t) bne * gH), hbv((size_t) bne * gH);
        for (float& v : bx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
        CK(cudaMemcpy(bd_x, bx.data(), bx.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(bd_ref, 0, hbr.size() * 4)); CK(cudaMemset(bd_v8, 0, hbv.size() * 4));
        for (int g = 0; g < kBGN; ++g) {
            const int cnt = bstart[g + 1] - bstart[g];
            const int32_t st1[2] = {0, cnt}, ng1 = 1;
            CK(cudaMemcpy(bd_ptr, &bptr[g], sizeof(unsigned long long), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_st, st1, 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bd_ng, &ng1, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_dst, bdst.data() + bstart[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(bd_tok, btok.data() + bstart[g], (size_t) cnt * 4, cudaMemcpyHostToDevice));
            k::exl3_expert_grouped(blays[g], bd_ptr, bd_st, bd_ng, bd_dst, bd_tok, 1, cnt, bd_x, bd_scr, bd_ref, s, 1, kLim);
        }
        const int32_t bng = kBGN;
        auto h2d = [](void* d, const void* h, size_t n) { CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice)); };
        h2d(bd_ptr, bptr.data(), (size_t) kBGN * sizeof(unsigned long long)); h2d(bd_st, bstart.data(), (size_t) (kBGN + 1) * 4);
        h2d(bd_ng, &bng, 4); h2d(bd_dst, bdst.data(), (size_t) bne * 4); h2d(bd_tok, btok.data(), (size_t) bne * 4);
        h2d(bd_vo, bvo.data(), (size_t) kBGN * 4); h2d(bd_do, bdo.data(), (size_t) kBGN * 4);
        h2d(bd_gui, bgui.data(), (size_t) kBGN * 4); h2d(bd_di, bdi.data(), (size_t) kBGN * 4);
        k::exl3_expert_grouped_v8(gH, gFF, bd_ptr, bd_st, bd_ng, bd_dst, bd_tok, bd_vo, bd_do, bd_gui, bgub.data(),
                                  (int) bgub.size(), bd_di, bdb.data(), (int) bdb.size(), bne, bd_x, bd_scr, bd_v8, s, kLim);
        CK(cudaMemcpyAsync(hbr.data(), bd_ref, hbr.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaMemcpyAsync(hbv.data(), bd_v8, hbv.size() * 4, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const bool ok_b = std::memcmp(hbr.data(), hbv.data(), hbr.size() * 4) == 0;
        exact_bp = exact_bp && ok_b;
        std::printf("PAIR1 v8 %s (%dx%d, %d grp, gu %d / dn %d blks, %zu/%zu bkt) vs separate: %s\n",
                    all_w18 ? "all-W18 band-pair"
                            : (mix_w18 ? "mixed W16/W18 band-pair" : (kBGN == 4 ? "rows fallback" : "band-pair cp.async")),
                    gH, gFF, kBGN, 2 * (gFF / 32) * kBGN, (gH / 32) * kBGN, bgub.size(), bdb.size(),
                    ok_b ? "BIT-EXACT ok" : "DIFFER FAIL");
        for (auto* p : bblobs) cudaFree(p);
        cudaFree(bd_x); cudaFree(bd_ref); cudaFree(bd_v8); cudaFree(bd_scr); cudaFree(bd_ptr); cudaFree(bd_st);
        cudaFree(bd_ng); cudaFree(bd_dst); cudaFree(bd_tok); cudaFree(bd_vo); cudaFree(bd_do); cudaFree(bd_gui); cudaFree(bd_di);
    }

    // Device-planned v8 dispatch (`exl3_expert_grouped_v8_dev`): CUDA-graph-compatible, zero host buckets
    std::vector<k::Exl3ExpertDesc> h_descs(kG);
    for (int g = 0; g < kG; ++g)
        h_descs[g] = k::exl3_expert_desc_pair1(fmts[g].gu_type, fmts[g].d_type, H, FF);
    std::vector<int32_t> h_eids(kE, 0);
    for (int g = 0; g < kG; ++g)
        for (int e = start[g]; e < start[g + 1]; ++e) h_eids[dst[e]] = g;
    k::Exl3ExpertDesc* d_descs = nullptr;
    int32_t* d_eids = nullptr;
    float* d_out_dev = nullptr;
    CK(cudaMalloc(&d_descs, (size_t) kG * sizeof(k::Exl3ExpertDesc)));
    CK(cudaMalloc(&d_eids, (size_t) kE * 4));
    CK(cudaMalloc(&d_out_dev, (size_t) kE * H * 4));
    CK(cudaMemcpy(d_descs, h_descs.data(), (size_t) kG * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_eids, h_eids.data(), (size_t) kE * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_dev, 0, (size_t) kE * H * 4));
    {
        k::PdlScope pdl(true);
        k::exl3_expert_grouped_v8_dev(H, FF, d_descs, d_eids, d_ptr, d_start, d_ng, d_dst, d_tok, kG, kE, d_x, d_scr,
                                      d_out_dev, s, 0, kLim);
    }
    std::vector<float> h_dev((size_t) kE * H);
    CK(cudaMemcpyAsync(h_dev.data(), d_out_dev, h_dev.size() * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    const bool exact_dev = std::memcmp(h_ref.data(), h_dev.data(), h_ref.size() * 4) == 0;
    std::printf("PAIR1 v8 device-planned multi-rate (%d groups) vs separate: %s\n",
                kG, exact_dev ? "BIT-EXACT ok" : "DIFFER FAIL");
    cudaFree(d_descs); cudaFree(d_eids); cudaFree(d_out_dev);

    for (auto* p : d_blobs) cudaFree(p);
    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_v8); cudaFree(d_scr);
    cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);
    cudaFree(d_vo); cudaFree(d_do); cudaFree(d_gui); cudaFree(d_di);
    return (exact && exact_bp && exact_dev) ? 0 : 1;
}

// Mixed-rate device-planned v8 decode benchmark (`exl3_expert_grouped_v8_dev` with PDL):
// spans KIND=1 (N<=42) and KIND=2 (N>=44) around ~3.00 bpw avg at geometry `h x ff`.
void gpu_bench_pair_v8_dev(int h, int ff, int groups, int per, cudaStream_t s, int window = 16) {
    constexpr int kMixN16[5] = {40, 44, 48, 52, 56};   // mean N=48 (3.00 bpw), mixes KIND=1 and KIND=2
    constexpr int kMixN18[5] = {44, 48, 52, 56, 60};   // W18 window mix
    const int* kMixN = window == 18 ? kMixN18 : kMixN16;
    const int ne = groups * per;
    std::vector<cpu::NativeFmt> fmts((size_t) groups);
    std::vector<k::Exl3ExpertDesc> h_descs((size_t) groups);
    std::vector<size_t> offs((size_t) groups + 1, 0);
    std::string err;
    for (int g = 0; g < groups; ++g) {
        const int n = kMixN[g % 5];
        const int pt = pair_type(n, window);
        if (!cpu::native_fmt(pt, pt, h, ff, fmts[(size_t) g], err)) {
            std::printf("bench PAIR1 v8_dev (%dx%d): %s\n", h, ff, err.c_str());
            return;
        }
        h_descs[(size_t) g] = k::exl3_expert_desc_pair1(pt, pt, h, ff);
        offs[(size_t) g + 1] = offs[(size_t) g] + fmts[(size_t) g].bytes;
    }
    const size_t set_bytes = offs[(size_t) groups];
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    if (free_b / 4 < set_bytes + ((size_t) 64 << 20)) {
        std::printf("bench PAIR1 v8_dev (%dx%d): skipped, %zu MiB free of %zu MiB\n", h, ff, free_b >> 20, total_b >> 20);
        return;
    }
    const int rot = (int) std::max<size_t>(1, std::min<size_t>(256 / (size_t) groups + 1, free_b / 4 / set_bytes));
    uint8_t* d_blobs = nullptr;
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    k::Exl3ExpertDesc* d_descs = nullptr;
    unsigned long long* d_tabs = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_eids = nullptr;
    CK(cudaMalloc(&d_blobs, set_bytes * (size_t) rot));
    CK(cudaMalloc(&d_x, (size_t) per * (size_t) h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(ne, h, ff)));
    CK(cudaMalloc(&d_out, (size_t) ne * (size_t) h * 4));
    CK(cudaMalloc(&d_descs, (size_t) groups * sizeof(k::Exl3ExpertDesc)));
    CK(cudaMalloc(&d_tabs, (size_t) rot * (size_t) groups * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) ne * 4));
    CK(cudaMalloc(&d_tok, (size_t) ne * 4));
    CK(cudaMalloc(&d_eids, (size_t) ne * 4));

    std::mt19937 rng(19);
    std::vector<uint8_t> h_set(set_bytes);
    std::uniform_real_distribution<float> su(0.004f, 0.02f), sv(0.6f, 1.6f);
    for (int g = 0; g < groups; ++g) {
        uint8_t* dst_b = h_set.data() + offs[(size_t) g];
        const size_t tr = fmts[(size_t) g].bytes - fmts[(size_t) g].tail;
        for (size_t i = 0; i < tr; ++i) dst_b[i] = (uint8_t) rng();
        uint8_t* vp = dst_b + tr;
        const int vn[6] = {h, ff, h, ff, ff, h};
        for (int m = 0; m < 6; ++m)
            for (int i = 0; i < vn[m]; ++i, vp += 2)
                put_f16(vp, ((rng() & 1) ? -1.f : 1.f) * (m % 2 ? sv(rng) : su(rng)));
    }
    for (int r = 0; r < rot; ++r)
        CK(cudaMemcpy(d_blobs + set_bytes * (size_t) r, h_set.data(), set_bytes, cudaMemcpyHostToDevice));
    std::vector<float> h_x((size_t) per * (size_t) h);
    for (float& v : h_x) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_descs, h_descs.data(), (size_t) groups * sizeof(k::Exl3ExpertDesc), cudaMemcpyHostToDevice));

    std::vector<unsigned long long> h_tabs((size_t) rot * (size_t) groups);
    for (int r = 0; r < rot; ++r)
        for (int g = 0; g < groups; ++g)
            h_tabs[(size_t) r * (size_t) groups + (size_t) g] =
                (unsigned long long) (d_blobs + set_bytes * (size_t) r + offs[(size_t) g]);
    std::vector<int32_t> h_start((size_t) groups + 1), h_dst((size_t) ne), h_tok((size_t) ne), h_eids((size_t) ne);
    for (int g = 0; g < groups; ++g) {
        h_start[(size_t) g] = g * per;
        for (int j = 0; j < per; ++j) {
            const int idx = g * per + j;
            h_dst[(size_t) idx] = idx;
            h_tok[(size_t) idx] = j;
            h_eids[(size_t) idx] = g;
        }
    }
    h_start[(size_t) groups] = ne;
    const int32_t h_ng = groups;
    CK(cudaMemcpy(d_tabs, h_tabs.data(), h_tabs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, h_start.data(), h_start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &h_ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, h_dst.data(), h_dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, h_tok.data(), h_tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_eids, h_eids.data(), h_eids.size() * 4, cudaMemcpyHostToDevice));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    auto time = [&](int rotations, int it) {
        auto run = [&](int i) {
            k::PdlScope pdl(true);
            k::exl3_expert_grouped_v8_dev(h, ff, d_descs, d_eids, d_tabs + (size_t) (i % rotations) * (size_t) groups,
                                          d_start, d_ng, d_dst, d_tok, groups, ne, d_x, d_scr, d_out, s);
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
    std::printf("bench PAIR1 v8_dev %s (%dx%d, mix ~3.00 bpw): %2d experts x %d token%s: warm %.1f us per call (%.0f GB/s), "
                "cold over %.0f MB %.1f us (%.0f GB/s) of %.1f MB weights\n",
                window == 18 ? "W18" : "W16", h, ff, groups, per, per > 1 ? "s" : "", warm, mb / warm * 1e3, mb * rot,
                cold, mb / cold * 1e3, mb);

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_blobs); cudaFree(d_x); cudaFree(d_scr); cudaFree(d_out); cudaFree(d_descs);
    cudaFree(d_tabs); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok); cudaFree(d_eids);
}

// W16 vs W18 GPU rows (single-type exl3_expert_grouped) and band-pair (exl3_expert_grouped_v8 with >= 512-block
// grid) throughput for one rate at the DeepSeek-V4.1 geometry (5120 x 2304), groups experts x per tokens.
void gpu_bench_w16_w18(int h, int ff, int groups, int per, cudaStream_t s) {
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
    const size_t approx = (size_t) groups * (size_t) ((double) h * ff * 64.0 / 128.0 * 3.0 + 1e5);
    if (free_b < approx + ((size_t) 64 << 20)) {
        std::printf("bench PAIR1 W16/W18 (%dx%d): skipped, %zu MiB free of %zu MiB\n", h, ff, free_b >> 20,
                    total_b >> 20);
        return;
    }
    const int cap = groups * per;
    std::printf("bench PAIR1 W16 vs W18 rows vs band-pair (%dx%d, %d experts x %d token%s, median of 50 runs)\n", h, ff,
                groups, per, per > 1 ? "s" : "");
    for (const int n : {36, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64}) {
        for (const int window : {16, 18}) {
            if (window == 18 && n < 44) continue;
            cpu::NativeFmt f;
            if (!fmt_pair_of_w(n, window, f)) return;
            const k::NativeExpertLayout L = k::exl3_expert_layout(f.gu_type, f.d_type, h, ff);
            const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
            const size_t trellis_b = L.bytes - vec_b;
            uint8_t* d_blobs = nullptr;
            float *d_x = nullptr, *d_out = nullptr;
            void* d_scr = nullptr;
            unsigned long long* d_ptr = nullptr;
            int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gu = nullptr,
                    *d_dn = nullptr;
            uint32_t *d_vo = nullptr, *d_do = nullptr;
            CK(cudaMalloc(&d_blobs, L.bytes * (size_t) groups));
            CK(cudaMalloc(&d_x, (size_t) per * (size_t) h * 4));
            CK(cudaMalloc(&d_out, (size_t) cap * (size_t) h * 4));
            CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(cap, h, ff)));
            CK(cudaMalloc(&d_ptr, (size_t) groups * sizeof(unsigned long long)));
            CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
            CK(cudaMalloc(&d_ng, 4));
            CK(cudaMalloc(&d_dst, (size_t) cap * 4));
            CK(cudaMalloc(&d_tok, (size_t) cap * 4));
            CK(cudaMalloc(&d_gu, (size_t) groups * 4));
            CK(cudaMalloc(&d_dn, (size_t) groups * 4));
            CK(cudaMalloc(&d_vo, (size_t) groups * 4));
            CK(cudaMalloc(&d_do, (size_t) groups * 4));
            std::mt19937 rng(31 + (unsigned) n + (unsigned) window);
            std::vector<uint8_t> blob(L.bytes);
            for (size_t i = 0; i < trellis_b; ++i) blob[i] = (uint8_t) rng();
            for (size_t i = trellis_b; i < L.bytes; i += 2) {
                const uint16_t half = (uint16_t) (rng() | 1u);
                std::memcpy(blob.data() + i, &half, 2);
            }
            for (int g = 0; g < groups; ++g)
                CK(cudaMemcpy(d_blobs + L.bytes * (size_t) g, blob.data(), L.bytes, cudaMemcpyHostToDevice));
            std::vector<float> hx((size_t) per * (size_t) h);
            for (float& v : hx) v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
            CK(cudaMemcpy(d_x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
            std::vector<unsigned long long> ptr((size_t) groups);
            std::vector<int32_t> start((size_t) groups + 1), dst((size_t) cap), tok((size_t) cap), idx((size_t) groups);
            std::vector<uint32_t> vo((size_t) groups, (uint32_t) (L.bytes - vec_b)),
                down_off((size_t) groups, (uint32_t) L.down_off);
            for (int g = 0; g < groups; ++g) {
                ptr[(size_t) g] = (unsigned long long) (d_blobs + L.bytes * (size_t) g);
                start[(size_t) g] = g * per;
                idx[(size_t) g] = g;
                for (int j = 0; j < per; ++j) {
                    dst[(size_t) (g * per + j)] = g * per + j;
                    tok[(size_t) (g * per + j)] = j;
                }
            }
            start[(size_t) groups] = cap;
            const int32_t ng = groups;
            CK(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gu, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_dn, idx.data(), idx.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vo, vo.data(), vo.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_do, down_off.data(), down_off.size() * 4, cudaMemcpyHostToDevice));
            const k::Exl3RateBucket gu_b{f.gu_type, 0, groups, L.up_off};
            const k::Exl3RateBucket d_b{f.d_type, 0, groups, 0};
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0));
            CK(cudaEventCreate(&e1));
            auto time = [&](auto&& fn) {
                for (int i = 0; i < 10; ++i) fn();
                CK(cudaEventRecord(e0, s));
                for (int i = 0; i < 50; ++i) fn();
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                return 1e3 * ms / 50.0;
            };
            const double us_rows = time([&] {
                k::exl3_expert_grouped(L, d_ptr, d_start, d_ng, d_dst, d_tok, groups, cap, d_x, d_scr, d_out, s,
                                       groups, 10.f);
            });
            const double us_bp = time([&] {
                k::exl3_expert_grouped_v8(h, ff, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gu, &gu_b, 1, d_dn,
                                         &d_b, 1, cap, d_x, d_scr, d_out, s, 10.f);
            });
            const double bytes = (double) groups * (double) trellis_b;
            std::printf("  n=%d W%d: rows %7.1f us (%5.2f GB/s)  band-pair %7.1f us (%5.2f GB/s)\n", n, window,
                        us_rows, bytes / (us_rows * 1e3), us_bp, bytes / (us_bp * 1e3));
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            for (void* p : {(void*) d_blobs, (void*) d_x, (void*) d_out, d_scr, (void*) d_ptr, (void*) d_start,
                            (void*) d_ng, (void*) d_dst, (void*) d_tok, (void*) d_gu, (void*) d_dn, (void*) d_vo,
                            (void*) d_do})
                cudaFree(p);
        }
    }
}

// Mixed W16/W18 decode-window dispatch benchmark: `groups` experts, one token each, bucketed by gu/down type as the
// engine does. Times the full exl3_expert_grouped_v8 call (in/mid/out plus its per-window band-pair launches).
void gpu_bench_mixed_v8(const char* name, const int* gu_n, const int* gu_w, const int* dn_n, const int* dn_w, int groups,
                        cudaStream_t s) {
    constexpr int h = 5120, ff = 2304, kT = 1;
    std::mt19937 rng(91);
    std::vector<float> x;
    inputs(x, kT, rng);
    const size_t vec_b = cpu::exl3_vec_bytes(h, ff);
    std::vector<cpu::NativeFmt> fmts(groups);
    std::vector<k::NativeExpertLayout> lays(groups);
    std::vector<uint8_t*> d_blobs(groups, nullptr);
    double total_bytes = 0;
    for (int g = 0; g < groups; ++g) {
        std::string err;
        if (!cpu::native_fmt(pair_type(gu_n[g], gu_w[g]), pair_type(dn_n[g], dn_w[g]), h, ff, fmts[g], err)) {
            std::printf("mixed bench fmt: %s\n", err.c_str());
            return;
        }
        lays[g] = k::exl3_expert_layout(fmts[g].gu_type, fmts[g].d_type, h, ff);
        std::vector<uint8_t> hb(fmts[g].bytes);
        random_blob(fmts[g], hb.data(), rng);
        CK(cudaMalloc(&d_blobs[g], fmts[g].bytes));
        CK(cudaMemcpy(d_blobs[g], hb.data(), fmts[g].bytes, cudaMemcpyHostToDevice));
        total_bytes += (double) (lays[g].bytes - vec_b);
    }
    std::vector<unsigned long long> ptr(groups);
    std::vector<int32_t> start(groups + 1), dst(groups), tok(groups, 0), gu_idx, d_idx;
    std::vector<uint32_t> vo(groups), down_off(groups);
    std::vector<k::Exl3RateBucket> gu_b, d_b;
    std::vector<bool> gdone(groups, false), ddone(groups, false);
    for (int g = 0; g < groups; ++g) {
        ptr[g] = (unsigned long long) d_blobs[g];
        start[g] = g;
        dst[g] = g;
        vo[g] = (uint32_t) (lays[g].bytes - vec_b);
        down_off[g] = (uint32_t) lays[g].down_off;
    }
    start[groups] = groups;
    for (int g0 = 0; g0 < groups; ++g0) {
        if (!gdone[g0]) {
            const int off = (int) gu_idx.size();
            for (int g = g0; g < groups; ++g)
                if (!gdone[g] && fmts[g].gu_type == fmts[g0].gu_type) { gdone[g] = true; gu_idx.push_back(g); }
            gu_b.push_back({fmts[g0].gu_type, off, (int) gu_idx.size() - off, lays[g0].up_off});
        }
        if (!ddone[g0]) {
            const int off = (int) d_idx.size();
            for (int g = g0; g < groups; ++g)
                if (!ddone[g] && fmts[g].d_type == fmts[g0].d_type) { ddone[g] = true; d_idx.push_back(g); }
            d_b.push_back({fmts[g0].d_type, off, (int) d_idx.size() - off, 0});
        }
    }
    float *d_x = nullptr, *d_out = nullptr;
    void* d_scr = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_ng = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_gui = nullptr, *d_di = nullptr;
    uint32_t *d_vo = nullptr, *d_do = nullptr;
    CK(cudaMalloc(&d_x, (size_t) kT * h * 4));
    CK(cudaMalloc(&d_out, (size_t) groups * h * 4));
    CK(cudaMalloc(&d_scr, k::exl3_expert_scratch_bytes(groups, h, ff)));
    CK(cudaMalloc(&d_ptr, (size_t) groups * 8));
    CK(cudaMalloc(&d_start, (size_t) (groups + 1) * 4));
    CK(cudaMalloc(&d_ng, 4));
    CK(cudaMalloc(&d_dst, (size_t) groups * 4));
    CK(cudaMalloc(&d_tok, (size_t) groups * 4));
    CK(cudaMalloc(&d_vo, (size_t) groups * 4));
    CK(cudaMalloc(&d_do, (size_t) groups * 4));
    CK(cudaMalloc(&d_gui, (size_t) gu_idx.size() * 4));
    CK(cudaMalloc(&d_di, (size_t) d_idx.size() * 4));
    CK(cudaMemcpy(d_x, x.data(), (size_t) kT * h * 4, cudaMemcpyHostToDevice));
    const int32_t ng = groups;
    CK(cudaMemcpy(d_ptr, ptr.data(), ptr.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_start, start.data(), start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_vo, vo.data(), vo.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_do, down_off.data(), down_off.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gui, gu_idx.data(), gu_idx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_di, d_idx.data(), d_idx.size() * 4, cudaMemcpyHostToDevice));
    auto call = [&] {
        k::exl3_expert_grouped_v8(h, ff, d_ptr, d_start, d_ng, d_dst, d_tok, d_vo, d_do, d_gui, gu_b.data(),
                                  (int) gu_b.size(), d_di, d_b.data(), (int) d_b.size(), groups, d_x, d_scr, d_out, s,
                                  10.f);
    };
    for (int i = 0; i < 10; ++i) call();
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, s));
    for (int i = 0; i < 50; ++i) call();
    CK(cudaEventRecord(e1, s));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    const double us = 1e3 * ms / 50.0;
    std::printf("  %-34s %d experts, %zu gu / %zu dn bkt: %7.1f us/call (%5.2f GB/s trellis)\n", name, groups,
                gu_b.size(), d_b.size(), us, total_bytes / (us * 1e3));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (int g = 0; g < groups; ++g) cudaFree(d_blobs[g]);
    for (void* p : {(void*) d_x, (void*) d_out, d_scr, (void*) d_ptr, (void*) d_start, (void*) d_ng, (void*) d_dst,
                    (void*) d_tok, (void*) d_vo, (void*) d_do, (void*) d_gui, (void*) d_di})
        cudaFree(p);
}

}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, 0));
        std::printf("device %s, L2 %d MB (state the power limit with the numbers)\n", p.name, p.l2CacheSize >> 20);
        for (const int k2 : {4, 6, 7, 8})
            for (const auto& [groups, per] : {std::pair<int, int>{1, 1}, {10, 1}, {10, 4}, {40, 2}}) gpu_bench(k2, groups, per, s);
        for (const int n : {24, 40, 56, 64})
            for (const auto& [groups, per] : {std::pair<int, int>{1, 1}, {10, 1}, {10, 4}, {40, 2}}) gpu_bench_pair(n, groups, per, s);
        for (const auto& [groups, per] : {std::pair<int, int>{8, 1}, {8, 4}, {32, 2}})
            gpu_bench_pair_v8_dev(2048, 512, groups, per, s);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-w18") {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, 0));
        std::printf("device %s, L2 %d MB (state the power limit with the numbers)\n", p.name, p.l2CacheSize >> 20);
        for (const auto& [groups, per] : {std::pair<int, int>{8, 1}, {8, 4}, {8, 8}})
            gpu_bench_w16_w18(5120, 2304, groups, per, s);
        for (const auto& [groups, per] : {std::pair<int, int>{8, 1}, {8, 4}})
            gpu_bench_pair_v8_dev(2048, 512, groups, per, s, 18);
        return 0;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench-mixed") {
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, 0));
        std::printf("device %s, L2 %d MB (state the power limit with the numbers)\n", p.name, p.l2CacheSize >> 20);
        const int ref_n[8] = {40, 40, 40, 40, 48, 48, 48, 48};
        const int ref_w[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        const int mix_w[8] = {16, 16, 16, 16, 18, 18, 18, 18};
        gpu_bench_mixed_v8("W16 ref low4(40)+high4(48)", ref_n, ref_w, ref_n, ref_w, 8, s);
        gpu_bench_mixed_v8("mixed low4(40) + W18 high4(48)", ref_n, mix_w, ref_n, mix_w, 8, s);
        const int ref2_n[8] = {40, 40, 44, 44, 48, 48, 48, 48};
        const int ref2_w[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        const int mix2_w[8] = {16, 16, 16, 16, 18, 18, 18, 18};
        gpu_bench_mixed_v8("W16 ref low2/h16 2/h4(48)", ref2_n, ref2_w, ref2_n, ref2_w, 8, s);
        gpu_bench_mixed_v8("mixed low2/h16 2/W18 h4(48)", ref2_n, mix2_w, ref2_n, mix2_w, 8, s);
        const int ms48_n[8] = {48, 48, 48, 48, 48, 48, 48, 48};
        const int ms56_n[8] = {56, 56, 56, 56, 56, 56, 56, 56};
        const int w18_all[8] = {18, 18, 18, 18, 18, 18, 18, 18};
        const int w16_all[8] = {16, 16, 16, 16, 16, 16, 16, 16};
        gpu_bench_mixed_v8("W16 ref n48_d56", ms48_n, w16_all, ms56_n, w16_all, 8, s);
        gpu_bench_mixed_v8("W18 n48_d56 MoonShards", ms48_n, w18_all, ms56_n, w18_all, 8, s);
        return 0;
    }
    int failures = reference_checks();
    failures += pair_reference_checks();
    failures += pair_clamped_gpu_check(s);
    failures += pair_v8_grouped_check(s);
    for (const int k2 : kRates) failures += gpu_parity(k2, k2, s);
    // gate/up and down at different bitrates (a down matrix decoded at the gate's rate would be wrong)
    for (const auto& [gk, dk] : {std::pair<int, int>{6, 7}, {7, 6}, {3, 8}, {8, 3}, {4, 10}, {14, 2}, {5, 12}})
        failures += gpu_parity(gk, dk, s);
    // STQ-Trellis (PAIR1) at every W16 rate, gate/up and down at different rates, and the W18 window (all 11 rates
    // and mixed W16/W18 gate/up-down pairs)
    for (int n = cpu::kStqPairMinN; n <= cpu::kStqPairMaxN; n += 2) failures += gpu_parity(0, 0, s, n);
    for (const auto& [gn, dn] : {std::pair<int, int>{64, 56}, {56, 64}, {24, 64}, {64, 24}, {40, 48}})
        failures += gpu_parity(0, 0, s, gn, dn);
    for (int n = cpu::kStqPairW18MinN; n <= cpu::kStqPairW18MaxN; n += 2)
        failures += gpu_parity(0, 0, s, n, n, 18, 18);
    for (const auto& [gn, dn, gw, dw] : {std::array<int, 4>{46, 48, 16, 18}, {48, 46, 18, 16}, {50, 44, 18, 16},
                                         {44, 64, 18, 18}, {64, 44, 18, 18}})
        failures += gpu_parity(0, 0, s, gn, dn, gw, dw);
    std::printf("worst grouped error over every case: max abs %.3e, rel %.3e, element rel %.3e (tolerances %.0e, %.0e)\n",
                g_worst.abs, g_worst.rel, g_worst.max_rel, kRelTol, kMaxRelTol);
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
