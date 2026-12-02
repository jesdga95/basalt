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
#include "exl3_reference.hpp"

#include <cuda_runtime.h>

#include <algorithm>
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

int gpu_parity(int k2, int dk2, cudaStream_t s) {
    cpu::NativeFmt f;
    if (!fmt_of(k2, f, dk2)) return 1;
    const std::string lab = bpw(k2) + (dk2 != k2 ? "/" + bpw(dk2) : "");   // gate+up / down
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
        if (!ok) { std::printf("  %s bpw: GPU layout / support / sizes disagree with native_fmt\n", lab.c_str()); ++failures; }
    }
    std::mt19937 rng(200 + (unsigned) k2);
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
    std::printf("%s bpw gpu grouped vs double reference: max abs %.3e rel %.3e max element rel %.3e, %zu non-finite %s\n", lab.c_str(), e.max_abs,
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
        std::printf("%s bpw gpu zero / tiny activation blocks: token 0 rel %.3e element rel %.3e, %zu non-finite; all-zero token %s; all-tiny token %s %s\n",
                    lab.c_str(), e0.rel, e0.max_rel, e0.nonfinite, z ? "exact zeros" : "NOT ZERO", tiny ? "finite" : "NOT FINITE",
                    tok_ok ? "ok" : "FAIL");
        failures += !tok_ok;
    }
    // (b) independence from the call's other entries, bit for bit
    g.run(plan, pool.data(), kMaxWidth, strided, 1, s);
    if (std::memcmp(strided.data(), got.data(), got.size() * 4) != 0) {
        std::printf("  %s bpw gpu one block row striding over the groups: DIFFER\n", lab.c_str());
        ++failures;
    }
    size_t at = 0;
    for (const auto& [b, toks] : plan)
        for (const int t : toks) {
            g.run({{b, {t}}}, pool.data(), kMaxWidth, one, 0, s);
            if (std::memcmp(one.data(), got.data() + at, (size_t) H * 4) != 0) {
                std::printf("  %s bpw gpu entry (blob %d, token %d) alone vs in the call: DIFFER\n", lab.c_str(), b, t);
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
                std::printf("  %s bpw gpu token alone vs at %d of %d: DIFFER\n", lab.c_str(), p, w);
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
            std::printf("  %s bpw gpu token at another activation row and result row: DIFFER\n", lab.c_str());
            ++differ;
        }
    }
    if (differ) ++failures;
    std::printf("%s bpw gpu token alone vs in passes of width 1..%d at every position: %d cases, %s\n", lab.c_str(),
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
        std::printf("%s bpw gpu fp16 dequantizer vs the weights in double: max abs %.3e rel %.3e, worst %.3f ulp per element, %zu of %d beyond an fp16 rounding, %zu non-finite %s\n",
                    lab.c_str(), max_abs, sum_abs / (sum_ref + 1e-30), worst, bad, 3 * H * FF, nonfinite,
                    bad || nonfinite ? "FAIL" : "ok");
        failures += bad != 0 || nonfinite != 0;
    }
    return failures;
}

// the grouped decode kernels as the verify window runs them: `groups` experts of `per` entries each, distinct blobs.
// Warm: the same blobs every call.  Cold: calls rotate over a pool of blobs larger than the L2, so the weights come
// from memory.
void gpu_bench(int k2, int groups, int per, cudaStream_t s) {
    cpu::NativeFmt f;
    if (!fmt_of(k2, f)) return;
    const int ne = groups * per;
    size_t free_b = 0, total_b = 0;
    CK(cudaMemGetInfo(&free_b, &total_b));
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
    std::printf("bench %s bpw: %2d experts x %d token%s: warm %.1f us per call (%.0f GB/s), cold over %.0f MB %.1f us (%.0f GB/s) of %.1f MB weights\n",
                bpw(k2).c_str(), groups, per, per > 1 ? "s" : "", warm, mb / warm * 1e3, mb * rot, cold, mb / cold * 1e3, mb);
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
        std::printf("bench %s bpw: fp16 dequantizer %.1f us per expert, %.0f GB/s of fp16 written\n", bpw(k2).c_str(), us,
                    3.0 * H * FF * 2 / (us * 1e3));
    }
    cudaFree(d_tabs);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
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
        return 0;
    }
    int failures = reference_checks();
    for (const int k2 : kRates) failures += gpu_parity(k2, k2, s);
    // gate/up and down at different bitrates (a down matrix decoded at the gate's rate would be wrong)
    for (const auto& [gk, dk] : {std::pair<int, int>{6, 7}, {7, 6}, {3, 8}, {8, 3}, {4, 10}, {14, 2}, {5, 12}})
        failures += gpu_parity(gk, dk, s);
    std::printf("worst grouped error over every case: max abs %.3e, rel %.3e, element rel %.3e (tolerances %.0e, %.0e)\n",
                g_worst.abs, g_worst.rel, g_worst.max_rel, kRelTol, kMaxRelTol);
    std::printf("%s\n", failures ? "FAILED" : "PASS");
    return failures ? 1 : 0;
}
