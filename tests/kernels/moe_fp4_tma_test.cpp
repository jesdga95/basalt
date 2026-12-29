// tests/kernels/moe_fp4_tma_test.cpp - the prompt path's NVFP4 expert batch on the TMA kernels (fp4::run_batch where
// fp4::tma_fits holds: the gate/up product, H's FP4 rounding, the down product) at a 2048-wide model with 512-wide
// experts, 256 experts in batches of at most fp4::kMaxBatch planned by plan_blocks with the gate/up blocks, as the
// qwen4exp prompt path runs them.  Synthetic NVFP4 experts (sub-block scales from subnormal to 2^3, every code).
// Each check fails the test:
//   - the plan (tile, block and gate-block offsets) against a CPU count;
//   - the token planes' code and scale bytes and the token scales bitwise against a CPU rounding (token scale
//     amax / (6 * 448), a UE4M3 scale per 16 values, E2M1 codes to nearest even, a negative zero keeping its sign);
//   - H (BF16) against a double tail-scaled SwiGLU of the products on those codes, within H's rounding;
//   - H's token scales bitwise against a CPU rounding of the GPU's H; the down product on that rounding in double:
//     FP32 rows to RMS 1e-4 a row, BF16 rows (`dm16`) the FP32 rows rounded, bitwise;
//   - a zero token gives zero rows, and nothing is written past the last row;
//   - a token's H and output rows are the same bits under a second routing that moves its rows to other blocks,
//     neighbours and batches.
// The read's routing (16739 tokens, top 8, uneven expert load) is checked on sampled rows.  `hash` lines give an FNV-1a
// hash of each case's H and output for comparing builds.  --bench: that routing timed, us a layer.  Exit 77 without a GPU.
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fp4 = basalt::prefill::fp4;

constexpr int N = 2048, FF = 512, E = 256, TOPK = 8;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t UP_OFF = GU_ROW * FF, DOWN_OFF = 2 * UP_OFF, TAIL_OFF = DOWN_OFF + D_ROW * N;
constexpr size_t STRIDE = (TAIL_OFF + 16 + 255) / 256 * 256;
constexpr int64_t GUARD = 64;   // rows past the last that must stay untouched

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_fp4_tma_test: CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};
template <typename T> void up(const Dev& d, const std::vector<T>& v) {
    ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template <typename T> std::vector<T> down(const Dev& d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d.p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

int failures = 0;
std::mutex fail_mu;
void fail(const std::string& what) {
    std::lock_guard<std::mutex> lk(fail_mu);
    if (++failures <= 20) std::printf("  FAIL %s\n", what.c_str());
}

float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) {   // round to nearest even (finite values)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
bool same_bits(float a, float b) { return std::memcmp(&a, &b, 4) == 0; }

float e4m3_value(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    return e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
}
float e2m1_value(unsigned c) {
    static const float v[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    return (c & 8u) ? -v[c & 7u] : v[c & 7u];
}
// the nearest UE4M3 code, ties to the even code, saturating at 448 (126)
uint8_t e4m3_code(float v) {
    static const std::array<float, 127> tab = [] {
        std::array<float, 127> t{};
        for (int c = 0; c < 127; ++c) t[(size_t) c] = e4m3_value((uint8_t) c);
        return t;
    }();
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 126;
    int lo = 0, hi = 126;   // the largest code at or below v
    while (hi > lo) {
        const int mid = (lo + hi + 1) >> 1;
        if (tab[(size_t) mid] <= v) lo = mid; else hi = mid - 1;
    }
    if (lo == 126) return 126;
    const float a = tab[(size_t) lo], b = tab[(size_t) (lo + 1)], mid = 0.5f * (a + b);
    return (uint8_t) (v < mid ? lo : v > mid ? lo + 1 : (lo & 1 ? lo + 1 : lo));
}
// the nearest E2M1 code, ties to the even code, saturating at 6; the sign bit is the value's, a negative zero's too
unsigned e2m1_code(float v) {
    static const float val[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float a = std::fabs(v);
    unsigned c = 7;
    for (unsigned i = 0; i < 7; ++i) {
        const float mid = 0.5f * (val[i] + val[i + 1]);
        if (a < mid || (a == mid && (i & 1) == 0)) { c = i; break; }
    }
    return (std::signbit(v) ? 8u : 0u) | c;
}

// A row's FP4 rounding as the quantizers do it: q[i] the E2M1 value times its UE4M3 scale, the token scale g apart;
// codes and scales the bytes the token planes hold (16 values' 8 bytes, value j in byte j's low nibble and value j + 8
// in its high one; a UE4M3 byte per 16 values).  `tokens`: quantize_tokens' guards on non-finite reciprocals; else
// quantize_bf16's.
struct A4 {
    float g = 0.0f;
    std::vector<float> sd, q;
    std::vector<uint8_t> codes, scales;
};
A4 round_row(const float* x, int n, bool tokens) {
    A4 a;
    a.sd.resize((size_t) n / 16);
    a.q.resize((size_t) n);
    a.codes.assign((size_t) n / 2, 0);
    a.scales.resize((size_t) n / 16);
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    a.g = amax * (1.0f / (6.0f * 448.0f));
    float inv_g;
    if (tokens) {
        const float raw = a.g > 0.0f ? 1.0f / a.g : 0.0f;
        inv_g = std::isfinite(raw) ? raw : 0.0f;
    } else {
        inv_g = amax > 0.0f ? 1.0f / a.g : 0.0f;
    }
    for (int b = 0; b < n / 16; ++b) {
        float bm = 0.0f;
        for (int j = 0; j < 16; ++j) bm = std::max(bm, std::fabs(x[16 * b + j]));
        const uint8_t sb = e4m3_code(bm * inv_g * (1.0f / 6.0f));
        const float sd = e4m3_value(sb);
        float inv;
        if (tokens) {
            const float sd_g = sd * a.g;
            const float raw = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
            inv = std::isfinite(raw) ? raw : 0.0f;
        } else {
            inv = sd > 0.0f ? 1.0f / (sd * a.g) : 0.0f;
        }
        a.sd[(size_t) b] = sd;
        a.scales[(size_t) b] = sb;
        for (int j = 0; j < 16; ++j) {
            const unsigned c = e2m1_code(x[16 * b + j] * inv);
            a.q[(size_t) (16 * b + j)] = e2m1_value(c) * sd;
            a.codes[(size_t) (8 * b + (j & 7))] |= (uint8_t) (c << (j < 8 ? 0 : 4));
        }
    }
    return a;
}

// 256 expert blobs [gate | up | down | 16-byte tail {s_gate, s_up, s_down, 0}], STRIDE bytes apart
std::vector<uint8_t> make_blobs(uint32_t seed) {
    std::vector<uint8_t> b((size_t) E * STRIDE, 0);
    parallel(E, [&](int e) {
        std::mt19937 rng(seed + (uint32_t) e);
        uint8_t* p = b.data() + (size_t) e * STRIDE;
        auto fill = [&](uint8_t* dst, size_t bytes) {   // per 64 values: 4 UE4M3 scales (exponent field 0-10), 32 code bytes
            for (size_t o = 0; o < bytes; o += 36) {
                for (int s = 0; s < 4; ++s) {
                    const uint32_t ex = rng() % 11u, m = rng() % 8u;
                    dst[o + (size_t) s] = (uint8_t) (ex << 3 | m);
                }
                for (int c = 4; c < 36; ++c) dst[o + (size_t) c] = (uint8_t) rng();
            }
        };
        fill(p, DOWN_OFF);
        fill(p + DOWN_OFF, D_ROW * N);
        std::uniform_real_distribution<float> ts(0.004f, 0.03f);
        float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 3; ++i) tail[i] = ts(rng);
        std::memcpy(p + TAIL_OFF, tail, 16);
    });
    return b;
}

struct Routing {
    int T = 0;
    std::vector<int32_t> bounds, ids;   // E + 1 row bounds; row -> token
    std::vector<int> batches;           // experts a batch, in order
    int64_t rows() const { return bounds[(size_t) E]; }
};
Routing from_lists(int T, const std::vector<std::vector<int32_t>>& lists, std::vector<int> batches) {
    Routing r;
    r.T = T;
    r.batches = std::move(batches);
    r.bounds.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) {
        r.bounds[(size_t) e + 1] = r.bounds[(size_t) e] + (int32_t) lists[(size_t) e].size();
        r.ids.insert(r.ids.end(), lists[(size_t) e].begin(), lists[(size_t) e].end());
    }
    return r;
}

// tokens drawn from a normal times 2^U(-6, 3) per 16 values; token 0 is zero, token 1 has every other block zero,
// token 2 is small with one large block, token 3 is large
std::vector<float> make_tokens(int T, std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ex(-6.0f, 3.0f);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < N; c += 16) {
            const float m = std::exp2(ex(rng));
            for (int j = 0; j < 16; ++j) x[(size_t) t * N + (size_t) (c + j)] = nd(rng) * m;
        }
    std::fill(x.begin(), x.begin() + N, 0.0f);
    for (int c = 0; c < N; c += 32) std::fill(x.begin() + N + c, x.begin() + N + c + 16, 0.0f);
    for (int c = 0; c < N; ++c) x[(size_t) 2 * N + (size_t) c] *= c / 16 == 5 ? 1e3f : 1e-6f;
    for (int c = 0; c < N; ++c) x[(size_t) 3 * N + (size_t) c] *= 1e4f;
    return x;
}

// Edge counts at named experts (empty, one row, tile and block boundaries, the batch boundary), small ones elsewhere.
// Every expert of four or more rows reads tokens 0-3.  `moved`: each expert's rows reversed and rotated, other batches.
std::vector<std::vector<int32_t>> edge_lists(int T, std::mt19937& rng) {
    std::vector<int> cnt((size_t) E);
    for (int e = 0; e < E; ++e) cnt[(size_t) e] = (int) (rng() % 41u);
    const int named[][2] = {{0, 0},     {1, 1},     {2, 2},     {3, 63},    {4, 64},    {5, 65},    {6, 191},
                            {7, 192},   {8, 193},   {9, 383},   {10, 384},  {11, 385},  {126, 400}, {127, 577},
                            {128, 0},   {129, 1200}, {130, 129}, {254, 128}, {255, 191}};
    for (const auto& nc : named) cnt[(size_t) nc[0]] = std::min(nc[1], T);
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<int32_t> pool((size_t) T);
    for (int e = 0; e < E; ++e) {
        const int c = cnt[(size_t) e];
        std::vector<int32_t>& l = lists[(size_t) e];
        for (int t = 0; t < std::min(c, 4); ++t) l.push_back(t);
        for (int t = 0; t < T; ++t) pool[(size_t) t] = t;
        for (int i = 4; i < c; ++i) {   // a partial shuffle of tokens 4..T-1
            const int k = i + (int) (rng() % (uint32_t) (T - i));
            std::swap(pool[(size_t) i], pool[(size_t) k]);
            l.push_back(pool[(size_t) i]);
        }
        std::sort(l.begin(), l.end());
    }
    return lists;
}
std::vector<std::vector<int32_t>> moved(std::vector<std::vector<int32_t>> lists) {
    for (auto& l : lists) {
        std::reverse(l.begin(), l.end());
        if (!l.empty()) std::rotate(l.begin(), l.begin() + (std::ptrdiff_t) (l.size() / 3), l.end());
    }
    return lists;
}

// the read: each token's top 8 of 256 experts by weighted random keys (expert weights e^(0.6 N)), rows in token order
Routing read_routing(int T, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> u(1e-12, 1.0);
    std::vector<double> w((size_t) E);
    for (auto& v : w) v = std::exp(0.6 * nd(rng));
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<std::pair<double, int>> key((size_t) E);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) key[(size_t) e] = {std::log(u(rng)) / w[(size_t) e], e};
        std::partial_sort(key.begin(), key.begin() + TOPK, key.end(), [](auto a, auto b) { return a.first > b.first; });
        for (int k = 0; k < TOPK; ++k) lists[(size_t) key[(size_t) k].second].push_back(t);
    }
    return from_lists(T, lists, {fp4::kMaxBatch, E - fp4::kMaxBatch});
}

struct Run {
    std::vector<int32_t> tile_off, blk_off, blk_gate;
    std::vector<uint8_t> a4x;
    std::vector<float> gsx, gsh, out32;
    std::vector<uint16_t> h, out16;
    bool guard_ok = true;
    float us = 0.0f;
};

// One layer as the prompt path runs it; `bf16`: the down product's BF16 rows (dm16), else FP32 rows; `reps` > 0: timed
Run run_layer(const Routing& R, const Dev& x, const Dev& blobs, bool bf16, int reps = 0) {
    const int64_t rows = R.rows();
    const size_t osz = bf16 ? 2 : 4;
    Dev bounds(((size_t) E + 1) * 4), ids((size_t) rows * 4), a4x(fp4::token_bytes(R.T, N)), gsx((size_t) R.T * 4);
    Dev tile_off(((size_t) E + 1) * 4), blk_off(((size_t) E + 1) * 4), blk_gate(((size_t) E + 1) * 4);
    Dev h((size_t) (rows + GUARD) * FF * 2), a4h(fp4::a4_bytes(rows, FF, E)), gsh(fp4::scale_count(rows, E) * 4);
    Dev out((size_t) (rows + GUARD) * N * osz);
    up(bounds, R.bounds);
    up(ids, R.ids);
    ck(cudaMemset(h.p, 0xA5, (size_t) (rows + GUARD) * FF * 2), "memset h");
    ck(cudaMemset(out.p, 0xA5, (size_t) (rows + GUARD) * N * osz), "memset out");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    auto layer = [&] {
        fp4::quantize_tokens(x.as<float>(), R.T, N, N, a4x.p, gsx.as<float>(), s);
        fp4::plan_blocks(bounds.as<int32_t>(), E, tile_off.as<int32_t>(), blk_off.as<int32_t>(), s, blk_gate.as<int32_t>());
        int e0 = 0;
        for (const int n : R.batches) {
            fp4::Batch b;
            b.n = n;
            for (int i = 0; i < n; ++i) b.blob[i] = blobs.as<uint8_t>() + (size_t) (e0 + i) * STRIDE;
            b.bounds = bounds.as<int32_t>() + e0;
            b.tile_off = tile_off.as<int32_t>() + e0;
            b.blk_off = blk_off.as<int32_t>() + e0;
            b.blk_gate = blk_gate.as<int32_t>() + e0;
            b.ids = ids.as<int32_t>();
            b.a4x = a4x.p;
            b.gsx = gsx.as<float>();
            b.tokens = R.T;
            b.total_rows = rows;
            b.down_off = DOWN_OFF;
            b.tail_off = TAIL_OFF;
            b.h_bf16 = h.as<uint16_t>();
            b.a4h = a4h.p;
            b.gsh = gsh.as<float>();
            b.dm = out.as<float>();
            b.n_embd = N;
            b.ff = FF;
            if (bf16) b.dm16 = out.as<uint16_t>();
            fp4::run_batch(b, s);
            e0 += n;
        }
    };
    Run r;
    layer();
    ck(cudaStreamSynchronize(s), "layer");
    if (reps > 0) {
        for (int w = 0; w < 2; ++w) layer();
        cudaEvent_t e0, e1;
        ck(cudaEventCreate(&e0), "event");
        ck(cudaEventCreate(&e1), "event");
        ck(cudaEventRecord(e0, s), "record");
        for (int i = 0; i < reps; ++i) layer();
        ck(cudaEventRecord(e1, s), "record");
        ck(cudaEventSynchronize(e1), "timed layers");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
        r.us = 1e3f * ms / (float) reps;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
    }
    ck(cudaStreamDestroy(s), "stream");
    r.tile_off = down<int32_t>(tile_off, (size_t) E + 1);
    r.blk_off = down<int32_t>(blk_off, (size_t) E + 1);
    r.blk_gate = down<int32_t>(blk_gate, (size_t) E + 1);
    r.a4x = down<uint8_t>(a4x, fp4::token_bytes(R.T, N));
    r.gsx = down<float>(gsx, (size_t) R.T);
    r.gsh = down<float>(gsh, fp4::scale_count(rows, E));
    std::vector<uint16_t> hh = down<uint16_t>(h, (size_t) (rows + GUARD) * FF);
    for (size_t i = (size_t) rows * FF; i < hh.size(); ++i) r.guard_ok = r.guard_ok && hh[i] == 0xA5A5u;
    hh.resize((size_t) rows * FF);
    r.h = std::move(hh);
    if (bf16) {
        std::vector<uint16_t> o = down<uint16_t>(out, (size_t) (rows + GUARD) * N);
        for (size_t i = (size_t) rows * N; i < o.size(); ++i) r.guard_ok = r.guard_ok && o[i] == 0xA5A5u;
        o.resize((size_t) rows * N);
        r.out16 = std::move(o);
    } else {
        std::vector<float> o = down<float>(out, (size_t) (rows + GUARD) * N);
        for (size_t i = (size_t) rows * N; i < o.size(); ++i) {
            uint32_t u;
            std::memcpy(&u, &o[i], 4);
            r.guard_ok = r.guard_ok && u == 0xA5A5A5A5u;
        }
        o.resize((size_t) rows * N);
        r.out32 = std::move(o);
    }
    return r;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

void check_plan(const char* name, const Routing& R, const Run& r) {
    int32_t t = 0, b = 0, g = 0;
    for (int e = 0; e <= E; ++e) {
        if (r.tile_off[(size_t) e] != t || r.blk_off[(size_t) e] != b || r.blk_gate[(size_t) e] != g) {
            fail(std::string(name) + ": plan_blocks offsets at expert " + std::to_string(e));
            return;
        }
        if (e == E) break;
        const int c = R.bounds[(size_t) e + 1] - R.bounds[(size_t) e];
        t += (c + 63) / 64;
        b += (c + 127) / 128;
        g += (c + 191) / 192;
    }
}

// a token's code bytes, scale bytes and token scale against the CPU rounding's, bitwise
bool planes_equal(const A4& c, const uint8_t* codes, const uint8_t* scales, float g) {
    return same_bits(c.g, g) && std::memcmp(c.codes.data(), codes, c.codes.size()) == 0 &&
           std::memcmp(c.scales.data(), scales, c.scales.size()) == 0;
}

// The CPU rounding of every token, checked bitwise against the token planes; returns it (x4 [T][N] without g, and g)
std::vector<A4> check_tokens(const char* name, const Routing& R, const std::vector<float>& x, const Run& r) {
    std::vector<A4> a((size_t) R.T);
    std::atomic<int> bad{0};
    const uint8_t* scales = r.a4x.data() + (size_t) R.T * (N / 2);
    parallel(R.T, [&](int t) {
        a[(size_t) t] = round_row(x.data() + (size_t) t * N, N, true);
        if (!planes_equal(a[(size_t) t], r.a4x.data() + (size_t) t * (N / 2), scales + (size_t) t * (N / 16), r.gsx[(size_t) t]) &&
            bad.fetch_add(1) == 0)
            fail(std::string(name) + ": token planes differ from the CPU rounding at token " + std::to_string(t));
    });
    std::printf("  %s: token planes of %d tokens bitwise the CPU rounding (code and scale bytes, token scales) -> %s\n", name,
                R.T, bad.load() ? "FAIL" : "ok");
    return a;
}

// H and the down rows against double references, on every row or on `sample`d ones (each expert's first and last row
// and every 97th)
void check_products(const char* name, const Routing& R, const std::vector<A4>& tok, const std::vector<uint8_t>& blobs,
                    const Run& r16, const Run* r32, bool sample) {
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::atomic<int64_t> checked{0}, bad_h{0}, bad_s{0}, bad_d{0}, bad_b{0};
    std::mutex mu;
    double worst_h = 0, worst_d = 0;
    parallel(E, [&](int e) {
        const int32_t r0 = R.bounds[(size_t) e], r1 = R.bounds[(size_t) e + 1];
        if (r1 == r0) return;
        const uint8_t* blob = blobs.data() + (size_t) e * STRIDE;
        std::vector<float> wgu((size_t) 2 * FF * N), wd((size_t) N * FF);
        for (int o = 0; o < 2 * FF; ++o) tr->to_float(blob + (size_t) o * GU_ROW, wgu.data() + (size_t) o * N, N);
        for (int o = 0; o < N; ++o) tr->to_float(blob + DOWN_OFF + (size_t) o * D_ROW, wd.data() + (size_t) o * FF, FF);
        float tail[4];
        std::memcpy(tail, blob + TAIL_OFF, 16);
        std::vector<double> ref((size_t) std::max(N, FF));
        std::vector<float> hrow((size_t) FF);
        double wh = 0, wdn = 0;
        for (int32_t row = r0; row < r1; ++row) {
            if (sample && row != r0 && row != r1 - 1 && row % 97 != 0) continue;
            ++checked;
            const A4& t = tok[(size_t) R.ids[(size_t) row]];
            const uint16_t* h = r16.h.data() + (size_t) row * FF;
            double hmax = 0;
            for (int f = 0; f < FF; ++f) {
                const float* wg = wgu.data() + (size_t) f * N;
                const float* wu = wgu.data() + (size_t) (FF + f) * N;
                double ag = 0, au = 0;
                for (int k = 0; k < N; ++k) {
                    ag += (double) wg[k] * t.q[(size_t) k];
                    au += (double) wu[k] * t.q[(size_t) k];
                }
                const double gd = ag * t.g * tail[0], ud = au * t.g * tail[1];
                ref[(size_t) f] = tail[2] * ud * gd / (1.0 + std::exp(-gd));
                hmax = std::max(hmax, std::fabs(ref[(size_t) f]));
            }
            bool hok = true;
            for (int f = 0; f < FF; ++f) {
                const double d = std::fabs((double) bf16(h[f]) - ref[(size_t) f]);
                hok = hok && std::isfinite(bf16(h[f])) && d <= (0.00390625 + 1e-5) * std::fabs(ref[(size_t) f]) + 1e-4 * hmax;
                if (hmax > 0) wh = std::max(wh, d / hmax);
            }
            if (!hok && bad_h.fetch_add(1) == 0)
                fail(std::string(name) + ": H row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
            // H's FP4 rounding, its token scale at the row's tile position, and the down product on it
            for (int f = 0; f < FF; ++f) hrow[(size_t) f] = bf16(h[f]);
            const A4 hq = round_row(hrow.data(), FF, false);
            const size_t pos = (size_t) r16.tile_off[(size_t) e] * fp4::kTileTokens + (size_t) (row - r0);
            if (!same_bits(hq.g, r16.gsh[pos]) && bad_s.fetch_add(1) == 0)
                fail(std::string(name) + ": H token scale of row " + std::to_string(row) + " differs from the CPU rounding");
            double dmax = 0, e2 = 0, q2 = 0;
            for (int n = 0; n < N; ++n) {
                const float* w = wd.data() + (size_t) n * FF;
                double a = 0;
                for (int f = 0; f < FF; ++f) a += (double) w[f] * hq.q[(size_t) f];
                ref[(size_t) n] = a * hq.g;
                dmax = std::max(dmax, std::fabs(ref[(size_t) n]));
            }
            bool dok = true;
            const uint16_t* o16 = r16.out16.data() + (size_t) row * N;
            for (int n = 0; n < N; ++n) {
                const double rv = ref[(size_t) n];
                if (r32) {
                    const float v = r32->out32[(size_t) row * N + (size_t) n];
                    const double d = (double) v - rv;
                    e2 += d * d;
                    q2 += rv * rv;
                    dok = dok && std::isfinite(v) && std::fabs(d) <= 1e-3 * dmax;
                    if (to_bf16(v) != o16[n] && bad_b.fetch_add(1) == 0)
                        fail(std::string(name) + ": BF16 output row " + std::to_string(row) + " is not the FP32 row rounded");
                } else {
                    const double d = std::fabs((double) bf16(o16[n]) - rv);
                    dok = dok && std::isfinite(bf16(o16[n])) && d <= (0.00390625 + 1e-5) * std::fabs(rv) + 1e-3 * dmax;
                    if (dmax > 0) wdn = std::max(wdn, d / dmax);
                }
            }
            if (r32 && q2 > 0) {
                const double rel = std::sqrt(e2 / q2);
                wdn = std::max(wdn, rel);
                dok = dok && rel <= 1e-4;
            }
            if (!dok && bad_d.fetch_add(1) == 0)
                fail(std::string(name) + ": output row " + std::to_string(row) + " (expert " + std::to_string(e) + ") off its reference");
        }
        std::lock_guard<std::mutex> lk(mu);
        worst_h = std::max(worst_h, wh);
        worst_d = std::max(worst_d, wdn);
    });
    const bool ok = bad_h == 0 && bad_s == 0 && bad_d == 0 && bad_b == 0;
    std::printf("  %s: %lld rows: H worst |d| / row max %.2e; H scales bitwise; output %s %.2e%s -> %s\n", name,
                (long long) checked.load(), worst_h, r32 ? "FP32 worst row rel RMS" : "BF16 worst |d| / row max", worst_d,
                r32 ? ", BF16 rows the FP32 rows rounded" : "", ok ? "ok" : "FAIL");
}

void check_zero_and_guard(const char* name, const Routing& R, const Run& r) {
    bool zero = true;
    for (int64_t row = 0; row < R.rows(); ++row) {
        if (R.ids[(size_t) row] != 0) continue;
        for (int f = 0; f < FF; ++f) zero = zero && bf16(r.h[(size_t) row * FF + (size_t) f]) == 0.0f;
        for (int n = 0; n < N; ++n)
            zero = zero && (r.out16.empty() ? r.out32[(size_t) row * N + (size_t) n] == 0.0f
                                            : bf16(r.out16[(size_t) row * N + (size_t) n]) == 0.0f);
    }
    if (!zero) fail(std::string(name) + ": the zero token's rows are not zero");
    if (!r.guard_ok) fail(std::string(name) + ": a write past the last row");
    std::printf("  %s: zero token's rows zero, nothing past the last row -> %s\n", name, zero && r.guard_ok ? "ok" : "FAIL");
}

// every (expert, token) row of A against the same row of B: H and output bitwise
void check_moved(const Routing& A, const Run& ra, const Routing& B, const Run& rb) {
    int64_t n = 0, bad = 0;
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> at((size_t) A.T, -1);
        for (int32_t row = B.bounds[(size_t) e]; row < B.bounds[(size_t) e + 1]; ++row) at[(size_t) B.ids[(size_t) row]] = row;
        for (int32_t row = A.bounds[(size_t) e]; row < A.bounds[(size_t) e + 1]; ++row) {
            const int32_t other = at[(size_t) A.ids[(size_t) row]];
            ++n;
            const bool same = other >= 0 &&
                              std::memcmp(&ra.h[(size_t) row * FF], &rb.h[(size_t) other * FF], FF * 2) == 0 &&
                              std::memcmp(&ra.out16[(size_t) row * N], &rb.out16[(size_t) other * N], N * 2) == 0;
            if (!same && bad++ == 0) fail("moved: expert " + std::to_string(e) + " row " + std::to_string(row) + " differs under the second routing");
        }
    }
    std::printf("  moved: %lld rows in other blocks, neighbours and batches, H and output bitwise -> %s\n", (long long) n,
                bad ? "FAIL" : "ok");
}

void print_hash(const char* name, const Run& r) {
    const uint64_t out = r.out16.empty() ? fnv(r.out32.data(), r.out32.size() * 4) : fnv(r.out16.data(), r.out16.size() * 2);
    std::printf("hash %s H %016llx out %016llx\n", name, (unsigned long long) fnv(r.h.data(), r.h.size() * 2),
                (unsigned long long) out);
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
#if BASALT_CUDA_CC < 90
    std::printf("SKIP: moe_fp4_tma_test requires sm_90+ TMA\n");
    return 77;
#endif
    if (!fp4::tma_fits(N, FF)) {
        std::printf("FAIL: %d / %d do not take the TMA kernels\n", N, FF);
        return 1;
    }
    const std::vector<uint8_t> blobs = make_blobs(7);
    Dev dblobs(blobs.size());
    up(dblobs, blobs);
    fp4::warm();

    std::mt19937 rng(5);
    const int TR = 16739;
    const Routing read = read_routing(TR, rng);
    const std::vector<float> xr = make_tokens(TR, rng);
    Dev dxr(xr.size() * 4);
    up(dxr, xr);
    if (bench) {
        const Run r = run_layer(read, dxr, dblobs, true, 20);
        print_hash("read", r);
        std::printf("bench: run_batch, %d tokens x top %d over %d experts (%lld rows, %d batches), BF16 output: %.1f us a layer\n",
                    TR, TOPK, E, (long long) read.rows(), (int) read.batches.size(), r.us);
        return 0;
    }

    std::printf("edges: 1200 tokens, named expert counts, batches of 128 + 128\n");
    const int TE = 1200;
    const std::vector<float> xe = make_tokens(TE, rng);
    Dev dxe(xe.size() * 4);
    up(dxe, xe);
    const auto lists = edge_lists(TE, rng);
    const Routing ea = from_lists(TE, lists, {fp4::kMaxBatch, E - fp4::kMaxBatch});
    const Routing eb = from_lists(TE, moved(lists), {37, fp4::kMaxBatch, E - 37 - fp4::kMaxBatch});
    const Run a16 = run_layer(ea, dxe, dblobs, true), a32 = run_layer(ea, dxe, dblobs, false);
    check_plan("edges", ea, a16);
    const std::vector<A4> te = check_tokens("edges", ea, xe, a16);
    if (std::memcmp(a16.h.data(), a32.h.data(), a16.h.size() * 2) != 0) fail("edges: H differs between the BF16 and FP32 output runs");
    check_products("edges", ea, te, blobs, a16, &a32, false);
    check_zero_and_guard("edges BF16", ea, a16);
    check_zero_and_guard("edges FP32", ea, a32);
    const Run b16 = run_layer(eb, dxe, dblobs, true);
    check_moved(ea, a16, eb, b16);
    print_hash("edges", a16);
    print_hash("edges-fp32", a32);

    std::printf("read: %d tokens x top %d, %lld rows, batches of 128 + 128, sampled rows\n", TR, TOPK, (long long) read.rows());
    const Run r16 = run_layer(read, dxr, dblobs, true);
    check_plan("read", read, r16);
    const std::vector<A4> tr = check_tokens("read", read, xr, r16);
    check_products("read", read, tr, blobs, r16, nullptr, true);
    check_zero_and_guard("read", read, r16);
    print_hash("read", r16);

    if (failures) {
        std::printf("moe_fp4_tma_test: %d failures\n", failures);
        return 1;
    }
    std::printf("moe_fp4_tma_test: all ok\n");
    return 0;
}
