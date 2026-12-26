// tests/kernels/q8_gemm_long_test.cpp - prefill::q8 at long prompt chunks: frozen output hashes, a sampled CPU
// reference, chunk, segment and route invariance, the edge cases of the large-shape route; --bench for the microbench.
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "q8_gemm_fixture.hpp"

namespace {

using namespace basalt::prefill;
using namespace q8_fixture;

// The dense products of the models that run prefill::q8, at long prompt chunks: Qwen4-35B-A3B (hidden 2048), Inkling 2
// (hidden 2304) and Hy4-flash (hidden 3072: attention q_a + kv_a + gate, q_b and output at 32 heads, latent + shared
// expert gate and up, shared expert down, layer 0's FFN down). One weight set a shape, random rows, T tokens.
struct Shape {
    const char* name;
    int nseg;
    int64_t rows[3];
    int64_t K;
};
const Shape kShapes[] = {
    {"qwen4 GDN qkv+z [8192,4096]x2048", 2, {8192, 4096, 0}, 2048},
    {"qwen4 attn q+k+v [8192,512,512]x2048", 3, {8192, 512, 512}, 2048},
    {"qwen4 GDN out / attn o [2048]x4096", 1, {2048, 0, 0}, 4096},
    {"qwen4 GDN z [4096]x2048", 1, {4096, 0, 0}, 2048},
    {"ink2 proj q+k+v [6552,1056,1056]x2304", 3, {6552, 1056, 1056}, 2304},
    {"ink2 out [2304]x3072", 1, {2304, 0, 0}, 3072},
    {"hy4 attn qa+kva+gate [1024,576,8192]x3072", 3, {1024, 576, 8192}, 3072},
    {"hy4 attn q_b [8192]x1024", 1, {8192, 0, 0}, 1024},
    {"hy4 attn out [3072]x8192", 1, {3072, 0, 0}, 8192},
    {"hy4 latent+shexp g/u [1536,1536,1536]x3072", 3, {1536, 1536, 1536}, 3072},
    {"hy4 shexp down [3072]x1536", 1, {3072, 0, 0}, 1536},
    {"hy4 FFN down [3072]x13824", 1, {3072, 0, 0}, 13824},
};
constexpr int kNumShapes = (int) (sizeof(kShapes) / sizeof(kShapes[0]));

// The output hashes of the kernels before the persistent one (FNV-1a over the output bytes of every segment), frozen,
// in kShapes' order: Store at T = 3969, 8192, 16384, 16669, then Add and StoreBF16 at T = 8192. Every output takes the
// same fmaf chain in K order on either kernel, so the bits do not depend on the kernel, the tile or the SM count.
constexpr int64_t kHashT[] = {3969, 8192, 16384, 16669};
constexpr int64_t TMAX = 16669;
constexpr uint64_t kFrozen[kNumShapes][6] = {
    {0x587ff1543a6e3c64ull, 0xe4aeeb15abae266bull, 0x076d8d252843c6d1ull,
     0xbee41cf48b3f2c5bull, 0xd9cbcb89a9dbf4b4ull, 0x91e4e03ce1bd75d8ull},
    {0xcc105a7598ea325cull, 0x6cd75646f73141edull, 0x06416dd55a947170ull,
     0xe95aabac693e1e38ull, 0xba0fb0d539807bffull, 0xecdb932222c42b34ull},
    {0x9f8311be9d7adbe8ull, 0x555c4e0377c07d16ull, 0x850cd30701f05ba4ull,
     0x65552e78c6140461ull, 0x5ef1b2d174d94b5full, 0xa69bf2e2d4a16249ull},
    {0x35a6dad33efa3c25ull, 0x1cc130bdc04c7961ull, 0x3b557d1c00496981ull,
     0x91d14bbd511e6c43ull, 0xf7e390f560545492ull, 0x14333449e6629c27ull},
    {0xd65c8916e8990531ull, 0x57898ebe5995bb04ull, 0xc0e64b5855a87c78ull,
     0x2ba3b38e4c9696d9ull, 0x6bb0b44cbc5b6289ull, 0x9faad0d3208944eeull},
    {0x29ad8abd100b17b3ull, 0x01ebb34f7b914abcull, 0x7f803206cbaea7f1ull,
     0xe2c773ced664795bull, 0x3a50dd98740615f1ull, 0x8491f1dad1711e87ull},
    {0x8bed95ee7392213aull, 0xf7c6e8b403b01543ull, 0xe7739b97b35706c7ull,
     0x5297963ef2f05deaull, 0x358d5e688d133dfcull, 0x111381705ff23088ull},
    {0x2a72fd1531bde96cull, 0xa56436d4bf3b2657ull, 0xed1778d79d58e8f6ull,
     0xf62fa516266b253dull, 0x2002471a50c11004ull, 0xa8532826eeeb54b3ull},
    {0xc3cc775dfb3380d4ull, 0x970811ce88605279ull, 0xeb3ee9627d3bd4fcull,
     0x160ee964a1b6fab1ull, 0x8a3bd919b6b27d65ull, 0x301f292a43c38299ull},
    {0xf2e552fdc26994d1ull, 0xb3fc6c7654260ca3ull, 0x9adaee748fbd8403ull,
     0x6a497d20c141318bull, 0xb80f49a8fc0d159full, 0x0e5e5e9f77709c0bull},
    {0x7bd60ee135584799ull, 0xd748027ef674ff13ull, 0x8f33e5d242e10f3cull,
     0x5e15b0ba316cf185ull, 0x325d78266e05dad3ull, 0xc03943c08444b63aull},
    {0x0413c444b562c9c6ull, 0x1e6d33bc2790ed39ull, 0xaeef0b3be208ed28ull,
     0xdb80a7f0c27e3c56ull, 0xd9d56ee712770902ull, 0x192ed066d0eedfe4ull},
};

// uniform in [-1, 1) from the generator's raw 32 bits, the same on every standard library
float unit(std::mt19937& rng) { return (float) (int32_t) rng() * 0x1p-31f; }

std::vector<float> make_rows(int64_t T, int64_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<float> x((size_t) (T * K));
    for (float& v : x) v = unit(rng);
    return x;
}

struct WSet {
    std::vector<std::vector<block_q8_0>> wb;   // a segment's Q8_0 blocks
    GpuWeight gw[3];
    int64_t total_rows = 0;
    ~WSet() {
        for (GpuWeight& g : gw) g.destroy();
    }
};

void make_set(const Shape& s, uint32_t seed, WSet& set) {
    set.wb.resize((size_t) s.nseg);
    for (int i = 0; i < s.nseg; ++i) {
        const std::vector<float> wf = make_rows(s.rows[i], s.K, seed + 17u * (uint32_t) i);
        make_q8_0(wf, s.rows[i], s.K, set.wb[(size_t) i]);
        set.gw[i].init(set.wb[(size_t) i], s.rows[i], s.K);
        set.total_rows += s.rows[i];
    }
}

// the segmented product of `d_x` (T tokens) into dst[i] (row stride rows + ld_pad), segments nseg_from.. (nseg of them)
void run_product(const Shape& s, const WSet& set, const float* d_x, int64_t T, void* d_act, float* const* dst,
                 q8::Epilogue epi, int nseg_from = 0, int nseg = -1, int64_t ld_pad = 0) {
    if (nseg < 0) nseg = s.nseg;
    q8::quantize(d_x, T, s.K, s.K, d_act, nullptr);
    q8::Segment sg[3];
    for (int i = 0; i < nseg; ++i) {
        const int j = nseg_from + i;
        sg[i] = {set.gw[j].codes(), s.rows[j], set.gw[j].scales_t, dst[j], s.rows[j] + ld_pad};
    }
    q8::gemm_segmented(sg, nseg, s.K, d_act, T, epi, nullptr);
    ck(cudaDeviceSynchronize(), "product");
}

std::vector<uint8_t> d2h(const void* d, size_t bytes) {
    std::vector<uint8_t> h(bytes);
    ck(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost), "d2h");
    return h;
}

uint64_t fnv(const void* p, size_t bytes, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < bytes; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

bool g_ok = true;
void report(bool pass, const char* why, const char* name, const char* what) {
    std::printf("%s %-44s %s\n", pass ? "PASS" : "FAIL", name, what);
    if (!pass) std::printf("  (%s)\n", why);
    g_ok = g_ok && pass;
}

// The CPU reference (double) at sampled outputs of segment `i`: tokens 0, 127, 128, T - 1 and rows 0, 127, 128,
// rows - 1 always, then `extra` random ones of each, every pair. `got(t, r)` reads the kernel's output.
template <class Got>
void check_ref(const char* name, const Shape& s, const WSet& set, int i, const std::vector<float>& x, int64_t T,
               uint32_t seed, int extra, Got got, double tol = 2e-5) {
    std::mt19937 pick(seed);
    std::vector<int64_t> ts = {0, 127, 128, T - 1}, rs = {0, 127, 128, s.rows[i] - 1};
    for (int n = 0; n < extra; ++n) {
        ts.push_back((int64_t) (pick() % (uint32_t) T));
        rs.push_back((int64_t) (pick() % (uint32_t) s.rows[i]));
    }
    const int64_t nb = s.K / 32;
    std::vector<int8_t> q((size_t) s.K);
    std::vector<float> d((size_t) nb);
    double max_abs = 0.0, max_ref = 0.0;
    for (const int64_t t : ts) {
        if (t < 0 || t >= T) continue;
        quantize_row_q8(&x[(size_t) (t * s.K)], s.K, q.data(), d.data());
        for (const int64_t r : rs) {
            if (r < 0 || r >= s.rows[i]) continue;
            const double ref = dot_q8_double(q.data(), d.data(), &set.wb[(size_t) i][(size_t) (r * nb)], nb);
            max_abs = std::max(max_abs, std::fabs(got(t, r) - ref));
            max_ref = std::max(max_ref, std::fabs(ref));
        }
    }
    const double rel = max_ref > 0.0 ? max_abs / max_ref : max_abs;
    char what[160];
    std::snprintf(what, sizeof what, "seg %d T=%lld vs CPU double (%zu x %zu): max_abs=%.3e max_abs/max|ref|=%.3e",
                  i, (long long) T, ts.size(), rs.size(), max_abs, rel);
    report(rel <= tol, "tolerance 2e-5 of max|ref|", name, what);
}

void run_hash() {
    for (int si = 0; si < kNumShapes; ++si) {
        const Shape& s = kShapes[si];
        WSet set;
        make_set(s, 100 + 1000 * (uint32_t) si, set);
        const std::vector<float> xs = make_rows(TMAX, s.K, 7 + (uint32_t) si);
        float* d_x = nullptr;
        void* d_act = nullptr;
        ck(cudaMalloc(&d_x, xs.size() * 4), "x");
        ck(cudaMemcpy(d_x, xs.data(), xs.size() * 4, cudaMemcpyHostToDevice), "x up");
        ck(cudaMalloc(&d_act, q8::act_bytes(TMAX, s.K)), "act");
        float* d_y[3] = {};
        float* d_z[3] = {};
        for (int i = 0; i < s.nseg; ++i) {
            ck(cudaMalloc(&d_y[i], (size_t) (TMAX * s.rows[i]) * 4), "y");
            ck(cudaMalloc(&d_z[i], (size_t) (TMAX * s.rows[i]) * 4), "z");
        }
        // the hashes (Store at every T, Add and StoreBF16 at T = 8192); the T = TMAX Store product is kept
        std::vector<std::vector<float>> full((size_t) s.nseg);
        for (int e = 0; e < 6; ++e) {
            const int64_t T = e < 4 ? kHashT[e] : 8192;
            const q8::Epilogue epi = e < 4 ? q8::Epilogue::Store : e == 4 ? q8::Epilogue::Add : q8::Epilogue::StoreBF16;
            for (int i = 0; i < s.nseg; ++i) ck(cudaMemset(d_y[i], 0x3c, (size_t) (TMAX * s.rows[i]) * 4), "fill");
            run_product(s, set, d_x, T, d_act, d_y, epi);
            uint64_t h = 1469598103934665603ull;
            for (int i = 0; i < s.nseg; ++i) {
                const std::vector<uint8_t> y = d2h(d_y[i], (size_t) (T * s.rows[i]) * (e == 5 ? 2 : 4));
                h = fnv(y.data(), y.size(), h);
                if (e == 3) {
                    full[(size_t) i].resize((size_t) (T * s.rows[i]));
                    std::memcpy(full[(size_t) i].data(), y.data(), y.size());
                }
            }
            char what[96];
            std::snprintf(what, sizeof what, "hash T=%5lld %-9s %016llx", (long long) T,
                          e < 4 ? "Store" : e == 4 ? "Add" : "StoreBF16", (unsigned long long) h);
            report(h == kFrozen[si][e], "differs from the frozen hash", s.name, what);
        }
        for (int i = 0; i < s.nseg; ++i)
            check_ref(s.name, s, set, i, xs, TMAX, 55 + (uint32_t) si, 60,
                      [&](int64_t t, int64_t r) { return (double) full[(size_t) i][(size_t) (t * s.rows[i] + r)]; });
        // invariances against the T = TMAX Store product: the first rows of shorter chunks (below 1024 tokens the
        // 64 x 64 kernel runs), a chunk that starts inside a tile, every segment alone
        const auto same = [&](const char* what, int i, int64_t t0, int64_t T) {
            const std::vector<uint8_t> z = d2h(d_z[i], (size_t) (T * s.rows[i]) * 4);
            const bool eq = std::memcmp(z.data(), full[(size_t) i].data() + (size_t) (t0 * s.rows[i]), z.size()) == 0;
            char w[120];
            std::snprintf(w, sizeof w, "%s seg %d (tokens %lld..%lld)", what, i, (long long) t0, (long long) (t0 + T));
            report(eq, "bits differ from the long product", s.name, w);
        };
        for (const int64_t T : {512, 1000, 1023, 5000}) {
            run_product(s, set, d_x, T, d_act, d_z, q8::Epilogue::Store);
            for (int i = 0; i < s.nseg; ++i) same("first rows bitwise", i, 0, T);
        }
        run_product(s, set, d_x + 3000 * s.K, 4500, d_act, d_z, q8::Epilogue::Store);
        for (int i = 0; i < s.nseg; ++i) same("chunk from token 3000 bitwise", i, 3000, 4500);
        if (s.nseg > 1) {
            for (int i = 0; i < s.nseg; ++i) run_product(s, set, d_x, TMAX, d_act, d_z, q8::Epilogue::Store, i, 1);
            for (int i = 0; i < s.nseg; ++i) same("segment alone bitwise", i, 0, TMAX);
        }
        for (int i = 0; i < s.nseg; ++i) {
            cudaFree(d_y[i]);
            cudaFree(d_z[i]);
        }
        cudaFree(d_x);
        cudaFree(d_act);
    }
}

// The edges of the large-shape route, with enough tiles to take it on a card of up to 188 SMs: the shortest K it takes
// and an odd count of stages, rows that end inside a tile, a padded output stride with Add, StoreBF16, segments
// narrower than a tile (alone, below the route). Each against the CPU reference (StoreBF16: bitwise the Store output
// rounded once); the padding columns untouched; each segment alone bitwise the same as in the segmented launch.
void run_edges() {
    const struct {
        Shape s;
        int64_t T, pad;
        q8::Epilogue epi;
    } cases[] = {
        {{"edge K=512 [770]x512", 1, {770, 0, 0}, 512}, 8200, 0, q8::Epilogue::Store},
        {{"edge K=576 [770]x576 Add ld+2", 1, {770, 0, 0}, 576}, 8200, 2, q8::Epilogue::Add},
        {{"edge [2306]x2304 StoreBF16", 1, {2306, 0, 0}, 2304}, 4100, 0, q8::Epilogue::StoreBF16},
        {{"edge segments [6552,66,2]x2304", 3, {6552, 66, 2}, 2304}, 4100, 0, q8::Epilogue::Store},
    };
    uint32_t seed = 900;
    for (const auto& c : cases) {
        const Shape& s = c.s;
        WSet set;
        make_set(s, seed, set);
        const std::vector<float> x = make_rows(c.T, s.K, seed + 1);
        seed += 10;
        float* d_x = nullptr;
        void* d_act = nullptr;
        ck(cudaMalloc(&d_x, x.size() * 4), "x");
        ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x up");
        ck(cudaMalloc(&d_act, q8::act_bytes(c.T, s.K)), "act");
        float* d_y[3] = {};
        float* d_z[3] = {};
        std::vector<std::vector<float>> base((size_t) s.nseg);
        for (int i = 0; i < s.nseg; ++i) {
            const int64_t ld = s.rows[i] + c.pad;
            ck(cudaMalloc(&d_y[i], (size_t) (c.T * ld) * 4), "y");
            ck(cudaMalloc(&d_z[i], (size_t) (c.T * ld) * 4), "z");
            std::mt19937 rng(seed + (uint32_t) i);
            base[(size_t) i].resize((size_t) (c.T * ld));
            for (float& v : base[(size_t) i]) v = 3.0f * unit(rng);
            ck(cudaMemcpy(d_y[i], base[(size_t) i].data(), (size_t) (c.T * ld) * 4, cudaMemcpyHostToDevice), "y up");
        }
        const bool bf16 = c.epi == q8::Epilogue::StoreBF16;
        run_product(s, set, d_x, c.T, d_act, d_y, c.epi, 0, -1, c.pad);
        if (bf16) run_product(s, set, d_x, c.T, d_act, d_z, q8::Epilogue::Store);
        for (int i = 0; i < s.nseg; ++i) {
            const int64_t ld = s.rows[i] + c.pad;
            const std::vector<uint8_t> yb = d2h(d_y[i], (size_t) (c.T * ld) * 4);
            const float* y = reinterpret_cast<const float*>(yb.data());
            const float* b = base[(size_t) i].data();
            if (bf16) {
                // the Store product against the reference, then StoreBF16 bitwise its BF16 rounding
                const std::vector<uint8_t> zb = d2h(d_z[i], (size_t) (c.T * ld) * 4);
                const float* z = reinterpret_cast<const float*>(zb.data());
                check_ref(s.name, s, set, i, x, c.T, seed + 5, 64,
                          [&](int64_t t, int64_t r) { return (double) z[t * ld + r]; });
                const uint16_t* yh = reinterpret_cast<const uint16_t*>(y);
                bool eq = true;
                for (int64_t n = 0; n < c.T * ld && eq; ++n) {
                    const __nv_bfloat16 r = __float2bfloat16_rn(z[n]);
                    uint16_t rb;
                    std::memcpy(&rb, &r, 2);
                    eq = yh[n] == rb;
                }
                report(eq, "a BF16 output is not the Store output rounded once", s.name,
                       "StoreBF16 = Store rounded to BF16");
                continue;
            }
            const bool add = c.epi == q8::Epilogue::Add;
            check_ref(s.name, s, set, i, x, c.T, seed + 5, 64,
                      [&](int64_t t, int64_t r) {
                          return (double) y[t * ld + r] - (add ? (double) b[t * ld + r] : 0.0);
                      });
            bool pad_ok = true;
            for (int64_t t = 0; t < c.T; ++t)
                for (int64_t r = s.rows[i]; r < ld; ++r)
                    pad_ok = pad_ok && std::memcmp(&y[t * ld + r], &b[t * ld + r], 4) == 0;
            if (c.pad > 0) report(pad_ok, "a column past the rows was written", s.name, "padding columns untouched");
            if (s.nseg > 1) {
                run_product(s, set, d_x, c.T, d_act, d_z, c.epi, i, 1);
                const std::vector<uint8_t> zb = d2h(d_z[i], (size_t) (c.T * ld) * 4);
                char w[64];
                std::snprintf(w, sizeof w, "segment %d alone bitwise", i);
                report(std::memcmp(zb.data(), yb.data(), yb.size()) == 0, "bits differ from the segmented launch",
                       s.name, w);
            }
        }
        for (int i = 0; i < s.nseg; ++i) {
            cudaFree(d_y[i]);
            cudaFree(d_z[i]);
        }
        cudaFree(d_x);
        cudaFree(d_act);
    }
}

// The microbench: the segmented product (quantized rows in place) of every shape above at T = 1024 to 16384, then the
// points around the route's boundary (few tiles a SM, uneven T, short K), so a run on any card shows both sides of it.
void bench_one(const Shape& s, const WSet& set, int64_t T, cudaEvent_t e0, cudaEvent_t e1) {
    const std::vector<float> x = make_rows(T, s.K, 300 + (uint32_t) T);
    float* d_x = nullptr;
    void* d_act = nullptr;
    ck(cudaMalloc(&d_x, x.size() * 4), "b x");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "b x up");
    ck(cudaMalloc(&d_act, q8::act_bytes(T, s.K)), "b act");
    q8::quantize(d_x, T, s.K, s.K, d_act, nullptr);
    float* d_y[3] = {};
    q8::Segment sg[3];
    int64_t tiles = 0;
    for (int i = 0; i < s.nseg; ++i) {
        ck(cudaMalloc(&d_y[i], (size_t) (T * s.rows[i]) * 4), "b y");
        sg[i] = {set.gw[i].codes(), s.rows[i], set.gw[i].scales_t, d_y[i], s.rows[i]};
        tiles += (s.rows[i] + 127) / 128;
    }
    tiles *= (T + 127) / 128;
    const int warm = 5, iters = 30;
    for (int i = 0; i < warm; ++i) q8::gemm_segmented(sg, s.nseg, s.K, d_act, T, q8::Epilogue::Store, nullptr);
    ck(cudaEventRecord(e0), "r0");
    for (int i = 0; i < iters; ++i) q8::gemm_segmented(sg, s.nseg, s.K, d_act, T, q8::Epilogue::Store, nullptr);
    ck(cudaEventRecord(e1), "r1");
    ck(cudaEventSynchronize(e1), "sync");
    float ms = 0.0f;
    ck(cudaEventElapsedTime(&ms, e0, e1), "el");
    ms /= iters;
    const double ops = 2.0 * (double) T * (double) set.total_rows * (double) s.K;
    std::printf("BENCH %-44s T=%5lld %5lld tiles  %8.1f us  %6.1f TOP/s\n", s.name, (long long) T, (long long) tiles,
                ms * 1000.0, ops / (ms * 1e9));
    for (int i = 0; i < s.nseg; ++i) cudaFree(d_y[i]);
    cudaFree(d_x);
    cudaFree(d_act);
}

void run_bench() {
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0");
    ck(cudaEventCreate(&e1), "e1");
    for (int si = 0; si < kNumShapes; ++si) {
        WSet set;
        make_set(kShapes[si], 200 + 1000 * (uint32_t) si, set);
        for (const int64_t T : {1024, 2048, 4096, 8192, 16384}) bench_one(kShapes[si], set, T, e0, e1);
    }
    // 128 x 128 tiles from about one to a few a SM, uneven T, and short K
    const struct {
        Shape s;
        int64_t T[6];
    } edges[] = {
        {{"edge [256]x8192", 1, {256, 0, 0}, 8192}, {2304, 2560, 3072, 3584, 4096, 8192}},
        {{"edge [512]x2048", 1, {512, 0, 0}, 2048}, {1152, 1536, 2047, 2560, 3953, 8192}},
        {{"edge [1024]x2048", 1, {1024, 0, 0}, 2048}, {1024, 1536, 2048, 3953, 0, 0}},
        {{"edge ink2 k or v [1056]x2304", 1, {1056, 0, 0}, 2304}, {1024, 1536, 2048, 0, 0, 0}},
        {{"edge [2048]x4096", 1, {2048, 0, 0}, 4096}, {1152, 3953, 0, 0, 0, 0}},
        {{"edge K=256 [8192]x256", 1, {8192, 0, 0}, 256}, {1024, 2048, 4096, 16384, 0, 0}},
        {{"edge K=512 [2048]x512", 1, {2048, 0, 0}, 512}, {1024, 2048, 4096, 16384, 0, 0}},
    };
    uint32_t seed = 500;
    for (const auto& e : edges) {
        WSet set;
        make_set(e.s, seed, set);
        seed += 10;
        for (const int64_t T : e.T)
            if (T > 0) bench_one(e.s, set, T, e0, e1);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major < 12) {
        std::printf("SKIP: requires Blackwell (sm_120+)\n");
        return 77;
    }
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench();
            return 0;
        }
    }
    run_hash();
    run_edges();
    if (!g_ok) {
        std::printf("FAIL: q8 long-chunk checks\n");
        return 1;
    }
    std::printf("ALL Q8 GEMM LONG TESTS PASSED\n");
    return 0;
}
