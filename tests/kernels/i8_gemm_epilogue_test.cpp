// tests/kernels/i8_gemm_epilogue_test.cpp - the int8 product's epilogues agree bit for bit: StoreBF16 stores the BF16
// rounding (to nearest even) of what Store stores, and Add adds Store's value to what was there, on every path the
// token count and the split-K workspace pick (the few-token GEMV, the Tiny / Small / Mid / Big tiles, split K,
// stream-K), and what the workspace's paths store is what the tiles alone store. Then a Qwen4-35B-A3B read's int8
// shapes at 16739 tokens and the tile paths around the epilogue's scale copy against a CPU reference of the same
// arithmetic, FP32 and BF16. Windows of a plane keep the bits of the whole plane's product. A product repeated
// beside copy traffic on another stream (host-to-device and device-to-device) keeps its quiet bits, at a call length
// for each tile: a stage refilled before every consumer's shared reads completed shows up only under such timing.
// --stress N: that repeat count (default 100; 0 only with --bench, which skips the repeat). --bench: after the
// checks, the prompt read's int8 shapes at 16739 tokens and a K sweep over 12288 rows on the 128 x 256 tiles, per
// epilogue; a fit of the time a tile against its K stages splits it into a cost a stage and a fixed cost a tile.
// BASALT_I8_RASTER applies as in the engine.
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace i8 = basalt::prefill::i8;

#define CK(x) do { cudaError_t e_ = (x); if (e_) { std::printf("CUDA %s @%d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

static uint16_t bf16_rne(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// a --stress count: decimal digits only, at most 1000000; -1 otherwise
static int stress_count(const char* s) {
    long v = 0;
    if (*s == '\0') return -1;
    for (; *s; ++s) {
        if (*s < '0' || *s > '9' || (v = v * 10 + (*s - '0')) > 1000000) return -1;
    }
    return (int) v;
}

namespace {

constexpr int64_t kT = 16739;

struct Shape {
    const char* name;
    int64_t K;
    std::vector<int64_t> rows;
    i8::Epilogue epi;
    int calls;   // a 16K read's launches (30 GDN layers, 10 QSA layers)
};

struct Pool {
    std::vector<void*> p;
    void* get(size_t b) {
        void* x = nullptr;
        CK(cudaMalloc(&x, b));
        p.push_back(x);
        return x;
    }
    ~Pool() { for (void* x : p) cudaFree(x); }
};

// random codes in [-127, 127], scales near the models' magnitudes
void fill_plane(void* plane, int64_t rows, int64_t cols, std::mt19937& rng) {
    std::vector<int8_t> c((size_t) (rows * cols));
    for (size_t i = 0; i < c.size(); i += 4) {
        const uint32_t r = rng();
        for (int b = 0; b < 4 && i + b < c.size(); ++b) {
            const int8_t v = (int8_t) (r >> (8 * b));
            c[i + b] = v == -128 ? (int8_t) -127 : v;
        }
    }
    std::vector<float> sc((size_t) rows);
    for (auto& v : sc) v = 0.002f + 0.001f * (float) (rng() % 1000) / 1000.0f;
    CK(cudaMemcpy(plane, c.data(), c.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(i8::plane_scales(plane, rows, cols), sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
}

// best of 3 sets of 5 calls, us a call
double time_us(const std::vector<i8::Segment>& seg, int64_t K, const void* act, i8::Epilogue epi) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    i8::gemm_segmented(seg.data(), (int) seg.size(), K, act, kT, epi, nullptr);
    double best = 1e30;
    for (int set = 0; set < 3; ++set) {
        CK(cudaEventRecord(a));
        for (int r = 0; r < 5; ++r) i8::gemm_segmented(seg.data(), (int) seg.size(), K, act, kT, epi, nullptr);
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, 1e3 * ms / 5);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

// a Qwen4-35B-A3B read's int8 products: K, the segments' rows, the epilogue, the launches of a 16K read
std::vector<Shape> read_shapes() {
    return {
        {"GDN in-proj qkv+z", 2048, {8192, 4096}, i8::Epilogue::StoreBF16, 30},
        {"GDN ssm_out", 4096, {2048}, i8::Epilogue::StoreBF16, 30},
        {"QSA q/k/v", 2048, {8192, 512, 512}, i8::Epilogue::StoreBF16, 10},
        {"QSA indexer q/k (FP32)", 2048, {512, 128}, i8::Epilogue::Store, 10},
        {"QSA attn_output", 4096, {2048}, i8::Epilogue::StoreBF16, 10},
        {"shared gate/up", 2048, {512, 512}, i8::Epilogue::StoreBF16, 40},
        {"shared down", 512, {2048}, i8::Epilogue::StoreBF16, 40},
    };
}

void random_codes(std::vector<int8_t>& c, std::mt19937& rng) {
    for (size_t i = 0; i < c.size(); i += 4) {
        const uint32_t r = rng();
        for (size_t b = 0; b < 4 && i + b < c.size(); ++b) {
            const int8_t v = (int8_t) (r >> (8 * b));
            c[i + b] = v == -128 ? (int8_t) -127 : v;
        }
    }
}

// gemm_segmented's path, named
std::string route_name(const i8::Route& r) {
    if (r.bt == 0) return "gemv";
    if (r.sk_ctas > 0) return "stream-K";
    if (r.splits > 1) return "split";
    if (r.bt == 32) return "tiny";
    if (r.bt == 64) return "small";
    if (r.br == 128) return "mid";
    return r.persistent ? "persistent" : "tiles";
}

// What a parity case's product must run: the route's name (null: any) and, per output format, how many segments'
// tiles store 16-byte runs (-1: any).
struct Want {
    const char* route = nullptr;
    int wide_fp32 = -1, wide_bf16 = -1;
};

// One product through gemm_segmented (T tokens, K columns, segments of `rows`, the output row stride their sum plus
// `pad`, the output's first row `base` bytes into its buffer, the workspace `ws` or none), both FP32 and BF16 outputs,
// against a CPU reference of the same arithmetic (exact int32 sums, (float) sum * s_token * s_row, BF16 rounded to
// nearest even) for every output row of sampled tokens: the first token tiles, the middle, every 7th token of the last
// 128, the last token, random ones. Every segment boundary and every row tile is in each row. The route the product
// took is printed and held to `want`.
int cpu_parity(const char* name, int64_t T, int64_t K, const std::vector<int64_t>& rows, int64_t pad, int64_t base,
               void* ws, size_t ws_bytes, const Want& want, std::mt19937& rng, int64_t slice = 0) {
    std::vector<int64_t> toks;
    for (const int64_t t : {(int64_t) 0, (int64_t) 1, (int64_t) 31, (int64_t) 32, (int64_t) 127, (int64_t) 128, T / 2, T / 2 + 1})
        if (t < T) toks.push_back(t);
    for (int64_t t = std::max<int64_t>(0, T - 128); t < T; t += 7) toks.push_back(t);
    toks.push_back(T - 1);
    for (int i = 0; i < 16; ++i) toks.push_back((int64_t) (rng() % (uint32_t) T));
    std::vector<int8_t> a((size_t) (T * K));
    random_codes(a, rng);
    std::vector<float> as((size_t) T);
    for (auto& v : as) v = std::ldexp(1.0f + (float) (rng() % 1024) / 1024.0f, -8 - (int) (rng() % 4));
    Pool pool;
    void* act = pool.get(i8::plane_bytes(T, K));
    CK(cudaMemcpy(act, a.data(), a.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(i8::plane_scales(act, T, K), as.data(), as.size() * 4, cudaMemcpyHostToDevice));
    int64_t ld = pad;
    for (int64_t r : rows) ld += r;
    std::vector<std::vector<int8_t>> wc;
    std::vector<std::vector<float>> wsc;
    std::vector<void*> wp;
    for (int64_t r : rows) {
        wc.emplace_back((size_t) (r * K));
        random_codes(wc.back(), rng);
        wsc.emplace_back((size_t) r);
        for (auto& v : wsc.back()) v = std::ldexp(1.0f + (float) (rng() % 1024) / 1024.0f, -9 - (int) (rng() % 4));
        void* x = pool.get(i8::plane_bytes(r, K));
        CK(cudaMemcpy(x, wc.back().data(), wc.back().size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(i8::plane_scales(x, r, K), wsc.back().data(), (size_t) r * 4, cudaMemcpyHostToDevice));
        wp.push_back(x);
    }
    // the reference values of the sampled tokens, [token][ld]
    std::vector<float> ref(toks.size() * (size_t) ld);
    for (size_t ti = 0; ti < toks.size(); ++ti) {
        const int8_t* at = a.data() + toks[ti] * K;
        int64_t col = 0;
        for (size_t si = 0; si < rows.size(); ++si)
            for (int64_t r = 0; r < rows[si]; ++r, ++col) {
                const int8_t* wr = wc[si].data() + r * K;
                int32_t sum = 0;
                for (int64_t k = 0; k < K; ++k) sum += (int32_t) at[k] * (int32_t) wr[k];
                float v = (float) sum;
                v = v * as[(size_t) toks[ti]];
                v = v * wsc[si][(size_t) r];
                ref[ti * (size_t) ld + (size_t) col] = v;
            }
    }
    int bad = 0;
    for (const i8::Epilogue epi : {i8::Epilogue::Store, i8::Epilogue::StoreBF16}) {
        const bool bf = epi == i8::Epilogue::StoreBF16;
        const size_t esz = bf ? 2 : 4;
        char* out = static_cast<char*>(pool.get((size_t) T * (size_t) ld * esz + (size_t) base)) + base;
        CK(cudaMemset(out - base, 0xff, (size_t) T * (size_t) ld * esz + (size_t) base));
        std::vector<i8::Segment> sg;
        int64_t off = 0;
        for (size_t si = 0; si < rows.size(); ++si) {
            sg.push_back({wp[si], rows[si], out + off * (int64_t) esz, ld});
            off += rows[si];
        }
        const i8::Route rt = i8::route(sg.data(), (int) sg.size(), K, T, epi, ws ? ws_bytes : 0);
        const int want_wide = bf ? want.wide_bf16 : want.wide_fp32;
#if BASALT_CUDA_CC >= 90
        const bool route_ok = (want.route == nullptr || route_name(rt) == want.route) && (want_wide < 0 || rt.wide == want_wide);
#else
        const bool route_ok = true;
        (void) want_wide;
#endif
        i8::gemm_segmented(sg.data(), (int) sg.size(), K, act, T, epi, nullptr, ws, ws_bytes);
        int64_t differ = 0;
        if (slice > 0) {
            // Compare every byte to the single product, then check the sliced output against the CPU below.
            std::vector<uint8_t> full((size_t) T * ld * esz), sliced(full.size());
            CK(cudaMemcpy(full.data(), out, full.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemset(out, 0xff, full.size()));
            for (int64_t t = 0; t < T; t += slice) {
                auto part = sg;
                for (auto& s : part) s.dst = static_cast<char*>(s.dst) + t * ld * esz;
                i8::gemm_segmented(part.data(), (int) part.size(), K, static_cast<int8_t*>(act) + t * K,
                                   std::min(slice, T - t), epi, nullptr, ws, ws_bytes, i8::plane_scales(act, T, K) + t);
            }
            CK(cudaMemcpy(sliced.data(), out, sliced.size(), cudaMemcpyDeviceToHost));
            differ += full != sliced;
        }
        CK(cudaDeviceSynchronize());
        std::vector<uint8_t> row((size_t) ld * esz);
        for (size_t ti = 0; ti < toks.size(); ++ti) {
            CK(cudaMemcpy(row.data(), out + toks[ti] * ld * (int64_t) esz, row.size(), cudaMemcpyDeviceToHost));
            for (int64_t c = 0; c < ld; ++c) {
                if (c >= ld - pad) {   // the stride's padding stays as it was
                    for (size_t b = 0; b < esz; ++b) differ += row[(size_t) c * esz + b] != 0xff;
                    continue;
                }
                const float v = ref[ti * (size_t) ld + (size_t) c];
                if (bf) {
                    uint16_t got;
                    std::memcpy(&got, row.data() + c * 2, 2);
                    differ += got != bf16_rne(v);
                } else {
                    float got;
                    std::memcpy(&got, row.data() + c * 4, 4);
                    differ += std::memcmp(&got, &v, 4) != 0;
                }
            }
        }
        const bool ok = differ == 0 && route_ok;
        bad += !ok;
        std::string segs;
        for (int64_t r : rows) segs += (segs.empty() ? "" : "+") + std::to_string(r);
        std::printf("%s   %s: T %lld, K %lld, rows %s, stride %lld, base +%lld B, %s, %s: %s %dx%d, %d splits, %d stream-K CTAs, "
                    "%d of %zu segments 16-byte stores%s; %zu tokens x %lld rows vs CPU, %lld differ\n",
                    ok ? "ok" : "FAIL", name, (long long) T, (long long) K, segs.c_str(), (long long) ld, (long long) base,
                    ws ? "workspace" : "no workspace", bf ? "BF16" : "FP32", route_name(rt).c_str(), rt.bt, rt.br, rt.splits,
                    rt.sk_ctas, rt.wide, rows.size(), route_ok ? "" : " (NOT THE ROUTE THE CASE NEEDS)", toks.size(),
                    (long long) ld, (long long) differ);
    }
    return bad;
}

// The first T in [lo, hi) (step `step`) whose product (K columns, one segment of `rows`, workspace or none) takes
// `name`'s route on this card, or 0.
int64_t find_route(const char* name, int64_t lo, int64_t hi, int64_t step, int64_t K, int64_t rows, size_t ws_bytes) {
    alignas(16) static char dummy[16];
    const i8::Segment s{dummy, rows, dummy, rows};
    for (int64_t t = lo; t < hi; t += step)
        if (route_name(i8::route(&s, 1, K, t, i8::Epilogue::Store, ws_bytes)) == name) return t;
    return 0;
}

// A Qwen4-35B-A3B read's shapes at 16739 tokens, then the tile paths around the epilogue's scale copy, each held to its
// route: persistent CTAs of many tiles with one or two stages a tile (the copy at stage 0 behind a barrier) and with
// three or four (the copy at the third stage), partial token and row tiles, the few-token tiles, 128 x 128 tiles, the
// workspace's K split and stream-K (their token counts found for this card), and outputs the 16-byte stores do not fit
// (a row stride or a first row off 16 bytes), which keep the pair stores, and which a K split's finishing pass stores.
int cpu_parity_all() {
    std::mt19937 rng(23);
    int bad = 0;
    // Full tiles, uneven cuts and a final GEMV, all reading scales from the full plane.
    bad += cpu_parity("sliced output", 8192, 2048, {2048}, 0, 0, nullptr, 0, {}, rng, 2048);
    bad += cpu_parity("sliced tail", 6148, 2048, {2048}, 0, 0, nullptr, 0, {}, rng, 1535);
    // the output projections the TP prompt path slices (GDN ssm_out, QSA attn_output), at the chunk's slice widths
    bad += cpu_parity("sliced output projection", 8192, 4096, {2048}, 0, 0, nullptr, 0, {}, rng, 2048);
    bad += cpu_parity("sliced output projection, 6144", 6144, 4096, {2048}, 0, 0, nullptr, 0, {}, rng, 1536);
    for (const Shape& sh : read_shapes()) bad += cpu_parity(sh.name, kT, sh.K, sh.rows, 0, 0, nullptr, 0, {}, rng);
    void* ws = nullptr;
    const size_t ws_bytes = 64ull << 20;
    CK(cudaMalloc(&ws, ws_bytes));
    struct Case {
        const char* name;
        int64_t T, K;
        std::vector<int64_t> rows;
        bool ws;
        Want want;
        int64_t pad = 0, base = 0;
    };
    // T 40000 leaves the last token tile half full; a 128-row segment fills half a 128 x 256 tile's rows
    std::vector<Case> cases = {
        {"many tiles a CTA, one stage", 40000, 128, {256}, false, {"persistent"}},
        {"many tiles a CTA, two stages", 40000, 256, {512, 128}, false, {"persistent"}},
        {"many tiles a CTA, three stages", 40000, 384, {512, 128}, false, {"persistent"}},
        {"many tiles a CTA, four stages", 40000, 512, {512, 128}, false, {"persistent"}},
        {"few-token tiles, short K", 24, 256, {2048, 128}, false, {"tiny"}},
        {"few-token tiles, long K", 24, 2048, {2048, 128}, false, {"tiny"}},
        {"few-token tiles, workspace", 24, 2048, {2048, 128}, true, {}},
        {"small tiles, short K", 100, 384, {2048, 128}, false, {"small"}},
        {"small tiles, long K", 100, 4096, {2048}, false, {"small"}},
        {"small tiles, workspace", 100, 4096, {2048}, true, {}},
        {"a row stride of 8-byte runs", 1000, 512, {256, 128}, false, {nullptr, 0, 0}, 2},
        {"a row stride of 16-byte FP32 runs", 1000, 512, {256, 128}, false, {nullptr, 2, 0}, 4},
        {"a first row 8 bytes off 16", 1000, 512, {256, 128}, false, {nullptr, 0, 0}, 0, 8},
        {"a first row 8 bytes off 16, many tiles", 40000, 512, {512, 128}, false, {"persistent", 0, 0}, 0, 8},
        {"a row stride of 8-byte runs, K split", 1000, 512, {256, 128}, true, {"split"}, 2},
        {"a row stride of 16-byte FP32 runs, K split", 1000, 512, {256, 128}, true, {"split"}, 4},
        {"a first row 8 bytes off 16, K split", 1000, 512, {256, 128}, true, {"split"}, 0, 8},
    };
#if BASALT_CUDA_CC >= 90
    const struct {
        const char* route;
        int64_t K, rows;
        bool ws;
        int64_t lo, hi, step;
    } found[] = {{"mid", 4096, 2048, false, 129, 4096, 1}, {"split", 4096, 2048, true, 129, 4096, 1},
                 {"stream-K", 2048, 2048, true, 129, 40000, 1}};
    for (const auto& f : found) {
        const int64_t t = find_route(f.route, f.lo, f.hi, f.step, f.K, f.rows, f.ws ? ws_bytes : 0);
        if (t == 0) {
            std::printf("FAIL   no token count in [%lld, %lld) takes the %s route at K %lld, rows %lld\n", (long long) f.lo,
                        (long long) f.hi, f.route, (long long) f.K, (long long) f.rows);
            ++bad;
            continue;
        }
        cases.push_back({f.route, t, f.K, {f.rows}, f.ws, {f.route}});
    }
#endif
    for (const Case& c : cases)
        bad += cpu_parity(c.name, c.T, c.K, c.rows, c.pad, c.base, c.ws ? ws : nullptr, c.ws ? ws_bytes : 0, c.want, rng);
    CK(cudaFree(ws));
    return bad;
}

// A token's output bits do not depend on the call's token count or on the token's place in it: windows of one plane, on
// both sides of the token counts where the tile changes, against the same tokens of the whole plane's product. That
// product's bits are held to a frozen hash (every kernel's: exact int32 sums, then two FP32 products), and its error to
// a double-precision reference is reported.
int window_parity() {
    std::mt19937 rng(29);
    constexpr int64_t K = 2048, R = 2048;
    Pool pool;
    void* act = pool.get(i8::plane_bytes(kT, K));
    void* w = pool.get(i8::plane_bytes(R, K));
    fill_plane(act, kT, K, rng);
    fill_plane(w, R, K, rng);
    float* all = static_cast<float*>(pool.get((size_t) (kT * R) * 4));
    float* part = static_cast<float*>(pool.get((size_t) (kT * R) * 4));
    char* sub = static_cast<char*>(pool.get(i8::plane_bytes(kT, K)));
    i8::Segment sg{w, R, all, R};
    i8::gemm_segmented(&sg, 1, K, act, kT, i8::Epilogue::Store, nullptr);
    std::vector<float> want((size_t) (kT * R)), got;
    CK(cudaMemcpy(want.data(), all, want.size() * 4, cudaMemcpyDeviceToHost));
    sg.dst = part;
    int bad = 0;
    uint64_t hash = 14695981039346656037ull;
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(want.data());
    for (size_t i = 0; i < want.size() * 4; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    constexpr uint64_t kFrozen = 0xceb1029e5646b6c3ull;
    bad += hash != kFrozen;
    std::printf("%s   the %lld-token product's hash %016llx\n", hash == kFrozen ? "ok" : "FAIL", (long long) kT,
                (unsigned long long) hash);
    std::vector<int8_t> a((size_t) (kT * K)), b((size_t) (R * K));
    std::vector<float> as((size_t) kT), bs((size_t) R);
    CK(cudaMemcpy(a.data(), act, a.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), w, b.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(as.data(), i8::plane_scales(act, kT, K), as.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bs.data(), i8::plane_scales(w, R, K), bs.size() * 4, cudaMemcpyDeviceToHost));
    double max_abs = 0, max_rel = 0;
    for (int64_t t = 0; t < kT; t += 257)
        for (int64_t r = 0; r < R; ++r) {
            int64_t sum = 0;
            for (int64_t k = 0; k < K; ++k) sum += (int64_t) a[(size_t) (t * K + k)] * b[(size_t) (r * K + k)];
            const double ref = (double) sum * (double) as[(size_t) t] * (double) bs[(size_t) r];
            const double err = std::fabs((double) want[(size_t) (t * R + r)] - ref);
            if (!(err <= max_abs)) max_abs = err;
            if (ref != 0 && !(err / std::fabs(ref) <= max_rel)) max_rel = err / std::fabs(ref);
        }
    const bool close = max_rel <= 0x1p-22;   // two rounded FP32 products
    bad += !close;
    std::printf("%s   against double precision, every 257th token: max abs %.3g, max rel %.3g\n", close ? "ok" : "FAIL",
                max_abs, max_rel);
    int differ = 0;
    for (const int64_t n : {1, 64, 65, 1024, 1344, 1345, 2048, 2049, 4096, 9000})
        for (const int64_t t0 : {(int64_t) 0, (int64_t) 63, (int64_t) 1000, kT - n}) {
            CK(cudaMemcpy(sub, static_cast<char*>(act) + t0 * K, (size_t) (n * K), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(i8::plane_scales(sub, n, K), i8::plane_scales(act, kT, K) + t0, (size_t) n * 4,
                          cudaMemcpyDeviceToDevice));
            i8::gemm_segmented(&sg, 1, K, sub, n, i8::Epilogue::Store, nullptr);
            got.assign((size_t) (n * R), 0.0f);
            CK(cudaMemcpy(got.data(), part, got.size() * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(got.data(), want.data() + t0 * R, got.size() * 4) == 0) continue;
            std::printf("FAIL   tokens [%lld, %lld) alone differ from the %lld-token product\n", (long long) t0,
                        (long long) (t0 + n), (long long) kT);
            ++differ;
        }
    std::printf("%s   windows of 1 to 9000 tokens at 4 places: %s\n", differ ? "FAIL" : "ok",
                differ ? "differ" : "the whole product's bits");
    return bad + differ;
}

int per_cta(const std::vector<int64_t>& rows) {
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int64_t tiles = 0;
    for (int64_t r : rows) tiles += (r + 255) / 256;
    tiles *= (kT + 127) / 128;
    return (int) ((tiles + sms - 1) / sms);
}

int run_bench() {
    std::mt19937 rng(11);
    const char* rs = std::getenv("BASALT_I8_RASTER");
    std::printf("bench: T %lld, BASALT_I8_RASTER %s\n", (long long) kT, rs && *rs ? rs : "unset");
    Pool pool;
    const int64_t kMaxK = 4096, kMaxRows = 12288;
    void* act = pool.get(i8::plane_bytes(kT, kMaxK));
    fill_plane(act, kT, kMaxK, rng);
    {   // an arm of K columns reads the plane's token scales where a plane of K columns keeps them
        std::vector<float> sc((size_t) kT, 0.01f);
        for (const int64_t K : {512, 1024, 2048})
            CK(cudaMemcpy(i8::plane_scales(act, kT, K), sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
    }
    void* out = pool.get((size_t) kT * kMaxRows * 4);
    // weights: one plane per segment slot, the largest any arm takes
    void* w[3];
    for (auto& x : w) {
        x = pool.get(i8::plane_bytes(kMaxRows, kMaxK));
        fill_plane(x, kMaxRows, kMaxK, rng);
    }
    // an arm of K columns reads a prefix of a plane's codes as its [rows][K] matrix, with the plane's scales
    auto segs = [&](const std::vector<int64_t>& rows, i8::Epilogue epi) {
        std::vector<i8::Segment> sg;
        int64_t ld = 0, off = 0;
        for (int64_t r : rows) ld += r;
        const size_t esz = epi == i8::Epilogue::StoreBF16 ? 2 : 4;
        for (size_t i = 0; i < rows.size(); ++i) {
            i8::Segment s{w[i], rows[i], static_cast<char*>(out) + off * esz, ld, i8::plane_scales(w[i], kMaxRows, kMaxK)};
            sg.push_back(s);
            off += rows[i];
        }
        return sg;
    };
    const std::vector<Shape> shapes = read_shapes();
    std::printf("bench: the read's shapes, us a call\n| shape | K | tiles/CTA | us |\n");
    double read_ms = 0;
    for (const Shape& sh : shapes) {
        const double us = time_us(segs(sh.rows, sh.epi), sh.K, act, sh.epi);
        read_ms += sh.calls * us / 1e3;
        std::printf("| %s | %lld | %d | %.1f |\n", sh.name, (long long) sh.K, per_cta(sh.rows), us);
    }
    std::printf("bench: a 16K read's int8 products, %.2f ms\n", read_ms);
    // the K sweep: us a tile = s x stages + e, per epilogue
    const std::vector<int64_t> rows{kMaxRows};
    const int pc = per_cta(rows);
    std::printf("bench: K sweep, rows %lld (%d tiles a CTA): us a tile = s x (K/128) + e\n", (long long) kMaxRows, pc);
    std::printf("| epilogue | K 512 | K 1024 | K 2048 | K 4096 | s us/stage | e us/tile |\n");
    for (const i8::Epilogue epi : {i8::Epilogue::StoreBF16, i8::Epilogue::Store}) {
        const auto sg = segs(rows, epi);
        double sx = 0, sy = 0, sxx = 0, sxy = 0;
        std::printf("| %s |", epi == i8::Epilogue::Store ? "FP32" : "BF16");
        for (const int64_t K : {512, 1024, 2048, 4096}) {
            const double y = time_us(sg, K, act, epi) / pc, x = (double) (K / 128);
            sx += x; sy += y; sxx += x * x; sxy += x * y;
            std::printf(" %.2f |", y);
        }
        const double s = (4 * sxy - sx * sy) / (4 * sxx - sx * sx), e = (sy - s * sx) / 4;
        std::printf(" %.3f | %.2f |\n", s, e);
    }
    std::printf("bench done\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int stress = 100;
    bool bench = false, stress_given = false, bad_args = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stress") == 0 && i + 1 < argc && !stress_given) {
            stress = stress_count(argv[++i]);
            stress_given = true;
            bad_args |= stress < 0;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else {
            bad_args = true;
        }
    }
    if (bad_args || (stress == 0 && !bench)) {
        std::printf("usage: %s [--stress N] [--bench]  (N a whole count of at least 1; 0 with --bench)\n", argv[0]);
        return 2;
    }
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device\n"); return 77; }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    // one wide weight (split K where the tiles leave SMs idle) and a two-segment product
    // (a short K: the persistent tiles)
    for (const auto& [rows, K] : {std::pair<int64_t, int64_t>{256, 4096}, {2048, 4096}, {2048, 512}}) {
        const int64_t rows2 = 128;
        std::vector<float> wh((size_t) (rows + rows2) * K);
        for (auto& v : wh) v = nd(rng);
        void *w = nullptr, *w2 = nullptr, *act = nullptr, *ws = nullptr;
        float *xf = nullptr, *wf = nullptr;
        CK(cudaMalloc(&w, i8::plane_bytes(rows, K)));
        CK(cudaMalloc(&w2, i8::plane_bytes(rows2, K)));
        CK(cudaMalloc(&wf, wh.size() * 4));
        CK(cudaMemcpy(wf, wh.data(), wh.size() * 4, cudaMemcpyHostToDevice));
        i8::quantize(wf, i8::In::F32, rows, K, K, w, nullptr);
        i8::quantize(wf + rows * K, i8::In::F32, rows2, K, K, w2, nullptr);
        const size_t ws_bytes = 64ull << 20;
        CK(cudaMalloc(&ws, ws_bytes));
        for (const int64_t T : {1, 5, 8, 24, 100, 300, 1000, 4700, 5000}) {
            std::vector<float> xh((size_t) T * K);
            for (auto& v : xh) v = nd(rng);
            CK(cudaMalloc(&xf, xh.size() * 4));
            CK(cudaMalloc(&act, i8::plane_bytes(T, K)));
            CK(cudaMemcpy(xf, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice));
            i8::quantize(xf, i8::In::F32, T, K, K, act, nullptr);
            const int64_t ld = rows + rows2;
            float *ys = nullptr, *ya = nullptr;
            uint16_t* yb = nullptr;
            CK(cudaMalloc(&ys, (size_t) T * ld * 4));
            CK(cudaMalloc(&ya, (size_t) T * ld * 4));
            CK(cudaMalloc(&yb, (size_t) T * ld * 2));
            std::vector<float> base((size_t) T * ld);
            for (auto& v : base) v = nd(rng);
            CK(cudaMemcpy(ya, base.data(), base.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> ref;   // Store without the workspace
            for (const bool split : {false, true}) {
                const i8::Segment ss[2] = {{w, rows, ys, ld, nullptr}, {w2, rows2, ys + rows, ld, nullptr}};
                const i8::Segment sb[2] = {{w, rows, yb, ld, nullptr}, {w2, rows2, yb + rows, ld, nullptr}};
                const i8::Segment sa[2] = {{w, rows, ya, ld, nullptr}, {w2, rows2, ya + rows, ld, nullptr}};
                for (const int nseg : {1, 2}) {
                    CK(cudaMemcpy(ya, base.data(), base.size() * 4, cudaMemcpyHostToDevice));
                    CK(cudaMemset(ys, 0, (size_t) T * ld * 4));
                    CK(cudaMemset(yb, 0, (size_t) T * ld * 2));
                    void* wsp = split ? ws : nullptr;
                    const size_t wsb = split ? ws_bytes : 0;
                    i8::gemm_segmented(ss, nseg, K, act, T, i8::Epilogue::Store, nullptr, wsp, wsb);
                    i8::gemm_segmented(sb, nseg, K, act, T, i8::Epilogue::StoreBF16, nullptr, wsp, wsb);
                    i8::gemm_segmented(sa, nseg, K, act, T, i8::Epilogue::Add, nullptr, wsp, wsb);
                    CK(cudaDeviceSynchronize());
                    std::vector<float> hs((size_t) T * ld), ha((size_t) T * ld);
                    std::vector<uint16_t> hb((size_t) T * ld);
                    CK(cudaMemcpy(hs.data(), ys, hs.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(ha.data(), ya, ha.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(hb.data(), yb, hb.size() * 2, cudaMemcpyDeviceToHost));
                    const int64_t cols = nseg == 2 ? ld : rows;
                    if (!split && nseg == 1) ref = hs;
                    int64_t diff_b = 0, diff_a = 0, zero = 0, diff_w = 0;
                    for (int64_t t = 0; t < T; ++t)
                        for (int64_t r = 0; r < cols; ++r) {
                            const size_t i = (size_t) (t * ld + r);
                            diff_b += hb[i] != bf16_rne(hs[i]);
                            diff_a += ha[i] != base[i] + hs[i];
                            zero += hs[i] == 0.0f;
                            if (r < rows) diff_w += hs[i] != ref[i];
                        }
                    const bool ok = diff_b == 0 && diff_a == 0 && diff_w == 0 && zero < T * cols / 100;
                    if (!ok) ++bad;
                    std::printf("%s   rows %lld+%d K %lld T %lld %s %d segment(s): BF16 %lld differ, Add %lld differ, %lld differ from the tiles alone\n", ok ? "ok" : "FAIL",
                                (long long) rows, nseg == 2 ? (int) rows2 : 0, (long long) K, (long long) T, split ? "split-K allowed" : "no split",
                                nseg, (long long) diff_b, (long long) diff_a, (long long) diff_w);
                }
            }
            CK(cudaFree(ys)); CK(cudaFree(ya)); CK(cudaFree(yb)); CK(cudaFree(xf)); CK(cudaFree(act));
        }
        CK(cudaFree(w)); CK(cudaFree(w2)); CK(cudaFree(wf)); CK(cudaFree(ws));
    }
    bad += cpu_parity_all();
    bad += window_parity();
    if (stress == 0) std::printf("skip: the copy-traffic repeat (--stress 0)\n");
    if (stress > 0) {
        cudaStream_t s1 = nullptr, s2 = nullptr;
        CK(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
        const size_t nb = (size_t) 64 << 20;
        void *host = nullptr, *d1 = nullptr, *d2 = nullptr;
        CK(cudaHostAlloc(&host, nb, cudaHostAllocDefault));
        CK(cudaMalloc(&d1, nb));
        CK(cudaMalloc(&d2, nb));
        std::memset(host, 0x5a, nb);
        const int64_t rows = 2048, K = 8192, TMAX = 8192;
        std::vector<float> h((size_t) TMAX * K);
        for (size_t i = 0; i < (size_t) rows * K; ++i) h[i] = nd(rng);
        void *w = nullptr, *act = nullptr;
        float *f = nullptr, *y = nullptr;
        CK(cudaMalloc(&f, h.size() * 4));
        CK(cudaMalloc(&w, i8::plane_bytes(rows, K)));
        CK(cudaMalloc(&act, i8::plane_bytes(TMAX, K)));
        CK(cudaMalloc(&y, (size_t) TMAX * rows * 4));
        CK(cudaMemcpy(f, h.data(), (size_t) rows * K * 4, cudaMemcpyHostToDevice));
        i8::quantize(f, i8::In::F32, rows, K, K, w, nullptr);
        for (auto& v : h) v = nd(rng);
        CK(cudaMemcpy(f, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        // no workspace: Tiny (up to 32 tokens), Small (under 128), then the tile the planner's waves pick (Mid, Big)
        const int64_t lens[] = {24, 100, 600, TMAX};
        for (const int64_t T : lens) {
            i8::quantize(f, i8::In::F32, T, K, K, act, nullptr);
            CK(cudaDeviceSynchronize());
            const i8::Segment seg{w, rows, y, rows, nullptr};
            const size_t cnt = (size_t) T * rows;
            std::vector<float> quiet(cnt), out(cnt);
            i8::gemm_segmented(&seg, 1, K, act, T, i8::Epilogue::Store, s1);
            CK(cudaStreamSynchronize(s1));
            CK(cudaMemcpy(quiet.data(), y, cnt * 4, cudaMemcpyDeviceToHost));
            int differ = 0;
            size_t first = cnt;
            for (int i = 0; i < stress; ++i) {
                for (int c = 0; c < 4; ++c) {
                    CK(cudaMemcpyAsync(d1, host, nb, cudaMemcpyHostToDevice, s2));
                    CK(cudaMemcpyAsync(d2, d1, nb, cudaMemcpyDeviceToDevice, s2));
                }
                CK(cudaMemsetAsync(y, 0xff, cnt * 4, s1));
                i8::gemm_segmented(&seg, 1, K, act, T, i8::Epilogue::Store, s1);
                CK(cudaStreamSynchronize(s1));
                CK(cudaMemcpy(out.data(), y, cnt * 4, cudaMemcpyDeviceToHost));
                CK(cudaStreamSynchronize(s2));
                if (std::memcmp(out.data(), quiet.data(), cnt * 4) == 0) continue;
                ++differ;
                for (size_t j = 0; j < cnt && first == cnt; ++j)
                    if (std::memcmp(&out[j], &quiet[j], 4) != 0) first = j;
            }
            if (differ) {
                ++bad;
                std::printf("FAIL rows %lld K %lld T %lld: %d of %d calls beside copy traffic differ from the quiet "
                            "call, first at token %zu row %zu\n", (long long) rows, (long long) K, (long long) T,
                            differ, stress, first / (size_t) rows, first % (size_t) rows);
            } else {
                std::printf("ok   rows %lld K %lld T %lld: %d calls beside copy traffic, every one the quiet call's "
                            "bits\n", (long long) rows, (long long) K, (long long) T, stress);
            }
        }
        CK(cudaFree(f)); CK(cudaFree(w)); CK(cudaFree(act)); CK(cudaFree(y));
        CK(cudaFree(d1)); CK(cudaFree(d2)); CK(cudaFreeHost(host));
        CK(cudaStreamDestroy(s1)); CK(cudaStreamDestroy(s2));
    }
    if (bench) run_bench();
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
