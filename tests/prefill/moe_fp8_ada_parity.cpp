// moe_fp8_ada_parity: the flat NVFP4 batch on the FP8 tensor cores (run_batch with dm16) against a double-precision
// product and beside the FP16 groups (run_group): relative rms over a layer whose experts take uneven shares of the rows, some
// of them with one block scale far above the rest or all scales small, a row's bits alone and in the layer, and both paths' times.
// A token in sixteen has one value 300 or 1,000 times the size of the others, which leaves the others few codes: those
// rows have their own bound. Exit 77 without a CUDA device and on a build with FP4 tensor cores (sm_120).
#include "basalt/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace fp4 = basalt::prefill::fp4;
namespace {
constexpr int N = 2048, FF = 512, E = 256, K = 8;
constexpr size_t GU = (size_t) N / 64 * 36, DR = (size_t) FF / 64 * 36, DOWN = 2 * FF * GU, TAIL = DOWN + N * DR, BLOB = TAIL + 16;
void ck(cudaError_t e, const char* w) { if (e != cudaSuccess) { std::printf("%s: %s\n", w, cudaGetErrorString(e)); std::exit(1); } }
template <typename T> T* dev(size_t n) { void* p = nullptr; ck(cudaMalloc(&p, n * sizeof(T)), "alloc"); return (T*) p; }
double ue4m3(int c) { c &= 127; return c == 127 ? 0.0 : c < 8 ? c / 512.0 : std::ldexp(1.0 + (c & 7) / 8.0, (c >> 3) - 7); }
const double kMag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
double weight(const uint8_t* row, int k) {   // value k of a row of NVFP4 blocks
    const uint8_t* b = row + k / 64 * 36;
    const int s = k % 64 / 16, i = k % 16, by = b[4 + s * 8 + i % 8], n = i < 8 ? by & 15 : by >> 4;
    return ((n & 8) ? -1 : 1) * kMag[n & 7] * ue4m3(b[s]);
}
float bf(uint16_t v) { const uint32_t u = (uint32_t) v << 16; float f; std::memcpy(&f, &u, 4); return f; }
// v rounded toward zero to an FP16 value; its bits
float to_half(float v, uint16_t& bits) {
    v = std::min(60000.0f, std::max(-60000.0f, v));
    if (std::fabs(v) < 0x1p-14f) v = 0.0f;
    uint32_t u;
    std::memcpy(&u, &v, 4);
    u &= 0xffffe000u;
    std::memcpy(&v, &u, 4);
    bits = (uint16_t) ((u >> 16 & 0x8000u) | (v == 0.0f ? 0u : ((u & 0x7fffffffu) >> 13) - (112u << 10)));
    return v;
}
}  // namespace

int main(int argc, char** argv) {
#if BASALT_CUDA_CC < 89 || BASALT_CUDA_CC >= 90
    (void) argc, (void) argv;
    std::printf("skip: the Ada FP8 flat batch runs only on sm_89\n");
    return 77;
#endif
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    if (!fp4::tma_fits(N, FF) || !fp4::batch_supported(N, FF)) { std::printf("FAIL: the flat batch does not take these widths\n"); return 1; }
    const int T = argc > 1 ? std::atoi(argv[1]) : 7424, reps = argc > 2 ? std::atoi(argv[2]) : 20;
    std::mt19937 rng(7);
    std::vector<uint8_t> blobs(BLOB * E);
    std::normal_distribution<float> nd01(0.0f, 1.0f);
    std::normal_distribution<float> scd(108.0f, 7.0f);   // the pack's scale codes
    for (int e = 0; e < E; ++e) {
        uint8_t* b = blobs.data() + e * BLOB;
        for (size_t i = 0; i < TAIL; i += 36) {
            for (int s = 0; s < 4; ++s) b[i + s] = (uint8_t) std::min(126.0f, std::max(66.0f, scd(rng)));
            for (int w = 0; w < 8; ++w) { const uint32_t r = rng(); std::memcpy(b + i + 4 + 4 * w, &r, 4); }
        }
        if (e % 10 == 5)   // one large block beside scales of a hundredth of it and less
            for (size_t i = 36; i < TAIL; i += 36)
                for (int s = 0; s < 4; ++s) b[i + s] = (uint8_t) (62 + rng() % 16);
        if (e % 20 == 10)   // only halves, under scales whose half is an E4M3 subnormal
            for (size_t i = 0; i < TAIL; i += 36) {
                for (int s = 0; s < 4; ++s) b[i + s] = (uint8_t) (72 + rng() % 8);
                for (int w = 4; w < 36; ++w) b[i + w] &= 0x99;
            }
        const float t[4] = {2e-5f, 2e-5f, 2e-4f, 0.0f};
        std::memcpy(b + TAIL, t, 16);
    }
    // rows by expert: uneven shares
    std::vector<double> pop(E);
    for (auto& p : pop) p = std::exp(0.9 * nd01(rng));
    std::discrete_distribution<int> pick(pop.begin(), pop.end());
    std::vector<std::vector<int>> rows(E);
    for (int t = 0; t < T; ++t) {
        int got[K];
        for (int k = 0; k < K; ++k) {
            for (;;) { got[k] = pick(rng); bool dup = false; for (int i = 0; i < k; ++i) dup |= got[i] == got[k]; if (!dup) break; }
            rows[(size_t) got[k]].push_back(t);
        }
    }
    std::vector<int32_t> bounds(E + 1), ids;
    for (int e = 0; e < E; ++e) { bounds[(size_t) e] = (int32_t) ids.size(); ids.insert(ids.end(), rows[(size_t) e].begin(), rows[(size_t) e].end()); }
    bounds[E] = (int32_t) ids.size();
    { int w = 0; for (int e = 0; e < E; ++e) w += (int) (rows[(size_t) e].size() + 255) / 256; std::printf("%d blocks of 256 rows, %.0f%% full\n", w, 100.0 * T * K / (w * 256.0)); }
    std::vector<float> x((size_t) T * N);
    std::vector<uint16_t> xh((size_t) T * N);
    for (int t = 0; t < T; ++t) { const float m = std::exp2(3.0f * nd01(rng)); for (int i = 0; i < N; ++i) x[(size_t) t * N + i] = to_half(nd01(rng) * m * ((i % 97) == 0 ? 12.0f : 1.0f), xh[(size_t) t * N + i]); }
    auto lone = [](int t) { return t % 16 != 7 ? 0.0f : t % 32 == 7 ? 300.0f : 1000.0f; };   // a token's one large value
    for (int t = 0; t < T; ++t) {
        if (lone(t) == 0.0f) continue;
        const float m = std::exp2(nd01(rng));
        for (int i = 0; i < N; ++i) x[(size_t) t * N + i] = to_half(i == 40 * (t % 50) + 3 ? lone(t) * m : nd01(rng) * m, xh[(size_t) t * N + i]);
    }
    const int64_t R = (int64_t) T * K;
    uint8_t* d_blob = dev<uint8_t>(blobs.size());
    float* d_x = dev<float>(x.size());
    int32_t *d_b = dev<int32_t>(E + 1), *d_ids = dev<int32_t>((size_t) R), *d_t = dev<int32_t>(E + 1), *d_k = dev<int32_t>(E + 1), *d_g = dev<int32_t>(E + 1);
    void* d_m = dev<uint8_t>(fp4::map_bytes(R, E));
    ck(cudaMemcpy(d_blob, blobs.data(), blobs.size(), cudaMemcpyHostToDevice), "copy");
    ck(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "copy");
    uint16_t* d_xh = dev<uint16_t>(xh.size());
    ck(cudaMemcpy(d_xh, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "copy");
    void *a4x = dev<uint8_t>(fp4::token_bytes(T, N)), *a4h = dev<uint8_t>(fp4::a4_bytes(R, FF, E));   // FP16 rows, twice batch_h_bytes
    float *gsx = dev<float>((size_t) T), *gsh = dev<float>(fp4::scale_count(R, E)), *dm = dev<float>((size_t) R * N);
    uint16_t *h = dev<uint16_t>((size_t) R * FF), *dm16 = dev<uint16_t>((size_t) R * N);
    int32_t* d_rel = dev<int32_t>(2 * (fp4::kMaxExperts + 1));
    int64_t live = 0;   // the rows of the layer in place
    auto place = [&](const std::vector<int32_t>& bd, const std::vector<int32_t>& tk) {
        live = (int64_t) tk.size();
        ck(cudaMemcpy(d_b, bd.data(), (E + 1) * 4, cudaMemcpyHostToDevice), "copy");
        ck(cudaMemcpy(d_ids, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "copy");
        fp4::plan_blocks(d_b, E, d_t, d_k, nullptr, d_g, d_m);
    };
    place(bounds, ids);
    auto run_fp16 = [&] {   // the layer in place is the first one: `bounds` are its host bounds
        for (int e0 = 0; e0 < E; e0 += fp4::kMaxExperts) {
            fp4::Group g;
            g.n = std::min(fp4::kMaxExperts, E - e0);
            for (int j = 0; j < g.n; ++j) g.blob[j] = d_blob + (size_t) (e0 + j) * BLOB;
            g.bounds_host = bounds.data() + e0; g.bounds_dev = d_b + e0; g.ids = d_ids; g.a4x = a4x; g.gsx = gsx; g.tokens = T;
            g.down_off = DOWN; g.tail_off = TAIL; g.h = reinterpret_cast<float*>(h); g.dm = dm; g.a4h = a4h; g.gsh = gsh; g.rel = d_rel; g.toh = d_rel + fp4::kMaxExperts + 1; g.n_embd = N; g.ff = FF;
            fp4::run_group(g, R, nullptr);
        }
    };
    auto run_fp8 = [&] {
        for (int e0 = 0; e0 < E; e0 += fp4::kMaxBatch) {
            fp4::Batch b;
            b.n = std::min(fp4::kMaxBatch, E - e0);
            for (int j = 0; j < b.n; ++j) b.blob[j] = d_blob + (size_t) (e0 + j) * BLOB;
            b.bounds = d_b + e0; b.tile_off = d_t + e0; b.blk_off = d_k + e0; b.blk_gate = d_g + e0; b.map = d_m; b.first = e0;
            b.ids = d_ids; b.a4x = a4x; b.gsx = gsx; b.tokens = T; b.total_rows = live;
            b.down_off = DOWN; b.tail_off = TAIL; b.h_bf16 = h; b.a4h = a4h; b.gsh = gsh; b.dm16 = dm16; b.n_embd = N; b.ff = FF;
            fp4::run_batch(b, nullptr);
        }
    };
    auto time = [&](auto&& run) {
        ck(cudaDeviceSynchronize(), "sync");
        cudaEvent_t a, z;
        ck(cudaEventCreate(&a), "event");
        ck(cudaEventCreate(&z), "event");
        ck(cudaEventRecord(a), "event");
        for (int i = 0; i < reps; ++i) run();
        ck(cudaEventRecord(z), "event");
        ck(cudaEventSynchronize(z), "run");
        float ms = 0;
        ck(cudaEventElapsedTime(&ms, a, z), "event");
        return ms / reps;
    };
    const double fma = (double) R * 3.0 * N * FF;
    fp4::quantize_tokens(d_x, T, N, N, a4x, gsx, nullptr);
    run_fp16();
    const float t16 = time(run_fp16);
    std::vector<float> y16((size_t) R * N);
    ck(cudaMemcpy(y16.data(), dm, y16.size() * 4, cudaMemcpyDeviceToHost), "copy");
    // the token rows from FP32 and from FP16 values are the same bytes
    std::vector<uint8_t> a32((size_t) T * N), a16(a32.size());
    std::vector<float> s32((size_t) T), s16(s32.size());
    fp4::quantize_batch_tokens(nullptr, d_xh, T, N, FF, a4x, gsx, nullptr);
    ck(cudaMemcpy(a16.data(), a4x, a16.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(s16.data(), gsx, s16.size() * 4, cudaMemcpyDeviceToHost), "copy");
    fp4::quantize_batch_tokens(d_x, nullptr, T, N, FF, a4x, gsx, nullptr);
    ck(cudaMemcpy(a32.data(), a4x, a32.size(), cudaMemcpyDeviceToHost), "copy");
    ck(cudaMemcpy(s32.data(), gsx, s32.size() * 4, cudaMemcpyDeviceToHost), "copy");
    const bool same_rows = a32 == a16 && s32 == s16;
    run_fp8();
    const float t8 = time(run_fp8);
    std::vector<uint16_t> y8((size_t) R * N), other(y8.size());
    ck(cudaMemcpy(y8.data(), dm16, y8.size() * 2, cudaMemcpyDeviceToHost), "copy");
    // a third of the tokens gone and every expert's rows in reverse: a row's bits stay
    std::vector<int32_t> bounds2(E + 1), ids2, from;
    for (int e = 0; e < E; ++e) {
        bounds2[(size_t) e] = (int32_t) ids2.size();
        for (int32_t r = bounds[(size_t) e + 1] - 1; r >= bounds[(size_t) e]; --r)
            if (ids[(size_t) r] % 3 != 1) { ids2.push_back(ids[(size_t) r]); from.push_back(r); }
    }
    bounds2[E] = (int32_t) ids2.size();
    place(bounds2, ids2);
    run_fp8();
    ck(cudaMemcpy(other.data(), dm16, ids2.size() * N * 2, cudaMemcpyDeviceToHost), "copy");
    long moved = 0;
    for (size_t i = 0; i < from.size(); ++i) moved += std::memcmp(&other[i * N], &y8[(size_t) from[i] * N], N * 2) != 0;
    // double-precision reference on a sample of rows
    double e16 = 0, e8 = 0, ref2 = 0, worst = 0, worst_small = 0;
    double apart = 0, top = 0, top16 = 0, top8 = 0, top_apart = 0;   // the kernels against each other, and the largest output and errors
    int checked = 0, lone_rows = 0;
    for (int e = 0; e < E; e += 5) {
        const uint8_t* b = blobs.data() + e * BLOB;
        const float* tail = (const float*) (b + TAIL);
        const int c = bounds[(size_t) e + 1] - bounds[(size_t) e];
        // three rows, and the expert's first ones of a token with one value 300 and 1,000 times the others
        int first[2] = {-1, -1};
        for (int q = c - 1; q >= 0; --q) {
            const float l = lone(ids[(size_t) (bounds[(size_t) e] + q)]);
            if (l != 0.0f) first[l > 500.0f] = q;
        }
        for (int q : {0, c / 2, c - 1, first[0], first[1]}) {
            if (c == 0) break;
            if (q < 0) continue;
            const int64_t r = bounds[(size_t) e] + q;
            const bool large = lone(ids[(size_t) r]) != 0.0f;
            const float* xr = x.data() + (size_t) ids[(size_t) r] * N;
            std::vector<double> hh(FF);
            for (int f = 0; f < FF; ++f) {
                double g = 0, u = 0;
                for (int k = 0; k < N; ++k) { g += weight(b + f * GU, k) * xr[k]; u += weight(b + (FF + f) * GU, k) * xr[k]; }
                g *= tail[0]; u *= tail[1];
                hh[(size_t) f] = g / (1.0 + std::exp(-g)) * u * tail[2];
            }
            double n2 = 0, d2 = 0, a2 = 0;
            for (int o = 0; o < N; o += 7) {
                double y = 0;
                for (int k = 0; k < FF; ++k) y += weight(b + DOWN + o * DR, k) * hh[(size_t) k];
                const double a = y16[(size_t) r * N + o] - y, f = bf(y8[(size_t) r * N + o]) - y;
                a2 += a * a; n2 += y * y; d2 += f * f;
                if (large) continue;
                apart += (f - a) * (f - a);
                top = std::max(top, std::fabs(y)); top16 = std::max(top16, std::fabs(a));
                top8 = std::max(top8, std::fabs(f)); top_apart = std::max(top_apart, std::fabs(f - a));
            }
            ++checked;
            lone_rows += large;
            if (!large) { e16 += a2; e8 += d2; ref2 += n2; }   // the large rows would carry the sum
            double& w = e % 20 == 10 ? worst_small : worst;   // the subnormal halves keep three bits
            w = std::isfinite(d2) ? std::max(w, std::sqrt(d2 / std::max(n2, 1e-300))) : INFINITY;
        }
    }
    const double r16 = std::sqrt(e16 / ref2), r8 = std::sqrt(e8 / ref2);
    std::printf("%d rows checked, %d with one value 300 or 1,000 times the others: relative rms FP16 groups %.3e, FP8 batch %.3e (worst row %.3e, with small scales %.3e)\n", checked,
                lone_rows, r16, r8, worst, worst_small);
    std::printf("largest output %.3e, largest error FP16 groups %.3e, FP8 batch %.3e; FP8 batch against FP16 groups: largest %.3e, relative rms %.3e\n", top, top16, top8,
                top_apart, std::sqrt(apart / ref2));
    std::printf("layer of %d tokens x %d: FP16 groups %.3f ms, FP8 batch %.3f ms (%.0f TFMA/s)\n", T, K, t16, t8, fma / (t8 * 1e-3) / 1e12);
    std::printf("%ld of %zu rows differ beside other rows; token rows from FP32 and FP16 values %s\n", moved, from.size(), same_rows ? "agree" : "DIFFER");
    const bool ok = lone_rows > 0 && std::isfinite(r8) && r8 < 0.08 && worst < 0.12 && worst_small < 0.18 && r16 < 0.08 && moved == 0 && same_rows;
    std::printf("parity: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
