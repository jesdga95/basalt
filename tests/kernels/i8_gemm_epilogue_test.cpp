// tests/kernels/i8_gemm_epilogue_test.cpp - the int8 product's epilogues agree bit for bit: StoreBF16 stores the BF16
// rounding (to nearest even) of what Store stores, and Add adds Store's value to what was there, on every path the token
// count and the split-K workspace pick (the few-token GEMV, the Tiny / Small / Mid / Big tiles, split K, stream-K), and
// what the workspace's paths store is what the tiles alone store. A product repeated beside copy traffic on another
// stream (host-to-device and device-to-device) keeps its quiet bits, at a call length for each tile: a stage refilled
// before every consumer's shared reads completed shows up only under such timing. --stress N: that repeat count
// (default 100; 0 only with --bench, which skips the repeat).  --bench: after the checks, the Qwen4-35B-A3B prompt
// read's seven int8 shapes at 16739 tokens and one short call timed (no workspace), us a call, and the read's int8
// products summed over their launches.
#include "basalt/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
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
    if (bench) {
        struct Shape { const char* name; int64_t rows, K, T; int calls; };
        // the read's products at a 16739-token chunk and their launches a read; then a short call (the Mid tile)
        const Shape shapes[] = {{"GDN in-proj qkv+z", 12288, 2048, 16739, 30}, {"GDN ssm_out", 2048, 4096, 16739, 30},
                                {"QSA q/k/v", 9216, 2048, 16739, 10},         {"QSA indexer q/k", 640, 2048, 16739, 10},
                                {"QSA attn_output", 2048, 4096, 16739, 10},   {"shared gate/up", 1024, 2048, 16739, 40},
                                {"shared down", 2048, 512, 16739, 40},        {"short call", 2048, 2048, 600, 0}};
        const int64_t TB = 16739, KB = 4096, RB = 12288;
        std::vector<float> h((size_t) TB * KB);
        uint32_t x = 0x9e3779b9u;
        for (auto& v : h) {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            v = (float) (int32_t) x * 0x1p-31f;
        }
        float *f = nullptr, *y = nullptr;
        void *w = nullptr, *act = nullptr;
        CK(cudaMalloc(&f, h.size() * 4));
        CK(cudaMalloc(&w, i8::plane_bytes(RB, KB)));
        CK(cudaMalloc(&act, i8::plane_bytes(TB, KB)));
        CK(cudaMalloc(&y, (size_t) TB * RB * 4));
        CK(cudaMemcpy(f, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        double read_us = 0.0;
        for (const Shape& sh : shapes) {
            i8::quantize(f, i8::In::F32, sh.rows, sh.K, sh.K, w, nullptr);
            i8::quantize(f, i8::In::F32, sh.T, sh.K, sh.K, act, nullptr);
            const i8::Segment seg{w, sh.rows, y, sh.rows, nullptr};
            i8::gemm_segmented(&seg, 1, sh.K, act, sh.T, i8::Epilogue::Store, nullptr);
            CK(cudaDeviceSynchronize());
            double best = 1e30;
            for (int set = 0; set < 3; ++set) {
                CK(cudaEventRecord(e0));
                for (int c = 0; c < 5; ++c) i8::gemm_segmented(&seg, 1, sh.K, act, sh.T, i8::Epilogue::Store, nullptr);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                best = std::min(best, 1000.0 * ms / 5);
            }
            read_us += best * sh.calls;
            std::printf("bench i8 %-18s rows %5lld K %4lld T %5lld: %8.1f us a call\n", sh.name, (long long) sh.rows,
                        (long long) sh.K, (long long) sh.T, best);
        }
        std::printf("bench i8 a 16K read's int8 products: %.2f ms\n", read_us / 1000.0);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaFree(f)); CK(cudaFree(w)); CK(cudaFree(act)); CK(cudaFree(y));
    }
    std::printf(bad ? "FAILED\n" : "all passed\n");
    return bad ? 1 : 0;
}
