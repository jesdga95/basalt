// tests/kernels/cvec_parity.cpp - the control-vector kernel (basalt/kernels/cvec.hpp) against a host reference.
//
//   1. project: h - s (h.v) v, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged, and a per-request on/off cycle restores the steered bits exactly.  A layer
//      without a direction: untouched.
//   4. a row's result does not depend on the rows beside it in the window.
//   5. a row wider than the kernel covers is refused at load.
//   6. cvec_replicate puts the tables on another card, and the switch reaches it too.
//   7. the update layout: one residual a row (r_ld = n_embd, streams = 1) over several tokens, the guards after
//      the buffer untouched - the launch geometry follows the buffer, not the model's stream count.
//   8. the file the builders write: a controlvector GGUF in their dialect, through GgufFile and
//      load_control_vectors, loads to the fixture's own directions.
//
// The FP32 path's rows are a hyper-connection model's streams, at Flash-Next's width (2560), Qwen4-35B-A3B's
// (2048) and Mistral-5-Nano's (3072); its write's bitwise equivalence with the fused read that folds the same write is checked by
// tests/models/qwen4exp/kernels/cvec_fused_write_parity.cpp.  The BF16
// path's rows are a dense model's residual, at the 27B's width.  Both references round once, to the type, the way
// the engine stores do (round to nearest even: `__float2bfloat16_rn`, `bf16_from_f32`).
//
//     build/cvec_parity        the checks
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/cvec.hpp"
#include "basalt/model/control_vectors.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}

template <typename T>
void up(T* d, const std::vector<T>& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up"); }
template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}

void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// The spacing of the BF16 grid at `x`'s magnitude: what one rounding can move a value.
double bf16_step(double x) { return std::ldexp(1.0, std::ilogb(std::fabs(x) + 1e-30) - 7); }

// a dense model's shape: its layer count and two widths, so two instantiations of the kernel run
constexpr int64_t LN = 64, WIDE = 5120, NARROW = 2560;
constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered

std::vector<uint16_t> bf_rows(int64_t rows, int64_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<uint16_t> r((size_t) (rows * n));
    for (auto& x : r) x = k::bf16_from_f32(nd(rng));
    return r;
}

/// A unit direction for layer kLayer of a row of `n` values, none anywhere else, with its scale.
void steer(std::vector<float>& dir, std::vector<float>& s, int64_t n, uint32_t seed, float scale) {
    dir.assign((size_t) (LN * n), 0.0f);
    s.assign((size_t) LN, 0.0f);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t) n);
    double nrm = 0.0;
    for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
    nrm = std::sqrt(nrm);
    for (int64_t j = 0; j < n; ++j) dir[(size_t) (kLayer * n + j)] = (float) (v[(size_t) j] / nrm);
    s[(size_t) kLayer] = scale;
}

/// BF16 rows against `h + d` in double, rounded once: every value within one rounding of it.
void check_add(const std::vector<uint16_t>& got, const std::vector<uint16_t>& r, const std::vector<float>& d,
               int64_t rows, int64_t n, const char* what) {
    double worst = 0.0, worst_rel = 0.0;
    int64_t beyond = 0;
    for (int64_t i = 0; i < rows * n; ++i) {
        const double h = k::f32_from_bf16(r[(size_t) i]);
        const double want = h + d[(size_t) (i % n)];
        const double g = k::f32_from_bf16(got[(size_t) i]);
        const double err = std::fabs(g - want);
        worst = std::fmax(worst, err);
        worst_rel = std::fmax(worst_rel, err / std::fmax(std::fabs(want), 1e-3));
        if (err > 1.01 * bf16_step(std::fmax(std::fabs(want), std::fabs(h))) + 1e-9) ++beyond;
    }
    std::printf("    max |err| %.3g, max rel %.3g\n", worst, worst_rel);
    check(beyond == 0, what);
}

}  // namespace

int main() {
    // ---- the FP32 path: a hyper-connection model's streams.
    constexpr int64_t L = 48, N = 2560, HC = 4, T = 5, D = HC * N;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> dir((size_t) (L * N), 0.0f), s((size_t) L, 0.0f);
    {
        double nrm = 0.0;
        std::vector<float> v((size_t) N);
        for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] = (float) (v[(size_t) j] / nrm);
        s[(size_t) kLayer] = 2.0f;
    }
    std::string err;
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    std::printf("project, fp32 streams\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
    ck(cudaDeviceSynchronize(), "project");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0, worst_dot = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    const double want = h[j] - 2.0 * dot * v[j];
                    const double g = got[(size_t) (t * D + c * N + j)];
                    worst = std::fmax(worst, std::fabs(g - want));
                    after += g * v[j];
                }
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));   // s = 2 reflects: h'.v -> -h.v
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
    ck(cudaDeviceSynchronize(), "project s=1");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double after = 0.0;
                for (int64_t j = 0; j < N; ++j) after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                worst = std::fmax(worst, std::fabs(after));
            }
        std::printf("    max |h'.v| %.3g\n", worst);
        check(worst < 1e-3, "s = 1 projects the direction out");
    }

    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "fp32: a layer without a direction is untouched");

    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    k::cvec_set_enabled(true);

    // the per-request switch: stock and steered requests in turn each get their own bits, whatever the request
    // before them asked for
    std::printf("per request\n");
    {
        k::cvec_set_enabled(true);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
        ck(cudaDeviceSynchronize(), "steered");
        const auto steered = down(dR, R.size());
        for (const bool on : {true, false, true, false}) {
            k::cvec_set_enabled(on);
            up(dR, R);
            k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
            ck(cudaDeviceSynchronize(), "per request");
            check(k::cvec_enabled() == on &&
                      std::memcmp(down(dR, R.size()).data(), on ? steered.data() : R.data(), R.size() * 4) == 0,
                  on ? "cvec=1: steered, bitwise what the last steered request got"
                     : "cvec=0: the stock model, bitwise unchanged");
        }
        k::cvec_set_enabled(true);
    }

    std::printf("add, fp32 streams\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, HC, nullptr);
    ck(cudaDeviceSynchronize(), "add");
    {
        const auto got = down(dR, R.size());
        bool same = true;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c)
                for (int64_t j = 0; j < N; ++j) {
                    const size_t i = (size_t) (t * D + c * N + j);
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + j)];
                }
        check(same, "add is h + d in every stream (bitwise)");
    }

    check(!k::cvec_upload(std::vector<float>((size_t) (L * 9000), 0.0f), s, 0, 4, 44, 9000, HC, err) && !err.empty(),
          "a row wider than the kernel covers is refused at load");

    // ---- the FP32 path at Qwen4-35B-A3B's width: 40 layers, 2048 values a stream, hyper-connection 4 - the shape
    // the qwen4exp kernels are built for besides Flash-Next's.  Its row is the K = 8 band where the 2560 row above
    // runs K = 16, so the two widths land on adjacent instantiations of the same kernel; the vector a 35B run loads
    // is 39 directions of 2048, so the range and the layer count here are the real model's.
    std::printf("project and add, fp32 streams at the 35B's width (2048, hc 4)\n");
    {
        constexpr int64_t L2 = 40, N2 = 2048, HC2 = 4, T2 = 5, D2 = HC2 * N2;
        std::mt19937 rng2(4321);
        std::normal_distribution<float> nd2(0.0f, 1.0f);
        std::vector<float> dir2((size_t) (L2 * N2), 0.0f), s2((size_t) L2, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N2);
            for (auto& x : v) { x = nd2(rng2); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N2; ++j) dir2[(size_t) (kLayer * N2 + j)] = (float) (v[(size_t) j] / nrm);
            s2[(size_t) kLayer] = 2.0f;
        }
        std::string err2;
        if (!k::cvec_upload(dir2, s2, /*project*/ 0, 1, (int) L2 - 1, N2, HC2, err2)) { std::fprintf(stderr, "%s\n", err2.c_str()); return 2; }
        check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers((int64_t) L2),
              "35B width: covers() steers the layer with a direction, in 1..39");
        std::vector<float> R((size_t) (T2 * D2));
        for (auto& x : R) x = nd2(rng2) * 3.0f;
        float* dR2 = dalloc<float>(R.size());
        up(dR2, R);
        k::cvec_apply(dR2, kLayer, T2, D2, nullptr, 0, nullptr, 0, false, HC2, nullptr);
        ck(cudaDeviceSynchronize(), "35B project");
        {
            const auto got = down(dR2, R.size());
            double worst = 0.0;
            for (int64_t t = 0; t < T2; ++t)
                for (int64_t c = 0; c < HC2; ++c) {
                    const float* h = R.data() + t * D2 + c * N2;
                    const float* v = dir2.data() + kLayer * N2;
                    double dot = 0.0;
                    for (int64_t j = 0; j < N2; ++j) dot += (double) h[j] * v[j];
                    for (int64_t j = 0; j < N2; ++j)
                        worst = std::fmax(worst, std::fabs(got[(size_t) (t * D2 + c * N2 + j)] - (h[j] - 2.0 * dot * v[j])));
                }
            std::printf("    max |err| %.3g\n", worst);
            check(worst < 1e-4, "35B width: project matches h - s (h.v) v (s = 2)");
        }
        up(dR2, R);
        k::cvec_apply(dR2, kOff, T2, D2, nullptr, 0, nullptr, 0, false, HC2, nullptr);
        ck(cudaDeviceSynchronize(), "35B off layer");
        check(std::memcmp(down(dR2, R.size()).data(), R.data(), R.size() * 4) == 0, "35B width: a layer without a direction is untouched");
        for (int64_t j = 0; j < N2; ++j) dir2[(size_t) (kLayer * N2 + j)] *= 0.1f;   // d = 0.1 v, s = 1
        s2[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(dir2, s2, /*add*/ 1, 1, (int) L2 - 1, N2, HC2, err2)) return 2;
        up(dR2, R);
        k::cvec_apply(dR2, kLayer, T2, D2, nullptr, 0, nullptr, 0, false, HC2, nullptr);
        ck(cudaDeviceSynchronize(), "35B add");
        {
            const auto got = down(dR2, R.size());
            bool same = true;
            for (int64_t t = 0; t < T2; ++t)
                for (int64_t c = 0; c < HC2; ++c)
                    for (int64_t j = 0; j < N2; ++j) {
                        const size_t i = (size_t) (t * D2 + c * N2 + j);
                        same = same && got[i] == R[i] + dir2[(size_t) (kLayer * N2 + j)];
                    }
            check(same, "35B width: add is h + d in every stream (bitwise)");
        }
        ck(cudaFree(dR2), "free the 35B buffer");
    }

    // ---- the FP32 path at Mistral-5-Nano's width: 44 blocks, 3072 values a stream, 3 residual streams - the shape
    // the mistral5 kernels are built for.  Its row is the K = 16 band the 2560 row above runs, so the two widths
    // share an instantiation of the kernel; the vector a mistral5 run loads is 28 directions of 3072 over the
    // blocks the pack's pattern maps them to, so the range and the layer count here are the real model's.
    std::printf("project and add, fp32 streams at Mistral-5-Nano's width (3072, hc 3)\n");
    {
        constexpr int64_t L3 = 44, N3 = 3072, HC3 = 3, T3 = 5, D3 = HC3 * N3;
        constexpr int64_t kSteer = 11;   // a steered block of the vector's 11..38
        std::mt19937 rng3(8642);
        std::normal_distribution<float> nd3(0.0f, 1.0f);
        std::vector<float> dir3((size_t) (L3 * N3), 0.0f), s3((size_t) L3, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N3);
            for (auto& x : v) { x = nd3(rng3); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N3; ++j) dir3[(size_t) (kSteer * N3 + j)] = (float) (v[(size_t) j] / nrm);
            s3[(size_t) kSteer] = 2.0f;
        }
        std::string err3;
        if (!k::cvec_upload(dir3, s3, /*project*/ 0, 1, 43, N3, HC3, err3)) { std::fprintf(stderr, "%s\n", err3.c_str()); return 2; }
        check(k::cvec().covers(kSteer) && !k::cvec().covers(7) && !k::cvec().covers(43) && !k::cvec().covers(44),
              "Mistral width: covers() steers the block with a direction, in 1..43");
        std::vector<float> R((size_t) (T3 * D3));
        for (auto& x : R) x = nd3(rng3) * 3.0f;
        float* dR3 = dalloc<float>(R.size());
        up(dR3, R);
        k::cvec_apply(dR3, kSteer, T3, D3, nullptr, 0, nullptr, 0, false, HC3, nullptr);
        ck(cudaDeviceSynchronize(), "mistral project");
        {
            const auto got = down(dR3, R.size());
            double worst = 0.0;
            for (int64_t t = 0; t < T3; ++t)
                for (int64_t c = 0; c < HC3; ++c) {
                    const float* h = R.data() + t * D3 + c * N3;
                    const float* v = dir3.data() + kSteer * N3;
                    double dot = 0.0;
                    for (int64_t j = 0; j < N3; ++j) dot += (double) h[j] * v[j];
                    for (int64_t j = 0; j < N3; ++j)
                        worst = std::fmax(worst, std::fabs(got[(size_t) (t * D3 + c * N3 + j)] - (h[j] - 2.0 * dot * v[j])));
                }
            std::printf("    max |err| %.3g\n", worst);
            check(worst < 1e-4, "Mistral width: project matches h - s (h.v) v (s = 2)");
        }
        up(dR3, R);
        k::cvec_apply(dR3, 7, T3, D3, nullptr, 0, nullptr, 0, false, HC3, nullptr);
        ck(cudaDeviceSynchronize(), "mistral off block");
        check(std::memcmp(down(dR3, R.size()).data(), R.data(), R.size() * 4) == 0,
              "Mistral width: a block without a direction is untouched");
        for (int64_t j = 0; j < N3; ++j) dir3[(size_t) (kSteer * N3 + j)] *= 0.1f;   // d = 0.1 v, s = 1
        s3[(size_t) kSteer] = 1.0f;
        if (!k::cvec_upload(dir3, s3, /*add*/ 1, 1, 43, N3, HC3, err3)) return 2;
        up(dR3, R);
        k::cvec_apply(dR3, kSteer, T3, D3, nullptr, 0, nullptr, 0, false, HC3, nullptr);
        ck(cudaDeviceSynchronize(), "mistral add");
        {
            const auto got = down(dR3, R.size());
            bool same = true;
            for (int64_t t = 0; t < T3; ++t)
                for (int64_t c = 0; c < HC3; ++c)
                    for (int64_t j = 0; j < N3; ++j) {
                        const size_t i = (size_t) (t * D3 + c * N3 + j);
                        same = same && got[i] == R[i] + dir3[(size_t) (kSteer * N3 + j)];
                    }
            check(same, "Mistral width: add is h + d in every stream (bitwise)");
        }
        ck(cudaFree(dR3), "free the Mistral buffer");
    }

    // ---- the update layout: a writer's update, one residual a row (r_ld = n_embd), the streams the write
    // distributes it over being the vector's business, not the buffer's.  A hyper-connection model's update site
    // runs this shape against a three-stream vector; the launch must be one grid row per token, or adjacent rows
    // collide, the rows past the buffer are written, and the guards catch it.
    std::printf("update layout, fp32 one residual a row (3072, hc 3, streams 1)\n");
    {
        constexpr int64_t L5 = 44, N5 = 3072, HC5 = 3, T5 = 6, kSteer5 = 11;
        std::mt19937 rng5(2718);
        std::normal_distribution<float> nd5(0.0f, 1.0f);
        std::vector<float> dir5((size_t) (L5 * N5), 0.0f), s5((size_t) L5, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N5);
            for (auto& x : v) { x = nd5(rng5); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N5; ++j) dir5[(size_t) (kSteer5 * N5 + j)] = (float) (v[(size_t) j] / nrm);
            s5[(size_t) kSteer5] = 1.5f;
        }
        std::string err5;
        if (!k::cvec_upload(dir5, s5, /*project*/ 0, 1, 43, N5, HC5, err5)) { std::fprintf(stderr, "%s\n", err5.c_str()); return 2; }
        check(k::cvec().covers(kSteer5) && k::cvec().hc == HC5, "the vector is a hyper-connection model's (hc 3)");
        std::vector<float> R((size_t) (T5 * N5 + 2 * N5), 0.0f);   // T5 rows from the buffer's start - the kernel
                                               // writes from the pointer it is given, never before it - then the
                                               // guard: the two rows (T5, T5 + 1) a per-stream geometry writes
        for (int64_t t = 0; t < T5; ++t)
            for (int64_t j = 0; j < N5; ++j) R[(size_t) (t * N5 + j)] = nd5(rng5) * 3.0f;
        float* dR5 = dalloc<float>(R.size());
        up(dR5, R);
        k::cvec_apply(dR5, kSteer5, T5, N5, nullptr, 0, nullptr, 0, false, 1, nullptr);   // one residual a row
        ck(cudaDeviceSynchronize(), "update layout");
        const auto got = down(dR5, R.size());
        bool intact = true;
        for (size_t i = (size_t) (T5 * N5); i < R.size(); ++i) intact = intact && got[i] == 0.0f;
        check(intact, "update layout: the guards after the rows are untouched");
        double worst = 0.0;
        for (int64_t t = 0; t < T5; ++t) {
            const float* h = R.data() + t * N5;
            const float* v = dir5.data() + kSteer5 * N5;
            double dot = 0.0;
            for (int64_t j = 0; j < N5; ++j) dot += (double) h[j] * v[j];
            for (int64_t j = 0; j < N5; ++j)
                worst = std::fmax(worst, std::fabs(got[(size_t) (t * N5 + j)] - (h[j] - 1.5 * dot * v[j])));
        }
        std::printf("    max |err| %.3g\n", worst);
        check(worst < 1e-4, "update layout: every row projected once (h - s (h.v) v, s = 1.5)");
        ck(cudaFree(dR5), "free the update buffer");
    }

    // ---- the BF16 path: a dense model's residual rows, at the 27B's width.
    std::printf("project, bf16 rows (the 27B's width)\n");
    {
        steer(dir, s, WIDE, 99, 1.0f);   // s = 1: the direction comes out of the residual
        if (!k::cvec_upload(dir, s, /*project*/ 0, 4, LN - 1, WIDE, 1, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(LN),
              "covers(): a dense model's steered layers only");
        const auto r = bf_rows(T, WIDE, 4242, 3.0f);
        uint16_t* dR = dalloc<uint16_t>(r.size());
        up(dR, r);
        k::cvec_apply_bf16(dR, kLayer, T, WIDE, nullptr);
        ck(cudaDeviceSynchronize(), "bf16 project");
        const auto got = down(dR, r.size());
        double worst = 0.0, worst_rel = 0.0, worst_after = 0.0, worst_after_ref = 0.0;
        int64_t beyond = 0, leftover = 0;
        for (int64_t t = 0; t < T; ++t) {
            const uint16_t* h = r.data() + t * WIDE;
            const float* v = dir.data() + kLayer * WIDE;
            double dot = 0.0;
            for (int64_t j = 0; j < WIDE; ++j) dot += (double) k::f32_from_bf16(h[j]) * v[j];
            double after = 0.0, after_ref = 0.0;
            for (int64_t j = 0; j < WIDE; ++j) {
                const size_t i = (size_t) (t * WIDE + j);
                const double hv = k::f32_from_bf16(h[j]);
                const double want = hv - dot * v[j];   // (v is unit; s = 1)
                const double g = k::f32_from_bf16(got[i]);
                const double err = std::fabs(g - want);
                worst = std::fmax(worst, err);
                worst_rel = std::fmax(worst_rel, err / std::fmax(std::fabs(want), 1e-3));
                if (err > 1.01 * bf16_step(std::fmax(std::fabs(want), std::fabs(hv))) + 1e-9) ++beyond;
                after += g * v[j];
                after_ref += (double) k::f32_from_bf16(k::bf16_from_f32((float) want)) * v[j];
            }
            // what the row still carries along v.  A row of the residual is BF16, so storing the result leaves a
            // component of its own (after_ref): the vector is right when it leaves no more than that.
            worst_after = std::fmax(worst_after, std::fabs(after));
            worst_after_ref = std::fmax(worst_after_ref, std::fabs(after_ref));
            if (std::fabs(after) > 2.0 * std::fabs(after_ref) + 1e-3) ++leftover;
        }
        std::printf("    max |err| %.3g, max rel %.3g, largest |h'.v|: engine %.4f, from one rounding of the result alone %.4f\n",
                    worst, worst_rel, worst_after, worst_after_ref);
        check(beyond == 0, "project matches h - s (h.v) v, one rounding to BF16");
        check(leftover == 0, "s = 1 leaves nothing along v beyond what storing the row in BF16 leaves");

        up(dR, r);
        k::cvec_apply_bf16(dR, kOff, T, WIDE, nullptr);
        ck(cudaDeviceSynchronize(), "bf16 off layer");
        check(down(dR, r.size()) == r, "bf16: a layer without a direction is untouched");

        k::cvec_set_enabled(false);
        up(dR, r);
        k::cvec_apply_bf16(dR, kLayer, T, WIDE, nullptr);
        ck(cudaDeviceSynchronize(), "bf16 off");
        check(down(dR, r.size()) == r, "bf16, switched off: the rows are unchanged, bitwise");
        k::cvec_set_enabled(true);

        std::printf("window width\n");
        uint16_t* one = dalloc<uint16_t>((size_t) WIDE);
        bool same = true;
        for (int64_t t = 0; t < T && same; ++t) {
            up(one, std::vector<uint16_t>(r.begin() + t * WIDE, r.begin() + (t + 1) * WIDE));
            k::cvec_apply_bf16(one, kLayer, 1, WIDE, nullptr);
            ck(cudaDeviceSynchronize(), "bf16 one row");
            const auto row = down(one, WIDE);
            same = std::memcmp(row.data(), got.data() + (size_t) t * WIDE, (size_t) WIDE * 2) == 0;
        }
        check(same, "a row's result is the same alone as beside four others");
        ck(cudaFree(one), "free the one-row buffer");
    }

    std::printf("add, bf16 rows\n");
    {
        const int64_t rows = 3;
        steer(dir, s, NARROW, 77, 1.0f);
        for (int64_t j = 0; j < NARROW; ++j) dir[(size_t) (kLayer * NARROW + j)] *= 0.1f;   // d = 0.1 v
        if (!k::cvec_upload(dir, s, /*add*/ 1, 4, LN - 1, NARROW, 1, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
        const auto r = bf_rows(rows, NARROW, 5151, 3.0f);
        uint16_t* dR = dalloc<uint16_t>(r.size());
        up(dR, r);
        k::cvec_apply_bf16(dR, kLayer, rows, NARROW, nullptr);
        ck(cudaDeviceSynchronize(), "bf16 add");
        check_add(down(dR, r.size()), r, std::vector<float>(dir.begin() + kLayer * NARROW, dir.begin() + (kLayer + 1) * NARROW),
                  rows, NARROW, "add matches h + d, one rounding to BF16");
        ck(cudaFree(dR), "free the add buffer");

        // ---- another card holds the same vector (a layer split, a prompt line).
        int devices = 0;
        ck(cudaGetDeviceCount(&devices), "device count");
        std::printf("replicate\n");
        if (devices < 2) {
            std::printf("  one device, skipped\n");
        } else {
            for (int d = 1; d < devices; ++d) {
                ck(cudaSetDevice(d), "set the stage's device");
                if (!k::cvec_replicate(err)) {
                    std::fprintf(stderr, "cvec_replicate: %s\n", err.c_str());
                    check(false, "cvec_replicate puts the tables on the stage's device");
                    break;
                }
                check(true, "cvec_replicate puts the tables on the stage's device");
                const auto r2 = bf_rows(rows, NARROW, 616, 3.0f);
                uint16_t* dr = dalloc<uint16_t>(r2.size());
                up(dr, r2);
                k::cvec_apply_bf16(dr, kLayer, rows, NARROW, nullptr);
                ck(cudaDeviceSynchronize(), "apply on the stage's device");
                check_add(down(dr, r2.size()), r2,
                          std::vector<float>(dir.begin() + kLayer * NARROW, dir.begin() + (kLayer + 1) * NARROW), rows, NARROW,
                          "the stage's device applies the same add");
                k::cvec_set_enabled(false);
                up(dr, r2);
                k::cvec_apply_bf16(dr, kLayer, rows, NARROW, nullptr);
                ck(cudaDeviceSynchronize(), "apply off on the stage's device");
                check(down(dr, r2.size()) == r2, "the switch reaches the stage's device (off: unchanged)");
                k::cvec_set_enabled(true);
                ck(cudaFree(dr), "free the stage device's buffer");
            }
            ck(cudaSetDevice(0), "back to the first device");
        }
    }

    // ---- the file the builders write, through the engine's loader: a controlvector GGUF in the builders'
    // dialect - section-relative offsets, the writer's gap where the reader reads the type field (0 = F32) -
    // loads to the directions the fixture holds.  The fit and conversion scripts must write exactly this;
    // the check runs through GgufFile and load_control_vectors, not by re-asserting the builders' arithmetic.
    std::printf("the builders' file, through the loader\n");
    {
        constexpr int64_t N6 = 64, L6 = 12, T6 = 2;
        const int64_t keys[2] = {5, 9};
        const float alpha[2] = {0.7f, 1.3f};   // the directions' norms: the loader's s = |d| per key
        auto unit = [&](uint32_t seed) {
            std::mt19937 r(seed);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<double> v((size_t) N6);
            double nrm = 0.0;
            for (auto& x : v) { x = nd(r); nrm += x * x; }
            nrm = std::sqrt(nrm);
            for (auto& x : v) x /= nrm;
            return v;
        };
        const auto u0 = unit(555), u1 = unit(556);
        auto write_file = [&](const std::string& path) {
            std::vector<uint8_t> b;
            auto app = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
            auto app_u32 = [&](uint32_t v) { app(&v, 4); };
            auto app_u64 = [&](uint64_t v) { app(&v, 8); };
            auto app_str = [&](const std::string& s) { app_u64(s.size()); app(s.data(), s.size()); };
            app_u32(0x46554747u); app_u32(3); app_u64(2); app_u64(3);
            app_str("general.architecture"); app_u32(8); app_str("controlvector");
            app_str("controlvector.model_hint"); app_u32(8); app_str("mistral5");
            app_str("controlvector.layers"); app_u32(4); app_u32(2);
            size_t off_at[2] = {0, 0};
            for (int i = 0; i < 2; ++i) {
                app_str("direction." + std::to_string(keys[i]));
                app_u32(1); app_u32((uint32_t) N6); app_u32(0);   // n_dims, dims, type (0 = F32)
                app_u32(0);                                       // the writer's gap
                off_at[(size_t) i] = b.size();
                app_u64(0);                                       // the offset, patched below
            }
            const uint64_t data_at = (b.size() + 31) / 32 * 32;
            b.resize(data_at, 0);
            for (int i = 0; i < 2; ++i) {
                const uint64_t off = (uint64_t) (i * N6 * 4);
                std::memcpy(b.data() + off_at[(size_t) i], &off, 8);
                const auto& src = i == 0 ? u0 : u1;
                for (int64_t j = 0; j < N6; ++j) {
                    const float f = (float) (src[(size_t) j] * alpha[i]);
                    app(&f, 4);
                }
            }
            std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
        };
        const auto path = std::filesystem::temp_directory_path() / "cvec_parity_controlvector.gguf";
        write_file(path.string());
        {   // the reader sees the fixture's own bytes at their section-relative offsets
            basalt::GgufFile g(path.string());
            bool bytes = g.tensors().size() == 2;
            for (const basalt::TensorInfo& t : g.tensors()) {
                const bool five = t.name.back() == '5';
                const auto& src = five ? u0 : u1;
                const float al = five ? alpha[0] : alpha[1];
                const float* d = reinterpret_cast<const float*>(g.tensor_data(t));
                for (int64_t j = 0; j < N6 && bytes; ++j) bytes = bytes && d[j] == (float) (src[(size_t) j] * al);
            }
            check(bytes, "the reader reads the fixture's tensors at their section-relative offsets");
        }
        basalt::model::CvecFlags cf;
        cf.files = {{path.string(), 1.0f}};
        cf.mode = 0;   // project
        std::string summary, err;
        const bool ok = basalt::model::load_control_vectors(cf, L6, N6, 3, "mistral5", summary, err);
        check(ok && err.empty(), "the file loads");
        check(summary == "project:1-11", "the summary names the range and the mode");
        check(k::cvec().covers(5) && k::cvec().covers(9) && !k::cvec().covers(4), "covers() steers the keys the file carries");
        {   // the loaded vector on the update layout its vectors run on: s = |d| = alpha, v the unit direction
            std::mt19937 rng6(555);
            std::normal_distribution<float> nd6(0.0f, 1.0f);
            std::vector<float> R((size_t) (T6 * N6));
            for (auto& x : R) x = nd6(rng6) * 3.0f;
            float* dR6 = dalloc<float>(R.size());
            up(dR6, R);
            k::cvec_apply(dR6, 5, T6, N6, nullptr, 0, nullptr, 0, false, 1, nullptr);
            ck(cudaDeviceSynchronize(), "the loaded vector");
            const auto got = down(dR6, R.size());
            double worst = 0.0;
            for (int64_t t = 0; t < T6; ++t) {
                const float* h = R.data() + t * N6;
                double dot = 0.0;
                for (int64_t j = 0; j < N6; ++j) dot += (double) h[j] * u0[(size_t) j];
                for (int64_t j = 0; j < N6; ++j)
                    worst = std::fmax(worst, std::fabs(got[(size_t) (t * N6 + j)] - (h[j] - 0.7 * dot * u0[(size_t) j])));
            }
            std::printf("    max |err| %.3g\n", worst);
            check(worst < 1e-4, "the loaded direction is the file's, unitised and scaled (s = |d|)");
            ck(cudaFree(dR6), "free the loaded-vector buffer");
        }
        std::filesystem::remove(path);
    }

    // ---- the FP32 path at DeepSeek-V4.1-Flash's width: 40 layers, 5120 values a stream, 4 residual streams - the
    // shape the deepseek41 kernels are built for.  Its row is the K = 24 band (5120 / 256 = 20 value ranges, the
    // next band up); the vector a deepseek41 run loads is 32 directions of 5120 over layers 1..32 - the source
    // ablation's non-zero scales - so the range and the layer count here are the real model's.
    std::printf("project, fp32 streams at DeepSeek-V4.1-Flash's width (5120, hc 4)\n");
    {
        constexpr int64_t N4 = 5120, L4 = 40, HC4 = 4, T4 = 3, D4 = HC4 * N4;
        constexpr int64_t kSteer4 = 25;   // a steered layer of the vector's 1..32
        constexpr float S4 = 1.375f;
        std::vector<float> dir4((size_t) (L4 * N4), 0.0f), s4((size_t) L4, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N4);
            for (auto& x : v) { x = nd(rng); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N4; ++j) dir4[(size_t) (kSteer4 * N4 + j)] = (float) (v[(size_t) j] / nrm);
            s4[(size_t) kSteer4] = S4;
        }
        if (!k::cvec_upload(dir4, s4, /*project*/ 0, 1, 39, N4, HC4, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        k::cvec_set_enabled(true);
        check(k::cvec().covers(kSteer4) && !k::cvec().covers(kSteer4 - 1) && !k::cvec().covers(40),
              "n_embd 5120: the steered layer is covered, its neighbours are not");
        std::vector<float> R4((size_t) (T4 * D4));
        for (auto& x : R4) x = nd(rng) * 3.0f;
        float* dR4 = dalloc<float>(R4.size());
        up(dR4, R4);
        k::cvec_apply(dR4, kSteer4, T4, D4, nullptr, 0, nullptr, 0, false, HC4, nullptr);
        ck(cudaDeviceSynchronize(), "project 5120");
        {
            const auto got4 = down(dR4, R4.size());
            double worst4 = 0.0;
            for (int64_t t = 0; t < T4; ++t)
                for (int64_t c = 0; c < HC4; ++c) {
                    const float* h = R4.data() + t * D4 + c * N4;
                    const float* v = dir4.data() + kSteer4 * N4;
                    double dot = 0.0;
                    for (int64_t j = 0; j < N4; ++j) dot += (double) h[j] * v[j];
                    for (int64_t j = 0; j < N4; ++j)
                        worst4 = std::fmax(worst4, std::fabs(got4[(size_t) (t * D4 + c * N4 + j)] - (h[j] - (double) S4 * dot * v[j])));
                }
            std::printf("    max |err| %.3g\n", worst4);
            check(worst4 < 1e-4, "n_embd 5120: project matches h - s (h.v) v (s = 1.375)");
        }
        ck(cudaFree(dR4), "free the 5120 buffer");
    }

    // ---- the FP32 path at Hy4-flash's width: 42 layers, 3072 values a stream, 4 residual streams - the shape
    // the hy4flash kernels are built for.  Its row is the K = 16 band the Mistral row runs (3072 / 256 = 12 value
    // ranges, the next band up), so the two widths share an instantiation of the kernel; hy4's vector is not fitted
    // yet, so the range and the layer count here are the model's own (the loader's default 1..41).
    std::printf("project and add, fp32 streams at Hy4-flash's width (3072, hc 4)\n");
    {
        constexpr int64_t L7 = 42, N7 = 3072, HC7 = 4, T7 = 4, D7 = HC7 * N7;
        constexpr int64_t kSteer7 = 20;   // a steered layer of the vector's 1..41
        std::mt19937 rng7(5150);
        std::normal_distribution<float> nd7(0.0f, 1.0f);
        std::vector<float> dir7((size_t) (L7 * N7), 0.0f), s7((size_t) L7, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N7);
            for (auto& x : v) { x = nd7(rng7); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N7; ++j) dir7[(size_t) (kSteer7 * N7 + j)] = (float) (v[(size_t) j] / nrm);
            s7[(size_t) kSteer7] = 1.0f;
        }
        std::string err7;
        if (!k::cvec_upload(dir7, s7, /*project*/ 0, 1, 41, N7, HC7, err7)) { std::fprintf(stderr, "%s\n", err7.c_str()); return 2; }
        k::cvec_set_enabled(true);
        check(k::cvec().covers(kSteer7) && !k::cvec().covers(kSteer7 - 1) && !k::cvec().covers(42),
              "Hy4 width: covers() steers the layer with a direction, in 1..41");
        std::vector<float> R7((size_t) (T7 * D7));
        for (auto& x : R7) x = nd7(rng7) * 3.0f;
        float* dR7 = dalloc<float>(R7.size());
        up(dR7, R7);
        k::cvec_apply(dR7, kSteer7, T7, D7, nullptr, 0, nullptr, 0, false, HC7, nullptr);
        ck(cudaDeviceSynchronize(), "hy4 project");
        {
            const auto got7 = down(dR7, R7.size());
            double worst7 = 0.0;
            for (int64_t t = 0; t < T7; ++t)
                for (int64_t c = 0; c < HC7; ++c) {
                    const float* h = R7.data() + t * D7 + c * N7;
                    const float* v = dir7.data() + kSteer7 * N7;
                    double dot = 0.0;
                    for (int64_t j = 0; j < N7; ++j) dot += (double) h[j] * v[j];
                    for (int64_t j = 0; j < N7; ++j)
                        worst7 = std::fmax(worst7, std::fabs(got7[(size_t) (t * D7 + c * N7 + j)] - (h[j] - dot * v[j])));
                }
            std::printf("    max |err| %.3g\n", worst7);
            check(worst7 < 1e-4, "Hy4 width: project matches h - s (h.v) v (s = 1)");
        }
        up(dR7, R7);
        k::cvec_apply(dR7, kSteer7 - 1, T7, D7, nullptr, 0, nullptr, 0, false, HC7, nullptr);
        ck(cudaDeviceSynchronize(), "hy4 off layer");
        check(std::memcmp(down(dR7, R7.size()).data(), R7.data(), R7.size() * 4) == 0,
              "Hy4 width: a layer without a direction is untouched");
        if (!k::cvec_upload(dir7, s7, /*add*/ 1, 1, 41, N7, HC7, err7)) return 2;
        up(dR7, R7);
        k::cvec_apply(dR7, kSteer7, T7, D7, nullptr, 0, nullptr, 0, false, HC7, nullptr);
        ck(cudaDeviceSynchronize(), "hy4 add");
        {
            const auto got7 = down(dR7, R7.size());
            bool same = true;
            for (int64_t t = 0; t < T7; ++t)
                for (int64_t c = 0; c < HC7; ++c)
                    for (int64_t j = 0; j < N7; ++j) {
                        const size_t i = (size_t) (t * D7 + c * N7 + j);
                        same = same && got7[i] == R7[i] + dir7[(size_t) (kSteer7 * N7 + j)];
                    }
            check(same, "Hy4 width: add is h + d in every stream (bitwise)");
        }
        ck(cudaFree(dR7), "free the Hy4 buffer");
    }

    // ---- the FP32 path at Muse Glimmer's width: 52 layers, 6656 values, one residual a row - the shape the
    // museglimmer kernels are built for.  Its row is the K = 32 band, the widest the instantiations cover
    // (6656 / 256 = 26 value ranges, past the DeepSeek row's K = 24); the vector a Muse Glimmer run loads is 51
    // directions of 6656 over layers 1..51, so the range and the layer count here are the real model's.
    std::printf("project and add, fp32 streams at Muse Glimmer's width (6656, hc 1)\n");
    {
        constexpr int64_t L8 = 52, N8 = 6656, HC8 = 1, T8 = 4, D8 = HC8 * N8;
        constexpr int64_t kSteer8 = 20;   // a steered layer of the vector's 1..51
        std::mt19937 rng8(7007);
        std::normal_distribution<float> nd8(0.0f, 1.0f);
        std::vector<float> dir8((size_t) (L8 * N8), 0.0f), s8((size_t) L8, 0.0f);
        {
            double nrm = 0.0;
            std::vector<float> v((size_t) N8);
            for (auto& x : v) { x = nd8(rng8); nrm += (double) x * x; }
            nrm = std::sqrt(nrm);
            for (int64_t j = 0; j < N8; ++j) dir8[(size_t) (kSteer8 * N8 + j)] = (float) (v[(size_t) j] / nrm);
            s8[(size_t) kSteer8] = 1.0f;
        }
        std::string err8;
        if (!k::cvec_upload(dir8, s8, /*project*/ 0, 1, 51, N8, HC8, err8)) { std::fprintf(stderr, "%s\n", err8.c_str()); return 2; }
        k::cvec_set_enabled(true);
        check(k::cvec().covers(kSteer8) && !k::cvec().covers(kSteer8 - 1) && !k::cvec().covers(52),
              "Muse width: covers() steers the layer with a direction, in 1..51");
        std::vector<float> R8((size_t) (T8 * D8));
        for (auto& x : R8) x = nd8(rng8) * 3.0f;
        float* dR8 = dalloc<float>(R8.size());
        up(dR8, R8);
        k::cvec_apply(dR8, kSteer8, T8, D8, nullptr, 0, nullptr, 0, false, HC8, nullptr);
        ck(cudaDeviceSynchronize(), "muse project");
        {
            const auto got8 = down(dR8, R8.size());
            double worst8 = 0.0;
            for (int64_t t = 0; t < T8; ++t)
                for (int64_t c = 0; c < HC8; ++c) {
                    const float* h = R8.data() + t * D8 + c * N8;
                    const float* v = dir8.data() + kSteer8 * N8;
                    double dot = 0.0;
                    for (int64_t j = 0; j < N8; ++j) dot += (double) h[j] * v[j];
                    for (int64_t j = 0; j < N8; ++j)
                        worst8 = std::fmax(worst8, std::fabs(got8[(size_t) (t * D8 + c * N8 + j)] - (h[j] - dot * v[j])));
                }
            std::printf("    max |err| %.3g\n", worst8);
            check(worst8 < 1e-4, "Muse width: project matches h - s (h.v) v (s = 1)");
        }
        up(dR8, R8);
        k::cvec_apply(dR8, kSteer8 - 1, T8, D8, nullptr, 0, nullptr, 0, false, HC8, nullptr);
        ck(cudaDeviceSynchronize(), "muse off layer");
        check(std::memcmp(down(dR8, R8.size()).data(), R8.data(), R8.size() * 4) == 0,
              "Muse width: a layer without a direction is untouched");
        if (!k::cvec_upload(dir8, s8, /*add*/ 1, 1, 51, N8, HC8, err8)) return 2;
        up(dR8, R8);
        k::cvec_apply(dR8, kSteer8, T8, D8, nullptr, 0, nullptr, 0, false, HC8, nullptr);
        ck(cudaDeviceSynchronize(), "muse add");
        {
            const auto got8 = down(dR8, R8.size());
            bool same = true;
            for (int64_t t = 0; t < T8; ++t)
                for (int64_t c = 0; c < HC8; ++c)
                    for (int64_t j = 0; j < N8; ++j) {
                        const size_t i = (size_t) (t * D8 + c * N8 + j);
                        same = same && got8[i] == R8[i] + dir8[(size_t) (kSteer8 * N8 + j)];
                    }
            check(same, "Muse width: add is h + d in every stream (bitwise)");
        }
        ck(cudaFree(dR8), "free the Muse buffer");
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
