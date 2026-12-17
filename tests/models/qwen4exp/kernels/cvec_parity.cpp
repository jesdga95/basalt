// tests/models/qwen4exp/kernels/cvec_parity.cpp - the control vector kernel (basalt/kernels/cvec.hpp) against a host reference.
//   1. project: h - s (h.v) v per stream and token, against double precision; the steered component is gone.
//   2. add: h + d.
//   3. switched off: R unchanged without a pending write; with one, R is BITWISE the write the fused read folds
//      (fused_gr_read with apply), which is what keeps a loaded-but-off vector identical to the stock engine.
//   4. a layer without a direction is untouched.
//   7. joint (n_embd * hc wide, a token's streams as one vector, as a GLP file's): project h - s (h.v) v over the
//      whole token, with and without the pending write; off with a write is bitwise the fused read's write; add.
//   8. BF16 rows (a prompt chunk's): bitwise widen to FP32, cvec_apply, round to nearest even; per stream and joint,
//      at any window width.

#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

}  // namespace

int main() {
    constexpr int64_t L = 48, N = 2560, HC = 4, LR = 320, T = 5, D = HC * N;
    constexpr int64_t kLayer = 7, kOff = 3;   // steered / not steered
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // a unit direction at kLayer with a norm-2 scaled one's s = 2; nothing at kOff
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
    if (!k::cvec_upload(dir, s, /*project*/ 0, 4, 44, N, HC, /*joint*/ false, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
    check(k::cvec().covers(kLayer) && !k::cvec().covers(kOff) && !k::cvec().covers(45), "covers(): steered layers only");
    {   // the identity the conversation disk store takes: the same tables give the same, another scale or range another
        const uint64_t id0 = k::cvec().identity;
        if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
        const bool same = k::cvec().identity == id0;
        std::vector<float> s2 = s;
        s2[(size_t) kLayer] = 1.0f;
        if (!k::cvec_upload(dir, s2, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
        const bool scale = k::cvec().identity != id0;
        if (!k::cvec_upload(dir, s, 0, 4, 43, N, HC, /*joint*/ false, err)) return 2;
        const bool range = k::cvec().identity != id0;
        if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
        check(id0 != 0 && same && scale && range, "identity: the same tables the same, another scale or layer range another");
    }

    std::vector<float> R((size_t) (T * D)), bo((size_t) (T * N)), inj((size_t) (T * HC));
    for (auto& x : R) x = nd(rng) * 3.0f;
    for (auto& x : bo) x = nd(rng);
    for (auto& x : inj) x = nd(rng);
    float* dR = dalloc<float>(R.size());
    float* dbo = dalloc<float>(bo.size());
    float* dinj = dalloc<float>(inj.size());
    up(dbo, bo);
    up(dinj, inj);

    // ---- 1. project, no pending write
    std::printf("project\n");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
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
                // s = 2 reflects the component: h.v -> -h.v
                worst_dot = std::fmax(worst_dot, std::fabs(after + dot));
            }
        std::printf("    max |err| %.3g, max |h'.v + h.v| %.3g\n", worst, worst_dot);
        check(worst < 1e-4, "project matches h - s (h.v) v (s = 2)");
        check(worst_dot < 1e-3, "the component along v is reflected (s = 2)");
    }
    // s = 1 removes it
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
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
    // a negative s (a GLP file's negative alpha) keeps its sign: h - (-0.5)(h.v) v grows the component to 1.5 (h.v)
    s[(size_t) kLayer] = -0.5f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
    check(k::cvec().covers(kLayer), "a negative s steers its layer");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "project s=-0.5");
    {
        const auto got = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                double before = 0.0, after = 0.0;
                for (int64_t j = 0; j < N; ++j) {
                    before += (double) R[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                    after += (double) got[(size_t) (t * D + c * N + j)] * dir[(size_t) (kLayer * N + j)];
                }
                worst = std::fmax(worst, std::fabs(after - 1.5 * before));
            }
        std::printf("    max |h'.v - 1.5 h.v| %.3g\n", worst);
        check(worst < 1e-3, "s = -0.5 grows the component along v by half (the sign is kept)");
    }
    // s = 0 is no layer: not covered, so no kernel runs there
    s[(size_t) kLayer] = 0.0f;
    s[(size_t) kLayer + 1] = 1.0f;
    for (int64_t j = 0; j < N; ++j) dir[(size_t) ((kLayer + 1) * N + j)] = dir[(size_t) (kLayer * N + j)];
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;
    check(!k::cvec().covers(kLayer) && k::cvec().covers(kLayer + 1), "s = 0 leaves its layer unsteered (covers() is false)");
    s[(size_t) kLayer + 1] = 0.0f;
    for (int64_t j = 0; j < N; ++j) dir[(size_t) ((kLayer + 1) * N + j)] = 0.0f;
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, 0, 4, 44, N, HC, /*joint*/ false, err)) return 2;

    // ---- 4. a layer without a direction
    up(dR, R);
    k::cvec_apply(dR, kOff, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off layer");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "a layer without a direction is untouched");

    // ---- 3. switched off
    std::printf("switched off\n");
    k::cvec_set_enabled(false);
    check(!k::cvec_enabled(), "cvec_enabled() follows the switch");
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
    ck(cudaDeviceSynchronize(), "off");
    check(std::memcmp(down(dR, R.size()).data(), R.data(), R.size() * 4) == 0, "off, no pending write: R unchanged");
    {
        // the fused read's folded write, one token at a time, against the kernel's write-only pass
        std::vector<uint16_t> wd((size_t) (LR * D)), wu((size_t) (D * LR)), wi((size_t) (HC * D));
        std::vector<float> wn((size_t) D);
        auto bf = [&](float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) (u >> 16); };
        for (auto& x : wd) x = bf(nd(rng) * 0.02f);
        for (auto& x : wu) x = bf(nd(rng) * 0.02f);
        for (auto& x : wi) x = bf(nd(rng) * 0.02f);
        for (auto& x : wn) x = 1.0f + 0.1f * nd(rng);
        uint16_t* dwd = dalloc<uint16_t>(wd.size());
        uint16_t* dwu = dalloc<uint16_t>(wu.size());
        uint16_t* dwi = dalloc<uint16_t>(wi.size());
        float* dwn = dalloc<float>(wn.size());
        up(dwd, wd); up(dwu, wu); up(dwi, wi); up(dwn, wn);
        float* lo = dalloc<float>(LR);
        float* rs = dalloc<float>(HC);
        float* inj_out = dalloc<float>(HC);
        float* mixed = dalloc<float>(N);
        float* dF = dalloc<float>(R.size());
        up(dF, R);
        for (int64_t t = 0; t < T; ++t) {
            k::FusedGrArgs a;
            a.R = dF + t * D; a.R_out = dF + t * D; a.apply = true;
            a.bo_prev = dbo + t * N; a.inj_prev = dinj + t * HC;
            a.w_norm = dwn; a.w_down = dwd; a.w_up = dwu; a.w_inject = dwi;
            a.lo = lo; a.rs = rs; a.inject_out = inj_out; a.mixed = mixed;
            k::fused_gr_read(a, nullptr);
        }
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write only");
        const auto fused = down(dF, R.size()), mine = down(dR, R.size());
        check(std::memcmp(fused.data(), mine.data(), R.size() * 4) == 0,
              "off, pending write: bitwise the fused read's folded write");
        k::cvec_set_enabled(true);
        // on, with the write: the write, then the projection (reference from the fused result)
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "write+project");
        const auto both = down(dR, R.size());
        double worst = 0.0;
        for (int64_t t = 0; t < T; ++t)
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = fused.data() + t * D + c * N;
                const float* v = dir.data() + kLayer * N;
                double dot = 0.0;
                for (int64_t j = 0; j < N; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < N; ++j)
                    worst = std::fmax(worst, std::fabs(both[(size_t) (t * D + c * N + j)] - (h[j] - dot * v[j])));
            }
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "on, pending write: the write, then the projection");
    }

    // ---- 2. add
    std::printf("add\n");
    for (int64_t j = 0; j < N; ++j) dir[(size_t) (kLayer * N + j)] *= 0.1f;   // d = 0.1 v, s = 1
    s[(size_t) kLayer] = 1.0f;
    if (!k::cvec_upload(dir, s, /*add*/ 1, 4, 44, N, HC, /*joint*/ false, err)) return 2;
    up(dR, R);
    k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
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

    // ---- 5. a prompt split's stage on another card: cvec_replicate puts the tables there, and the per-request switch
    // reaches that card too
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
            float* dr = dalloc<float>(R.size());
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply on the stage's device");
            {
                const auto got = down(dr, R.size());
                bool same = true;
                for (size_t i = 0; i < R.size(); ++i)
                    same = same && got[i] == R[i] + dir[(size_t) (kLayer * N + i % (size_t) N)];
                check(same, "the stage's device applies the same add");
            }
            k::cvec_set_enabled(false);
            up(dr, R);
            k::cvec_apply(dr, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "apply off on the stage's device");
            check(std::memcmp(down(dr, R.size()).data(), R.data(), R.size() * 4) == 0,
                  "the switch reaches the stage's device (off: unchanged)");
            k::cvec_set_enabled(true);
            ck(cudaFree(dr), "free the stage device's buffer");
        }
        ck(cudaSetDevice(0), "back to the first device");
    }

    // ---- 6. the per-request switch: stock and steered requests in turn each get their own bits, whatever the request
    // before them asked for
    std::printf("per request\n");
    {
        k::cvec_set_enabled(true);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "steered");
        const auto steered = down(dR, R.size());
        for (const bool on : {true, false, true, false}) {
            k::cvec_set_enabled(on);
            up(dR, R);
            k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "per request");
            check(k::cvec_enabled() == on &&
                      std::memcmp(down(dR, R.size()).data(), on ? steered.data() : R.data(), R.size() * 4) == 0,
                  on ? "cvec=1: steered, bitwise what the last steered request got"
                     : "cvec=0: the stock model, bitwise unchanged");
        }
        k::cvec_set_enabled(true);
    }

    // ---- 7. joint: one direction over a token's hc streams (stream-major), one dot product for the whole token
    std::printf("joint\n");
    {
        std::vector<float> jdir((size_t) (L * D), 0.0f), js((size_t) L, 0.0f);
        double nrm = 0.0;
        for (int64_t j = 0; j < D; ++j) { const float x = nd(rng); jdir[(size_t) (kLayer * D + j)] = x; nrm += (double) x * x; }
        nrm = std::sqrt(nrm);
        for (int64_t j = 0; j < D; ++j) jdir[(size_t) (kLayer * D + j)] = (float) (jdir[(size_t) (kLayer * D + j)] / nrm);
        js[(size_t) kLayer] = 1.0f;
        check(!k::cvec_upload(jdir, js, 0, 4, 44, N, HC, /*joint*/ false, err), "a joint table is refused as per-stream");
        if (!k::cvec_upload(jdir, js, 0, 4, 44, N, HC, /*joint*/ true, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 2; }
        const float* v = jdir.data() + kLayer * D;
        auto project_ref = [&](const std::vector<float>& from, const std::vector<float>& got, double& worst, double& left) {
            worst = left = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                const float* h = from.data() + t * D;
                double dot = 0.0, after = 0.0;
                for (int64_t j = 0; j < D; ++j) dot += (double) h[j] * v[j];
                for (int64_t j = 0; j < D; ++j) {
                    const double g = got[(size_t) (t * D + j)];
                    worst = std::fmax(worst, std::fabs(g - (h[j] - dot * v[j])));
                    after += g * v[j];
                }
                left = std::fmax(left, std::fabs(after));
            }
        };
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "joint project");
        double worst = 0.0, left = 0.0;
        project_ref(R, down(dR, R.size()), worst, left);
        std::printf("    max |err| %.3g, max |h'.v| %.3g\n", worst, left);
        check(worst < 1e-4, "joint project matches h - (h.v) v over the token's streams");
        check(left < 1e-3, "joint project removes the component along v");
        // a token's result does not depend on the window: each token alone is bitwise its row of the 5-token call
        {
            const auto all = down(dR, R.size());
            bool same = true;
            float* d1 = dalloc<float>((size_t) D);
            for (int64_t t = 0; t < T; ++t) {
                std::vector<float> one(R.begin() + t * D, R.begin() + (t + 1) * D);
                up(d1, one);
                k::cvec_apply(d1, kLayer, 1, D, nullptr, 0, nullptr, 0, false, nullptr);
                ck(cudaDeviceSynchronize(), "joint one token");
                same = same && std::memcmp(down(d1, (size_t) D).data(), all.data() + t * D, (size_t) D * 4) == 0;
            }
            ck(cudaFree(d1), "free");
            check(same, "joint: a token alone is bitwise its row of a wider window");
        }
        // per stream is not the same thing: the joint result differs from projecting each stream on its own piece
        {
            const auto got = down(dR, R.size());
            double diff = 0.0;
            for (int64_t c = 0; c < HC; ++c) {
                const float* h = R.data() + c * N;
                double pn = 0.0, dot = 0.0;
                for (int64_t j = 0; j < N; ++j) { pn += (double) v[c * N + j] * v[c * N + j]; dot += (double) h[j] * v[c * N + j]; }
                for (int64_t j = 0; j < N; ++j)
                    diff = std::fmax(diff, std::fabs(got[(size_t) (c * N + j)] - (h[j] - dot / pn * v[c * N + j])));
            }
            check(diff > 1e-2, "joint is not four per-stream projections");
        }
        // off with a pending write: bitwise the fused read's write (the per-stream kernel's, already checked above)
        k::cvec_set_enabled(false);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "joint off write");
        const auto written = down(dR, R.size());
        if (!k::cvec_upload(dir, s, 1, 4, 44, N, HC, /*joint*/ false, err)) return 2;
        k::cvec_set_enabled(false);
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "per-stream off write");
        check(std::memcmp(down(dR, R.size()).data(), written.data(), R.size() * 4) == 0,
              "joint, off, pending write: bitwise the per-stream kernel's (the fused read's) write");
        // on with the write: the write, then the joint projection
        if (!k::cvec_upload(jdir, js, 0, 4, 44, N, HC, /*joint*/ true, err)) return 2;
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, dbo, N, dinj, HC, true, nullptr);
        ck(cudaDeviceSynchronize(), "joint write+project");
        project_ref(written, down(dR, R.size()), worst, left);
        std::printf("    write + project: max |err| %.3g\n", worst);
        check(worst < 1e-4, "joint, pending write: the write, then the projection");
        // add: h + d over the token
        if (!k::cvec_upload(jdir, js, 1, 4, 44, N, HC, /*joint*/ true, err)) return 2;
        up(dR, R);
        k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
        ck(cudaDeviceSynchronize(), "joint add");
        {
            const auto got = down(dR, R.size());
            bool same = true;
            for (int64_t t = 0; t < T; ++t)
                for (int64_t j = 0; j < D; ++j) same = same && got[(size_t) (t * D + j)] == R[(size_t) (t * D + j)] + v[j];
            check(same, "joint add is h + d over the token (bitwise)");
        }
    }

    // ---- 8. BF16 rows: bitwise widen, steer in FP32, round to nearest even
    std::printf("bf16 rows\n");
    {
        auto rne = [](float x) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t) (u >> 16); };
        auto wide = [](uint16_t h) { const uint32_t u = (uint32_t) h << 16; float x; std::memcpy(&x, &u, 4); return x; };
        std::vector<uint16_t> Rh((size_t) (T * D));
        for (auto& h : Rh) h = rne(nd(rng) * 3.0f);
        std::vector<float> Rw(Rh.size());
        for (size_t i = 0; i < Rh.size(); ++i) Rw[i] = wide(Rh[i]);
        uint16_t* dRh = dalloc<uint16_t>(Rh.size());
        // per stream (the s = 1 projection), then joint
        std::vector<float> pdir((size_t) (L * N), 0.0f), ps((size_t) L, 0.0f);
        {
            double nrm = 0.0;
            for (int64_t j = 0; j < N; ++j) { const float x = nd(rng); pdir[(size_t) (kLayer * N + j)] = x; nrm += (double) x * x; }
            for (int64_t j = 0; j < N; ++j) pdir[(size_t) (kLayer * N + j)] = (float) (pdir[(size_t) (kLayer * N + j)] / std::sqrt(nrm));
            ps[(size_t) kLayer] = 1.0f;
        }
        std::vector<float> jdir((size_t) (L * D), 0.0f), js((size_t) L, 0.0f);
        {
            double nrm = 0.0;
            for (int64_t j = 0; j < D; ++j) { const float x = nd(rng); jdir[(size_t) (kLayer * D + j)] = x; nrm += (double) x * x; }
            for (int64_t j = 0; j < D; ++j) jdir[(size_t) (kLayer * D + j)] = (float) (jdir[(size_t) (kLayer * D + j)] / std::sqrt(nrm));
            js[(size_t) kLayer] = 1.0f;
        }
        for (const bool joint : {false, true}) {
            if (!k::cvec_upload(joint ? jdir : pdir, joint ? js : ps, 0, 4, 44, N, HC, joint, err)) return 2;
            up(dR, Rw);
            k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
            ck(cudaDeviceSynchronize(), "fp32 reference");
            const auto ref = down(dR, Rw.size());
            up(dRh, Rh);
            k::cvec_apply_bf16(dRh, kLayer, T, D, nullptr);
            ck(cudaDeviceSynchronize(), "bf16");
            const auto got = down(dRh, Rh.size());
            bool same = true;
            for (size_t i = 0; i < Rh.size(); ++i) same = same && got[i] == rne(ref[i]);
            check(same, joint ? "bf16 joint: bitwise widen, steer, round to nearest even" : "bf16 per stream: bitwise widen, steer, round to nearest even");
            // a token alone is bitwise its row of the wider window
            bool alone = true;
            uint16_t* d1 = dalloc<uint16_t>((size_t) D);
            for (int64_t t = 0; t < T; ++t) {
                std::vector<uint16_t> one(Rh.begin() + t * D, Rh.begin() + (t + 1) * D);
                up(d1, one);
                k::cvec_apply_bf16(d1, kLayer, 1, D, nullptr);
                ck(cudaDeviceSynchronize(), "bf16 one token");
                alone = alone && std::memcmp(down(d1, (size_t) D).data(), got.data() + t * D, (size_t) D * 2) == 0;
            }
            ck(cudaFree(d1), "free");
            check(alone, joint ? "bf16 joint: a token alone is bitwise its row of a wider window" : "bf16 per stream: a token alone is bitwise its row of a wider window");
            // switched off: the BF16 rows are untouched
            k::cvec_set_enabled(false);
            up(dRh, Rh);
            k::cvec_apply_bf16(dRh, kLayer, T, D, nullptr);
            ck(cudaDeviceSynchronize(), "bf16 off");
            check(std::memcmp(down(dRh, Rh.size()).data(), Rh.data(), Rh.size() * 2) == 0, joint ? "bf16 joint, off: rows unchanged" : "bf16 per stream, off: rows unchanged");
            k::cvec_set_enabled(true);
        }
        // a negative scale (a GLP file's negative alpha) and add mode keep the same bitwise rule
        for (const int mode : {0, 1})
            for (const bool joint : {false, true}) {
                std::vector<float> dv = joint ? jdir : pdir, sv = joint ? js : ps;
                if (mode == 0) sv[(size_t) kLayer] = -0.75f;
                else for (float& x : dv) x *= 0.5f;   // add: h + d
                if (!k::cvec_upload(dv, sv, mode, 4, 44, N, HC, joint, err)) return 2;
                up(dR, Rw);
                k::cvec_apply(dR, kLayer, T, D, nullptr, 0, nullptr, 0, false, nullptr);
                ck(cudaDeviceSynchronize(), "fp32 reference");
                const auto ref = down(dR, Rw.size());
                up(dRh, Rh);
                k::cvec_apply_bf16(dRh, kLayer, T, D, nullptr);
                ck(cudaDeviceSynchronize(), "bf16");
                const auto got = down(dRh, Rh.size());
                bool same = true;
                for (size_t i = 0; i < Rh.size(); ++i) same = same && got[i] == rne(ref[i]);
                const std::string what = std::string("bf16 ") + (joint ? "joint" : "per stream") +
                                         (mode == 0 ? ", s = -0.75" : ", add") + ": bitwise widen, steer, round to nearest even";
                check(same, what.c_str());
            }
        ck(cudaFree(dRh), "free");
    }

    std::printf(g_fail ? "cvec_parity: %d FAILED\n" : "cvec_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
