// src/models/mistral5/kernels/gate_norm_parity.hpp - a decode window's gated group norm and the output projection behind it,
// launched as programmatic dependents.
#pragma once

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5::kernel_test {

// The projection may start while the norm runs, so the codes between them are poisoned before each run: a read ahead of
// the norm's end changes the bits. Direct and as a replayed graph, the last rows of the plain launches' window give the same
// bits in a window of their own.
inline bool test_gate_norm_projection() {
    namespace bk = basalt::kernels;
    const GdpShape s;
    constexpr int R = kRows, E = 3072, kRuns = 64, kChain = 200;
    const int W = s.out_cols();
    float *x = dev(seeded_uniform((size_t) R * W, -1, 1, 51)), *gate = dev(seeded_uniform((size_t) R * W, -2, 2, 52));
    float *norm = dev(seeded_uniform(W, 0.5f, 1.5f, 53)), *y = zeros<float>((size_t) R * E);
    std::vector<uint8_t> mx((size_t) E * (W / 128) * 132);   // finite E4M3 codes behind each 128 values' four scales
    Rng rng(54);
    for (size_t i = 0; i < mx.size(); ++i) mx[i] = i % 132 < 4 ? (uint8_t) (120 + rng.next() % 8) : (uint8_t) (rng.next() & 0xF7);
    uint8_t* w = dev(mx);
    const size_t code_bytes = (size_t) R * (W / 32) * 36;
    uint8_t* codes = zeros<uint8_t>(code_bytes);
    // Finish the default stream's uploads and zero fills before the nonblocking stream writes the reference codes.
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) throw std::runtime_error("gate norm input setup");
    cudaStream_t st;
    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    const auto pair = [&](int rows) {
        const size_t first = (size_t) (R - rows) * W;
        gdp_gate_norm(x + first, gate + first, W, norm, 1e-5f, rows, s, nullptr, codes, GdpCodes::Q8_1, st);
        bk::native_mxfp8_mmvq(w, codes, y, W, E, rows, st);
    };
    const auto take = [&](int rows) {
        cudaStreamSynchronize(st);
        ck("gate norm and projection");
        return host(y, (size_t) rows * E);
    };
    pair(R);
    const std::vector<float> plain = take(R);
    bool ok = std::all_of(plain.begin(), plain.end(), [](float v) { return std::isfinite(v); });
    struct Replay {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~Replay() { cudaGraphExecDestroy(exec), cudaGraphDestroy(graph); }
    };
    const auto capture = [&](Replay& g, int rows, int pairs) {
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        {
            const bk::PdlScope pdl(true, true);
            for (int i = 0; i < pairs; ++i) pair(rows);
        }
        cudaStreamEndCapture(st, &g.graph);
        cudaGraphInstantiate(&g.exec, g.graph, nullptr, nullptr, 0);
        ck("capture");
    };
    for (const int rows : {1, 2, 3, 4, R}) {
        Replay one, chain;
        capture(one, rows, 1);
        capture(chain, rows, kChain);   // timed back to back, so a launch and a wait of the host's are not the pair's
        int direct_bad = 0, replay_bad = 0;
        for (int i = 0; i < 2 * kRuns; ++i) {
            cudaMemsetAsync(codes, 0x55, code_bytes, st);
            if (i < kRuns) {
                const bk::PdlScope pdl(true, true);
                pair(rows);
            } else {
                cudaGraphLaunch(one.exec, st);
            }
            const std::vector<float> got = take(rows);
            (i < kRuns ? direct_bad : replay_bad) +=
                std::memcmp(got.data(), plain.data() + (size_t) (R - rows) * E, got.size() * sizeof(float)) != 0;
        }
        const double us = time_us([&] { cudaGraphLaunch(chain.exec, st); cudaStreamSynchronize(st); }, 100) / kChain;
        std::printf("bench gate norm + projection T%d %.3f us %.1f GB/s; %d of %d direct and %d of %d replayed runs differ from "
                    "the plain launches\n", rows, us, (double) mx.size() / (us * 1000.), direct_bad, kRuns, replay_bad, kRuns);
        ok &= direct_bad + replay_bad == 0;
    }
    cudaStreamDestroy(st);
    cudaFree(x), cudaFree(gate), cudaFree(norm), cudaFree(y), cudaFree(w), cudaFree(codes);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
