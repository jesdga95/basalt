// tests/kernels/adapter_bench.cpp - what one adapter launch costs inside a captured graph, on Qwen4-35B-A3B's widths.
// Each figure is the replay of one graph of 64 launches in a row on one stream, over 64.
#include "basalt/kernels/adapter.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

namespace ka = basalt::kernels::adapter;

namespace {

constexpr int kLaunches = 64;

void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "adapter_bench: %s\n", cudaGetErrorString(e)); std::exit(2); }
}

/// Zeroed device memory: the bench measures time, the parity test values.
template <class T> T* zeros(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)));
    ck(cudaMemset(p, 0, n * sizeof(T)));
    return p;
}

double replay_us(cudaStream_t s, const std::function<void(int)>& launch) {
    cudaGraph_t g;
    cudaGraphExec_t x;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kLaunches; ++i) launch(i);
    ck(cudaStreamEndCapture(s, &g));
    ck(cudaGraphInstantiate(&x, g, 0));
    for (int i = 0; i < 3; ++i) ck(cudaGraphLaunch(x, s));
    ck(cudaStreamSynchronize(s));
    std::vector<double> t;
    double sum = 0;
    while (t.size() < 5 || (t.size() < 200 && sum < 60e3)) {   // at most about 60 ms a figure
        const auto a = std::chrono::steady_clock::now();
        ck(cudaGraphLaunch(x, s));
        ck(cudaStreamSynchronize(s));
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        sum += t.back();
    }
    std::nth_element(t.begin(), t.begin() + (long) t.size() / 2, t.end());
    ck(cudaGraphExecDestroy(x));
    ck(cudaGraphDestroy(g));
    return t[t.size() / 2] / kLaunches;
}

struct Shape { const char* name; int in; std::vector<int> out; bool residual = false; };

}  // namespace

int main() {
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, us a launch in a graph of %d (plain / programmatic)\n", prop.name, kLaunches);
    cudaStream_t s;
    ck(cudaStreamCreate(&s));
    const Shape shapes[] = {{"q+k+v", 2048, {8192, 512, 512}}, {"qkv+z+a+b", 2048, {8192, 4096, 32, 32}},
                            {"attention or DeltaNet out", 4096, {2048}}, {"shared gate+up", 2048, {512, 512}},
                            {"shared down", 512, {2048}}, {"head", 2048, {262144}},
                            {"residual, 4 streams", 2048, {2048}, true}};
    const int rows[] = {1, 8, 32};
    constexpr int kSets = 8;                 // distinct factors, so the launches of a graph do not all read the same lines
    constexpr size_t room = (size_t) 128 * (2048 + 262144) * 2;
    float* x = zeros<float>((size_t) 128 * 8192);
    float* y = zeros<float>((size_t) 128 * 262144);
    float* factors = zeros<float>(room);
    int32_t* map = zeros<int32_t>(128);
    float* scratch = zeros<float>(ka::scratch_floats(ka::kMaxDests, 4096, 128));
    auto* table = zeros<ka::Factors>(kSets * ka::kMaxDests);
    const int32_t base[128] = {-1, -1, -1, -1, -1, -1, -1, -1, -1};   // rows of the base model alone: the launch's own cost
    ck(cudaMemcpy(map, base, sizeof base, cudaMemcpyHostToDevice));
    const ka::Dest none{table, y, 2048, 2048};
    const double floor_us = replay_us(s, [&](int) { ka::window(x, ka::Num::F32, 2048, 2048, &none, 1, ka::Num::F32, 1, {map, 1, 0}, {scratch, 8}, s); });
    ck(cudaMemset(map, 0, 128 * 4));
    std::printf("a launch that finds nothing to do: %.2f\n", floor_us);
    std::printf("%-28s %5s", "place", "rank");
    for (int r : rows) std::printf("   %8d rows", r);
    std::printf("\n");
    for (const Shape& sh : shapes)
        for (int rank : {1, 2, 8, 16, 17, 64, 96, 128}) {
            if (sh.residual != (rank == 1)) continue;
            std::vector<ka::Factors> t(kSets * ka::kMaxDests);
            size_t at = 0;
            for (int k = 0; k < kSets; ++k)
                for (size_t d = 0; d < sh.out.size(); ++d) {
                    const size_t need = (size_t) rank * (sh.in + sh.out[d]);
                    if (at + need > room) at = 0;
                    ka::Factors& f = t[k * ka::kMaxDests + d];
                    f.a = factors + at;
                    f.b = factors + at + (size_t) rank * sh.in;
                    f.rank = rank;
                    f.scale = 1.0f;
                    at += need;
                }
            ck(cudaMemcpy(table, t.data(), t.size() * sizeof t[0], cudaMemcpyHostToDevice));
            std::printf("%-28s %5d", sh.name, rank);
            for (int n : rows) {
                const int div = sh.residual ? 4 : 1, m = n * div;
                double us[2];
                for (int pdl = 0; pdl < 2; ++pdl)
                    us[pdl] = replay_us(s, [&](int i) {
                        ka::Dest d[ka::kMaxDests];
                        size_t col = 0;
                        for (size_t k = 0; k < sh.out.size(); ++k) {
                            d[k] = {table + (i % kSets) * ka::kMaxDests + k, sh.residual ? x : y + col, sh.out[k], sh.out[k]};
                            col += (size_t) m * sh.out[k];
                        }
                        basalt::kernels::PdlScope scope(pdl != 0);
                        ka::window(x, ka::Num::F32, sh.in, sh.in, d, (int) sh.out.size(), ka::Num::F32, m, {map, div, 0}, {scratch, rank}, s);
                    });
                std::printf("   %5.2f / %5.2f", us[0], us[1]);
            }
            std::printf("\n");
        }

    // a prompt chunk: us for 4096 rows, and the FP32 multiply-adds a second that is
    constexpr int kChunk = 4096;
    float* cx = zeros<float>((size_t) kChunk * 4096);
    float* cy = zeros<float>((size_t) kChunk * 12352);
    std::printf("\n%-28s %5s   %8s   %8s   %s\n", "prompt chunk of 4096 rows", "rank", "us, F32 y", "BF16 y", "T multiply-adds/s");
    for (const Shape& sh : shapes) {
        if (sh.residual || sh.out[0] > 8192) continue;
        for (int rank : {2, 8, 16, 64}) {
            ka::Factors t[ka::kMaxDests];
            ka::Dest d[ka::kMaxDests];
            size_t at = 0, col = 0;
            double work = 0;
            for (size_t k = 0; k < sh.out.size(); ++k) {
                t[k].a = factors + at;
                t[k].b = factors + at + (size_t) rank * sh.in;
                t[k].rank = rank;
                t[k].scale = 1.0f;
                at += (size_t) rank * (sh.in + sh.out[k]);
                d[k] = {table + k, cy + col, sh.out[k], sh.out[k]};
                col += (size_t) kChunk * sh.out[k];
                work += (double) kChunk * rank * (sh.in + sh.out[k]);
            }
            ck(cudaMemcpy(table, t, sizeof t, cudaMemcpyHostToDevice));
            double us[2];
            for (const ka::Num y_num : {ka::Num::F32, ka::Num::BF16}) us[y_num != ka::Num::F32] = replay_us(s, [&](int) { ka::chunk(cx, ka::Num::F32, sh.in, sh.in, d, (int) sh.out.size(), y_num, kChunk, {scratch, rank}, s); });
            std::printf("%-28s %5d   %8.1f   %8.1f   %.1f\n", sh.name, rank, us[0], us[1], work / us[1] * 1e-6);
        }
    }

    // routed experts, rank 2 as published: a window's rows of 8 picks, 256 experts of 512 > 2048, all on this card
    constexpr int kIn = 512, kOut = 2048, kExperts = 256, kUsed = 8;
    std::printf("\n%-28s %5s", "routed experts' down", "rank");
    for (int r : rows) std::printf("   %8d rows", r);
    std::printf("   chunk of 4096\n");
    for (int rank : {1, 2, 8}) {
        ka::Factors f;
        f.a = factors;
        f.b = factors + (size_t) kExperts * rank * kIn;
        f.rank = rank;
        f.scale = 1.0f;
        ck(cudaMemcpy(table, &f, sizeof f, cudaMemcpyHostToDevice));
        std::printf("%-28s %5d", "", rank);
        for (int n : rows) {
            const int pairs = n * kUsed;
            std::vector<int32_t> ids((size_t) pairs), dst((size_t) pairs), start{0, pairs}, groups{1};
            for (int i = 0; i < pairs; ++i) { ids[(size_t) i] = (i * 37) % kExperts; dst[(size_t) i] = i; }
            int32_t* plan = zeros<int32_t>((size_t) pairs * 2 + 3);
            ck(cudaMemcpy(plan, ids.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(plan + pairs, dst.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(plan + 2 * pairs, start.data(), 8, cudaMemcpyHostToDevice));
            ck(cudaMemcpy(plan + 2 * pairs + 2, groups.data(), 4, cudaMemcpyHostToDevice));
            const ka::WindowExperts w{plan + 2 * pairs, plan + 2 * pairs + 2, plan + pairs, plan, pairs, kUsed, kExperts};
            std::printf("   %13.2f", replay_us(s, [&](int) { ka::window_experts(table, {map, 1, 0}, w, cx, ka::Num::F16, true, kIn, cy, kOut, s); }));
            ck(cudaFree(plan));
        }
        // the chunk's 4096 x 8 rows over all experts, 128 to a launch
        std::vector<int32_t> bounds;
        for (int e = 0; e <= kExperts; ++e) bounds.push_back(e * (kChunk * kUsed / kExperts));
        int32_t* db = zeros<int32_t>(bounds.size());
        float* down = zeros<float>((size_t) kChunk * kUsed * kOut);
        ck(cudaMemcpy(db, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
        const double us = replay_us(s, [&](int i) {
            const int e0 = i % 2 * 128;
            ka::ChunkExperts c;
            c.n = 128;
            c.rows = bounds[(size_t) e0 + 128] - bounds[(size_t) e0];
            c.bounds = db + e0;
            for (int e = 0; e < 128; ++e) c.expert[e] = e0 + e;
            ka::chunk_experts(f, c, cx, ka::Num::F16, kIn, down, ka::Num::F32, kOut, s);
        });
        std::printf("   %13.1f\n", us * 2);
        ck(cudaFree(db));
        ck(cudaFree(down));
    }
    return 0;
}
