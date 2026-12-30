// The single-card plan and its ring. Compare group order and offsets to a serial host
// implementation and the separate publication to the combined launch, including misses.
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using namespace basalt::kernels;
constexpr int K = 8, N = 2048, E = 256, T = 64, Q = N / 32 * 36;
void check(bool ok, int line) {
    if (!ok) { std::fprintf(stderr, "linear route check failed at %d\n", line); std::exit(1); }
}
#define REQUIRE(x) check((x), __LINE__)
#define GPU(x) REQUIRE((x) == cudaSuccess)
struct Store {
    std::vector<void*> gpu, host;
    template<class A> A* device(size_t n) {
        A* p = nullptr;
        GPU(cudaMalloc(&p, n * sizeof(A)));
        gpu.push_back(p);
        GPU(cudaMemset(p, 0, n * sizeof(A)));
        return p;
    }
    template<class A> A* mapped(A*& dev, size_t n) {
        A* cpu = nullptr;
        GPU(cudaHostAlloc(&cpu, n * sizeof(A), cudaHostAllocMapped));
        host.push_back(cpu);
        GPU(cudaHostGetDevicePointer(&dev, cpu, 0));
        return cpu;
    }
    ~Store() {
        for (void* p : host) cudaFreeHost(p);
        for (void* p : gpu) cudaFree(p);
    }
};
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) return 77;
    std::mt19937 rng(325);
    Store mem;
    DmRouteArgs a;
    auto* ids = mem.device<int32_t>(T * K);
    auto* res = mem.device<int32_t>(E);
    auto* x = mem.device<float>(T * N);
    auto* ring = mem.mapped(a.ring_m, 1);
    auto* floats = mem.mapped(a.x_m, T * N);
    auto* host = mem.mapped(a.host_seq_m, 1);
    auto* peer = mem.mapped(a.peer_seq_m, 1);
    uint8_t* device_bytes = nullptr;
    auto* bytes = mem.mapped(device_bytes, T * Q);
    a.xq_m = device_bytes;
    a.xq = mem.device<uint8_t>(T * Q);
    a.xq_pub = mem.device<uint8_t>(T * Q);
    a.ctr = mem.device<unsigned>(1);
    a.plan = mem.device<DmPlan>(1);
    a.x = x;
    a.ids = ids;
    a.res0 = res;
    a.n_expert = E;
    a.n_embd = N;
    a.k = K;
    a.blob = 256;
    a.cache_base = mem.device<uint8_t>(E * a.blob);
    std::vector<float> xx(T * N);
    for (auto& v : xx) v = (int(rng() % 2001) - 1000) * 0.003f;
    GPU(cudaMemcpy(x, xx.data(), xx.size() * sizeof(float), cudaMemcpyHostToDevice));
    int passed = 0;
    for (int rows : {1, 2, 3, 5, 7, 8, 16, 32, 64}) {
        for (int pattern = 0; pattern < 10; ++pattern) {
            const int entries = rows * K;
            std::vector<int32_t> route(entries), slots(E), tier(entries);
            std::vector<int> order, experts(E);
            std::vector<std::vector<int>> members(E);
            std::iota(experts.begin(), experts.end(), 0);
            for (int e = 0; e < E; ++e)
                slots[e] = pattern == 1 || (pattern >= 4 && rng() % 5 == 0) ? -1 : E - 1 - e;
            for (int t = 0; t < rows; ++t) {
                std::shuffle(experts.begin(), experts.end(), rng);
                for (int j = 0; j < K; ++j) {
                    int i = t * K + j;
                    int e = pattern == 2 ? j : pattern == 3 ? i % E : experts[j];
                    if (pattern == 4 && j == 3) e = -1;
                    if (pattern == 5 && j == 4) e = E;
                    if (pattern == 6 && j == 5) e = route[t * K];
                    route[i] = e;
                    bool hit = e >= 0 && e < E && slots[e] >= 0;
                    for (int k = t * K; k < i; ++k) hit &= route[k] != e;
                    tier[i] = hit ? 0 : -1;
                    if (!hit) continue;
                    if (members[e].empty()) order.push_back(e);
                    members[e].push_back(i);
                }
            }
            GPU(cudaMemcpy(ids, route.data(), entries * 4, cudaMemcpyHostToDevice));
            GPU(cudaMemcpy(res, slots.data(), E * 4, cudaMemcpyHostToDevice));
            a.n_tok = rows;
            a.layer = pattern;
            a.ring = pattern + 1;
            a.mode = 0;
            a.rows = true;
            dec_moe_route(a, nullptr);
            GPU(cudaDeviceSynchronize());
            std::vector<uint8_t> old(bytes, bytes + rows * Q);
            std::fill_n(floats, rows * N, -8.0f);
            std::memset(bytes, 0xaa, rows * Q);
            *host = *peer = 0;
            *ring = DmRing{};
            GPU(cudaMemset(a.plan, 0xaa, sizeof(DmPlan)));
            a.mode = 1;
            dec_moe_route(a, nullptr);
            a.mode = 2;
            a.rows = pattern != 7;
            dec_moe_route(a, nullptr);
            GPU(cudaDeviceSynchronize());
            DmPlan plan;
            GPU(cudaMemcpy(&plan, a.plan, sizeof(plan), cudaMemcpyDeviceToHost));
            REQUIRE(*host == a.ring && *peer == (a.ring | ((unsigned) rows << 16) | ((unsigned) a.rows << 29)));
            REQUIRE(ring->n_tok == rows && ring->layer == pattern);
            REQUIRE(!a.rows || std::equal(old.begin(), old.end(), bytes));
            REQUIRE(std::equal(route.begin(), route.end(), ring->ids));
            REQUIRE(std::equal(tier.begin(), tier.end(), ring->kind));
            REQUIRE(std::equal(tier.begin(), tier.end(), plan.kind));
            for (int t = 0; t < rows; ++t) {
                const bool send = rows < 64 ? ring->n_cpu > 0 :
                                  std::count(tier.begin() + t * K, tier.begin() + (t + 1) * K, -1) > 0;
                for (int j = t * N; j < (t + 1) * N; ++j)
                    REQUIRE(floats[j] == (send ? xx[j] : -8.0f));
            }
            int n = 0, g = 0;
            for (int e : order) {
                REQUIRE(plan.start[g] == n);
                REQUIRE(plan.ptr[g] == (uintptr_t) a.cache_base + slots[e] * a.blob);
                for (int i : members[e]) {
                    REQUIRE(plan.dst[n] == i && plan.tok[n] == i / K);
                    ++n;
                }
                ++g;
            }
            REQUIRE(plan.start[g] == n && plan.counts[0] == g && plan.counts[1] == n);
            REQUIRE(!plan.counts[2] && plan.counts[3] == entries - n);
            REQUIRE(ring->n_vram == n && !ring->n_peer && ring->n_cpu == entries - n);
            if (rows == 64 && pattern == 8) {
                const auto micros = [&](int mode) {
                    cudaEvent_t begin{}, end{};
                    GPU(cudaEventCreate(&begin));
                    GPU(cudaEventCreate(&end));
                    a.mode = mode;
                    a.xq = nullptr;
                    GPU(cudaEventRecord(begin));
                    for (int run = 0; run < 50; ++run) dec_moe_route(a, nullptr);
                    GPU(cudaEventRecord(end));
                    GPU(cudaEventSynchronize(end));
                    float ms = 0;
                    GPU(cudaEventElapsedTime(&ms, begin, end));
                    GPU(cudaEventDestroy(end));
                    GPU(cudaEventDestroy(begin));
                    return ms * 20.0;
                };
                auto* saved = a.xq;
                const double plan_us = micros(1), publish_us = micros(2);
                a.xq = saved;
                int missed = 0;
                for (int t = 0; t < T; ++t)
                    missed += std::count(tier.begin() + t * K, tier.begin() + (t + 1) * K, -1) != 0;
                const double bytes_mapped = sizeof(DmRing) + missed * N * sizeof(float) + rows * Q;
                std::printf("64 rows: plan %.2f us (%.1f M entries/s), %d CPU rows, publish %.2f us (%.2f GB/s mapped)\n",
                            plan_us, entries / plan_us, missed, publish_us, bytes_mapped / (1000 * publish_us));
            }
            ++passed;
        }
    }
    std::printf("linear route: %d serial CPU plans and split GPU publications checked\n", passed);
    return 0;
}
