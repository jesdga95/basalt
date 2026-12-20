// Exercise the mapped payload at the instant the host sees a ring, before any stream synchronization.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using namespace basalt::models::mistral5;
constexpr int rows = 2, k = 10, pairs = rows * k, layers = 32;

template <int width>
struct Visit {
    MoeBell bell;
    int32_t ids[pairs];
    float x[rows * width];
    float result[pairs * width];
};

void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int width>
int run(int rounds) {
    using Buffer = Visit<width>;
    Buffer* host = nullptr;
    Buffer* mapped = nullptr;
    check(cudaHostAlloc(&host, sizeof(Buffer), cudaHostAllocMapped));
    *host = {};
    check(cudaHostGetDevicePointer(&mapped, host, 0));
    int32_t* ids = nullptr;
    uint8_t* peer = nullptr;
    float *x = nullptr, *out = nullptr;
    uint32_t* seq = nullptr;
    unsigned long long* tab = nullptr;
    std::vector<int32_t> choices(layers * pairs);
    std::vector<float> inputs(layers * rows * width);
    std::iota(choices.begin(), choices.end(), 0);
    // Odd layers route the first choice of each row directly to a peer.
    std::vector<uint8_t> mask(choices.size());
    for (size_t i = 0; i < mask.size(); i += k) mask[i] = 1;
    check(cudaMalloc(&peer, mask.size()));
    check(cudaMemcpy(peer, mask.data(), mask.size(), cudaMemcpyHostToDevice));
    std::iota(inputs.begin(), inputs.end(), 1.0f);
    check(cudaMalloc(&ids, choices.size() * sizeof(*ids)));
    check(cudaMalloc(&x, inputs.size() * sizeof(*x)));
    check(cudaMalloc(&out, pairs * width * sizeof(*out)));
    check(cudaMalloc(&tab, choices.size() * sizeof(*tab)));
    check(cudaMalloc(&seq, sizeof(*seq)));
    check(cudaMemset(seq, 0, sizeof(*seq)));
    check(cudaMemset(tab, 0, choices.size() * sizeof(*tab)));
    check(cudaMemcpy(ids, choices.data(), choices.size() * sizeof(*ids), cudaMemcpyHostToDevice));
    check(cudaMemcpy(x, inputs.data(), inputs.size() * sizeof(*x), cudaMemcpyHostToDevice));

    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamCreate(&stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < layers; ++l) {
        moe_ring(ids + l * pairs, rows, k, tab, x + l * rows * width, width, l, mapped->x, mapped->ids,
                 &mapped->bell, seq, stream, false, l % 2 ? peer : nullptr);
        moe_merge(ids + l * pairs, rows, k, tab, mapped->result, out, width, &mapped->bell, seq, stream);
    }
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&exec, graph, 0));
    std::atomic_ref<uint32_t> ring(host->bell.ring), done(host->bell.done), ticket(host->bell.ticket);
    uint32_t visits = 0;
    const auto start = std::chrono::steady_clock::now();
    for (int round = 0; round < rounds; ++round) {
        check(cudaGraphLaunch(exec, stream));
        for (int l = 0; l < layers; ++l) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            uint32_t word;
            while (!(word = ring.load(std::memory_order_acquire)) && std::chrono::steady_clock::now() < deadline) {}
            ++visits;
            bool ok = word == (1u | (uint32_t) l << 8 | (uint32_t) rows << 16) &&
                      ticket.load(std::memory_order_relaxed) == visits;
            for (int i = 0; word && i < pairs; ++i) {
                const int expected = l % 2 && i % k == 0 ? -1 : l * pairs + i;
                ok &= std::atomic_ref<int32_t>(host->ids[i]).load(std::memory_order_relaxed) == expected;
            }
            for (int i = 0; word && i < rows * width; ++i) ok &= host->x[i] == inputs[l * rows * width + i];
            if (!ok) {
                std::atomic_ref<uint32_t>(host->bell.abort).store(1, std::memory_order_release);
                std::printf("FAIL visit %u layer %d ring %u\n", visits, l, word);
                check(cudaStreamSynchronize(stream));
                return 1;
            }
            ring.store(0, std::memory_order_relaxed);
            done.store(visits, std::memory_order_release);
        }
    }
    check(cudaStreamSynchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    std::printf("mistral5 ring width %d: %u visits, %.3f us/visit including host check and merge\n", width, visits, us / visits);
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
    check(cudaFree(seq));
    check(cudaFree(tab));
    check(cudaFree(out));
    check(cudaFree(x));
    check(cudaFree(ids));
    check(cudaFree(peer));
    check(cudaFreeHost(host));
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--stress") return run<512>(327680);
    if (argc != 1) return 2;
    if (run<512>(1024)) return 1;
    return run<768>(1024);
}
