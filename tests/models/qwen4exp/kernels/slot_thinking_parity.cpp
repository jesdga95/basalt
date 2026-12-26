// tests/models/qwen4exp/kernels/slot_thinking_parity.cpp - two slots, one greedy and one with a thinking temperature,
// drawn on the card by the engine's own row draw (slot_draws.hpp) from given logits, no model: the greedy slot keeps its
// row's largest logit at every position.
#include "basalt/models/qwen4exp/decode/slot_draws.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::kernels::SamplerParams;

int main() {
    constexpr int V = 4096, kPositions = 64, kBest = 1234;
    std::vector<float> host((size_t) 2 * V);
    for (int i = 0; i < 2 * V; ++i) host[(size_t) i] = 0.001f * (float) (i % V % 97);
    for (int row = 0; row < 2; ++row)
        for (int k = 0; k < 8; ++k) host[(size_t) (row * V + kBest + k)] = 20.0f - 0.05f * (float) k;   // eight close picks
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("slot_thinking_parity: SKIP no CUDA device\n");
        return 77;
    }
    float* logits = nullptr;
    int* out = nullptr;
    cudaStream_t stream = nullptr;
    if (cudaMalloc((void**) &logits, host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &out, 2 * sizeof(int)) != cudaSuccess || cudaStreamCreate(&stream) != cudaSuccess ||
        cudaMemcpy(logits, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("slot_thinking_parity: FAIL no device memory\n");
        return 1;
    }
    SamplerParams greedy, thinking;
    greedy.greedy = true;
    greedy.temperature = 0.0f;
    thinking.temperature = 0.4f;
    thinking.think_temperature = 1.0f;
    thinking.think_close_id = 7;
    int bad = 0, sampled = 0;
    for (int g = 0; g < 2; ++g) {   // the greedy slot set first, then last
        std::vector<SamplerParams> slots(2);
        for (int i = 0; i < 2; ++i) basalt::models::qwen4exp::set_slot_params(slots, i, i == g ? greedy : thinking);
        for (int pos = 0; pos < kPositions; ++pos) {
            int pick[2] = {kBest, kBest};   // the window's greedy picks, as the engine records them
            for (SamplerParams& sp : slots) sp.counter = (uint64_t) pos;
            if (cudaMemcpy(out, pick, sizeof pick, cudaMemcpyHostToDevice) != cudaSuccess ||
                !basalt::models::qwen4exp::draw_slot_rows(logits, V, slots, nullptr, 0, out, stream)) {
                std::printf("slot_thinking_parity: FAIL nothing was drawn\n");
                return 1;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess || cudaMemcpy(pick, out, sizeof pick, cudaMemcpyDeviceToHost) != cudaSuccess) {
                std::printf("slot_thinking_parity: FAIL the draw failed\n");
                return 1;
            }
            bad += pick[g] != kBest;
            sampled += pick[1 - g] != kBest;
        }
    }
    cudaFree(logits);
    cudaFree(out);
    cudaStreamDestroy(stream);
    std::printf("greedy slot: %d of %d picks off its largest logit; thinking slot: %d sampled away from it\n", bad, 2 * kPositions, sampled);
    if (bad != 0 || sampled == 0) {
        std::printf("slot_thinking_parity: FAIL\n");
        return 1;
    }
    std::printf("slot_thinking_parity: ok\n");
    return 0;
}
