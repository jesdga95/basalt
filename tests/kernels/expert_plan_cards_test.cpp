// tests/kernels/expert_plan_cards_test.cpp - moe_plan (expert_plan.hpp) with more than 1,024 pairs and 512 experts, on every card in turn.
//
// The 512-expert plan kernel needs a shared-memory limit above the default once its pairs pass 1,024 (the limit is set per
// card, not per process). Every card is planned with 128 rows of 10 routed experts and the plan checked against the choices
// on the CPU: the groups are the used experts, a group's entries are the pairs that chose it in row order, every pair is
// in exactly one group, and the token row of an entry is its pair's row. Needs two cards; skips with fewer.
#include "basalt/kernels/expert_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

constexpr int kRows = 128, kUsed = 10, kExperts = 512, kPairs = kRows * kUsed;
constexpr unsigned long long kBlob0 = 0x10000, kBlobStep = 0x100;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

// One card: plan, copy back, compare. Returns the number of failures.
int plan_on(int dev, const std::vector<int32_t>& ids, const std::vector<unsigned long long>& blobs) {
    CK(cudaSetDevice(dev));
    int32_t *d_ids, *d_start, *d_ng, *d_dst, *d_tok;
    unsigned long long *d_blobs, *d_ptr;
    CK(cudaMalloc(&d_ids, kPairs * sizeof(int32_t)));
    CK(cudaMalloc(&d_blobs, kExperts * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_ptr, kPairs * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_start, (kPairs + 2) * sizeof(int32_t)));
    CK(cudaMalloc(&d_ng, sizeof(int32_t)));
    CK(cudaMalloc(&d_dst, kPairs * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, kPairs * sizeof(int32_t)));
    CK(cudaMemcpy(d_ids, ids.data(), kPairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blobs, blobs.data(), kExperts * sizeof(unsigned long long), cudaMemcpyHostToDevice));
    try {
        basalt::kernels::moe_plan(d_ids, kRows, kUsed, kExperts, d_blobs, d_ptr, d_start, d_ng, d_dst, d_tok, nullptr);
        CK(cudaDeviceSynchronize());
    } catch (const std::exception& e) {
        std::printf("card %d: moe_plan threw: %s\n", dev, e.what());
        return 1;
    }
    int32_t ng = 0;
    std::vector<int32_t> start(kPairs + 2), dst(kPairs), tok(kPairs);
    std::vector<unsigned long long> ptr(kPairs);
    CK(cudaMemcpy(&ng, d_ng, sizeof(ng), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(start.data(), d_start, start.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(dst.data(), d_dst, dst.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tok.data(), d_tok, tok.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ptr.data(), d_ptr, ptr.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    cudaFree(d_ids); cudaFree(d_blobs); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_ng); cudaFree(d_dst); cudaFree(d_tok);

    int bad = 0;
    const std::set<int32_t> used(ids.begin(), ids.end());
    const int last = std::clamp<int>(ng, 0, kPairs);   // a plan that is wrong must not be read past its arrays
    if (ng != (int32_t) used.size() || start[0] != 0 || start[last] != kPairs) {
        std::printf("card %d: %d groups (want %zu), entries %d (want %d)\n", dev, ng, used.size(), start[last], kPairs);
        return 1;
    }
    std::vector<char> seen(kPairs, 0);
    for (int g = 0; g < ng; ++g) {
        const int e = (int) ((ptr[g] - kBlob0) / kBlobStep);
        for (int i = start[g]; i < start[g + 1]; ++i) {
            const int p = dst[i];
            if (p < 0 || p >= kPairs || seen[p] || ids[p] != e || tok[i] != p / kUsed || (i > start[g] && dst[i - 1] >= p)) { ++bad; continue; }
            seen[p] = 1;
        }
    }
    if (bad) std::printf("card %d: %d entries out of place\n", dev, bad);
    return bad ? 1 : 0;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 2) {
        std::printf("expert_plan_cards_test: needs two cards (found %d), skipped\n", cards);
        return 77;
    }
    std::mt19937 rng(7);
    std::vector<int32_t> ids(kPairs);
    std::vector<int32_t> all(kExperts);
    for (int r = 0; r < kRows; ++r) {
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        std::copy(all.begin(), all.begin() + kUsed, ids.begin() + r * kUsed);   // a row's choices are distinct experts
    }
    std::vector<unsigned long long> blobs(kExperts);
    for (int e = 0; e < kExperts; ++e) blobs[e] = kBlob0 + kBlobStep * (unsigned long long) e;
    int fails = 0;
    for (int dev = 0; dev < cards; ++dev) fails += plan_on(dev, ids, blobs);
    std::printf("expert_plan_cards_test: %d cards, %d pairs, %d failures\n", cards, kPairs, fails);
    return fails ? 1 : 0;
}
