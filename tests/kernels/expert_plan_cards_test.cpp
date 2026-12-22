// tests/kernels/expert_plan_cards_test.cpp - check moe_plan and stable moe_sort on each visible card. The long case needs the higher
// shared-memory limit on each card independently. Short cases cover partial warps and experts off the card.
#include "basalt/kernels/expert_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <numeric>
#include <random>
#include <vector>

namespace {

constexpr int kUsed = 10;
constexpr unsigned long long kBlob0 = 0x10000, kBlobStep = 0x100;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); return 1; } } while (0)

// One card: plan, copy back, compare. Returns the number of failures.
int plan_on(int dev, const std::vector<int32_t>& ids, const std::vector<unsigned long long>& blobs) {
    const int kPairs = (int) ids.size(), kRows = kPairs / kUsed, kExperts = (int) blobs.size();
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

    // Check every group in expert order, including both sentinels after the last group.
    int bad = 0, groups = 0, at = 0;
    for (int e = 0; e < kExperts; ++e) {
        if (!blobs[e]) continue;
        const int before = at;
        for (int i = 0; i < kPairs; ++i) {
            if (ids[i] != e) continue;
            if (dst[at] != i || tok[at] != i / kUsed) ++bad;
            ++at;
        }
        if (at > before) {
            if (start[groups] != before || ptr[groups] != blobs[e]) ++bad;
            ++groups;
        }
    }
    if (ng != groups || start[groups] != at || start[groups + 1] != at) ++bad;
    if (bad) std::printf("card %d: %d experts, %d pairs, %d mismatches\n", dev, kExperts, kPairs, bad);
    return bad ? 1 : 0;
}

// Compare all output slots against a stable host grouping. Leave a guard word
// after each range and check that masked tails and omitted expert IDs stay untouched.
int sort_on(int dev, int rows, int k, int ne, const std::vector<int32_t>& ids) {
    using namespace basalt::kernels;
    CK(cudaSetDevice(dev));
    const int pairs = rows * k;
    std::vector<std::vector<int32_t>> groups(ne);
    for (int i = 0; i < pairs; ++i)
        if (ids[i] >= 0) groups[ids[i]].push_back(i);

    const int tok = ne + 2, dst = tok + pairs + 1, exp = dst + pairs + 1;
    const int scratch = exp + pairs + 1;
    const size_t count = moe_sort_scratch(pairs, ne) / sizeof(int32_t);
    const int guard = -1;
    std::vector<int32_t> got(scratch + count + 1, guard);
    const size_t bytes = got.size() * sizeof(int32_t);
    int32_t *d_ids, *d;
    CK(cudaMalloc(&d_ids, pairs * sizeof(int32_t)));
    CK(cudaMalloc(&d, bytes));
    CK(cudaMemcpy(d_ids, ids.data(), pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    int bad = 0;
    for (bool emit : {false, true}) {
        std::vector<int32_t> want(scratch, guard);
        int at = 0;
        for (int e = 0; e < ne; ++e) {
            want[e] = at;
            for (int i : groups[e]) {
                want[tok + at] = i / k;
                want[dst + at] = i;
                if (emit) want[exp + at] = e;
                ++at;
            }
        }
        want[ne] = at;
        CK(cudaMemset(d, 0xff, bytes));
        try {
            moe_sort(d_ids, rows, k, ne, d + scratch, d, d + tok, d + dst, emit ? d + exp : nullptr, nullptr);
        } catch (const std::exception& e) {
            std::printf("card %d: moe_sort threw: %s\n", dev, e.what());
            ++bad;
            break;
        }
        CK(cudaMemcpy(got.data(), d, bytes, cudaMemcpyDeviceToHost));
        if (!std::equal(want.begin(), want.end(), got.begin()) || got.back() != guard) {
            std::printf("card %d: moe_sort mismatch, %d pairs, %d experts, emit=%d\n", dev, pairs, ne, int(emit));
            ++bad;
        }
    }
    CK(cudaFree(d));
    CK(cudaFree(d_ids));
    return bad;
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || !cards) {
        std::printf("expert_plan_cards_test: no card, skipped\n");
        return 77;
    }
    std::mt19937 rng(7);
    int fails = 0;
    for (int ne : {512, 256}) {
        std::vector<int32_t> all(ne);
        std::vector<unsigned long long> blobs(ne);
        for (int e = 0; e < ne; ++e) blobs[e] = kBlob0 + kBlobStep * (unsigned long long) e;
        for (int rows : {128, 4, 1}) {
            std::vector<int32_t> ids(rows * kUsed);
            for (int r = 0; r < rows; ++r) {
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                std::copy_n(all.begin(), kUsed, ids.begin() + r * kUsed);
            }
            if (rows == 4) {
                std::copy_n(ids.begin(), kUsed, ids.begin() + 3 * kUsed);   // repeats across warps
                for (int e = 0; e < ne; e += 4) blobs[e] = 0;
            }
            for (int dev = 0; dev < cards; ++dev) fails += plan_on(dev, ids, blobs);
            if (rows == 1) {
                std::fill(blobs.begin(), blobs.end(), 0);
                for (int dev = 0; dev < cards; ++dev) fails += plan_on(dev, ids, blobs);
            }
        }
    }
    for (int pairs : {1, 31, 32, 33, 127, 128, 129, 1023, 1024, 1025, 8192 * kUsed}) {
        const int k = pairs == 8192 * kUsed ? kUsed : 1;
        for (int ne : {37, 512}) {
            std::vector<int32_t> ids(pairs);
            for (int i = 0; i < pairs; ++i)
                ids[i] = i % 7 == 0 ? -1 : i % 3 == 0 ? ne - 1 : int(rng() % ne);
            for (int dev = 0; dev < cards; ++dev) fails += sort_on(dev, pairs / k, k, ne, ids);
        }
    }
    // The reserved and maximum prompt chunks with distinct choices within each token.
    for (int rows : {8192, 16384}) {
        std::vector<int32_t> prompt(rows * kUsed);
        for (int i = 0; i < (int) prompt.size(); ++i) prompt[i] = (31 * (i / kUsed) + 7 * (i % kUsed)) % 512;
        for (int dev = 0; dev < cards; ++dev) fails += sort_on(dev, rows, kUsed, 512, prompt);
    }
    for (int id : {-1, 0}) {
        const std::vector<int32_t> ids(2049, id);
        for (int dev = 0; dev < cards; ++dev) fails += sort_on(dev, (int) ids.size(), 1, 1, ids);
    }
    std::printf("expert_plan_cards_test: %d cards, %d failures\n", cards, fails);
    return fails ? 1 : 0;
}
