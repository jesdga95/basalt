// tests/kernels/route_by_weight_parity.cpp - lab: LAB_WAIT's rule and the router's own wishes on the GPU against a CPU reference.
//
//     build/route_by_weight_parity
#include "basalt/kernels/route_lossy.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int kMaxExperts = 512, kCounts = 8;
struct Geometry { int experts, top; };
constexpr Geometry kGeometries[] = {{384, 6}, {512, 10}, {512, 16}};

int where(const std::vector<std::vector<int32_t>>& tab, int e) {   // 0 on a card, 1 in RAM, 2 in the file alone
    bool file = false;
    for (const auto& t : tab) {
        if (t[(size_t) e] >= 0) return 0;
        file = file || t[(size_t) e] == ResidentTabs::kInFile;
    }
    return file ? 2 : 1;
}

struct Rule {   // what ResidentTabs carries; live: the four words on the card
    float wait = 0.f, wait_ram = 0.f, ram_calm = -1.f, quick_wait = 0.f;
    bool live = false;
    float from[2] = {0.f, 0.f};
    uint32_t rows = 0;
    int32_t quick = 0;
};

struct Window {
    std::vector<int32_t> ids, wants;
    std::vector<float> w;
    unsigned long long counts[kCounts] = {};
};

// The window as the rule leaves it.
Window reference(const Window& in, const std::vector<std::vector<int32_t>>& tab, int k, const Rule& r) {
    Window out = in;
    const int n = (int) in.ids.size();
    std::vector<uint8_t> tail((size_t) n), miss((size_t) n);
    std::vector<float> part((size_t) n);
    out.wants.assign((size_t) n, -1);
    for (int i = 0; i < n; ++i) {
        float sum = 0.f;
        for (int j = i - i % k; j < i - i % k + k; ++j) sum += in.w[(size_t) j];
        const int at = where(tab, in.ids[(size_t) i]), t = i / k;
        const bool careful = r.live && t < 32 && ((r.rows >> t) & 1u) != 0, calm = r.ram_calm >= 0.f && r.live && r.quick == 0;
        const float from = at == 0 ? 0.f : at == 1 ? (calm ? r.ram_calm : r.wait_ram) : r.live ? r.from[careful ? 1 : 0] : r.wait;
        part[(size_t) i] = in.w[(size_t) i] / (sum + 1e-20f);
        tail[(size_t) i] = in.w[(size_t) i] < from * sum;
        miss[(size_t) i] = from > 0.f;
        if (at != 0) out.wants[(size_t) i] = in.ids[(size_t) i];
        if (r.quick_wait > 0.f && at == 2 && part[(size_t) i] < r.quick_wait) out.counts[7] += (unsigned long long) (part[(size_t) i] * 1e6f);
    }
    out.counts[0] = (unsigned long long) n;
    for (int i = 0; i < n; ++i) {
        out.counts[1] += miss[(size_t) i];
        bool drop = miss[(size_t) i] != 0;
        for (int j = 0; drop && j < n; ++j) drop = in.ids[(size_t) j] != in.ids[(size_t) i] || tail[(size_t) j] != 0;
        if (!drop) continue;
        ++out.counts[2];
        out.counts[6] += (unsigned long long) (part[(size_t) i] * 1e6f);
        out.ids[(size_t) i] = -1;
        out.w[(size_t) i] = 0.f;
    }
    return out;
}

template <class T>
void put(T* d, const std::vector<T>& v) { cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice); }
}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_by_weight_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20270101);
    const auto unit = [&] { return (float) (rng() % 1000) / 1000.f; };
    int32_t *d_ids = nullptr, *d_tab[ResidentTabs::kMax] = {}, *d_live = nullptr, *h_wants = nullptr;
    float *d_w = nullptr, *d_logits = nullptr, *d_bias = nullptr;
    unsigned long long* d_counts = nullptr;
    bool room = cudaMalloc(&d_ids, kRouteByWeightMax * 4) == cudaSuccess && cudaMalloc(&d_w, kRouteByWeightMax * 4) == cudaSuccess &&
                cudaMalloc(&d_live, 4 * 4) == cudaSuccess && cudaMalloc(&d_counts, kCounts * 8) == cudaSuccess &&
                cudaMalloc(&d_logits, 8 * kMaxExperts * 4) == cudaSuccess && cudaMalloc(&d_bias, kMaxExperts * 4) == cudaSuccess &&
                cudaHostAlloc((void**) &h_wants, kRouteByWeightMax * 4, cudaHostAllocMapped) == cudaSuccess;
    for (auto& t : d_tab) room = room && cudaMalloc(&t, kMaxExperts * 4) == cudaSuccess;
    if (!room) {
        std::printf("route_by_weight_parity: no room on the card\n");
        return 1;
    }
    long bad = 0, entries = 0, dropped = 0, wished = 0;
    const auto tables = [&](int experts, std::vector<std::vector<int32_t>>& tab, ResidentTabs& held) {
        tab.assign(1 + rng() % ResidentTabs::kMax, std::vector<int32_t>((size_t) experts));
        for (size_t q = 0; q < tab.size(); ++q) {
            for (int e = 0; e < experts; ++e) {
                const uint32_t r = rng() % (4 + (uint32_t) tab.size());
                tab[q][(size_t) e] = r == 0 ? e : r == 1 ? ResidentTabs::kInFile : -1;
            }
            put(d_tab[q], tab[q]);
            held.add(d_tab[q]);
        }
    };
    for (int it = 0; it < 6000; ++it) {
        const auto [experts, k] = kGeometries[it % 3];
        const int tokens = 1 + (int) (rng() % (it % 4 == 0 ? (uint32_t) (kRouteByWeightMax / k) : 8u)), n = tokens * k;
        std::vector<std::vector<int32_t>> tab;
        ResidentTabs held;
        tables(experts, tab, held);
        Rule r;
        r.wait = it % 5 == 0 ? 1.f : 0.4f * unit();
        if (it % 2) r.wait_ram = 0.3f * unit();
        if (it % 3 == 1) {   // the words on the card (LAB_WAIT_START, LAB_AUTO)
            r.live = true;
            r.from[0] = r.wait, r.from[1] = 0.2f * unit();
            r.rows = (uint32_t) rng();
            r.quick = (int32_t) (rng() % 2);
            if (it % 2) r.ram_calm = 0.2f * unit(), r.quick_wait = r.wait;
            std::vector<int32_t> words(4);
            std::memcpy(words.data(), r.from, 8);
            std::memcpy(&words[2], &r.rows, 4);
            words[3] = r.quick;
            put(d_live, words);
            held.live = d_live;
        }
        held.wait = r.live ? 1.f : r.wait, held.wait_ram = r.wait_ram, held.ram_calm = r.ram_calm, held.quick_wait = r.quick_wait;
        Window in;
        const int pool = k + 2 + (int) (rng() % 60);   // few experts, so that several tokens ask for the same one
        for (int t = 0; t < tokens; ++t) {
            std::vector<int32_t> q((size_t) pool);
            for (int j = 0; j < pool; ++j) q[(size_t) j] = (int32_t) (j * 13 % experts);
            std::shuffle(q.begin(), q.end(), rng);
            in.ids.insert(in.ids.end(), q.begin(), q.begin() + k);
            for (int j = 0; j < k; ++j) in.w.push_back(0.01f + unit());
        }
        const Window want = reference(in, tab, k, r);
        put(d_ids, in.ids), put(d_w, in.w);
        cudaMemset(d_counts, 0, kCounts * 8);
        std::fill_n(h_wants, kRouteByWeightMax, -7);
        route_by_weight(d_ids, d_w, held, n, k, experts, d_counts, nullptr, it % 4 == 3 ? nullptr : h_wants);
        Window got = in;
        cudaMemcpy(got.ids.data(), d_ids, (size_t) n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.w.data(), d_w, (size_t) n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(got.counts, d_counts, sizeof got.counts, cudaMemcpyDeviceToHost);
        bad += got.ids != want.ids || std::memcmp(got.w.data(), want.w.data(), (size_t) n * 4) != 0 || std::memcmp(got.counts, want.counts, sizeof got.counts) != 0;
        bad += !std::equal(want.wants.begin(), want.wants.end(), h_wants, [&](int32_t a, int32_t b) { return b == (it % 4 == 3 ? -7 : a); });
        entries += n, dropped += (long) want.counts[2];
    }
    // the experts the plain router would take, by rank: logits far enough apart that no rounding moves a rank
    for (int it = 0; it < 1000; ++it) {
        const auto [experts, k] = kGeometries[it % 3];
        const int tokens = 1 + (int) (rng() % 8);
        std::vector<std::vector<int32_t>> tab;
        ResidentTabs held;
        tables(experts, tab, held);
        std::vector<float> logits, bias((size_t) experts, 0.f);
        std::vector<int32_t> want;
        const bool biased = it % 2, only_ram = it % 4 >= 2;
        if (biased) bias[(size_t) (rng() % (uint32_t) experts)] = 100.f;   // one expert that every token takes first
        for (int t = 0; t < tokens; ++t) {
            std::vector<int> rank((size_t) experts);
            std::iota(rank.begin(), rank.end(), 0);
            std::shuffle(rank.begin(), rank.end(), rng);
            std::vector<int> order((size_t) experts);   // best first
            for (int e = 0; e < experts; ++e) order[(size_t) rank[(size_t) e]] = e;
            for (int e = 0; e < experts; ++e) logits.push_back(8.f - 0.05f * (float) rank[(size_t) e]);
            std::stable_partition(order.begin(), order.end(), [&](int e) { return bias[(size_t) e] > 0.f; });
            for (int j = 0; j < k; ++j) {
                const int e = order[(size_t) j], at = where(tab, e);
                want.push_back(at == 0 || (only_ram && at != 1) ? -1 : e);
            }
        }
        put(d_logits, logits), put(d_bias, bias);
        std::fill_n(h_wants, kRouteByWeightMax, -7);
        route_wants(d_logits, biased ? d_bias : nullptr, held, tokens, experts, k, h_wants, nullptr, only_ram);
        cudaDeviceSynchronize();
        bad += !std::equal(want.begin(), want.end(), h_wants);
        wished += std::count_if(want.begin(), want.end(), [](int32_t e) { return e >= 0; });
    }
    std::printf("route_by_weight_parity: %ld of %ld entries left out, %ld wishes, %ld windows differ\n", dropped, entries, wished, bad);
    for (auto* t : d_tab) cudaFree(t);
    for (void* p : {(void*) d_ids, (void*) d_w, (void*) d_live, (void*) d_counts, (void*) d_logits, (void*) d_bias}) cudaFree(p);
    cudaFreeHost(h_wants);
    return bad != 0;
}
