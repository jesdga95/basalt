// src/models/mistral5/kernels/peer_exchange_parity.cpp - the second card's exchange (kernels.hpp, PeerLink and PeerChain):
// the rows a pair gets back are the rows the second card made, bit for bit, and a return stores the rows of the pairs the second
// card computed and nothing else. Needs two cards that reach each other. `bench [card]` times the return instead; `stress [card]
// [windows]` runs the return beside the main card's merge, window after window, as a test of its fences (100,000 returns by default).
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <numeric>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++g_fail;
    }
}

std::vector<float> rnd(size_t n, float lo, float hi, unsigned seed) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}

template <class T>
T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(h.size() * sizeof(T), 16));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T>
T* zeros(size_t n) {
    T* p = nullptr;
    cudaMalloc(&p, std::max<size_t>(n * sizeof(T), 16));
    cudaMemset(p, 0, std::max<size_t>(n * sizeof(T), 16));
    return p;
}
template <class T>
std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

// The main card sends a layer's choices and latent rows to a second card; the second card's chain (queued ahead, as the engine
// queues it) answers each pair with a copy of the row it was sent, through the copy engine; the main card's merge takes those
// rows. Every layer of a window shares one return buffer, so a copy that starts early overwrites an earlier layer's rows.
void test_peer_exchange() {
    constexpr int kLayers = 4, kExperts = 64, kK = 8;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    cudaSetDevice(0);
    cudaDeviceEnablePeerAccess(1, 0);
    cudaSetDevice(1);
    cudaDeviceEnablePeerAccess(0, 0);
    cudaSetDevice(0);
    (void) cudaGetLastError();   // an access that was enabled before is not an error here
    for (const int width : {1024, 3072}) {
        const int rows_list[] = {1, 3, 8, 16, 17, 33, 64, 65, 100, 128};
        // main card (device 0)
        cudaSetDevice(0);
        cudaStream_t sm;
        cudaStreamCreate(&sm);
        unsigned long long* done = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        unsigned long long* sent = zeros<unsigned long long>(kLayers);
        unsigned* arrive = zeros<unsigned>(1);
        float* back = zeros<float>((size_t) kPeerPairs * width);
        std::vector<uint8_t> has_h((size_t) kLayers * kExperts, 1);
        uint8_t* has = dev(has_h);
        unsigned long long* tab = zeros<unsigned long long>(kExperts);
        float* host_rows = dev(std::vector<float>((size_t) kPeerPairs * width, -1.f));
        MoeBell* bell = zeros<MoeBell>(1);
        uint32_t* seq = zeros<uint32_t>(1);
        // second card (device 1)
        cudaSetDevice(1);
        cudaStream_t sp;
        cudaStreamCreate(&sp);
        unsigned long long* go = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        unsigned long long* last = zeros<unsigned long long>(kLayers);
        int32_t* p_ids = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        float* p_lat = zeros<float>((size_t) kLayers * kPeerRows * width);
        float* p_out = zeros<float>((size_t) kPeerPairs * width);
        // every pair is the second card's: the plan's entries are the pairs in order
        std::vector<int32_t> every(kPeerPairs);
        std::iota(every.begin(), every.end(), 0);
        int32_t* p_dst = dev(every);
        int32_t* p_start = zeros<int32_t>(4);
        int32_t* p_ng = dev(std::vector<int32_t>{1});
        unsigned* p_arrive = zeros<unsigned>(1);
        cudaSetDevice(0);
        int bad_rows = 0, bad_ids = 0, windows = 0;
        for (int rep = 0; rep < 12; ++rep)
            for (const int rows : rows_list) {
                const int pairs = rows * kK;
                std::vector<int32_t*> ids(kLayers);
                std::vector<float*> x(kLayers), merged(kLayers);
                std::vector<std::vector<float>> xh(kLayers);
                std::vector<std::vector<int32_t>> idh(kLayers);
                cudaSetDevice(0);
                for (int l = 0; l < kLayers; ++l) {
                    std::mt19937 g(1000u * rep + 10u * rows + l + width);
                    idh[l].resize((size_t) pairs);
                    for (int32_t& e : idh[l]) e = (int32_t) (g() % kExperts);
                    xh[l] = rnd((size_t) rows * width, -4.f, 4.f, 77u * rep + 5u * rows + l);
                    ids[l] = dev(idh[l]);
                    x[l] = dev(xh[l]);
                    merged[l] = zeros<float>((size_t) pairs * width);
                }
                const auto link = [&](int l) {
                    PeerLink k;
                    k.go = go + (size_t) l * kPeerFlagStride;
                    k.ids = p_ids + (size_t) l * kPeerPairs;
                    k.lat = p_lat + (size_t) l * kPeerRows * width;
                    k.sent = sent + l;
                    k.arrive = arrive;
                    k.done = done + (size_t) l * kPeerFlagStride;
                    k.rows = back;
                    k.has = has + (size_t) l * kExperts;
                    k.lost = lost;
                    return k;
                };
                // the second card's chain first, then the main card's layers
                cudaSetDevice(1);
                const int32_t plan_start[4] = {0, pairs, pairs, 0};
                cudaMemcpy(p_start, plan_start, sizeof plan_start, cudaMemcpyHostToDevice);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain c;
                    c.go = go + (size_t) l * kPeerFlagStride;
                    c.last = last + l;
                    c.done = done + (size_t) l * kPeerFlagStride;
                    c.lost = lost;
                    c.arrive = p_arrive;
                    c.layer = l;
                    c.live = 1;
                    peer_take(c, sp);
                    const float* lat = p_lat + (size_t) l * kPeerRows * width;
                    // pair r * kK + j answers with row r: one strided copy per slot j, so the queue stays short
                    for (int j = 0; j < kK; ++j)
                        cudaMemcpy2DAsync(p_out + (size_t) j * width, (size_t) kK * width * 4, lat, (size_t) width * 4, (size_t) width * 4,
                                          (size_t) rows, cudaMemcpyDeviceToDevice, sp);
                    peer_return(c, p_out, back, p_dst, p_start, p_ng, pairs, width, sp);
                }
                cudaSetDevice(0);
                for (int l = 0; l < kLayers; ++l) {
                    const PeerLink k = link(l);
                    peer_send(k, ids[l], x[l], rows, kK, width, sm);
                    moe_merge(ids[l], rows, kK, tab, host_rows, merged[l], width, bell, seq, sm, nullptr, 0, k);
                }
                cudaStreamSynchronize(sm);
                cudaSetDevice(1);
                cudaStreamSynchronize(sp);
                cudaSetDevice(0);
                for (int l = 0; l < kLayers; ++l) {
                    const std::vector<float> got = host(merged[l], (size_t) pairs * width);
                    for (int p = 0; p < pairs; ++p)
                        if (std::memcmp(&got[(size_t) p * width], &xh[l][(size_t) (p / kK) * width], (size_t) width * 4) != 0) ++bad_rows;
                    if (host(p_ids + (size_t) l * kPeerPairs, (size_t) pairs) != idh[l]) ++bad_ids;
                    cudaFree(ids[l]);
                    cudaFree(x[l]);
                    cudaFree(merged[l]);
                }
                ++windows;
            }
        char what[96];
        std::snprintf(what, sizeof what, "peer exchange, width %d: every pair's row is the row the second card returned", width);
        expect(bad_rows == 0 && cudaGetLastError() == cudaSuccess, what);
        std::snprintf(what, sizeof what, "peer exchange, width %d: the second card holds the choices that were sent", width);
        expect(bad_ids == 0, what);
        expect(*lost == 0, "peer exchange: no wait gave up");
        std::printf("peer exchange, width %d: %d windows of 1..128 rows, %d layers each, %d bad rows, %d bad choice lists\n", width,
                    windows, kLayers, bad_rows, bad_ids);
        cudaSetDevice(0);
        for (void* q : {(void*) done, (void*) sent, (void*) arrive, (void*) back, (void*) has, (void*) tab, (void*) host_rows,
                        (void*) bell, (void*) seq})
            cudaFree(q);
        cudaStreamDestroy(sm);
        cudaSetDevice(1);
        for (void* q : {(void*) go, (void*) last, (void*) p_ids, (void*) p_lat, (void*) p_out, (void*) p_dst, (void*) p_start,
                        (void*) p_ng, (void*) p_arrive})
            cudaFree(q);
        cudaStreamDestroy(sp);
        cudaSetDevice(0);
    }
    cudaFreeHost(lost);
}


void enable_peer_access(int a, int b) {
    for (const auto& way : {std::pair<int, int>{a, b}, std::pair<int, int>{b, a}}) {
        cudaSetDevice(way.first);
        cudaDeviceEnablePeerAccess(way.second, 0);
    }
    cudaSetDevice(a);
    (void) cudaGetLastError();   // an access that was enabled before is not an error here
}

// The plan's shape (moe_plan: start[*n_groups] entries, entry i the pair dst[i]) over `entries` pairs picked at random, in no order.
struct Plan {
    int32_t *dst = nullptr, *start = nullptr, *ng = nullptr;
    void make(int pairs, int entries, unsigned seed) {
        std::vector<int32_t> all(pairs);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), std::mt19937(seed));
        all.resize(entries);
        if (!dst) {
            cudaMalloc(&dst, kPeerPairs * sizeof(int32_t));
            cudaMalloc(&start, 4 * sizeof(int32_t));
            cudaMalloc(&ng, sizeof(int32_t));
        }
        const int32_t st[4] = {0, entries, entries, 0}, one = 1;
        if (entries) cudaMemcpy(dst, all.data(), (size_t) entries * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(start, st, sizeof st, cudaMemcpyHostToDevice);
        cudaMemcpy(ng, &one, 4, cudaMemcpyHostToDevice);
    }
    std::vector<int32_t> entries_h(int entries) const {
        std::vector<int32_t> h(entries);
        if (entries) cudaMemcpy(h.data(), dst, (size_t) entries * 4, cudaMemcpyDeviceToHost);
        return h;
    }
    void free() {
        cudaFree(dst);
        cudaFree(start);
        cudaFree(ng);
        dst = start = ng = nullptr;
    }
};

// peer_return alone: the rows of the pairs a plan holds are on the main card, bit for bit, every other row is as it was, and the
// main card's flag has the peer's count. Entry counts none, one, a block's worth and one over, some, all but one and all; plain and through a graph (the engine
// captures its chains); one counter throughout, so a counter a return leaves behind breaks the next one.
void test_peer_return() {
    constexpr int kK = 10;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    enable_peer_access(0, 1);
    for (const int width : {768, 1024, 3072}) {
        cudaSetDevice(0);
        float* back = nullptr;
        unsigned long long* done = zeros<unsigned long long>(kPeerFlagStride);
        cudaMalloc(&back, (size_t) kPeerPairs * width * 4);
        cudaSetDevice(1);
        cudaStream_t sp;
        cudaStreamCreate(&sp);
        float* out = zeros<float>((size_t) kPeerPairs * width);
        unsigned long long* last = zeros<unsigned long long>(1);
        unsigned* arrive = zeros<unsigned>(1);
        Plan plan;
        int bad_rows = 0, bad_kept = 0, bad_flag = 0, trials = 0;
        unsigned long long count = 0;
        for (const int rows : {1, 3, 8, 17, 64}) {
            const int pairs = rows * kK;
            std::vector<int> counts = {0, 1, 7, 8, 9, 16, pairs / 2, pairs - 1, pairs};
            counts.erase(std::remove_if(counts.begin(), counts.end(), [&](int e) { return e > pairs; }), counts.end());
            std::sort(counts.begin(), counts.end());
            counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
            const std::vector<float> oh = rnd((size_t) pairs * width, -4.f, 4.f, 31u * rows + width);
            cudaSetDevice(1);
            cudaMemcpy(out, oh.data(), oh.size() * 4, cudaMemcpyHostToDevice);
            for (const int entries : counts)
                for (const bool graph : {false, true}) {
                    plan.make(pairs, entries, 17u * entries + rows);
                    const std::vector<int32_t> picked = plan.entries_h(entries);
                    std::vector<char> in(pairs, 0);
                    for (const int32_t p : picked) in[(size_t) p] = 1;
                    cudaSetDevice(0);
                    cudaMemset(back, 0xab, (size_t) kPeerPairs * width * 4);
                    cudaMemset(done, 0, 8);
                    cudaSetDevice(1);
                    ++count;
                    cudaMemcpy(last, &count, 8, cudaMemcpyHostToDevice);
                    PeerChain c;
                    c.last = last;
                    c.done = done;
                    c.lost = lost;
                    c.arrive = arrive;
                    c.live = 1;
                    if (graph) {
                        cudaGraph_t g = nullptr;
                        cudaGraphExec_t ex = nullptr;
                        cudaStreamBeginCapture(sp, cudaStreamCaptureModeThreadLocal);
                        peer_return(c, out, back, plan.dst, plan.start, plan.ng, pairs, width, sp);
                        cudaStreamEndCapture(sp, &g);
                        cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
                        cudaGraphLaunch(ex, sp);
                        cudaStreamSynchronize(sp);
                        cudaGraphExecDestroy(ex);
                        cudaGraphDestroy(g);
                    } else {
                        peer_return(c, out, back, plan.dst, plan.start, plan.ng, pairs, width, sp);
                        cudaStreamSynchronize(sp);
                    }
                    cudaSetDevice(0);
                    const std::vector<float> got = host(back, (size_t) pairs * width);
                    for (int p = 0; p < pairs; ++p) {
                        const float* g = &got[(size_t) p * width];
                        if (in[(size_t) p]) {
                            if (std::memcmp(g, &oh[(size_t) p * width], (size_t) width * 4) != 0) ++bad_rows;
                        } else {
                            for (int j = 0; j < width; ++j)
                                if (reinterpret_cast<const uint32_t*>(g)[j] != 0xababababu) {
                                    ++bad_kept;
                                    break;
                                }
                        }
                    }
                    if (host(done, 1)[0] != count) ++bad_flag;
                    ++trials;
                }
        }
        {   // an entry outside the window's pairs is skipped: rows 85 and 639 of a window of 80 pairs stay as they were
            constexpr int pairs = 80;
            cudaSetDevice(1);
            plan.make(pairs, 3, 1u);
            const int32_t odd[3] = {5, 85, kPeerPairs - 1};
            cudaMemcpy(plan.dst, odd, sizeof odd, cudaMemcpyHostToDevice);
            const std::vector<float> oh = host(out, (size_t) kPeerPairs * width);
            cudaSetDevice(0);
            cudaMemset(back, 0xab, (size_t) kPeerPairs * width * 4);
            cudaMemset(done, 0, 8);
            cudaSetDevice(1);
            ++count;
            cudaMemcpy(last, &count, 8, cudaMemcpyHostToDevice);
            PeerChain c;
            c.last = last;
            c.done = done;
            c.lost = lost;
            c.arrive = arrive;
            c.live = 1;
            peer_return(c, out, back, plan.dst, plan.start, plan.ng, pairs, width, sp);
            cudaStreamSynchronize(sp);
            cudaSetDevice(0);
            const std::vector<float> got = host(back, (size_t) kPeerPairs * width);
            bool ok = std::memcmp(&got[(size_t) 5 * width], &oh[(size_t) 5 * width], (size_t) width * 4) == 0;
            for (const int p : {85, kPeerPairs - 1})
                for (int j = 0; j < width; ++j)
                    if (reinterpret_cast<const uint32_t*>(&got[(size_t) p * width])[j] != 0xababababu) ok = false;
            if (host(done, 1)[0] != count) ok = false;
            expect(ok, "peer return: an entry outside the window's pairs is skipped, the others are stored, the flag is raised");
        }
        char what[112];
        std::snprintf(what, sizeof what, "peer return, width %d: the rows of the plan's pairs are the second card's rows", width);
        expect(bad_rows == 0 && cudaGetLastError() == cudaSuccess, what);
        std::snprintf(what, sizeof what, "peer return, width %d: the other pairs' rows are left as they were", width);
        expect(bad_kept == 0, what);
        std::snprintf(what, sizeof what, "peer return, width %d: the main card's flag is raised to the layer's count", width);
        expect(bad_flag == 0, what);
        expect(*lost == 0, "peer return: no wait gave up");
        std::printf("peer return, width %d: %d returns (none, one, 7 to 16, half, all but one and all of the pairs; plain and graph), %d bad rows, %d "
                    "rows overwritten, %d bad flags\n", width, trials, bad_rows, bad_kept, bad_flag);
        plan.free();
        cudaFree(out);
        cudaFree(last);
        cudaFree(arrive);
        cudaSetDevice(0);
        cudaFree(back);
        cudaFree(done);
        cudaSetDevice(1);
        cudaStreamDestroy(sp);
        cudaSetDevice(0);
    }
    cudaFreeHost(lost);
}

// The return against the consumer that runs beside it: the engine's own chain on both cards, window after window. The second card
// answers each layer of a window through peer_return with a plan of `entries` pairs (a new random plan every layer: the other
// pairs belong to the main card's experts and are not returned); the main card's merge takes the plan's rows the moment its flag
// is up, so a row that is not in the main card's memory yet when the flag shows is a stale row (the layers of a window share one
// return buffer and carry different rows). Every merged row is then checked: the plan's pairs hold the layer's row bit for bit
// and the others are as they were. `windows` windows of four layers for each of four entry counts.
void stress_peer_return(int peer, int windows) {
    constexpr int kLayers = 4, kExperts = 64, kK = 10, kRowsMax = kPeerRows, kSets = 8, width = 768;
    constexpr int pairs = kRowsMax * kK;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    enable_peer_access(0, peer);
    // main card (device 0): expert 0 is the second card's, expert 1 stays on the main card (its rows are not touched by the merge)
    cudaSetDevice(0);
    cudaStream_t sm;
    cudaStreamCreate(&sm);
    unsigned long long* done = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
    unsigned long long* sent = zeros<unsigned long long>(kLayers);
    unsigned* arrive = zeros<unsigned>(1);
    float* back = zeros<float>((size_t) kPeerPairs * width);
    std::vector<uint8_t> has_h((size_t) kLayers * kExperts, 0);
    for (int l = 0; l < kLayers; ++l) has_h[(size_t) l * kExperts] = 1;
    uint8_t* has = dev(has_h);
    std::vector<unsigned long long> tab_h(kExperts, 0);
    tab_h[1] = 1;
    unsigned long long* tab = dev(tab_h);
    float* host_rows = dev(std::vector<float>((size_t) kPeerPairs * width, -1.f));
    MoeBell* bell = zeros<MoeBell>(1);
    uint32_t* seq = zeros<uint32_t>(1);
    std::vector<float*> xs(kSets);
    std::vector<std::vector<float>> xh(kSets);
    for (int s = 0; s < kSets; ++s) {
        xh[s] = rnd((size_t) kRowsMax * width, -4.f, 4.f, 91u * s + 3u);
        xs[s] = dev(xh[s]);
    }
    std::vector<int32_t*> ids(kLayers);
    std::vector<float*> merged(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        ids[l] = zeros<int32_t>(pairs);
        merged[l] = zeros<float>((size_t) pairs * width);
    }
    // second card (device `peer`)
    cudaSetDevice(peer);
    cudaStream_t sp;
    cudaStreamCreate(&sp);
    unsigned long long* go = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
    unsigned long long* last = zeros<unsigned long long>(kLayers);
    int32_t* p_ids = zeros<int32_t>((size_t) kLayers * kPeerPairs);
    float* p_lat = zeros<float>((size_t) kLayers * kPeerRows * width);
    float* p_out = zeros<float>((size_t) kPeerPairs * width);
    int32_t* p_dst = zeros<int32_t>((size_t) kLayers * kPeerPairs);
    int32_t* p_start = zeros<int32_t>((size_t) kLayers * 4);
    int32_t* p_ng = dev(std::vector<int32_t>{1});
    unsigned* p_arrive = zeros<unsigned>(1);
    cudaSetDevice(0);
    const std::vector<uint8_t> kept((size_t) width * 4, 0xab);
    std::mt19937 rng(20261219u + (unsigned) peer);
    std::vector<int32_t> all(pairs);
    std::vector<std::vector<char>> in(kLayers, std::vector<char>(pairs));
    long long returns = 0, bad_rows = 0, bad_kept = 0;
    for (const int entries : {1, 9, pairs / 2, pairs - 1}) {
        bool reported = false;
        for (int w = 0; w < windows; ++w) {
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                std::iota(all.begin(), all.end(), 0);
                std::shuffle(all.begin(), all.end(), rng);
                std::fill(in[l].begin(), in[l].end(), 0);
                std::vector<int32_t> idh(pairs, 1);
                for (int i = 0; i < entries; ++i) {
                    in[l][(size_t) all[i]] = 1;
                    idh[(size_t) all[i]] = 0;
                }
                const int32_t st[4] = {0, entries, entries, 0};
                cudaMemcpy(ids[l], idh.data(), (size_t) pairs * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_dst + (size_t) l * kPeerPairs, all.data(), (size_t) entries * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_start + (size_t) l * 4, st, sizeof st, cudaMemcpyHostToDevice);
                cudaMemsetAsync(merged[l], 0xab, (size_t) pairs * width * 4, sm);
            }
            const auto link = [&](int l) {
                PeerLink k;
                k.go = go + (size_t) l * kPeerFlagStride;
                k.ids = p_ids + (size_t) l * kPeerPairs;
                k.lat = p_lat + (size_t) l * kPeerRows * width;
                k.sent = sent + l;
                k.arrive = arrive;
                k.done = done + (size_t) l * kPeerFlagStride;
                k.rows = back;
                k.has = has + (size_t) l * kExperts;
                k.lost = lost;
                return k;
            };
            // the second card's chain first, then the main card's layers, as the engine queues them
            cudaSetDevice(peer);
            for (int l = 0; l < kLayers; ++l) {
                PeerChain c;
                c.go = go + (size_t) l * kPeerFlagStride;
                c.last = last + l;
                c.done = done + (size_t) l * kPeerFlagStride;
                c.lost = lost;
                c.arrive = p_arrive;
                c.layer = l;
                c.live = 1;
                peer_take(c, sp);
                const float* lat = p_lat + (size_t) l * kPeerRows * width;
                // pair r * kK + j answers with row r: one strided copy per slot j
                for (int j = 0; j < kK; ++j)
                    cudaMemcpy2DAsync(p_out + (size_t) j * width, (size_t) kK * width * 4, lat, (size_t) width * 4, (size_t) width * 4,
                                      (size_t) kRowsMax, cudaMemcpyDeviceToDevice, sp);
                peer_return(c, p_out, back, p_dst + (size_t) l * kPeerPairs, p_start + (size_t) l * 4, p_ng, pairs, width, sp);
            }
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const PeerLink k = link(l);
                peer_send(k, ids[l], xs[(size_t) (w * kLayers + l) % kSets], kRowsMax, kK, width, sm);
                moe_merge(ids[l], kRowsMax, kK, tab, host_rows, merged[l], width, bell, seq, sm, nullptr, 0, k);
            }
            cudaStreamSynchronize(sm);
            cudaSetDevice(peer);
            cudaStreamSynchronize(sp);
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const std::vector<float> got = host(merged[l], (size_t) pairs * width);
                const std::vector<float>& x = xh[(size_t) (w * kLayers + l) % kSets];
                for (int p = 0; p < pairs; ++p) {
                    const float* g = &got[(size_t) p * width];
                    const bool planned = in[l][(size_t) p] != 0;
                    const bool bad = planned ? std::memcmp(g, &x[(size_t) (p / kK) * width], (size_t) width * 4) != 0
                                             : std::memcmp(g, kept.data(), kept.size()) != 0;
                    if (!bad) continue;
                    (planned ? bad_rows : bad_kept)++;
                    if (!reported) {
                        std::printf("  first bad row of the plans of %d pairs: window %d, layer %d, pair %d (%s)\n", entries, w, l, p,
                                    planned ? "in the plan" : "not in the plan");
                        reported = true;
                    }
                }
                ++returns;
            }
        }
        std::printf("  plans of %d pairs done: %lld returns so far, %lld bad rows, %lld rows overwritten\n", entries, returns, bad_rows, bad_kept);
        std::fflush(stdout);
    }
    char what[128];
    std::snprintf(what, sizeof what, "peer return stress, card %d: the plan's rows are in the main card's memory when its flag shows", peer);
    expect(bad_rows == 0 && cudaGetLastError() == cudaSuccess, what);
    std::snprintf(what, sizeof what, "peer return stress, card %d: the other pairs' rows are left as they were", peer);
    expect(bad_kept == 0, what);
    expect(*lost == 0, "peer return stress: no wait gave up");
    std::printf("peer return stress, card %d: %lld returns (plans of 1, 9, half and all but one of %d pairs, a new plan every layer), %lld bad "
                "rows, %lld rows overwritten\n", peer, returns, pairs, bad_rows, bad_kept);
    cudaSetDevice(0);
    for (void* q : {(void*) done, (void*) sent, (void*) arrive, (void*) back, (void*) has, (void*) tab, (void*) host_rows, (void*) bell,
                    (void*) seq})
        cudaFree(q);
    for (float* q : xs) cudaFree(q);
    for (int l = 0; l < kLayers; ++l) {
        cudaFree(ids[l]);
        cudaFree(merged[l]);
    }
    cudaStreamDestroy(sm);
    cudaSetDevice(peer);
    for (void* q : {(void*) go, (void*) last, (void*) p_ids, (void*) p_lat, (void*) p_out, (void*) p_dst, (void*) p_start, (void*) p_ng,
                    (void*) p_arrive})
        cudaFree(q);
    cudaStreamDestroy(sp);
    cudaSetDevice(0);
    cudaFreeHost(lost);
}


// `bench [card]`: what a layer's return takes on the second card (device `peer`, the main card device 0), by rows of a window of ten
// experts a row and by how many of its pairs the second card computed: the whole buffer through the copy engine (what the return
// was) against the plan's rows by kernel, 32 in a row inside a graph as a chain runs them; `idle` is the kernel's launch with
// every block leaving at once.
void bench_return(int peer) {
    constexpr int kK = 10, width = 768, kOps = 32, kLaunches = 6;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    enable_peer_access(0, peer);
    cudaSetDevice(0);
    float* back = nullptr;
    cudaMalloc(&back, (size_t) kPeerPairs * width * 4);
    unsigned long long* done = zeros<unsigned long long>(kPeerFlagStride);
    cudaSetDevice(peer);
    cudaStream_t sp;
    cudaStreamCreate(&sp);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float* out = dev(rnd((size_t) kPeerPairs * width, -4.f, 4.f, 5u));
    unsigned long long* last = zeros<unsigned long long>(1);
    unsigned* arrive = zeros<unsigned>(1);
    PeerChain c;
    c.last = last;
    c.done = done;
    c.lost = lost;
    c.arrive = arrive;
    c.live = 1;
    Plan plan;
    const auto time_graph = [&](auto&& op) {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t ex = nullptr;
        cudaStreamBeginCapture(sp, cudaStreamCaptureModeThreadLocal);
        for (int i = 0; i < kOps; ++i) op();
        cudaStreamEndCapture(sp, &g);
        cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
        cudaGraphLaunch(ex, sp);
        cudaStreamSynchronize(sp);
        cudaEventRecord(e0, sp);
        for (int i = 0; i < kLaunches; ++i) cudaGraphLaunch(ex, sp);
        cudaEventRecord(e1, sp);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaGraphExecDestroy(ex);
        cudaGraphDestroy(g);
        return (double) ms * 1000.0 / (kOps * kLaunches);
    };
    const double shares[] = {0.0, 0.1, 0.25, 0.45, 0.58, 1.0};
    std::printf("peer return, card %d to the main card, width %d (us a layer; kernel columns: share of the pairs the card computed)\n", peer,
                width);
    std::printf("  rows pairs   copy   idle  |");
    for (const double sh : shares) std::printf(" %5.0f%%", sh * 100);
    std::printf("\n");
    for (const int rows : {1, 4, 8, 16, 32, 64}) {
        const int pairs = rows * kK;
        const double copy = time_graph([&] {
            cudaMemcpyAsync(back, out, (size_t) pairs * width * 4, cudaMemcpyDeviceToDevice, sp);
        });
        plan.make(pairs, 0, 1u);
        PeerChain off = c;   // the same launch with every block leaving at once: what the blocks themselves cost
        off.live = 0;
        const double idle = time_graph([&] { peer_return(off, out, back, plan.dst, plan.start, plan.ng, pairs, width, sp); });
        std::printf("  %4d %5d %7.1f %6.1f |", rows, pairs, copy, idle);
        for (const double sh : shares) {
            plan.make(pairs, (int) (sh * pairs + 0.5), 3u + rows);
            std::printf(" %6.1f", time_graph([&] { peer_return(c, out, back, plan.dst, plan.start, plan.ng, pairs, width, sp); }));
        }
        std::printf("\n");
    }
    plan.free();
    cudaSetDevice(0);
    cudaFree(back);
    cudaFree(done);
    cudaSetDevice(peer);
    cudaFree(out);
    cudaFree(last);
    cudaFree(arrive);
    cudaStreamDestroy(sp);
    cudaFreeHost(lost);
    cudaSetDevice(0);
}

// Two second cards for the same layers (PeerLink::second): has[e] says which card computes an expert. Card 1 returns the row it was
// sent, card 2 returns a constant row; a pair's row must come from the card its expert belongs to, and both cards must hold the choices.
// Each card's return stores only the rows of the pairs its plan holds (the experts it has), into its own rows buffer.
void test_dual_exchange() {
    constexpr int kLayers = 4, kExperts = 64, kK = 8;
    constexpr uint32_t kFill = 0x40404040u;   // card 2's rows: every word
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    for (const int d : {1, 2}) {
        cudaSetDevice(0);
        cudaDeviceEnablePeerAccess(d, 0);
        cudaSetDevice(d);
        cudaDeviceEnablePeerAccess(0, 0);
    }
    cudaSetDevice(0);
    (void) cudaGetLastError();
    const int width = 1024;
    const int rows_list[] = {1, 3, 8, 17, 33, 64, 65, 100, 128};
    cudaStream_t sm, sp[2];
    unsigned long long *sent, *done[2], *go[2], *last[2];
    unsigned* arrive;
    float *back[2], *p_lat[2], *p_out[2];
    int32_t* p_ids[2];
    int32_t *p_dst[2], *p_start[2], *p_ng[2];
    unsigned* p_arrive[2];
    sent = zeros<unsigned long long>(kLayers);
    arrive = zeros<unsigned>(1);
    cudaStreamCreate(&sm);
    std::vector<uint8_t> has_h((size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) has_h[(size_t) l * kExperts + e] = (uint8_t) (1 + ((e * 7 + l * 3) % 5 < 2 ? 1 : 0));
    uint8_t* has = dev(has_h);
    unsigned long long* tab = zeros<unsigned long long>(kExperts);
    float* host_rows = dev(std::vector<float>((size_t) kPeerPairs * width, -1.f));
    MoeBell* bell = zeros<MoeBell>(1);
    uint32_t* seq = zeros<uint32_t>(1);
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(0);
        done[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        back[c] = zeros<float>((size_t) kPeerPairs * width);
        cudaSetDevice(c + 1);
        cudaStreamCreate(&sp[c]);
        go[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        last[c] = zeros<unsigned long long>(kLayers);
        p_ids[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_lat[c] = zeros<float>((size_t) kLayers * kPeerRows * width);
        p_out[c] = zeros<float>((size_t) kPeerPairs * width);
        p_dst[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_start[c] = zeros<int32_t>((size_t) kLayers * 4);
        p_ng[c] = dev(std::vector<int32_t>{1});
        p_arrive[c] = zeros<unsigned>(1);
    }
    cudaSetDevice(0);
    int bad_rows = 0, bad_ids = 0, windows = 0, from[2] = {0, 0};
    for (int rep = 0; rep < 8; ++rep)
        for (const int rows : rows_list) {
            const int pairs = rows * kK;
            std::vector<int32_t*> ids(kLayers);
            std::vector<float*> x(kLayers), merged(kLayers);
            std::vector<std::vector<float>> xh(kLayers);
            std::vector<std::vector<int32_t>> idh(kLayers);
            for (int l = 0; l < kLayers; ++l) {
                std::mt19937 g(1000u * rep + 10u * rows + l);
                idh[l].resize((size_t) pairs);
                for (int32_t& e : idh[l]) e = (int32_t) (g() % kExperts);
                xh[l] = rnd((size_t) rows * width, -4.f, 4.f, 77u * rep + 5u * rows + l);
                ids[l] = dev(idh[l]);
                x[l] = dev(xh[l]);
                merged[l] = zeros<float>((size_t) pairs * width);
            }
            const auto side = [&](int c, int l) {
                PeerSide w;
                w.go = go[c] + (size_t) l * kPeerFlagStride;
                w.ids = p_ids[c] + (size_t) l * kPeerPairs;
                w.lat = p_lat[c] + (size_t) l * kPeerRows * width;
                w.done = done[c] + (size_t) l * kPeerFlagStride;
                w.rows = back[c];
                return w;
            };
            const auto link = [&](int l) {
                PeerLink k;
                const PeerSide a = side(0, l);
                k.go = a.go, k.ids = a.ids, k.lat = a.lat, k.done = a.done, k.rows = a.rows;
                k.second = side(1, l);
                k.sent = sent + l;
                k.arrive = arrive;
                k.has = has + (size_t) l * kExperts;
                k.lost = lost;
                return k;
            };
            for (int c = 0; c < 2; ++c)   // each card's plan: the pairs whose experts it holds, in order
                for (int l = 0; l < kLayers; ++l) {
                    std::vector<int32_t> mine;
                    for (int p = 0; p < pairs; ++p)
                        if (has_h[(size_t) l * kExperts + (size_t) idh[l][(size_t) p]] == c + 1) mine.push_back(p);
                    const int32_t st[4] = {0, (int32_t) mine.size(), (int32_t) mine.size(), 0};
                    if (!mine.empty()) cudaMemcpy(p_dst[c] + (size_t) l * kPeerPairs, mine.data(), mine.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(p_start[c] + (size_t) l * 4, st, sizeof st, cudaMemcpyHostToDevice);
                }
            for (int c = 0; c < 2; ++c) {   // each card's chain first, then the main card's layers
                cudaSetDevice(c + 1);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain ch;
                    ch.go = go[c] + (size_t) l * kPeerFlagStride;
                    ch.last = last[c] + l;
                    ch.done = done[c] + (size_t) l * kPeerFlagStride;
                    ch.lost = lost;
                    ch.arrive = p_arrive[c];
                    ch.layer = l;
                    ch.live = 1;
                    peer_take(ch, sp[c]);
                    if (c == 0) {
                        const float* lat = p_lat[0] + (size_t) l * kPeerRows * width;
                        for (int j = 0; j < kK; ++j)
                            cudaMemcpy2DAsync(p_out[0] + (size_t) j * width, (size_t) kK * width * 4, lat, (size_t) width * 4,
                                              (size_t) width * 4, (size_t) rows, cudaMemcpyDeviceToDevice, sp[0]);
                    } else {
                        cudaMemsetAsync(p_out[1], 0x40, (size_t) pairs * width * 4, sp[1]);
                    }
                    peer_return(ch, p_out[c], back[c], p_dst[c] + (size_t) l * kPeerPairs, p_start[c] + (size_t) l * 4, p_ng[c], pairs, width, sp[c]);
                }
            }
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const PeerLink k = link(l);
                peer_send(k, ids[l], x[l], rows, kK, width, sm);
                moe_merge(ids[l], rows, kK, tab, host_rows, merged[l], width, bell, seq, sm, nullptr, 0, k);
            }
            cudaStreamSynchronize(sm);
            for (int c = 0; c < 2; ++c) {
                cudaSetDevice(c + 1);
                cudaStreamSynchronize(sp[c]);
            }
            cudaSetDevice(0);
            for (int l = 0; l < kLayers; ++l) {
                const std::vector<float> got = host(merged[l], (size_t) pairs * width);
                for (int p = 0; p < pairs; ++p) {
                    const int card = has_h[(size_t) l * kExperts + (size_t) idh[l][(size_t) p]] - 1;
                    ++from[card];
                    bool ok = true;
                    for (int c = 0; c < width && ok; ++c) {
                        uint32_t w;
                        std::memcpy(&w, &got[(size_t) p * width + c], 4);
                        uint32_t want = kFill;
                        if (card == 0) std::memcpy(&want, &xh[l][(size_t) (p / kK) * width + c], 4);
                        ok = w == want;
                    }
                    bad_rows += ok ? 0 : 1;
                }
                for (int c = 0; c < 2; ++c)
                    if (host(p_ids[c] + (size_t) l * kPeerPairs, (size_t) pairs) != idh[l]) ++bad_ids;
                cudaFree(ids[l]);
                cudaFree(x[l]);
                cudaFree(merged[l]);
            }
            ++windows;
        }
    expect(bad_rows == 0 && cudaGetLastError() == cudaSuccess, "dual peer exchange: every pair's row comes from the card its expert belongs to");
    expect(bad_ids == 0, "dual peer exchange: both cards hold the choices that were sent");
    expect(*lost == 0, "dual peer exchange: no wait gave up");
    std::printf("dual peer exchange: %d windows of 1..128 rows, %d layers each, %d pairs from card 1, %d from card 2, %d bad rows, %d bad choice lists\n",
                windows, kLayers, from[0], from[1], bad_rows, bad_ids);
    cudaFreeHost(lost);
}

// The cost of the exchange around one layer, with one second card and with two: the main card sends a layer's choices and latent rows,
// each card's chain (queued ahead, already waiting) does no expert work but returns the rows of the pairs it holds, as a real chain
// does, and the main card waits and merges. Median over windows of the time from the first send to the end of the last merge, per layer.
void bench_exchange(int n_cards) {
    constexpr int kLayers = 4, kExperts = 64, kK = 10, kWidth = 768, kReps = 40;
    int32_t* lost = nullptr;
    cudaHostAlloc((void**) &lost, 4, cudaHostAllocPortable | cudaHostAllocMapped);
    *lost = 0;
    for (int d = 1; d <= n_cards; ++d) {
        cudaSetDevice(0);
        cudaDeviceEnablePeerAccess(d, 0);
        cudaSetDevice(d);
        cudaDeviceEnablePeerAccess(0, 0);
    }
    cudaSetDevice(0);
    (void) cudaGetLastError();
    cudaStream_t sm, sp[2] = {nullptr, nullptr};
    cudaStreamCreate(&sm);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    unsigned long long* sent = zeros<unsigned long long>(kLayers);
    unsigned* arrive = zeros<unsigned>(1);
    std::vector<uint8_t> has_h((size_t) kLayers * kExperts);
    for (int l = 0; l < kLayers; ++l)
        for (int e = 0; e < kExperts; ++e) has_h[(size_t) l * kExperts + e] = (uint8_t) (n_cards == 2 && (e * 7 + l * 3) % 5 < 2 ? 2 : 1);
    uint8_t* has = dev(has_h);
    unsigned long long* tab = zeros<unsigned long long>(kExperts);
    float* host_rows = zeros<float>((size_t) kPeerPairs * kWidth);
    float* merged = zeros<float>((size_t) kPeerPairs * kWidth);
    MoeBell* bell = zeros<MoeBell>(1);
    uint32_t* seq = zeros<uint32_t>(1);
    unsigned long long *done[2], *go[2], *last[2];
    float *back[2], *p_lat[2], *p_out[2];
    int32_t *p_ids[2], *p_dst[2], *p_start[2], *p_ng[2];
    unsigned* p_arrive[2];
    for (int c = 0; c < n_cards; ++c) {
        cudaSetDevice(0);
        done[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        back[c] = zeros<float>((size_t) kPeerPairs * kWidth);
        cudaSetDevice(c + 1);
        cudaStreamCreate(&sp[c]);
        go[c] = zeros<unsigned long long>((size_t) kLayers * kPeerFlagStride);
        last[c] = zeros<unsigned long long>(kLayers);
        p_ids[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_lat[c] = zeros<float>((size_t) kLayers * kPeerRows * kWidth);
        p_out[c] = zeros<float>((size_t) kPeerPairs * kWidth);
        p_dst[c] = zeros<int32_t>((size_t) kLayers * kPeerPairs);
        p_start[c] = zeros<int32_t>((size_t) kLayers * 4);
        p_ng[c] = zeros<int32_t>(1);
        p_arrive[c] = zeros<unsigned>(1);
        const int32_t one = 1;
        cudaMemcpy(p_ng[c], &one, 4, cudaMemcpyHostToDevice);
    }
    cudaSetDevice(0);
    for (const int rows : {1, 8, 64, 128}) {
        const int pairs = rows * kK;
        std::vector<int32_t> idh((size_t) pairs);
        std::mt19937 g(5u + rows);
        for (int32_t& e : idh) e = (int32_t) (g() % kExperts);
        int32_t* ids = dev(idh);
        float* x = dev(rnd((size_t) rows * kWidth, -4.f, 4.f, 9u + rows));
        // each card's plan for each layer: the pairs whose experts it holds, in order
        int returned = 0;
        for (int c = 0; c < n_cards; ++c)
            for (int l = 0; l < kLayers; ++l) {
                std::vector<int32_t> mine;
                for (int q = 0; q < pairs; ++q)
                    if (has_h[(size_t) l * kExperts + (size_t) idh[q]] == c + 1) mine.push_back(q);
                const int32_t st[4] = {0, (int32_t) mine.size(), (int32_t) mine.size(), 0};
                if (!mine.empty()) cudaMemcpy(p_dst[c] + (size_t) l * kPeerPairs, mine.data(), mine.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(p_start[c] + (size_t) l * 4, st, sizeof st, cudaMemcpyHostToDevice);
                returned += (int) mine.size();
            }
        std::vector<float> us;
        for (int rep = -5; rep < kReps; ++rep) {   // five windows to warm up, not kept
            for (int c = 0; c < n_cards; ++c) {
                cudaSetDevice(c + 1);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain ch;
                    ch.go = go[c] + (size_t) l * kPeerFlagStride;
                    ch.last = last[c] + l;
                    ch.done = done[c] + (size_t) l * kPeerFlagStride;
                    ch.lost = lost;
                    ch.layer = l;
                    ch.live = 1;
                    ch.arrive = p_arrive[c];
                    peer_take(ch, sp[c]);
                    peer_return(ch, p_out[c], back[c], p_dst[c] + (size_t) l * kPeerPairs, p_start[c] + (size_t) l * 4, p_ng[c], pairs,
                                kWidth, sp[c]);
                }
            }
            cudaSetDevice(0);
            std::this_thread::sleep_for(std::chrono::milliseconds(3));   // the chains are waiting before the window starts, as in the engine
            cudaEventRecord(t0, sm);
            for (int l = 0; l < kLayers; ++l) {
                PeerLink k;
                k.go = go[0] + (size_t) l * kPeerFlagStride;
                k.ids = p_ids[0] + (size_t) l * kPeerPairs;
                k.lat = p_lat[0] + (size_t) l * kPeerRows * kWidth;
                k.done = done[0] + (size_t) l * kPeerFlagStride;
                k.rows = back[0];
                if (n_cards == 2) {
                    k.second.go = go[1] + (size_t) l * kPeerFlagStride;
                    k.second.ids = p_ids[1] + (size_t) l * kPeerPairs;
                    k.second.lat = p_lat[1] + (size_t) l * kPeerRows * kWidth;
                    k.second.done = done[1] + (size_t) l * kPeerFlagStride;
                    k.second.rows = back[1];
                }
                k.sent = sent + l;
                k.arrive = arrive;
                k.has = has + (size_t) l * kExperts;
                k.lost = lost;
                peer_send(k, ids, x, rows, kK, kWidth, sm);
                moe_merge(ids, rows, kK, tab, host_rows, merged, kWidth, bell, seq, sm, nullptr, 0, k);
            }
            cudaEventRecord(t1, sm);
            cudaEventSynchronize(t1);
            for (int c = 0; c < n_cards; ++c) {
                cudaSetDevice(c + 1);
                cudaStreamSynchronize(sp[c]);
            }
            cudaSetDevice(0);
            float ms = 0;
            cudaEventElapsedTime(&ms, t0, t1);
            if (rep >= 0) us.push_back(ms * 1000.f / kLayers);
        }
        std::sort(us.begin(), us.end());
        const double med = us[us.size() / 2];
        // bytes over the links in one layer: the rows and choices out for each card and the rows of the pairs each card holds back
        const double bytes = (double) n_cards * ((double) rows * kWidth * 4 + (double) pairs * 4) + (double) returned / kLayers * kWidth * 4;
        std::printf("exchange per layer, %d second card%s, %2d rows: %6.1f us (best %6.1f, worst %6.1f), %.1f GB/s over the links\n", n_cards,
                    n_cards == 1 ? " " : "s", rows, med, us.front(), us.back(), bytes / (med * 1e-6) / 1e9);
        cudaFree(ids);
        cudaFree(x);
    }
    expect(*lost == 0 && cudaGetLastError() == cudaSuccess, "exchange microbench: no wait gave up");
    cudaFreeHost(lost);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    const bool stress = argc > 1 && std::strcmp(argv[1], "stress") == 0;
    const int peer = (bench || stress) && argc > 2 ? std::atoi(argv[2]) : 1;
    const int windows = stress && argc > 3 ? std::atoi(argv[3]) : 6250;   // windows of 4 layers, 4 plans each: 100,000 returns
    int n = 0, ok01 = 0, ok10 = 0;
    cudaError_t status = cudaGetDeviceCount(&n);
    if (status == cudaSuccess && n > peer) {
        status = cudaDeviceCanAccessPeer(&ok01, 0, peer);
        if (status == cudaSuccess) status = cudaDeviceCanAccessPeer(&ok10, peer, 0);
    }
    if (status != cudaSuccess && status != cudaErrorNoDevice) {
        std::printf("FAIL peer capability query: %s\n", cudaGetErrorString(status));
        return 1;
    }
    if (!ok01 || !ok10) {
        std::printf("peer exchange: needs two cards that reach each other (skipped)\n");
        return 77;
    }
    int ok02 = 0, ok20 = 0;
    if (n >= 3 && cudaDeviceCanAccessPeer(&ok02, 0, 2) == cudaSuccess && cudaDeviceCanAccessPeer(&ok20, 2, 0) == cudaSuccess)
        ok02 = ok02 && ok20;
    try {
        if (bench) {
            bench_return(peer);
            return 0;
        }
        if (stress) {
            stress_peer_return(peer, windows);
            std::printf(g_fail ? "mistral5_peer_exchange_parity stress: %d failed\n" : "mistral5_peer_exchange_parity stress: all passed\n", g_fail);
            return g_fail ? 1 : 0;
        }
        test_peer_exchange();
        if (ok02) test_dual_exchange();
        else std::printf("dual peer exchange: needs three cards that reach the first one (skipped)\n");
        if (ok02) {
            bench_exchange(1);
            bench_exchange(2);
        }
        test_peer_return();
        stress_peer_return(peer, 25);   // a short run; `stress [card] [windows]` is the long one
    } catch (const std::exception& e) {
        std::printf("FAIL %s\n", e.what());
        return 1;
    }
    if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
        std::printf("FAIL %s\n", cudaGetErrorString(e));
        return 1;
    }
    std::printf(g_fail ? "mistral5_peer_exchange_parity: %d failed\n" : "mistral5_peer_exchange_parity: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
