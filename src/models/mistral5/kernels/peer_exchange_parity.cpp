// src/models/mistral5/kernels/peer_exchange_parity.cpp - the second card's exchange (kernels.hpp, PeerLink and PeerChain):
// the rows a pair gets back are the rows the second card made, bit for bit. Needs two cards that reach each other.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <random>
#include <thread>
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
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain c;
                    c.go = go + (size_t) l * kPeerFlagStride;
                    c.last = last + l;
                    c.done = done + (size_t) l * kPeerFlagStride;
                    c.lost = lost;
                    c.layer = l;
                    c.live = 1;
                    peer_take(c, sp);
                    const float* lat = p_lat + (size_t) l * kPeerRows * width;
                    // pair r * kK + j answers with row r: one strided copy per slot j, so the queue stays short
                    for (int j = 0; j < kK; ++j)
                        cudaMemcpy2DAsync(p_out + (size_t) j * width, (size_t) kK * width * 4, lat, (size_t) width * 4, (size_t) width * 4,
                                          (size_t) rows, cudaMemcpyDeviceToDevice, sp);
                    peer_return(c, p_out, back, (size_t) pairs * width * 4, 0, 1, sp);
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
        for (void* q : {(void*) go, (void*) last, (void*) p_ids, (void*) p_lat, (void*) p_out}) cudaFree(q);
        cudaStreamDestroy(sp);
        cudaSetDevice(0);
    }
    cudaFreeHost(lost);
}


// Two second cards for the same layers (PeerLink::second): has[e] says which card computes an expert. Card 1 returns the row it was
// sent, card 2 returns a constant row; a pair's row must come from the card its expert belongs to, and both cards must hold the choices.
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
            for (int c = 0; c < 2; ++c) {   // each card's chain first, then the main card's layers
                cudaSetDevice(c + 1);
                for (int l = 0; l < kLayers; ++l) {
                    PeerChain ch;
                    ch.go = go[c] + (size_t) l * kPeerFlagStride;
                    ch.last = last[c] + l;
                    ch.done = done[c] + (size_t) l * kPeerFlagStride;
                    ch.lost = lost;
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
                    peer_return(ch, p_out[c], back[c], (size_t) pairs * width * 4, 0, c + 1, sp[c]);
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
// each card's chain (queued ahead, already waiting) does no expert work but returns a buffer of the size a real chain returns, and
// the main card waits and merges. Median over windows of the time from the first send to the end of the last merge, per layer.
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
    int32_t* p_ids[2];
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
    }
    cudaSetDevice(0);
    for (const int rows : {1, 8, 64, 128}) {
        const int pairs = rows * kK;
        std::vector<int32_t> idh((size_t) pairs);
        std::mt19937 g(5u + rows);
        for (int32_t& e : idh) e = (int32_t) (g() % kExperts);
        int32_t* ids = dev(idh);
        float* x = dev(rnd((size_t) rows * kWidth, -4.f, 4.f, 9u + rows));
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
                    peer_take(ch, sp[c]);
                    cudaMemsetAsync(p_out[c], 0, (size_t) pairs * kWidth * 4, sp[c]);
                    peer_return(ch, p_out[c], back[c], (size_t) pairs * kWidth * 4, 0, c + 1, sp[c]);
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
        // bytes over the links in one layer: the rows and choices out and the whole return buffer back, for each card
        const double bytes = (double) n_cards * ((double) rows * kWidth * 4 + (double) pairs * 4 + (double) pairs * kWidth * 4);
        std::printf("exchange per layer, %d second card%s, %2d rows: %6.1f us (best %6.1f, worst %6.1f), %.1f GB/s over the links\n", n_cards,
                    n_cards == 1 ? " " : "s", rows, med, us.front(), us.back(), bytes / (med * 1e-6) / 1e9);
        cudaFree(ids);
        cudaFree(x);
    }
    expect(*lost == 0 && cudaGetLastError() == cudaSuccess, "exchange microbench: no wait gave up");
    cudaFreeHost(lost);
}

}  // namespace

int main() {
    int n = 0, ok01 = 0, ok10 = 0;
    cudaError_t status = cudaGetDeviceCount(&n);
    if (status == cudaSuccess && n >= 2) {
        status = cudaDeviceCanAccessPeer(&ok01, 0, 1);
        if (status == cudaSuccess) status = cudaDeviceCanAccessPeer(&ok10, 1, 0);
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
        test_peer_exchange();
        if (ok02) test_dual_exchange();
        else std::printf("dual peer exchange: needs three cards that reach the first one (skipped)\n");
        if (ok02) {
            bench_exchange(1);
            bench_exchange(2);
        }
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
