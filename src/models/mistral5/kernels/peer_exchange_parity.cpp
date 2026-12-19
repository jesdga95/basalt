// src/models/mistral5/kernels/peer_exchange_parity.cpp - the second card's exchange (kernels.hpp, PeerLink and PeerChain):
// the rows a pair gets back are the rows the second card made, bit for bit. Needs two cards that reach each other.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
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
        const int rows_list[] = {1, 3, 8, 16, 17, 33, 64};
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
        std::printf("peer exchange, width %d: %d windows of 1..64 rows, %d layers each, %d bad rows, %d bad choice lists\n", width,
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
    try {
        test_peer_exchange();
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
