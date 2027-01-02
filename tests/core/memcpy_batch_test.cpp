// tests/core/memcpy_batch_test.cpp - core::memcpy_batch_async lands the same bytes as one copy a source: from a card's memory,
// from a second card's memory and from page-locked host memory (the driver's own, and memory registered with it), with scattered
// sources, odd sizes and a staging area that keeps the bytes between the copies it was not given.
#include "basalt/core/memcpy_batch.hpp"

#include <cuda_runtime.h>

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace basalt;

static int g_fail = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                         \
        }                                                                     \
    } while (0)

namespace {

constexpr int kSources = 96, kPicks = 48;
constexpr size_t kStride = 3342592, kSlot = 3342592;   // a source slot, a staging slot (256-byte aligned)

// the bytes of a source slot i: a function of i and the offset, so a copy to the wrong place shows
uint8_t byte_at(int i, size_t off) { return (uint8_t) ((off * 2654435761u) >> 13) ^ (uint8_t) (i * 37 + 11); }

// Copies kPicks scattered slots of `src` (an address valid on `stream`'s card) into two staging areas, one as a batch and one
// by one, and compares both with the host's picture of the bytes. The areas are on that card, or in page-locked host memory
// when `to_host` (a card's experts out to the bounce), or in host memory registered with the driver when `registered`.
void run(const char* what, const uint8_t* src, cudaStream_t stream, bool to_host = false, bool registered = false) {
    const int before = g_fail;
    uint8_t *a = nullptr, *b = nullptr;
    std::vector<uint8_t> own;
    if (registered) {
        own.assign(2 * kPicks * kSlot, 0xCD);
        a = own.data(), b = a + kPicks * kSlot;
        CHECK(cudaHostRegister(a, own.size(), cudaHostRegisterPortable) == cudaSuccess);
    } else if (to_host) {
        CHECK(cudaHostAlloc((void**) &a, kPicks * kSlot, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &b, kPicks * kSlot, cudaHostAllocDefault) == cudaSuccess);
        std::memset(a, 0xCD, kPicks * kSlot);
        std::memset(b, 0xCD, kPicks * kSlot);
    } else {
        CHECK(cudaMalloc(&a, kPicks * kSlot) == cudaSuccess && cudaMalloc(&b, kPicks * kSlot) == cudaSuccess);
        CHECK(cudaMemsetAsync(a, 0xCD, kPicks * kSlot, stream) == cudaSuccess && cudaMemsetAsync(b, 0xCD, kPicks * kSlot, stream) == cudaSuccess);
    }
    std::vector<void*> d;
    std::vector<const void*> s;
    std::vector<size_t> n;
    std::vector<int> pick;
    for (int j = 0; j < kPicks; ++j) {
        const int i = 2 * j + (j % 3 == 0);   // scattered, some neighbours
        pick.push_back(i);
        d.push_back(a + (size_t) j * kSlot);
        s.push_back(src + (size_t) i * kStride);
        n.push_back(kSlot - 16 * (size_t) (j % 5) - (j % 7 == 0 ? 1 : 0));   // unequal, a few not a multiple of 16
    }
    const bool batched = core::memcpy_batch_async(d, s, n, stream);
#if CUDART_VERSION >= 13000
    CHECK(batched);
#endif
    if (!batched)   // the caller's fallback
        for (size_t j = 0; j < d.size(); ++j) CHECK(cudaMemcpyAsync(d[j], s[j], n[j], cudaMemcpyDefault, stream) == cudaSuccess);
    for (int j = 0; j < kPicks; ++j)
        CHECK(cudaMemcpyAsync(b + (size_t) j * kSlot, s[(size_t) j], n[(size_t) j], cudaMemcpyDefault, stream) == cudaSuccess);
    CHECK(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<uint8_t> ha(kPicks * kSlot), hb(kPicks * kSlot);
    CHECK(cudaMemcpy(ha.data(), a, ha.size(), cudaMemcpyDefault) == cudaSuccess);
    CHECK(cudaMemcpy(hb.data(), b, hb.size(), cudaMemcpyDefault) == cudaSuccess);
    CHECK(ha == hb);   // the same bytes as one copy each, and the same untouched bytes between them
    bool right = true;
    for (int j = 0; j < kPicks && right; ++j)
        for (size_t o = 0; o < kSlot; o += 4099) {   // a stride that touches every part of a slot over the picks
            const uint8_t want = o < n[(size_t) j] ? byte_at(pick[(size_t) j], o) : (uint8_t) 0xCD;
            if (ha[(size_t) j * kSlot + o] != want) { right = false; break; }
        }
    CHECK(right);
    std::printf("memcpy_batch_test: %s: %d copies, %s, %s\n", what, kPicks, batched ? "one batched call" : "one by one (no batch)",
                g_fail == before ? "bytes equal" : "FAILED");
    if (registered) {
        cudaHostUnregister(a);
    } else if (to_host) {
        cudaFreeHost(a);
        cudaFreeHost(b);
    } else {
        cudaFree(a);
        cudaFree(b);
    }
}

void fill(uint8_t* p) {
    for (int i = 0; i < kSources; ++i)
        for (size_t o = 0; o < kStride; ++o) p[(size_t) i * kStride + o] = byte_at(i, o);
}

// `memcpy_batch_test bench`: what a layer's copies cost the host and the link, one call each and as one batched call. kBench
// slots of a staging layer's size, in (page-locked host memory to the card) and out (the card to page-locked host memory).
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void bench(const char* what, const uint8_t* src, uint8_t* dst, cudaStream_t stream) {
    constexpr int kBench = 96, kReps = 25;
    std::vector<void*> d;
    std::vector<const void*> s;
    std::vector<size_t> n;
    for (int j = 0; j < kBench; ++j) {
        d.push_back(dst + (size_t) j * kSlot);
        s.push_back(src + (size_t) j * kStride);
        n.push_back(kSlot);
    }
    for (int mode = 0; mode < 2; ++mode) {   // 0 one call each, 1 one batched call
        std::vector<double> host, all;
        for (int r = 0; r < kReps + 2; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            if (mode == 0) {
                for (int j = 0; j < kBench; ++j) cudaMemcpyAsync(d[(size_t) j], s[(size_t) j], n[(size_t) j], cudaMemcpyDefault, stream);
            } else if (!core::memcpy_batch_async(d, s, n, stream)) {
                std::printf("memcpy_batch_test: bench %s: no batched copy in this runtime\n", what);
                return;
            }
            const auto t1 = std::chrono::steady_clock::now();
            cudaStreamSynchronize(stream);
            const auto t2 = std::chrono::steady_clock::now();
            if (r >= 2) {   // two warm-up rounds
                host.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                all.push_back(std::chrono::duration<double, std::micro>(t2 - t0).count());
            }
        }
        const double h = median(host), a = median(all), gb = (double) kBench * kSlot / (a * 1e3);
        std::printf("memcpy_batch_test: bench %s, %d slots of %.2f MiB, %s: host %.2f us a copy (%.0f us in all), %.0f us for the layer's list, %.1f GB/s\n",
                    what, kBench, kSlot / 1048576.0, mode == 0 ? "one call each" : "one batched call", h / kBench, h, a, gb);
    }
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("memcpy_batch_test: no GPU, skipped\n");
        return 77;
    }
    const size_t bytes = (size_t) kSources * kStride;
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "bench") == 0;
    uint8_t* host_dst = nullptr;   // the bench's page-locked destination, on the first card's context
    std::vector<uint8_t> image(bytes);
    fill(image.data());
    cudaStream_t st = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    if (do_bench) CHECK(cudaHostAlloc((void**) &host_dst, bytes, cudaHostAllocDefault) == cudaSuccess);
    // an empty list queues nothing and succeeds
    CHECK(core::memcpy_batch_async({}, {}, {}, st) == (CUDART_VERSION >= 13000));
    // the same card's memory
#if CUDART_VERSION >= 13000
    CHECK(core::peer_copy_verified(0, st));
    CHECK(core::peer_copy_verified(0, cudaStreamPerThread));
#endif
    uint8_t* dev0 = nullptr;
    CHECK(cudaMalloc(&dev0, bytes) == cudaSuccess && cudaMemcpy(dev0, image.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    run("same card", dev0, st);
    run("same card out to page-locked host memory", dev0, st, true);
    // page-locked host memory
    uint8_t* pinned = nullptr;
    CHECK(cudaHostAlloc((void**) &pinned, bytes, cudaHostAllocDefault) == cudaSuccess);
    std::memcpy(pinned, image.data(), bytes);
    run("page-locked host memory", pinned, st);
    // host memory registered with the driver, as the expert tier's is, in and out
    CHECK(cudaHostRegister(image.data(), bytes, cudaHostRegisterPortable) == cudaSuccess);
    run("registered host memory", image.data(), st);
    cudaHostUnregister(image.data());
    run("same card out to registered host memory", dev0, st, true, true);
    // a second card's memory out to page-locked host memory on that card's own stream, as the prompt path's bounce does (the cards
    // need not reach each other)
    if (n_dev >= 2) {
        CHECK(cudaSetDevice(1) == cudaSuccess);
        uint8_t* dev1 = nullptr;
        cudaStream_t st1 = nullptr;
        CHECK(cudaMalloc(&dev1, bytes) == cudaSuccess && cudaMemcpy(dev1, image.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaStreamCreateWithFlags(&st1, cudaStreamNonBlocking) == cudaSuccess);
        run("second card out to page-locked host memory on its own stream", dev1, st1, true);
        if (do_bench) bench("out of a second card, on its own stream (the bounce)", dev1, host_dst, st1);
        // a second card's memory into the first card's, when the cards reach each other
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, 0, 1) == cudaSuccess && can) {
            CHECK(cudaSetDevice(0) == cudaSuccess);
            (void) cudaDeviceEnablePeerAccess(1, 0);
            (void) cudaGetLastError();
#if CUDART_VERSION >= 13000
            CHECK(core::peer_copy_verified(1, st));
#endif
            run("second card", dev1, st, false);
        } else {
            std::printf("memcpy_batch_test: no second card that reaches the first: that source is not tried\n");
        }
        CHECK(cudaSetDevice(1) == cudaSuccess);
        cudaStreamDestroy(st1);
        cudaFree(dev1);
        CHECK(cudaSetDevice(0) == cudaSuccess);
    } else {
        std::printf("memcpy_batch_test: one card only: the second card's copies out are not tried\n");
    }
    if (do_bench) {
        bench("in (page-locked host memory to the first card)", pinned, dev0, st);
        bench("out (the first card to page-locked host memory)", dev0, host_dst, st);
        cudaFreeHost(host_dst);
    }
    cudaFree(dev0);
    cudaFreeHost(pinned);
    cudaStreamDestroy(st);
    if (g_fail) {
        std::printf("memcpy_batch_test: FAILED\n");
        return 1;
    }
    std::printf("memcpy_batch_test: ok\n");
    return 0;
}
