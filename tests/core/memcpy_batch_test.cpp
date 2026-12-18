// tests/core/memcpy_batch_test.cpp - core::memcpy_batch_async lands the same bytes as one copy a source: from a card's memory,
// from a second card's memory and from page-locked host memory, with scattered sources, odd sizes and a staging area that
// keeps the bytes between the copies it was not given.
#include "basalt/core/memcpy_batch.hpp"

#include <cuda_runtime.h>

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

// Copies kPicks scattered slots of `src` (an address valid on `stream`'s card) into two staging areas of that card, one as a
// batch and one by one, and compares both with the host's picture of the bytes.
void run(const char* what, const uint8_t* src, cudaStream_t stream) {
    uint8_t *a = nullptr, *b = nullptr;
    CHECK(cudaMalloc(&a, kPicks * kSlot) == cudaSuccess && cudaMalloc(&b, kPicks * kSlot) == cudaSuccess);
    CHECK(cudaMemset(a, 0xCD, kPicks * kSlot) == cudaSuccess && cudaMemset(b, 0xCD, kPicks * kSlot) == cudaSuccess);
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
    CHECK(cudaMemcpy(ha.data(), a, ha.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(cudaMemcpy(hb.data(), b, hb.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(ha == hb);   // the same bytes as one copy each, and the same untouched bytes between them
    bool right = true;
    for (int j = 0; j < kPicks && right; ++j)
        for (size_t o = 0; o < kSlot; o += 4099) {   // a stride that touches every part of a slot over the picks
            const uint8_t want = o < n[(size_t) j] ? byte_at(pick[(size_t) j], o) : (uint8_t) 0xCD;
            if (ha[(size_t) j * kSlot + o] != want) { right = false; break; }
        }
    CHECK(right);
    std::printf("memcpy_batch_test: %s: %d copies, %s, bytes equal\n", what, kPicks, batched ? "one batched call" : "one by one (no batch)");
    cudaFree(a);
    cudaFree(b);
}

void fill(uint8_t* p) {
    for (int i = 0; i < kSources; ++i)
        for (size_t o = 0; o < kStride; ++o) p[(size_t) i * kStride + o] = byte_at(i, o);
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("memcpy_batch_test: no GPU, skipped\n");
        return 77;
    }
    const size_t bytes = (size_t) kSources * kStride;
    std::vector<uint8_t> image(bytes);
    fill(image.data());
    cudaStream_t st = nullptr;
    CHECK(cudaSetDevice(0) == cudaSuccess && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
    // an empty list queues nothing and succeeds
    CHECK(core::memcpy_batch_async({}, {}, {}, st) == (CUDART_VERSION >= 13000));
    // the same card's memory
    uint8_t* dev0 = nullptr;
    CHECK(cudaMalloc(&dev0, bytes) == cudaSuccess && cudaMemcpy(dev0, image.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    run("same card", dev0, st);
    // page-locked host memory
    uint8_t* pinned = nullptr;
    CHECK(cudaHostAlloc((void**) &pinned, bytes, cudaHostAllocDefault) == cudaSuccess);
    std::memcpy(pinned, image.data(), bytes);
    run("page-locked host memory", pinned, st);
    // a second card's memory, when the cards reach each other
    int can = 0;
    if (n_dev >= 2 && cudaDeviceCanAccessPeer(&can, 0, 1) == cudaSuccess && can) {
        CHECK(cudaSetDevice(1) == cudaSuccess);
        uint8_t* dev1 = nullptr;
        CHECK(cudaMalloc(&dev1, bytes) == cudaSuccess && cudaMemcpy(dev1, image.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        CHECK(cudaSetDevice(0) == cudaSuccess);
        (void) cudaDeviceEnablePeerAccess(1, 0);
        (void) cudaGetLastError();
        run("second card", dev1, st);
        cudaSetDevice(1);
        cudaFree(dev1);
        cudaSetDevice(0);
    } else {
        std::printf("memcpy_batch_test: no second card that reaches the first: that source is not tried\n");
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
