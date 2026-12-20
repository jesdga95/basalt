// src/models/mistral5/kernels/moe_ring_parity.hpp - observe the hand-off as the pool thread does, before any CUDA sync.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <atomic>

namespace basalt::models::mistral5::kernel_test {

inline bool test_moe_ring() {
    constexpr int W = 768, K = 10, R = kBatchCap;
    struct Payload {
        MoeBell bell;
        float x[R * W];
        int32_t ids[R * K];
    };
    Payload *h = nullptr, *d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(Payload), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess)
        throw std::runtime_error("moe_ring mapped buffer");
    h->bell = {};
    std::atomic_ref<uint32_t> ring(h->bell.ring), ticket(h->bell.ticket), done(h->bell.done);
    const auto x = rnd(2 * R * W, -1, 1, 42);
    std::vector<int32_t> ids(2 * R * K, 0);
    for (int i = 0; i < 2 * R * K; ++i)
        if (i / K % R % 3 != 1) ids[i] = i / (R * K) + 1;
    auto* dx = dev(x);
    auto* di = dev(ids);
    auto* tab = dev<unsigned long long>({1, 0, 0});
    auto* seq = dev<uint32_t>({UINT32_MAX});
    auto* out = zeros<float>(R * K * W);
    ck("moe_ring buffers");
    bool ok = true;
    auto publish = [&](int r, int layer, int offset) {
        moe_ring(di + offset * K, r, K, tab, dx + offset * W, W, layer, d->x, d->ids, &d->bell, seq, nullptr);
    };
    // A local row alone has nothing to send. Each following visit changes the bytes of every off-card row.
    publish(1, 0, 1);
    ok &= cudaDeviceSynchronize() == cudaSuccess && !ring.load() && !ticket.load();
    for (int v = 0; v < 64; ++v) {
        const int r = v < 32 ? 4 : R, off = (v % 2) * R;
        std::fill_n(h->x, r * W, -2.f);
        std::fill_n(h->ids, r * K, -1);
        publish(r, v, off);
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!ring.load(std::memory_order_acquire))
            if (std::chrono::steady_clock::now() > end) throw std::runtime_error("moe_ring timed out");
        ok &= ring.load() == (1u | (uint32_t) v << 8 | (uint32_t) r << 16);
        ok &= ticket.load(std::memory_order_relaxed) == (uint32_t) v + 1;
        ok &= std::equal(h->ids, h->ids + r * K, ids.data() + off * K);
        for (int i = 0; i < r * W; ++i) ok &= h->x[i] == (i / W % 3 == 1 ? -2.f : x[off * W + i]);
        ring.store(0, std::memory_order_relaxed);
        done.store(v + 1, std::memory_order_release);
    }
    // Abort releases the unanswered visit. A later visit must leave the payload and the unanswered ticket alone.
    publish(4, 3, 0);
    if (cudaDeviceSynchronize() != cudaSuccess || !ring.load()) throw std::runtime_error("moe_ring unanswered visit");
    std::atomic_ref<uint32_t>(h->bell.abort).store(1, std::memory_order_release);
    moe_merge(di, 4, K, tab, nullptr, out, W, &d->bell, seq, nullptr);
    publish(4, 5, R);
    ok &= cudaDeviceSynchronize() == cudaSuccess && ticket.load() == 65 && ring.load() == (1u | 3u << 8 | 4u << 16);
    ok &= std::equal(h->ids, h->ids + 4 * K, ids.data()) && std::equal(h->x, h->x + W, x.data());
    cudaFree(out), cudaFree(seq), cudaFree(tab), cudaFree(di), cudaFree(dx), cudaFreeHost(h);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
