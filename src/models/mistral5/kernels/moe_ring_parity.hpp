// src/models/mistral5/kernels/moe_ring_parity.hpp - observe the hand-off as the pool thread does, before any CUDA sync.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

#include <atomic>
#include <cmath>
#include <limits>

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
        // Submit the launch before polling mapped memory, including on drivers that batch launches.
        const auto status = cudaStreamQuery(nullptr);
        if (status != cudaSuccess && status != cudaErrorNotReady) throw std::runtime_error(cudaGetErrorString(status));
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
    // Reuse the mapped input space as the host's reply. Only pairs on the host may replace their output.
    constexpr int pairs = 4 * K;
    static_assert(pairs * W + 1 <= R * W);
    std::copy_n(x.data(), pairs * W + 1, h->x);
    for (int n : {1, 4, 16, pairs}) {
        std::vector<int32_t> selected(pairs);
        for (int i = 0; i < pairs; ++i) selected[i] = i * 17 % pairs < n;
        auto* ds = dev(selected);
        for (int offset : {0, 1}) {
            std::vector<float> want(pairs * W + 1, -2.f);
            cudaMemcpy(out, want.data(), want.size() * sizeof(float), cudaMemcpyHostToDevice);
            for (int i = 0; i < pairs; ++i)
                if (selected[i]) std::copy_n(h->x + i * W + offset, W, want.data() + i * W + offset);
            done.store(64, std::memory_order_release);
            auto merge = [&] {
                moe_merge(ds, 4, K, tab, d->x + offset, out + offset, W, &d->bell, seq, nullptr);
            };
            if (offset) {
                merge();
            } else {
                const double us = time_us(merge, 200);
                std::printf("bench moe_merge %d host pairs x %d: %.2f us, %.2f GB/s\n", n, W, us,
                            n * W * sizeof(float) / (us * 1000.0));
            }
            auto got = host(out, want.size());
            ok &= std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) == 0;
        }
        cudaFree(ds);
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
    // moe_plan_q8: bit-identical to native_quantize_q8_1 + moe_plan across 1..32 rows (incl. duplicate & off-card ids).
    {
        constexpr int NE = 512, MR = 32, MP = MR * K;
        const auto lat = rnd(MR * W, -2, 2, 77);
        std::vector<unsigned long long> htab(NE, 0);
        for (int e = 0; e < NE; ++e)
            if (e % 3 != 0) htab[(size_t) e] = 0x10000000ULL + (unsigned long long) e * 4096ULL;
        auto* dlat = dev(lat);
        auto* dtab = dev(htab);
        const size_t q8b = (size_t) MR * (W / 32) * 36;
        uint8_t *q0 = zeros<uint8_t>(q8b), *q1 = zeros<uint8_t>(q8b);
        unsigned long long *p0 = zeros<unsigned long long>(MP), *p1 = zeros<unsigned long long>(MP);
        int32_t *s0 = zeros<int32_t>(MP + 2), *s1 = zeros<int32_t>(MP + 2);
        int32_t *n0 = zeros<int32_t>(1), *n1 = zeros<int32_t>(1);
        int32_t *d0 = zeros<int32_t>(MP), *d1 = zeros<int32_t>(MP);
        int32_t *t0 = zeros<int32_t>(MP), *t1 = zeros<int32_t>(MP);
        uint32_t *c0 = zeros<uint32_t>(NE), *c1 = zeros<uint32_t>(NE);   // both tallies run on over the widths
        std::vector<uint32_t> want(NE, 0);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        for (int r : {1, 4, 6, 7, 9, 10, 12, 13, 16, 17, 32}) {
            std::vector<int32_t> rids((size_t) r * K);
            for (int i = 0; i < r * K; ++i) rids[(size_t) i] = (i * 37 + r * 13) % NE;
            for (const int32_t e : rids) want[(size_t) e] += htab[(size_t) e] != 0;
            auto* dr = dev(rids);
            basalt::kernels::native_quantize_q8_1(dlat, q0, W, r, st);
            basalt::kernels::moe_plan(dr, r, K, NE, dtab, p0, s0, n0, d0, t0, st, c0);
            moe_plan_q8(dr, r, dtab, dlat, q1, p1, s1, n1, d1, t1, st, c1);
            cudaStreamSynchronize(st);
            const size_t qb = (size_t) r * (W / 32) * 36;
            const auto hq0 = host(q0, qb), hq1 = host(q1, qb);
            const int ng0 = host(n0, 1)[0], ng1 = host(n1, 1)[0];
            ok &= hq0 == hq1 && ng0 == ng1;
            const auto hs0 = host(s0, (size_t) ng0 + 2), hs1 = host(s1, (size_t) ng0 + 2);
            const int ent = hs0[(size_t) ng0];
            ok &= hs0 == hs1 && host(p0, (size_t) ng0) == host(p1, (size_t) ng0) &&
                  host(d0, (size_t) ent) == host(d1, (size_t) ent) && host(t0, (size_t) ent) == host(t1, (size_t) ent);
            ok &= host(c0, NE) == want && host(c1, NE) == want;
            cudaFree(dr);
        }
        cudaStreamDestroy(st);
        cudaFree(c1), cudaFree(c0), cudaFree(t1), cudaFree(t0), cudaFree(d1), cudaFree(d0), cudaFree(n1), cudaFree(n0);
        cudaFree(s1), cudaFree(s0), cudaFree(p1), cudaFree(p0), cudaFree(q1), cudaFree(q0);
        cudaFree(dtab), cudaFree(dlat);
    }
    // moe_merge_combine: bitwise equal to moe_merge + latent_combine, matches FP64 reference, invariant across batch width
    // and row position, handles all-resident / partial / all-off-card / abort, and exercises WarmRanges prefetch.
    {
        constexpr int MR = 16, MP = MR * K;
        constexpr float eps = 1e-5f;
        struct CombinePayload {
            MoeBell bell;
            float host_rows[MP * W];
        };
        CombinePayload *ch = nullptr, *cd = nullptr;
        if (cudaHostAlloc((void**) &ch, sizeof(CombinePayload), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &cd, ch, 0) != cudaSuccess)
            throw std::runtime_error("moe_merge_combine mapped buffer");
        ch->bell = {};
        const auto h_card = rnd(MP * W, -1.5f, 1.5f, 101);
        const auto h_host = rnd(MP * W, -1.5f, 1.5f, 202);
        const auto h_w = rnd(MP, 0.05f, 0.5f, 303);
        const auto h_norm = rnd(W, 0.5f, 1.5f, 404);
        std::copy(h_host.begin(), h_host.end(), ch->host_rows);
        auto* d_card_src = dev(h_card);
        auto* d_card_work = zeros<float>(MP * W);
        auto* d_w = dev(h_w);
        auto* d_norm = dev(h_norm);
        auto* d_ref = zeros<float>(MR * W);
        auto* d_got = zeros<float>(MR * W);
        auto* d_tab = dev<unsigned long long>({1, 0});
        auto* d_seq = dev<uint32_t>({7});
        auto* d_warm0 = zeros<uint8_t>(4 * 1024 * 1024);
        auto* d_warm1 = zeros<uint8_t>(3 * 1024 * 1024);
        auto* d_warm2 = zeros<uint8_t>(4 * 1024 * 1024);
        WarmRanges wr;
        size_t budget = 16ull << 20;
        wr.add(d_warm0, 4 * 1024 * 1024, budget);
        wr.add(d_warm1, 3 * 1024 * 1024, budget);
        wr.add(d_warm2, 4 * 1024 * 1024, budget);
        std::atomic_ref<uint32_t>(ch->bell.done).store(7, std::memory_order_release);

        double max_abs_fp64 = 0.0, max_rel_fp64 = 0.0;
        std::vector<float> row0_single;
        for (int r : {1, 4, 8, 16}) {
            for (int mode = 0; mode < 3; ++mode) {   // 0: all resident, 1: mixed (some rows all resident), 2: all off-card
                std::vector<int32_t> rids((size_t) r * K, 0);
                for (int i = 0; i < r * K; ++i) {
                    const int row = i / K, slot = i % K;
                    if (mode == 0) rids[(size_t) i] = 0;
                    else if (mode == 2) rids[(size_t) i] = 1;
                    else rids[(size_t) i] = (row % 3 == 2) ? 0 : (((row + slot) & 1) ? 1 : 0);
                }
                auto* dr = dev(rids);
                cudaMemcpy(d_card_work, d_card_src, (size_t) r * K * W * sizeof(float), cudaMemcpyDeviceToDevice);
                moe_merge(dr, r, K, d_tab, cd->host_rows, d_card_work, W, &cd->bell, d_seq, nullptr);
                latent_combine(d_card_work, d_w, r, K, W, d_norm, eps, d_ref, nullptr);
                moe_merge_combine(dr, d_w, r, d_tab, cd->host_rows, d_card_src, d_norm, eps, d_got, &cd->bell, d_seq,
                                  nullptr, wr, 70);
                cudaDeviceSynchronize();
                const auto ref = host(d_ref, (size_t) r * W);
                const auto got = host(d_got, (size_t) r * W);
                ok &= std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
                if (mode == 1) {
                    if (r == 1) row0_single = got;
                    else ok &= std::memcmp(row0_single.data(), got.data(), (size_t) W * sizeof(float)) == 0;
                }
                std::vector<double> fp64((size_t) r * W);
                for (int row = 0; row < r; ++row) {
                    double ss = 0.0;
                    for (int col = 0; col < W; ++col) {
                        double s = 0.0;
                        for (int j = 0; j < K; ++j) {
                            const size_t idx = ((size_t) row * K + j) * W + col;
                            const double ev = rids[(size_t) row * K + j] ? (double) h_host[idx] : (double) h_card[idx];
                            s += (double) h_w[(size_t) row * K + j] * ev;
                        }
                        fp64[(size_t) row * W + col] = s;
                        ss += s * s;
                    }
                    const double inv = 1.0 / std::sqrt(ss / (double) W + (double) eps);
                    for (int col = 0; col < W; ++col) {
                        const double want = fp64[(size_t) row * W + col] * inv * (double) h_norm[(size_t) col];
                        fp64[(size_t) row * W + col] = want;
                        max_abs_fp64 = std::max(max_abs_fp64, std::abs((double) got[(size_t) row * W + col] - want));
                    }
                }
                max_rel_fp64 = std::max(max_rel_fp64, rel_err(got, fp64, 1e-2));
                if (r == 4 && mode == 1) {
                    const double sep_us = time_us([&] {
                        moe_merge(dr, r, K, d_tab, cd->host_rows, d_card_work, W, &cd->bell, d_seq, nullptr);
                        latent_combine(d_card_work, d_w, r, K, W, d_norm, eps, d_ref, nullptr);
                    }, 200);
                    const double fus_us = time_us([&] {
                        moe_merge_combine(dr, d_w, r, d_tab, cd->host_rows, d_card_src, d_norm, eps, d_got, &cd->bell,
                                          d_seq, nullptr, WarmRanges{}, 70);
                    }, 200);
                    const double bytes = (double) (r * K * W + r * W) * sizeof(float);
                    std::printf("bench moe_merge_combine (4x10x768 mixed): sep %.2f us (%.2f GB/s) -> fused %.2f us (%.2f GB/s)\n",
                                sep_us, bytes / (sep_us * 1000.0), fus_us, bytes / (fus_us * 1000.0));
                }
                cudaFree(dr);
            }
        }
        std::printf("parity moe_merge_combine vs FP64 ref: max_abs %.2e, max_rel %.2e (vs sep: bit-exact)\n",
                    max_abs_fp64, max_rel_fp64);
        ok &= max_rel_fp64 < 1e-4;
        // Abort path: unanswered bell with null host_rows must not fault and must fall back to card_rows.
        std::atomic_ref<uint32_t>(ch->bell.done).store(0, std::memory_order_release);
        std::atomic_ref<uint32_t>(ch->bell.abort).store(1, std::memory_order_release);
        auto* d_all_off = dev(std::vector<int32_t>(4 * K, 1));
        moe_merge_combine(d_all_off, d_w, 4, d_tab, nullptr, d_card_src, d_norm, eps, d_got, &cd->bell, d_seq, nullptr,
                          wr, 70);
        ok &= cudaDeviceSynchronize() == cudaSuccess;
        cudaFree(d_all_off);
        // Dropped slots (id -1) must yield 0 contribution even when card_rows holds Inf/NaN garbage.
        auto h_poison_card = h_card;
        auto h_drop_w = h_w;
        std::vector<int32_t> drop_ids(4 * K, 0);
        for (int i = 0; i < 4 * K; ++i) {
            if ((i % K) == 3 || (i % K) == 7) {
                drop_ids[(size_t) i] = -1;
                h_drop_w[(size_t) i] = 0.0f;
                for (int col = 0; col < W; ++col)
                    h_poison_card[(size_t) i * W + col] = (col & 1) ? std::numeric_limits<float>::infinity()
                                                                    : std::numeric_limits<float>::quiet_NaN();
            } else if ((i % K) == 2) {
                drop_ids[(size_t) i] = 1;
            }
        }
        auto* d_poison = dev(h_poison_card);
        auto* d_dw = dev(h_drop_w);
        auto* d_di = dev(drop_ids);
        std::atomic_ref<uint32_t>(ch->bell.abort).store(0, std::memory_order_release);
        std::atomic_ref<uint32_t>(ch->bell.done).store(7, std::memory_order_release);
        cudaMemcpy(d_card_work, d_poison, (size_t) 4 * K * W * sizeof(float), cudaMemcpyDeviceToDevice);
        moe_merge(d_di, 4, K, d_tab, cd->host_rows, d_card_work, W, &cd->bell, d_seq, nullptr);
        latent_combine(d_card_work, d_dw, 4, K, W, d_norm, eps, d_ref, nullptr);
        moe_merge_combine(d_di, d_dw, 4, d_tab, cd->host_rows, d_poison, d_norm, eps, d_got, &cd->bell, d_seq, nullptr,
                          wr, 70);
        ok &= cudaDeviceSynchronize() == cudaSuccess;
        const auto d_ref_h = host(d_ref, 4 * W);
        const auto d_got_h = host(d_got, 4 * W);
        ok &= std::memcmp(d_ref_h.data(), d_got_h.data(), d_ref_h.size() * sizeof(float)) == 0;
        for (float v : d_got_h) ok &= std::isfinite(v);
        cudaFree(d_poison);
        cudaFree(d_dw);
        cudaFree(d_di);
        cudaFree(d_warm2), cudaFree(d_warm1), cudaFree(d_warm0);
        cudaFree(d_seq), cudaFree(d_tab), cudaFree(d_got), cudaFree(d_ref);
        cudaFree(d_norm), cudaFree(d_w), cudaFree(d_card_work), cudaFree(d_card_src);
        cudaFreeHost(ch);
    }
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
