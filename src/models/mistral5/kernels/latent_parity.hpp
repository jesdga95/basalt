// src/models/mistral5/kernels/latent_parity.hpp - weighted expert rows and latent normalization.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_latent_combine() {
    constexpr int R = 5, K = 10, L = 768;
    constexpr float eps = 1e-5f;
    auto e = seeded_uniform((size_t) R * K * L, -1, 1, 8), wr = seeded_uniform((size_t) R * K, 0, 1, 9), nm = seeded_uniform(L, 0.5f, 1.5f, 10);
    float *d_e = dev(e), *d_wr = dev(wr), *d_nm = dev(nm), *d_lc = zeros<float>((size_t) R * L);
    latent_combine(d_e, d_wr, R, K, L, d_nm, eps, d_lc, nullptr);
    std::vector<double> lc((size_t) R * L);
    for (int r = 0; r < R; ++r) {
        double ss = 0;
        for (int i = 0; i < L; ++i) {
            double v = 0;
            for (int j = 0; j < K; ++j) v += (double) wr[(size_t) r * K + j] * e[((size_t) r * K + j) * L + i];
            lc[(size_t) r * L + i] = v;
            ss += v * v;
        }
        for (int i = 0; i < L; ++i) lc[(size_t) r * L + i] *= nm[i] / std::sqrt(ss / L + eps);
    }
    const auto combined = host(d_lc, lc.size());
    bool ok = rel_err(combined, lc, 1e-2) < 1e-4;
    report_error("latent_combine", combined, lc);
    ok &= fnv1a64(combined.data(), combined.size() * sizeof(float)) == 0x2c602836f1c6f21cull;
    // A zero-weight slot exercises the general kernel with the same nonzero contributions.
    std::vector<float> padded(R * (K + 1) * L), weights(R * (K + 1));
    for (int r = 0; r < R; ++r) {
        std::copy_n(e.data() + r * K * L, K * L, padded.data() + r * (K + 1) * L);
        std::copy_n(wr.data() + r * K, K, weights.data() + r * (K + 1));
    }
    float *pe = dev(padded), *pw = dev(weights);
    latent_combine(pe, pw, R, K + 1, L, d_nm, eps, d_lc, nullptr);
    ok &= std::memcmp(host(d_lc, lc.size()).data(), combined.data(), combined.size() * sizeof(float)) == 0;
    cudaFree(pe), cudaFree(pw);
    for (int n : {1, 4}) {
        const int off = R - n;
        auto run = [&] {
            latent_combine(d_e + off * K * L, d_wr + off * K, n, K, L, d_nm, eps, d_lc, nullptr);
        };
        run();
        ok &= std::memcmp(host(d_lc, n * L).data(), combined.data() + off * L, n * L * sizeof(float)) == 0;
        const double us = time_us(run, 1000);
        const double bytes = 4. * (n * (K * L + K + L) + L);
        std::printf("bench latent_combine T%d %.3f us %.1f effective GB/s\n", n, us, bytes / (us * 1000.));
    }
    // Mix device and mapped pairs, poisoning the unused side. Shift the same last row through every window position.
    float *mapped = nullptr, *remote = nullptr;
    if (cudaHostAlloc((void**) &mapped, e.size() * sizeof(float), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void**) &remote, mapped, 0) != cudaSuccess)
        throw std::runtime_error("latent merge mapped buffer");
    auto local = e;
    std::vector<int32_t> ids(R * K);
    for (int p = 0; p < R * K; ++p) {
        const bool away = p / K == 2 || (p / K != 1 && p % 3 == 0);
        ids[p] = away ? 1 : 0;
        for (int i = p * L; i < (p + 1) * L; ++i) {
            mapped[i] = away ? e[i] : 42.f;
            if (away) local[i] = -42.f;
        }
    }
    auto* parts = dev(local);
    auto* picks = dev(ids);
    auto* table = dev<unsigned long long>({1, 0});
    auto* ticket = dev<uint32_t>({7});
    MoeBell done{};
    done.done = 7;
    auto* bell = dev<MoeBell>({done});
    auto* scratch = zeros<float>(R * K * L);
    for (int n : {1, 2, 3, 4}) {
        const int start = (R - n) * K;
        auto fuse = [&] {
            latent_merge_mapped(parts + start * L, remote + start * L, picks + start, table, bell, ticket,
                                d_wr + start, n, d_nm, eps, d_lc, nullptr);
        };
        auto separate = [&] {
            moe_merge(picks + start, n, K, table, remote + start * L, scratch, L, bell, ticket, nullptr);
            latent_combine(scratch, d_wr + start, n, K, L, d_nm, eps, d_lc, nullptr);
        };
        cudaMemcpy(scratch, parts + start * L, n * K * L * sizeof(float), cudaMemcpyDeviceToDevice);
        separate();
        const auto old = host(d_lc, n * L);
        cudaMemset(d_lc, 0, n * L * sizeof(float));
        fuse();
        const auto got = host(d_lc, n * L);
        ok &= std::memcmp(got.data(), old.data(), n * L * sizeof(float)) == 0;
        ok &= std::memcmp(got.data(), combined.data() + (R - n) * L, n * L * sizeof(float)) == 0;
        const std::vector<double> ref(lc.end() - n * L, lc.end());
        report_error("latent_merge_mapped", got, ref);
        const double before = time_us(separate, 500), after = time_us(fuse, 500);
        const double bytes = 4. * (n * (K * L + K + L) + L);
        std::printf("bench mapped T%d %.3f -> %.3f us %.1f effective GB/s\n", n, before, after, bytes / (after * 1000.));
    }
    cudaFree(parts), cudaFree(picks), cudaFree(table), cudaFree(ticket), cudaFree(bell), cudaFree(scratch);
    cudaFreeHost(mapped);
    cudaFree(d_e), cudaFree(d_wr), cudaFree(d_nm), cudaFree(d_lc);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
