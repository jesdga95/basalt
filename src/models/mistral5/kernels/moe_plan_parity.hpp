// src/models/mistral5/kernels/moe_plan_parity.hpp - stable route groups and latent quantization.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_moe_plan_q8() {
    namespace bk = basalt::kernels;
    constexpr int W = 768, K = 10, E = 512;
    cudaStream_t stream;
    if (cudaStreamCreate(&stream) != cudaSuccess) throw std::runtime_error("moe_plan_q8 stream");
    auto x = seeded_uniform(kSoloRows * W, -1.f, 1.f, 57);
    std::fill_n(x.begin(), 32, 0.f);
    auto* lat = dev(x);
    Rng rng(58);
    bool ok = true;
    // Exercise both sides of each dispatch boundary, including a partially
    // filled last warp and all 320 destinations. Repeated ids span warps.
    for (int rows : {1, 4, 6, 7, 9, 10, 12, 13, kRows, kRows + 1, kSoloRows - 1, kSoloRows}) {
        const int pairs = rows * K;
        const size_t bytes = bk::native_q8_1_bytes(W, rows);
        for (int mode = 0; mode < 4; ++mode) {
            std::vector<unsigned long long> table(E), groups;
            std::vector<int32_t> ids(pairs), order, starts, tokens;
            for (int e = 0; e < E; ++e)
                if (mode != 0 && (mode != 1 || e % 3)) table[e] = (unsigned long long) (e + 1) << 8;
            for (int i = 0; i < pairs; ++i) {
                ids[i] = mode == 2 ? i : mode == 3 ? E - 1 - i % K : (int32_t) (rng.next() % E);
                if (table[ids[i]]) order.push_back(i);
            }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
            for (int i : order) {
                if (groups.empty() || groups.back() != table[ids[i]]) {
                    groups.push_back(table[ids[i]]);
                    starts.push_back((int32_t) tokens.size());
                }
                tokens.push_back(i / K);
            }
            starts.insert(starts.end(), 2, (int32_t) order.size());
            auto* tab = dev(table);
            auto* routes = dev(ids);
            std::vector<uint8_t> reference;
            for (bool fused : {false, true}) {
                auto* ptr = zeros<unsigned long long>(pairs);
                auto *start = zeros<int32_t>(pairs + 2), *ng = zeros<int32_t>(1);
                auto *dst = zeros<int32_t>(pairs), *tok = zeros<int32_t>(pairs);
                auto* codes = zeros<uint8_t>(bytes);
                const auto run = [&] {
                    if (fused) {
                        moe_plan_q8(routes, rows, tab, lat, codes, ptr, start, ng, dst, tok, stream);
                    } else {
                        bk::native_quantize_q8_1(lat, codes, W, rows, stream);
                        bk::moe_plan(routes, rows, K, E, tab, ptr, start, ng, dst, tok, stream);
                    }
                };
                run();
                if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("moe_plan_q8 launch");
                bool same = host(ng, 1)[0] == (int32_t) groups.size() && host(start, starts.size()) == starts;
                if (!order.empty())
                    same &= host(ptr, groups.size()) == groups && host(dst, order.size()) == order && host(tok, tokens.size()) == tokens;
                if (fused) same &= host(codes, bytes) == reference;
                else reference = host(codes, bytes);
                if (!same) std::printf("moe_plan_q8 mismatch: rows=%d mode=%d fused=%d\n", rows, mode, (int) fused);
                ok &= same;
                if (rows == kSoloRows && mode == 1)
                    std::printf("bench moe_plan_q8 %d rows %s: %.2f us\n", rows, fused ? "fused" : "separate", time_us(run, 100));
                cudaFree(ptr), cudaFree(start), cudaFree(ng), cudaFree(dst), cudaFree(tok), cudaFree(codes);
            }
            cudaFree(tab), cudaFree(routes);
        }
    }
    cudaFree(lat);
    cudaStreamDestroy(stream);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
