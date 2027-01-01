// src/models/mistral5/kernels/prompt_group_parity.hpp - a layer's expert products in groups of experts, the way PromptPath::group()
// stages them: ids_in_range against the host, then the products of the groups bit for bit against one product of the whole layer.
#pragma once

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_ids_in_range(bool bench) {
    bool ok = true;
    Rng rng(41);
    for (const int n : {1, 255, 4097, 81920}) {
        std::vector<int32_t> ids((size_t) n);
        for (int32_t& e : ids) e = (int32_t) (rng.next() % 513) - 1;   // (-1: a pair another card computes)
        int32_t *d_ids = dev(ids), *d_out = zeros<int32_t>((size_t) n + 1);
        const int32_t guard = 0x5a5a5a5a;
        cudaMemcpy(d_out + n, &guard, sizeof guard, cudaMemcpyHostToDevice);
        for (const int lo : {0, 64, 448}) {
            ids_in_range(d_ids, n, lo, lo + 64, d_out, nullptr);
            const auto got = host(d_out, (size_t) n + 1);
            for (int i = 0; i < n; ++i) ok &= got[(size_t) i] == (ids[(size_t) i] >= lo && ids[(size_t) i] < lo + 64 ? ids[(size_t) i] : -1);
            ok &= got[(size_t) n] == guard;
        }
        if (bench && n == 81920) {
            const double us = time_us([&] { ids_in_range(d_ids, n, 64, 128, d_out, nullptr); }, 1000);
            std::printf("bench ids_in_range n=%d %.3f us %.1f GB/s\n", n, us, 8. * n / (us * 1000.));
        }
        cudaFree(d_ids), cudaFree(d_out);
    }
    return ok;
}

// `L` latent values, `F` hidden ones, `R` rows that each choose 10 of 512 experts.
inline bool test_grouped_products(int L, int F, int R, int group, bool bench) {
    namespace bk = basalt::kernels;
    namespace mx = basalt::prefill::mxfp8;
    constexpr int NE = 512, K = 10, kDistinct = 16, kMxfp4 = 39;
    constexpr float kCap = 16.f;
    bk::NativeExpertLayout lay = bk::native_expert_layout(kMxfp4, kMxfp4, L, F);
    bk::native_expert_gateless(lay, kCap);
    Rng rng(77);
    std::vector<uint8_t> blobs((size_t) kDistinct * lay.bytes);
    for (size_t o = 0; o + 17 <= blobs.size(); o += 17) {
        blobs[o] = (uint8_t) (123 + (rng.next() & 3));
        for (int h = 0; h < 2; ++h) {
            const uint64_t x = rng.next();
            std::memcpy(blobs.data() + o + 1 + 8 * h, &x, 8);
        }
    }
    uint8_t* d_blobs = dev(blobs);
    std::vector<unsigned long long> up_h(NE), dn_h(NE);
    for (int e = 0; e < NE; ++e) {
        up_h[(size_t) e] = (unsigned long long) (uintptr_t) (d_blobs + (size_t) (e * 7 % kDistinct) * lay.bytes);
        dn_h[(size_t) e] = up_h[(size_t) e] + (unsigned long long) lay.down_off;
    }
    std::vector<int32_t> ids((size_t) R * K);
    for (int r = 0; r < R; ++r)
        for (int j = 0; j < K; ++j) {
            int32_t* row = ids.data() + (size_t) r * K;
            do row[j] = (int32_t) (rng.next() % NE);
            while (std::find(row, row + j, row[j]) != row + j);
        }
    const size_t P = (size_t) R * K;
    unsigned long long *d_up = dev(up_h), *d_dn = dev(dn_h);
    float *d_lat = dev(seeded_uniform((size_t) R * L, -6.f, 6.f, 5)), *d_out = zeros<float>(P * L);
    int32_t *d_ids = dev(ids), *d_part = zeros<int32_t>(P), *bounds = zeros<int32_t>(NE + 1), *tok = zeros<int32_t>(P),
            *dst = zeros<int32_t>(P), *blk = zeros<int32_t>(NE + 1);
    uint8_t *scratch = zeros<uint8_t>(bk::moe_sort_scratch((int) P, NE)), *xq = zeros<uint8_t>(mx::act_bytes(R, L)),
            *hidden = zeros<uint8_t>(mx::act_bytes((int64_t) P, F));
    const auto product = [&](const int32_t* pick, int rows) {
        const int64_t pairs = (int64_t) rows * K;
        bk::moe_sort(pick, rows, K, NE, scratch, bounds, tok, dst, nullptr, nullptr);
        mx::plan_blocks_w4(bounds, NE, blk, nullptr);
        mx::Product up;
        up.blobs = d_up, up.w_rows = F, up.w_cols = L, up.n = NE;
        up.act = xq, up.act_rows = rows, up.bounds = bounds, up.blk_off = blk, up.blocks = mx::max_blocks_w4(pairs, NE);
        up.ids = tok, up.w_mxfp4 = true, up.relu2_act = hidden, up.relu2_rows = pairs, up.relu2_cap = kCap;
        mx::run(up, nullptr);
        mx::Product dn = up;
        dn.relu2_act = nullptr, dn.blobs = d_dn, dn.w_rows = L, dn.w_cols = F;
        dn.act = hidden, dn.act_rows = pairs, dn.ids = nullptr, dn.dst_ids = dst, dn.dst = d_out, dn.ld_dst = L;
        mx::run(dn, nullptr);
    };
    const auto grouped = [&](int rows) {
        for (int lo = 0; lo < NE; lo += group) {
            ids_in_range(d_ids, (int64_t) rows * K, lo, lo + group, d_part, nullptr);
            product(d_part, rows);
        }
    };
    mx::quantize_tokens(d_lat, R, L, L, xq, nullptr);
    product(d_ids, R);
    const auto whole = host(d_out, P * L);
    cudaMemset(d_out, 0xff, P * L * sizeof(float));   // NaN: a row no group writes does not compare equal
    grouped(R);
    bool ok = std::memcmp(host(d_out, P * L).data(), whole.data(), P * L * sizeof(float)) == 0;
    double whole_us = 0, group_us = 0;
    if (bench) {
        whole_us = time_us([&] { product(d_ids, R); }, 10);
        group_us = time_us([&] { grouped(R); }, 10);
        std::printf("bench expert products latent=%d rows=%d: whole layer %.1f us, groups of %d %.1f us\n", L, R, whole_us, group, group_us);
    }
    for (const int rows : {1, 333}) {   // fewer rows: the same bits for the rows they share
        mx::quantize_tokens(d_lat, rows, L, L, xq, nullptr);
        cudaMemset(d_out, 0xff, (size_t) rows * K * L * sizeof(float));
        grouped(rows);
        ok &= std::memcmp(host(d_out, (size_t) rows * K * L).data(), whole.data(), (size_t) rows * K * L * sizeof(float)) == 0;
    }
    for (void* p : {(void*) d_blobs, (void*) d_up, (void*) d_dn, (void*) d_lat, (void*) d_out, (void*) d_ids, (void*) d_part, (void*) bounds,
                    (void*) tok, (void*) dst, (void*) blk, (void*) scratch, (void*) xq, (void*) hidden})
        cudaFree(p);
    ck("grouped expert products");
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
