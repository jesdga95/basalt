// src/models/mistral5/kernels/dflash_ops_parity.hpp - the block drafter's glue (dflash_ops.hpp) against host loops, bit for
// bit: the rows' positions and tokens, rows picked out of a window, a subset head's candidates turned into tokens.
#pragma once

#include "basalt/kernels/logprobs.hpp"
#include "dflash_ops.hpp"
#include "kernel_test.hpp"

namespace basalt::models::mistral5::kernel_test {

inline bool test_dflash_ops(bool bench) {
    bool ok = true;
    Rng rng(91);

    // rows: four sessions' runs of unequal length side by side
    constexpr int kRuns = 4, kMask = 999;
    const int len[kRuns] = {kRows, 5, 1, 11};
    RowRuns runs;
    runs.at.n = kRuns;
    for (int k = 0; k < kRuns; ++k) {
        runs.at.row0[k + 1] = runs.at.row0[k] + len[k];
        runs.pos0[k] = 1000 + 4099 * k;
        runs.first[k] = 7 + k;
    }
    const int rows = runs.at.row0[kRuns];
    int32_t *d_pos = zeros<int32_t>((size_t) rows * 3), *d_tok = zeros<int32_t>((size_t) rows);
    dflash_rows(d_pos, d_tok, runs, kMask, nullptr);
    const auto pos = host(d_pos, (size_t) rows * 3), tok = host(d_tok, (size_t) rows);
    for (int k = 0; k < kRuns; ++k)
        for (int i = 0; i < len[k]; ++i) {
            const size_t r = (size_t) (runs.at.row0[k] + i);
            const int32_t want = (int32_t) runs.pos0[k] + i;
            ok = ok && pos[r * 3] == want && pos[r * 3 + 1] == want && pos[r * 3 + 2] == want &&
                 tok[r] == (i == 0 ? runs.first[k] : kMask);
        }

    // gathered rows: 80 of a batch window's rows, each five readouts of the model's width in BF16
    constexpr int64_t kBytes = 5 * 3072 * 2;
    constexpr int kPicked = 80;
    std::vector<uint8_t> src((size_t) kBatchCap * kBytes);
    for (uint8_t& b : src) b = (uint8_t) rng.next();
    RowList at;
    for (int r = 0; r < kPicked; ++r) at.row[r] = (r * 37 + 5) % kBatchCap;
    uint8_t *d_src = dev(src), *d_dst = zeros<uint8_t>((size_t) kPicked * kBytes);
    gather_rows(d_dst, d_src, at, kPicked, kBytes, nullptr);
    const auto got = host(d_dst, (size_t) kPicked * kBytes);
    for (int r = 0; r < kPicked; ++r)
        ok = ok && std::memcmp(got.data() + (size_t) r * kBytes, src.data() + (size_t) at.row[r] * kBytes, (size_t) kBytes) == 0;

    // candidates: a block's draft rows of 32 candidates, some past their row's end (an id below 0); every other float stays.
    // The map stays inside the head, so the bench can map its own output again.
    constexpr int kStride = basalt::kernels::kLogprobStride, kTop = 32, kDraftRows = kRows - 1, kHead = 4096;
    std::vector<int32_t> map((size_t) kHead);
    for (int i = 0; i < kHead; ++i) map[(size_t) i] = (i * 5 + 3) % kHead;
    std::vector<float> lp((size_t) kDraftRows * kStride);
    for (float& x : lp) x = rng.unit();
    for (int r = 0; r < kDraftRows; ++r)
        for (int c = 0; c < kTop; ++c) {
            const int32_t id = (r + c) % 7 == 0 ? -1 : (int32_t) (rng.next() % kHead);
            std::memcpy(&lp[(size_t) r * kStride + 2 + 2 * c], &id, 4);
        }
    std::vector<float> want = lp;
    for (int r = 0; r < kDraftRows; ++r)
        for (int c = 0; c < kTop; ++c) {
            float* const slot = &want[(size_t) r * kStride + 2 + 2 * c];
            int32_t id;
            std::memcpy(&id, slot, 4);
            if (id >= 0) std::memcpy(slot, &map[(size_t) id], 4);
        }
    float* d_lp = dev(lp);
    int32_t* d_map = dev(map);
    map_candidates(d_lp, kStride, kDraftRows, kTop, d_map, nullptr);
    const auto mapped = host(d_lp, lp.size());
    ok = ok && std::memcmp(mapped.data(), want.data(), lp.size() * sizeof(float)) == 0;

    if (bench) {
        const double rows_us = time_us([&] { dflash_rows(d_pos, d_tok, runs, kMask, nullptr); });
        const double gather_us = time_us([&] { gather_rows(d_dst, d_src, at, kPicked, kBytes, nullptr); });
        const double map_us = time_us([&] { map_candidates(d_lp, kStride, kDraftRows, kTop, d_map, nullptr); });
        std::printf("bench dflash_rows %d rows: %.2f us\n", rows, rows_us);
        std::printf("bench gather_rows %d rows x %lld B: %.2f us, %.1f effective GB/s\n", kPicked, (long long) kBytes, gather_us,
                    2.0 * kPicked * (double) kBytes / (gather_us * 1000.0));
        std::printf("bench map_candidates %d rows x %d: %.2f us\n", kDraftRows, kTop, map_us);
    }
    for (void* p : {(void*) d_pos, (void*) d_tok, (void*) d_src, (void*) d_dst, (void*) d_lp, (void*) d_map}) cudaFree(p);
    return ok;
}

}  // namespace basalt::models::mistral5::kernel_test
