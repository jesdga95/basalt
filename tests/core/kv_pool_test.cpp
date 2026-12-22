// core::KvPool: takes stop at the budget with nothing counted, gives never go below zero, and a smaller budget leaves no
// free bytes until enough are given back (CPU only).
#include "basalt/core/kv_pool.hpp"

#include <cstdio>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    basalt::core::KvPool p;
    check(p.free() == 0 && !p.take(1) && p.take(0), "an empty pool takes nothing but zero");
    p.set_budget(100);
    check(p.take(60) && p.taken() == 60 && p.free() == 40, "a take within the budget");
    check(!p.take(41) && p.taken() == 60, "a take past the budget counts nothing");
    check(p.take(40) && p.free() == 0, "the last byte");
    p.give(30);
    check(p.taken() == 70 && p.free() == 30, "a give");
    p.set_budget(50);
    check(p.free() == 0 && !p.take(1), "a budget below what is taken leaves nothing free");
    p.give(1000);
    check(p.taken() == 0 && p.free() == 50, "a give never goes below zero");

    using basalt::core::KvCardNeed;
    using basalt::core::kv_pool_fits_after;
    check(kv_pool_fits_after(nullptr, 0) == -1, "no cards reports unknown");
    {
        const KvCardNeed ok{500, 500, 100};
        check(kv_pool_fits_after(&ok, 1) == -1, "card already fits is not pool-limited");
    }
    {
        // A slightly larger request fits once the single running slot's backing returns to the pool.
        const KvCardNeed c{1090ull << 20, 957ull << 20, 1088ull << 20};
        check(kv_pool_fits_after(&c, 1) == 1, "free plus running slot covers incoming request");
    }
    {
        const KvCardNeed exact{1000, 400, 600};
        const KvCardNeed one_over{1001, 400, 600};
        check(kv_pool_fits_after(&exact, 1) == 1, "exact fit after release");
        check(kv_pool_fits_after(&one_over, 1) == 0, "one byte short after release");
    }
    {
        // 250K request beside short decoders: no single decoder's end covers it
        const KvCardNeed c{2250ull << 20, 1260ull << 20, 190ull << 20};
        check(kv_pool_fits_after(&c, 1) == 0, "short decoder release does not cover large request");
    }
    {
        const KvCardNeed fit_split[2] = {{500, 600, 100}, {800, 500, 400}};
        const KvCardNeed short_split[2] = {{500, 600, 100}, {800, 500, 200}};
        const KvCardNeed none_short[2] = {{500, 600, 100}, {400, 500, 200}};
        check(kv_pool_fits_after(fit_split, 2) == 1, "multi-card fit when only second card is short");
        check(kv_pool_fits_after(short_split, 2) == 0, "multi-card short when second card stays short");
        check(kv_pool_fits_after(none_short, 2) == -1, "multi-card unknown when no card is short");
    }
    {
        const uint64_t hi = ~uint64_t{0};
        const KvCardNeed no_overflow_fit{hi, 10, hi - 10};
        const KvCardNeed no_overflow_short{hi, 10, hi - 11};
        check(kv_pool_fits_after(&no_overflow_fit, 1) == 1, "overflow-safe exact fit");
        check(kv_pool_fits_after(&no_overflow_short, 1) == 0, "overflow-safe short");
    }
    {
        // Two-constraint side-0 model (rings need driver VRAM only; combined rings + KV uses floor + VRAM):
        // 100 MiB floor free, 40 MiB VRAM free, ring needs 50 MiB, KV needs 80 MiB; freed 40 MiB goes into floor only (0 VRAM).
        const KvCardNeed floor_only[2] = {{50, 40, 0}, {130, 140, 40}};
        check(kv_pool_fits_after(floor_only, 2) == 0, "rings cannot consume KV floor pages");
        // Same, but 20 MiB of freed pages return to driver VRAM: rings fit (40 + 20 >= 50) and combined fits (140 + 40 >= 130).
        const KvCardNeed vram_freed[2] = {{50, 40, 20}, {130, 140, 40}};
        check(kv_pool_fits_after(vram_freed, 2) == 1, "rings and KV both fit when VRAM is released");
        // Rings alone fit (40 + 20 >= 50), but combined rings + KV exceeds total room (50 floor + 40 VRAM + 20 freed < 130).
        const KvCardNeed combined_short[2] = {{50, 40, 20}, {130, 90, 20}};
        check(kv_pool_fits_after(combined_short, 2) == 0, "combined rings + KV cannot double-spend VRAM");
    }

    if (fails == 0) std::printf("kv_pool_test: ok\n");
    return fails == 0 ? 0 : 1;
}
