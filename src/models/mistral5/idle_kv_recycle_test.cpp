// src/models/mistral5/idle_kv_recycle_test.cpp - host tests for idle batch-slot KV recycling rules.
#include "models/mistral5/idle_kv_recycle.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

using basalt::models::mistral5::idle_kv_fits_after;
using basalt::models::mistral5::idle_kv_keep_on_trim;
using basalt::models::mistral5::idle_kv_prompt_need_vram;
using basalt::models::mistral5::idle_kv_releasable_vram;
using basalt::models::mistral5::idle_kv_stop_for_reservoir_floor;
using basalt::models::mistral5::idle_kv_vram_satisfied;

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

}  // namespace

int main() {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    constexpr uint64_t kMiB = 1ull << 20;

    // Only usable multi-slot kv_trim(0) outside an external VRAM loan keeps backing.
    check(idle_kv_keep_on_trim(0, 64, true, false), "multi-slot trim(0) keeps backing");
    check(idle_kv_keep_on_trim(0, 2, true, false), "two-slot trim(0) keeps backing");
    check(!idle_kv_keep_on_trim(0, 1, true, false), "single-slot trim(0) does not recycle");
    check(!idle_kv_keep_on_trim(1, 64, true, false), "non-zero trim does not mark idle");
    check(!idle_kv_keep_on_trim(0, 64, false, false), "unusable KV does not recycle");
    check(!idle_kv_keep_on_trim(0, 64, true, true), "external VRAM loan blocks idle recycle");

    // VRAM headroom check with and without reservoir free bytes, plus overflow/underflow boundaries.
    check(idle_kv_vram_satisfied(100 * kMiB, 600 * kMiB, 700 * kMiB, 0, false), "exact raw VRAM satisfies");
    check(!idle_kv_vram_satisfied(100 * kMiB, 600 * kMiB, 699 * kMiB, 50 * kMiB, false),
          "reservoir bytes ignored when count_reservoir is false");
    check(idle_kv_vram_satisfied(100 * kMiB, 600 * kMiB, 699 * kMiB, 1 * kMiB, true),
          "reservoir bytes counted when count_reservoir is true");
    check(!idle_kv_vram_satisfied(1 * kMiB, 600 * kMiB, 599 * kMiB, 0, false),
          "keep_free above free_bytes does not underflow");
    check(idle_kv_vram_satisfied(10 * kMiB, 20 * kMiB, kMax - 5, 100, true),
          "free_bytes + reservoir_free saturates instead of wrapping");
    check(idle_kv_vram_satisfied(0, 0, 0, 0, false), "zero need and floor always satisfied");

    // Stop draining idle slots into a full KV reservoir floor when raw VRAM is requested.
    check(idle_kv_stop_for_reservoir_floor(false, 0, 1, 0, true, 16, 16),
          "stops at full reservoir floor for raw VRAM need");
    check(idle_kv_stop_for_reservoir_floor(false, 0, 0, 600 * kMiB, true, 12, 16),
          "stops below reservoir floor for raw keep_free need");
    check(!idle_kv_stop_for_reservoir_floor(false, 0, 1, 0, true, 17, 16),
          "allows reclaiming above reservoir floor");
    check(!idle_kv_stop_for_reservoir_floor(false, 0, 1, 0, false, 0, 0),
          "allows reclaiming when reservoir is inactive");
    check(!idle_kv_stop_for_reservoir_floor(true, 0, 1, 0, true, 16, 16),
          "allows reclaiming when caller counts reservoir pages");
    check(!idle_kv_stop_for_reservoir_floor(false, 1, 0, 600 * kMiB, true, 16, 16),
          "allows reclaiming when caller needs KV pool budget");

    // Releasable raw CUDA VRAM above a KV reservoir floor (overflow-safe).
    check(idle_kv_releasable_vram(false, 0, 0, 0) == kMax, "inactive reservoir releases raw VRAM");
    check(idle_kv_releasable_vram(true, 16, 16, 2 * kMiB) == 0, "at floor releases zero raw VRAM");
    check(idle_kv_releasable_vram(true, 12, 16, 2 * kMiB) == 0, "below floor releases zero raw VRAM");
    check(idle_kv_releasable_vram(true, 19, 16, 2 * kMiB) == 6 * kMiB, "above floor releases exact granule bytes");
    check(idle_kv_releasable_vram(true, kMax, 0, 2 * kMiB) == kMax, "above-floor byte multiply saturates");

    // PromptPath subtracts lent_bytes() when asking reclaim_idle_kv for raw CUDA free bytes.
    check(idle_kv_prompt_need_vram(500 * kMiB, 200 * kMiB) == 300 * kMiB, "subtracts partial lent bytes");
    check(idle_kv_prompt_need_vram(500 * kMiB, 500 * kMiB) == 0, "equal lent bytes yields zero");
    check(idle_kv_prompt_need_vram(500 * kMiB, 700 * kMiB) == 0, "excess lent bytes clamps at zero");

    // kv_fits_after adds idle-kept reclaimable bytes with saturation and no double-counted unmapped bytes.
    check(idle_kv_fits_after(100 * kMiB, 50 * kMiB, 140 * kMiB, 290 * kMiB), "exact sum fits");
    check(!idle_kv_fits_after(100 * kMiB, 50 * kMiB, 139 * kMiB, 290 * kMiB), "one MiB short refuses");
    check(idle_kv_fits_after(kMax - 10, 20, 30, kMax), "pool + freed + reclaimable saturates");

    if (g_fail != 0) return 1;
    std::printf("idle_kv_recycle_test: ok\n");
    return 0;
}
