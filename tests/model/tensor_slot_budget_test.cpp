// The same TP bill before loading and while admitting slot 1. No CUDA or model files.
#include "tensor_budget.hpp"
#include "split_budget.hpp"
#include <cstdio>

using namespace basalt::models::qwen4exp::generate;

int main() {
    constexpr uint64_t mib = 1ull << 20;
    constexpr int64_t all = 10240;
    constexpr uint64_t half = 884752, stride = 884992;
    // One guard per cache, including when the slots alone fill a page exactly.
    if (tensor_cache_bytes(stride, all) != 8644 * mib || tensor_cache_bytes(2 * mib, 1) != 4 * mib ||
        tensor_cache_bytes(stride, 0) != 0 || tensor_cache_bytes(UINT64_MAX, 2) != UINT64_MAX) return 1;

    // Synthetic two-slot boundary. Graphs return the shortage in aligned slots,
    // but the allocator still needs whole pages to hold the cache and its guard.
    constexpr uint64_t slot = 162 * mib, pending = 813 * mib + mib / 2;
    constexpr uint64_t old_runtime = 459 * mib, reserve = 128 * mib;
    constexpr uint64_t room = stride * all + 489 * mib;
    const int64_t budget = 172 * mib, floor = 128 * mib;
    const int64_t shortfall = (int64_t) (stride * all + old_runtime + budget - floor) - (int64_t) room;
    const uint64_t runtime = old_runtime + budget - floor - tensor_graph_refund(budget, floor, shortfall);
    if (runtime != 489 * mib || tensor_graph_refund(budget, floor, -1) != 0 ||
        tensor_graph_refund(budget, floor, budget) != budget - floor) return 1;
    const TensorBudget card{1239 * mib, 2 * slot, pending, reserve, runtime, half, all};
    const uint64_t dry = slot + pending + reserve + room;
    const uint64_t exact = slot + card.keep();
    const uint64_t consumed = card.early + slot;
    if (tensor_slots(room, 0, 0, old_runtime, half, all) != all || exact - dry != 3 * mib / 2) return 1;
    struct Reading { uint64_t free; bool fits; };
    for (const Reading r : {Reading{10199 * mib, false}, {dry, false}, {exact - 1, false},
                            {exact, true}, {exact + 20 * mib, true}}) {
        const int64_t n = card.halves(consumed + r.free);
        const bool admit = slot_fits_vram(r.free, slot, card.keep());
        std::printf("CUDA0 %llu bytes free, %llu needed, %lld halves, %d slots\n",
                    (unsigned long long) r.free, (unsigned long long) exact, (long long) n, 1 + (int) admit);
        if (admit != r.fits || (n == all) != r.fits) return 1;
    }
    // The admission prepares the prompt handle first and keeps the rest, with the graphs at their floor. 8 MiB lost to
    // another process come out of the graphs. With 20 MiB of the handle still to land the reading would be too high.
    constexpr uint64_t handle = 48 * mib, unpaid = 20 * mib, lost = 8 * mib;
    const uint64_t kept = card.keep() - handle - (runtime - old_runtime);
    if (!slot_fits_vram(slot + card.keep() - handle - lost, slot, kept)) return 1;
    const uint64_t before = slot + kept + unpaid - lost;   // free while part of the handle is missing
    if (!slot_fits_vram(before, slot, kept) || slot_fits_vram(before - unpaid, slot, kept) ||
        !slot_fits_vram(slot + kept, slot, kept)) return 1;
    // Tensor prompt sizing keeps the VRAM reserve and post-prompt allocations (not only the 384 MiB floor) free.
    if (tensor_prompt_headroom(384 * mib, 544 * mib, 602 * mib) != 1146 * mib) return 1;
    if (tensor_prompt_headroom(384 * mib, 128 * mib, 100 * mib) != 384 * mib) return 1;
    if (tensor_prompt_headroom(384 * mib, -1, -1) != 384 * mib) return 1;

    // TP=2 sync sizing scales with prompt chunk size and link mode (Host vs P2P).
    const uint64_t sync_host_256 = tensor_sync_vram_bytes(kTensorMinPromptChunk, 2048, 8, 24, true);
    const uint64_t sync_host_8192 = tensor_sync_vram_bytes(8192, 2048, 8, 24, true);
    const uint64_t sync_p2p_256 = tensor_sync_vram_bytes(kTensorMinPromptChunk, 2048, 8, 24, false);
    if (sync_host_256 != 2 * mib || sync_host_8192 != 33 * mib || sync_p2p_256 <= sync_host_256) return 1;
    if (tensor_sync_vram_bytes(0, 2048, 8, 24, true) != 0) return 1;

    return card.halves(0) || card.halves(consumed - 1);
}
