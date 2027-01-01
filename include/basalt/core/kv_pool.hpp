// include/basalt/core/kv_pool.hpp - the device bytes every session of a model backs its per-position KV cells from on one
// card. A session reserves the address range of a whole context per cache (ElasticArray) and maps it as its conversation
// grows; the pool counts what all of them have mapped, so one session can hold most of it while others run short ones.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::core {

/// One card's KV pool figures for checking whether freeing another slot's backing (`freed`) resolves a shortage of `need`
/// bytes against `free` bytes.
struct KvCardNeed {
    uint64_t need = 0;
    uint64_t free = 0;
    uint64_t freed = 0;
};

/// Tri-state pool-fit check across one or more cards:
///  1: at least one card is short (`need > free`), and every card fits once `freed` returns to `free`.
///  0: at least one card still lacks room even after `freed` returns to `free`.
/// -1: no card is short on its pool budget (not pool-budget-limited).
inline int kv_pool_fits_after(const KvCardNeed* cards, size_t n) {
    bool any_short = false;
    for (size_t i = 0; i < n; ++i) {
        if (cards[i].need <= cards[i].free) continue;
        any_short = true;
        if (cards[i].need - cards[i].free > cards[i].freed) return 0;
    }
    return any_short ? 1 : -1;
}

class KvPool {
public:
    void set_budget(uint64_t bytes) { budget_ = bytes; }
    uint64_t budget() const { return budget_; }
    uint64_t taken() const { return taken_; }
    uint64_t free() const { return taken_ < budget_ ? budget_ - taken_ : 0; }
    /// Counts `bytes` as mapped; false, with nothing counted, when fewer than that are free.
    bool take(uint64_t bytes) {
        if (bytes > free()) return false;
        taken_ += bytes;
        return true;
    }
    /// Counts `bytes` as given back (never more than are taken).
    void give(uint64_t bytes) { taken_ -= bytes < taken_ ? bytes : taken_; }

private:
    uint64_t budget_ = 0, taken_ = 0;
};

}  // namespace basalt::core
