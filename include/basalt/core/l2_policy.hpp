// include/basalt/core/l2_policy.hpp - Blackwell/CUDA L2 persistence policy (L2Vault).
//
// Manages CUDA 11+ L2 cache persisting set-aside (`cudaLimitPersistingL2CacheSize`) and per-stream
// access policy windows (`cudaStreamAttributeAccessPolicyWindow`) so hot contiguous decode slabs
// (e.g. decode activation/scratch arenas, recurrent state, router tables) stay pinned in L2 while
// leaving ample L2 headroom for non-persisting traffic.
// Clean no-op on GPUs without persisting L2 support or CUDA runtime < 11.0.
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>

namespace basalt::core {

/// Alignment granule for persisting L2 set-aside sizing (64 KiB; falls back to 128 B for tiny caches).
inline constexpr size_t kL2PersistAlign = 64ull << 10;
inline constexpr size_t kL2SectorAlign = 128ull;

/// Hardware L2 capabilities queried once per device.
struct L2Caps {
    size_t l2_bytes = 0;            ///< cudaDevAttrL2CacheSize
    size_t max_persist_bytes = 0;   ///< cudaDevAttrMaxPersistingL2CacheSize
    size_t max_window_bytes = 0;    ///< cudaDevAttrMaxAccessPolicyWindowSize
};

/// Computed L2 persistence plan for one contiguous slab.
struct L2PersistPlan {
    size_t persist_bytes = 0;   ///< set-aside bytes for cudaLimitPersistingL2CacheSize
    size_t window_bytes = 0;    ///< clamped window span for cudaAccessPolicyWindow::num_bytes
    float hit_ratio = 0.0f;     ///< probability [0, 1] of persisting classification inside the window

    bool active() const noexcept { return persist_bytes > 0 && window_bytes > 0 && hit_ratio > 0.0f; }
};

/// Pure CPU-testable planner computing safe clamped `(persist_bytes, window_bytes, hit_ratio)`.
///
/// Reserves at most `min(max_persist, l2_bytes / 2)` (leaving 50% of L2 for non-persisting traffic),
/// aligned down to 64 KiB (or 128 B when the budget is below 64 KiB). When `max_window > 0`, clamps
/// `window_bytes` to `max_window`. Returns an inactive plan when any required input is zero or the
/// resulting persisting budget or hit ratio collapses to zero.
L2PersistPlan plan_l2_persist(size_t want_bytes, size_t max_persist, size_t l2_bytes,
                              size_t max_window = 0) noexcept;

/// Queries and caches L2 attributes for `device` once per device.
/// Returns all-zero caps for invalid devices, unsupported GPUs, or CUDA runtime < 11.0.
L2Caps query_l2_caps(int device) noexcept;

/// RAII guard pinning a contiguous hot device slab in L2 on a target stream.
///
/// On `attach()` (or non-default construction), raises `cudaLimitPersistingL2CacheSize` to the
/// maximum active set-aside on `device` and applies a `cudaAccessPropertyPersisting` /
/// `cudaAccessPropertyNormal` access policy window on `stream`.
/// On `reset()` or destruction, clears the stream's window and adjusts `cudaLimitPersistingL2CacheSize`
/// to the remaining active maximum (or restores the pre-existing device limit when empty, calling
/// `cudaCtxResetPersistingL2Cache()` only when that pre-existing limit was 0).
/// Call `reset()` before destroying `stream` if the guard outlives the stream destruction step.
class L2PersistGuard {
public:
    L2PersistGuard() = default;
    L2PersistGuard(int device, cudaStream_t stream, void* base_ptr, size_t bytes) noexcept;
    ~L2PersistGuard();

    L2PersistGuard(const L2PersistGuard&) = delete;
    L2PersistGuard& operator=(const L2PersistGuard&) = delete;
    L2PersistGuard(L2PersistGuard&& other) noexcept;
    L2PersistGuard& operator=(L2PersistGuard&& other) noexcept;

    /// Attach to `[base_ptr, base_ptr + bytes)` on `device`/`stream`. Resets any prior state first.
    /// Returns true if L2 persistence was activated, false on clean no-op or runtime refusal.
    bool attach(int device, cudaStream_t stream, void* base_ptr, size_t bytes) noexcept;

    /// Release the stream access policy window and update or reset persisting L2 state.
    void reset() noexcept;

    bool active() const noexcept { return active_; }
    const L2PersistPlan& plan() const noexcept { return plan_; }
    int device() const noexcept { return device_; }

private:
    int device_ = -1;
    cudaStream_t stream_ = nullptr;
    L2PersistPlan plan_{};
    bool active_ = false;
};

}  // namespace basalt::core
