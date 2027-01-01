// src/models/mistral5/vision_tp2_plan.hpp - Pure host helpers for TP=2 dynamic vision budget and KV-pair admission.
#pragma once

#include "models/mistral5/kv_ensure.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

enum class TpVisionStatus { Ok, RefusedContext, RefusedVram, Error };

struct TpVisionCheck {
    TpVisionStatus status = TpVisionStatus::Ok;
    int64_t limit = 0;   // context or backed position limit when refused
    std::string detail;
};

/// Whether GPU 0 must borrow expert-tier slots before encoding an image of `room` bytes.
inline bool tp_vision_should_borrow(bool mem_ok, uint64_t free0, uint64_t floor0, uint64_t room) noexcept {
    return !mem_ok || free0 < floor0 + room;
}

/// Runs a TP=2 dynamic vision encode on GPU 0, borrowing expert-tier slots when GPU 0 free VRAM is below
/// `floor0 + room` and always reclaiming borrowed slots even if `encode()` fails.
/// Returns 0 on success, 1 if `encode()` failed (after reclaim), or 2 if `reclaim()` failed.
template <typename LendFn, typename EncodeFn, typename ReclaimFn>
inline int tp_vision_encode_with_borrow(bool mem_ok, uint64_t free0, uint64_t floor0, uint64_t room,
                                        LendFn&& lend, EncodeFn&& encode, ReclaimFn&& reclaim) {
    const bool borrow = tp_vision_should_borrow(mem_ok, free0, floor0, room);
    if (borrow) lend();
    const bool encoded = encode();
    if (borrow && !reclaim()) return 2;
    return encoded ? 0 : 1;
}

/// Evaluates TP=2 dynamic vision prefill admission across context bounds and both ranks' KV growth results
/// (`fit0`, `fit1`: 1 = fits, 0 = short of VRAM, -1 = not needed / already backed).
/// Never mutates session state so a refusal leaves the session non-stale for subsequent text turns.
inline TpVisionCheck tp_vision_check_admit(int64_t pos, int n_rows, int64_t context_limit, int64_t backed_limit,
                                           int fit0, int fit1) {
    if (n_rows < 1) return {TpVisionStatus::Error, backed_limit, "mistral5: a picture of no rows"};
    if (pos + n_rows > context_limit)
        return {TpVisionStatus::RefusedContext, context_limit, "mistral5: the prompt runs past the context"};
    if (kv_pair_fits_after(fit0, fit1) == 0) {
        const char* who = (fit0 == 0 && fit1 == 0) ? "both ranks" : (fit1 == 0 ? "rank 1" : "rank 0");
        return {TpVisionStatus::RefusedVram, backed_limit,
                std::string("mistral5: tensor-mode KV cannot grow for image on ") + who + " (limit " +
                    std::to_string((long long) backed_limit) + ")"};
    }
    return {TpVisionStatus::Ok, pos + n_rows, {}};
}

/// The positional-validity extent while a TP=2 picture's rows are being read: it never claims past the
/// picture's start, matching the non-tensor path's cells_valid_ update.
inline int64_t tp_vision_cells_begin(int64_t cells_valid, int64_t pos) noexcept {
    return std::min(cells_valid, pos);
}

/// The positional-validity extent once both ranks have synchronized all of the picture's rows.
inline int64_t tp_vision_cells_committed(int64_t pos, int n_rows) noexcept { return pos + n_rows; }

}  // namespace basalt::models::mistral5
