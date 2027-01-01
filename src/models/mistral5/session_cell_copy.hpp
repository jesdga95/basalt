// src/models/mistral5/session_cell_copy.hpp - the per-span CUDA copies a parked
// conversation's cells make between one card's cell range and the shared host
// image, and the drain of whatever a started card has enqueued. Kept out of
// session_state.cpp so a CPU test can exercise the copy/finish boundary with
// the CUDA runtime wrapped, without a model or a device.
#pragma once

#include "basalt/core/conversation_buffer.hpp"
#include "basalt/core/device_copy.hpp"
#include "models/mistral5/split_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {

// One card's byte span of `rows` positions between its cell rows (pitch cs_card)
// and the shared image (pitch cs_image).
template <bool ToHost>
bool copy_cells_span(const core::ConversationBuffer& buf, uint8_t* dev, int64_t rows, int64_t cs_card, int64_t cs_image,
                     const CardCellSpan& sp, cudaStream_t st) {
    if (sp.bytes == 0 || rows <= 0) return true;
    if (cs_image <= 0 || cs_card <= 0) return false;
    const size_t span_lo = (size_t) sp.image_offset;
    const size_t span_hi = span_lo + (size_t) sp.bytes;
    const size_t card_col = (size_t) sp.card_offset;
    const size_t pitch_img = (size_t) cs_image, pitch_card = (size_t) cs_card;
    bool ok = true;
    const size_t total = (size_t) rows * pitch_img;
    const auto issue = [&](const uint8_t* host, uint8_t* dev_at, size_t width, size_t height) -> bool {
        if (width == 0 || height == 0) return true;
        if constexpr (ToHost)
            return cudaMemcpy2DAsync(const_cast<uint8_t*>(host), pitch_img, dev_at, pitch_card, width, height,
                                     cudaMemcpyDeviceToHost, st) == cudaSuccess;
        else
            return cudaMemcpy2DAsync(dev_at, pitch_card, const_cast<uint8_t*>(host), pitch_img, width, height,
                                     cudaMemcpyHostToDevice, st) == cudaSuccess;
    };
    buf.visit(0, total, [&](const uint8_t* p, size_t n, size_t at) -> bool {
        if (!ok) return false;
        size_t off = at, left = n;
        size_t row = off / pitch_img, col = off % pitch_img;
        if (col != 0) {  // the rest of the chunk's first row
            const size_t take = std::min(left, pitch_img - col);
            const size_t lo = std::max(col, span_lo), hi = std::min(col + take, span_hi);
            if (hi > lo) {
                const uint8_t* host = p + (off - at) + (lo - col);
                uint8_t* dev_at = dev + row * pitch_card + card_col + (lo - span_lo);
                if (!issue(host, dev_at, hi - lo, 1)) ok = false;
            }
            off += take, left -= take;
            if (!ok) return false;
        }
        const size_t full_rows = left / pitch_img;
        if (full_rows > 0) {
            row = off / pitch_img;
            const uint8_t* host = p + (off - at) + span_lo;
            uint8_t* dev_at = dev + row * pitch_card + card_col;
            if (!issue(host, dev_at, (size_t) sp.bytes, full_rows)) ok = false;
            off += full_rows * pitch_img, left -= full_rows * pitch_img;
            if (!ok) return false;
        }
        if (left > 0) {  // the chunk's last partial row, at column 0
            row = off / pitch_img;
            const size_t lo = span_lo, hi = std::min(left, span_hi);
            if (hi > lo) {
                const uint8_t* host = p + (off - at) + lo;
                uint8_t* dev_at = dev + row * pitch_card + card_col + (lo - span_lo);
                if (!issue(host, dev_at, hi - lo, 1)) ok = false;
            }
        }
        return ok;
    });
    return ok;
}

inline bool finish_copies(bool to_host, cudaStream_t st) {
    bool ok = cudaStreamSynchronize(st) == cudaSuccess;
    // The default stream is drained too even when the card's stream failed:
    // a failed drain must not strand the other half of the copy.
    if (!to_host && core::any_integrated_device() && cudaStreamSynchronize(nullptr) != cudaSuccess) ok = false;
    return ok;
}

// Drain one card whose copy loop has started, unconditionally: a failed
// enqueue must not skip the synchronization of what was already enqueued, and
// a failed drain must not hide an earlier enqueue failure. Folds the drain's
// result into `ok` (the caller's first failure, if any, stays the failure);
// returns whether the caller should keep starting new cards.
inline bool drain_started_card(bool to_host, cudaStream_t st, bool& ok) {
    if (!finish_copies(to_host, st)) ok = false;
    return ok;
}

}  // namespace basalt::models::mistral5
