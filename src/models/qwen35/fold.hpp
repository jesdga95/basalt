// src/models/qwen35/fold.hpp - the prism Hadamard fold's load path: the fold's sign vector from the pack's raw meta,
// and the pack's folded token embedding unfolded (dequantized, inverse-folded, rounded to BF16) at load.
#pragma once

#include "basalt/dense/model.hpp"

#include <cstdint>
#include <cstring>
#include <string>

namespace basalt::models::qwen35 {

// float -> bf16, rounded to nearest even (the table's stored rounding)
inline uint16_t embd_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// The prism Hadamard fold's sign vector: the pack's raw meta holds 28672 int8 ±1 values (the core Json parser keeps
// only the first 64 array items, so the raw text is scanned).  Returns true when the pack has no fold (not an error).
bool hadamard_signs(const std::string& path, dense::HadamardFold& fold, std::string& err);

// The prism pack's folded token embedding: every vocab row of H values is a Q2_0-encoded Hadamard-folded row (the
// fold D then H, applied at merge time).  Dequantize, inverse-fold (H then D -- the stored rows are the rotated ones,
// the runtime reads them as primal activations), and round to BF16 into the table (`dst`, H * vocab * 2 bytes:
// mapped host memory is written in place, a VRAM table is uploaded chunk by chunk).  The fold runs on the card
// (the validated kernel) through a small fp32 scratch; `sign` is the card's H-entry sign vector.
bool unfold_embedding(const std::string& path, uint64_t off, uint64_t raw_bytes, const int8_t* sign, int H, int blk,
                      int64_t vocab, void* dst, bool dst_host, std::string& err);

}  // namespace basalt::models::qwen35