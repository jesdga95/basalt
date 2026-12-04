// include/basalt/models/qwen4exp/decode/dflash2_checks.hpp - what the DFlash 2 loader accepts from a pack before it forms a
// pointer into the section or rounds a projection (host only).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cstdint>

namespace basalt::core {

/// A tensor entry of meta.dflash2.tensors holding `bytes` of BF16: its offset when offset and bytes are non-negative
/// integers, bytes matches, the offset is even and the span ends inside the section (no wrap).
inline bool dflash2_span(const Json* t, uint64_t bytes, uint64_t section_bytes, uint64_t& off) {
    const Json* o = t ? t->get("offset") : nullptr;
    const Json* b = t ? t->get("bytes") : nullptr;
    const auto whole = [](const Json* v) { return v != nullptr && v->type == Json::Type::Int && !v->neg; };
    if (!whole(o) || !whole(b) || b->u64() != bytes || o->u64() % 2 != 0 || o->u64() > section_bytes ||
        b->u64() > section_bytes - o->u64())
        return false;
    off = o->u64();
    return true;
}

/// Whether a rows x K projection can be rounded for the window gemm: K a multiple of the format's chunk `chunk` (itself
/// a multiple of Q8_0's 32), and for NVFP4 rows in whole 128-row tiles.
inline bool dflash2_roundable(int64_t rows, int64_t K, int chunk, bool nvfp4) {
    return rows > 0 && K > 0 && chunk > 0 && K % chunk == 0 && (!nvfp4 || kernels::nvfp4p::fits(rows, K));
}

}  // namespace basalt::core
