// src/models/mistral5/kernels/dflash_ops.hpp - the block drafter's glue the shared kernels do not have: its rows' positions
// and tokens written on the card, rows picked out of a wider window, and a subset head's candidates turned into tokens.
#pragma once

#include "basalt/kernels/window_segs.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>

namespace basalt::models::mistral5 {

/// The rows of several sessions side by side: segment k's first position and first token.
struct RowRuns {
    kernels::WindowSegs at;
    int64_t pos0[kernels::kWindowSegsMax] = {};
    int32_t first[kernels::kWindowSegsMax] = {};
};
/// For row i of segment k: pos[r][0 .. 2] = pos0[k] + i and, with `tok`, tok[r] = first[k] for i = 0 and `rest` after it (a
/// block's anchor, then its mask tokens). The values ride in the launch, so each of several calls queued on a stream keeps
/// its own; a host buffer copied from would be rewritten by the next call before the copy of the one before it runs.
void dflash_rows(int32_t* pos, int32_t* tok, const RowRuns& runs, int32_t rest, void* stream);

/// dst row r = src row at.row[r] for r < rows, rows of `bytes` bytes (a multiple of 16) without a space between them.
struct RowList {
    int32_t row[kBatchCap] = {};
};
void gather_rows(void* dst, const void* src, const RowList& at, int rows, int64_t bytes, void* stream);

/// The candidates of `rows` rows of row_logprobs' output (`stride` floats a row, `top` candidates each) from a subset
/// head's rows to their tokens: id -> map[id]; an id below 0 (past the row's end) stays.
void map_candidates(float* lp_rows, int stride, int rows, int top, const int32_t* map, void* stream);

}  // namespace basalt::models::mistral5
