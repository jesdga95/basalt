// include/basalt/kernels/adapter.hpp - an adapter's low-rank step beside a stored projection: y += s B (A x) + b.
//
// A place is one projection of one layer (or its residual stream). An adapter's factors at every place stand in a device
// table, `Factors[adapter][place]`, and a window's row map names each row's adapter (-1: the base model, whose row is not
// touched). A captured graph holds the addresses of both, never their content.
//
// A row's result depends on its x, its y and its factors only: not on the rows beside it, its position, or the entry
// point (a window and a prompt chunk give the same bits). The sums are FP32; a BF16 y is rounded once.
#pragma once

#include "basalt/adapter/adapter.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::adapter {

using ::basalt::adapter::kMaxRank;
using ::basalt::adapter::Num;
inline constexpr int kMaxDests = 4;     ///< the places one launch serves from the same x

/// One adapter's factors at one place, in device memory. A is [rank][in], B is [rank][out] (a routed expert's: with
/// [expert] in front). rank 0 without a bias: the adapter leaves the place alone.
struct Factors {
    const void* a = nullptr;
    const void* b = nullptr;
    const float* bias = nullptr;   ///< [out], its scale folded in; null: none
    float scale = 0.0f;
    int32_t rank = 0;
    Num type = Num::F32;           ///< of a and b, widened as they are read
    int32_t pad = 0;
};

/// Where a launch finds the adapter of each row.
struct RowMap {
    const int32_t* adapter = nullptr;  ///< device, one entry for `div` consecutive rows
    int div = 1;                       ///< rows of y to an entry (a residual stream's: the streams of a token)
    int stride = 0;                    ///< places to an adapter in the table
};

/// One projection's output and its column of the table (`table + place`).
struct Dest {
    const Factors* slots = nullptr;
    void* y = nullptr;
    int64_t ld = 0;
    int out = 0;
};

/// Device memory between a step's two launches, and the highest rank any adapter in the table has at its places, by which the
/// launches are laid out: up to a few ranks a window takes one launch and no scratch. Launches that may run at the same
/// time need their own.
struct Scratch {
    float* z = nullptr;
    int max_rank = 0;
};
/// The floats of a Scratch for `n` dests and launches of up to `rows` rows.
size_t scratch_floats(int n, int64_t rows, int max_rank);

/// The rows of a decode window, FP32 or BF16 to FP32: every row by its own adapter. x may be the y of a single Dest (a residual stream, or a
/// step on a projection's output). Captures into a graph; no host work.
void window(const void* x, Num x_num, int64_t x_ld, int in, const Dest* dests, int n, Num y_num, int rows, const RowMap& map,
            const Scratch& scratch, void* stream);

/// The rows of a prompt chunk (any number format to FP32 or BF16), all of the adapter whose table row `slots` points into.
void chunk(const void* x, Num x_num, int64_t x_ld, int in, const Dest* dests, int n, Num y_num, int64_t rows, const Scratch& scratch,
           void* stream);

/// An embedding's rows: x is the one-hot row of ids[t], so A's column is read, not multiplied. `in` is the vocabulary.
void embed_window(const int32_t* ids, int in, const Dest& dest, int rows, const RowMap& map, void* stream);
void embed_chunk(const int32_t* ids, int in, const Dest& dest, int64_t rows, void* stream);

/// The routed experts of a window that this card computed. Entry i of the launch's range is pair dst[i] = row * used + pick, of
/// expert ids[dst[i]]; h [entry][in] is the down product's input, down [pair][out] its FP32 output, before the
/// router's weight.
struct WindowExperts {
    const int32_t* start = nullptr;    ///< device: the entries of group g begin at start[g]
    const int32_t* groups = nullptr;   ///< device: the groups that ran
    const int32_t* dst = nullptr;
    const int32_t* ids = nullptr;      ///< [pair], -1: dropped
    int pairs = 0;                     ///< room of dst, ids and h
    int used = 0;                      ///< picks of a row
    int experts = 0;
};
/// max_rank bounds every adapter in slots at this place, including those idle when the graph is captured.
void window_experts(const Factors* slots, const RowMap& map, const WindowExperts& plan, const void* h, Num h_num, bool paired,
                    int in, float* down, int out, void* stream, int max_rank = kMaxRank);

/// Consecutive segments of a prompt's expert walk: rows bounds[q] .. bounds[q + 1] are expert[q]'s. h starts at row h_start.
struct ChunkExperts {
    static constexpr int kMax = 128;
    int n = 0;
    int64_t rows = 0;                      ///< of all n segments
    int64_t h_start = 0;
    const int32_t* bounds = nullptr;       ///< device, null: one segment from row 0
    int32_t expert[kMax]{};
    const float* down_scale[kMax]{};       ///< device: a pack scale folded into h, taken out again; null: none
};
void chunk_experts(const Factors& f, const ChunkExperts& plan, const void* h, Num h_num, int in, void* down, Num down_num,
                   int out, void* stream);

}  // namespace basalt::kernels::adapter
