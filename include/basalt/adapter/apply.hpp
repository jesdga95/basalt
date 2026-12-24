// include/basalt/adapter/apply.hpp - a bank's steps beside a model's projections: what every model's windows and prompt chunks call.
#pragma once

#include "basalt/adapter/bank.hpp"

#include <span>

namespace basalt::adapter {

/// A place and where its projection wrote: rows of the place's `out` values, `ld` apart.
struct Step {
    int place = 0;
    void* y = nullptr;
    int64_t ld = 0;
};

/// The rows of a decode window behind the projections of one input `x` [rows][in]: each row by the adapter `adapter[row]` (device,
/// -1: none). Launches only for the places some adapter in the bank touches. `z`: scratch_floats(places, rows, max_rank()). `div`:
/// consecutive rows of one entry of `adapter` (a residual stream's: a token's streams).
void window(const Bank& bank, int device, std::span<const Step> steps, const void* x, Num x_num, Num y_num, int rows,
            const int32_t* adapter, float* z, void* stream, int div = 1);
/// The rows of a prompt chunk, all of one adapter (kBase: nothing happens), and only for the places it touches itself.
void chunk(const Bank& bank, int device, int adapter, std::span<const Step> steps, const void* x, Num x_num, Num y_num,
           int64_t rows, float* z, void* stream);

/// The id of the adapter called `name` in `bank` (null: an engine without any): ModelSession::adapter_id.
uint64_t id_of(const Bank* bank, const std::string& name, bool& known);

/// Whether the adapter with `id` in `bank` applies only to decode: ModelSession::adapter_decode_only.
bool decode_only_of(const Bank* bank, uint64_t id);

}  // namespace basalt::adapter
