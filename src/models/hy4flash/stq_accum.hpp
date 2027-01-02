// src/models/hy4flash/stq_accum.hpp - direct reduction of a PAIR1 prompt batch.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/moe_stq.hpp"

namespace basalt::models::hy4flash {

// A token can select several experts in a batch, but only once per expert. Keep each
// non-atomic accumulation within one expert and order the launches on the same stream.
inline void accum_pair1_batch(const prefill::stq::Batch& b, const prefill::stq::RunArgs& args, float* acc,
                              const float* weights, const int32_t* pairs, void* stream) {
    for (int g = 0; g < b.n; ++g) {
        const int64_t r = b.row0[g];
        kernels::accum_weighted_rows(acc, args.dm + r * args.n_embd, args.src_ids + r, weights, pairs + r,
                                     b.n_rows[g], args.n_embd, stream);
    }
}

}  // namespace basalt::models::hy4flash
