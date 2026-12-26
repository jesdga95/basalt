// Exact short-list sampler for solo or batched windows (up to 128 rows).
#pragma once
#include "basalt/kernels/sampler.hpp"

namespace basalt::kernels {

// False leaves out untouched. True queues one result per row. After the usual
// device sync a negative result means retry the entire draw with sample_tokens,
// the original logits and the same row counters. Scratch is temporary and 8-byte aligned.
bool try_sample_compact(const float* logits, int rows, int vocab, const SamplerParams& p,
                        int* out, void* scratch, size_t bytes, void* stream);

}  // namespace basalt::kernels
