// src/models/glm5next/cache_buf.hpp - the allocated three caches, sized from CacheDims and laid out for the kernels.
//
// One GlmCaches holds n_seq sequences × `context` tokens of:
//   KDA recurrent state  - one [n_head*head_dim*head_dim] block per KDA layer per sequence (kda_step's `state`);
//   KDA conv window       - one [3*(conv-1)*n_head*head_dim] block per KDA layer per sequence (kda_front's `hist`);
//   MLA latent cache      - one [context][kv_lora] block per MLA layer per sequence (mla_sparse's `latent`, row = token);
//   DSA pooled keys       - one [n_pools][idx_dim] block per indexer layer per sequence (idx_score's `pooled`, one row
//                           per pool, contiguous over the pools, which is what that kernel reads);
//   DSA pending rows      - one [2][kpool-1][idx_dim] block per indexer layer per sequence: the keys, then the gates, of
//                           the tokens of the pool still being filled.
// The recurrent state and conv window are zeroed on alloc and by reset() (a fresh sequence starts empty, and a
// reused session has to be told to start over). Layout is sequence-major,
// then layer, so the kernels get a contiguous block per (sequence, layer) and step by a token stride inside it.
#pragma once

#include "models/glm5next/cache.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::glm5next {

class GlmCaches {
public:
    GlmCaches() = default;
    ~GlmCaches();
    GlmCaches(const GlmCaches&) = delete;
    GlmCaches& operator=(const GlmCaches&) = delete;

    /// Allocates all four buffers for `dims` at `context` tokens over `n_seq` sequences and zeroes the recurrent state.
    bool alloc(const CacheDims& dims, uint64_t context, int n_seq, std::string& err);
    void free();

    /// Starts sequence `seq` over: zeroes its KDA recurrent state and conv window, the only caches a pass reads
    /// before writing them. The MLA latents and the indexer's pool need nothing, because every row of theirs a
    /// window reads was written by that window's own tokens. A session lives across conversations, so a request that
    /// starts at position 0 has to ask for this: without it the new conversation's first tokens run on the state the
    /// previous one left behind.
    void reset(int seq, cudaStream_t stream);

    bool empty() const { return state_ == nullptr; }
    uint64_t bytes() const { return bytes_; }
    uint64_t context() const { return context_; }
    int n_seq() const { return n_seq_; }

    /// kda_layer indexes the KDA blocks [0,n_kda); mla_layer / idx_layer the sparse blocks [0,n_mla).
    float* kda_state(int seq, int kda_layer) const;
    float* kda_conv(int seq, int kda_layer) const;
    /// Token t of the sequence is at row t. A row is fp32 (`kv_lora` floats) or, under `--kv int8`, one int8 row -
     /// so the byte address is the one that is always right, and `dims().latent_row_bytes()` says its width. The
     /// float address is only valid in the default fp32 mode.
    uint8_t* mla_latent_rows(int seq, int mla_layer) const;
    float* mla_latent(int seq, int mla_layer) const;
    /// The drafter block's own latents, laid out the same way, so the model's indexer's cells address both. Null when
    /// the pack has no drafter.
    uint8_t* draft_latent_rows(int seq, int draft_mla_layer) const;
    float* draft_latent(int seq, int draft_mla_layer) const;
    /// Pool p of the sequence is at row p (stride idx_dim floats).
    float* idx_pooled(int seq, int idx_layer) const;
    /// The pool being filled: its keys at slot s (stride idx_dim), its gates kpool-1 slots further.
    float* idx_pending(int seq, int idx_layer) const;
    /// Sequence `seq`'s state that is not indexed by position, as (device block, floats): every KDA layer's recurrent
    /// state, every KDA layer's conv window, every indexer layer's pending window - what a checkpoint keeps.
    std::vector<std::pair<float*, size_t>> running_blocks(int seq) const;
    /// Bytes per (sequence, layer) of one MLA latent block, and floats per (sequence, layer) of one pooled block.
    size_t latent_bytes_per_layer() const { return mla_stride_; }
    size_t pooled_floats() const { return pooled_stride_; }
    const CacheDims& dims() const { return dims_; }

private:
    float* state_ = nullptr;
    float* conv_ = nullptr;
    uint8_t* latent_ = nullptr;   // latent rows: fp32 (kv_lora floats) or `--kv int8` (latent_row_bytes())
    uint8_t* dlat_ = nullptr;
    float* pooled_ = nullptr;
    float* pend_ = nullptr;
    CacheDims dims_;
    uint64_t context_ = 0;
    int n_seq_ = 0;
    uint64_t bytes_ = 0;
    size_t state_stride_ = 0, conv_stride_ = 0, pooled_stride_ = 0, pend_stride_ = 0;   // floats per (sequence, layer)
    size_t mla_stride_ = 0, dlat_stride_ = 0;   // BYTES per (sequence, layer): context × one latent row
};

}  // namespace basalt::models::glm5next
