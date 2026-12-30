// src/models/xing41/prompt_moe.hpp - batched expert-grouped MMQ + 2-GPU PeerShare prompt prefill for Xing4.1-Flash.
//
// Staging and per-chunk scratch buffers are allocated lazily during prefill and released on end_prompt() so decode
// keeps zero permanent VRAM overhead.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"
#include "models/xing41/pack.hpp"

namespace basalt::models::xing41 {

class XingModel;

inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;
inline constexpr int kPromptTilePad = 256;

/// Stride in bytes between two staged experts: max blob_bytes rounded up to LCM of layer block sizes and 16 B.
uint64_t prompt_stage_stride(const Pack& p);

/// Whether MMQ is built and covers every MoE layer's expert formats in `p` (optionally restricted to [l_begin, l_end)).
bool prompt_moe_usable(const Pack& p, int l_begin = 0, int l_end = -1);

/// Device bytes needed for lazy prefill staging + per-chunk scratch for `tokens` rows (> kExpertRows).
uint64_t prompt_moe_window_bytes(const Pack& p, int tokens);

class PromptMoe final {
public:
    PromptMoe(const XingModel& model, int card, cudaStream_t stream)
        : m_(model), card_(card), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// Creates copy/id streams, events, small pinned arrays, and preloads MMQ tiles on main + peer GPUs (0 staging VRAM).
    bool init(int max_chunk, std::string& err);

    /// Lazily ensures staging blobs and per-chunk scratch for up to `tokens` rows.
    bool ensure_buffers(int tokens, std::string& err);

    /// Frees staging blobs and per-chunk scratch after prompt prefill so decode reclaims all VRAM for expert slots.
    void release_buffers();

    /// Device bytes currently held in releasable staging + scratch buffers.
    uint64_t holding_bytes() const { return staging_bytes_ + scratch_bytes_; }

    /// Overlapped async D2H of router ids [T * n_used] on a non-blocking stream while shared_experts runs on stream_.
    bool start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err);
    bool wait_ids(std::string& err);

    /// out[t] = sum_k w[t][k] * expert(ids[t][k])(x[t]) over T tokens of layer `il`.
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, std::string& err);

private:
    bool ensure_staging(std::string& err);
    bool ensure_scratch(int tokens, std::string& err);
    void group_pairs(int T, const int32_t* ids);
    bool start_peer(int il, int T, const float* x, const std::vector<int>& experts, int64_t& at, std::string& err);
    bool copy_expert(int il, int e, uint8_t* dst, std::string& err);
    void products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                  const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows);
    bool finish(int il, int T, const float* w, float* out, bool peer, std::string& err);

    struct Stage {
        uint8_t* blobs = nullptr;       // lazy: kPromptStageExperts * stride_ + read_past
        int32_t* bounds = nullptr;      // device [kPromptStageExperts + 1]
        int32_t* host = nullptr;        // pinned [kPromptStageExperts + 1]
        const void** w_gu = nullptr;    // device [kPromptStageExperts]
        const void** w_d = nullptr;     // device [kPromptStageExperts]
        const void** w_gu_h = nullptr;  // pinned [kPromptStageExperts]
        const void** w_d_h = nullptr;   // pinned [kPromptStageExperts]
        cudaEvent_t copied = nullptr;
        cudaEvent_t done = nullptr;
    };

    const XingModel& m_;
    int card_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaStream_t ids_stream_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;
    cudaEvent_t ids_done_ = nullptr;
    cudaEvent_t host_done_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    size_t past_ = 0;
    int max_chunk_ = 0;

    // Releasable per-chunk device scratch
    void* scratch_base_ = nullptr;
    uint64_t staging_bytes_ = 0;
    uint64_t scratch_bytes_ = 0;
    int cap_ = 0;
    float* rows_ = nullptr;
    int32_t* map_ = nullptr;
    int32_t* ident_ = nullptr;
    int32_t* tok_ = nullptr;
    float* gu_ = nullptr;
    float* h_ = nullptr;
    void* xq_tok_ = nullptr;
    void* xq1_ = nullptr;
    void* xq2_ = nullptr;

    // Pinned host staging for per-layer routing maps
    int32_t* tok_pin_ = nullptr;
    int32_t* map_pin_ = nullptr;
    std::vector<int32_t> start_, fill_, pairs_;
    std::vector<std::vector<int32_t>> peer_tok_;
};

}  // namespace basalt::models::xing41
