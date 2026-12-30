// src/models/xing41/prompt_moe.hpp - streaming expert-grouped MMQ + PeerShare::Reduce + short-prompt CPU-tail prefill.
//
// Staging and per-chunk scratch buffers are allocated lazily during prefill and released on end_prompt() so decode
// keeps zero permanent VRAM overhead. Output rows stream through a fixed [kPromptLaunchRows, E] scratch into `out`
// via `accum_weighted_rows`, enabling 8,192-token prefill chunks inside ~400-530 MiB of temporary VRAM.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/xing41/pack.hpp"
#include "models/xing41/stq_peer_prefill.hpp"

namespace basalt::models::xing41 {

class XingModel;

inline constexpr int kPromptStageExperts = 8;
inline constexpr int kPromptStages = 3;
inline constexpr int kPromptTilePad = 256;
inline constexpr int kPromptLaunchRows = 1024;
inline constexpr int kCpuShortLimit = 256;
inline constexpr int kCpuMaxRowPerExp = 4;
inline constexpr int kCpuMaxRows = 64;

/// Stride in bytes between two staged experts: max blob_bytes rounded up to LCM of layer block sizes and 16 B.
uint64_t prompt_stage_stride(const Pack& p);

/// Whether MMQ is built and covers every MoE layer's expert formats in `p` (optionally restricted to [l_begin, l_end)).
bool prompt_moe_usable(const Pack& p, int l_begin = 0, int l_end = -1);

/// Device bytes needed for lazy prefill staging + streaming per-chunk scratch for `tokens` rows (> kExpertRows).
uint64_t prompt_moe_window_bytes(const Pack& p, int tokens, bool peer_share = false);

class PromptMoe final {
public:
    PromptMoe(const XingModel& model, int card, cudaStream_t stream)
        : m_(model), card_(card), stream_(stream) {}
    ~PromptMoe();
    PromptMoe(const PromptMoe&) = delete;
    PromptMoe& operator=(const PromptMoe&) = delete;

    /// Creates copy/id streams, events, small pinned arrays, and preloads MMQ tiles on main + peer GPUs (0 staging VRAM).
    bool init(int max_chunk, cublasHandle_t cublas, std::string& err);

    /// Lazily ensures staging blobs and per-chunk scratch for up to `tokens` rows.
    bool ensure_buffers(int tokens, bool peer_share, std::string& err);

    /// Frees staging blobs, per-chunk scratch, and peer reduction buffers so decode reclaims all VRAM for expert slots.
    void release_buffers();

    /// Device bytes currently held in releasable staging + scratch buffers.
    uint64_t holding_bytes() const { return staging_bytes_ + scratch_bytes_ + stq_bytes_; }

    /// Overlapped async D2H of router ids [T * n_used] on a non-blocking stream while shared_experts runs on stream_.
    bool start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err);
    bool wait_ids(std::string& err);

    /// Pre-stages Peer GPU resident experts for layer `il` while main GPU runs attention (no-op without PeerShare).
    void prepare_layer(int il);

    /// Accumulates `out[t] += sum_k w[t][k] * expert(ids[t][k])(x[t])` over T tokens of layer `il`.
    /// Caller initializes `out` (to shared_experts output or zero) before calling.
    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, std::string& err);

private:
    bool ensure_staging(std::string& err);
    bool ensure_scratch(int tokens, bool peer_share, std::string& err);
    bool ensure_cpu_host(std::string& err);
    bool ensure_file_bounce(size_t bytes, std::string& err);
    void group_pairs(int T, const int32_t* ids);
    bool start_peer(int il, int T, const float* x, const float* w, const std::vector<int>& experts, int64_t& at,
                    prefill::PeerShare::Reduce& red, std::vector<int32_t>& peer_counts, std::string& err);
    prefill::PeerShare::Layer make_share_layer(int il) const;
    bool copy_expert(int il, int e, uint8_t* dst, std::string& err);
    void products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                  const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows);

    // STQ/EXL3 prefill path (implemented in prompt_moe_stq.cpp)
    bool routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, std::string& err);
    bool ensure_stq_buffers(int tokens, bool need_peer_acc, std::string& err);
    void release_stq_buffers();
    void destroy_stq_state();
    StqPeerPrefill* stq_peer_for(int tl, std::string& err);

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
    cublasHandle_t cublas_ = nullptr;
    cudaStream_t copy_ = nullptr;
    cudaStream_t ids_stream_ = nullptr;
    cudaEvent_t ids_ready_ = nullptr;
    cudaEvent_t ids_done_ = nullptr;
    cudaEvent_t host_done_ = nullptr;
    cudaEvent_t x_ready_ = nullptr;
    prefill::mmq::Context ctx_;
    Stage stage_[kPromptStages];
    uint64_t launch_ = 0;
    size_t stride_ = 0;
    size_t past_ = 0;
    int max_chunk_ = 0;

    // Releasable streaming per-chunk device scratch
    void* scratch_base_ = nullptr;
    uint64_t staging_bytes_ = 0;
    uint64_t scratch_bytes_ = 0;
    int cap_ = 0;
    int launch_cap_ = 0;
    float* rows_ = nullptr;       // [launch_cap_, E]
    int32_t* ident_ = nullptr;    // [launch_cap_ + kPromptTilePad]
    int32_t* tok_ = nullptr;      // [T * K]
    int32_t* pair_ = nullptr;     // [T * K]
    float* gu_ = nullptr;         // [launch_cap_, 2 * F]
    float* h_ = nullptr;          // [launch_cap_, F]
    void* xq_tok_ = nullptr;      // q8(T, E)
    void* xq1_ = nullptr;         // q8(launch_cap_, E)
    void* xq2_ = nullptr;         // q8(launch_cap_, F)
    float* peer_acc_ = nullptr;   // [T, E] when PeerShare active, else nullptr

    // Pinned host staging for per-layer routing maps + lazy short-prompt CPU-tail buffers
    int32_t* tok_pin_ = nullptr;
    int32_t* pair_pin_ = nullptr;
    float* cpu_rows_ = nullptr;
    float* cpu_x_ = nullptr;
    uint8_t* cpu_act_ = nullptr;
    uint8_t* file_bounce_ = nullptr;
    size_t file_bounce_bytes_ = 0;
    std::vector<int32_t> start_, fill_, pairs_;
    std::vector<int32_t> peer_tok_flat_, peer_pair_flat_;
    int prepared_layer_ = -1;

    // Releasable STQ/EXL3 prefill buffers + async dequant pipeline + optional peer prefillers
    cudaStream_t stq_dq_stream_ = nullptr;
    cudaEvent_t stq_dq_done_[2] = {nullptr, nullptr};
    cudaEvent_t stq_dq_free_[2] = {nullptr, nullptr};
    cudaEvent_t stq_blob_ready_[2] = {nullptr, nullptr};
    cudaEvent_t stq_blob_free_[2] = {nullptr, nullptr};
    void* stq_base_ = nullptr;
    uint64_t stq_bytes_ = 0;
    int stq_cap_ = 0;
    uint8_t* stq_blob_[2] = {nullptr, nullptr};
    uint16_t* stq_dq_gu_[2] = {nullptr, nullptr};
    uint16_t* stq_dq_dn_[2] = {nullptr, nullptr};
    uint16_t* stq_x_f16_ = nullptr;
    uint16_t* stq_xq1_ = nullptr;
    uint16_t* stq_xq2_ = nullptr;
    float* stq_gu_ = nullptr;
    float* stq_out_ = nullptr;
    float* stq_peer_acc_ = nullptr;
    int32_t* stq_tok_ = nullptr;
    int32_t* stq_pair_ = nullptr;
    int32_t* stq_ident_ = nullptr;
    void* stq_fused_scr_ = nullptr;
    void* stq_fused_plan_ = nullptr;
    uint32_t* stq_v8_plan_ = nullptr;
    uint32_t* stq_v8_plan_h_ = nullptr;
    size_t stq_v8_plan_words_ = 0;
    int stq_v8_max_rows_ = 0;
    uint64_t stq_blob_seq_ = 0;
    uint64_t stq_dq_seq_ = 0;
    uint64_t stq_fused_seq_ = 0;
    std::map<int, std::unique_ptr<StqPeerPrefill>> stq_peers_;
};

}  // namespace basalt::models::xing41
