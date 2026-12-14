// src/models/qwen4exp/serve/runtime_figures.hpp - the persistent driver over startup's loaded engine.
#pragma once

#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/stage_tuner.hpp"
#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/decode/dmtp.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "../../../program/serve/state.hpp"
#include "../load/engine_local.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/program/grammar/guard.hpp"
#include "basalt/platform/system.hpp"

#include <functional>
#include <optional>

namespace basalt::core {
class ModelFile;
class MtpDrafter;
}  // namespace basalt::core
namespace basalt::kernels { class PleTable; }
namespace basalt::kernels::cpu { class ExpertPool; }
namespace basalt::vision { class CudaEncoder; }

namespace basalt::models::qwen4exp {
struct Options;
namespace serve {

/// The device memory the pool keeps free for batch window graphs beyond the reserve (a few row counts' graphs and commits).
inline constexpr uint64_t kGraphHeadroom = 4ull * (28ull << 20);
/// The reserve (MiB) that the pipelined batch's second chain takes beyond the model's spare, on the first card.
inline constexpr int kPipeReserveMib = 280;
/// The device memory a slot's set of solo window graphs is charged (every window width's graph and the commit's).
inline constexpr uint64_t kSoloGraphBytes = 48ull << 20;
/// The device memory the draft layer's graphs take (MtpDrafter::prewarm: each draft-head tier's, every window width).
inline constexpr uint64_t kDraftGraphBytes = 56ull << 20;
/// The device memory the CUDA runtime itself takes while the windows are set up: their streams and events, the kernel
/// modules their first launches load, the host buffers mapped for them, and the allocator's rounding of each buffer.
inline constexpr uint64_t kStartRuntimeBytes = 32ull << 20;
/// The device memory the first prompt read leaves allocated (the prompt path's MMQ scratch and its streams).
inline constexpr uint64_t kPromptLateBytes = 16ull << 20;
/// The verify windows' device buffers on one card at the default window of 8 rows (Verifier::arena_bytes, which needs the
/// loaded weights and session to lay them out), as Qwen4-35B-A3B's start reports them; the dry run counts this figure.
inline constexpr uint64_t kVerifyArenaBytes = 117ull << 20;
/// The deferred checkpoint copy's spare running state on the first card (conversation_checkpoint_bytes with its head), as
/// Qwen4-35B-A3B's start reports it; the dry run counts this figure.
inline constexpr uint64_t kRunningStateBytes = 64ull << 20;
/// The device memory the prompt path's cuBLAS handle and the verify windows' kernel tables take on the main card before
/// its cache is sized (Gemm::prepare_handle, Verifier::prepare_device), as measured on Qwen4-35B-A3B; the dry run counts
/// this figure.
inline constexpr uint64_t kPromptHandleBytes = 62ull << 20;
/// The penalty history's entries: a window of the widest penalty span for every row of the widest verify window.
inline constexpr size_t kHistSlots = (size_t) basalt::program::serve::Runtime::kPenaltyWindowCap * (size_t) basalt::kernels::kVerifyMaxT;

// All engine objects belong to startup and outlive run(). Callbacks borrow the same objects.
struct Context {
    Options& o;
    std::string& ppl_base;
    std::string& ppl_out;
    basalt::core::ModelFile& model_file;
    std::vector<int64_t>& split_at;
    std::vector<int>& split_devs;
    bool& split_same;
    bool& multi_gpu;
    const bool& pipe_batch_want;
    const bool& no_spec;
    std::string& err;
    double& main_link_gbps;
    basalt::core::ModelGeometry& g;
    int64_t& K;
    std::vector<std::pair<int32_t, int32_t>>& profile;
    double& peer_hot_share;
    std::vector<std::pair<int32_t, int32_t>>& profile_loaded;
    const bool& pf_borrow;
    basalt::core::WeightTable& wt;
    int32_t*& d_mrope;
    std::vector<int32_t>& mrope_host;
    std::string& cvec_summary;
    basalt::core::SessionState& ss;
    cudaStream_t& main_stream;
    void* const& main_cs;
    basalt::kernels::PleTable& ple_table;
    basalt::vision::CudaEncoder& vis_enc;
    std::vector<std::unique_ptr<engine_local::GpuStage>>& stages;
    engine_local::GpuStage* const& last_st;
    std::function<int(int64_t)> stage_of;
    std::vector<std::pair<int32_t, int32_t>>& profile_all;
    const int64_t& kv_floor;
    /// the KV floor's pool on each card (--kv-pool full|N; 0: CUDA0, k: stage k - 1), empty without one
    std::vector<std::unique_ptr<basalt::core::SharedKvPool>>& kv_pools;
    std::vector<std::vector<engine_local::SlotSession>>& bslot_ss;
    std::vector<int64_t>& slot_cap;
    bool& slot0_is_solo;
    basalt::core::MtpDrafter& mtp;
    const bool& mtp_on;
    basalt::core::Dflash2Drafter& dflash2;   ///< the block drafter, in place of the MTP (df_on)
    const bool& df_on;
    const uint64_t window_arena_planned;   ///< the verify window's arena the auto cache was sized for (0: not sized)
    basalt::core::DmtpDrafter& dmtp;   ///< the DMTP drafter: the MTP's T1 plus a block for T2..T7 (dm_on)
    const bool& dm_on;
    const basalt::core::QsaState* const& mtp_kv;
    const int64_t& n_vocab;
    std::optional<basalt::program::grammar::PackVocab>& grammar_vocab;
    basalt::core::NativeHead& native_head;
    basalt::core::NativeHead& mtp_head;
    basalt::core::FileExpertSource& src;
    basalt::core::ExpertSource*& srcp;
    basalt::core::ExpertCache& xcache;
    basalt::core::PeerExperts& peer;
    std::vector<std::unique_ptr<basalt::core::PeerExperts>>& xpeers;
    engine_local::Drive& drive;
    std::vector<int32_t>& host_res;
    std::function<cudaError_t(int32_t*)> res_put;
    int32_t*& d_res;
    basalt::core::TokenHits& thits;
    const bool& graph_hits;
    int64_t& auto_lend_pct;
    int64_t& auto_ceiling;
    basalt::kernels::cpu::ExpertPool& pool;
    std::vector<std::unique_ptr<engine_local::PromptStage>>& pstages;
    std::function<int64_t()> read_cap;
    const int64_t& kSplitRefCells;
    int64_t& split_hand_rows;
    int64_t& split_chunk_cap;
    int64_t& split_peer_rows;
    std::function<engine_local::SplitPart(int64_t, int64_t, int64_t)> split_part;
    std::function<std::string(int, const std::vector<int>&)> split_layers_text;
    const std::vector<int>& split_cuts;
    basalt::model::StageTuner& split_tuner;
    int& split_stages;
    basalt::program::ExpertSpill& tier_spill;
    std::function<void()> report_expert_tiers;
};

// Serves until QUIT or stdin closes; returns the process exit code.
int run(Context& context);

}  // namespace serve
}  // namespace basalt::models::qwen4exp
