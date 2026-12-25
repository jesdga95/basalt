// src/models/dory2/model.hpp - Dory 2.0 loaded on one card: the pack's weights, the loop conditioning table and the caches
// of every session, all allocated by plan().
#pragma once

#include "models/dory2/forward.hpp"
#include "models/dory2/pack.hpp"
#include "models/dory2/weights.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::dory2 {

/// --loops as given (0: the release's n_recurrent_loops). Set by the adapter's flag, read by plan().
int& loops_flag();
/// --loop-draft as given (0: off). Set by the adapter's flag, read by plan().
int& loop_draft_flag();
/// --gdp-state bf16 (false: fp32). Set by the adapter's flag, read by plan().
bool& gdp_bf16_flag();

constexpr int kMaxSessions = 64;   ///< chats one start holds

/// The device bytes of a start beside its weights: each session's caches, the pass's scratch, and the logits, bias and
/// pick buffers, and the conversion scratch when the caches' K block is too small to hold it.
struct SessionBytes {
    uint64_t kv = 0, running = 0, output = 0;                 ///< a session's
    uint64_t scratch = 0, conversion = 0, chain = 0, batch = 0;   ///< the model's
    int sessions = 1;
    uint64_t total() const { return (uint64_t) sessions * (kv + running + output) + scratch + conversion + chain + batch; }
};
/// `draft` adds the chain's copy of the running state (the drafts run on the main cache) and one row of draft logits.
SessionBytes session_bytes(const Geometry& g, int loops, int64_t context, uint64_t conversion_scratch, bool draft = false,
                           int sessions = 1);
/// The longest context up to `most` whose session_bytes fit in `room`; 0 when none does.
int64_t fitting_context(const Geometry& g, int loops, int64_t most, uint64_t room, uint64_t conversion_scratch,
                        bool draft = false, int sessions = 1);

class Dory2Session;

class Dory2Model final : public model::LoadedModel {
public:
    ~Dory2Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }
    /// Opens the pack, allocates every weight and queues its read (conditioning weights and state_alpha to host memory),
    /// then allocates the caches and the scratch. Refuses a context that does not fit, naming the longest that does.
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    /// Builds and uploads the loop table and softplus(state_alpha), frees their host weights, makes the session.
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const Geometry& geo() const { return pack_.geo; }
    const Weights& weights() const { return weights_; }
    Cache& cache(int session = 0) { return caches_[(size_t) session]; }
    int sessions() const { return (int) caches_.size(); }
    /// The stream of every session: their passes share the forward scratch.
    cudaStream_t stream() const { return stream_; }
    model::BatchShared& batch() { return batch_; }
    /// The batch pass's logits [kBatchRows][n_vocab] and picks [kBatchRows] (device, and pinned); null with one session.
    float* batch_logits() const { return batch_logits_; }
    int32_t* batch_picks() const { return batch_picks_; }
    int32_t* batch_picks_host() const { return batch_picks_h_; }
    std::vector<Lane>& batch_lanes() { return batch_lanes_; }   ///< the batch window in flight
    /// The batch window in flight failed: its sessions' states are unknown until a restore or a new conversation.
    void batch_failed();
    /// The chain's copy of the running state, one block of the main cache's running_bytes. Allocated only when drafting.
    float* chain_gdp() const { return chain_gdp_; }
    /// The session whose drafts the copy belongs to (the last draft_begin's).
    const void*& chain_owner() { return chain_owner_; }
    /// The drafter's token count per window, 0 when off (the flag is off, or the model runs 1 loop).
    int loop_draft() const { return loop_draft_; }
    Forward& forward() { return *forward_; }
    int device() const { return device_; }

private:
    Pack pack_;
    model::ModelDesc desc_;
    Weights weights_;
    std::vector<Cache> caches_;   ///< one a session
    cudaStream_t stream_ = nullptr;
    model::BatchShared batch_;
    float* batch_logits_ = nullptr;
    int32_t *batch_picks_ = nullptr, *batch_picks_h_ = nullptr;
    std::vector<Lane> batch_lanes_;
    std::vector<Dory2Session*> open_;   ///< the sessions attach made, by index
    const void* chain_owner_ = nullptr;
    float* chain_gdp_ = nullptr;   ///< the drafts' copy of the running state; the main cache's cells serve the drafts
    int loop_draft_ = 0;
    std::unique_ptr<Forward> forward_;
    std::vector<void*> device_blocks_;                             ///< every device allocation, freed by the destructor
    std::map<std::string, std::vector<uint8_t>> host_;             ///< conditioning weights, by tensor name, until attach
    int64_t context_ = 0;
    int device_ = 0;
    int read_fd_ = -1;   ///< the pack's descriptor, read by the queued reads; closed by the destructor
};

}  // namespace basalt::models::dory2
