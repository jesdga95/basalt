// src/models/mistral5/experts.hpp - the routed experts where core::ExpertTier keeps them: the main card's from a device
// table of blobs, the others computed by the CPU pool beside the card's (adapted from the Gemma 4 port's hand-off).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <vector>
#include <memory>
#include <string>

namespace basalt::models::mistral5 {

class Mistral5Model;
struct PromptRefill;

// Sole owner while the prompt borrows complete layers from a drained decode plan.
// Both streams drain before return. Each bank ends in a separate read-ahead pad.
struct PromptLayers {
    struct Bank {
        uint8_t* data = nullptr;
        std::array<const uint8_t*, 512> table{};
    };
    std::array<Bank, 2> bank{};
    PromptLayers() = default;
    PromptLayers(const PromptLayers&) = delete;
    PromptLayers& operator=(const PromptLayers&) = delete;
    ~PromptLayers() {
        for (auto& b : bank) if (b.data) cudaFree(b.data);
    }
    bool any() const { return bank[0].data || bank[1].data; }
    const uint8_t* get(int l, int e) const {
        if (l < 1 || l > 2 || e < 0 || e >= 512 || !bank[l - 1].data) return nullptr;
        return bank[l - 1].table[e];
    }
    bool trim(std::string& err) {
        for (int i = 1; i >= 0; --i) {
            auto& b = bank[i];
            if (!b.data) continue;
            if (cudaFree(b.data) != cudaSuccess) {
                err = "cannot release a saved prompt layer";
                return false;
            }
            b.data = nullptr;
            break;
        }
        return true;
    }
};

/// The placement is the tier's: each layer's device table holds the card address of every expert on the card and 0 for
/// the others. A decode window's grouped kernel computes the pairs whose expert has an address (moe_plan leaves the others
/// out); when any pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread
/// spinning on it has the CPU pool compute those pairs from the RAM tier into mapped rows, which the card's merge
/// (moe_merge) takes once the ticket is done. A layer without such a pair neither rings nor waits; with every expert on the
/// card (off_card() false) the windows hold no hand-off at all. With ExpertTier::visit_reads(), that thread also has the
/// experts only the file holds read into the RAM tier (visit), and the pool computes each as it lands.
///
/// The tables follow the placement a window late: a window's choices go through the tier's lookups and promotions once
/// the next window is launched. The tier can read immutable evictions into spare RAM early. Device writes wait
/// for the last possible reader in that window and land before the following one. A prompt settles every copy first
/// (prompt_begin).
class TierExperts {
public:
    ~TierExperts();
    /// `rows`: mapped host rows [m.window_rows() * n_used][n_latent] the host's pairs land in.
    static std::unique_ptr<TierExperts> make(const Mistral5Model& m, core::ExpertTier& tier, float* rows, bool automatic, std::string& err);

    /// The batch shares one complete-layer copy plan across all its slots.
    void rearm_copies();
    /// Release multi-slot decode copies, synchronize, and rebuild device tables without consuming pending window choices.
    bool release_copies(cudaStream_t stream, std::string& err);

    /// The current tables have at least one expert off the main card.
    bool off_card() const;
    /// Every expert of every layer in the current tables resides on the main card.
    bool all_on_card() const;
    /// Whether step 0 of solo MTP drafting should wait on RAM experts through the doorbell.
    bool draft_ram_step0() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;

    /// Layer l's running count of each expert's pairs on the card, for its plan to add to; null for a drafter's layer and
    /// while an expert is off the card (the host's lookups count those windows).
    uint32_t* tally(int l) const;
    /// Between windows: the pairs the card counted since the last call go to the tier's expert map.
    void note_routes();

    /// The off-card tier's choice log doubles as the window router's output, rows * k IDs per layer.
    int32_t* choices(int l, int rows) const;

    /// Before a window: the copies the one before carried land and the tables are written again (on `stream`) when the
    /// placement moved. The doorbell's thread spins from here.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After begin_window, when a second card can be reached card to card: has its chain for a window of `rows` rows queued
    /// (by a thread of its own, the launches may wait on the card), so the window's second-card pairs skip the host. Rows
    /// beyond PeerDirect::rows(), or no such card, leave the window on the doorbell.
    bool launch_peers(int rows, std::string& err);
    /// After layer l's router and latent projection (before the card's own experts): the choices and `x` (the latent rows)
    /// to the second card that holds layer l's experts, when the window runs card to card.
    void peer_send(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    /// Temporary copies of the drafter's RAM experts, hidden while staging and released on pressure.
    bool begin_draft(cudaStream_t stream, std::string& err);
    /// Settle promotions and stage the changed target rows while the draft runs.
    bool prepare_target(cudaStream_t stream, std::string& err);
    void retry_draft();
    void new_request();
    uint64_t copy_bytes() const;
    bool has_draft_copies() const;
    bool has_saved_draft() const;
    bool plan_refill(PromptRefill& plan, int bank) const;
    void accept_refill(uint8_t*& device, const PromptRefill& plan);
    bool drop_saved_draft(std::string& err);
    bool priority_ready() const;
    bool prepare_copies(cudaStream_t stream, std::string& err, PromptLayers* held = nullptr);
    int filling_limit() const;
    bool advance_prompt(std::string& err);
    /// Temporary routed hits otherwise counted as RAM by the underlying tier.
    int64_t routed_hits() const;
    void report_copies(int64_t& slots, uint64_t& bytes, const PromptLayers* retained) const;
    /// After layer l's router: the rows and choices of the pairs off the card to the host (`x` the experts' latent input
    /// rows). The router has already written the choices into this layer's log.
    void ring(int l, int rows, const float* x, cudaStream_t stream);
    /// A drafter's layer (no log, no CPU pool): only the pairs of the experts a second card holds go through the doorbell,
    /// and merge_peer lays their rows in; the rows of the others off the cards are left as they were (zeroed).
    bool peer() const;
    void ring_peer(int l, int rows, const float* x, const int32_t* ids, cudaStream_t stream);
    void merge_peer(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot); then the layer's event. While
    /// it waits on the host, `warm_bytes` at `warm` (the next weights the window reads) come into L2.
    void merge(int l, int rows, float* out, cudaStream_t stream, const void* warm = nullptr,
               size_t warm_bytes = 0);
    /// Single-card fused merge and latent_combine (k = 10, width = 768) with L2 warming of critical-path ranges.
    void merge_combine(int l, int rows, const float* weights, const float* card_rows, const float* norm, float eps,
                       float* out, cudaStream_t stream, const WarmRanges& warm);
    /// L2 prefetch budget for merge-time warming (7/12 of device L2).
    size_t l2_warm_bytes() const;
    /// Once the window is launched: the window before's choices through the tier's lookups and promotions, then each
    /// layer's queued copies go out behind its group's event or a later merge.
    void issue_copies(bool scored = false);
    /// Retire any peer post without publishing choices from an incomplete window.
    void abort_window(const std::string& err, cudaStream_t stream);
    /// At the window's end (before its sync): the choices' log to the host, for the next window's issue_copies.
    void end_window(int rows, cudaStream_t stream);
    /// A session settled at a position: of the last window's rows, the `kept` from `row0` are tokens it kept. Only kept rows are learned (the tier's recency is a function of the accepted tokens, not of the window shapes);
    /// the rows of a window nobody settles are never learned.
    void settle_rows(int row0, int kept);
    /// Before a prompt: every queued copy lands, the tables follow (the prompt reads the places as they are) and the last
    /// window's choices go through the lookups.
    bool prompt_begin(cudaStream_t stream, std::string& err, bool save_draft = false, PromptLayers* keep = nullptr,
                      bool drain_restore = true);
    /// Park the doorbell thread while asleep (no periodic wakeups) and unpark it on wake.
    void set_parked(bool parked);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
