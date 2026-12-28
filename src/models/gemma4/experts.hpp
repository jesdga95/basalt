// src/models/gemma4/experts.hpp - the routed experts where core::ExpertTier keeps them: the main card's from a device table
// of blobs, the others computed by the CPU pool beside the card's.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/models/gemma4/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

namespace basalt::models::gemma4 {

struct Geometry;

/// The placement is the tier's: each layer's device table holds the card address of every expert on the card and 0 for
/// the others. A decode window's grouped kernel computes the pairs whose expert has an address (moe_plan leaves the others
/// out); when any pair's expert is off the card the layer rings a doorbell in mapped memory (moe_ring) and a host thread
/// spinning on it has the CPU pool compute those pairs from the RAM tier into mapped rows, which the card's merge
/// (moe_merge) takes once the ticket is done. A layer without such a pair neither rings nor waits; with every expert on the
/// card (off_card() false) the windows hold no hand-off at all.
///
/// The tables follow the placement a window late: a window's choices go through the tier's lookups and promotions when
/// the next window begins (begin_window), the promotions' copies go out behind each layer's experts in that window
/// (issue_copies, after the layer's recorded event) and land before the one after it, so no copy sits between two
/// windows and a window never reads a slot being written. A prompt settles every copy first (prompt_begin).
class TierExperts {
public:
    ~TierExperts();
    /// Device memory for the pointer table, choice log, and hand-off sequence.
    static uint64_t device_bytes(int layers, int experts);
    /// `rows`: mapped host rows [max_rows * g.n_used][n_embd] the host's pairs land in. `max_rows`: the widest window
    /// (up to kBatchRows). `staged`: prompts stage the experts off the card. `lo`, `n`: the tier covers the model's layers
    /// [lo, lo + n) (a split card's slice; one card: 0 and every layer).
    static std::unique_ptr<TierExperts> make(const Geometry& g, bool staged, core::ExpertTier& tier, int lo, int n,
                                             float* rows, int max_rows, std::string& err);

    /// Some expert is (or may be) off the card: windows hand those pairs off and prompts stage them.
    bool off_card() const;
    /// Layer l's device table: n_expert blob addresses on the card, 0 off it.
    const unsigned long long* tab(int l) const;

    /// Before a window: the last window's choices through the tier's lookups and promotions, the copies the one before it
    /// carried landed and the tables written again (on `stream`) when the placement moved. The doorbell's thread spins
    /// from here.
    bool begin_window(cudaStream_t stream, std::string& err);
    /// After layer l's router: the rows and choices of the pairs off the card to the host (`xr` the router's unweighted
    /// normed rows, `w` the experts' norm weights); and the window's choices into the log.
    void ring(int l, int rows, const float* xr, const float* w, const int32_t* ids, cudaStream_t stream);
    /// After the card's own pairs: the host's rows of layer l into `out` (row r * k + slot); then the layer's event.
    void merge(int l, int rows, const int32_t* ids, float* out, cudaStream_t stream);
    /// Once the window is launched: each layer's queued copies go out behind its event.
    void issue_copies();
    /// At the window's end (before its sync): the choices' log to the host, for the next begin_window.
    void end_window(int rows, cudaStream_t stream);
    /// A window whose layers did not run: its choices are not taken up (the next begin_window promotes nothing).
    void abort_window();
    /// Before a prompt: every queued copy lands and the tables follow (the prompt reads the places as they are).
    bool prompt_begin(cudaStream_t stream, std::string& err);
    /// Park the doorbell thread while asleep (no periodic wakeups) and unpark it on wake.
    void set_parked(bool parked);
    /// Whether the doorbell's thread hit an error: the bell is aborted for good.
    bool failed(std::string& err) const;
#ifdef BASALT_TEST_INJECTION
    /// Test-only (BASALT_TEST_INJECTION builds): the next end_window reports an expert failure, so a batch's
    /// second-card check fails after the forward, as a late card failure would.
    void arm_end_window_failure_for_test();
#endif

private:
    struct Impl;
    TierExperts();
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::gemma4
