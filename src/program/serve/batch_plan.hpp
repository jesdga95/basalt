// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (no GPU).
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::program::serve {

/// The drafts to ask for the next window: up to one more than the window just verified used (at least 2), so a chained
/// drafter's long window grows a row at a time where its drafts pay. Cost-planned windows instead grow by one row from
/// their planned width. A block drafter makes its whole block in one pass and offers every draft of it; the drafts read
/// back are as many as the session made.
int drafts_ahead(int T, int most, bool cost_planned = false);

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap);

/// Drafts with stated chances in a batch round: each slot verifies its leading drafts while the chance that all of them
/// are kept stays above kConfident x the busy share of the slots (with fewer slots busy a round's tokens fall while a row
/// costs about the same), at least kSpecMin and at most kSpecMax of them (as many as it has). After ingine-batch's
/// batch_engine.cpp (Apache-2.0).
constexpr double kConfident = 0.5;
constexpr int kSpecMin = 2, kSpecMax = 4;

/// The rows of each slot's window by that rule (joint[i][k]: the chance slot i's drafts 0..k are all kept; `slots` the
/// batch slots there are), within `cap`: past it the least likely drafts beyond each slot's first kSpecMin come off first,
/// then a row at a time from the slot with most, the later slot on a tie, down to one each. With more slots than rows
/// each may take the cap.
std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                        int active_slots = 0);

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap);

/// The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an
/// even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then fitted to the
/// round by batch_fair_shares. A split of one row a slot stays one row: a round where only some slots draft pays the
/// drafting slots' wider window for a few slots' drafts.
int full_window_rows(int cap, int slots);

/// Cuts every group that holds windows of the base model and windows with an adapter in two: a window's graph is one or the
/// other. Different adapters share a window.
void part_adapted_groups(std::vector<std::vector<size_t>>& groups, const std::vector<bool>& adapted);

/// The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model
/// gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), not over the
/// round's. Other models share the batch's rows over the round's slots.
int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft);

/// The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full
/// draft model, else all the round's slots.
int pipeline_share_slots(int job_slots, int total_slots, bool full_draft);

/// The row budget and share slot count of one continuation microbatch (`job_slots` of `total_slots` in flight) under a
/// per-window `batch_cap` and round budget `round_cap` (= max(batch_cap, round_rows(total_slots))).
struct PipelineJobBudget {
    int micro_cap = 0;
    int share_slots = 0;
};

PipelineJobBudget pipeline_continuation_budget(int batch_cap, int round_cap, int job_slots, int total_slots, bool full_draft);

/// Fair row shares for a full_draft_windows plan whose budget `cap` is already scoped to `rows` (a full round or one
/// continuation microbatch), without scaling `cap` by `rows.size() / total_slots` a second time.
std::vector<int> full_draft_window_shares(const std::vector<int>& rows, int cap);

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                              size_t max_segs = basalt::kernels::kWindowSegsMax);

/// Split groups at residency transitions without changing their order or exceeding the original group caps.
inline std::vector<std::vector<size_t>> split_groups_by_paged(const std::vector<std::vector<size_t>>& groups,
                                                               const std::vector<bool>& paged) {
    std::vector<std::vector<size_t>> out;
    for (const auto& group : groups) {
        std::vector<size_t> current;
        bool current_paged = false;
        for (const size_t i : group) {
            const bool next_paged = paged[i];
            if (!current.empty() && next_paged != current_paged) {
                out.push_back(std::move(current));
                current.clear();
            }
            current_paged = next_paged;
            current.push_back(i);
        }
        if (!current.empty()) out.push_back(std::move(current));
    }
    return out;
}

/// How a round's windows are cut into groups, by what the rounds measured: a model's cost a row is not smooth in the group's
/// rows (a device-planned tail that holds a few rows, an attention tile, a kernel that runs a wide window in tiles), and the
/// engine does not know where it bends. For each class of a round's total rows (see klass) every number
/// of near-equal groups (1..4) keeps a running mean of the rows a millisecond of the round's windows took; a round takes the
/// number that has run fastest (a split only when it beats one group by kClear), a number never run is tried now and then, and every 24th round of the class tries the next number
/// so the means follow the state (the experts' placement, the slots' lengths) the measurements were made in. A retry that leaves
/// the number it tried clearly behind (kClear) waits twice as long before the class's next one, up to kBackoffMax times; a retry
/// that does not starts the wait over. A model whose wide window is cheapest a row keeps one group; a model whose narrow groups
/// are cheaper splits.
class GroupPolicy {
public:
    static constexpr int kClasses = 15, kArms = 4;
    GroupPolicy();
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp,
    /// its slots joining, passes through the classes its steady rounds do not share).
    static int klass(int rows);
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs);
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms);
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe();
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    static constexpr int kMinSamples = 3, kProbeRounds = 2;
    static constexpr int64_t kRefreshEvery = 24, kBackoffMax = 16;
    double value_[kClasses][kArms + 1] = {};
    int n_[kClasses][kArms + 1] = {};
    int64_t round_ = 0;
    int64_t rounds_[kClasses] = {};   ///< the class's rounds, its next retry and the wait before the one after
    int64_t due_[kClasses], wait_[kClasses];
    int probe_[kClasses] = {};   ///< the class's last retried number
    int64_t seen_[kClasses][kArms + 1] = {};   ///< the class's round of each number's last measurement
    int probe_left_ = 0, probe_key_ = 0, probe_k_ = 1, probe_seen_ = 0;   ///< a probe of an old mean in progress
    bool probe_stale_ = false;
    int64_t taken_[kArms + 1] = {};
    int last_key_ = 0, last_arms_ = 0, last_best_ = 1;
    bool last_retry_ = false;
};

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    RoundArms();
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots);
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms);
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const;
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    void finish_retry();
    int pick(int key);
    double value_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false;
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    bool draft(int slots) { return first(slots); }
};

/// How many draft rows a batch round takes (for full_draft_windows or measured MoE models), from a calibrated cost of a
/// window of R rows: t(R) = a + b R + c U(R), U(R) = E (1 - (1 - k / E)^R) the experts R rows of different sequences
/// route to (E experts, k a row). Past a few slots U saturates, so a draft row costs little more than its dense share
/// and the round keeps drafting. a, b, c are fitted (non-negative, relative error) over the windows measured, older ones
/// fading; the drafter's pass is a measured constant a round. Until the fit holds, rounds take full windows, every fourth
/// one a random share so the fit sees several widths at each concurrency.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
class DraftCost {
public:
    void set_experts(int n_expert, int k);
    double uniq(int rows) const;
    /// A window of `rows` rows took `ms`.
    void observe(int rows, double ms);
    /// The drafter's pass of a round took `ms`.
    void observe_draft(double ms);
    bool ready() const { return ok_; }
    double predict(int rows) const { return std::max(1e-3, p_[0] + p_[1] * rows + p_[2] * uniq(rows)); }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// When `trim_rows` is given (window_rows_class), only executable widths that will not be silently trimmed are scored.
    /// rounds_: the calls so far, for the exploration rounds before the fit holds.
    /// When `causal` is true (any slot in the round is sampled), stops at the first marginal row that fails `exec_ok`
    /// or does not improve tokens per ms so later drafts never rescue earlier ones.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap,
                            const std::function<int(int)>& trim_rows = {}, bool causal = false);
    std::string describe() const;
private:
    static constexpr double kKeep = 0.995;   // an old window's weight fades by this a window
    uint32_t rng() { return seed_ = seed_ * 1664525u + 1013904223u; }
    // Non-negative least squares by coordinate descent on the columns scaled to unit RMS, a small ridge on the scaled
    // coefficients (NInfer's SpeculativeCostModel::fit)
    void fit();
    static constexpr int64_t kMinWindows = 24;
    int e_ = 0, k_ = 0;
    double m_[3][3] = {}, v_[3] = {}, p_[3] = {}, w_ = 0.0;
    double draft_ms_ = 0.0;
    int64_t n_ = 0, nd_ = 0, rounds_ = 0;
    bool ok_ = false;
    uint32_t seed_ = 12345u;
};

/// Whether a round runs every ready slot (arm 0) or one of them while the others wait (arm 1): on a model whose rows of
/// different sequences share little (each conversation routes its own experts) a lone slot's window with its full drafts
/// can give more tokens a ms than a batch of all, so a batched round is never slower than serving its slots in turn.
/// Splits `rows` (with >= 2 windows) into two row-balanced microbatches of at most `cap` rows and `max_segs` segments
/// each for 2-card split pipelining, keeping slot order inside each microbatch. Falls back to `batch_groups` when
/// fewer than 2 windows exist or the windows do not fit into two groups.
std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                       size_t max_segs = basalt::kernels::kWindowSegsMax);

}  // namespace basalt::program::serve
