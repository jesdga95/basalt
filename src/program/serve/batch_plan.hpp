// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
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
/// drafter's long window grows a row at a time where its drafts pay.  A block drafter makes its whole block in one pass and
/// offers every draft of it; the drafts read back are as many as the session made.
inline int drafts_ahead(int T, int most) {
    if (most <= 1) return 0;
    return std::clamp(std::max(T, 2), 1, most - 1);
}

/// The most rows each active slot's window may take in a batch of `cap` rows. joint[i][k] is the chance slot i's drafts
/// 0..k are all kept. With no more slots than rows, one pass serves them all: each slot takes one row, then each further
/// row goes to the slot whose next draft is likeliest kept (the earlier slot on a tie), and rows no draft wants go round
/// the slots in turn (a lookup proposal may still take them). With more slots than rows each may take the cap.
inline std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<int> rows(n, 1);
    int left = cap - (int) n;
    for (; left > 0; --left) {
        size_t best = n;
        for (size_t i = 0; i < n; ++i) {
            const size_t k = (size_t) rows[i] - 1;   // the draft its next row would verify
            if (k < joint[i].size() && joint[i][k] > 0 && (best == n || joint[i][k] > joint[best][(size_t) rows[best] - 1])) best = i;
        }
        if (best == n) break;
        ++rows[best];
    }
    for (size_t i = 0; left > 0; i = (i + 1) % n, --left) ++rows[i];
    return rows;
}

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
inline std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                               int active_slots = 0) {
    const size_t n = joint.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    const size_t busy = active_slots > 0 ? std::max<size_t>(n, (size_t) active_slots) : n;
    const double theta = std::max(0.05, kConfident * (double) busy / (double) std::max<size_t>(busy, (size_t) slots));
    std::vector<int> rows(n, 1);
    int total = 0;
    for (size_t i = 0; i < n; ++i) {
        int k = 0;
        while (k < kSpecMax && k < (int) joint[i].size() && (joint[i][(size_t) k] > theta || k < kSpecMin)) ++k;
        rows[i] = 1 + k;
        total += rows[i];
    }
    while (total > cap) {   // the least likely draft past the first kSpecMin of its slot, the later slot on a tie
        size_t worst = n;
        for (size_t i = 0; i < n; ++i)
            if (rows[i] - 1 > kSpecMin && (worst == n || joint[i][(size_t) rows[i] - 2] <= joint[worst][(size_t) rows[worst] - 2])) worst = i;
        if (worst == n) break;
        --rows[worst];
        --total;
    }
    while (total > cap) {
        size_t most = 0;
        for (size_t i = 1; i < n; ++i)
            if (rows[i] >= rows[most]) most = i;
        --rows[most];
        --total;
    }
    return rows;
}

/// The rows of a batch round for drafters that set their own windows' length (no chances to weigh): from the rows each window would take
/// alone (`want`, at least 1 each). With no more slots than rows one pass serves them all: windows that fit together keep their rows, else the
/// rows are shared max-min fairly (the windows wanting least are served in full, the others split what is left evenly, a
/// remainder row going to the window wanting less, then the earlier slot), so no slot is held to one row while another
/// takes the pass. With more slots than rows each may take the cap.
inline std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
    const size_t n = want.size();
    if (n == 0) return {};
    if ((int) n > cap) return std::vector<int>(n, cap);
    std::vector<size_t> ord(n);
    for (size_t i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return want[a] < want[b]; });
    std::vector<int> rows(n, 1);
    int left = cap;
    for (size_t k = 0; k < n; ++k) {
        const int rest = (int) (n - k);
        const int share = std::max(1, (left + rest - 1) / rest);
        rows[ord[k]] = std::max(1, std::min(want[ord[k]], share));
        left -= rows[ord[k]];
    }
    return rows;
}

/// The rows each slot's whole draft window may take in a round of `cap` rows over `slots` slots (full draft windows): an
/// even split, and when that leaves every slot a draft (two rows or more), one row more, the windows then fitted to the
/// round by batch_fair_shares. A split of one row a slot stays one row: a round where only some slots draft pays the
/// drafting slots' wider window for a few slots' drafts.
inline int full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}

/// Cuts every group that holds windows of the base model and windows with an adapter in two: a window's graph is one or the
/// other. Different adapters share a window.
inline void part_adapted_groups(std::vector<std::vector<size_t>>& groups, const std::vector<bool>& adapted) {
    for (size_t k = 0; k < groups.size(); ++k) {
        std::vector<size_t> base, rest;
        for (const size_t i : groups[k]) (adapted[i] ? rest : base).push_back(i);
        if (base.empty() || rest.empty()) continue;
        groups[k] = std::move(base);
        groups.insert(groups.begin() + (std::ptrdiff_t) ++k, std::move(rest));
    }
}

/// The row cap of one job of a split pipeline's continuation (`job_slots` of `total_slots` in flight). A full draft model
/// gives its job the whole batch: its windows are split over the job's own slots (pipeline_share_slots), not over the
/// round's. Other models share the batch's rows over the round's slots.
inline int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft) {
    if (full_draft) return batch_rows;
    return std::max(job_slots, (batch_rows * job_slots + total_slots - 1) / total_slots);
}

/// The slots that share a job's rows (full_window_rows, and the drafts a job's slots may take): its own slots for a full
/// draft model, else all the round's slots.
inline int pipeline_share_slots(int job_slots, int total_slots, bool full_draft) {
    return full_draft ? job_slots : total_slots;
}

/// The windows of `rows` packed into groups of at most `cap` rows and at most `max_segs` segments, first fit in slot
/// order: each group starts at the first window not yet taken and takes every later one that still fits. Any window
/// larger than `cap` runs alone in its own group rather than being dropped.
inline std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                                     size_t max_segs = basalt::kernels::kWindowSegsMax) {
    std::vector<std::vector<size_t>> out;
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<bool> taken(rows.size(), false);
    for (size_t first = 0; first < rows.size(); ++first) {
        if (taken[first]) continue;
        std::vector<size_t> group;
        if (rows[first] > cap) {
            group.push_back(first);
            taken[first] = true;
            out.push_back(std::move(group));
            continue;
        }
        int n = 0;
        for (size_t i = first; i < rows.size() && group.size() < seg_cap; ++i)
            if (!taken[i] && n + rows[i] <= cap) {
                group.push_back(i);
                taken[i] = true;
                n += rows[i];
            }
        out.push_back(std::move(group));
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
    GroupPolicy() {
        for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
    }
    /// The row-count class of a round: 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256 rows and more (a run's ramp,
    /// its slots joining, passes through the classes its steady rounds do not share).
    static int klass(int rows) {
        static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256};
        int k = 0;
        while (k < kClasses - 1 && rows > up[k]) ++k;
        return k;
    }
    /// The groups of `rows` (one per slot window) under `cap` rows and `max_segs` segments a group.
    std::vector<std::vector<size_t>> groups(const std::vector<int>& rows, int cap, size_t max_segs) {
        auto one = batch_groups(rows, cap, max_segs);
        ++round_;
        last_arms_ = 0;
        if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
        int total = 0;
        for (const int r : rows) total += r;
        const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
        int k = 1;
        const int64_t r = ++rounds_[key];
        last_retry_ = false;
        if (probe_left_ > 0 && probe_key_ == key) {   // a probe of a number whose mean was old: it holds for a few rounds
            k = probe_k_;
            last_retry_ = --probe_left_ == 0;
        } else {
            probe_left_ = 0;
            probe_stale_ = false;
            if (n_[key][1] >= kMinSamples) {
                // one window unless a split measured clearly faster: every window repeats its fixed costs (the drafter's
                // screen, the plan, the commit, the launches), which a near tie leaves unmeasured
                double best = value_[key][1] * (1.0 + kClear);
                for (int a = 2; a <= kmax; ++a)
                    if (n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
                int unmeasured = 0;
                for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                    if (n_[key][a] < 2) unmeasured = a;
                if (unmeasured != 0 && round_ % 8 == 0) {
                    k = unmeasured;
                } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                    last_best_ = k;
                    // every other number in turn (the retry after the best's is not always the same one: a number the retries
                    // skipped keeps a mean from a past state, a transient one included, and is never measured again)
                    int a = probe_[key];
                    do { a = a % kmax + 1; } while (a == k);
                    probe_[key] = a;
                    k = a;
                    last_retry_ = true;
                    // a number last measured long ago is measured again over a few rounds, which replace its old mean (one
                    // round at a rate of kRate would take a dozen retries, each waiting longer, to move it)
                    if (rounds_[key] - seen_[key][a] > 3 * kRefreshEvery && n_[key][a] > 0) {
                        probe_stale_ = true;
                        probe_key_ = key;
                        probe_k_ = a;
                        probe_left_ = kProbeRounds - 1;
                        probe_seen_ = 0;
                        last_retry_ = probe_left_ == 0;
                    }
                }
            }
        }
        auto g = k == 1 ? std::move(one) : batch_groups(rows, (total + k - 1) / k, max_segs);
        last_key_ = key;
        last_arms_ = (int) std::min<size_t>(g.size(), kArms);
        ++taken_[last_arms_];
        return g;
    }
    /// The round's windows (all its groups) took `ms` for `rows` rows in all.
    void observe_round(int rows, double ms) {
        if (last_arms_ == 0 || rows < 1 || ms <= 0.0) return;
        const double v = (double) rows / ms;
        double& val = value_[last_key_][last_arms_];
        int& n = n_[last_key_][last_arms_];
        if (probe_stale_) {
            val = ++probe_seen_ == 1 ? v : val + (v - val) / (double) probe_seen_;
            if (probe_left_ == 0) probe_stale_ = false;
        } else {
            val = n == 0 ? v : val + kRate * (v - val);
        }
        seen_[last_key_][last_arms_] = rounds_[last_key_];
        if (n < 1 << 20) ++n;
        if (last_retry_) {   // a number clearly behind the fastest waits longer for its next retry
            const double best = value_[last_key_][last_best_];
            wait_[last_key_] = best > 0.0 && val < best * (1.0 - kClear) ? std::min(2 * wait_[last_key_], kRefreshEvery * kBackoffMax)
                                                                         : kRefreshEvery;
            due_[last_key_] = rounds_[last_key_] + wait_[last_key_];
            last_retry_ = false;
        }
        last_arms_ = 0;
    }
    /// The rounds cut into 1..4 groups since the last call, and the rows a ms (x100) of each measured number of groups for the
    /// classes seen; empty before any round.
    std::string describe() {
        std::string out;
        char b[96];
        for (int a = 1; a <= kArms; ++a) {
            std::snprintf(b, sizeof b, "%s%d groups x%lld", a > 1 ? ", " : "", a, (long long) taken_[a]);
            out += b;
            taken_[a] = 0;
        }
        out += "; rows a ms by round class (4,8,12,16,24,32,48,64,96,128,160,192,224,256) and groups:";
        for (int k = 0; k < kClasses; ++k) {
            bool any = false;
            for (int a = 1; a <= kArms; ++a) any = any || n_[k][a] > 0;
            if (!any) continue;
            std::snprintf(b, sizeof b, " [%d:", k);
            out += b;
            for (int a = 1; a <= kArms; ++a) {
                std::snprintf(b, sizeof b, " %.2f", n_[k][a] > 0 ? value_[k][a] : 0.0);
                out += b;
            }
            out += "]";
        }
        return out;
    }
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

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots the rounds keep a running
/// mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first kWarm are not counted (the windows also verify the drafts the round before made, or
/// made none); each arm is measured kMinSamples times, arm 0 first, then the better one runs and every kRefreshRuns-th
/// run of the class tries the other, so the means follow the state; as GroupPolicy's retries, a retry that does not make
/// the retried arm the preferred one doubles the wait before the next, up to kBackoffMax times, so a near tie does not
/// keep flipping arms, and its fresh mean is only adopted whole when it wins (otherwise it is blended in half so one
/// noisy run does not swing the estimate). The measured rate includes the per-round overhead (`overhead_ms`, the
/// command-thread gap between rounds), so a plain round's smaller token yield per round pays for the extra rounds it
/// needs. A plain-to-drafted switch enters recovery: the first rounds rebuild the drafter's chain and lose productivity,
/// their samples stay out of the steady drafted mean but remain accounted as the switch's cost, and the decision compares
/// expected tokens per ms over a kHorizonRounds horizon with that switch cost included. A lone slot always takes arm 0.
class RoundArms {
public:
    enum class State { DRAFTED_STABLE, PLAIN_STABLE, DRAFT_RECOVERY };
    static constexpr int kRun = 8, kWarm = 2, kMinSamples = 24, kRefreshRuns = 16, kBackoffMax = 8;
    static constexpr int kHorizonRounds = 256, kRecoveryMaxRounds = 64;
    RoundArms() {
        for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
    }
    /// The class of a round of `slots` running slots: 2..15 each their own, 16 and more share the last class (a lone slot
    /// always drafts), so a round of two, three or four slots is judged on its own rounds, not another width's.
    static int slot_class(int slots) { return slots <= 2 ? 0 : slots >= 16 ? GroupPolicy::kClasses - 1 : slots - 2; }
    State state(int slots) const { return slots < 2 ? State::DRAFTED_STABLE : state_[slot_class(slots)]; }
    bool recovering(int slots) const { return slots >= 2 && state_[slot_class(slots)] == State::DRAFT_RECOVERY; }
    double steady_rate(int slots, int arm) const {
        return slots < 2 ? 0.0 : value_[slot_class(slots)][arm & 1];
    }
    struct SwitchCost {
        int recoveries = 0;
        int64_t transition_rounds = 0, recovery_rounds = 0;
        double transition_ms = 0.0, recovery_ms = 0.0;
        bool last_valid = false;
        int64_t last_rounds = 0;
        double last_ms = 0.0;
        double last_rate_over_horizon = 0.0;
    };
    SwitchCost switch_cost(int slots) const {
        SwitchCost out;
        if (slots < 2) return out;
        const int k = slot_class(slots);
        out.recoveries = (int) recoveries_[k];
        out.transition_rounds = transition_rounds_total_[k];
        out.recovery_rounds = recovery_rounds_total_[k];
        out.transition_ms = transition_ms_total_[k];
        out.recovery_ms = recovery_ms_total_[k];
        out.last_valid = switch_valid_[k];
        out.last_rounds = switch_rounds_[k];
        out.last_ms = switch_ms_[k];
        out.last_rate_over_horizon = switch_rate(k);
        return out;
    }
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots) {
        if (slots < 2) {
            finish_retry();
            key_ = -1;
            return true;
        }
        const int key = slot_class(slots);
        const bool key_changed = key != key_;
        bool boundary = false;
        if (key_changed) {
            finish_retry();
            key_ = key;
            run_ = 0;
            if (state_[key] == State::DRAFT_RECOVERY) {
                arm_ = 0;
            } else {
                ++runs_[key];
                arm_ = pick(key);
                apply_pick_state(key);
            }
            boundary = true;
        } else {
            ++run_;
            const bool retry_needs_steady = retry_ && retry_obs_ < kRetryFreshMin;
            if (run_ >= kRun && state_[key] != State::DRAFT_RECOVERY && !retry_needs_steady) {
                boundary = true;
                finish_retry();
                run_ = 0;
                ++runs_[key];
                arm_ = pick(key);
                apply_pick_state(key);
            }
        }
        if (boundary) {
            if (last_arm_[key] < 0) {
                last_arm_[key] = arm_;
                since_switch_[key] = 0;
            } else if (last_arm_[key] != arm_) {
                last_arm_[key] = arm_;
                ++arm_changes_[key];
                since_switch_[key] = 0;
            }
        }
        ++since_switch_[key_];
        ++rounds_all_[key_][arm_];
        windows_all_[key_][arm_] += slots;
        if (retry_) {
            ++retry_rounds_all_[key_];
            retry_windows_all_[key_] += slots;
        }
        return arm_ == 0;
    }
    /// The round gave `tokens` tokens in `ms` of round time, with `offered` draft tokens verified and `accepted` kept.
    void observe(int tokens, double ms) { observe(tokens, ms, 0.0, 0, 0, 0, 0, 0); }
    void observe(int tokens, double ms, int offered, int accepted) { observe(tokens, ms, 0.0, offered, accepted, 0, 0, 0); }
    void observe(int tokens, double ms, double overhead_ms, int offered, int accepted) {
        observe(tokens, ms, overhead_ms, offered, accepted, 0, 0, 0);
    }
    /// The round also paid `overhead_ms` outside its own time (the command-thread gap before it): its measured rate is
    /// tokens a ms of the round plus that overhead, since the extra rounds plain needs pay it once each.  `slots`,
    /// `draft_lines` (drafts left for the next round's chain) and `draft_windows` (slot windows that launched the drafter)
    /// feed the per-round diagnostics and the recovery state; decisions read the same rate as before.
    void observe(int tokens, double ms, double overhead_ms, int offered, int accepted, int slots, int draft_lines,
                 int draft_windows) {
        if (key_ < 0 || tokens < 1 || ms <= 0.0) return;
        const double gap_ms = std::max(0.0, overhead_ms);
        const double total_ms = ms + gap_ms;
        const int dkey = key_, darm = arm_;
        ++diag_rounds_[dkey][darm];
        slots_all_[dkey][darm] += std::max(0, slots);
        lines_all_[dkey][darm] += std::max(0, draft_lines);
        draft_windows_all_[dkey][darm] += std::max(0, draft_windows);
        round_ms_all_[dkey][darm] += ms;
        overhead_ms_all_[dkey][darm] += gap_ms;
        total_ms_all_[dkey][darm] += total_ms;
        tokens_all_[dkey][darm] += tokens;
        since_switch_all_[dkey][darm] += since_switch_[dkey];
        since_switch_max_[dkey][darm] = std::max(since_switch_max_[dkey][darm], since_switch_[dkey]);
        const bool is_recovery = state_[dkey] == State::DRAFT_RECOVERY && darm == 0;
        if (is_recovery) {
            const double v = (double) tokens / total_ms;
            if (rec_transition_open_[dkey]) {
                ++cur_tr_rounds_[dkey];
                cur_tr_tokens_[dkey] += tokens;
                cur_tr_offered_[dkey] += offered;
                cur_tr_accepted_[dkey] += accepted;
                cur_tr_ms_[dkey] += total_ms;
                const double lines_ps = slots > 0 ? (double) std::max(0, draft_lines) / (double) slots
                                                 : (double) std::max(0, draft_lines);
                const double steady_lines = chain_lines_steady_[dkey];
                bool chain_ready;
                if (slots <= 0 || (draft_lines <= 0 && draft_windows <= 0 && steady_lines <= 0.0))
                    chain_ready = true;
                else if (steady_lines > 0.0)
                    chain_ready = lines_ps >= steady_lines;
                else
                    chain_ready = draft_lines > 0 || draft_windows > 0;
                if (chain_ready) rec_transition_open_[dkey] = false;
            } else {
                ++cur_rec_rounds_[dkey];
                cur_rec_tokens_[dkey] += tokens;
                cur_rec_offered_[dkey] += offered;
                cur_rec_accepted_[dkey] += accepted;
                cur_rec_ms_[dkey] += total_ms;
            }
            const bool near_steady = n_[dkey][0] == 0 ||
                                     (value_[dkey][0] > 0.0 && v >= value_[dkey][0] * kRecoveryNear);
            const int64_t elapsed = cur_tr_rounds_[dkey] + cur_rec_rounds_[dkey];
            if ((!rec_transition_open_[dkey] && near_steady) || elapsed >= kRecoveryMaxRounds) complete_recovery(dkey);
        }
        acc_all_[key_][arm_] += accepted;
        off_all_[key_][arm_] += offered;
        if (retry_) {
            retry_acc_all_[key_] += accepted;
            retry_off_all_[key_] += offered;
            if (run_ < kWarm) {   // the retry run's warm-up rounds: their observations are discarded
                ++retry_dropped_[key_];
                return;
            }
            if (is_recovery) return;
            retry_tok_ += (double) tokens;
            retry_ms_ += total_ms;
            ++retry_obs_;
            return;
        }
        if (run_ < kWarm) {   // a run's warm-up rounds: its chain settles and verifies the drafts made before it
            ++warm_rounds_[key_][arm_];
            return;
        }
        if (is_recovery) return;
        update_steady(key_, arm_, tokens, total_ms, slots, draft_lines, draft_windows);
    }
    /// True once any multi-slot round has used the policy.
    bool used() const {
        for (int k = 0; k < GroupPolicy::kClasses; ++k)
            if (rounds_all_[k][0] + rounds_all_[k][1] > 0 || retries_[k] > 0) return true;
        return false;
    }
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured, and per class the round, window and draft
    /// counts (drafted/plain arms), plus retry costs: retries/rounds/windows/fresh observations/discarded warm-ups/
    /// accepted/offered drafts/fresh ms; empty before any round.
    std::string describe() const {
        std::string out;
        char b[512];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (n_[k][0] + n_[k][1] == 0 && rounds_all_[k][0] + rounds_all_[k][1] == 0 && retries_[k] == 0) continue;
            std::snprintf(b, sizeof b,
                          " [%d: %.3f %.3f rounds=%lld/%lld obs=%lld/%lld warm=%lld/%lld win=%lld/%lld acc=%lld/%lld "
                          "off=%lld/%lld | retry=%lld/%lld/%lld/%lld/%lld/%lld/%lld/%.1fms]",
                          k, value_[k][0], value_[k][1], (long long) rounds_all_[k][0], (long long) rounds_all_[k][1],
                          (long long) obs_rounds_[k][0], (long long) obs_rounds_[k][1], (long long) warm_rounds_[k][0],
                          (long long) warm_rounds_[k][1], (long long) windows_all_[k][0], (long long) windows_all_[k][1],
                          (long long) acc_all_[k][0], (long long) acc_all_[k][1], (long long) off_all_[k][0],
                          (long long) off_all_[k][1], (long long) retries_[k], (long long) retry_rounds_all_[k],
                          (long long) retry_windows_all_[k], (long long) retry_obs_total_[k], (long long) retry_dropped_[k],
                          (long long) retry_acc_all_[k], (long long) retry_off_all_[k], retry_ms_total_[k]);
            out += b;
        }
        out += "; round diagnostics (drafted/plain: state, slots, draft lines/windows, offered/slot, accepted/offered, "
               "total ms, rounds since switch max, transition rounds/ms, recoveries/recovery rounds/last switch ms):";
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (diag_rounds_[k][0] + diag_rounds_[k][1] == 0 && arm_changes_[k] == 0 &&
                recovery_rounds_total_[k] == 0 && transition_rounds_total_[k] == 0 && recoveries_[k] == 0) continue;
            const double os0 = slots_all_[k][0] > 0 ? (double) off_all_[k][0] / (double) slots_all_[k][0] : 0.0;
            const double os1 = slots_all_[k][1] > 0 ? (double) off_all_[k][1] / (double) slots_all_[k][1] : 0.0;
            const double ar0 = off_all_[k][0] > 0 ? (double) acc_all_[k][0] / (double) off_all_[k][0] : 0.0;
            const double ar1 = off_all_[k][1] > 0 ? (double) acc_all_[k][1] / (double) off_all_[k][1] : 0.0;
            const double ms0 = diag_rounds_[k][0] > 0 ? total_ms_all_[k][0] / (double) diag_rounds_[k][0] : 0.0;
            const double ms1 = diag_rounds_[k][1] > 0 ? total_ms_all_[k][1] / (double) diag_rounds_[k][1] : 0.0;
            std::snprintf(b, sizeof b,
                          " [%d: st=%s slots=%lld/%lld dlines=%lld/%lld dwin=%lld/%lld oslot=%.2f/%.2f arate=%.3f/%.3f "
                          "ms=%.1f/%.1f sw=%lld/%lld tr=%lld/%.1fms rec=%lld/%lld/%.1fms]",
                          k, state_name(state_[k]), (long long) slots_all_[k][0], (long long) slots_all_[k][1],
                          (long long) lines_all_[k][0], (long long) lines_all_[k][1],
                          (long long) draft_windows_all_[k][0], (long long) draft_windows_all_[k][1], os0, os1, ar0, ar1,
                          ms0, ms1, (long long) since_switch_max_[k][0], (long long) since_switch_max_[k][1],
                          (long long) transition_rounds_total_[k], transition_ms_total_[k],
                          (long long) recoveries_[k], (long long) recovery_rounds_total_[k], recovery_ms_last_[k]);
            out += b;
        }
        return out;
    }
    /// Per-round raw-time diagnostics kept apart from describe() so calls that fold the gap into the round time and
    /// calls that pass it separately keep identical policy diagnostics.
    std::string describe_rounds() const {
        std::string out;
        char b[256];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (diag_rounds_[k][0] + diag_rounds_[k][1] == 0) continue;
            const double r0 = diag_rounds_[k][0] > 0 ? round_ms_all_[k][0] / (double) diag_rounds_[k][0] : 0.0;
            const double r1 = diag_rounds_[k][1] > 0 ? round_ms_all_[k][1] / (double) diag_rounds_[k][1] : 0.0;
            const double g0 = diag_rounds_[k][0] > 0 ? overhead_ms_all_[k][0] / (double) diag_rounds_[k][0] : 0.0;
            const double g1 = diag_rounds_[k][1] > 0 ? overhead_ms_all_[k][1] / (double) diag_rounds_[k][1] : 0.0;
            const double s0 = slots_all_[k][0] > 0 ? (double) lines_all_[k][0] / (double) slots_all_[k][0] : 0.0;
            const double s1 = slots_all_[k][1] > 0 ? (double) lines_all_[k][1] / (double) slots_all_[k][1] : 0.0;
            if (!out.empty()) out += "; ";
            std::snprintf(b, sizeof b, "[%d: work_ms=%.2f/%.2f gap_ms=%.2f/%.2f dlines/slot=%.2f/%.2f]", k, r0, r1, g0, g1,
                          s0, s1);
            out += b;
        }
        return out;
    }
private:
    static constexpr double kRate = 0.10, kPlainMargin = 0.04, kRetryMargin = 0.08;
    static constexpr double kRecoveryNear = 0.90;
    static constexpr int kRetryFreshMin = kRun - kWarm;
    static constexpr double kRetryLeadMargin = 0.15;
    static const char* state_name(State s) {
        switch (s) {
        case State::DRAFTED_STABLE: return "DRAFTED_STABLE";
        case State::PLAIN_STABLE: return "PLAIN_STABLE";
        case State::DRAFT_RECOVERY: return "DRAFT_RECOVERY";
        }
        return "DRAFTED_STABLE";
    }
    /// Which arm is preferred for `drafted` (arm 0) and `plain` (arm 1) at `margin`: plain only when it clearly beats
    /// drafting, a near tie keeps drafting.
    static int preferred(double drafted, double plain, double margin) { return plain > drafted * (1.0 + margin) ? 1 : 0; }
    void start_recovery(int key) {
        state_[key] = State::DRAFT_RECOVERY;
        rec_transition_open_[key] = true;
        cur_tr_rounds_[key] = cur_tr_tokens_[key] = cur_tr_offered_[key] = cur_tr_accepted_[key] = 0;
        cur_rec_rounds_[key] = cur_rec_tokens_[key] = cur_rec_offered_[key] = cur_rec_accepted_[key] = 0;
        cur_tr_ms_[key] = cur_rec_ms_[key] = 0.0;
    }
    void close_recovery(int key, bool completed) {
        if (state_[key] != State::DRAFT_RECOVERY) return;
        const int64_t tr_r = cur_tr_rounds_[key], rec_r = cur_rec_rounds_[key];
        const int64_t sw_r = tr_r + rec_r;
        const double tr_ms = cur_tr_ms_[key], rec_ms = cur_rec_ms_[key];
        if (completed && sw_r > 0) {
            switch_valid_[key] = true;
            switch_rounds_[key] = sw_r;
            switch_tokens_[key] = cur_tr_tokens_[key] + cur_rec_tokens_[key];
            switch_ms_[key] = tr_ms + rec_ms;
            recovery_ms_last_[key] = tr_ms + rec_ms;
        }
        transition_rounds_total_[key] += tr_r;
        transition_ms_total_[key] += tr_ms;
        recovery_rounds_total_[key] += rec_r;
        recovery_ms_total_[key] += rec_ms;
        if (completed) ++recoveries_[key];
        state_[key] = State::DRAFTED_STABLE;
        rec_transition_open_[key] = false;
        cur_tr_rounds_[key] = cur_tr_tokens_[key] = cur_tr_offered_[key] = cur_tr_accepted_[key] = 0;
        cur_rec_rounds_[key] = cur_rec_tokens_[key] = cur_rec_offered_[key] = cur_rec_accepted_[key] = 0;
        cur_tr_ms_[key] = cur_rec_ms_[key] = 0.0;
    }
    void complete_recovery(int key) { close_recovery(key, true); }
    void apply_pick_state(int key) {
        const State prev = state_[key];
        if (arm_ == 0) {
            if (prev == State::DRAFT_RECOVERY) return;
            if (prev == State::PLAIN_STABLE || last_arm_[key] == 1)
                start_recovery(key);
            else
                state_[key] = State::DRAFTED_STABLE;
        } else {
            if (prev == State::DRAFT_RECOVERY) close_recovery(key, false);
            state_[key] = State::PLAIN_STABLE;
        }
    }
    void update_steady(int key, int arm, int tokens, double total_ms, int slots, int draft_lines, int draft_windows) {
        const double v = (double) tokens / total_ms;
        double& val = value_[key][arm];
        int& n = n_[key][arm];
        const double a = std::max(kRate, 1.0 / (double) (n + 1));
        const double aa = std::min(1.0, a);
        val = n == 0 ? v : val + aa * (v - val);
        if (n == 0) {
            tok_avg_[key][arm] = tokens;
            ms_avg_[key][arm] = total_ms;
        } else {
            tok_avg_[key][arm] += aa * ((double) tokens - tok_avg_[key][arm]);
            ms_avg_[key][arm] += aa * (total_ms - ms_avg_[key][arm]);
        }
        if (arm == 0 && slots > 0 && (draft_lines > 0 || draft_windows > 0 || chain_lines_steady_[key] > 0.0)) {
            const double lines_ps = (double) std::max(0, draft_lines) / (double) slots;
            chain_lines_steady_[key] =
                chain_lines_steady_[key] <= 0.0 ? lines_ps : chain_lines_steady_[key] + aa * (lines_ps - chain_lines_steady_[key]);
        }
        if (n < 1 << 20) ++n;
        ++obs_rounds_[key][arm];
    }
    /// Expected tokens a ms over kHorizonRounds for switching from plain to drafted, with the last measured transition
    /// and recovery cost (tokens and total ms, overhead included once) charged before the steady drafted mean.
    double switch_rate(int key) const {
        if (!switch_valid_[key]) return value_[key][0];
        const double ms_d = ms_avg_[key][0] > 0.0 ? ms_avg_[key][0] : 1.0;
        const double tok_d = tok_avg_[key][0] > 0.0 ? tok_avg_[key][0] : value_[key][0] * ms_d;
        const int64_t sw_r = switch_rounds_[key];
        const int avail = std::max(0, kHorizonRounds - (int) std::min<int64_t>(sw_r, kHorizonRounds));
        const double total_ms = switch_ms_[key] + (double) avail * ms_d;
        const double total_tok = (double) switch_tokens_[key] + (double) avail * tok_d;
        if (!(total_ms > 0.0) || !(total_tok > 0.0)) return value_[key][0];
        return total_tok / total_ms;
    }
    void finish_retry() {
        if (!retry_) return;
        if (key_ >= 0) {
            if (state_[key_] == State::DRAFT_RECOVERY) {   // keep the recovery cost and state; close only the retry mark
                due_[key_] = runs_[key_] + wait_[key_];
                retry_ = false;
                retry_tok_ = retry_ms_ = 0.0;
                retry_obs_ = 0;
                return;
            }
            if (retry_obs_ > 0) {
                const double fresh = retry_tok_ / retry_ms_;
                const double other = value_[key_][1 - arm_];
                const double drafted = arm_ == 0 ? fresh : other;
                const double plain = arm_ == 1 ? fresh : other;
                const double fresh_tok = retry_tok_ / (double) retry_obs_;
                const double fresh_ms = retry_ms_ / (double) retry_obs_;
                retry_obs_total_[key_] += retry_obs_;
                retry_ms_total_[key_] += retry_ms_;
                // only a retry that clearly makes the retried arm the preferred one adopts its fresh mean whole and earns
                // the short wait again; a near tie blends it in half and backs off, so probes do not keep flipping arms
                if (preferred(drafted, plain, kRetryMargin) == arm_) {
                    value_[key_][arm_] = fresh;
                    tok_avg_[key_][arm_] = fresh_tok;
                    ms_avg_[key_][arm_] = fresh_ms;
                    wait_[key_] = kRefreshRuns;
                } else {
                    value_[key_][arm_] = 0.5 * value_[key_][arm_] + 0.5 * fresh;
                    tok_avg_[key_][arm_] = 0.5 * tok_avg_[key_][arm_] + 0.5 * fresh_tok;
                    ms_avg_[key_][arm_] = 0.5 * ms_avg_[key_][arm_] + 0.5 * fresh_ms;
                    wait_[key_] = std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax);
                }
            } else {   // a retry closed before any fresh observation (a lone slot) still backs off its next try
                wait_[key_] = std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax);
            }
            due_[key_] = runs_[key_] + wait_[key_];
        }
        retry_ = false;
        retry_tok_ = retry_ms_ = 0.0;
        retry_obs_ = 0;
    }
    int pick(int key) {
        if (n_[key][0] < kMinSamples) return 0;
        if (n_[key][1] < kMinSamples) {
            // stop the initial plain run early unless it is clearly ahead with one full run measured
            if (n_[key][1] >= kRun - kWarm && preferred(value_[key][0], value_[key][1], kRetryMargin) == 0) return 0;
            return 1;
        }
        double drafted = value_[key][0];
        if (state_[key] == State::PLAIN_STABLE || state_[key] == State::DRAFT_RECOVERY)
            drafted = switch_rate(key);
        // plain rounds (arm 1) must beat drafted ones by kPlainMargin: a near tie (noise on a small edge) keeps drafting
        const int best = preferred(drafted, value_[key][1], kPlainMargin);
        if (runs_[key] < due_[key]) return best;
        if (best == 0 && state_[key] == State::DRAFTED_STABLE &&
            value_[key][0] > value_[key][1] * (1.0 + kRetryLeadMargin)) {
            wait_[key] = std::min<int64_t>(2 * wait_[key], kRefreshRuns * kBackoffMax);
            due_[key] = runs_[key] + wait_[key];
            return best;
        }
        retry_ = true;
        ++retries_[key];
        retry_tok_ = retry_ms_ = 0.0;
        retry_obs_ = 0;
        return 1 - best;
    }
    double value_[GroupPolicy::kClasses][2] = {};
    double tok_avg_[GroupPolicy::kClasses][2] = {}, ms_avg_[GroupPolicy::kClasses][2] = {};
    int n_[GroupPolicy::kClasses][2] = {};
    int key_ = -1, arm_ = 0, run_ = 0;
    int64_t runs_[GroupPolicy::kClasses] = {};   ///< the class's runs, its next retry and the wait before the one after
    int64_t due_[GroupPolicy::kClasses], wait_[GroupPolicy::kClasses];
    bool retry_ = false;
    double retry_tok_ = 0.0, retry_ms_ = 0.0;
    int retry_obs_ = 0;
    int64_t rounds_all_[GroupPolicy::kClasses][2] = {}, windows_all_[GroupPolicy::kClasses][2] = {};
    int64_t obs_rounds_[GroupPolicy::kClasses][2] = {}, warm_rounds_[GroupPolicy::kClasses][2] = {};
    int64_t acc_all_[GroupPolicy::kClasses][2] = {}, off_all_[GroupPolicy::kClasses][2] = {};
    int64_t retries_[GroupPolicy::kClasses] = {}, retry_rounds_all_[GroupPolicy::kClasses] = {};
    int64_t retry_windows_all_[GroupPolicy::kClasses] = {}, retry_obs_total_[GroupPolicy::kClasses] = {};
    int64_t retry_dropped_[GroupPolicy::kClasses] = {}, retry_acc_all_[GroupPolicy::kClasses] = {};
    int64_t retry_off_all_[GroupPolicy::kClasses] = {};
    double retry_ms_total_[GroupPolicy::kClasses] = {};
    // per-round diagnostics: every observed round (warm, recovery and retry included) by class and arm
    int64_t diag_rounds_[GroupPolicy::kClasses][2] = {}, slots_all_[GroupPolicy::kClasses][2] = {};
    int64_t lines_all_[GroupPolicy::kClasses][2] = {}, draft_windows_all_[GroupPolicy::kClasses][2] = {};
    int64_t tokens_all_[GroupPolicy::kClasses][2] = {};
    double round_ms_all_[GroupPolicy::kClasses][2] = {}, overhead_ms_all_[GroupPolicy::kClasses][2] = {};
    double total_ms_all_[GroupPolicy::kClasses][2] = {};
    int64_t since_switch_all_[GroupPolicy::kClasses][2] = {}, since_switch_max_[GroupPolicy::kClasses][2] = {};
    int64_t since_switch_[GroupPolicy::kClasses] = {}, arm_changes_[GroupPolicy::kClasses] = {};
    int last_arm_[GroupPolicy::kClasses] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // policy states and switching cost: transition (chain rebuild) and recovery (temporary productivity loss) stay
    // out of the steady drafted mean but are charged to the strategy over the decision horizon
    State state_[GroupPolicy::kClasses] = {};
    bool rec_transition_open_[GroupPolicy::kClasses] = {};
    int64_t cur_tr_rounds_[GroupPolicy::kClasses] = {}, cur_tr_tokens_[GroupPolicy::kClasses] = {};
    int64_t cur_tr_offered_[GroupPolicy::kClasses] = {}, cur_tr_accepted_[GroupPolicy::kClasses] = {};
    double cur_tr_ms_[GroupPolicy::kClasses] = {};
    int64_t cur_rec_rounds_[GroupPolicy::kClasses] = {}, cur_rec_tokens_[GroupPolicy::kClasses] = {};
    int64_t cur_rec_offered_[GroupPolicy::kClasses] = {}, cur_rec_accepted_[GroupPolicy::kClasses] = {};
    double cur_rec_ms_[GroupPolicy::kClasses] = {};
    bool switch_valid_[GroupPolicy::kClasses] = {};
    int64_t switch_rounds_[GroupPolicy::kClasses] = {}, switch_tokens_[GroupPolicy::kClasses] = {};
    double switch_ms_[GroupPolicy::kClasses] = {};
    double chain_lines_steady_[GroupPolicy::kClasses] = {};
    int64_t recoveries_[GroupPolicy::kClasses] = {};
    int64_t transition_rounds_total_[GroupPolicy::kClasses] = {}, recovery_rounds_total_[GroupPolicy::kClasses] = {};
    double transition_ms_total_[GroupPolicy::kClasses] = {}, recovery_ms_total_[GroupPolicy::kClasses] = {};
    double recovery_ms_last_[GroupPolicy::kClasses] = {};
};

/// Whether a round's slots draft (arm 0) or run one row a slot (arm 1): a draft row's cost against what it returns depends on
/// the model's window (a row of the same sequence, an expert tail that plans a wider window another way) and on its drafter
/// (one pass for every slot or one slot at a time).  A lone slot always drafts (the solo loop's rule).
class SpecPolicy : public RoundArms {
public:
    bool draft(int slots) { return first(slots); }
};

/// Whether a batch round follows SpecPolicy's measured whole-round draft switch: a measured_rounds model's bandit path, or
/// a model whose session asks for adaptive drafting. Not with --reproducible (fixed
/// rules) nor on a round that also reads prompt rows (its time is not a decode round's).
inline bool adaptive_draft_round(bool bandits, bool adaptive_model, bool reproducible, bool any_reading) {
    return bandits || (!reproducible && !any_reading && adaptive_model);
}

/// How many draft rows a batch round takes (for full_draft_windows or measured MoE models), from a calibrated cost of a
/// window of R rows: t(R) = a + b R + c U(R), U(R) = E (1 - (1 - k / E)^R) the experts R rows of different sequences
/// route to (E experts, k a row). Past a few slots U saturates, so a draft row costs little more than its dense share
/// and the round keeps drafting. a, b, c are fitted (non-negative, relative error) over the windows measured, older ones
/// fading; the drafter's pass is a measured constant a round. Until the fit holds, rounds take full windows, every fourth
/// one a random share so the fit sees several widths at each concurrency.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
class DraftCost {
public:
    void set_experts(int n_expert, int k) {
        e_ = (n_expert > 0 && k > 0) ? n_expert : 0;
        k_ = (n_expert > 0 && k > 0) ? std::min(k, n_expert) : 0;
    }
    double uniq(int rows) const {
        if (rows <= 0 || e_ <= 0 || k_ <= 0) return 0.0;
        if (k_ >= e_) return (double) e_;
        return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, (double) rows));
    }
    /// A window of `rows` rows took `ms`.
    void observe(int rows, double ms) {
        if (rows < 1 || !(ms >= 1e-3) || !std::isfinite(ms)) return;
        // relative rows (features / ms against 1): every window weighs the same whatever its cost
        const double f[3] = {1.0 / ms, (double) rows / ms, uniq(rows) / ms};
        if (!std::isfinite(f[0] * f[0]) || !std::isfinite(f[1] * f[1]) || !std::isfinite(f[2] * f[2])) return;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m_[i][j] = kKeep * m_[i][j] + f[i] * f[j];
            v_[i] = kKeep * v_[i] + f[i];
        }
        w_ = kKeep * w_ + 1.0;
        ++n_;
        fit();
    }
    /// The drafter's pass of a round took `ms`.
    void observe_draft(double ms) {
        if (ms <= 0.0) return;
        draft_ms_ = nd_ == 0 ? ms : draft_ms_ + 0.1 * (ms - draft_ms_);
        ++nd_;
    }
    bool ready() const { return ok_; }
    double predict(int rows) const { return std::max(1e-3, p_[0] + p_[1] * rows + p_[2] * uniq(rows)); }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// When `trim_rows` is given (window_rows_class), only executable widths that will not be silently trimmed are scored.
    /// rounds_: the calls so far, for the exploration rounds before the fit holds.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap,
                            const std::function<int(int)>& trim_rows = {}) {
        const int n = (int) joint.size();
        if (n == 0) return {};
        std::vector<int> out((size_t) n, 1);
        ++rounds_;
        std::vector<std::pair<double, int>> marg;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < (int) joint[(size_t) i].size() && j + 1 < most; ++j) {
                const double v = joint[(size_t) i][(size_t) j];
                if (std::isfinite(v) && v > 0.0) marg.push_back({v, i});
            }
        std::stable_sort(marg.begin(), marg.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        const int room = std::max(0, std::min((int) marg.size(), cap - n));
        const auto exec_ok = [&](int total) {
            return !trim_rows || std::max(n, std::min(total, trim_rows(total))) == total;
        };
        int take = room;
        if (!ok_) {
            if (rounds_ % 4 == 0 && room > 0) take = (int) (rng() % (uint32_t) (room + 1));
            if (trim_rows && !exec_ok(n + take)) {
                int best_c = 0, best_d = (std::numeric_limits<int>::max)();
                for (int cand = 0; cand <= room; ++cand) {
                    if (!exec_ok(n + cand)) continue;
                    const int d = std::abs(cand - take);
                    if (d < best_d) { best_d = d; best_c = cand; }
                }
                take = best_c;
            }
        } else {
            double tok = n, best = n / (predict(n) + draft_ms_);
            take = 0;
            for (int m = 1; m <= room; ++m) {
                tok += marg[(size_t) m - 1].first;
                if (!exec_ok(n + m)) continue;
                const double v = tok / (predict(n + m) + draft_ms_);
                if (v > best) {
                    best = v;
                    take = m;
                }
            }
        }
        for (int m = 0; m < take; ++m) ++out[(size_t) marg[(size_t) m].second];
        return out;
    }
    std::string describe() const {
        char b[160];
        std::snprintf(b, sizeof b, "t(R) = %.3f + %.4f R + %.4f U(R) ms, drafter %.3f ms (%s, %lld windows)", p_[0], p_[1], p_[2],
                      draft_ms_, ok_ ? "fitted" : "calibrating", (long long) n_);
        return b;
    }
private:
    static constexpr double kKeep = 0.995;   // an old window's weight fades by this a window
    uint32_t rng() { return seed_ = seed_ * 1664525u + 1013904223u; }
    // Non-negative least squares by coordinate descent on the columns scaled to unit RMS, a small ridge on the scaled
    // coefficients (NInfer's SpeculativeCostModel::fit)
    void fit() {
        if (n_ < kMinWindows || w_ <= 0.0) return;
        double norm[3], g[3][3], r[3], x[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) norm[i] = std::sqrt(m_[i][i] / w_);
        for (int i = 0; i < 3; ++i) {
            r[i] = norm[i] > 0.0 ? v_[i] / norm[i] : 0.0;
            for (int j = 0; j < 3; ++j) g[i][j] = norm[i] > 0.0 && norm[j] > 0.0 ? m_[i][j] / (norm[i] * norm[j]) : 0.0;
        }
        for (int sweep = 0; sweep < 400; ++sweep) {
            double change = 0.0;
            for (int j = 0; j < 3; ++j) {
                if (norm[j] <= 0.0) continue;
                double off = 0.0;
                for (int k = 0; k < 3; ++k)
                    if (k != j) off += g[j][k] * x[k];
                const double ridge = j == 0 ? 1e-6 : 0.015;
                const double nx = std::max(0.0, (r[j] - off) / (g[j][j] + ridge));
                change = std::max(change, std::fabs(nx - x[j]));
                x[j] = nx;
            }
            if (change <= 1e-10) break;
        }
        double p[3];
        for (int i = 0; i < 3; ++i) p[i] = norm[i] > 0.0 ? x[i] / norm[i] : 0.0;
        if (!(p[0] + p[1] + p[2] * uniq(1) > 0.0)) return;
        for (int i = 0; i < 3; ++i) p_[i] = p[i];
        ok_ = true;
    }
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
inline std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                              size_t max_segs = basalt::kernels::kWindowSegsMax) {
    if (rows.size() < 2) return batch_groups(rows, cap, max_segs);
    const size_t seg_cap = std::max<size_t>(1, max_segs);
    std::vector<size_t> ord(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return rows[a] > rows[b]; });
    std::vector<size_t> g[2];
    int sum[2] = {0, 0};
    for (const size_t idx : ord) {
        const int r = rows[idx];
        const int first = (sum[0] <= sum[1]) ? 0 : 1;
        const int second = 1 - first;
        if (g[first].size() < seg_cap && sum[first] + r <= cap) {
            g[first].push_back(idx);
            sum[first] += r;
        } else if (g[second].size() < seg_cap && sum[second] + r <= cap) {
            g[second].push_back(idx);
            sum[second] += r;
        } else {
            return batch_groups(rows, cap, max_segs);
        }
    }
    if (g[0].empty() || g[1].empty()) return batch_groups(rows, cap, max_segs);
    std::sort(g[0].begin(), g[0].end());
    std::sort(g[1].begin(), g[1].end());
    return {std::move(g[0]), std::move(g[1])};
}

}  // namespace basalt::program::serve
