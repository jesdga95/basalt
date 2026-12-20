// src/program/serve/batch_plan.hpp - how a round's windows share a batch's rows (header-only, no GPU).
#pragma once

#include "basalt/kernels/window_segs.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <functional>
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

/// Two ways to run a round, chosen by what the rounds measured: for each class of running slots (as GroupPolicy's classes) the
/// rounds keep a running mean of the tokens a millisecond of the whole round gave each way (arm 0 and arm 1). An arm holds for
/// a run of kRun rounds, whose first is not counted (its windows verify the drafts the round before made, or made none); each
/// arm is measured kMinSamples times, arm 0 first, then the faster one runs and every kRefreshRuns-th run of the class tries the
/// other, so the means follow the state; as GroupPolicy's retries, one that leaves the other arm clearly behind doubles the
/// wait before the next, up to kBackoffMax times. A lone slot always takes arm 0.
class RoundArms {
public:
    static constexpr int kRun = 4, kMinSamples = 2, kRefreshRuns = 32, kBackoffMax = 8;
    RoundArms() {
        for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
    }
    /// Whether this round of `slots` running slots takes arm 0.
    bool first(int slots) {
        if (slots < 2) {
            finish_retry();
            key_ = -1;
            return true;
        }
        const int key = GroupPolicy::klass(slots);
        if (key != key_ || ++run_ >= kRun) {
            finish_retry();
            if (key != key_) key_ = key;
            run_ = 0;
            ++runs_[key];
            arm_ = pick(key);
        }
        return arm_ == 0;
    }
    /// The round gave `tokens` tokens in `ms`.
    void observe(int tokens, double ms) {
        if (key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
        const double v = (double) tokens / ms;
        double& val = value_[key_][arm_];
        int& n = n_[key_][arm_];
        val = n == 0 ? v : val + kRate * (v - val);
        if (n < 1 << 20) ++n;
    }
    /// The tokens a ms (x1) of arm 0 and arm 1 for the classes measured; empty before any.
    std::string describe() const {
        std::string out;
        char b[64];
        for (int k = 0; k < GroupPolicy::kClasses; ++k) {
            if (n_[k][0] + n_[k][1] == 0) continue;
            std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
            out += b;
        }
        return out;
    }
private:
    static constexpr double kRate = 0.15, kClear = 0.05;
    void finish_retry() {
        if (!retry_) return;
        if (key_ >= 0) {   // the retried arm's run ended: clearly behind, the next retry waits longer
            const double best = value_[key_][1 - arm_];
            wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear) ? std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax)
                                                                                   : kRefreshRuns;
            due_[key_] = runs_[key_] + wait_[key_];
        }
        retry_ = false;
    }
    int pick(int key) {
        if (n_[key][0] < kMinSamples) return 0;
        if (n_[key][1] < kMinSamples) return 1;
        const int best = value_[key][1] > value_[key][0] ? 1 : 0;
        if (runs_[key] < due_[key]) return best;
        retry_ = true;
        return 1 - best;
    }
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

/// Trims a group's per-slot row counts down to `target` total rows (keeping >= 1 row per slot and leaving prompt-reading
/// slots untouched). When `joint` is given (one entry per slot in `rows`), drops the draft row with the lowest marginal
/// joint probability first (ties broken by longest window, later slot); otherwise drops from the longest window first.
inline std::vector<int> trim_group_rows(const std::vector<int>& rows, const std::vector<size_t>& group, int target,
                                        const std::function<bool(size_t)>& is_reading = {},
                                        const std::vector<std::vector<double>>* joint = nullptr,
                                        const std::function<bool(size_t)>& is_grammar = {}) {
    std::vector<int> want(rows);
    int total = 0;
    for (const size_t i : group) total += want[i];
    if (target >= total) return want;
    const bool use_joint = joint != nullptr && joint->size() == rows.size();
    const auto tail_prob = [&](size_t i) -> double {
        const int k = want[i] - 2;
        if (k >= 0 && k < (int) (*joint)[i].size()) return (*joint)[i][(size_t) k];
        return (is_grammar && is_grammar(i)) ? 0.99 : 0.0;
    };
    for (int over = total - target; over > 0; --over) {
        size_t best = SIZE_MAX;
        for (const size_t i : group) {
            if (want[i] <= 1 || (is_reading && is_reading(i))) continue;
            if (use_joint) {
                if (best == SIZE_MAX) {
                    best = i;
                } else {
                    const double pi = tail_prob(i), pb = tail_prob(best);
                    if (pi < pb || (pi == pb && want[i] >= want[best])) best = i;
                }
            } else if (best == SIZE_MAX || want[i] >= want[best]) {
                best = i;
            }
        }
        if (best == SIZE_MAX) break;
        --want[best];
    }
    return want;
}

/// How many draft rows a batch round takes (for full_draft_windows or measured MoE models), from a calibrated cost of a
/// window of R rows: t(R) = a + b R + c U(R), U(R) = E (1 - (1 - k / E)^R) the experts R rows of different sequences
/// route to (E experts, k a row). Past a few slots U saturates, so a draft row costs little more than its dense share
/// and the round keeps drafting. a, b, c are fitted by exact 3x3 active-set NNLS (non-negative, relative error) over
/// the windows measured, older ones fading, with outlier spike rejection, steady-width rank-1 collapse protection,
/// bucket-aware cost pricing, and separate drafter and non-verify fixed round overhead tracking. Until the fit holds,
/// structured probes every third round explore across widths so calibration finishes quickly.
/// Adapted from NInfer (Apache-2.0), src/models/common/speculative/cost_model.cpp and controller.cpp.
class DraftCost {
public:
    void set_allow_skip_draft(bool on) {
        allow_skip_draft_ = on;
        if (!on) {
            zero_streak_ = 0;
            skip_left_ = 0;
            skip_pause_ = kSkipPauseMin;
            skip_next_draft_ = false;
        }
    }
    bool skip_next_draft() const { return skip_next_draft_; }
    void clear_probe() { last_was_probe_ = false; }
    void set_experts(int n_expert, int k) {
        if (n_expert <= 0 || k <= 0) {
            e_ = 0;
            k_ = 0;
        } else {
            e_ = n_expert;
            k_ = std::min(k, n_expert);
        }
    }
    double uniq(int rows) const {
        if (rows <= 0 || e_ <= 0 || k_ <= 0) return 0.0;
        if (k_ >= e_) return (double) e_;
        return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, (double) rows));
    }
    double var_r() const {
        if (w_ <= 1e-9) return 0.0;
        const double mean = sr_ / w_;
        return std::max(0.0, sr2_ / w_ - mean * mean);
    }
    double draft_ms() const { return draft_ms_; }
    double fixed_ms() const { return fixed_ms_; }
    int64_t probes() const { return n_probes_; }
    int64_t skips() const { return n_skips_; }
    /// A window of `rows` rows took `ms`.
    void observe(int rows, double ms) {
        if (rows < 1 || !(ms >= 1e-6) || !std::isfinite(ms)) return;
        // relative rows (features / ms against 1): every window weighs the same whatever its cost
        const double f[3] = {1.0 / ms, (double) rows / ms, uniq(rows) / ms};
        if (!std::isfinite(f[0] * f[0]) || !std::isfinite(f[1] * f[1]) || !std::isfinite(f[2] * f[2])) return;
        // Skip isolated spikes (e.g. cold capture) while adapting to sustained regime shifts (kOutlierStreak windows).
        const double ref = std::max(ema_ms_, ok_ ? predict(rows) : 0.0);
        if (n_ >= kOutlierWarmup && ref > 0.0 && ms > kOutlierRatio * ref) {
            last_was_probe_ = false;
            if (++outlier_streak_ < kOutlierStreak) return;
            outlier_streak_ = 0;
            ema_ms_ = ms;
            // Soften stale fast-regime statistics (which carry (1/ms)^2 leverage) so the fit adapts promptly while
            // preserving the calibrated slope shape in p_good_.
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) m_[i][j] *= 0.1;
                v_[i] *= 0.1;
            }
            w_ *= 0.1;
            sr_ *= 0.1;
            sr2_ *= 0.1;
        } else {
            outlier_streak_ = 0;
            ema_ms_ = n_ == 0 ? ms : ema_ms_ + 0.15 * (ms - ema_ms_);
        }
        const bool is_probe = last_was_probe_;
        last_was_probe_ = false;
        const double pw = is_probe ? kProbeWeight : 1.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) m_[i][j] = kKeep * m_[i][j] + pw * f[i] * f[j];
            v_[i] = kKeep * v_[i] + pw * f[i];
        }
        w_ = kKeep * w_ + pw;
        sr_ = kKeep * sr_ + pw * (double) rows;
        sr2_ = kKeep * sr2_ + pw * (double) rows * (double) rows;
        if (n_ == 0) {
            min_r_ = max_r_ = rows;
        } else {
            min_r_ = std::min(min_r_, rows);
            max_r_ = std::max(max_r_, rows);
        }
        ++n_;
        fit();
    }
    /// Observe pure drafter time (`draft_ms` = draft launch + draft_end wait, only when `drafted` is true)
    /// and non-verify, non-draft fixed round overhead (`fixed_ms`, ignored when negative). Both reject isolated spikes.
    void observe_overhead(double draft_ms, double fixed_ms, bool drafted) {
        if (drafted && draft_ms > 0.0 && std::isfinite(draft_ms))
            update_overhead_ema(draft_ms_, nd_, draft_outlier_streak_, draft_ms);
        if (fixed_ms >= 0.0 && std::isfinite(fixed_ms))
            update_overhead_ema(fixed_ms_, nf_, fixed_outlier_streak_, fixed_ms);
    }
    bool ready() const { return ok_; }
    double predict(int rows) const { return std::max(1e-3, p_[0] + p_[1] * rows + p_[2] * uniq(rows)); }
    /// Every slot's rows (one at least, `most` at most) from each slot's chances that its drafts 1.. are all accepted
    /// (joint[i][j], falling in j): the drafts taken in order of their chance while the expected tokens a ms grow.
    /// When `cost_rows` is provided, each candidate total width `n + m` is billed at `cost_rows(n + m)` so free padded
    /// bucket rows are filled with positive-EV drafts instead of wasted.
    std::vector<int> shares(const std::vector<std::vector<double>>& joint, int most, int cap,
                            const std::function<int(int)>& cost_rows = {}) {
        const int n = (int) joint.size();
        std::vector<int> out((size_t) n, 1);
        ++rounds_;
        last_was_probe_ = false;
        skip_next_draft_ = false;
        if (n == 0) return out;
        if (n != last_n_) {
            zero_streak_ = 0;
            skip_left_ = 0;
            skip_pause_ = kSkipPauseMin;
        }
        last_n_ = n;
        std::vector<std::pair<double, int>> marg;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < (int) joint[(size_t) i].size() && j + 1 < most; ++j) {
                const double v = joint[(size_t) i][(size_t) j];
                if (std::isfinite(v) && v > 0.0) marg.push_back({v, i});
            }
        std::stable_sort(marg.begin(), marg.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
        const int room = std::max(0, std::min((int) marg.size(), cap - n));
        if (room > 0) last_room_ = room;
        if (skip_left_ > 0) {
            --skip_left_;
            if (skip_left_ > 0) {
                skip_next_draft_ = true;
                ++n_skips_;
            }
            return out;
        }
        int take = room;
        if (!ok_) {
            // Fast structured cold-start exploration: probe every 3rd round across {room/3, 2*room/3, 0}.
            if (rounds_ % 3 == 0 && room > 0) {
                const int phase = (int) (cal_probe_++ % 3);
                take = phase == 0 ? (room / 3) : phase == 1 ? (2 * room / 3) : 0;
            }
        } else if (room == 0) {
            take = 0;
        } else {
            const auto billed = [&](int r) { return cost_rows ? std::max(r, cost_rows(r)) : r; };
            const double rate0_draft = (double) n / (predict(billed(n)) + fixed_ms_ + draft_ms_);
            const double rate0_plain = (double) n / (predict(billed(n)) + fixed_ms_);
            double tok = n, best_spec = 0.0, best_plain = 0.0;
            int best_spec_m = 0, best_plain_m = 0;
            for (int m = 1; m <= room; ++m) {
                tok += marg[(size_t) m - 1].first;
                const double t_plain = predict(billed(n + m)) + fixed_ms_;
                const double v_spec = tok / (t_plain + draft_ms_);
                if (v_spec > best_spec) {
                    best_spec = v_spec;
                    best_spec_m = m;
                }
                const double v_plain = tok / t_plain;
                if (v_plain > best_plain) {
                    best_plain = v_plain;
                    best_plain_m = m;
                }
            }
            const bool can_skip = allow_skip_draft_ && nd_ >= kOutlierWarmup;
            if (can_skip && rate0_plain >= best_spec) {
                if (++zero_streak_ >= 2) {
                    zero_streak_ = 0;
                    skip_next_draft_ = true;
                    skip_left_ = skip_pause_;
                    skip_pause_ = std::min(skip_pause_ * 2, kSkipPauseMax);
                    ++n_skips_;
                    // Drafts for this round are already generated and draft_batch will not run: price against plain cost.
                    take = best_plain > rate0_plain ? best_plain_m : 0;
                } else {
                    // Single-round fluke guard: still use already-paid drafts on this round while confirming next round.
                    take = best_spec > rate0_draft ? best_spec_m : 0;
                }
            } else {
                zero_streak_ = 0;
                skip_pause_ = kSkipPauseMin;
                const int best_m = best_spec > rate0_draft ? best_spec_m : 0;
                take = best_m;
                // Keep the fitted slope freshly anchored when steady widths shrink var(R) below min_var_r().
                if (var_r() < min_var_r() && (rounds_ - last_probe_round_) >= kReprobeEvery) {
                    const int min_step = (n + best_m > 32 && room >= 8) ? 8 : 2;
                    const int step = std::min(room, std::max(min_step, (room + 1) / 2));
                    const int down_take = best_m >= step ? best_m - step : 0;
                    const int up_take = std::min(room, best_m + step);
                    const int b_best = billed(n + best_m);
                    int probe_take = best_m;
                    if (best_m >= step && billed(n + down_take) != b_best) {
                        probe_take = down_take;
                    } else if (up_take != best_m && billed(n + up_take) != b_best) {
                        probe_take = up_take;
                    } else if (down_take != best_m && billed(n + down_take) != b_best) {
                        probe_take = down_take;
                    }
                    if (probe_take != best_m) {
                        take = probe_take;
                        last_was_probe_ = true;
                        last_probe_round_ = rounds_;
                        ++n_probes_;
                    }
                }
            }
        }
        for (int m = 0; m < take; ++m) ++out[(size_t) marg[(size_t) m].second];
        return out;
    }
    std::string describe() const {
        char b[256];
        std::snprintf(b, sizeof b,
                      "t(R) = %.3f + %.4f R + %.4f U(R) ms, drafter %.3f ms, fixed %.3f ms, varR %.1f (%s, %lld windows, %lld probes, %lld skips)",
                      p_[0], p_[1], p_[2], draft_ms_, fixed_ms_, var_r(), ok_ ? "fitted" : "calibrating",
                      (long long) n_, (long long) n_probes_, (long long) n_skips_);
        return b;
    }
private:
    static constexpr double kKeep = 0.985;   // per-window decay (~46-window half-life to follow state shifts)
    static constexpr int64_t kMinWindowsFast = 12;
    static constexpr int64_t kMinWindows = 24;
    static constexpr int64_t kOutlierWarmup = 6;
    static constexpr int kOutlierStreak = 3;
    static constexpr double kOutlierRatio = 2.5;
    static constexpr double kMinVarR = 4.0;
    static constexpr double kRidge = 1e-5;
    static constexpr double kProbeWeight = 4.0;
    static constexpr int64_t kReprobeEvery = 48;
    static constexpr int kSkipPauseMin = 6;
    static constexpr int kSkipPauseMax = 24;
    static void update_overhead_ema(double& ema, int64_t& cnt, int& streak, double obs) {
        const double ref = std::max(ema, 0.2);
        if (cnt > 0 && obs > kOutlierRatio * ref) {
            if (++streak >= kOutlierStreak) {
                streak = 0;
                ema = obs;
                ++cnt;
            }
            return;
        }
        streak = 0;
        if (cnt == 0) {
            ema = obs;
        } else if (cnt < kOutlierWarmup) {
            // Snap downward during warmup so a cold graph-capture spike never latches the EMA high.
            ema = obs < ema ? obs : ema + 0.1 * (obs - ema);
        } else if (obs < 0.5 * ema) {
            // Fast downward recovery after a sharp drop (e.g. concurrency drop or residual warmup spike).
            ema = ema + 0.5 * (obs - ema);
        } else {
            ema = ema + 0.1 * (obs - ema);
        }
        ++cnt;
    }
    double min_var_r() const {
        if (last_room_ <= 0) return kMinVarR;
        // Scale the variance floor with available width spread so periodic probes always unlock full refit at low C.
        return std::min(kMinVarR, std::max(0.2, 0.01 * (double) last_room_ * (double) last_room_));
    }
    // Exact 3x3 active-set NNLS over all 7 non-empty subsets of {0, 1, 2} for SPD matrix A = g + diag(ridge):
    // avoids slow coordinate-descent convergence when R and U(R) are strongly correlated.
    static void solve_nnls3(const double g[3][3], const double r[3], const double norm[3], double ridge, double x[3]) {
        double A[3][3];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) A[i][j] = g[i][j] + (i == j ? ridge : 0.0);
        double best_obj = 0.0;
        x[0] = x[1] = x[2] = 0.0;
        for (int mask = 1; mask < 8; ++mask) {
            int idx[3], d = 0;
            bool valid = true;
            for (int i = 0; i < 3; ++i) {
                if ((mask & (1 << i)) == 0) continue;
                if (norm[i] <= 0.0) { valid = false; break; }
                idx[d++] = i;
            }
            if (!valid) continue;
            double y[3] = {0.0, 0.0, 0.0};
            if (d == 1) {
                const int i0 = idx[0];
                if (A[i0][i0] <= 1e-18) continue;
                y[0] = r[i0] / A[i0][i0];
            } else if (d == 2) {
                const int i0 = idx[0], i1 = idx[1];
                const double det = A[i0][i0] * A[i1][i1] - A[i0][i1] * A[i0][i1];
                if (det <= 1e-18) continue;
                y[0] = (A[i1][i1] * r[i0] - A[i0][i1] * r[i1]) / det;
                y[1] = (A[i0][i0] * r[i1] - A[i0][i1] * r[i0]) / det;
            } else {
                if (A[0][0] <= 1e-18) continue;
                const double l00 = std::sqrt(A[0][0]);
                const double l10 = A[1][0] / l00;
                const double d11 = A[1][1] - l10 * l10;
                if (d11 <= 1e-18) continue;
                const double l11 = std::sqrt(d11);
                const double l20 = A[2][0] / l00;
                const double l21 = (A[2][1] - l20 * l10) / l11;
                const double d22 = A[2][2] - l20 * l20 - l21 * l21;
                if (d22 <= 1e-18) continue;
                const double l22 = std::sqrt(d22);
                const double z0 = r[0] / l00;
                const double z1 = (r[1] - l10 * z0) / l11;
                const double z2 = (r[2] - l20 * z0 - l21 * z1) / l22;
                y[2] = z2 / l22;
                y[1] = (z1 - l21 * y[2]) / l11;
                y[0] = (z0 - l10 * y[1] - l20 * y[2]) / l00;
            }
            bool ok = true;
            for (int t = 0; t < d; ++t) ok = ok && std::isfinite(y[t]) && y[t] >= 0.0;
            if (!ok) continue;
            double cand[3] = {0.0, 0.0, 0.0};
            for (int t = 0; t < d; ++t) cand[idx[t]] = y[t];
            double obj = 0.0;
            for (int i = 0; i < 3; ++i) {
                obj -= r[i] * cand[i];
                for (int j = 0; j < 3; ++j) obj += 0.5 * cand[i] * A[i][j] * cand[j];
            }
            if (obj < best_obj) {
                best_obj = obj;
                for (int i = 0; i < 3; ++i) x[i] = cand[i];
            }
        }
    }
    // Non-negative least squares by exact 3x3 active-set Cholesky on columns scaled to unit RMS
    void fit() {
        if (w_ <= 0.0) return;
        if (!ok_) {
            const int need_spread = std::max(4, last_n_ > 0 && last_room_ > 0 ? std::min(last_n_, last_room_) : 4);
            const bool early_ok = n_ >= kMinWindowsFast && (max_r_ - min_r_) >= need_spread;
            if (!early_ok && n_ < kMinWindows) return;
        }
        // Prevent rank-1 collapse onto p[0] during steady-width runs: preserve the last well-conditioned slope shape
        // and update its overall scale (exact 1-DOF relative-error fit) until width variance recovers.
        const double min_var = min_var_r();
        if (ok_ && has_good_ && var_r() < min_var) {
            double num = 0.0, den = 0.0;
            for (int i = 0; i < 3; ++i) {
                num += v_[i] * p_good_[i];
                for (int j = 0; j < 3; ++j) den += p_good_[i] * m_[i][j] * p_good_[j];
            }
            if (num > 0.0 && den > 0.0 && std::isfinite(num / den)) {
                const double s = num / den;
                for (int i = 0; i < 3; ++i) p_[i] = s * p_good_[i];
            }
            return;
        }
        double norm[3], g[3][3], r[3], x[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < 3; ++i) norm[i] = std::sqrt(m_[i][i] / w_);
        for (int i = 0; i < 3; ++i) {
            r[i] = norm[i] > 0.0 ? v_[i] / norm[i] : 0.0;
            for (int j = 0; j < 3; ++j) g[i][j] = norm[i] > 0.0 && norm[j] > 0.0 ? m_[i][j] / (norm[i] * norm[j]) : 0.0;
        }
        solve_nnls3(g, r, norm, kRidge * w_, x);
        double p[3];
        for (int i = 0; i < 3; ++i) p[i] = norm[i] > 0.0 ? x[i] / norm[i] : 0.0;
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) || !(p[0] + p[1] + p[2] * uniq(1) > 0.0)) return;
        for (int i = 0; i < 3; ++i) p_[i] = p[i];
        if (var_r() >= min_var) {
            for (int i = 0; i < 3; ++i) p_good_[i] = p[i];
            has_good_ = true;
        }
        ok_ = true;
    }
    int e_ = 0, k_ = 0;
    double m_[3][3] = {}, v_[3] = {}, p_[3] = {}, p_good_[3] = {}, w_ = 0.0;
    double sr_ = 0.0, sr2_ = 0.0;
    double draft_ms_ = 0.0, fixed_ms_ = 0.0, ema_ms_ = 0.0;
    int64_t n_ = 0, nd_ = 0, nf_ = 0, rounds_ = 0, cal_probe_ = 0;
    int64_t last_probe_round_ = 0, n_probes_ = 0, n_skips_ = 0;
    int min_r_ = 0, max_r_ = 0, last_n_ = 0, last_room_ = 0;
    int outlier_streak_ = 0, draft_outlier_streak_ = 0, fixed_outlier_streak_ = 0;
    int zero_streak_ = 0, skip_left_ = 0, skip_pause_ = kSkipPauseMin;
    bool ok_ = false, has_good_ = false, allow_skip_draft_ = false;
    bool last_was_probe_ = false, skip_next_draft_ = false;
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
