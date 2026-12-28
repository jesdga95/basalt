// src/program/serve/batch_plan.cpp - which slots decode together and how many drafts each gets (batch_plan.hpp).
#include "batch_plan.hpp"

namespace basalt::program::serve {

int drafts_ahead(int T, int most, bool cost_planned) {
    if (most <= 1) return 0;
    if (cost_planned) return std::clamp(T, 1, most - 1);
    return std::clamp(std::max(T, 2), 1, most - 1);
}

std::vector<int> batch_shares(const std::vector<std::vector<double>>& joint, int cap) {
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

std::vector<int> batch_confident_shares(const std::vector<std::vector<double>>& joint, int slots, int cap,
                                        int active_slots) {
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

std::vector<int> batch_fair_shares(const std::vector<int>& want, int cap) {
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

int full_window_rows(int cap, int slots) {
    const int n = std::max(1, slots), even = std::max(1, cap / n);
    return even >= 2 && cap % n != 0 ? even + 1 : even;
}

void part_adapted_groups(std::vector<std::vector<size_t>>& groups, const std::vector<bool>& adapted) {
    for (size_t k = 0; k < groups.size(); ++k) {
        std::vector<size_t> base, rest;
        for (const size_t i : groups[k]) (adapted[i] ? rest : base).push_back(i);
        if (base.empty() || rest.empty()) continue;
        groups[k] = std::move(base);
        groups.insert(groups.begin() + (std::ptrdiff_t) ++k, std::move(rest));
    }
}

int pipeline_job_cap(int batch_rows, int job_slots, int total_slots, bool full_draft) {
    if (full_draft) return batch_rows;
    return std::max(job_slots, (batch_rows * job_slots + total_slots - 1) / total_slots);
}

int pipeline_share_slots(int job_slots, int total_slots, bool full_draft) {
    return full_draft ? job_slots : total_slots;
}

PipelineJobBudget pipeline_continuation_budget(int batch_cap, int round_cap, int job_slots, int total_slots, bool full_draft) {
    const int micro_cap = std::min(batch_cap, pipeline_job_cap(round_cap, job_slots, total_slots, full_draft));
    const int share = round_cap >= 2 * batch_cap ? job_slots : pipeline_share_slots(job_slots, total_slots, full_draft);
    return {micro_cap, share};
}

std::vector<int> full_draft_window_shares(const std::vector<int>& rows, int cap) {
    return batch_fair_shares(rows, std::max((int) rows.size(), cap));
}

std::vector<std::vector<size_t>> batch_groups(const std::vector<int>& rows, int cap,
                                              size_t max_segs) {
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

GroupPolicy::GroupPolicy() {
    for (int k = 0; k < kClasses; ++k) due_[k] = wait_[k] = kRefreshEvery;
}

int GroupPolicy::klass(int rows) {
    static constexpr int up[kClasses - 1] = {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256};
    int k = 0;
    while (k < kClasses - 1 && rows > up[k]) ++k;
    return k;
}

std::vector<std::vector<size_t>> GroupPolicy::groups(const std::vector<int>& rows, int cap, size_t max_segs) {
    auto one = batch_groups(rows, cap, max_segs);
    ++round_;
    last_arms_ = 0;
    if (rows.size() < 2 || one.size() > 1) return one;   // a window of more rows than one group takes already splits
    int total = 0;
    for (const int r : rows) total += r;
    const int key = klass(total), kmax = (int) std::min<size_t>(rows.size(), kArms);
    int k = 1;
    // With one row per slot, rounding the per-group cap can alias two
    // probes. Four rows requested as three groups pack as 2+2, so
    // observe_round can never give the three-group arm a sample.
    const bool single_rows = std::all_of(rows.begin(), rows.end(), [](int n) { return n == 1; });
    const auto reachable = [&](int a) {
        if (a < 1 || a > kmax) return false;
        if (!single_rows) return true;
        const int per_group = (total + a - 1) / a;
        return (total + per_group - 1) / per_group == a;
    };
    const int64_t r = ++rounds_[key];
    last_retry_ = false;
    if (probe_left_ > 0 && probe_key_ == key && reachable(probe_k_)) {   // a probe of a number whose mean was old: it holds for a few rounds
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
                if (reachable(a) && n_[key][a] >= 2 && value_[key][a] > best) { best = value_[key][a]; k = a; }
            int unmeasured = 0;
            for (int a = 2; a <= kmax && unmeasured == 0; ++a)
                if (reachable(a) && n_[key][a] < 2) unmeasured = a;
            if (unmeasured != 0 && round_ % 8 == 0) {
                k = unmeasured;
            } else if (r >= due_[key]) {   // the next number: its mean follows the state too
                last_best_ = k;
                // every other number in turn (the retry after the best's is not always the same one: a number the retries
                // skipped keeps a mean from a past state, a transient one included, and is never measured again)
                int a = probe_[key];
                do { a = a % kmax + 1; } while (a == k || !reachable(a));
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

void GroupPolicy::observe_round(int rows, double ms) {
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

std::string GroupPolicy::describe() {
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

RoundArms::RoundArms() {
    for (int k = 0; k < GroupPolicy::kClasses; ++k) due_[k] = wait_[k] = kRefreshRuns;
}

bool RoundArms::first(int slots) {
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

void RoundArms::observe(int tokens, double ms) {
    if (key_ < 0 || run_ == 0 || tokens < 1 || ms <= 0.0) return;
    const double v = (double) tokens / ms;
    double& val = value_[key_][arm_];
    int& n = n_[key_][arm_];
    val = n == 0 ? v : val + kRate * (v - val);
    if (n < 1 << 20) ++n;
}

std::string RoundArms::describe() const {
    std::string out;
    char b[64];
    for (int k = 0; k < GroupPolicy::kClasses; ++k) {
        if (n_[k][0] + n_[k][1] == 0) continue;
        std::snprintf(b, sizeof b, " [%d: %.3f %.3f]", k, value_[k][0], value_[k][1]);
        out += b;
    }
    return out;
}

void RoundArms::finish_retry() {
    if (!retry_) return;
    if (key_ >= 0) {   // the retried arm's run ended: clearly behind, the next retry waits longer
        const double best = value_[key_][1 - arm_];
        wait_[key_] = best > 0.0 && value_[key_][arm_] < best * (1.0 - kClear) ? std::min<int64_t>(2 * wait_[key_], kRefreshRuns * kBackoffMax)
                                                                               : kRefreshRuns;
        due_[key_] = runs_[key_] + wait_[key_];
    }
    retry_ = false;
}

int RoundArms::pick(int key) {
    if (n_[key][0] < kMinSamples) return 0;
    if (n_[key][1] < kMinSamples) return 1;
    const int best = value_[key][1] > value_[key][0] ? 1 : 0;
    if (runs_[key] < due_[key]) return best;
    retry_ = true;
    return 1 - best;
}

void DraftCost::set_experts(int n_expert, int k) {
    e_ = (n_expert > 0 && k > 0) ? n_expert : 0;
    k_ = (n_expert > 0 && k > 0) ? std::min(k, n_expert) : 0;
}

double DraftCost::uniq(int rows) const {
    if (rows <= 0 || e_ <= 0 || k_ <= 0) return 0.0;
    if (k_ >= e_) return (double) e_;
    return (double) e_ * (1.0 - std::pow(1.0 - (double) k_ / (double) e_, (double) rows));
}

void DraftCost::observe(int rows, double ms) {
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

void DraftCost::observe_draft(double ms) {
    if (ms <= 0.0) return;
    draft_ms_ = nd_ == 0 ? ms : draft_ms_ + 0.1 * (ms - draft_ms_);
    ++nd_;
}

std::vector<int> DraftCost::shares(const std::vector<std::vector<double>>& joint, int most, int cap,
                                   const std::function<int(int)>& trim_rows, bool causal) {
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
            if (!exec_ok(n + m)) {
                if (causal) break;
                continue;
            }
            const double v = tok / (predict(n + m) + draft_ms_);
            if (v > best) {
                best = v;
                take = m;
            } else if (causal) {
                break;
            }
        }
    }
    for (int m = 0; m < take; ++m) ++out[(size_t) marg[(size_t) m].second];
    return out;
}

std::string DraftCost::describe() const {
    char b[160];
    std::snprintf(b, sizeof b, "t(R) = %.3f + %.4f R + %.4f U(R) ms, drafter %.3f ms (%s, %lld windows)", p_[0], p_[1], p_[2],
                  draft_ms_, ok_ ? "fitted" : "calibrating", (long long) n_);
    return b;
}

void DraftCost::fit() {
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

std::vector<std::vector<size_t>> split_pipeline_groups(const std::vector<int>& rows, int cap,
                                                       size_t max_segs) {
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
