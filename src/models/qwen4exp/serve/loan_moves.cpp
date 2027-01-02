// basalt/program/serve/loan_moves.cpp - see loan_moves.hpp.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "loan_moves.hpp"

#include <algorithm>

namespace basalt::models::qwen4exp::serve {

LoanSplit split_loan(const std::vector<LentEntry>& lent, int64_t first) {
    LoanSplit s;
    for (const LentEntry& x : lent) (x.second >= first ? s.again : s.back).push_back(x);
    return s;
}

size_t loan_return_batch_end(size_t first, size_t count) {
    return first + std::min(kLoanReturnBatch, count - first);
}

void order_loan_return(std::vector<LentEntry>& entries, const std::vector<uint32_t>& hist,
                       const std::vector<int32_t>& profile) {
    std::sort(entries.begin(), entries.end(), [&](const LentEntry& a, const LentEntry& b) {
        const size_t ai = (size_t) a.first, bi = (size_t) b.first;
        const uint32_t au = ai < hist.size() ? hist[ai] : 0, bu = bi < hist.size() ? hist[bi] : 0;
        if (au != bu) return au > bu;
        const int32_t ar = ai < profile.size() ? profile[ai] : INT32_MAX;
        const int32_t br = bi < profile.size() ? profile[bi] : INT32_MAX;
        return ar != br ? ar < br : a.first < b.first;
    });
}

std::optional<std::string> latched_loan_return_error(bool wait, bool multi_slot, const std::string& failed) {
    if (wait && multi_slot && !failed.empty()) return "expert loan return failed: " + failed;
    return std::nullopt;
}

void LoanReturnState::begin(std::vector<LentEntry> lent, size_t n_experts) {
    entries = std::move(lent);
    protected_experts.assign(n_experts, 0);
    for (const LentEntry& entry : entries) protected_experts[(size_t) entry.first] = 1;
    claimed_ = landed = published = 0;
}

void LoanReturnState::clear() {
    entries.clear();
    protected_experts.clear();
    before_.clear();
    claimed_ = landed = published = 0;
}

std::vector<LentEntry> LoanReturnState::finish_partial(size_t landed_count, std::vector<int32_t>& residency,
                                                       int64_t live_slots) {
    const size_t end = std::min(entries.size(), std::max(landed_count, published));
    publish_loan_return(entries, published, end, residency);
    std::vector<LentEntry> keep;
    for (size_t i = end; i < entries.size(); ++i)
        if (entries[i].second >= 0 && entries[i].second < live_slots) keep.push_back(entries[i]);
    clear();
    return keep;
}

void LoanReturnState::end_window(const std::vector<float>& usage) {
    // Usage decays between rounds. Its increase within this window identifies the experts
    // just routed, independent of previous requests and the prompt's usage seed.
    if (usage.size() != protected_experts.size() || before_.size() != usage.size()) return;
    std::lock_guard lock(order_mu_);
    if (entries.size() - claimed_ <= kLoanReturnBatch) return;
    // Within each group keep the order learned from earlier windows of this loan.
    std::stable_partition(entries.begin() + claimed_, entries.end(), [&](const LentEntry& entry) {
        const size_t expert = (size_t) entry.first;
        return usage[expert] > before_[expert];
    });
}

void publish_loan_return(const std::vector<LentEntry>& entries, size_t published, size_t landed,
                         std::vector<int32_t>& residency) {
    for (size_t i = published; i < landed; ++i) {
        const auto& [expert, slot] = entries[i];
        residency[(size_t) expert] = slot;
    }
}

size_t loan_return_landed_entries(size_t recorded_batches, size_t entry_count) {
    const size_t full = entry_count / kLoanReturnBatch;
    const size_t needed = full + (entry_count % kLoanReturnBatch != 0 ? 1 : 0);
    if (recorded_batches >= needed) return entry_count;
    return std::min(entry_count, recorded_batches * kLoanReturnBatch);
}

void retain_lent_slots_below(std::vector<LentEntry>& lent, int64_t& lent_chunk, int64_t live_slots) {
    lent.erase(std::remove_if(lent.begin(), lent.end(),
                              [&](const LentEntry& e) { return e.second < 0 || e.second >= live_slots; }),
               lent.end());
    if (lent.empty()) lent_chunk = 0;
}

int64_t plan_routed_trades(const float* use, const int32_t* slot, const uint8_t* in_ram, const uint8_t* lent_out,
                           int32_t n, int64_t first, std::vector<RoutedTrade>& out) {
    int64_t routed = 0;
    std::vector<int32_t> hot, cold;
    for (int32_t ex = 0; ex < n; ++ex) {
        if (slot[ex] >= first) {
            if (use[ex] <= 0.0f) continue;
            ++routed;
            if (lent_out == nullptr || lent_out[ex] == 0 || in_ram[ex] != 0) hot.push_back(ex);
        } else if (slot[ex] >= 0 && in_ram[ex] != 0) {
            cold.push_back(ex);
        }
    }
    if (hot.empty() || cold.empty()) return routed;
    std::sort(hot.begin(), hot.end(), [&](int32_t a, int32_t b) { return use[a] > use[b]; });
    std::sort(cold.begin(), cold.end(), [&](int32_t a, int32_t b) {
        return use[a] != use[b] ? use[a] < use[b] : slot[a] > slot[b];   // then the profile's coldest
    });
    for (size_t k = 0; k < hot.size() && k < cold.size() && use[hot[k]] > use[cold[k]]; ++k)
        out.push_back({hot[k], cold[k], slot[hot[k]], slot[cold[k]], lent_out != nullptr && lent_out[hot[k]] != 0});
    return routed;
}

bool own_buffers_fit(uint64_t free_bytes, uint64_t reserve_bytes, uint64_t need_bytes) {
    return need_bytes > 0 && free_bytes > reserve_bytes && need_bytes <= free_bytes - reserve_bytes;
}

}  // namespace basalt::models::qwen4exp::serve
