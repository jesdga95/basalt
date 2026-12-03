// src/models/inkling2/spill.cpp - the spill plan. Read the header first.
#include "models/inkling2/spill.hpp"

#include <algorithm>
#include <iterator>

namespace basalt::models::inkling2 {
namespace {
uint64_t round_up(uint64_t v, uint64_t g) { return g ? (v + g - 1) / g * g : v; }
}  // namespace

bool plan_spill(int n_layers, int n_expert, const std::vector<uint64_t>& stride, uint64_t gran,
                const std::vector<std::pair<int32_t, int32_t>>& rank, uint64_t need, int64_t keep, SpillPlan& out,
                std::string& err, const std::vector<int>& visits, const std::vector<uint64_t>& resident) {
    out = SpillPlan{};
    out.slot.assign((size_t) n_layers, {});
    out.n_spill.assign((size_t) n_layers, 0);
    if ((int) stride.size() != n_layers) {
        err = "spill plan: a stride per layer is needed";
        return false;
    }
    if (!visits.empty() && (int) visits.size() != n_layers) {
        err = "spill plan: a visit count per layer is needed";
        return false;
    }
    if (!resident.empty() && (int) resident.size() != n_layers) {
        err = "spill plan: a resident size per layer is needed";
        return false;
    }
    // a layer's bytes while it keeps every expert
    const auto kept_b = [&](int l) { return resident.empty() ? (uint64_t) n_expert * stride[(size_t) l] : resident[(size_t) l]; };
    for (int l = 0; l < n_layers; ++l) out.full += kept_b(l);
    out.device = out.full;
    const int64_t total = (int64_t) n_layers * n_expert;
    // nothing to free and a cap every expert meets: none leave (a spill frees nothing until it covers the staging)
    if (need == 0 && (keep < 0 || keep >= total)) return true;

    // the coldest pair first
    std::vector<std::pair<int32_t, int32_t>> order;
    if (!rank.empty()) {
        if ((int64_t) rank.size() != (int64_t) n_layers * n_expert) {
            err = "spill plan: the profile does not rank every expert";
            return false;
        }
        order.assign(rank.rbegin(), rank.rend());
    } else {
        for (int e = n_expert - 1; e >= 0; --e)
            for (int l = 0; l < n_layers; ++l) order.emplace_back(l, e);
        if (!visits.empty()) {
            std::stable_sort(order.begin(), order.end(), [&](const auto& a, const auto& b) {
                return std::max(1, visits[(size_t) a.first]) < std::max(1, visits[(size_t) b.first]);
            });
        }
    }
    std::vector<uint8_t> away((size_t) n_layers * n_expert, 0);
    // a spilled layer's device bytes: its kept slots, rounded up; the rest of its range is the shared staging
    const auto own = [&](int l) { return round_up((uint64_t) (n_expert - out.n_spill[(size_t) l]) * stride[(size_t) l], gran); };
    const auto tail = [&](int l) { return round_up((uint64_t) n_expert * stride[(size_t) l] + kSlotGuard, gran) - own(l); };
    // each pair changes only its own layer's bytes, and a layer's tail only grows as it gives experts up (its own bytes
    // shrink), so the layers' bytes are a running sum and the staging a running maximum
    uint64_t layers_b = out.full;
    bool met = false;
    for (const auto& [l, e] : order) {
        const size_t at = (size_t) l * n_expert + e;
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert || away[at]) {
            err = "spill plan: the profile ranks a pair twice or out of range";
            return false;
        }
        away[at] = 1;
        layers_b -= out.n_spill[(size_t) l] ? own(l) : kept_b(l);
        ++out.n_spill[(size_t) l];
        ++out.spilled;
        layers_b += own(l);
        out.staging = std::max(out.staging, tail(l));
        out.device = layers_b + out.staging;
        if (out.full >= out.device + need && (keep < 0 || total - out.spilled <= keep)) {
            met = true;
            break;
        }
    }
    if (!met) {
        // whole MiB, rounded up: a shortfall under one MiB is still one
        const uint64_t short_b = out.device + need - std::min(out.full, out.device + need);
        err = "spill plan: even with every expert in RAM the card is " + std::to_string((short_b + (1u << 20) - 1) >> 20) + " MiB short";
        return false;
    }
    out.ram.assign(std::make_reverse_iterator(order.begin() + out.spilled), order.rend());
    for (int l = 0; l < n_layers; ++l) {
        if (!out.n_spill[(size_t) l]) continue;
        std::vector<int32_t>& s = out.slot[(size_t) l];
        s.assign((size_t) n_expert, -1);
        int32_t next = 0;
        for (int pass = 0; pass < 2; ++pass)
            for (int e = 0; e < n_expert; ++e)
                if (away[(size_t) l * n_expert + e] == pass) s[(size_t) e] = next++;
    }
    return true;
}

std::vector<StageOp> stage_plan(int n_spill, const uint8_t* card, const uint8_t* want, bool kept) {
    std::vector<StageOp> out;
    const auto staged = [&](int j) { return !want || want[j]; };
    for (int j = 0; j < n_spill;) {
        if (!staged(j)) {
            if (j > 0 ? staged(j - 1) : kept) out.push_back({StageOp::Guard, j, 1});
            ++j;
        } else if (card[j]) {
            out.push_back({StageOp::Card, j, 1});
            ++j;
        } else {
            int n = 1;
            while (j + n < n_spill && staged(j + n) && !card[j + n]) ++n;
            out.push_back({StageOp::Ram, j, n});
            j += n;
        }
    }
    return out;
}

CopyLayout copy_layout(const std::vector<uint64_t>& strides, uint64_t gran) {
    CopyLayout c;
    c.gran = gran;
    for (uint64_t stride : strides) c.append(stride);
    return c;
}

int64_t CopyLayout::keep_for(int64_t n, uint64_t mapped, uint64_t bytes) const {
    int64_t m = n;
    while (m > 0 && (mapped - std::min(mapped, pages(m))) * gran < bytes) --m;
    return m;
}

}  // namespace basalt::models::inkling2
