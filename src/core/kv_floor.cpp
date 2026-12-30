// src/core/kv_floor.cpp - the KV a start holds as a floor: the flag's value, the plan and its refusals (kv_floor.hpp).
#include "basalt/core/kv_floor.hpp"

namespace basalt::core {

bool parse_kv_floor(const std::string& v, int64_t& floor, std::string& err) {
    if (v == "on") return floor = 0, true;
    if (v == "full") return floor = kKvFloorFull, true;
    uint64_t mult = 1;
    std::string digits = v;
    if (!digits.empty() && (digits.back() == 'k' || digits.back() == 'K' || digits.back() == 'M')) {
        mult = digits.back() == 'M' ? 1000000 : 1000;
        digits.pop_back();
    }
    bool ok = !digits.empty() && digits.size() <= 12;
    for (const char c : digits) ok = ok && c >= '0' && c <= '9';
    if (ok) {
        const uint64_t n = std::stoull(digits) * mult;
        if (n > 0 && n < (1ull << 50)) return floor = (int64_t) n, true;
    }
    err = "on, full or a count of tokens (300000, 300k, 1M: k is x1000, M is x1000000)";
    return false;
}

std::string kv_floor_text(int64_t floor) {
    return floor == 0 ? "on" : floor == kKvFloorFull ? "full" : std::to_string((long long) floor) + " tokens";
}

uint64_t KvFloorPlan::bytes(int64_t floor) const {
    const uint64_t b = kv_floor_size(floor, slots, context, conv);
    if (!first || b == 0) return b;
    const int64_t p = floor == kKvFloorFull || floor >= context ? context : floor;   // the first conversation's positions
    return b - conv(p) + first(p);
}

int64_t KvFloorPlan::fit(uint64_t room) const {
    int64_t lo = 0, hi = (int64_t) slots * context;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (bytes(mid) <= room) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

uint64_t kv_floor_room(uint64_t budget, uint64_t free, uint64_t after) {
    return std::min(budget, free > after ? free - after : 0);
}

std::string kv_floor_asked(int64_t floor, int slots, int64_t context) {
    return floor == kKvFloorFull ? "full (" + std::to_string(slots) + "x" + std::to_string((long long) context) + ")"
                                 : std::to_string((long long) floor);
}

std::string kv_floor_refusal(int64_t floor, const std::vector<KvFloorCard>& cards) {
    if (floor == 0) return "";
    const KvFloorCard* short_card = nullptr;
    int64_t fits = -1;
    for (const KvFloorCard& c : cards) {
        if (!short_card && c.plan.bytes(floor) > c.room) short_card = &c;
        const int64_t f = c.plan.fit(c.room);
        fits = fits < 0 ? f : std::min(fits, f);
    }
    if (!short_card) return "";
    const KvFloorCard& c = *short_card;
    const auto mib = [](uint64_t b) { return std::to_string((unsigned long long) (b >> 20)) + " MiB"; };
    return refuse_settings(card_prefix(c.label) + "--kv-pool " + kv_floor_asked(floor, c.plan.slots, c.plan.context) + " needs " + mib(c.plan.bytes(floor)) + " of KV, " +
                           mib(c.room) + " available; " +
                           (fits > 0 ? "limit is --kv-pool " + std::to_string((long long) fits) : "no floor fits, use --kv-pool on"));
}

std::string kv_pool_context_refusal(const std::string& label, const KvFloorPlan& plan, uint64_t budget) {
    const uint64_t one = plan.bytes(plan.context);
    if (budget >= one) return "";
    return refuse_settings(card_prefix(label) + "--max-context " + std::to_string((long long) plan.context) + " needs " +
                           std::to_string((unsigned long long) (one >> 20)) + " MiB of KV, " +
                           std::to_string((unsigned long long) (budget >> 20)) + " MiB available; lower --max-context or --max-running");
}

}  // namespace basalt::core
