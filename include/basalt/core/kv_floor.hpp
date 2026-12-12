// include/basalt/core/kv_floor.hpp - the --kv-pool value: elastic (on), a floor of N tokens held from start, or the whole
// pool held (full). One parse and one wording for the engine's flag and the server's config entry.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

constexpr int64_t kKvFloorFull = -1;   ///< the floor is everything the pool could need: --max-running x --max-context

/// A --kv-pool value: "on" -> 0 (elastic, no floor), "full" and "off" -> kKvFloorFull, a token count (a plain integer or
/// one with a k or M suffix, x1000 and x1000000) -> that count. `off` is the old spelling of full: `was_off` says so.
/// False with `err` for anything else.
inline bool parse_kv_floor(const std::string& v, int64_t& floor, bool& was_off, std::string& err) {
    was_off = false;
    if (v == "on") return floor = 0, true;
    if (v == "full") return floor = kKvFloorFull, true;
    if (v == "off") return floor = kKvFloorFull, was_off = true;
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
    err = "on, off, full or a count of tokens (300000, 300k, 1M: k is x1000, M is x1000000)";
    return false;
}

/// The bytes of KV a floor holds: `bytes(p)` is what one conversation of p positions maps (its fixed regions included). full:
/// every one of `slots` conversations at the whole `context`; N tokens: whole conversations of `context` and the rest in one,
/// never more than full. (A floor larger than the conversations it spreads over is not larger than full.)
template <class F>
uint64_t kv_floor_size(int64_t floor, int slots, int64_t context, F bytes) {
    if (floor == 0 || slots < 1 || context < 1) return 0;
    if (floor == kKvFloorFull || floor >= (int64_t) slots * context) return (uint64_t) slots * bytes(context);
    const int64_t whole = floor / context, rest = floor % context;
    return (uint64_t) whole * bytes(context) + (rest > 0 ? bytes(rest) : 0);
}

/// The largest floor in tokens (at most every slot at the whole context) whose bytes fit in `room`: the count a refusal names.
template <class F>
int64_t kv_floor_fit(int slots, int64_t context, uint64_t room, F bytes) {
    int64_t lo = 0, hi = (int64_t) slots * context;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (kv_floor_size(mid, slots, context, bytes) <= room) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The floor in words: "on", "full" or "300000 tokens".
inline std::string kv_floor_text(int64_t floor) {
    return floor == 0 ? "on" : floor == kKvFloorFull ? "full" : std::to_string((long long) floor) + " tokens";
}

}  // namespace basalt::core
