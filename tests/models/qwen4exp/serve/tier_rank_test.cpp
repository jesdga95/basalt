#include "models/qwen4exp/serve/tier_rank.hpp"

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>

namespace {
using basalt::models::qwen4exp::serve::Swap;
using basalt::models::qwen4exp::serve::SwapRankInput;
using basalt::models::qwen4exp::serve::SwapRanker;
using basalt::models::qwen4exp::serve::SwapRankSnapshot;

constexpr int kLayers = 40, kExperts = 256;   // Qwen4-35B-A3B

struct Fixture {
    int layers, experts;
    std::vector<float> usage;
    std::vector<int32_t> res, profile, peer;
    std::vector<uint8_t> protected_experts;

    Fixture(int l, int e)
        : layers(l), experts(e), usage((size_t) l * e), res(usage.size(), -1), profile(usage.size()) {}

    SwapRankInput input() const { return {layers, experts, usage, res, profile, peer, protected_experts}; }
};

struct LegacyEntry { float usage; int32_t rank, layer, expert; };

// The original across and once passes. The once pass visits the table again after the cap.
void legacy_global(const SwapRankInput& input, std::vector<Swap>& swaps, size_t once_room = 0) {
    const bool once = once_room != 0;
    std::vector<LegacyEntry> cand, vict;
    std::vector<uint8_t> taken;
    if (once) {
        taken.resize(input.res.size());
        for (const Swap& s : swaps) taken[(size_t) s.lout * input.experts + s.out] = 1;
    }
    for (int64_t l = 0; l < input.layers; ++l) {
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = (size_t) (l * input.experts + e);
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            const bool on_peer = !input.peer.empty() && input.peer[i] >= 0;
            if (input.res[i] >= 0) {
                if (!once || (!taken[i] && u < 1.5f - 1.0f))
                    vict.push_back({u, input.profile[i], (int32_t) l, e});
            } else if (once ? (u >= 1.0f && u < 1.5f && !on_peer) : u >= 1.5f) {
                cand.push_back({!once && on_peer ? u - 10.0f : u, input.profile[i], (int32_t) l, e});
            }
        }
    }
    size_t pairs = std::min(cand.size(), vict.size());
    if (once) pairs = std::min(pairs, once_room);
    if (pairs == 0) return;
    auto key = [](const LegacyEntry& x) { return std::make_tuple(x.rank, x.layer, x.expert); };
    std::sort(cand.begin(), cand.end(), [&](const LegacyEntry& a, const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    });
    std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) pairs, vict.end(), [&](const LegacyEntry& a,
                                                                                         const LegacyEntry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    });
    const float margin = once ? 1.0f : 1.5f;
    for (size_t i = 0; i < pairs; ++i) {
        if (cand[i].usage < vict[i].usage + margin) break;
        swaps.push_back({cand[i].usage - vict[i].usage, cand[i].layer, cand[i].expert, vict[i].expert, vict[i].layer});
    }
    if (!once) std::stable_sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

void legacy_layer(const SwapRankInput& input, float promote_load, std::vector<Swap>& swaps) {
    std::vector<std::pair<float, int32_t>> cand, vict;
    for (int64_t l = 0; l < input.layers; ++l) {
        cand.clear();
        vict.clear();
        const size_t off = (size_t) l * input.experts;
        float margin = 10.0f;
        if (promote_load > 0.0f && !input.peer.empty()) {
            float all = 0.0f, on = 0.0f;
            for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
                all += input.usage[off + e];
                if (input.res[off + e] < 0 && input.peer[off + e] >= 0) on += input.usage[off + e];
            }
            if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
        }
        for (int32_t e = 0; e < (int32_t) input.experts; ++e) {
            const size_t i = off + e;
            if (!input.protected_experts.empty() && input.protected_experts[i]) continue;
            const float u = input.usage[i];
            if (input.res[i] < 0) {
                if (u >= 2.0f) cand.emplace_back(!input.peer.empty() && input.peer[i] >= 0 ? u - margin : u, e);
            } else vict.emplace_back(u, e);
        }
        if (cand.empty() || vict.empty()) continue;
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        const size_t nc = std::min(cand.size(), vict.size());
        std::partial_sort(vict.begin(), vict.begin() + (std::ptrdiff_t) nc, vict.end(),
                          [](auto& a, auto& b) { return a.first < b.first; });
        for (size_t i = 0; i < nc; ++i) {
            if (cand[i].first < vict[i].first + 1.5f) break;
            swaps.push_back({cand[i].first - vict[i].first, (int32_t) l, cand[i].second, vict[i].second, (int32_t) l});
        }
    }
    std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
}

bool legacy_rank(const SwapRankInput& input, bool across, float promote_load, size_t base, size_t cap,
                 std::vector<Swap>& swaps) {
    swaps.clear();
    if (across) legacy_global(input, swaps);
    else legacy_layer(input, promote_load, swaps);
    const bool saturated = swaps.size() >= base * 2;
    if (swaps.size() > cap) swaps.resize(cap);
    if (across && swaps.size() < base) legacy_global(input, swaps, std::min(base - swaps.size(), size_t{16}));
    return saturated;
}

bool same(const Swap& a, const Swap& b) {
    return std::bit_cast<uint32_t>(a.gain) == std::bit_cast<uint32_t>(b.gain) &&
           a.layer == b.layer && a.in == b.in && a.out == b.out && a.lout == b.lout;
}

struct Comparison {
    SwapRanker ranker;
    std::vector<Swap> got;
    int comparisons = 0;

    bool check(const Fixture& f, const char* name, size_t base, float promote_load = 0.0f) {
        const auto input = f.input();
        for (bool across : {false, true}) {
            for (size_t boost : {size_t{1}, size_t{4}}) {
                const size_t cap = base * boost;
                std::vector<Swap> want;
                const bool old_sat = legacy_rank(input, across, promote_load, base, cap, want);
                const bool new_sat = across ? ranker.across(input, base, cap, 2 * base, got) :
                                              ranker.by_layer(input, promote_load, cap, 2 * base, got);
                ++comparisons;
                if (old_sat == new_sat && std::equal(want.begin(), want.end(), got.begin(), got.end(), same)) continue;
                std::printf("tier rank mismatch: %s comparison %d across=%d cap=%zu base=%zu swaps=%zu/%zu sat=%d/%d\n",
                            name, comparisons, (int) across, cap, base, want.size(), got.size(), (int) old_sat, (int) new_sat);
                return false;
            }
        }
        return true;
    }
};

// A snapshot matches the tables it took and nothing else: one changed bit in any of them, or a size, breaks it.
bool snapshot_checks(const Fixture& f) {
    SwapRankSnapshot snap;
    if (snap.matches(f.input())) {
        std::printf("tier rank snapshot: an empty snapshot matched\n");
        return false;
    }
    snap.take(f.input());
    if (!snap.matches(f.input())) {
        std::printf("tier rank snapshot: the tables it took do not match\n");
        return false;
    }
    const auto differs = [&](const char* what, auto change) {
        Fixture g = f;
        change(g);
        if (!snap.matches(g.input())) return true;
        std::printf("tier rank snapshot: a changed %s matched\n", what);
        return false;
    };
    const size_t k = f.usage.size() / 2;
    return differs("usage sign", [&](Fixture& g) { g.usage[k] = -g.usage[k]; }) &&
           differs("usage bit", [&](Fixture& g) { g.usage[k] = std::nextafter(g.usage[k], 1e30f); }) &&
           differs("residency", [&](Fixture& g) { g.res[k] = g.res[k] < 0 ? 0 : -1; }) &&
           differs("profile rank", [&](Fixture& g) { ++g.profile[k]; }) &&
           differs("peer table", [&](Fixture& g) { g.peer.assign(g.usage.size(), -1); }) &&
           differs("protected table", [&](Fixture& g) { g.protected_experts.assign(g.usage.size(), 0); }) &&
           differs("geometry", [&](Fixture& g) { g.layers = 1; g.experts = (int) g.usage.size(); });
}

// by_pool against its definition: inside each pool the most used experts out of VRAM take the slots of the least used in
// it, one for one while the gain holds, and no swap crosses pools.
bool pool_checks(const Fixture& f, int pools, size_t cap, size_t saturation) {
    const auto input = f.input();
    std::vector<int32_t> pool_of;
    for (int l = 0; l < f.layers; ++l) pool_of.push_back((l * 7 + l / 3) % pools);
    std::vector<Swap> got;
    SwapRanker ranker;
    const bool sat = ranker.by_pool(input, pool_of, pools, cap, saturation, got);
    std::vector<float> gains;   // every pair that qualifies, by sorting whole pools
    for (int p = 0; p < pools; ++p) {
        std::vector<float> in, out;
        for (size_t i = 0; i < f.usage.size(); ++i) {
            if (pool_of[i / f.experts] != p || input.reserved(i)) continue;
            if (f.res[i] >= 0) out.push_back(f.usage[i]);
            else if (f.usage[i] >= SwapRanker::kPoolGain) in.push_back(f.usage[i]);
        }
        std::sort(in.rbegin(), in.rend());
        std::sort(out.begin(), out.end());
        for (size_t i = 0; i < std::min({in.size(), out.size(), std::max(cap, saturation)}) && in[i] >= out[i] + SwapRanker::kPoolGain; ++i)
            gains.push_back(in[i] - out[i]);
    }
    std::sort(gains.rbegin(), gains.rend());
    bool ok = sat == (gains.size() >= saturation) && got.size() == std::min(cap, gains.size());
    std::vector<uint8_t> seen(f.usage.size(), 0);
    for (size_t k = 0; ok && k < got.size(); ++k) {
        const Swap& s = got[k];
        const size_t in = (size_t) s.layer * f.experts + s.in, out = (size_t) s.lout * f.experts + s.out;
        ok = s.gain == gains[k] && s.gain == f.usage[in] - f.usage[out] && s.gain >= SwapRanker::kPoolGain &&
             pool_of[(size_t) s.layer] == pool_of[(size_t) s.lout] && f.res[in] < 0 && f.res[out] >= 0 &&
             !input.reserved(in) && !input.reserved(out) && !seen[in]++ && !seen[out]++;
    }
    if (!ok) std::printf("tier rank by pool: wrong (%d pools, cap %zu): %zu swaps of %zu, saturated %d\n", pools, cap, got.size(), gains.size(), (int) sat);
    return ok;
}

// `sized`: every swap fits its slot, is a gain and uses each expert and each slot once. No wanted expert is left out while a
// slot it fits holds a clearly less used one. With one size the gains are `across`'s main pass's.
bool sized_checks(const Fixture& f, std::mt19937& rng, size_t cap, size_t saturation) {
    const auto input = f.input();
    constexpr uint32_t sizes[] = {998400, 1047552, 1096704, 1145856, 1195008};
    std::vector<uint32_t> bytes(f.usage.size()), room(f.usage.size(), 0);
    for (size_t i = 0; i < bytes.size(); ++i) {
        const unsigned k = rng() % 5;
        bytes[i] = sizes[k];
        if (f.res[i] >= 0) room[i] = sizes[k + rng() % (5 - k)];
    }
    SwapRanker ranker;
    std::vector<Swap> got;
    const bool sat = ranker.sized(input, bytes, room, cap, saturation, got);
    std::vector<uint8_t> seen(f.usage.size(), 0);
    bool ok = got.size() <= cap && (!sat || got.size() >= std::min(cap, saturation));
    const auto wanted = [&](size_t i) { return input.on_peer(i) ? f.usage[i] - 10.0f : f.usage[i]; };
    for (size_t k = 0; ok && k < got.size(); ++k) {
        const Swap& s = got[k];
        const size_t in = (size_t) s.layer * f.experts + s.in, out = (size_t) s.lout * f.experts + s.out;
        ok = f.res[in] < 0 && f.res[out] >= 0 && bytes[in] <= room[out] && s.gain == wanted(in) - f.usage[out] &&
             s.gain >= SwapRanker::kSizedGain && !input.reserved(in) && !input.reserved(out) && !seen[in]++ &&
             !seen[out]++ && (k == 0 || got[k - 1].gain >= s.gain);
    }
    const size_t all = f.usage.size() + 1;
    (void) ranker.sized(input, bytes, room, all, all, got);
    std::vector<uint8_t> done(f.usage.size(), 0);
    for (const Swap& s : got) done[(size_t) s.layer * f.experts + s.in] = done[(size_t) s.lout * f.experts + s.out] = 1;
    for (size_t i = 0; ok && i < f.usage.size(); ++i) {
        if (f.res[i] >= 0 || done[i] || input.reserved(i) || f.usage[i] < SwapRanker::kSizedGain) continue;
        for (size_t j = 0; ok && j < f.usage.size(); ++j)
            if (f.res[j] >= 0 && !done[j] && !input.reserved(j) && room[j] >= bytes[i])
                ok = wanted(i) < f.usage[j] + SwapRanker::kSizedGain;
    }
    std::fill(bytes.begin(), bytes.end(), sizes[0]);
    for (size_t i = 0; i < room.size(); ++i) room[i] = f.res[i] >= 0 ? sizes[0] : 0;
    std::vector<Swap> plain;
    const bool a = ranker.across(input, 0, cap, saturation, plain), b = ranker.sized(input, bytes, room, cap, saturation, got);
    ok = ok && a == b && std::equal(plain.begin(), plain.end(), got.begin(), got.end(),
                                    [](const Swap& x, const Swap& y) { return x.gain == y.gain; });
    if (!ok) std::printf("tier rank by size: wrong (cap %zu, %zu swaps)\n", cap, got.size());
    return ok;
}

void randomize(Fixture& f, std::mt19937& rng, unsigned kind, unsigned resident_percent, bool with_peer) {
    if (with_peer) f.peer.resize(f.res.size(), -1);
    for (size_t i = 0; i < f.usage.size(); ++i) {
        f.res[i] = rng() % 100 < resident_percent ? (int32_t) i : -1;
        if (with_peer) f.peer[i] = f.res[i] < 0 && rng() % 7 == 0 ? (int32_t) i : -1;
        f.profile[i] = (int32_t) (rng() % 8);
        const unsigned x = rng() % 1000;
        if (kind == 0) f.usage[i] = x < 800 ? (float) (x % 5) * 0.25f : (float) (x % 200) * 0.125f;
        else if (kind == 1) f.usage[i] = (float) (x % 17) * 0.25f;
        else f.usage[i] = std::generate_canonical<float, 24>(rng) * 30.0f;
    }
}

void benchmark(const std::vector<Fixture>& tables) {
    using Clock = std::chrono::steady_clock;
    constexpr int passes = 8;
    SwapRanker ranker;
    std::vector<Swap> current;
    (void) ranker.across(tables.front().input(), 96, 384, 192, current);
    auto sample = [&](bool fast) {
        size_t checksum = 0;
        const auto begin = Clock::now();
        for (int pass = 0; pass < passes; ++pass) {
            for (const Fixture& table : tables) {
                const auto input = table.input();
                if (fast) {
                    const bool sat = ranker.across(input, 96, 384, 192, current);
                    checksum += current.size() + (size_t) sat;
                    if (!current.empty()) checksum += (size_t) current.front().in;
                } else {
                    std::vector<Swap> old;
                    const bool sat = legacy_rank(input, true, 0.0f, 96, 384, old);
                    checksum += old.size() + (size_t) sat;
                    if (!old.empty()) checksum += (size_t) old.front().in;
                }
            }
        }
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - begin).count() / (passes * tables.size());
        return std::pair{us, checksum};
    };
    const auto old1 = sample(false), fast1 = sample(true), fast2 = sample(true), old2 = sample(false);
    std::printf("tier rank %dx%d (across, base 96, cap 384): %.2f -> %.2f us/call, checksums %zu/%zu\n",
                kLayers, kExperts, (old1.first + old2.first) / 2, (fast1.first + fast2.first) / 2,
                old1.second + old2.second, fast1.second + fast2.second);
}
}  // namespace

int main() {
    Comparison compare;
    if (!compare.check(Fixture(0, 0), "empty geometry", 96)) return 1;
    Fixture ties(kLayers, kExperts);
    for (size_t i = 0; i < ties.usage.size(); ++i) {
        ties.res[i] = i % 2 == 0 ? (int32_t) i : -1;
        ties.usage[i] = i % 2 == 0 ? 0.0f : 10.0f;
    }
    for (size_t cap : {0u, 1u, 16u, 96u, 128u})
        if (!compare.check(ties, "ties across all keys except ID", cap)) return 1;
    Fixture full = ties;
    std::fill(full.res.begin(), full.res.end(), 0);
    if (!compare.check(full, "full cache", 96)) return 1;
    for (size_t n : {191u, 192u, 193u}) {
        Fixture f = ties;
        for (size_t i = 1 + 2 * n; i < f.usage.size(); i += 2) f.usage[i] = 0;
        if (!compare.check(f, "saturation boundary", 96)) return 1;
    }
    Fixture once = ties;
    once.peer.resize(once.res.size(), -1);
    for (size_t i = 0; i < once.usage.size(); ++i) {
        if (once.res[i] < 0) {
            once.usage[i] = i % 3 == 0 ? 1.0f : std::nextafter(1.5f, 0.0f);
            if (i % 3 == 0) once.peer[i] = (int32_t) i;
        } else once.usage[i] = i % 4 == 0 ? 0.5f : 0.25f;
    }
    once.usage[1] = 3.0f;
    for (size_t base : {1u, 3u, 96u})
        if (!compare.check(once, "once fill excludes main victims, peer misses and warm residents", base)) return 1;
    Fixture returning(1, 8);
    returning.res = {0, 1, 2, 3, -1, -1, -1, -1};
    returning.usage = {0.0f, 0.125f, 0.25f, 0.375f, 40.0f, 6.0f, 1.49f, 1.375f};
    returning.protected_experts = {1, 0, 0, 0, 1, 0, 1, 0};
    for (size_t base : {1u, 3u})
        if (!compare.check(returning, "returning experts excluded before pairing, saturation and once fill", base))
            return 1;
    Fixture boundary(1, 8);
    boundary.res = {1, 1, 1, 1, -1, -1, -1, -1};
    boundary.usage = {0.0f, 1.0f, 1.0f, 2.0f, std::nextafter(2.5f, 0.0f), 2.5f, 1.5f, 1e20f};
    if (!compare.check(boundary, "representable neighbors at the exact gain threshold", 4)) return 1;

    std::mt19937 rng(0x701ace);
    std::vector<Fixture> bench_tables;
    for (unsigned i = 0; i < 256; ++i) {
        Fixture f(i % 2 == 0 ? kLayers : 1 + (int) (rng() % 9), i % 2 == 0 ? kExperts : 1 + (int) (rng() % 41));
        constexpr unsigned residency[] = {0, 5, 35, 65, 95, 100};
        constexpr size_t base[] = {0, 1, 6, 16, 27, 96, 129};
        randomize(f, rng, i % 3, residency[i % 6], i % 4 != 0);
        if (!compare.check(f, "random table", base[i % 7], i % 3 == 0 ? 1.0f : 0.0f)) return 1;
        if (!pool_checks(f, 1 + (int) (i % 9), base[(i + 3) % 7] * (1 + i % 4), 2 * base[(i + 3) % 7])) return 1;
        if (i % 5 == 0 && !sized_checks(f, rng, base[(i + 2) % 7] * (1 + i % 4), 2 * base[(i + 2) % 7])) return 1;
        if (i % 2 == 0 && bench_tables.size() < 16) {
            randomize(f, rng, 0, 45, false);
            f.peer.clear();
            bench_tables.push_back(std::move(f));
        }
    }
    if (!snapshot_checks(bench_tables.front())) return 1;
    benchmark(bench_tables);
    std::printf("tier rank: %d ordered parity comparisons passed\n", compare.comparisons);
    return 0;
}
