// include/basalt/core/tier_policy.hpp - the admission and placement rules of the expert tiers, free of CUDA so a
// CPU test can drive them with synthetic id streams.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace basalt::core::policy {

constexpr int kPromoteWindow = 64;              // tokens within which a repeat miss earns a VRAM slot
constexpr uint64_t kPieceBytes = 1ull << 20;    // largest single promotion copy
constexpr int kPeerGapPieces = 3;               // second card exchange pieces per layer: about what one head leaves its bus
constexpr uint64_t kPeerMoveAge = 1280;         // lookups (~32 windows) the second card's victim must be older than the main card's
constexpr int kPromoteUses = 12;                // CPU uses that earn a VRAM slot when the RAM tier caches the file
constexpr int kUseHalfLife = 128;               // tokens after which those counts halve

/// One more CPU use of an expert: true, and the count starts over, when it reaches `threshold` (1: every use admits).
inline bool count_use(uint16_t& uses, int threshold = kPromoteUses) {
    if (++uses < threshold) return false;
    uses = 0;
    return true;
}

/// Whether the tokens from `token` to `token + n` cross a multiple of `period` (0: never).
inline bool crosses(uint64_t token, uint64_t n, uint64_t period) {
    return period > 0 && token / period != (token + n) / period;
}

/// Whether the tokens from `token` to `token + n` cross a kUseHalfLife boundary.
inline bool use_half_life(uint64_t token, uint64_t n) { return crosses(token, n, kUseHalfLife); }

/// The most lookups a tier that picks its main card victims by use counts for an expert: one that was hot long ago gives way
/// within a few halvings.
constexpr uint16_t kLookCap = 15;

/// One more lookup of an expert, for a tier that picks its main card victims by use; the count stops at kLookCap.
inline void count_look(uint16_t& looks) {
    if (looks < kLookCap) ++looks;
}

/// With victims picked by use: whether a slot whose expert has `looks_a` lookups and was last used at `stamp_a` gives way
/// before one with `looks_b` and `stamp_b`. Fewer lookups first; the one used longest ago among equals.
inline bool yields_before(uint16_t looks_a, uint64_t stamp_a, uint16_t looks_b, uint64_t stamp_b) {
    return looks_a != looks_b ? looks_a < looks_b : stamp_a < stamp_b;
}

/// `last` is the token + 1 of the previous miss of an expert (0 = never); true when it falls within `window` tokens.
inline bool repeat_miss(uint64_t last, uint64_t token, int window) {
    return last != 0 && token + 1 - last <= (uint64_t) window;
}

/// Which CPU lookup the SSD share counts: one whose blob has no RAM place (the CPU reads it from the mapped file), or whose
/// RAM place a file read is filling for this very lookup (`reading`). A lookup served from a place that an earlier lookup
/// already filled is a RAM lookup: that read was counted by the lookup that started it. The SSD lookups are a subset of
/// the CPU's, so VRAM, second card, bus copy and CPU still add up to the routed lookups.
inline bool file_lookup(bool in_ram_place, bool reading) { return !in_ram_place || reading; }

/// How many experts of every layer each place holds.
struct Homes {
    int main = 0;   ///< on the main card and nowhere else; 0 when its slots are only copies of the RAM tier
    int peer = 0;   ///< on the second card and nowhere else
    int ram = 0;    ///< pinned in RAM
    int file = 0;   ///< read from the pack
};

/// `main_slots`: what the main card can hold through a prompt at the full context; `peer_slots`: the room on the second
/// card (0 without one); `ram_slots`: the room in RAM above the floor right now; `ram_cap`: the places per layer the
/// machine has for the tier whatever else is running (its total RAM less the engine's own buffers and the floor, not
/// limited to one layer's experts), or -1 when the tier's size was given and `ram_slots` is all there is.
/// The main card keeps its homes unless copies-only fits twice over: `ram_cap` takes what the second card does not and as
/// many places again as the main card would have homed (copies-only decodes slower than homes, so it is picked only where
/// RAM leaves no doubt), and `ram_slots` takes everything the tier would then hold (`left`). `ram_cap` alone cannot decide
/// it: it counts the whole machine, so on a desktop whose other programs hold RAM it says roomy while the RAM free now
/// is short, and the missing places would go to the SSD where homes, which leave their experts off the RAM tier, keep
/// every expert in RAM. The page cache never moves the choice: the free RAM read counts clean cache as free.
/// What RAM cannot take stays in the file, so a shortfall of N places puts N experts there.
inline Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
    Homes h;
    h.peer = peer_slots < n_expert ? peer_slots : n_expert;
    const int left = n_expert - h.peer;
    const int homed = main_slots < left ? main_slots : left;
    const bool roomy = ram_slots >= left && (ram_cap < 0 || ram_cap >= left + homed);
    if (!roomy) h.main = homed;
    const int rest = left - h.main;
    h.ram = ram_slots < rest ? ram_slots : rest;
    h.file = rest - h.ram;
    return h;
}

/// Host RAM room a tier covering `n_layers` of the model's `total_layers` MoE layers counts toward `plan_homes`'s
/// `ram_cap` (the whole machine's expert RAM room shared proportionally by layer count). When this tier owns every
/// layer (`total_layers <= n_layers`, including `total_layers == 0`), returns `whole_room` unchanged.
inline uint64_t split_ram_share(uint64_t whole_room, int n_layers, int total_layers) {
    if (n_layers <= 0 || total_layers <= n_layers) return whole_room;
    const uint64_t n = (uint64_t) n_layers, t = (uint64_t) total_layers;
    return (whole_room / t) * n + (whole_room % t) * n / t;
}

/// `cap_places` for a v8 per-expert tier whose whole RAM footprint is `compact_ram_total` and whose `main_homes`
/// tiered main-card homes occupy `main_homes_bytes` of VRAM (for `min(main_homes, n_expert - min(peer_slots, n_expert))`
/// homes). Comparing excess RAM (`slice_room - compact_ram_total`) against `main_homes_bytes` rather than
/// `one_each_ram` keeps `plan_homes`'s `ram_cap >= left + homed` bar in the same byte units as tiered `main_homes`, so
/// higher tiered slot counts never flip a roomy discrete-GPU host out of copies-only mode.
inline uint64_t v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
                              uint64_t compact_ram_total, uint64_t one_each_ram, uint64_t main_homes_bytes) {
    if (slice_room < compact_ram_total) return one_each_ram > 0 ? slice_room / one_each_ram : 0;
    const uint64_t excess = slice_room - compact_ram_total;
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    const int homed = main_homes < left ? main_homes : left;
    uint64_t extra = 0;
    if (homed > 0 && main_homes_bytes > 0) {
        const uint64_t h = (uint64_t) homed;
        if (excess >= main_homes_bytes) {
            extra = h + (one_each_ram > 0 ? (excess - main_homes_bytes) / one_each_ram : 0);
        } else {
            extra = excess <= UINT64_MAX / h
                ? (excess * h) / main_homes_bytes
                : std::min<uint64_t>(h - 1, (uint64_t) ((double) excess * ((double) h / (double) main_homes_bytes)));
        }
    } else if (one_each_ram > 0) {
        extra = excess / one_each_ram;
    }
    return (uint64_t) n_expert + 1 + extra;
}

/// Free host RAM left for the RAM expert tier on a unified-memory GPU (where GPU VRAM and host RAM share one physical
/// pool), after subtracting the main card's planned expert homes (`homes_bytes`) and their full-context prompt reserve.
inline uint64_t unified_ram_available_bytes(uint64_t host_avail, uint64_t homes_bytes, uint64_t gpu_reserve) {
    const uint64_t commit = homes_bytes <= UINT64_MAX - gpu_reserve ? homes_bytes + gpu_reserve : UINT64_MAX;
    return host_avail > commit ? host_avail - commit : 0;
}

inline uint64_t unified_ram_available(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t gpu_reserve) {
    const uint64_t homes = main_homes > 0 ? (uint64_t) main_homes * one_each_gpu : 0;
    return unified_ram_available_bytes(host_avail, homes, gpu_reserve);
}

/// Minimum `unified_ram_available_bytes(...)` needed so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve`.
inline uint64_t unified_ram_need_avail(uint64_t tier_reserve, uint64_t one_each_ram, int want_ram) {
    if (want_ram <= 0 || one_each_ram == 0) return tier_reserve;
    const uint64_t need_room = (uint64_t) (want_ram + 1) * one_each_ram;
    const uint64_t need_above = need_room + (need_room + 35) / 36;
    return tier_reserve <= UINT64_MAX - need_above ? tier_reserve + need_above : UINT64_MAX;
}

/// Target pinned RAM LRU slots per layer to carve from `main_homes` on a unified-memory GPU when experts spill to the
/// file (`main_homes + peer_slots < n_expert`). Keeping a small pinned RAM cache lets the async file reader and VRAM
/// promotion stay active instead of leaving cold domain experts permanently unpromotable on synchronous mmap faults.
inline int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
    const int left = n_expert - (peer_slots < n_expert ? peer_slots : n_expert);
    if (left <= 0 || main_homes >= left) return 0;
    const int min_main = top_k > 1 ? top_k : 1;
    if (main_homes <= min_main) return 0;
    const int rest = left - main_homes;
    const int target = 2 * top_k > 8 ? 2 * top_k : 8;
    const int cap_main = main_homes / 4;
    int want = rest < target ? rest : target;
    if (want > cap_main) want = cap_main;
    return want > 0 ? want : 0;
}

/// Main-card home slots to yield on a unified-memory GPU so `want_ram` pinned RAM slots (plus one swap spare and the
/// 1/37th pinned-page tracking overhead of `ram_tier_room`) fit above `tier_reserve` in `host_avail`. Never shrinks
/// `main_homes` below `min_main`.
inline int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
                               uint64_t gpu_reserve, uint64_t tier_reserve, int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_gpu == 0 || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    const uint64_t cur_avail = unified_ram_available(host_avail, main_homes, one_each_gpu, gpu_reserve);
    if (cur_avail >= need_avail) return 0;
    const uint64_t short_bytes = need_avail - cur_avail;
    const uint64_t raw = (short_bytes + one_each_gpu - 1) / one_each_gpu;
    const int max_carve = main_homes - min_main;
    return raw >= (uint64_t) max_carve ? max_carve : (int) raw;
}

/// Main-card home slots to yield on a unified-memory GPU when `homes` slots occupy `homes_bytes_fn(homes)` bytes of
/// VRAM (non-uniform tiered v8 layouts), so `want_ram` pinned RAM slots fit above `tier_reserve`. Never shrinks
/// `main_homes` below `min_main`.
template <class HomesBytesFn>
inline int unified_carve_homes_by_bytes(uint64_t host_avail, int main_homes, HomesBytesFn&& homes_bytes_fn,
                                        uint64_t one_each_ram, uint64_t gpu_reserve, uint64_t tier_reserve,
                                        int want_ram, int min_main) {
    if (want_ram <= 0 || main_homes <= min_main || one_each_ram == 0) return 0;
    const uint64_t need_avail = unified_ram_need_avail(tier_reserve, one_each_ram, want_ram);
    int h = main_homes;
    while (h > min_main && unified_ram_available_bytes(host_avail, homes_bytes_fn(h), gpu_reserve) < need_avail) --h;
    return main_homes - h;
}

/// Where the expert at routing rank `r` lives: the main card's homes first, then the head of the RAM tier when the
/// main card's slots copy it (`copies` slots), the second card's homes, the rest of the RAM tier, the file.
enum class Place { Main, Peer, Ram, File };
inline Place place_of_rank(const Homes& h, int copies, int r) {
    if (r < h.main) return Place::Main;
    const int lead = h.main > 0 ? 0 : copies < h.ram ? copies : h.ram;
    if (r - h.main < lead) return Place::Ram;
    if (r - h.main - lead < h.peer) return Place::Peer;
    return r < h.main + h.peer + h.ram ? Place::Ram : Place::File;
}

/// Several second cards: card c holds the second-card homes of layers [lo[c], hi[c]) and of no other layer, so each layer
/// still has exactly one second card. Blocks are contiguous and differ by at most one layer, the larger ones first.
struct PeerBlocks {
    std::vector<int> lo, hi;
};
inline PeerBlocks split_layers(int n_layers, int n_cards) {
    PeerBlocks b;
    const int each = n_layers / n_cards, extra = n_layers % n_cards;
    for (int c = 0, at = 0; c < n_cards; ++c) {
        b.lo.push_back(at);
        at += each + (c < extra ? 1 : 0);
        b.hi.push_back(at);
    }
    return b;
}
inline int owner_of(const PeerBlocks& b, int layer) {
    for (size_t c = 0; c < b.lo.size(); ++c)
        if (layer >= b.lo[c] && layer < b.hi[c]) return (int) c;
    return -1;
}
/// The second-card homes every layer gets: the fewest any card holds for its own block. `block_bytes[c]`: one slot in
/// every layer of card c's block (256-rounded blobs, the per-layer term of the tier's `one_each`); `reserve`: what each
/// card leaves free. One card with every layer is the single second card's count.
inline int uniform_peer_slots(const std::vector<uint64_t>& room, const std::vector<uint64_t>& block_bytes, uint64_t reserve,
                              int n_expert) {
    uint64_t slots = (uint64_t) n_expert;
    for (size_t c = 0; c < room.size(); ++c)
        slots = std::min<uint64_t>(slots, room[c] > reserve && block_bytes[c] > 0 ? (room[c] - reserve) / block_bytes[c] : 0);
    return (int) slots;
}
/// Blocks sized to each card's room: the contiguous split, in card order and with every card holding at least one layer,
/// that gives every layer the most second-card homes `homes` such that each card's block fits:
/// homes * (one slot in every layer of the block) <= room - reserve. `layer_bytes[l]`: one slot of layer l (256-rounded,
/// as the tier's one_each). `homes` 0 (blocks by count, for the record) when even one home per layer does not fit or there
/// are more cards than layers. Feasibility only falls as homes rise, so a binary search finds the best count; each count
/// is checked exactly over every contiguous split (reach[c][i]: the first c cards can hold the first i layers). Filling
/// each card as far as it goes is NOT enough when the cards' rooms differ: a big early block can starve a small card.
/// Reserves are in bytes. Missing entries use zero and extra entries are ignored.
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
                                 const std::vector<uint64_t>& reserves, int n_expert, int& homes) {
    const int L = (int) layer_bytes.size(), n = (int) room.size();
    auto fill = [&](uint64_t h, PeerBlocks& b) {
        // from[c][i]: where card c-1's block starts when the first c cards hold exactly the first i layers, -1: cannot
        std::vector<std::vector<int>> from((size_t) n + 1, std::vector<int>((size_t) L + 1, -1));
        from[0][0] = 0;
        for (int c = 0; c < n; ++c) {
            const uint64_t reserve = (size_t) c < reserves.size() ? reserves[(size_t) c] : 0;
            const uint64_t cap = room[(size_t) c] > reserve ? room[(size_t) c] - reserve : 0;
            for (int i = 0; i < L; ++i) {
                if (from[(size_t) c][(size_t) i] < 0) continue;
                uint64_t sum = 0;
                for (int j = i; j < L; ++j) {   // card c takes layers [i, j]
                    sum += layer_bytes[(size_t) j];
                    if (h * sum > cap) break;
                    if (from[(size_t) c + 1][(size_t) j + 1] < 0) from[(size_t) c + 1][(size_t) j + 1] = i;
                }
            }
        }
        if (from[(size_t) n][(size_t) L] < 0) return false;
        b.lo.assign((size_t) n, 0);
        b.hi.assign((size_t) n, 0);
        for (int c = n, i = L; c > 0; --c) {
            b.hi[(size_t) c - 1] = i;
            i = from[(size_t) c][(size_t) i];
            b.lo[(size_t) c - 1] = i;
        }
        return true;
    };
    homes = 0;
    PeerBlocks best = split_layers(L, n > 0 ? n : 1);
    if (n < 1 || n > L) return best;
    int lo = 1, hi = n_expert;
    PeerBlocks b;
    while (lo <= hi) {
        const int mid = lo + (hi - lo) / 2;
        if (fill((uint64_t) mid, b)) {
            homes = mid;
            best = b;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}
inline PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                                 int n_expert, int& homes) {
    return split_by_bytes(layer_bytes, room, std::vector<uint64_t>(room.size(), reserve), n_expert, homes);
}

/// A second-card slot in its own card's numbering: the card's first layer starts at 0. The tier's global slot of
/// (layer, n) is layer * homes_peer + n.
inline int32_t local_slot(const PeerBlocks& b, int homes_peer, int layer, int n) {
    return (int32_t) ((layer - b.lo[(size_t) owner_of(b, layer)]) * homes_peer + n);
}

/// Split homes: every second card holds a share of every layer's second-card homes, instead of a block of layers. The
/// layer's peer rank n (0 <= n < total) goes to card `card[n]` as that card's `at[n]`-th slot of the layer, the same in every
/// layer; card c numbers its own slots from 0, layer by layer, `per[c]` to a layer.
struct PeerSplit {
    std::vector<int> per;        ///< [card] its slots in each layer
    std::vector<uint8_t> card;   ///< [n] the card holding peer rank n of a layer
    std::vector<int> at;         ///< [n] which of that card's slots in the layer it takes
    bool on() const { return !card.empty(); }
    int total() const { return (int) card.size(); }
    int32_t local(int layer, int n) const { return (int32_t) ((int64_t) layer * per[card[(size_t) n]] + at[(size_t) n]); }
};

/// What each card holds of every layer when the block deal gave card c `homes` slots in each layer of its block
/// (`block_unit[c]`: the bytes of one slot in each of those layers) and `all_unit` is the bytes of one slot in every layer:
/// the most slots a layer that fit in those bytes, so no card holds more than the block deal gave it.
inline std::vector<int> split_counts(int homes, const std::vector<uint64_t>& block_unit, uint64_t all_unit) {
    std::vector<int> per(block_unit.size(), 0);
    if (homes <= 0 || all_unit == 0) return per;
    for (size_t c = 0; c < per.size(); ++c) per[c] = (int) std::min<uint64_t>((uint64_t) homes, (uint64_t) homes * block_unit[c] / all_unit);
    return per;
}

/// The hottest peer ranks go round the cards by smooth weighted round robin: each rank to the card with the most credit
/// among those with slots left, so a card's share of the hot ranks follows its weight and each card ends with exactly
/// `per[c]`. `weight[c]` <= 0 or a missing weight counts as `per[c]` (the cards' slot shares). Deterministic: the same
/// counts and weights give the same split, ties to the lower card.
inline PeerSplit split_homes(const std::vector<int>& per, const std::vector<double>& weight = {}) {
    PeerSplit s;
    s.per = per;
    const size_t n = per.size();
    int total = 0;
    for (int p : per) total += p;
    std::vector<double> w(n), credit(n, 0.0);
    for (size_t c = 0; c < n; ++c) w[c] = c < weight.size() && weight[c] > 0 ? weight[c] : (double) per[c];
    std::vector<int> used(n, 0);
    for (int r = 0; r < total; ++r) {
        double live = 0;
        for (size_t c = 0; c < n; ++c)
            if (used[c] < per[c]) {
                credit[c] += w[c];
                live += w[c];
            }
        size_t best = n;
        for (size_t c = 0; c < n; ++c)
            if (used[c] < per[c] && (best == n || credit[c] > credit[best])) best = c;
        credit[best] -= live;
        s.card.push_back((uint8_t) best);
        s.at.push_back(used[best]++);
    }
    return s;
}

/// The split of only the first `homes` peer ranks of a layer, when the plan keeps fewer second-card homes than were dealt;
/// each card keeps the slots of those ranks (the empty split when none).
inline PeerSplit split_trim(const PeerSplit& s, int homes) {
    PeerSplit t;
    t.per.assign(s.per.size(), 0);
    for (int n = 0; n < homes && n < s.total(); ++n) {
        t.card.push_back(s.card[(size_t) n]);
        t.at.push_back(s.at[(size_t) n]);
        ++t.per[s.card[(size_t) n]];
    }
    return t;
}

/// A second card's speed, relative to the others, from the seconds each took for the same probe work (the card's own expert
/// kernels on a window's worth of pairs): the fastest is 1, the others 1 / (their time over the fastest's, to the nearest
/// eighth). Cards within kSpeedBand of each other count as equal (all 1), so that run to run noise never moves a deal, and
/// equal speeds deal as the slot shares do (split_homes_by_speed). Empty when a time is missing or not a positive number:
/// nothing is known, and the deal then follows the cards' slot shares.
constexpr double kSpeedBand = 1.15;
inline std::vector<double> peer_speeds(const std::vector<double>& seconds) {
    std::vector<double> speed;
    double best = 0.0, worst = 0.0;
    for (double t : seconds) {
        if (!(t > 0.0) || !std::isfinite(t)) return speed;
        best = best == 0.0 || t < best ? t : best;
        worst = t > worst ? t : worst;
    }
    if (seconds.empty()) return speed;
    const bool equal = worst < best * kSpeedBand;
    for (double t : seconds) speed.push_back(equal ? 1.0 : 1.0 / (std::floor(8.0 * t / best + 0.5) / 8.0));
    return speed;
}

/// The work of the ranks a layer's second cards hold, as an assumption: the profile file gives only the order of the
/// experts, not how often each is picked. The pick curve of tier_split_test (the top 32 of 512 experts take 20.6% of a
/// decode window's picks, the top 64 33.8%, the top 128 53.9%) is a share of 1 / (rank + 50). The second-card homes start
/// after the main card's copies, taken as about 80 ranks in, so the work of second-card rank n is taken as
/// 1 / (n + kPeerPickHead). It counts pairs only: a card with many cold ranks also reads more distinct experts. It decides
/// how much work a card is given when its slots are not the limit; where they are, the deal does not depend on it.
constexpr int kPeerPickHead = 130;

/// Whether no card is faster than another: the deal then follows the slot shares, as it does without a measurement.
inline bool peer_speeds_equal(const std::vector<double>& speed) {
    for (double s : speed)
        if (s != speed.front()) return false;
    return true;
}

/// Split homes dealt by the cards' speed to minimize the modeled longest pole `max_c (load[c] / speed[c])` on the
/// `1 / (rank + kPeerPickHead)` curve while giving each card exactly `per[c]` slots (numbered in rank order as
/// split_homes does):
/// 1. Water-filling peel: repeatedly peel any card whose hottest remaining `per[c]` ranks still fall at or below its
///    speed share `left * speed[c] / speed_left` (it gets those hottest ranks), or whose coldest `per[c]` ranks already
///    meet or exceed that share (it gets those coldest ranks). When no remaining card is bound, the fastest remaining
///    card takes `k` hottest ranks and reserves `per[c] - k` coldest ranks so its unfilled mandatory tail is counted
///    upfront, choosing `k` to minimize the two-way pole with the remaining cards.
/// 2. Minimax 2-opt polish: repeatedly swap a hotter rank on the slowest card with a colder rank on another card when
///    that strictly lowers their combined peak.
/// 3. Floor guard: compare the result's modeled peak against `split_homes(per)` and return `split_homes(per)` if its
///    peak is lower or equal.
/// `speed` as peer_speeds returns it; without one (an empty or mismatched vector, any negative slot count, or any speed
/// not positive and finite) the deal is split_homes(per), and so it is when all speeds are equal.
/// Deterministic: ties go to the lower card and lower rank.
inline PeerSplit split_homes_by_speed(const std::vector<int>& per, const std::vector<double>& speed) {
    const size_t n = per.size();
    bool known = speed.size() == n && n > 0;
    int total = 0;
    for (size_t c = 0; known && c < n; ++c) {
        if (per[c] < 0) {
            known = false;
            break;
        }
        total += per[c];
        known = speed[c] > 0.0 && std::isfinite(speed[c]);
    }
    if (!known || total <= 0 || peer_speeds_equal(speed)) return split_homes(per);
    std::vector<double> work((size_t) total), pref((size_t) total + 1, 0.0);
    for (int r = 0; r < total; ++r) {
        work[(size_t) r] = 1.0 / (double) (r + kPeerPickHead);
        pref[(size_t) r + 1] = pref[(size_t) r] + work[(size_t) r];
    }
    std::vector<int> card((size_t) total, -1);
    std::vector<bool> done(n, false);
    int lo = 0, hi = total;
    double left = pref[(size_t) total], speed_left = 0.0;
    size_t active = 0;
    for (size_t c = 0; c < n; ++c) {
        if (per[c] == 0) {
            done[c] = true;
            continue;
        }
        speed_left += speed[c];
        ++active;
    }
    for (size_t rem_n = active; rem_n > 0; --rem_n) {
        size_t pick = n;
        bool take_hot = false;
        double best_gap = -1.0;
        for (size_t c = 0; c < n; ++c) {
            if (done[c]) continue;
            const double target = left * speed[c] / speed_left;
            const double hot_max = pref[(size_t) (lo + per[c])] - pref[(size_t) lo];
            const double cold_min = pref[(size_t) hi] - pref[(size_t) (hi - per[c])];
            if (rem_n == 1 || hot_max <= target) {
                const double g = rem_n == 1 ? 1e300 : (target - hot_max) / speed[c];
                if (g > best_gap) {
                    best_gap = g;
                    pick = c;
                    take_hot = true;
                }
            } else if (cold_min >= target) {
                const double g = (cold_min - target) / speed[c];
                if (g > best_gap) {
                    best_gap = g;
                    pick = c;
                    take_hot = false;
                }
            }
        }
        int k = 0;
        if (pick < n) {
            k = take_hot ? per[pick] : 0;
        } else {
            for (size_t c = 0; c < n; ++c)
                if (!done[c] && (pick == n || speed[c] > speed[pick])) pick = c;
            const int cap = per[pick];
            const double want = left * speed[pick] / speed_left;
            const double rem_s = speed_left - speed[pick];
            auto tot_of = [&](int kk) {
                return (pref[(size_t) (lo + kk)] - pref[(size_t) lo]) + (pref[(size_t) hi] - pref[(size_t) (hi - (cap - kk))]);
            };
            while (k < cap && tot_of(k) < want) ++k;
            if (k > 0) {
                const double t_lo = tot_of(k - 1), t_hi = tot_of(k);
                const double rem_lo = std::max(0.0, left - t_lo), rem_hi = std::max(0.0, left - t_hi);
                const double pole_lo = rem_s > 0.0 ? std::max(t_lo / speed[pick], rem_lo / rem_s) : t_lo / speed[pick];
                const double pole_hi = rem_s > 0.0 ? std::max(t_hi / speed[pick], rem_hi / rem_s) : t_hi / speed[pick];
                if (pole_lo <= pole_hi) --k;
            }
        }
        const int cold = per[pick] - k;
        for (int j = 0; j < k; ++j) card[(size_t) (lo + j)] = (int) pick;
        for (int j = 0; j < cold; ++j) card[(size_t) (hi - 1 - j)] = (int) pick;
        const double got = (pref[(size_t) (lo + k)] - pref[(size_t) lo]) + (pref[(size_t) hi] - pref[(size_t) (hi - cold)]);
        lo += k;
        hi -= cold;
        left = std::max(0.0, left - got);
        speed_left -= speed[pick];
        done[pick] = true;
    }
    std::vector<double> load(n, 0.0);
    for (int r = 0; r < total; ++r) load[(size_t) card[(size_t) r]] += work[(size_t) r];
    for (int it = 0; it < total * 2; ++it) {
        size_t hi_c = n;
        double pole = -1.0;
        for (size_t c = 0; c < n; ++c) {
            if (per[c] <= 0) continue;
            const double p = load[c] / speed[c];
            if (p > pole) {
                pole = p;
                hi_c = c;
            }
        }
        double best_new = pole * (1.0 - 1e-12);
        int ba = -1, bb = -1;
        for (int a = 0; a < total; ++a) {
            if ((size_t) card[(size_t) a] != hi_c) continue;
            for (int b = 0; b < total; ++b) {
                const size_t lo_c = (size_t) card[(size_t) b];
                if (lo_c == hi_c) continue;
                const double d = work[(size_t) a] - work[(size_t) b];
                if (d <= 0.0) continue;
                const double m = std::max((load[hi_c] - d) / speed[hi_c], (load[lo_c] + d) / speed[lo_c]);
                if (m < best_new) {
                    best_new = m;
                    ba = a;
                    bb = b;
                }
            }
        }
        if (ba < 0) break;
        const size_t lo_c = (size_t) card[(size_t) bb];
        const double d = work[(size_t) ba] - work[(size_t) bb];
        card[(size_t) ba] = (int) lo_c;
        card[(size_t) bb] = (int) hi_c;
        load[hi_c] -= d;
        load[lo_c] += d;
    }
    const PeerSplit base = split_homes(per);
    auto pole_of = [&](const auto& assign) {
        std::vector<double> l(n, 0.0);
        for (int r = 0; r < total; ++r) l[(size_t) assign[(size_t) r]] += work[(size_t) r];
        double p = 0.0;
        for (size_t c = 0; c < n; ++c)
            if (per[c] > 0) p = std::max(p, l[c] / speed[c]);
        return p;
    };
    if (pole_of(base.card) <= pole_of(card)) return base;
    PeerSplit s;
    s.per = per;
    std::vector<int> at(n, 0);
    for (int r = 0; r < total; ++r) {
        s.card.push_back((uint8_t) card[(size_t) r]);
        s.at.push_back(at[(size_t) card[(size_t) r]]++);
    }
    return s;
}

/// Exact uniform peer homes per layer when each peer slot is sized to its assigned expert's 256-byte-aligned blob
/// (`ranked_bytes[layer][rank_offset[layer] + s]`). Each peer card `c` owns `[blocks.lo[c], blocks.hi[c])` and must fit
/// all `h` slots across its block plus `read_past` within `room[c] - reserve[c]`. Caps at `n_expert - rank_offset[l]`.
inline int compact_peer_slots(const PeerBlocks& blocks, const std::vector<std::vector<uint64_t>>& ranked_bytes,
                              const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                              const std::vector<uint64_t>& reserve, int n_expert, uint64_t read_past = 64) {
    if (blocks.lo.empty() || blocks.lo.size() != blocks.hi.size() || blocks.lo.size() != room.size() ||
        blocks.lo.size() != reserve.size() || n_expert <= 0)
        return 0;
    int best = n_expert;
    for (size_t c = 0; c < blocks.lo.size(); ++c) {
        const uint64_t cap = room[c] > reserve[c] + read_past ? room[c] - reserve[c] - read_past : 0;
        int max_c = n_expert;
        for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
            if (l < 0 || l >= (int) ranked_bytes.size()) return 0;
            const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
            const int avail = std::min(n_expert, (int) ranked_bytes[(size_t) l].size()) - off;
            max_c = std::min(max_c, std::max(0, avail));
        }
        uint64_t used = 0;
        int h = 0;
        for (; h < max_c; ++h) {
            uint64_t step = 0;
            for (int l = blocks.lo[c]; l < blocks.hi[c]; ++l) {
                const int off = l < (int) rank_offset.size() ? std::max(0, rank_offset[(size_t) l]) : 0;
                const uint64_t b = ranked_bytes[(size_t) l][(size_t) (off + h)];
                step += (b + 255) / 256 * 256;
            }
            if (used + step > cap) break;
            used += step;
        }
        best = std::min(best, h);
    }
    return best;
}

/// Slots per layer in proportion to `weights` (one per layer), `per_layer` a layer on average: the same total as every layer
/// holding `per_layer`, each layer within [lo, hi]. Shares are rounded down, then the slots left go one at a time to the
/// layers furthest below their exact share (the lower layer first on a tie), so the same weights always give the same
/// layout. When the bounds cannot hold the total, it holds as much of it as they allow.
inline std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
    const size_t n = weights.size();
    std::vector<int64_t> out(n, 0);
    if (n == 0) return out;
    const int64_t total = per_layer * (int64_t) n;
    double sum = 0;
    for (float w : weights) sum += w > 0 ? w : 0;
    std::vector<double> exact(n);
    for (size_t l = 0; l < n; ++l) exact[l] = sum > 0 ? (double) total * (weights[l] > 0 ? weights[l] : 0) / sum : (double) per_layer;
    int64_t have = 0;
    for (size_t l = 0; l < n; ++l) {
        out[l] = std::clamp<int64_t>((int64_t) exact[l], lo, hi);
        have += out[l];
    }
    while (have != total) {
        const bool up = have < total;
        size_t pick = n;
        double gap = 0;
        for (size_t l = 0; l < n; ++l) {
            if (up ? out[l] >= hi : out[l] <= lo) continue;
            const double g = up ? exact[l] - (double) out[l] : (double) out[l] - exact[l];
            if (pick == n || g > gap) {
                pick = l;
                gap = g;
            }
        }
        if (pick == n) break;
        out[pick] += up ? 1 : -1;
        have += up ? 1 : -1;
    }
    return out;
}

/// Misses of a layer go half to the CPU (rounded up) and the rest to the bus; the file-backed ones can only go to the
/// CPU. Returns how many of the `pinned` misses the bus fetches, given `file` file-backed misses.
inline int bus_count(int pinned, int file) {
    const int m = pinned + file;
    const int cpu = (m + 1) / 2 > file ? (m + 1) / 2 : file;
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// Scratch slots on a second card for the misses its own link fetches: the most a layer sends it.
constexpr int kPeerFetchSlots = 8;

/// Splits `bus` PCIe-fetched misses between the main card's link (`link0`) and the peer card's link (`link1`),
/// weighted by their measured PCIe link rates. On symmetric links (`link0 == link1`), equals `bus / 2` for `bus >= 2`;
/// on asymmetric links (e.g., PCIe 5.0 x16 + PCIe 4.0 x4), keeps proportionally more misses on the faster link so the
/// slower link never becomes the straggler for the adaptive bus controller.
inline int adaptive_peer_bus_count(int bus, double link0 = 1.0, double link1 = 1.0) {
    if (bus < 2) return 0;
    if (link0 <= 0.0 || link1 <= 0.0) return bus / 2;
    const double share = link1 / (link0 + link1);
    const int n = (int) std::floor((double) bus * share + 1e-9);
    return std::clamp(n, 0, bus - 1);
}

/// Of the bus's misses (bus_count), how many a second card fetches over its own link and computes, the main card's link
/// taking the rest. Splits evenly across both links whenever the bus takes at least two misses (including odd miss counts
/// in speculative/batched windows where one link carrying 3+ blobs would bottleneck behind the CPU).
inline int peer_bus_count(int pinned, int file) { return adaptive_peer_bus_count(bus_count(pinned, file)); }

/// The bus's share of the misses an adaptive split hands to the PCIe bus instead of the CPU experts, per card and
/// decode-window regime (bus_regime): it starts at the even split, where adaptive_bus_count is bus_count, and walks
/// by kBusShareStep toward whatever the machine's bus and CPU finish first.
constexpr float kBusShareInit = 0.50f;
constexpr float kBusShareMin = 0.15f;
constexpr float kBusShareMax = 0.95f;
constexpr float kBusShareStep = 0.005f;
constexpr float kBusShareFastStep = 0.025f;
constexpr uint32_t kBusShareFastObs = 24;   // first N paired CPU+bus observations per regime
constexpr int kBusSmallMaxTokens = 2;   // a window of at most this many tokens is the small regime
constexpr int kBusRegimes = 2;

/// The regime a window of `n_tokens` decodes in: 0 the short windows, 1 the longer ones; their bus fetches and CPU
/// experts overlap differently, so each keeps its own share.
inline int bus_regime(int n_tokens) { return n_tokens <= kBusSmallMaxTokens ? 0 : 1; }

/// Like bus_count, at `share` instead of the even split: of `pinned + file` misses, `share` of them (rounded down)
/// would go to the bus, keeping at least 1 probe fetch whenever `pinned > 0` and `m >= 2` so small-K single-token
/// windows (e.g. K=6 at kBusShareMin=0.15) still observe fetch_ev_ and can recover from the floor; the CPU keeps every
/// file-backed miss and the bus never takes more than `pinned`. At share == kBusShareInit this is exactly bus_count.
inline int adaptive_bus_count(int pinned, int file, float share) {
    const float s = std::clamp(share, kBusShareMin, kBusShareMax);
    const int m = pinned + file;
    // A measured share above the even split means PCIe has proven faster than the CPU, so round to the nearest miss
    // instead of flooring: a single pinned miss (m == 1) then goes over the bus instead of blocking the CPU. At or
    // below the even split the floor keeps adaptive_bus_count(pinned, file, kBusShareInit) == bus_count(pinned, file).
    int want_bus = s > 0.55f ? (int) ((float) m * s + 0.5f) : (int) ((float) m * s);
    if (want_bus == 0 && pinned > 0 && m >= 2) want_bus = 1;
    const int cpu = std::max(file, m - want_bus);
    const int n = m - cpu;
    return n < 0 ? 0 : n > pinned ? pinned : n;
}

/// One fetch observation (the CPU share joined, the bus not awaited): the share shrinks when the bus was still busy,
/// grows when it was idle, and always stays in [kBusShareMin, kBusShareMax]. The first kBusShareFastObs observations of
/// a regime ramp by kBusShareFastStep so a short cold probe reaches the measured split quickly.
inline float update_bus_share(float share, bool bus_busy, uint32_t obs = kBusShareFastObs) {
    const float step = obs < kBusShareFastObs ? kBusShareFastStep : kBusShareStep;
    const float next = share + (bus_busy ? -step : step);
    return next < kBusShareMin ? kBusShareMin : next > kBusShareMax ? kBusShareMax : next;
}

/// The second card's share is queued before its plan, so its grouped kernels run this many groups side by side and stride
/// over the rest: about the experts a window of `n_tok` rows sends it.
inline int64_t peer_groups(int n_tok) { return 2 * (int64_t) n_tok + 1; }

/// Copies of at most kPieceBytes needed for `bytes`.
inline int pieces(uint64_t bytes) { return (int) ((bytes + kPieceBytes - 1) / kPieceBytes); }

/// Slots per layer that fit in `free_bytes` with `keep` left free; at most `most`.
inline int64_t slots_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, int64_t most) {
    if (free_bytes <= keep || one_each == 0 || most <= 0) return 0;
    const uint64_t n = (free_bytes - keep) / one_each;
    return n < (uint64_t) most ? (int64_t) n : most;
}

/// Homes per layer that fit in `free_bytes` with `keep` left free and `per_off` more for each of the `most` experts a layer
/// leaves off the card (a prompt's staging of it): h one_each + (most - h) per_off + keep <= free_bytes. A home that
/// takes no more than the staging it spares fits none, as with no room.
inline int64_t homes_beside(uint64_t free_bytes, uint64_t keep, uint64_t one_each, uint64_t per_off, int64_t most) {
    if (most <= 0 || (per_off > 0 && per_off >= one_each)) return 0;
    return slots_beside(free_bytes, keep + (uint64_t) most * per_off, one_each - per_off, most);
}

/// Extra slots per layer beside `per_layer` open ones: what `free_bytes` holds above the tier's own room (`room`) and the
/// reserve (`floor`), within the expert count and the slot cap (`cap` < 0: none).
inline int64_t grow_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t per_layer, int n_expert, int64_t cap) {
    const int64_t limit = cap >= 0 && cap < n_expert ? cap : n_expert;
    return slots_beside(free_bytes, room + floor, one_each, limit - per_layer);
}

/// The bytes of a KV floor held before the tier opens that an arrangement counts free: the floor (`floor_bytes`), at most
/// one whole-context conversation (`one_conv`) and the caches' share of the room the arrangement leaves (`caches`), never
/// the kernel modules' part of that room (`beside` less `modules`). Prompt workspaces cannot live in a floor's pages, so
/// room that holds workspaces alone counts none of it.
inline uint64_t kv_floor_credit(uint64_t floor_bytes, uint64_t one_conv, uint64_t caches, uint64_t beside, uint64_t modules) {
    const uint64_t room = beside > modules ? beside - modules : 0;
    return std::min(std::min(floor_bytes, one_conv), std::min(caches, room));
}

/// Whether a tier of `base` + `ext` slots per layer honours an exact count of `asked` per layer (`asked` <= 0: auto,
/// anything goes). The plan caps its slots at the count, so fewer than it means the card could not hold it.
inline bool holds_exact(int64_t asked, int64_t base, int64_t ext) { return asked <= 0 || base + ext >= asked; }

/// The bytes of slot state a start keeps free beside the tier, `slot` bytes for each of `slots` slots. A tier that learns
/// lends its slots to the state of a slot that starts later, so it keeps one slot's; a frozen tier cannot give anything up
/// afterwards, so it keeps every slot's, or the slots past the first few that fit would all wait.
inline uint64_t slot_state_room(uint64_t slot, int slots, bool frozen) {
    return slot * (uint64_t) (frozen && slots > 1 ? slots : 1);
}

/// Copies-only beside a second card: how many of a layer's `base_n` copy slots take an expert the second card homes.
/// The RAM head (`homes_ram` experts) is held in RAM anyway; the slots past it fill from RAM too, up to `places` RAM
/// places a layer, and never past what the second card homes (`homes_peer`). The start's estimate and the load both
/// count with this, so they agree.
inline int lead_dup_in_layer(int base_n, int homes_ram, int homes_peer, int places) {
    const int upto = base_n < places ? base_n : places;
    const int n = upto - homes_ram;
    return n <= 0 ? 0 : n < homes_peer ? n : homes_peer;
}

/// The most RAM places a layer (from `homes_ram` up to `cap`) whose duplicates fit in `room_bytes`, where
/// `bytes_for(places)` is the bytes of every layer's duplicates at that many places (never less as places grow).
template <class BytesFn>
inline int lead_places_fit(int homes_ram, int cap, uint64_t room_bytes, BytesFn&& bytes_for) {
    int lo = homes_ram, hi = cap > homes_ram ? cap : homes_ram;
    while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        if (bytes_for(mid) <= room_bytes) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

/// The recency stamp of the `put`-th expert (from 0) a seed or a restore places in a layer, in routing order, out of a
/// block of stamps ending at `top`: the first is the newest, so a lend that keeps the newest keeps the hottest, and a
/// take-back that brings the newest first brings the hottest first, before any decode has stamped them.
inline uint64_t seed_stamp(uint64_t top, int64_t put) { return top > (uint64_t) put ? top - (uint64_t) put : 1; }

/// Whether a copy of one expert is kept (by a lend) or brought back (by a take-back) before a copy of another. In a lead
/// tier an expert only RAM homes comes first: without its copy the CPU serves it, while the second card serves a copy the
/// lend lost. Among the same kind the more recently used comes first. A tier with no lead copies has no such expert, and
/// this is only the recency.
inline bool copy_first(bool a_ram_homed, uint64_t a_stamp, bool b_ram_homed, uint64_t b_stamp) {
    return a_ram_homed != b_ram_homed ? a_ram_homed : a_stamp > b_stamp;
}

/// Slots per layer a lent arena opens again with: all `lent` when they fit above the reserve, else what fits above the
/// tier's own room and the reserve.
inline int64_t reclaim_slots(uint64_t free_bytes, uint64_t room, uint64_t floor, uint64_t one_each, int64_t lent) {
    const int64_t whole = slots_beside(free_bytes, floor, one_each, lent);
    return whole == lent ? lent : slots_beside(free_bytes, room + floor, one_each, lent);
}

/// The pinned expert of a layer to give up: the least recently used one not in `busy[0..n_busy)`; ties to the lowest id.
/// `idx[e] >= 0` marks pinned experts, `stamp[e]` the last use. Returns -1 when none qualifies.
inline int pick_victim(const int32_t* idx, const uint64_t* stamp, int n_expert, const int* busy, int n_busy) {
    int best = -1;
    for (int e = 0; e < n_expert; ++e) {
        if (idx[e] < 0) continue;
        bool skip = false;
        for (int i = 0; i < n_busy; ++i) skip = skip || busy[i] == e;
        if (skip) continue;
        if (best < 0 || stamp[e] < stamp[best]) best = e;
    }
    return best;
}

}  // namespace basalt::core::policy
