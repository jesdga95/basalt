#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

inline constexpr float kPeerHeldWeight = 0.35f;   // what an expert a peer holds is worth to the main card, against one nothing holds
inline constexpr float kPromoteMargin = 10.0f;   // extra usage a peer expert needs before moving to the main tier

struct Swap { float gain; int32_t layer, in, out, lout; };

struct SwapRankInput {
    int64_t layers, experts;
    std::span<const float> usage;
    std::span<const int32_t> res, profile, peer;
    std::span<const uint8_t> protected_experts;

    bool on_peer(size_t i) const { return !peer.empty() && peer[i] >= 0; }
    bool reserved(size_t i) const { return !protected_experts.empty() && protected_experts[i]; }
};

// A copy of the tables a ranking read: the ranking holds for as long as they still match it bit for bit.
class SwapRankSnapshot {
public:
    void take(const SwapRankInput& input) {
        layers_ = input.layers;
        experts_ = input.experts;
        usage_.assign(input.usage.begin(), input.usage.end());
        res_.assign(input.res.begin(), input.res.end());
        profile_.assign(input.profile.begin(), input.profile.end());
        peer_.assign(input.peer.begin(), input.peer.end());
        protected_.assign(input.protected_experts.begin(), input.protected_experts.end());
    }

    bool matches(const SwapRankInput& input) const {
        return layers_ == input.layers && experts_ == input.experts && same(usage_, input.usage) &&
               same(res_, input.res) && same(profile_, input.profile) && same(peer_, input.peer) &&
               same(protected_, input.protected_experts);
    }

private:
    int64_t layers_ = -1, experts_ = -1;
    std::vector<float> usage_;
    std::vector<int32_t> res_, profile_, peer_;
    std::vector<uint8_t> protected_;

    template <class T>
    static bool same(const std::vector<T>& a, std::span<const T> b) {
        return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
    }
};

class SwapRanker {
public:
    // The cap covers the base share; saturation counts main pairs, not the once fill.
    bool across(const SwapRankInput& input, size_t base, size_t cap, size_t saturation, std::vector<Swap>& swaps) {
        constexpr float once_bar = 1.0f;
        constexpr size_t once_cap = 16;
        swaps.clear();
        swaps.reserve(std::min(std::max(base, cap), input.usage.size() / 2));
        cand_.clear();
        vict_.clear();
        once_.clear();
        cand_.reserve(input.usage.size());
        vict_.reserve(input.usage.size());
        once_.reserve(input.usage.size());
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) vict_.push_back({u, input.profile[i], l, e});
                else if (u >= 1.5f)
                    cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
                else if (u >= once_bar && !input.on_peer(i)) once_.push_back({u, input.profile[i], l, e});
            }
        }

        const size_t pairs = std::min({cand_.size(), vict_.size(), std::max(cap, saturation)});
        const size_t vict_needed = once_.empty() ? pairs : std::min(vict_.size(), std::max(pairs, base));
        sort_prefix(cand_, pairs, better);
        sort_prefix(vict_, vict_needed, worse);
        // Descending candidates and ascending victims already give nonincreasing gains, in pairing order on ties.
        size_t ranked = 0;
        for (; ranked < pairs; ++ranked) {
            const Entry& c = cand_[ranked];
            const Entry& v = vict_[ranked];
            if (c.usage < v.usage + 1.5f) break;
            if (ranked < cap) swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
        }
        if (swaps.size() < base) {
            // When the base share isn't filled, all the main pairs fit. The once pass takes only the colder
            // victims left just after them, in the same order as the main pass.
            const size_t first = swaps.size();
            const size_t room = std::min({base - first, once_cap, once_.size(), vict_needed - first});
            sort_prefix(once_, room, better);
            for (size_t j = 0; j < room; ++j) {
                const Entry& c = once_[j];
                const Entry& v = vict_[first + j];
                if (!(v.usage < 1.5f - once_bar) || c.usage < v.usage + once_bar) break;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
            }
        }
        return ranked >= saturation;
    }

    bool by_layer(const SwapRankInput& input, float promote_load, size_t cap, size_t saturation,
                  std::vector<Swap>& swaps) {
        swaps.clear();
        swaps.reserve(input.usage.size() / 2);
        layer_cand_.reserve((size_t) input.experts);
        layer_vict_.reserve((size_t) input.experts);
        for (int32_t l = 0; l < input.layers; ++l) {
            layer_cand_.clear();
            layer_vict_.clear();
            const size_t off = (size_t) l * input.experts;
            float margin = kPromoteMargin;
            if (promote_load > 0.0f && !input.peer.empty()) {
                float all = 0.0f, on = 0.0f;
                for (int32_t e = 0; e < input.experts; ++e) {
                    const size_t i = off + e;
                    all += input.usage[i];
                    if (input.res[i] < 0 && input.on_peer(i)) on += input.usage[i];
                }
                if (all > 0.0f && on * 10.0f > promote_load * all) margin = 0.0f;
            }
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) layer_vict_.emplace_back(u, e);
                else if (u >= 2.0f) layer_cand_.emplace_back(input.on_peer(i) ? u - margin : u, e);
            }
            if (layer_cand_.empty() || layer_vict_.empty()) continue;
            // Keep the full sort ranges and comparators: ties in the per-layer path use their sort order.
            std::sort(layer_cand_.begin(), layer_cand_.end(), [](auto& a, auto& b) { return a.first > b.first; });
            const size_t pairs = std::min(layer_cand_.size(), layer_vict_.size());
            std::partial_sort(layer_vict_.begin(), layer_vict_.begin() + (std::ptrdiff_t) pairs, layer_vict_.end(),
                              [](auto& a, auto& b) { return a.first < b.first; });
            for (size_t i = 0; i < pairs; ++i) {
                const auto& c = layer_cand_[i];
                const auto& v = layer_vict_[i];
                if (c.first < v.first + 1.5f) break;
                swaps.push_back({c.first - v.first, l, c.second, v.second, l});
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) { return a.gain > b.gain; });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

    /// Pools of layers whose experts are one size (`pool_of` a layer, `pools` of them): a slot takes any expert of its pool, so
    /// the VRAM follows the layers the text uses most. An expert comes in once it was used `kPoolGain` more than the one it
    /// replaces.
    static constexpr float kPoolGain = 1.0f;
    bool by_pool(const SwapRankInput& input, std::span<const int32_t> pool_of, int pools, size_t cap, size_t saturation,
                 std::vector<Swap>& swaps) {
        swaps.clear();
        pool_cand_.resize((size_t) pools);
        pool_vict_.resize((size_t) pools);
        for (int p = 0; p < pools; ++p) { pool_cand_[(size_t) p].clear(); pool_vict_[(size_t) p].clear(); }
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts, p = (size_t) pool_of[(size_t) l];
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) pool_vict_[p].push_back({u, input.profile[i], l, e});
                else if (u >= kPoolGain) pool_cand_[p].push_back({u, input.profile[i], l, e});
            }
        }
        for (int p = 0; p < pools; ++p) {
            std::vector<Entry>& cand = pool_cand_[(size_t) p];
            std::vector<Entry>& vict = pool_vict_[(size_t) p];
            const size_t pairs = std::min({cand.size(), vict.size(), std::max(cap, saturation)});
            sort_prefix(cand, pairs, better);
            sort_prefix(vict, pairs, worse);
            for (size_t i = 0; i < pairs && cand[i].usage >= vict[i].usage + kPoolGain; ++i)
                swaps.push_back({cand[i].usage - vict[i].usage, cand[i].layer, cand[i].expert, vict[i].expert, vict[i].layer});
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) {
            return a.gain != b.gain ? a.gain > b.gain : std::tie(a.layer, a.in) < std::tie(b.layer, b.in);
        });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

    /// Packs whose experts differ in size inside a layer (EXL3 and STQ v8): a slot only takes an expert that fits it, so a
    /// wanted expert takes the least used slot among those large enough, not the one its rank happens to meet. Of slots used
    /// about as little (`kSizedTight`), it takes the smallest, which leaves the large ones to the experts that need them.
    /// A slot may pass to another layer, as with `across`. `bytes`: each expert's size. `room`: the size of the slot a
    /// resident expert is in (0 when it is in none).
    static constexpr float kSizedGain = 1.5f, kSizedTight = 0.25f;
    bool sized(const SwapRankInput& input, std::span<const uint32_t> bytes, std::span<const uint32_t> room, size_t cap,
               size_t saturation, std::vector<Swap>& swaps) {
        swaps.clear();
        const size_t want = std::max(cap, saturation);
        cand_.clear();
        for (auto& c : rooms_) { c.slots.clear(); c.next = 0; }
        for (int32_t l = 0; l < input.layers; ++l) {
            const size_t off = (size_t) l * input.experts;
            for (int32_t e = 0; e < input.experts; ++e) {
                const size_t i = off + e;
                if (input.reserved(i)) continue;
                const float u = input.usage[i];
                if (input.res[i] >= 0) { if (room[i] > 0) room_class(room[i]).slots.push_back({u, input.profile[i], l, e}); }
                else if (u >= kSizedGain) cand_.push_back({input.on_peer(i) ? u - kPromoteMargin : u, input.profile[i], l, e});
            }
        }
        std::sort(cand_.begin(), cand_.end(), better);
        for (auto& c : rooms_) sort_prefix(c.slots, std::min({c.slots.size(), cand_.size(), want}), worse);
        for (const Entry& c : cand_) {
            if (swaps.size() >= want) break;
            const uint32_t need = bytes[(size_t) c.layer * input.experts + c.expert];
            const auto open = [&](const RoomClass& r) {
                return r.room >= need && r.next < std::min({r.slots.size(), cand_.size(), want});
            };
            float least = 0.0f;
            bool any = false;
            for (const auto& r : rooms_)
                if (open(r) && (!any || r.slots[r.next].usage < least)) { least = r.slots[r.next].usage; any = true; }
            if (!any || c.usage < least + kSizedGain) continue;   // a smaller expert may still find its slot
            for (auto& r : rooms_) {   // ascending rooms: the first one is the smallest
                if (!open(r)) continue;
                const Entry& v = r.slots[r.next];
                if (v.usage > least + kSizedTight || c.usage < v.usage + kSizedGain) continue;
                swaps.push_back({c.usage - v.usage, c.layer, c.expert, v.expert, v.layer});
                ++r.next;
                break;
            }
        }
        std::sort(swaps.begin(), swaps.end(), [](const Swap& a, const Swap& b) {
            return a.gain != b.gain ? a.gain > b.gain : std::tie(a.layer, a.in) < std::tie(b.layer, b.in);
        });
        const bool saturated = swaps.size() >= saturation;
        if (swaps.size() > cap) swaps.resize(cap);
        return saturated;
    }

private:
    struct Entry { float usage; int32_t rank, layer, expert; };
    struct RoomClass { uint32_t room; std::vector<Entry> slots; size_t next; };
    std::vector<RoomClass> rooms_;   // the slots by size, ascending: a pack has a handful of sizes

    RoomClass& room_class(uint32_t room) {
        auto it = std::lower_bound(rooms_.begin(), rooms_.end(), room, [](const RoomClass& c, uint32_t r) { return c.room < r; });
        if (it == rooms_.end() || it->room != room) it = rooms_.insert(it, RoomClass{room, {}, 0});
        return *it;
    }
    std::vector<std::vector<Entry>> pool_cand_, pool_vict_;
    std::vector<Entry> cand_, vict_, once_;
    std::vector<std::pair<float, int32_t>> layer_cand_, layer_vict_;

    static auto key(const Entry& e) { return std::tie(e.rank, e.layer, e.expert); }
    static bool better(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage > b.usage : key(a) < key(b);
    }
    static bool worse(const Entry& a, const Entry& b) {
        return a.usage != b.usage ? a.usage < b.usage : key(a) > key(b);
    }
    template <class Compare>
    static void sort_prefix(std::vector<Entry>& entries, size_t n, Compare compare) {
        if (n == 0) return;
        const auto mid = entries.begin() + (std::ptrdiff_t) n;
        if (mid != entries.end()) std::nth_element(entries.begin(), mid, entries.end(), compare);
        std::sort(entries.begin(), mid, compare);
    }
};

}  // namespace basalt::models::qwen4exp::serve
