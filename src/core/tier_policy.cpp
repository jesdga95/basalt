// src/core/tier_policy.cpp - where the experts live: the splits, the homes and the caps of the tiers (tier_policy.hpp).
#include "basalt/core/tier_policy.hpp"

namespace basalt::core::policy {

Homes plan_homes(int n_expert, int main_slots, int peer_slots, int ram_slots, int ram_cap) {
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

uint64_t scale_share(uint64_t total, uint64_t part, uint64_t whole) {
    if (total == 0 || part == 0 || whole == 0) return 0;
    if (part >= whole) return total;
    if (part <= UINT64_MAX / total) return (total * part) / whole;
    const uint64_t a0 = total & 0xffffffffull, a1 = total >> 32;
    const uint64_t b0 = part & 0xffffffffull, b1 = part >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    uint64_t lo = (p00 & 0xffffffffull) | (mid << 32);
    uint64_t q = 0;
    for (int i = 0; i < 64; ++i) {
        const bool carry = (hi >> 63) != 0;
        hi = (hi << 1) | (lo >> 63);
        lo <<= 1;
        q <<= 1;
        if (carry || hi >= whole) {
            hi -= whole;
            q |= 1;
        }
    }
    return q < total ? q : total;
}

std::vector<uint64_t> split_ram_budgets(const std::vector<SplitRamStage>& stages, uint64_t total_ram_bytes) {
    const size_t n = stages.size();
    std::vector<uint64_t> out(n, 0);
    if (n == 0 || total_ram_bytes == 0) return out;
    std::vector<uint64_t> floor_b(n, 0);
    uint64_t floor_sum = 0;
    for (size_t i = 0; i < n; ++i) {
        if (stages[i].demand_bytes == 0 || stages[i].one_each_ram == 0) continue;
        const uint64_t two = stages[i].one_each_ram <= UINT64_MAX / 2 ? 2 * stages[i].one_each_ram : UINT64_MAX;
        floor_b[i] = std::min(stages[i].demand_bytes, two);
        if (floor_b[i] > total_ram_bytes - floor_sum) {
            std::fill(floor_b.begin(), floor_b.end(), 0);
            floor_sum = 0;
            break;
        }
        floor_sum += floor_b[i];
    }
    const uint64_t rem_budget = total_ram_bytes - floor_sum;
    std::vector<uint64_t> rem_need(n, 0);
    uint64_t total_rem_need = 0;
    size_t last_active = n;
    for (size_t i = 0; i < n; ++i) {
        rem_need[i] = stages[i].demand_bytes - floor_b[i];
        if (rem_need[i] > 0) {
            last_active = i;
            total_rem_need = rem_need[i] > UINT64_MAX - total_rem_need ? UINT64_MAX : total_rem_need + rem_need[i];
        }
    }
    uint64_t left = rem_budget;
    // When every stage fits, the per-stage cap below returns its exact demand.
    for (size_t i = 0; i < n; ++i) {
        out[i] = floor_b[i];
        if (rem_need[i] == 0) continue;
        const uint64_t add = i == last_active
                                 ? std::min(left, rem_need[i])
                                 : std::min(scale_share(rem_budget, rem_need[i], total_rem_need),
                                            std::min(left, rem_need[i]));
        out[i] += add;
        left -= add;
    }
    for (size_t i = 0; i < n && left > 0; ++i) {
        const uint64_t room = stages[i].demand_bytes - out[i];
        if (room == 0) continue;
        const uint64_t extra = std::min(left, room);
        out[i] += extra;
        left -= extra;
    }
    return out;
}

uint64_t v8_cap_places(int n_expert, int main_homes, int peer_slots, uint64_t slice_room,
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

int unified_file_cache_slots(int n_expert, int main_homes, int peer_slots, int top_k) {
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

int unified_carve_homes(uint64_t host_avail, int main_homes, uint64_t one_each_gpu, uint64_t one_each_ram,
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

PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room,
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

PeerBlocks split_by_bytes(const std::vector<uint64_t>& layer_bytes, const std::vector<uint64_t>& room, uint64_t reserve,
                          int n_expert, int& homes) {
    return split_by_bytes(layer_bytes, room, std::vector<uint64_t>(room.size(), reserve), n_expert, homes);
}

PeerSplit split_homes(const std::vector<int>& per, const std::vector<double>& weight) {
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

int compact_peer_slots(const PeerBlocks& blocks, const std::vector<std::vector<uint64_t>>& ranked_bytes,
                       const std::vector<int>& rank_offset, const std::vector<uint64_t>& room,
                       const std::vector<uint64_t>& reserve, int n_expert, uint64_t read_past) {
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

std::vector<int64_t> layer_slots(int64_t per_layer, const std::vector<float>& weights, int64_t lo, int64_t hi) {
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

}  // namespace basalt::core::policy
