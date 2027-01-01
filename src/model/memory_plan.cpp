// src/model/memory_plan.cpp - the dry run's shared driver: the verdict, the largest contexts and the "memory" JSON.
#include "basalt/model/memory_plan.hpp"

#include <algorithm>

#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include <cstdio>

namespace basalt::model {

void ModelAdapter::plan_memory(const MemoryAsk& ask, MemoryPlan& out) const {
    (void) ask;
    out.reason = std::string(arch()) + ": this model's start sizes its memory as it allocates, with no dry run";
}

void reclaim(CardRoom& r, uint64_t bytes) {
    const uint64_t add = std::min<uint64_t>(bytes, r.total > r.free ? r.total - r.free : 0);
    r.free += add;
    r.reclaimed += add;
}

namespace {

uint64_t add_capped(uint64_t cur, uint64_t add, uint64_t cap) {
    if (cap > 0) return cur >= cap ? cur : cur + std::min<uint64_t>(add, cap - cur);
    return cur > ~uint64_t{0} - add ? ~uint64_t{0} : cur + add;
}

}  // namespace

void reclaim_host(MemoryAsk& ask, uint64_t bytes, uint64_t total) {
    if (bytes == 0) return;
    const uint64_t avail_before = ask.host_available;
    const uint64_t avail_after = add_capped(avail_before, bytes, total);
    const uint64_t added = avail_after - avail_before;
    ask.host_available = avail_after;
    ask.host_reclaimed += added;
    if (ask.host_pinnable.has_value()) {
        const uint64_t cma = avail_before > *ask.host_pinnable ? avail_before - *ask.host_pinnable : 0;
        const uint64_t pin_cap = total > 0 ? (total > cma ? total - cma : 0) : 0;
        *ask.host_pinnable = add_capped(*ask.host_pinnable, added, pin_cap);
    }
}

void reclaim_host(MemoryAsk& ask, const platform::HostMemory& hm, uint64_t bytes, uint64_t total) {
    platform::HostMemory probe = hm;
    const uint64_t avail_before = probe.available;
    reclaim_host(probe, bytes, total);
    const uint64_t added = probe.available > avail_before ? probe.available - avail_before : 0;
    platform::HostMemory applied = hm;
    reclaim_host(applied, added, total);
    ask.host_available = applied.available;
    ask.host_pinnable = applied.pinnable;
    ask.host_reclaimed += added;
}

void reclaim_host(platform::HostMemory& hm, uint64_t bytes, uint64_t total) {
    if (bytes == 0) return;
    if (hm.host_available > 0 || hm.host_pinnable > 0) {
        const uint64_t cma = hm.host_available > hm.host_pinnable ? hm.host_available - hm.host_pinnable : 0;
        const uint64_t pin_cap = total > 0 ? (total > cma ? total - cma : 0) : 0;
        hm.host_available = add_capped(hm.host_available, bytes, total);
        hm.host_pinnable = add_capped(hm.host_pinnable, bytes, pin_cap);
    } else if (hm.available > 0 || hm.pinnable > 0) {
        const uint64_t cma = hm.available > hm.pinnable ? hm.available - hm.pinnable : 0;
        const uint64_t pin_cap = total > 0 ? (total > cma ? total - cma : 0) : 0;
        hm.available = add_capped(hm.available, bytes, total);
        hm.pinnable = add_capped(hm.pinnable, bytes, pin_cap);
    }
    if (hm.physical_available > 0) hm.physical_available = add_capped(hm.physical_available, bytes, total);
    if (hm.commit_available != ~uint64_t{0}) hm.commit_available = add_capped(hm.commit_available, bytes, 0);
    if (hm.cgroup_available != ~uint64_t{0}) {
        const uint64_t cg_cap = hm.cgroup_limit == ~uint64_t{0} ? 0 : hm.cgroup_limit;
        hm.cgroup_available = add_capped(hm.cgroup_available, bytes, cg_cap);
    }
    if (hm.ancestor_available != ~uint64_t{0}) {
        const uint64_t anc_cap = hm.ancestor_limit == ~uint64_t{0} ? 0 : hm.ancestor_limit;
        hm.ancestor_available = add_capped(hm.ancestor_available, bytes, anc_cap);
    }
    if (hm.host_available > 0 || hm.host_pinnable > 0) {
        const uint64_t cap = std::min(hm.cgroup_available, hm.ancestor_available);
        hm.available = std::min(hm.host_available, cap);
        hm.pinnable = std::min(hm.host_pinnable, cap);
    }
}

bool MemoryPlan::fits_full() const {
    // A peer can hold copies of experts on another card while others still run on the CPU.
    if (!why.empty() || host.experts > 0) return false;
    int64_t held = 0;
    for (const CardMemory& c : cards) {
        if (c.sessions > 0 && (cards.size() != 2 || c.experts_full != experts_total)) return false;
        held += c.experts_full;
    }
    return held >= experts_total;
}

std::string plan_kv_floor(int64_t floor, const std::vector<KvFloorAt>& cards, std::vector<KvFloorLaid>& laid) {
    laid.assign(cards.size(), {});
    if (floor == 0) return "";
    std::vector<core::KvFloorCard> rooms;
    for (size_t i = 0; i < cards.size(); ++i) {
        const KvFloorAt& c = cards[i];
        const core::KvFloorPlan& plan = c.shape.plan;
        const uint64_t bytes = plan.bytes(floor);
        laid[i] = {bytes, bytes > c.held ? bytes - c.held : 0, plan.conv ? plan.conv(plan.context) : 0};
        const uint64_t budget = c.budget > c.unmapped ? c.budget - c.unmapped : 0;
        rooms.push_back({c.shape.label, plan, core::kv_floor_room(budget, c.free + c.held, c.shape.after)});
    }
    return core::kv_floor_refusal(floor, rooms);
}

void lay_kv_floor(CardMemory& c, const KvFloorLaid& l, TierAsk* t) {
    c.kv += l.extra;
    c.kv_full = std::max(c.kv_full, c.kv);
    if (t) {
        t->kv_floor = l.bytes;
        t->kv_floor_one_conv = l.one_conv;
    }
}

void settle(MemoryPlan& p) {
    if (!p.why.empty()) {
        p.verdict = "no";
        return;
    }
    int64_t held = 0;
    for (const CardMemory& c : p.cards) held += c.experts;
    p.verdict = held >= p.experts_total && p.fits_full() ? "fits" : "ram";
}

bool plan_offload(MemoryPlan& p, const MemoryAsk& ask, const std::string& role, int device, uint64_t weights,
                  uint64_t workspace, uint64_t reserve) {
    const OffloadRoom* room = nullptr;
    for (const OffloadRoom& r : ask.offloads)
        if (r.device == device) {
            room = &r;
            break;
        }
    if (room == nullptr) {
        if (p.why.empty())
            p.why = "--" + role + "-gpu: GPU " + std::to_string(device) + " has no offload room in this plan";
        return false;
    }
    CardMemory* c = nullptr;
    for (CardMemory& m : p.offload_cards)
        if (m.device == device) {
            c = &m;
            break;
        }
    if (c == nullptr) {
        CardMemory m;
        m.device = device;
        m.visible = room->visible;
        m.role = role;
        m.free = room->free;
        m.total = room->total;
        m.reclaimed = room->reclaimed;
        p.offload_cards.push_back(m);
        c = &p.offload_cards.back();
    } else if (c->role.find(role) == std::string::npos) {
        c->role += "+" + role;
    }
    c->weights += weights;
    c->workspace += workspace;
    c->reserve = std::max(c->reserve, reserve);
    if (c->used() + c->reserve > c->free) {
        if (p.why.empty())
            p.why = "--" + role + "-gpu " + std::to_string(device) + " needs " +
                    std::to_string((c->used() + c->reserve) >> 20) + " MiB, " + std::to_string(c->free >> 20) +
                    " MiB are free on GPU " + std::to_string(device);
        return false;
    }
    return true;
}

TierFit plan_tier(const TierAsk& a) {
    TierFit f;
    for (uint64_t b : a.blob) {
        f.one_each += (b + 255) / 256 * 256;
        f.one_each_ram += b;
    }
    if (f.one_each == 0) return f;
    // ExpertTier::open: the copies and the homes the card holds beside each arrangement's reserve, a held KV floor counted
    // free up to the caches' room
    const auto credit = [&](uint64_t beside) { return core::policy::kv_floor_credit(a.kv_floor, a.kv_floor_one_conv, a.caches, beside, a.modules); };
    const auto slots = [&](uint64_t room, uint64_t keep) { return (int) core::policy::slots_beside(room, keep, f.one_each, a.n_expert); };
    int copies = slots(a.free + credit(a.copies), a.copies + a.vram_floor);
    int main_homes = (int) core::policy::homes_beside(a.free + credit(a.homes), a.homes + a.vram_floor, f.one_each, a.per_off, a.n_expert);
    if (a.cap >= 0) {
        copies = (int) std::min<int64_t>(copies, a.cap);
        main_homes = (int) std::min<int64_t>(main_homes, a.cap);
    }
    // the RAM tier: its places above the reserve and the spare each layer keeps; the machine's room decides homes or copies
    platform::HostMemory avail_hm;
    avail_hm.host_available = avail_hm.host_pinnable = a.host_available;
    avail_hm.cgroup_available = a.cgroup_available;
    avail_hm.cgroup_limit = a.cgroup_limit;
    avail_hm.available = avail_hm.pinnable = std::min(a.host_available, a.cgroup_available);
    const uint64_t plan_extra = core::plan_reserve(a.ram_reserve) - a.ram_reserve;
    const uint64_t usable = platform::ram_usable(avail_hm, a.ram_reserve, true);
    platform::HostMemory phys_hm = avail_hm;   // the same room without the commit bound, for the file cache's keep
    if (a.host_physical > a.host_available) phys_hm.host_available = phys_hm.host_pinnable = a.host_physical;
    phys_hm.available = phys_hm.pinnable = std::min(phys_hm.host_available, a.cgroup_available);
    const uint64_t usable_phys = platform::ram_usable(phys_hm, a.ram_reserve, true);
    uint64_t tier_extra = 0;
    const bool ram_given = a.resident_budget > 0;
    const auto ram_slots = [&] {
        if (a.diag_tier_ram >= 0) return std::min(a.diag_tier_ram, a.n_expert);
        const uint64_t places = core::ram_tier_room(usable, plan_extra + tier_extra, true) / f.one_each_ram;
        const int available = (int) std::min<uint64_t>(places > 0 ? places - 1 : 0, (uint64_t) a.n_expert);
        return ram_given ? (int) core::policy::slots_beside(a.resident_budget, 0, f.one_each_ram, available) : available;
    };
    platform::HostMemory total_hm;
    total_hm.host_available = total_hm.host_pinnable = a.host_total;
    total_hm.cgroup_available = a.cgroup_limit;
    total_hm.cgroup_limit = a.cgroup_limit;
    total_hm.available = total_hm.pinnable = std::min(a.host_total, a.cgroup_limit);
    const uint64_t whole = core::ram_tier_room(total_hm, a.ram_reserve, true, a.host_buffers + plan_extra);
    const uint64_t cap_places = whole / f.one_each_ram;
    const int ram_cap = a.diag_tier_ram >= 0 ? a.diag_tier_ram
                        : ram_given          ? -1
                                             : (int) std::min<uint64_t>(cap_places > 0 ? cap_places - 1 : 0, 1u << 20);
    core::policy::Homes h = core::policy::plan_homes(a.n_expert, main_homes, a.peer_slots, ram_slots(), ram_cap);
    if (h.file > 0 && a.diag_tier_ram < 0) {   // size beside the file cache before applying the resident cap
        core::FileCache cache;
        for (uint64_t b : a.blob) cache.layer_bytes = std::max<uint64_t>(cache.layer_bytes, (uint64_t) a.n_expert * b);
        tier_extra = core::file_cache_keep(usable, usable_phys, plan_extra, true, (uint64_t) (h.ram + h.file + 1) * f.one_each_ram, cache);
        h = core::policy::plan_homes(a.n_expert, main_homes, a.peer_slots, ram_slots(), ram_cap);
    }
    f.room = main_homes;
    f.main = h.main;
    f.peer = h.peer;
    f.ram = h.ram;
    f.file = h.file;
    f.base = h.main > 0 ? h.main : copies;
    if (h.main == 0 && f.base < a.top_k) return f;   // the tier refuses: not enough device memory
    // plan_ext: the slots beside the base arena and a short prompt's reserve, while experts are left to cache
    const uint64_t taken = (uint64_t) f.base * f.one_each;
    const bool ext_source = h.main == 0 || h.peer + h.ram + h.file > 0;
    const int64_t ext = f.base < a.n_expert && ext_source
                            ? core::policy::grow_slots(a.free > taken ? a.free - taken : 0, a.beside_homes + a.modules, a.vram_floor,
                                                       f.one_each, f.base, a.n_expert, a.cap)
                            : 0;
    f.start = f.base + ext;
    return f;
}

TierFit plan_tier_card(CardMemory& c, TierAsk t, int n_layers, const std::string& refusal, MemoryPlan& p, const TierPeers* peers) {
    const uint64_t before = c.weights + c.kv + c.workspace + c.runtime + c.vision;
    t.free = c.free > before ? c.free - before : 0;
    const size_t at = p.cards.size();
    p.cards.push_back(c);
    if (peers != nullptr && peers->rooms.size() > 1) {   // ExpertTier::peer_spec: blocks of layers, one slot of each a unit
        PeerSpec s;
        s.deal = PeerDeal::Blocks;
        for (uint64_t b : t.blob) s.unit.push_back((b + 255) / 256 * 256);
        s.block_most = t.n_expert;
        s.reserve = peers->reserve;
        s.reserves = peers->reserves;
        s.main_holds_all = plan_tier(t).room >= t.n_expert;
        const PeerPlacement d = plan_peers(*peers->cards, peers->rooms, s, std::vector<uint64_t>(peers->rooms.size(), peers->keep), p);
        t.peer_slots = d.homes;
    }
    TierFit f = plan_tier(t);
    if (p.why.empty() && f.main == 0 && f.base < t.top_k) p.why = refusal;
    if (!p.why.empty()) f = {};
    c.experts = f.start * n_layers;
    c.expert_bytes = (uint64_t) f.start * f.one_each;
    // the caches' growth to the whole context, past what the tier's reserve keeps for them, takes the slots past the homes
    const uint64_t grown = c.kv_full > c.kv ? c.kv_full - c.kv : 0;
    const uint64_t grow = grown > t.caches ? grown - t.caches : 0;
    const int64_t give = f.one_each ? (int64_t) ((grow + f.one_each - 1) / f.one_each) : 0;
    c.experts_full = std::max<int64_t>(std::max<int64_t>(f.start - give, f.main), 0) * n_layers;
    p.cards[at] = c;
    const int64_t held = std::min<int64_t>(f.start + f.peer, t.n_expert);
    p.host.experts += std::max<int64_t>(0, (int64_t) t.n_expert - held) * n_layers;
    p.host.expert_bytes += (uint64_t) f.ram * f.one_each_ram;
    return f;
}

int64_t largest_context(int64_t lo, int64_t hi, int64_t step, const std::function<bool(int64_t)>& ok) {
    lo = (lo + step - 1) / step * step;
    hi = hi / step * step;
    if (hi < lo || !ok(lo)) return 0;
    if (ok(hi)) return hi;
    // ok(lo) holds, ok(hi) does not
    while (hi - lo > step) {
        const int64_t mid = (lo + (hi - lo) / 2) / step * step;
        if (mid <= lo || mid >= hi) break;
        (ok(mid) ? lo : hi) = mid;
    }
    return lo;
}

namespace {

std::string quote(const std::string& s) {
    std::string o = "\"";
    for (const char ch : s) {
        const unsigned char c = (unsigned char) ch;
        if (c == '"' || c == '\\') {
            o += '\\';
            o += ch;
        } else if (c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof b, "\\u%04x", c);
            o += b;
        } else {
            o += ch;
        }
    }
    return o + "\"";
}

std::string num(uint64_t v) { return std::to_string((unsigned long long) v); }
std::string inum(int64_t v) { return std::to_string((long long) v); }

std::string card_json(const CardMemory& c, int64_t experts_total) {
    char share[32];
    std::snprintf(share, sizeof share, "%.4f", experts_total > 0 ? (double) c.experts / (double) experts_total : 0.0);
    return "{\"device\":" + inum(c.device) + ",\"visible\":" + inum(c.visible) + ",\"role\":" + quote(c.role) + ",\"free\":" + num(c.free) + ",\"total\":" + num(c.total) +
           ",\"reclaimed\":" + num(c.reclaimed) + ",\"reserve\":" + num(c.reserve) + ",\"weights\":" + num(c.weights) + ",\"kv\":{\"bytes\":" + num(c.kv) +
           ",\"per_token\":" + num(c.kv_per_token) + ",\"full\":" + num(c.kv_full) + "},\"workspace\":" + num(c.workspace) +
           ",\"runtime\":" + num(c.runtime) + ",\"vision\":" + num(c.vision) +
           ",\"experts\":{\"count\":" + inum(c.experts) + ",\"full\":" + inum(c.experts_full) + ",\"bytes\":" + num(c.expert_bytes) +
           ",\"share\":" + share + "},\"used\":" + num(c.used()) + "}";
}

std::string plan_json(const MemoryPlan& p) {
    std::string cards, offload;
    for (const CardMemory& c : p.cards) cards += (cards.empty() ? "" : ",") + card_json(c, p.experts_total);
    for (const CardMemory& c : p.offload_cards) offload += (offload.empty() ? "" : ",") + card_json(c, 0);
    const HostMemory& h = p.host;
    return "\"kv\":" + quote(p.kv) + ",\"context\":" + inum(p.context) + ",\"verdict\":" + quote(p.verdict) + ",\"why\":" + quote(p.why) +
           ",\"experts\":{\"total\":" + inum(p.experts_total) + ",\"bytes\":" + num(p.experts_total_bytes) + "},\"cards\":[" + cards +
           "]" + (offload.empty() ? std::string() : ",\"offload_cards\":[" + offload + "]") +
           ",\"host\":{\"experts\":" + inum(h.experts) + ",\"expert_bytes\":" + num(h.expert_bytes) + ",\"ple_mode\":" +
           quote(h.ple_mode) + ",\"ple\":" + num(h.ple) + ",\"pinned\":" + num(h.pinned) + ",\"pageable\":" + num(h.pageable) + ",\"total\":" + num(h.total()) +
           ",\"available\":" + num(h.available) + ",\"reclaimed\":" + num(h.reclaimed) + "}";
}

// the step the largest contexts are counted in
constexpr int64_t kContextStep = 1024;

}  // namespace

SplitCut plan_split(const GpuCards& c, const std::vector<CardRoom>& rooms, const SplitSpec& s, const SplitKv& kv, MemoryPlan& p) {
    const SplitCut cut = split_cut(c, s);
    if (!cut.error.empty()) {
        p.why = cut.error;
        return cut;
    }
    const int n_layers = (int) s.layer.size();
    for (size_t i = 0; i < cut.first.size() && i < rooms.size(); ++i) {
        CardMemory m;
        m.device = rooms[i].device;
        m.visible = rooms[i].visible;
        m.role = i == 0 ? "main" : "split";
        m.free = rooms[i].free;
        m.total = rooms[i].total;
        const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : n_layers;
        m.kv = i < kv.fixed.size() ? kv.fixed[i] : 0;
        m.kv_full = i < kv.fixed_full.size() ? kv.fixed_full[i] : m.kv;
        for (int l = cut.first[i]; l < end; ++l) {
            const size_t k = (size_t) l;
            m.kv += k < kv.layer.size() ? kv.layer[k] : 0;
            m.kv_full += k < kv.layer_full.size() ? kv.layer_full[k] : 0;
            m.kv_per_token += k < kv.layer_token.size() ? kv.layer_token[k] : 0;
        }
        const uint64_t need = i < cut.need.size() ? cut.need[i] : 0;
        m.weights = need > m.kv ? need - m.kv : 0;
        p.cards.push_back(m);
    }
    return cut;
}

PeerPlacement plan_peers(const GpuCards& c, const std::vector<CardRoom>& rooms, const PeerSpec& s, const std::vector<uint64_t>& keep,
                         MemoryPlan& p) {
    std::vector<uint64_t> room;
    for (size_t i = 0; i < rooms.size(); ++i) {
        const uint64_t k = i < keep.size() ? keep[i] : 0;
        room.push_back(rooms[i].free > k ? rooms[i].free - k : 0);
    }
    std::string error;
    const PeerPlacement d = deal_peers(c, s, room, error);
    for (size_t i = 1; i < rooms.size(); ++i) {
        CardMemory m;
        m.device = rooms[i].device;
        m.visible = rooms[i].visible;
        m.role = "peer";
        m.free = rooms[i].free;
        m.total = rooms[i].total;
        m.reserve = s.reserve_for(i - 1);
        m.runtime = i < keep.size() ? keep[i] : 0;
        m.experts = i < d.held.size() ? d.held[i] : 0;
        m.expert_bytes = i < d.bytes.size() ? d.bytes[i] : 0;
        if (s.deal == PeerDeal::Blocks && i < d.first.size())   // a block deal: its homes in every layer of its block
            for (int l = d.first[i]; l < d.end[i]; ++l) {
                m.experts += d.homes;
                m.expert_bytes += (uint64_t) d.homes * s.unit[(size_t) l];
            }
        m.experts_full = m.experts;
        p.cards.push_back(m);
    }
    if (!error.empty()) p.why = error;
    return d;
}

std::string memory_null_json(const std::string& reason) { return "null,\"memory_reason\":" + quote(reason); }

std::string memory_json(const ModelAdapter& adapter, MemoryAsk ask) {
    MemoryPlan plan;
    adapter.plan_memory(ask, plan);
    if (!plan.reason.empty()) return memory_null_json(plan.reason);
    for (size_t i = 0; i < plan.cards.size() && i < ask.cards.size(); ++i) {
        plan.cards[i].visible = ask.cards[i].visible;
        plan.cards[i].reclaimed = ask.cards[i].reclaimed;
    }
    plan.host.reclaimed = ask.host_reclaimed;
    settle(plan);
    // each KV format's largest contexts, up to the longest the model takes
    std::string largest;
    const KvFormats formats = adapter.kv_formats();
    std::vector<std::string> names;
    for (const KvFormat& f : formats) names.emplace_back(f.name);
    if (names.empty()) names.push_back(ask.kv);
    for (const std::string& kv : names) {
        auto at = [&](int64_t ctx, bool full) {
            MemoryAsk a = ask;
            a.kv = kv;
            a.context = ctx;
            MemoryPlan p;
            adapter.plan_memory(a, p);
            if (!p.reason.empty()) return false;
            settle(p);
            return full ? p.verdict == "fits" : p.verdict != "no";
        };
        const int64_t hi = std::max<int64_t>(plan.longest, kContextStep);
        const int64_t starts = largest_context(kContextStep, hi, kContextStep, [&](int64_t c) { return at(c, false); });
        const int64_t fits = starts > 0 ? largest_context(kContextStep, starts, kContextStep, [&](int64_t c) { return at(c, true); }) : 0;
        largest += (largest.empty() ? "" : ",") + quote(kv) + ":{\"starts\":" + inum(starts) + ",\"fits\":" + inum(fits) + "}";
    }
    return "{" + plan_json(plan) + ",\"largest_context\":{" + largest + "}}";
}

}  // namespace basalt::model
