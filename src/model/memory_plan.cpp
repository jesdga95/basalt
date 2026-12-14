// src/model/memory_plan.cpp - the dry run's shared driver: the verdict, the largest contexts and the "memory" JSON.
#include "basalt/model/memory_plan.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::model {

void ModelAdapter::plan_memory(const MemoryAsk& ask, MemoryPlan& out) const {
    (void) ask;
    out.reason = std::string(arch()) + ": this model's start sizes its memory as it allocates, with no dry run";
}

bool MemoryPlan::fits_full() const {
    if (!why.empty()) return false;
    int64_t held = 0;
    for (const CardMemory& c : cards) held += c.experts_full;
    return held >= experts_total;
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
           ",\"reserve\":" + num(c.reserve) + ",\"weights\":" + num(c.weights) + ",\"kv\":{\"bytes\":" + num(c.kv) +
           ",\"per_token\":" + num(c.kv_per_token) + ",\"full\":" + num(c.kv_full) + "},\"workspace\":" + num(c.workspace) +
           ",\"runtime\":" + num(c.runtime) + ",\"vision\":" + num(c.vision) +
           ",\"experts\":{\"count\":" + inum(c.experts) + ",\"full\":" + inum(c.experts_full) + ",\"bytes\":" + num(c.expert_bytes) +
           ",\"share\":" + share + "},\"used\":" + num(c.used()) + "}";
}

std::string plan_json(const MemoryPlan& p) {
    std::string cards;
    for (const CardMemory& c : p.cards) cards += (cards.empty() ? "" : ",") + card_json(c, p.experts_total);
    const HostMemory& h = p.host;
    return "\"kv\":" + quote(p.kv) + ",\"context\":" + inum(p.context) + ",\"verdict\":" + quote(p.verdict) + ",\"why\":" + quote(p.why) +
           ",\"experts\":{\"total\":" + inum(p.experts_total) + ",\"bytes\":" + num(p.experts_total_bytes) + "},\"cards\":[" + cards +
           "],\"host\":{\"experts\":" + inum(h.experts) + ",\"expert_bytes\":" + num(h.expert_bytes) + ",\"ple_mode\":" +
           quote(h.ple_mode) + ",\"ple\":" + num(h.ple) + ",\"pinned\":" + num(h.pinned) + ",\"total\":" + num(h.total()) +
           ",\"available\":" + num(h.available) + "}";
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
        m.reserve = s.reserve;
        m.runtime = i < keep.size() ? keep[i] : 0;
        m.experts = i < d.held.size() ? d.held[i] : 0;
        m.experts_full = m.experts;
        m.expert_bytes = i < d.bytes.size() ? d.bytes[i] : 0;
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
    for (size_t i = 0; i < plan.cards.size() && i < ask.cards.size(); ++i) plan.cards[i].visible = ask.cards[i].visible;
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
