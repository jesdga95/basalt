// tests/model/memory_plan_test.cpp - the memory section of --gpu-plan: the largest-context search, the verdict, the JSON
// memory_json builds from a planner's answer, and the multi-card steps every planner shares (plan_split's cut and each
// card's part, plan_peers' deal) over made-up lists of up to 8 cards (a planner of a made-up model here; CPU only).
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"

#include <cstdio>
#include <string>

using namespace basalt::model;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

namespace {

constexpr uint64_t kMiB = 1ull << 20;

// one card of 16 GiB free: 8 GiB of weights, 64 KiB of KV a token in fp16 and half that in fp8, 64 experts of 32 MiB
// that take what the context leaves, 1 GiB kept free
class Planner final : public ModelAdapter {
public:
    const char* arch() const override { return "made-up"; }
    std::string validate(const basalt::GgufFile&) const override { return {}; }
    ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
    TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 1; }
    basalt::program::GpuModes gpu_modes() const override { return {}; }
    TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    KvFormats kv_formats() const override { return {{"fp16"}, {"fp8"}}; }
    void plan_memory(const MemoryAsk& ask, MemoryPlan& p) const override {
        if (ask.cards.empty()) {
            p.reason = "made-up: no card";
            return;
        }
        p.kv = ask.kv;
        p.context = ask.context;
        p.longest = 262144;
        p.experts_total = 64;
        p.experts_total_bytes = 64 * 32 * kMiB;
        CardMemory c;
        c.role = "main";
        c.free = ask.cards[0].free;
        c.total = ask.cards[0].total;
        c.reserve = 1024 * kMiB;
        c.weights = 8192 * kMiB;
        c.kv_per_token = ask.kv == "fp8" ? 32768 : 65536;
        c.kv = c.kv_full = c.kv_per_token * (uint64_t) ask.context;
        const uint64_t need = c.reserve + c.weights + c.kv;
        if (need > c.free) {
            p.why = "needs " + std::to_string(need >> 20) + " MiB";
        } else {
            c.experts = c.experts_full = std::min<int64_t>(64, (int64_t) ((c.free - need) / (32 * kMiB)));
            c.expert_bytes = (uint64_t) c.experts * 32 * kMiB;
        }
        p.host.experts = 64 - c.experts;
        p.host.expert_bytes = (uint64_t) p.host.experts * 32 * kMiB;
        p.cards.push_back(c);
    }
};

MemoryAsk ask(const std::string& kv, int64_t context) {
    MemoryAsk a;
    a.kv = kv;
    a.context = context;
    a.cards.push_back({0, 0, 16384 * kMiB, 16384 * kMiB});
    return a;
}

constexpr uint64_t kGiB = 1ull << 30;

// cards with this much free each (GiB), main first, in gpu-mode `mode`
GpuCards gpu_cards(basalt::program::GpuMode mode, const std::vector<double>& free_gib, std::vector<CardRoom>& rooms) {
    GpuCards c;
    c.mode = mode;
    rooms.clear();
    for (size_t i = 0; i < free_gib.size(); ++i) {
        GpuCards::Card k;
        k.device = (int) i;
        k.index = (int) i;
        k.label = "GPU " + std::to_string(i);
        k.free = (uint64_t) (free_gib[i] * (double) kGiB);
        c.cards.push_back(k);
        rooms.push_back({(int) i, (int) i, k.free, k.free});
    }
    return c;
}

// 64 layers of 1 GiB weights and 64 MiB of cells (128 MiB at the whole context, 1 KiB a token); the main card holds 2 GiB
// past its layers, a later card 512 MiB; each card keeps 1 GiB free
SplitSpec split_bytes(const std::vector<CardRoom>& rooms, SplitKv& kv) {
    SplitSpec s;
    kv = {};
    for (int l = 0; l < 64; ++l) {
        s.layer.push_back(kGiB + 64 * kMiB);
        kv.layer.push_back(64 * kMiB);
        kv.layer_full.push_back(128 * kMiB);
        kv.layer_token.push_back(1024);
    }
    for (size_t i = 0; i < rooms.size(); ++i) {
        s.fixed.push_back(i == 0 ? 2 * kGiB : 512 * kMiB);
        s.room.push_back(rooms[i].free - kGiB);
    }
    kv.fixed.assign(rooms.size(), 0);
    kv.fixed_full.assign(rooms.size(), 0);
    return s;
}

// each card's layers from its KV (64 MiB a layer), in order and all 64 placed; weights and KV make the cut's bytes
bool split_whole(const MemoryPlan& p, const SplitCut& cut, size_t n) {
    if (p.cards.size() != n || cut.first.size() != n || !p.why.empty()) return false;
    uint64_t layers = 0;
    for (size_t i = 0; i < n; ++i) {
        const CardMemory& c = p.cards[i];
        if (c.role != (i == 0 ? "main" : "split") || c.weights + c.kv != cut.need[i] || c.kv_full != 2 * c.kv) return false;
        if (c.kv_per_token != c.kv / (64 * kMiB) * 1024 || c.used() > c.free - kGiB) return false;
        layers += c.kv / (64 * kMiB);
    }
    return layers == 64;
}

// a made-up model that runs only split: plan_split over the asked cards
class SplitPlanner final : public ModelAdapter {
public:
    const char* arch() const override { return "made-up-split"; }
    std::string validate(const basalt::GgufFile&) const override { return {}; }
    ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
    TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 1; }
    basalt::program::GpuModes gpu_modes() const override { return {0, 8, 0}; }
    TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    KvFormats kv_formats() const override { return {{"fp16"}}; }
    void plan_memory(const MemoryAsk& ask, MemoryPlan& p) const override {
        std::vector<double> free;
        for (const CardRoom& r : ask.cards) free.push_back((double) r.free / (double) kGiB);
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Split, free, rooms);
        SplitKv kv;
        p.kv = ask.kv;
        p.context = ask.context;
        p.longest = 8192;
        plan_split(c, ask.cards, split_bytes(ask.cards, kv), kv, p);
    }
};

bool has(const std::string& s, const std::string& part) {
    if (s.find(part) != std::string::npos) return true;
    std::fprintf(stderr, "  missing %s in %s\n", part.c_str(), s.c_str());
    return false;
}

}  // namespace

int main() {
    // the largest multiple of the step that holds, the ends included
    CHECK(largest_context(1024, 262144, 1024, [](int64_t c) { return c <= 50000; }) == 49152);
    CHECK(largest_context(1024, 262144, 1024, [](int64_t) { return true; }) == 262144);
    CHECK(largest_context(1024, 262144, 1024, [](int64_t) { return false; }) == 0);
    CHECK(largest_context(1024, 262144, 1024, [](int64_t c) { return c <= 1024; }) == 1024);

    // the verdict when all experts stay on the cards, some spill at start or at full context, or startup refuses
    {
        MemoryPlan p;
        p.experts_total = 4;
        CardMemory c;
        c.experts = 4;
        c.experts_full = 4;
        p.cards.push_back(c);
        settle(p);
        CHECK(p.verdict == "fits");
        p.cards[0].experts_full = 3;   // the whole context's KV takes one expert's room
        settle(p);
        CHECK(p.verdict == "ram");
        p.cards[0].experts = 3;
        p.cards[0].experts_full = 3;
        settle(p);
        CHECK(p.verdict == "ram");
        p.why = "short";
        settle(p);
        CHECK(p.verdict == "no");
        MemoryPlan dense;   // no experts at all
        dense.cards.push_back(CardMemory{});
        settle(dense);
        CHECK(dense.verdict == "fits");
    }

    const Planner planner;
    // 32768 tokens of fp16: 2 GiB of KV, 5 GiB left for 160 experts' room, all 64 held
    {
        const std::string j = memory_json(planner, ask("fp16", 32768));
        CHECK(has(j, "\"kv\":\"fp16\",\"context\":32768,\"verdict\":\"fits\",\"why\":\"\""));
        CHECK(has(j, "\"experts\":{\"total\":64,\"bytes\":2147483648}"));
        CHECK(has(j, "\"weights\":8589934592,\"kv\":{\"bytes\":2147483648,\"per_token\":65536,\"full\":2147483648}"));
        CHECK(has(j, "\"experts\":{\"count\":64,\"full\":64,\"bytes\":2147483648,\"share\":1.0000}"));
        // fp16: it starts while weights, KV and reserve fit (7 GiB of KV: 114688 tokens), every expert stays while 2 GiB
        // more fit too (81920 tokens); fp8 halves the KV
        CHECK(has(j, "\"largest_context\":{\"fp16\":{\"starts\":114688,\"fits\":81920},\"fp8\":{\"starts\":229376,\"fits\":163840}}"));
    }
    // a context whose KV leaves room for some experts only: it starts with the rest in RAM
    {
        const std::string j = memory_json(planner, ask("fp16", 98304));
        CHECK(has(j, "\"verdict\":\"ram\""));
        CHECK(has(j, "\"host\":{\"experts\":32,\"expert_bytes\":1073741824"));
    }
    // memory a start replaces counted free: half the card held by a running server plans as the free card does, and each
    // card says what it counted, up to its total
    {
        MemoryAsk a = ask("fp16", 32768);
        a.cards[0].free = 8192 * kMiB;
        reclaim(a.cards[0], 8192 * kMiB);
        CHECK(a.cards[0].free == 16384 * kMiB && a.cards[0].reclaimed == 8192 * kMiB);
        const std::string j = memory_json(planner, a);
        CHECK(has(j, "\"verdict\":\"fits\""));
        CHECK(has(j, "\"free\":17179869184,\"total\":17179869184,\"reclaimed\":8589934592,"));
        CHECK(has(j, "\"largest_context\":{\"fp16\":{\"starts\":114688,\"fits\":81920},\"fp8\":{\"starts\":229376,\"fits\":163840}}"));
        CardRoom r{0, 0, 15000 * kMiB, 16384 * kMiB};
        reclaim(r, 4096 * kMiB);
        CHECK(r.free == 16384 * kMiB && r.reclaimed == 1384 * kMiB);
        CHECK(has(memory_json(planner, ask("fp16", 32768)), "\"reclaimed\":0,"));
    }
    // one the card cannot hold: refused, in the planner's words
    {
        const std::string j = memory_json(planner, ask("fp16", 131072));
        CHECK(has(j, "\"verdict\":\"no\",\"why\":\"needs 17408 MiB\""));
    }
    // no plan: null and the reason beside it
    {
        MemoryAsk a = ask("fp16", 4096);
        a.cards.clear();
        CHECK(memory_json(planner, a) == "null,\"memory_reason\":\"made-up: no card\"");
        CHECK(memory_null_json("a \"b\"") == "null,\"memory_reason\":\"a \\\"b\\\"\"");
    }
    // split over 4 cards of 24 GiB: the cut by their free memory gives each about a quarter of the layers
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Split, {24, 24, 24, 24}, rooms);
        SplitKv kv;
        MemoryPlan p;
        const SplitCut cut = plan_split(c, rooms, split_bytes(rooms, kv), kv, p);
        CHECK(split_whole(p, cut, 4));
        for (size_t i = 0; i + 1 < cut.first.size(); ++i) CHECK(cut.first[i + 1] - cut.first[i] >= 14 && cut.first[i + 1] - cut.first[i] <= 18);
    }
    // 8 cards of mixed sizes: a bigger card takes more layers, every card some, nothing past a card's room
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Split, {32, 16, 16, 16, 12, 12, 8, 8}, rooms);
        SplitKv kv;
        MemoryPlan p;
        const SplitCut cut = plan_split(c, rooms, split_bytes(rooms, kv), kv, p);
        CHECK(split_whole(p, cut, 8));
        if (p.cards.size() == 8) CHECK(p.cards[0].kv > p.cards[7].kv && p.cards[7].kv > 0);
    }
    // 4 cards of 8 GiB cannot hold 68 GiB: refused with the cut's words, no card
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Split, {8, 8, 8, 8}, rooms);
        SplitKv kv;
        MemoryPlan p;
        plan_split(c, rooms, split_bytes(rooms, kv), kv, p);
        CHECK(!p.why.empty() && p.cards.empty());
    }
    // through memory_json: 4 cards, each with its role and its place in the cards list
    {
        const SplitPlanner sp;
        MemoryAsk a;
        a.kv = "fp16";
        a.context = 4096;
        for (int i = 0; i < 4; ++i) a.cards.push_back({i, i + 2, 24 * kGiB, 24 * kGiB});
        const std::string j = memory_json(sp, a);
        CHECK(has(j, "\"verdict\":\"fits\""));
        CHECK(has(j, "{\"device\":0,\"visible\":2,\"role\":\"main\""));
        CHECK(has(j, "{\"device\":3,\"visible\":5,\"role\":\"split\""));
    }
    // peer over 4 cards: 2000 experts of 100 MiB dealt over three peers by their free memory, each within its room past
    // what it keeps and the reserve
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Peer, {32, 24, 16, 16}, rooms);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.reserve = 128 * kMiB;
        s.unit.assign(2000, 100 * kMiB);
        const std::vector<uint64_t> keep = {0, kGiB, 512 * kMiB, 512 * kMiB};
        MemoryPlan p;
        plan_peers(c, rooms, s, keep, p);
        CHECK(p.why.empty() && p.cards.size() == 3);
        int64_t held = 0;
        for (size_t i = 0; i < p.cards.size(); ++i) {
            const CardMemory& q = p.cards[i];
            CHECK(q.role == "peer" && q.device == (int) i + 1 && q.runtime == keep[i + 1] && q.experts > 0);
            CHECK(q.used() + q.reserve <= q.free && q.expert_bytes == (uint64_t) q.experts * 100 * kMiB);
            held += q.experts;
        }
        CHECK(held <= 2000);
        if (p.cards.size() == 3) CHECK(p.cards[0].experts > p.cards[2].experts);
    }
    // --peer-reserve-mib 600,4096,600: each peer keeps its own reserve, so the one driving a display holds fewer experts
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Peer, {32, 16, 16, 16}, rooms);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.reserve = 600 * kMiB;
        s.reserves = {600 * kMiB, 4096 * kMiB, 600 * kMiB};
        s.unit.assign(2000, 100 * kMiB);
        MemoryPlan p;
        plan_peers(c, rooms, s, std::vector<uint64_t>(4, 0), p);
        CHECK(p.why.empty() && p.cards.size() == 3);
        for (size_t i = 0; i < p.cards.size(); ++i)
            CHECK(p.cards[i].reserve == s.reserves[i] && p.cards[i].used() + p.cards[i].reserve <= p.cards[i].free);
        if (p.cards.size() == 3) CHECK(p.cards[1].experts < p.cards[0].experts && p.cards[1].experts < p.cards[2].experts);
    }
    // 8 cards, few experts: each of the seven peers takes some, all of them dealt
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Peer, {32, 16, 16, 16, 16, 16, 16, 16}, rooms);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.reserve = 128 * kMiB;
        s.unit.assign(70, 100 * kMiB);
        MemoryPlan p;
        plan_peers(c, rooms, s, std::vector<uint64_t>(8, 0), p);
        int64_t held = 0;
        for (const CardMemory& q : p.cards) held += q.experts;
        CHECK(p.why.empty() && p.cards.size() == 7 && held == 70);
        for (const CardMemory& q : p.cards) CHECK(q.experts == 10);
    }
    // a peer with no room for an expert: refused in the start's words, the cards still listed
    {
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Peer, {32, 16, 16, 0.2}, rooms);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.reserve = 128 * kMiB;
        s.unit.assign(2000, 100 * kMiB);
        MemoryPlan p;
        plan_peers(c, rooms, s, std::vector<uint64_t>(4, 0), p);
        CHECK(p.cards.size() == 3 && has(p.why, "GPU 3"));
    }
    // an expert tier's placement (ExpertTier::open and plan_ext): 10 layers of 64 experts of 4 MiB, 8 routed
    {
        TierAsk t;
        t.blob.assign(10, 4 * kMiB);
        t.n_expert = 64;
        t.top_k = 8;
        t.copies = 512 * kMiB;
        t.homes = 2560 * kMiB;
        t.beside_homes = 1024 * kMiB;
        t.modules = 512 * kMiB;
        t.ram_reserve = 4096 * kMiB;
        t.host_total = 8192 * kMiB;   // places for 98 experts a layer: short of the 64 and the card's homes again, so homes stay
        t.host_available = 16384 * kMiB;
        t.free = 16384 * kMiB;
        TierFit f = plan_tier(t);
        CHECK(f.one_each == 40 * kMiB && f.one_each_ram == 40 * kMiB);
        CHECK(f.main == 64 && f.ram == 0 && f.file == 0 && f.base == 64 && f.start == 64);
        t.free = 4096 * kMiB;   // 1536 MiB past the homes' reserve: 38 homes, the rest in RAM, copies beside them in the short prompt's room
        f = plan_tier(t);
        CHECK(f.main == 38 && f.ram == 26 && f.file == 0);
        CHECK(f.base == 38 && f.start == 38 + (4096 - 38 * 40 - 1024 - 512) / 40);
        t.host_available = 4096 * kMiB + 400 * kMiB;   // RAM for a few places past the reserve: the rest in the file
        f = plan_tier(t);
        CHECK(f.main == 38 && f.ram + f.file == 26 && f.file > 0);
        t.host_total = 1ull << 40;   // a machine with room for every expert twice over: the card holds copies
        t.host_available = 1ull << 40;
        t.free = 2048 * kMiB;
        f = plan_tier(t);
        CHECK(f.main == 0 && f.ram == 64 && f.base == (2048 - 512) / 40 && f.start == f.base);
        t.cap = 16;   // --expert-cache: 16 a layer at most
        f = plan_tier(t);
        CHECK(f.base == 16 && f.start == 16);
        t.cap = -1;
        // a KV floor held before the tier counts free up to the caches' room beside the copies, never the modules' part
        t.caches = 256 * kMiB;
        t.kv_floor = 1024 * kMiB;
        t.kv_floor_one_conv = 1024 * kMiB;
        f = plan_tier(t);
        CHECK(f.base == (2048 - 512) / 40);
        t.copies = 1024 * kMiB;
        f = plan_tier(t);
        CHECK(f.base == (2048 + 256 - 1024) / 40);
        t.free = 1024 * kMiB + 7 * 40 * kMiB - 256 * kMiB;   // 7 copies a layer, fewer than a token's 8: the tier refuses
        CardMemory c;
        c.free = t.free;
        MemoryPlan p;
        plan_tier_card(c, t, 10, "made-up: not enough device memory for the expert tier", p);
        CHECK(p.why == "made-up: not enough device memory for the expert tier" && p.cards.size() == 1 && p.cards[0].experts == 0);
    }
    // gpu-mode peer of an expert tier over a main card and three second cards: each holds a block of layers, every layer's
    // homes the same on every second card, and the main card's tier leaves them to the second cards
    {
        std::vector<CardRoom> rooms;
        const GpuCards gc = gpu_cards(basalt::program::GpuMode::Peer, {6, 8, 8, 8}, rooms);
        TierAsk t;
        t.blob.assign(12, 4 * kMiB);
        t.n_expert = 64;
        t.top_k = 8;
        t.copies = 512 * kMiB;
        t.homes = 2560 * kMiB;
        t.beside_homes = 1024 * kMiB;
        t.modules = 512 * kMiB;
        t.ram_reserve = 4096 * kMiB;
        t.host_total = 8192 * kMiB;
        t.host_available = 16384 * kMiB;
        TierPeers peers;
        peers.cards = &gc;
        peers.rooms = rooms;
        peers.keep = 256 * kMiB;
        peers.reserve = 128 * kMiB;
        CardMemory c;
        c.free = rooms[0].free;
        c.weights = 1024 * kMiB;
        MemoryPlan p;
        p.experts_total = 12 * 64;
        plan_tier_card(c, t, 12, "made-up: not enough device memory for the expert tier", p, &peers);
        CHECK(p.why.empty() && p.cards.size() == 4);
        // the second cards' room holds every expert of their blocks: the main card's slots are copies of theirs
        int64_t on_peers = 0;
        for (size_t i = 1; i < p.cards.size(); ++i) on_peers += p.cards[i].role == "peer" ? p.cards[i].experts : 0;
        CHECK(on_peers == 12 * 64 && p.host.experts == 0);
        CHECK(p.cards[1].experts > 0 && p.cards[2].experts > 0 && p.cards[3].experts > p.cards[1].experts);
        CHECK(p.cards[0].experts == 12 * 64);
        // a reserve a peer: each peer card reports its own and stays within its room past it
        peers.reserves = {128 * kMiB, 6 * kGiB, 128 * kMiB};
        MemoryPlan q;
        q.experts_total = 12 * 64;
        plan_tier_card(c, t, 12, "made-up: not enough device memory for the expert tier", q, &peers);
        CHECK(q.why.empty() && q.cards.size() == 4);
        for (size_t i = 1; i < q.cards.size(); ++i)
            CHECK(q.cards[i].reserve == peers.reserves[i - 1] && q.cards[i].used() + q.cards[i].reserve <= q.cards[i].free);
    }
    if (g_fail == 0) std::printf("memory_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
