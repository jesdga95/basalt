// tests/model/memory_plan_test.cpp - the memory section of --gpu-plan: the largest-context search, the verdict, the JSON
// memory_json builds from a planner's answer, and the multi-card steps every planner shares (plan_split's cut and each
// card's part, plan_peers' deal) over made-up lists of up to 8 cards (a planner of a made-up model here; CPU only).
#include "basalt/core/alloc_granule.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/qwen4exp/decode/gdn_split_plan.hpp"
#include "basalt/platform/memory.hpp"
#include "peer_keep.hpp"

#include <algorithm>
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
        p.host.available = ask.host_available;
        p.cards.push_back(c);
    }
};

// the made-up model with its planner reading the pack through the ask's PackReads: the read it counts runs once for
// every plan of a memory_json, and each plan sees the object it filled
class ReadPlanner final : public ModelAdapter {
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
    KvFormats kv_formats() const override { return planner_.kv_formats(); }
    void plan_memory(const MemoryAsk& ask, MemoryPlan& p) const override {
        struct Read {
            int n = 0;
        };
        const Read& r = ask.reads->get<Read>([this](Read& t) { t.n = ++reads; });
        ++plans;
        if (r.n != reads) {
            p.reason = "made-up: another read's object";
            return;
        }
        planner_.plan_memory(ask, p);
    }
    mutable int reads = 0, plans = 0;

private:
    Planner planner_;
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

// a card of 16 GiB free with a KV floor: 1 KiB of K/V a position (a conversation of the 1M context is 1 GiB), the first 64K
// positions of a conversation backed at start, 16 slots, 5 GiB of weights, a GiB reserve, 64 experts of 256 MiB that take what the KV
// leaves (plan_kv_floor, as a planner lays the floor out)
class FloorPlanner final : public ModelAdapter {
public:
    int64_t floor = 0;
    int slots = 16;
    const char* arch() const override { return "made-up"; }
    std::string validate(const basalt::GgufFile&) const override { return {}; }
    ModelDesc describe(const basalt::GgufFile&) const override { return {}; }
    TokenizerSpec tokenizer_spec() const override { return {}; }
    int max_slots() const override { return 4; }
    basalt::program::GpuModes gpu_modes() const override { return {}; }
    TokenNames token_names() const override { return {}; }
    PreTokenizer pretokenizer() const override { return {}; }
    basalt::program::grammar::ToolForm tool_form() const override { return {}; }
    KvFormats kv_formats() const override { return {{"fp16"}}; }
    void plan_memory(const MemoryAsk& ask, MemoryPlan& p) const override {
        p.kv = ask.kv;
        p.context = ask.context;
        p.longest = 1 << 20;
        p.experts_total = 64;
        p.experts_total_bytes = 64 * 256 * kMiB;
        CardMemory c;
        c.role = "main";
        c.free = ask.cards[0].free;
        c.total = ask.cards[0].total;
        c.reserve = 1024 * kMiB;
        c.weights = 5120 * kMiB;
        c.kv_per_token = 1024;
        c.kv_full = c.kv_per_token * (uint64_t) ask.context;
        const uint64_t base = 65536 * 1024;
        c.kv = base;
        const int64_t least = 8;   // experts a token needs
        KvFloorAt fc;
        fc.shape.plan.slots = slots;
        fc.shape.plan.context = ask.context;
        fc.shape.plan.conv = [](int64_t pos) { return (uint64_t) pos * 1024; };
        fc.shape.after = least * 256 * kMiB;   // the experts a token needs open after the floor
        fc.free = c.free - (c.weights + c.reserve + c.kv);
        fc.held = base;
        std::vector<KvFloorLaid> laid;
        p.why = plan_kv_floor(floor, {fc}, laid);
        lay_kv_floor(c, laid[0]);
        const int64_t left = (int64_t) c.free - (int64_t) (c.weights + c.reserve + c.kv);
        c.experts = c.experts_full = std::clamp<int64_t>(left / (int64_t) (256 * kMiB), 0, 64);
        c.expert_bytes = (uint64_t) c.experts * 256 * kMiB;
        p.host.experts = 64 - c.experts;
        p.cards.push_back(c);
    }
};


}  // namespace

int main() {
    // a cudaMalloc's device memory: whole 2 MiB pages past 1 MiB, 512-byte steps of shared pages below
    CHECK(basalt::core::cuda_malloc_bytes(4) == 512 && basalt::core::cuda_malloc_bytes(513) == 1024);
    CHECK(basalt::core::cuda_malloc_bytes(1ull << 20) == 1ull << 20 && basalt::core::cuda_malloc_bytes((1ull << 20) + 1) == 2ull << 20);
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

    // A peer can hold copies of the main card's experts. A short profile leaves unranked experts on the CPU.
    {
        MemoryPlan p;
        p.experts_total = 4;
        p.cards.resize(2);
        p.cards[0].experts = p.cards[0].experts_full = 3;
        p.cards[1].experts = p.cards[1].experts_full = 2;
        p.host.experts = 1;
        settle(p);
        CHECK(!p.fits_full());
        CHECK(p.verdict == "ram");
        p.host.experts = 0;   // one of the peer's slots now holds the fourth expert
        settle(p);
        CHECK(p.fits_full());
        CHECK(p.verdict == "fits");
    }

    const Planner planner;
    // Tensor mode: each card holds a half of every expert, so the counts do not add up across the two.
    {
        MemoryPlan p;
        p.experts_total = 64;
        p.cards.resize(2);
        for (CardMemory& c : p.cards) c.sessions = 2, c.experts_full = 64;
        CHECK(p.fits_full());
        p.cards[1].experts_full = 63;
        CHECK(!p.fits_full());
        p.cards.resize(1);
        CHECK(!p.fits_full());
    }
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
        // host reclaim: adds to host_available and host_pinnable (clamped to total), emits host.reclaimed, and credits HostMemory
        MemoryAsk h = ask("fp16", 32768);
        h.host_available = 12 * kGiB;
        h.host_pinnable = 10 * kGiB;
        reclaim_host(h, 8 * kGiB, 32 * kGiB);
        CHECK(h.host_available == 20 * kGiB && h.host_pinnable == 18 * kGiB && h.host_reclaimed == 8 * kGiB);
        const std::string hj = memory_json(planner, h);
        CHECK(has(hj, "\"available\":21474836480,\"reclaimed\":8589934592}"));
        CHECK(has(memory_json(planner, ask("fp16", 32768)), "\"available\":0,\"reclaimed\":0}"));
        // clamping to total physical RAM and preserving nullopt host_pinnable
        MemoryAsk h2 = ask("fp16", 32768);
        h2.host_available = 28 * kGiB;
        reclaim_host(h2, 10 * kGiB, 32 * kGiB);
        CHECK(h2.host_available == 32 * kGiB && !h2.host_pinnable.has_value() && h2.host_reclaimed == 4 * kGiB);
        // unknown host_total (0): unbounded addition; zero bytes is a no-op
        MemoryAsk h3 = ask("fp16", 32768);
        h3.host_available = 10 * kGiB;
        reclaim_host(h3, 0, 32 * kGiB);
        CHECK(h3.host_available == 10 * kGiB && h3.host_reclaimed == 0);
        reclaim_host(h3, 16 * kGiB, 0);
        CHECK(h3.host_available == 26 * kGiB && h3.host_reclaimed == 16 * kGiB);
        // reclaim_host_memory: preserves CMA gap, clamps cgroup/ancestor ceilings and updates commit-limited readings
        basalt::platform::HostMemory hm;
        hm.host_available = 40 * kGiB;
        hm.host_pinnable = 36 * kGiB;   // 4 GiB CMA
        hm.cgroup_available = 12 * kGiB;
        hm.cgroup_limit = 32 * kGiB;
        hm.available = 12 * kGiB;
        hm.pinnable = 12 * kGiB;
        reclaim_host_memory(hm, 30 * kGiB, 64 * kGiB);
        CHECK(hm.host_available == 64 * kGiB && hm.host_pinnable == 60 * kGiB);
        CHECK(hm.cgroup_available == 32 * kGiB && hm.available == 32 * kGiB && hm.pinnable == 32 * kGiB);
        // CMA larger than MemAvailable (live host_pinnable == 0): reclaim and capacity() must honor cma_total/cma_free
        {
            basalt::platform::HostMemory cma_hm;
            cma_hm.host_available = 10 * kGiB;
            cma_hm.host_pinnable = 0;
            cma_hm.cma_total = 16 * kGiB;
            cma_hm.cma_free = 0;
            cma_hm.available = 10 * kGiB;
            cma_hm.pinnable = 0;
            CHECK(cma_hm.capacity(64 * kGiB).host_pinnable == 48 * kGiB);
            basalt::platform::HostMemory big = cma_hm;
            reclaim_host_memory(big, 50 * kGiB, 64 * kGiB);
            CHECK(big.host_available == 60 * kGiB && big.host_pinnable == 44 * kGiB &&
                  big.available == 60 * kGiB && big.pinnable == 44 * kGiB);
            CHECK(big.capacity(64 * kGiB).host_pinnable == 48 * kGiB);
            MemoryAsk big_ask = ask("fp16", 32768);
            apply_host_reclaim(big_ask, cma_hm, 50 * kGiB, 64 * kGiB);
            CHECK(big_ask.host_available == 60 * kGiB && big_ask.host_pinnable == 44 * kGiB &&
                  big_ask.host_reclaimed == 50 * kGiB && big_ask.host_reclaim_requested == 50 * kGiB);
            basalt::platform::HostMemory small = cma_hm;
            reclaim_host_memory(small, 4 * kGiB, 64 * kGiB);
            CHECK(small.host_available == 14 * kGiB && small.host_pinnable == 0 &&
                  small.available == 14 * kGiB && small.pinnable == 0);
            CHECK(small.capacity(64 * kGiB).host_pinnable == 48 * kGiB);
            MemoryAsk small_ask = ask("fp16", 32768);
            apply_host_reclaim(small_ask, cma_hm, 4 * kGiB, 64 * kGiB);
            CHECK(small_ask.host_available == 14 * kGiB && small_ask.host_pinnable == 0 &&
                  small_ask.host_reclaimed == 4 * kGiB);
            basalt::platform::HostMemory cma_free_dom = cma_hm;
            cma_free_dom.cma_free = 20 * kGiB;
            reclaim_host_memory(cma_free_dom, 50 * kGiB, 64 * kGiB);
            CHECK(cma_free_dom.host_pinnable == 40 * kGiB && cma_free_dom.pinnable == 40 * kGiB);
        }
        // ancestor_available / ancestor_limit ceiling clamps independently of leaf cgroup
        {
            basalt::platform::HostMemory anc;
            anc.host_available = 40 * kGiB;
            anc.host_pinnable = 40 * kGiB;
            anc.cgroup_available = 20 * kGiB;
            anc.cgroup_limit = 32 * kGiB;
            anc.ancestor_available = 18 * kGiB;
            anc.ancestor_limit = 24 * kGiB;
            anc.available = 18 * kGiB;
            anc.pinnable = 18 * kGiB;
            reclaim_host_memory(anc, 30 * kGiB, 64 * kGiB);
            CHECK(anc.host_available == 64 * kGiB && anc.cgroup_available == 32 * kGiB &&
                  anc.ancestor_available == 24 * kGiB && anc.available == 24 * kGiB &&
                  anc.pinnable == 24 * kGiB && anc.shared_room(true) == 24 * kGiB);
        }
        // hm.host_available == 0 fallback branch (plain cgroup and CMA with pinnable == 0)
        {
            basalt::platform::HostMemory fb;
            fb.available = 12 * kGiB;
            fb.pinnable = 12 * kGiB;
            fb.cgroup_available = 10 * kGiB;
            fb.cgroup_limit = 24 * kGiB;
            reclaim_host_memory(fb, 20 * kGiB, 64 * kGiB);
            CHECK(fb.available == 24 * kGiB && fb.pinnable == 24 * kGiB && fb.cgroup_available == 24 * kGiB);
            basalt::platform::HostMemory fb_cma;
            fb_cma.available = 10 * kGiB;
            fb_cma.pinnable = 0;
            fb_cma.cma_total = 16 * kGiB;
            basalt::platform::HostMemory fb_big = fb_cma, fb_small = fb_cma;
            reclaim_host_memory(fb_big, 50 * kGiB, 64 * kGiB);
            CHECK(fb_big.available == 60 * kGiB && fb_big.pinnable == 44 * kGiB);
            reclaim_host_memory(fb_small, 4 * kGiB, 64 * kGiB);
            CHECK(fb_small.available == 14 * kGiB && fb_small.pinnable == 0);
        }
        // split-domain cgroup with high --ram-reserve-mib: adapter apply_host_reclaim preserves raw requested bytes so
        // host domain clamps to phys (128G) while leaf clamps to cgroup_limit (72G), avoiding false SSD spills
        {
            basalt::platform::HostMemory split;
            split.host_available = 40 * kGiB;
            split.host_pinnable = 40 * kGiB;
            split.cgroup_available = 60 * kGiB;
            split.cgroup_limit = 72 * kGiB;
            split.available = 40 * kGiB;
            split.pinnable = 40 * kGiB;
            MemoryAsk sa = ask("fp16", 32768);
            apply_host_reclaim(sa, split, 60 * kGiB, 128 * kGiB);
            CHECK(sa.host_available == 72 * kGiB && sa.host_pinnable == 72 * kGiB &&
                  sa.host_reclaimed == 32 * kGiB && sa.host_reclaim_requested == 60 * kGiB &&
                  sa.host_reclaim_bytes() == 60 * kGiB);
            basalt::platform::HostMemory live = split;
            reclaim_host_memory(live, sa.host_reclaim_bytes(), 128 * kGiB);
            CHECK(live.host_available == 100 * kGiB && live.cgroup_available == 72 * kGiB);
            TierAsk st;
            st.blob.assign(10, 80 * kMiB);   // 800 MiB per slot; 64 experts = 50 GiB
            st.n_expert = 64;
            st.top_k = 8;
            st.copies = 512 * kMiB;
            st.homes = 2560 * kMiB;
            st.beside_homes = 1024 * kMiB;
            st.modules = 512 * kMiB;
            st.free = 4096 * kMiB;
            st.ram_reserve = 32 * kGiB;
            st.host_total = live.capacity(128 * kGiB).shared_room(true);
            st.host_available = live.shared_room(true);
            st.cgroup_available = live.cgroup_available;
            st.cgroup_limit = live.cgroup_limit;
            CHECK(plan_tier(st).file == 0);
            // Regression guard: passing pre-clamped host_reclaimed (32G) amputates host_available to 72G and spills
            basalt::platform::HostMemory truncated = split;
            reclaim_host_memory(truncated, sa.host_reclaimed, 128 * kGiB);
            st.host_available = truncated.shared_room(true);
            st.cgroup_available = truncated.cgroup_available;
            CHECK(plan_tier(st).file > 0);
        }
        // commit-limited HostMemory (Windows)
        basalt::platform::HostMemory win = basalt::platform::commit_limited_memory(40 * kGiB, 16 * kGiB);
        reclaim_host_memory(win, 12 * kGiB, 64 * kGiB);
        CHECK(win.available == 28 * kGiB && win.pinnable == 28 * kGiB && win.physical().available == 52 * kGiB);
        // plan_tier sees reclaimed host RAM when sizing RAM homes
        TierAsk tight;
        tight.blob = {64 * kMiB, 64 * kMiB};
        tight.n_expert = 64;
        tight.free = 2 * kGiB;
        tight.copies = 256 * kMiB;
        tight.homes = 256 * kMiB;
        tight.beside_homes = 256 * kMiB;
        tight.ram_reserve = 2 * kGiB;
        tight.host_total = 32 * kGiB;
        tight.host_available = 4 * kGiB;
        const TierFit before_reclaim = plan_tier(tight);
        basalt::platform::HostMemory tier_hm;
        tier_hm.host_available = tier_hm.host_pinnable = tier_hm.available = tier_hm.pinnable = tight.host_available;
        reclaim_host_memory(tier_hm, 16 * kGiB, tight.host_total);
        tight.host_available = tier_hm.shared_room(true);
        const TierFit after_reclaim = plan_tier(tight);
        CHECK(before_reclaim.ram == 0 && after_reclaim.ram == 64 && after_reclaim.file == 0);
    }
    // the planner reads its pack once for the asked plan and every plan of the largest-context search, and the answer is
    // the one it gives reading for each; a new ask reads again
    {
        const ReadPlanner rp;
        const std::string j = memory_json(rp, ask("fp16", 32768));
        CHECK(j == memory_json(planner, ask("fp16", 32768)));
        CHECK(rp.reads == 1 && rp.plans > 2);
        CHECK(memory_json(rp, ask("fp16", 98304)) == memory_json(planner, ask("fp16", 98304)) && rp.reads == 2);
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
    // #2941: the plan's peer keep is the start's keep sizing over the same terms - the mappings locked after the cache
    // and the first peer's split and prompt rows beside the tier's own loads - so a deal over the start's measured
    // figure and over the plan's idle figure hold the same experts; the keep that left the mappings and the split rows
    // out dealt more than the start's room holds
    {
        using basalt::core::verify_detail::gdn_keep_heads;
        using basalt::core::verify_detail::gdn_stream_saving;
        using basalt::core::verify_detail::gdn_peer_cc_supported;
        const basalt::core::ModelGeometry g;
        CHECK(gdn_keep_heads(g, 600e9, 400e9) == 10);
        CHECK(gdn_keep_heads(g, 1000e9, 100e9) == 0);
        CHECK(gdn_stream_saving(1e6, 600e9, 400e9, 1) > 0.0);
        CHECK(gdn_stream_saving(1e6, 600e9, 400e9, 8) < 0.0);
        // the GDN split only on a peer of this build's compute capability
        CHECK(gdn_peer_cc_supported(basalt::core::kCudaCCMajor, basalt::core::kCudaCCMinor));
        CHECK(!gdn_peer_cc_supported(8, 9) && !gdn_peer_cc_supported(8, 6) && !gdn_peer_cc_supported(8, 0));
        CHECK(!gdn_peer_cc_supported(0, 0));
        // compiled peer cubins follow PEER_ADA / PEER_AMPERE build options
        CHECK(basalt::core::cuda_cc_peer_compiled(basalt::core::kCudaCCMajor, basalt::core::kCudaCCMinor));
        CHECK(!basalt::core::cuda_cc_peer_compiled(7, 5) && !basalt::core::cuda_cc_peer_compiled(0, 0));
#ifdef BASALT_PEER_ADA
        CHECK(basalt::core::cuda_cc_peer_compiled(8, 9));
#else
        CHECK(!basalt::core::cuda_cc_peer_compiled(8, 9));
#endif
#ifdef BASALT_PEER_AMPERE
        CHECK(basalt::core::cuda_cc_peer_compiled(8, 6) && basalt::core::cuda_cc_peer_compiled(8, 0));
#else
        CHECK(!basalt::core::cuda_cc_peer_compiled(8, 6) && !basalt::core::cuda_cc_peer_compiled(8, 0));
#endif
        constexpr uint64_t kTier = 512 * kMiB, kPin = 640 * kMiB, kSplit = 300 * kMiB, kPrompt = 200 * kMiB;
        using basalt::models::qwen4exp::engine_local::peer_keep_bytes;
        using basalt::models::qwen4exp::engine_local::PeerKeep;
        // the start's keep: its figure is measured after the tier loads, so the tier's term is 0
        const uint64_t start_keep = peer_keep_bytes(PeerKeep{0, kPin, kSplit, kPrompt}, true);
        CHECK(start_keep == ((kPin + kSplit + kPrompt + kMiB - 1) / kMiB) * kMiB);
        // the plan's keep over the idle figure: the same terms plus the tier's own loads
        const uint64_t plan_keep = peer_keep_bytes(PeerKeep{kTier, kPin, kSplit, kPrompt}, true);
        CHECK(plan_keep == start_keep + kTier);
        // a peer after the first: the mappings alone
        CHECK(peer_keep_bytes(PeerKeep{0, kPin, kSplit, kPrompt}, false) == ((kPin + kMiB - 1) / kMiB) * kMiB);
        // 300 experts of 32 MiB over a 10 GiB peer: the plan over the idle figure and the start over its measured
        // figure leave the same room and deal the same; the pre-fix keep (the tier's loads and the prompt rows alone)
        // deals more than the start's room holds
        std::vector<CardRoom> rooms;
        const GpuCards c = gpu_cards(basalt::program::GpuMode::Peer, {32, 10}, rooms);
        PeerSpec s;
        s.deal = PeerDeal::Experts;
        s.reserve = 128 * kMiB;
        s.unit.assign(300, 32 * kMiB);
        MemoryPlan p_plan, p_start, p_pre;
        plan_peers(c, rooms, s, {0, plan_keep}, p_plan);
        std::vector<CardRoom> measured = rooms;
        measured[1].free -= kTier;
        plan_peers(c, measured, s, {0, start_keep}, p_start);
        plan_peers(c, rooms, s, {0, kTier + kPrompt}, p_pre);
        CHECK(p_plan.why.empty() && p_start.why.empty() && p_pre.why.empty());
        CHECK(p_plan.cards.size() == 1 && p_start.cards.size() == 1 && p_pre.cards.size() == 1);
        CHECK(p_plan.cards[0].runtime == plan_keep);
        const int64_t held_plan = p_plan.cards[0].experts, held_start = p_start.cards[0].experts,
                      held_pre = p_pre.cards[0].experts;
        CHECK(held_plan == held_start);
        CHECK(held_pre > held_start);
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
        // An explicit budget limits whole RAM slots. Copies need every expert the peers leave.
        TierAsk limited = t;
        limited.free = 4096 * kMiB;
        const uint64_t unit = f.one_each_ram;
        limited.resident_budget = unit - 1;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.ram == 0 && f.file == 26);
        limited.resident_budget = 3 * unit - 1;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.ram == 2 && f.file == 24);
        limited.resident_budget = 3 * unit;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.ram == 3 && f.file == 23);
        limited.peer_slots = 4;
        limited.resident_budget = 60 * unit - 1;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 22 && f.file == 0);
        limited.resident_budget = 60 * unit;
        f = plan_tier(limited);
        CHECK(f.main == 0 && f.peer == 4 && f.ram == 60 && f.file == 0);
        // With 6 GiB above both reserves a 1 GiB tier leaves the cache enough room. A 3 GiB tier must
        // yield to its 4 GiB floor, just as automatic sizing does.
        TierAsk spill = limited;
        spill.n_expert = 512;
        spill.host_total = 32 * kGiB;
        spill.host_available = 12 * kGiB;
        spill.resident_budget = kGiB;
        f = plan_tier(spill);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 25 && f.file == 445);
        spill.resident_budget = 3 * kGiB;
        f = plan_tier(spill);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 48 && f.file == 422);
        spill.resident_budget = 0;
        f = plan_tier(spill);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 48 && f.file == 422);
        // The 2 GiB above the commit limit covers half the floor, leaving 4 GiB for the tier and pins.
        spill.host_physical = 14 * kGiB;
        spill.resident_budget = 4 * kGiB;
        f = plan_tier(spill);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 98 && f.file == 372);
        // The byte cap cannot reclaim the post-plan reserve, even with more physical than committable RAM.
        limited.host_physical = t.host_available;
        limited.host_available = limited.ram_reserve + 2 * kGiB;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 0 && f.file == 22);
        // After pin tracking, nine places fit in another 400 MiB, one of them the spare.
        limited.host_available += 400 * kMiB;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 8 && f.file == 14);
        // The cache can use physical RAM beyond the commit limit, but not beyond the cgroup. With 800 MiB
        // free above its reserves, keep only the shortfall on 23 places (about 142 MiB), not the full floor.
        limited.host_available = t.host_available;
        limited.cgroup_available = 4 * kGiB + 800 * kMiB;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 15 && f.file == 7);
        limited.cgroup_available = 4 * kGiB + 400 * kMiB;
        f = plan_tier(limited);
        CHECK(f.main == 38 && f.peer == 4 && f.ram == 0 && f.file == 22);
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
    // homes beside a prompt's staging of the experts they leave off the card (TierAsk::per_off, ExpertTier::Reserve::per_off):
    // h x 40 MiB and 8 MiB for each of the other 64 - h, beside the homes' 1000 MiB: room for 15 homes in 2000 MiB
    {
        TierAsk t;
        t.blob.assign(10, 4 * kMiB);
        t.n_expert = 64;
        t.top_k = 8;
        t.copies = 512 * kMiB;
        t.homes = 1000 * kMiB;
        t.beside_homes = 500 * kMiB;
        t.modules = 100 * kMiB;
        t.per_off = 8 * kMiB;
        t.ram_reserve = 4096 * kMiB;
        t.host_total = 1ull << 40;
        t.host_available = 1ull << 40;
        t.free = 2000 * kMiB;
        CHECK(plan_tier(t).room == 15);   // the homes the card has room for (RAM holding every expert leaves it copies)
        t.per_off = 0;   // none: the homes alone beside their reserve
        CHECK(plan_tier(t).room == 25);
    }
    // cgroup limit with a large host --ram-reserve-mib: 115 GiB host, 72 GiB cgroup, 32 GiB reserve keeps all cold
    // experts in RAM (f.file == 0); a tight 40 GiB host with the same 72 GiB cgroup spills to file
    {
        TierAsk t;
        t.blob.assign(10, 80 * kMiB);   // 800 MiB per slot across 10 layers; 64 experts = 50 GiB
        t.n_expert = 64;
        t.top_k = 8;
        t.copies = 512 * kMiB;
        t.homes = 2560 * kMiB;
        t.beside_homes = 1024 * kMiB;
        t.modules = 512 * kMiB;
        t.free = 4096 * kMiB;
        t.ram_reserve = 32 * kGiB;
        t.host_total = 128 * kGiB;
        t.host_available = 115 * kGiB;
        t.cgroup_available = 72 * kGiB;
        t.cgroup_limit = 72 * kGiB;
        TierFit f = plan_tier(t);
        CHECK(f.file == 0 && f.ram > 0);
        t.host_available = 40 * kGiB;
        f = plan_tier(t);
        CHECK(f.file > 0);
    }
    // plan_reserve(): non-zero ram_reserve leaves kPostPlanHostBytes (2 GiB) free beside the reserve; 0 leaves nothing
    {
        TierAsk t;
        t.blob.assign(10, 4 * kMiB);   // 40 MiB a layer-place
        t.n_expert = 64;
        t.top_k = 8;
        t.copies = 512 * kMiB;
        t.homes = 2560 * kMiB;
        t.beside_homes = 1024 * kMiB;
        t.modules = 512 * kMiB;
        t.free = 4096 * kMiB;   // 38 homes on card, 26 off-card
        t.ram_reserve = 2 * kGiB;
        t.host_total = 16 * kGiB;
        t.host_available = 4 * kGiB;   // reserve (2 GiB) + kPostPlanHostBytes (2 GiB): no RAM places left
        TierFit f = plan_tier(t);
        CHECK(f.ram == 0 && f.main == 38 && f.file == 26);   // no place free now: the homes keep what they hold off the file
        t.host_available = 7 * kGiB;   // 3 GiB past plan_reserve(2 GiB): holds all 64 experts (2.56 GiB) + spare
        f = plan_tier(t);
        CHECK(f.ram == 64 && f.file == 0);
        t.ram_reserve = 0;   // guard off: plan_reserve(0) == 0, full 4 GiB available
        t.host_available = 4 * kGiB;
        f = plan_tier(t);
        CHECK(f.ram == 64 && f.file == 0);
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
    // the KV floor (--kv-pool): "on" backs what the start backs; "full" the slots' whole contexts; N tokens whole conversations
    // and the rest in one; a floor the card cannot hold is refused as the start refuses it, with the count that fits
    {
        FloorPlanner m;
        const uint64_t base = 64ull * 1024 * kMiB / 1024;   // 64K positions of 1 KiB
        const auto json = [&](int64_t floor, int64_t context) {
            m.floor = floor;
            return memory_json(m, ask("fp16", context));
        };
        const std::string on = json(0, 1 << 20);
        CHECK(has(on, "\"kv\":{\"bytes\":" + std::to_string(base)) && has(on, "\"verdict\":\"ram\""));
        // full: 16 conversations of the whole 1M context, 16 GiB, past what the card has: refused
        const std::string full = json(basalt::core::kKvFloorFull, 1 << 20);
        CHECK(has(full, "\"verdict\":\"no\"") && has(full, "--kv-pool full (16x1048576) needs 16384 MiB of KV"));
        CHECK(has(full, "limit is --kv-pool "));
        // a shorter context: the floor of 16 x 256K is 4 GiB of KV, the card holds it and the experts take what is left
        const std::string small = json(basalt::core::kKvFloorFull, 262144);
        CHECK(has(small, "\"kv\":{\"bytes\":" + std::to_string(4096 * kMiB)) && small.find("\"verdict\":\"no\"") == std::string::npos);
        CHECK(has(small, "\"experts\":{\"count\":24,") && has(on, "\"experts\":{\"count\":39,"));   // (16 - 5 - 1 - 4) GiB, and 64 MiB of KV
        CHECK(has(small, "\"full\":4294967296"));
        // N tokens: 300000 is one whole 262144-token conversation and 37856 positions of the next
        const std::string n = json(300000, 262144);
        CHECK(has(n, "\"kv\":{\"bytes\":" + std::to_string((262144ull + 37856ull) * 1024)));
        // N within what the start backs adds nothing; N past every slot is full
        CHECK(has(json(1000, 262144), "\"kv\":{\"bytes\":" + std::to_string(base)));
        CHECK(has(json(5000000, 262144), "\"kv\":{\"bytes\":" + std::to_string(4096 * kMiB)));
        // the limit a refusal names starts: full does not fit at 1M, its count of tokens does
        m.floor = basalt::core::kKvFloorFull;
        MemoryPlan p;
        m.plan_memory(ask("fp16", 1 << 20), p);
        const size_t at = p.why.find("limit is --kv-pool ");
        CHECK(at != std::string::npos);
        const int64_t fits = at == std::string::npos ? 0 : std::stoll(p.why.substr(at + 19));
        CHECK(fits > 0 && fits < 16ll << 20);
        MemoryPlan q;
        m.floor = fits;
        m.plan_memory(ask("fp16", 1 << 20), q);
        CHECK(q.why.empty());
        m.floor = fits + 1;
        MemoryPlan r;
        m.plan_memory(ask("fp16", 1 << 20), r);
        CHECK(!r.why.empty());
    }
    // plan_kv_floor and lay_kv_floor, the pieces every planner lays its floor with: the room is the budget less what the
    // slots take from it beside the floor, or the free memory and the pages held less what opens after; each card is laid
    // out, the pages the start holds already counted once
    {
        const auto conv = [](int64_t pos) { return (uint64_t) pos * 1024; };
        KvFloorAt a, b;
        a.shape = {"CUDA0", {4, 65536, conv}, 0};
        b.shape = {"CUDA1", {4, 65536, conv}, 512 * kMiB};
        a.free = b.free = 1024 * kMiB;
        a.held = 16 * kMiB;
        std::vector<KvFloorLaid> laid;
        CHECK(plan_kv_floor(0, {a, b}, laid).empty() && laid.size() == 2 && laid[0].bytes == 0 && laid[0].extra == 0);
        CHECK(plan_kv_floor(basalt::core::kKvFloorFull, {a, b}, laid).empty());   // 256 MiB each
        CHECK(laid[0].bytes == 256 * kMiB && laid[0].extra == 240 * kMiB && laid[1].extra == 256 * kMiB && laid[0].one_conv == 64 * kMiB);
        CardMemory c;
        c.kv = 16 * kMiB;
        TierAsk t;
        lay_kv_floor(c, laid[0], &t);
        CHECK(c.kv == 256 * kMiB && c.kv_full == 256 * kMiB && t.kv_floor == 256 * kMiB && t.kv_floor_one_conv == 64 * kMiB);
        b.free = 600 * kMiB;   // 88 MiB beside the 512 MiB that open after: the second card is named, with its count
        const std::string e = plan_kv_floor(basalt::core::kKvFloorFull, {a, b}, laid);
        CHECK(has(e, "CUDA1: --kv-pool full (4x65536) needs 256 MiB of KV, 88 MiB available") && !has(e, "CUDA0:"));
        b.free = 1024 * kMiB;
        a.budget = 200 * kMiB;
        a.unmapped = 8 * kMiB;   // the slots' buffers out of the budget: 192 MiB for the floor
        CHECK(has(plan_kv_floor(basalt::core::kKvFloorFull, {a, b}, laid), "CUDA0: --kv-pool full (4x65536) needs 256 MiB of KV, 192 MiB available"));
        CHECK(plan_kv_floor(192 * 1024, {a, b}, laid).empty() && !plan_kv_floor(192 * 1024 + 1, {a, b}, laid).empty());
    }
    if (g_fail == 0) std::printf("memory_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
