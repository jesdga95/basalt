// tests/model/memory_plan_test_helpers.inc - helpers extracted from memory_plan_test.cpp.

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

