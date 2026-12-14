// tests/model/memory_plan_test.cpp - the memory section of --gpu-plan: the largest-context search, the verdict, and the
// JSON memory_json builds from a planner's answer (a planner of a made-up model here; CPU only).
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
    if (g_fail == 0) std::printf("memory_plan_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}
