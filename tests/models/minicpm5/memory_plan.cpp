#include "models/minicpm5/memory_plan.hpp"

#include <cstdio>
#include <cstdlib>

using namespace basalt;
using namespace basalt::models::minicpm5;

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) {
        std::fprintf(stderr, "MiniCPM5 memory plan: %s\n", why.c_str());
        std::exit(1);
    }
}

void check_plan(const core::ModelFile& file, bool draft) {
    model::MemoryAsk ask;
    ask.file = &file;
    ask.req.paths = {file.path()};
    ask.req.spec = draft ? VerifyRows : 1;
    ask.req.draft = draft;
    ask.host_available = 32ull << 30;
    ask.cards.resize(1);
    auto adapter = make_adapter();
    const auto spec = Model::measure(ask.req, file).spec;
    require(spec.n_layers == Layers - 1 && !spec.profile_layers && !spec.profile_layer_lo,
            "one tier owns all routed layers");
    const int layers = Layers + (draft && file.meta().get("tensors")->get("dspark.fc.weight") ? Stages : 0);
    auto at = [&](int64_t ctx, uint64_t free) {
        ask.cards.front().total = ask.cards.front().free = free;
        ask.context = ctx;
        model::MemoryPlan p;
        adapter->plan_memory(ask, p);
        require(p.reason.empty() && p.cards.size() == 1, "missing card " + p.reason);
        model::settle(p);
        return p;
    };
    for (bool int8 : {false, true}) {
        ask.kv = int8 ? "int8" : "fp16";
        const auto full = at(8192, 64ull << 30);
        const auto& card = full.cards.front();
        const uint64_t stride = layers * (int8 ? 528 : 1024);
        require(card.kv_per_token == stride && card.kv == stride * 8192 && card.kv_full == card.kv, "KV size");
        const uint64_t tables = layers > Layers ? uint64_t(Vocab) * (H + Rank) * sizeof(uint16_t) : 0;
        require(full.host.pinned == sizeof(Staging) + tables, "mapped lookup tables");
        require(card.weights && card.workspace && full.verdict == "fits", "large card placement " + full.why);
        constexpr uint64_t slots = (Layers - 1) * ((Blob + 255) / 256 * 256);
        const uint64_t room = card.used() - card.expert_bytes + card.reserve + (256ull << 20) + slots;
        require(at(8192, room).host.expert_bytes <= uint64_t(Experts - 1) * (Layers - 1) * Blob,
                "GPU expert homes must not be duplicated in RAM");
        require(at(8192, room).verdict == "ram", "minimum tier should fit");
        const auto over = at(8193, room);
        require(over.verdict == "no" && over.why.find("maximum 8192") != std::string::npos, "context boundary " + over.why);
        require(at(8192, room - 1).verdict == "no", "one byte short");
        require(at(MaxContext + 1, 64ull << 30).verdict == "no", "model limit");
    }
    ask.req.expert_cache = (Layers - 1) * Experts;
    ask.reads = std::make_shared<model::PackReads>();
    const auto exact = at(8192, 64ull << 30);
    require(exact.cards.front().experts == (Layers - 1) * Experts, "cache counts only routed layers");
    const auto& card = exact.cards.front();
    require(at(8192, card.used() + card.reserve + (256ull << 20) - 1).verdict == "no", "explicit cache must fit");
    ask.req.expert_cache = Layers - 1;
    ask.req.resident_budget = (Layers - 1) * Blob;
    ask.reads = std::make_shared<model::PackReads>();
    const auto limited = at(8192, 64ull << 30);
    require(limited.cards.front().experts == Layers - 1 && limited.host.expert_bytes <= ask.req.resident_budget,
            "one GPU home and bounded RAM");
    ask.req.resident_budget = 0;
    ask.req.expert_cache = 0;
    ask.reads = std::make_shared<model::PackReads>();
    const auto json = model::memory_json(*adapter, ask);
    require(json.find("\"largest_context\":{\"fp16\":") != std::string::npos &&
                json.find("\"int8\":{\"starts\":") != std::string::npos, "missing KV alternatives");
    // A reserve larger than the device forces the real start down the early refusal path.
    ask.req.vram_reserve_mib = 1 << 20;
    ask.req.max_context = 8192;
    Model loaded;
    core::LoadPlan reads;
    Sessions sessions;
    const auto r = loaded.plan(ask.req, reads, sessions);
    require(r.status == model::Status::Refused && reads.empty() && reads.files().empty() && !loaded.stream && !loaded.tier,
            "start must refuse before allocating or queuing reads");
}
}  // namespace

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : std::getenv("BASALT_MINICPM5_PACK");
    int devices = 0;
    if (!path || !*path || cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    core::ModelFile file;
    std::string err;
    require(file.open(path, err) && file.load_meta(err), err);
    check_plan(file, false);
    check_plan(file, true);
    return 0;
}
