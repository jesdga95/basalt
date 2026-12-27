// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t MiB = 1ull << 20;
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB, container = ~uint64_t{0};
bool have_vmm = true;
bool unified = false;
uint64_t proxy = 0;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    h.cgroup_available = container;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
uint64_t ram_budget(bool*, bool) { std::abort(); }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t bytes) { return bytes; }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// Only the single-card verify proxy is enabled by the reserve tests. Neither path drafts.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { return proxy; }
size_t mx_vhead_scratch_bytes() { return 0; }
bool mx_vhead_supported(int, int, int) { return proxy != 0; }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { return {}; }
std::vector<float> tp_layer_slot_weights(int) { return {}; }
uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t, int, int, int) { return floor; }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { return 0; }

bool open_pack(const std::string& path, Pack& p, std::string&) {
    if (path == "embedding") {
        p.tensors["token_embd"].bytes = 1536 * MiB;
        p.geo.vision = true;
        p.geo.n_embd = 4096;
        p.geo.v_width = 1024;
        p.geo.v_ff = 4096;
        p.geo.v_layers = 2;
    } else if (path == "vision") {
        p.geo.vision = true;
        p.geo.v_width = 1024;
        p.geo.v_ff = 4096;
        p.geo.v_patch = 16;
        p.geo.v_layers = 4;
    }
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.n_latent = 768;
    p.geo.context_length = 262144;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
    if (path == "vision" || path == "routed") p.tensors["token_embd"].bytes = GiB;
    for (int i = 0; i < 8; ++i) {
        p.geo.blocks.push_back({i, i, Kind::Sdsa, -1});
        const std::string prefix = "blk." + std::to_string(i) + ".";
        for (const char* name : {"attn_norm", "attn_read", "attn_write", "attn_retain", "attn_qkv", "attn_out",
                                 "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
            p.tensors[prefix + name].bytes = 4096;
    }
    return true;
}

void device_limits(const model::LoadRequest& req, StartMemory& mem) {
    mem.unified = unified;
    if (have_vmm) mem.gran = 2 * MiB;
    if (req.kv_host_vmm) mem.host_gran = mem.gran;
}
uint64_t slot_bytes(const Geometry&, bool, int rows) { return (rows == kSoloRows ? 351 : 319) * MiB + kSlotGraphs; }
uint64_t cell_bytes(const Geometry&, KvFmt, bool) { return 5376; }
uint64_t batch_bytes(const Geometry&, int rows, int, int64_t, bool, bool, bool) { return (rows ? 469 : 213) * MiB; }
uint64_t PromptPath::reserve_bytes(const Geometry&, int64_t) { return 5 * GiB; }
uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool) {
    return batch_bytes(g, rows, verify_rows, context);
}
uint64_t ImageEncoder::staged_bytes(const Geometry&) { return 0; }
uint64_t draft_head_bytes(const Geometry&, size_t) { return 0; }
std::string read_draft_ids(int, std::vector<int32_t>&, std::string&, std::string&) { return {}; }
}  // namespace basalt::models::mistral5

int main() {
    basalt::model::MemoryAsk ask;
    ask.req.paths = {"metadata"};
    ask.req.vram_reserve_given = true;
    ask.req.vram_reserve_mib = 512;
    ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
    ask.context = 32768;
    ask.kv = "fp8";
    auto pool = ask;
    int failures = 0;
    {
        auto tight = ask;
        tight.host_available = available;
        basalt::model::MemoryPlan roomy, full;
        basalt::models::mistral5::plan_memory(tight, roomy);
        tight.cards[0].free = roomy.cards.at(0).weights;
        basalt::models::mistral5::plan_memory(tight, full);
        if (full.why.find("512 MiB of it VRAM reserve), 0 MiB available after weights") == std::string::npos ||
            full.why.find("Free VRAM") == std::string::npos) {
            std::fprintf(stderr, "no room after weights: %s\n", full.why.c_str());
            ++failures;
        }
    }
    const auto check = [&](uint64_t budget, int ram, int gpu, int cache = 0, int peer = 0) {
        ask.req.resident_budget = budget;
        ask.req.expert_cache = cache;
        ask.host_available = available;
        ask.reads = std::make_shared<basalt::model::PackReads>();
        basalt::model::MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        // A spill here needs the 4 GiB floor (two full layers are smaller). Count the spare and its pins too.
        const uint64_t pinned = p.host.expert_bytes + unit;
        const uint64_t used = basalt::core::plan_reserve(basalt::platform::ram_reserve()) + pinned +
                              basalt::core::pin_tracking_bytes(pinned);
        const bool cache_fits = ram + gpu + peer >= experts || used + basalt::core::kMinFileCacheBytes <= available;
        if (p.reason.empty() && p.why.empty() && p.cards.size() == (peer ? 2u : 1u) && p.cards[0].experts == gpu * layers &&
            (!peer || p.cards[1].experts == peer * layers) && p.host.expert_bytes == ram * unit &&
            p.host.experts == (experts - gpu - peer) * layers && cache_fits) return;
        std::fprintf(stderr, "budget %llu cache %d: got %llu RAM bytes and %lld/%lld card slots, wanted %llu and %d/%d. %s%s %s\n",
                     (unsigned long long) budget, cache, (unsigned long long) p.host.expert_bytes,
                     p.cards.empty() ? -1LL : (long long) p.cards[0].experts,
                     p.cards.size() < 2 ? 0LL : (long long) p.cards[1].experts, (unsigned long long) (ram * unit),
                     gpu * layers, peer * layers, cache_fits ? "" : "cache floor lost. ", p.reason.c_str(), p.why.c_str());
        ++failures;
    };
    // Single-card copies fill the idle prompt workspace. Of 14 GiB, 1 GiB is kept for one session,
    // 512 MiB for the floor and 4 MiB for the context. The 143rd layer set needs another 89.25 MiB;
    // page tables for a large RAM tier leave room for only 142. Fixed homes still exclude prompt space.
    check(GiB, 11, 143);
    check(30 * GiB, 344, 142);
    check(unit - 1, 0, 143);
    check(experts * unit - 1, experts - 52, 142);
    check(experts * unit, experts, 142);
    check(64 * GiB, experts, 142);
    check(0, experts, 142);
    check(0, experts, 16, 448);
    check(30 * GiB, 344, 16, 448);

    // Keep the file cache beside both reserves, pin tracking and one spare, even with a large cap.
    available = 12 * GiB;
    check(0, 43, 143);
    check(GiB, 11, 143);
    check(4 * GiB, 43, 143);   // 45 slots fit the cap alone
    check(30 * GiB, 43, 143);

    // The routed reads' host room: counted where the start opens it, and only from RAM the experts leave. The same start with
    // --reproducible never opens it, so the two plans differ by the room or by nothing.
    using basalt::model::MemoryPlan;
    ask.req.paths = {"routed"};
    const auto routed_plan = [&](bool reproducible) {
        ask.req.reproducible = reproducible;
        ask.host_available = available;
        ask.reads = std::make_shared<basalt::model::PackReads>();
        MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        ask.req.reproducible = false;
        return p;
    };
    const auto room = basalt::models::mistral5::routed_room(experts, 10, 768);
    enum Kind { Bad, None, Counted };
    const auto routed = [&] {
        const MemoryPlan with = routed_plan(false), without = routed_plan(true);
        const bool same = with.reason.empty() && with.why.empty() && with.host.expert_bytes == without.host.expert_bytes &&
                          with.host.experts == without.host.experts && with.cards[0].experts == without.cards[0].experts &&
                          with.cards[0].used() == without.cards[0].used();
        const uint64_t pinned = with.host.pinned - without.host.pinned, pageable = with.host.pageable - without.host.pageable;
        if (!same) return Bad;
        if (pinned == 0 && pageable == 0) return None;
        return pinned == room.pinned() && pageable == room.pageable ? Counted : Bad;
    };
    const auto want = [&](Kind k, const char* what) {
        if (const Kind got = routed(); got != k) std::fprintf(stderr, "routed room, %s: got %d, wanted %d\n", what, got, k), ++failures;
    };
    ask.req.resident_budget = 0;
    ask.req.expert_cache = 0;
    available = 52 * GiB;
    want(Counted, "RAM to spare");
    unified = true;
    want(None, "a card sharing host memory");
    unified = false;
    container = 51 * GiB;   // 50 GiB left once the token embedding is mapped
    want(None, "a container that holds every expert and not the room");
    if (routed_plan(false).host.expert_bytes != experts * unit) std::fprintf(stderr, "the container does not hold every expert\n"), ++failures;
    container = ~uint64_t{0};
    ask.req.expert_cache = 448;
    want(Counted, "few experts on the card");
    ask.req.expert_cache = 0;
    ask.req.diag_tier_frozen = true;
    want(None, "--diag-tier-frozen");
    ask.req.diag_tier_frozen = false;
    ask.req.mmap_experts = true;
    want(None, "experts read from the mapped file");
    ask.req.mmap_experts = false;
    ask.req.resident_budget = 30 * GiB;
    want(None, "a budget that leaves experts in the file");
    ask.req.resident_budget = experts * unit - 1;
    want(Counted, "a budget one byte short of every expert: homes on the card, the others in RAM");
    ask.req.resident_budget = 0;
    ask.cards[0].free = ask.cards[0].total = 64 * GiB;
    want(None, "every expert on the card");
    ask.cards[0] = {0, 0, 14 * GiB, 16 * GiB};
    available = 12 * GiB;
    want(None, "experts in the file");

    // Less RAM, step by step: the experts' places are those without the room at every size. Where the room no longer fits, every
    // expert off the card is still in RAM: the start keeps them and reads in passes.
    int counted = 0, tight = 0, file = 0;
    for (available = 60 * GiB; available >= 8 * GiB; available -= 16ull << 20) {
        const Kind k = routed();
        const MemoryPlan p = routed_plan(true);
        const bool in_file = p.cards[0].experts / layers + (int64_t) (p.host.expert_bytes / unit) < experts;
        if (k == Bad || (in_file && k == Counted)) {
            std::fprintf(stderr, "routed room at %llu MiB: %d with %s\n", (unsigned long long) (available >> 20), k, in_file ? "experts in the file" : "none in the file");
            ++failures;
        }
        ++(k == Counted ? counted : in_file ? file : tight);
    }
    if (!counted || !tight || !file) std::fprintf(stderr, "routed room: %d sizes with it, %d too tight, %d with a file\n", counted, tight, file), ++failures;

    // The least RAM that holds it: a byte less and it is gone, with the reserve, the experts, the tier's spare places and the pins whole.
    const auto boundary = [&](uint64_t budget, int ram, uint64_t spare, uint64_t lo, uint64_t hi) {
        ask.req.resident_budget = budget;
        while (hi - lo > 1) {
            available = lo + (hi - lo) / 2;
            (routed() == Counted ? hi : lo) = available;
        }
        available = lo;
        want(None, "a byte short of the boundary");
        available = hi;
        want(Counted, "the boundary");
        const MemoryPlan p = routed_plan(false);
        const uint64_t taken = p.host.total() + spare;
        const uint64_t used = basalt::core::plan_reserve(basalt::platform::ram_reserve()) + taken + basalt::core::pin_tracking_bytes(taken);
        if (p.host.expert_bytes == ram * unit && used <= available + 64 && used + 64 >= available) return;
        std::fprintf(stderr, "routed room at the boundary, %llu bytes: %llu used\n", (unsigned long long) available, (unsigned long long) used);
        ++failures;
    };
    // Stay above the copies-only threshold. Below it some experts move to the card, freeing RAM again.
    constexpr uint64_t copies = 51 * GiB, host_cells = 8 * 18 * MiB;
    boundary(0, experts, 0, copies, 60 * GiB);
    ask.req.kv_host_vmm = true;                                              // the KV cells in RAM go before the room
    boundary(0, experts, 0, copies + host_cells, 60 * GiB);
    ask.req.sessions = 2;
    ask.req.kv_floor = basalt::core::kKvFloorFull;
    boundary(0, experts, 0, copies + 2 * host_cells, 60 * GiB);   // count the held host floor once
    ask.req.kv_floor = 0;
    ask.req.sessions = 1;
    ask.req.kv_host_vmm = false;
    boundary(experts * unit - 1, experts - 52, unit, 41 * GiB, 60 * GiB);   // homes plus one spare per layer
    ask.req.resident_budget = 0;
    available = 12 * GiB;

    // Both cards must map the RAM tier. The resident cap still applies to the remaining experts.
    ask.req.paths = {"metadata"};
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, 43, 85, 0, 85);
    check(GiB, 11, 85, 0, 85);
    check(4 * GiB, 43, 85, 0, 85);
    ask.req.resident_budget = 0;
    available = 52 * GiB;
    want(None, "a second card");

    namespace m = basalt::models::mistral5;
    constexpr auto full = basalt::core::kKvFloorFull;
    available = pool.host_available = 50 * GiB;
    pool.req.sessions = 3;
    pool.context = 32769;   // 168 MiB plus one token, separately rounded from the 319 MiB state
    const auto plan = [](basalt::model::MemoryAsk& a, int64_t floor) {
        a.req.kv_floor = floor;
        a.reads = std::make_shared<basalt::model::PackReads>();
        basalt::model::MemoryPlan p;
        m::plan_memory(a, p);
        return p;
    };
    const auto expect = [&](bool ok, const char* what) {
        if (ok) return;
        std::fprintf(stderr, "Mistral 5: %s\n", what);
        ++failures;
    };
    const auto layout = [&](int64_t floor, uint64_t held, uint64_t pinned = 0) {
        const auto p = plan(pool, floor);
        const bool host = pool.req.kv_host_vmm;
        if (p.reason.empty() && p.why.empty() && p.cards.size() == 1 && p.context == pool.context && p.longest == 262144 &&
            p.cards[0].kv == held * MiB && p.cards[0].kv_full == (host ? 1266 : 1662) * MiB &&
            p.cards[0].kv_per_token == (host ? 1152u : 5376u) && p.host.pinned == pinned * MiB) return;
        std::fprintf(stderr, "floor %lld: expected %llu MiB device, %llu MiB pinned; got %lld MiB device, %llu pinned bytes. %s%s\n",
                     (long long) floor, (unsigned long long) held, (unsigned long long) pinned,
                     p.cards.empty() ? -1LL : (long long) (p.cards.front().kv >> 20), (unsigned long long) p.host.pinned,
                     p.reason.c_str(), p.why.c_str());
        ++failures;
    };
    pool.req.reproducible = true;   // measure KV pins alone, without the optional routed-read buffers
    // Three slots each get 320 MiB of state, 170 MiB of cells and 64 MiB of graphs. Only pages are held.
    layout(0, 0);
    layout(1, 322);
    layout(32770, 812);
    layout(full, 1470);
    layout(1000000, 1470);
    // Host KV: 38 MiB of indexer pages per slot, eight independent 18 MiB host ranges per conversation.
    pool.req.kv_host_vmm = true;
    layout(0, 0, 144);
    layout(1, 322, 144);
    layout(32770, 680, 160);
    layout(full, 1074, 432);
    layout(1000000, 1074, 432);
    pool.req.reproducible = false;
    available = 2 * GiB + 431 * MiB;
    const auto short_host = plan(pool, full);
    // Two 144 MiB conversations and eight more 16 MiB ranges; another token needs eight extra pages.
    constexpr int64_t host_limit = 2 * 32769 + 16 * MiB / 528;
    expect(short_host.why.find("pinned RAM") != std::string::npos &&
               short_host.why.find("limit is --kv-pool " + std::to_string(host_limit)) != std::string::npos &&
               plan(pool, host_limit).why.empty() && !plan(pool, host_limit + 1).why.empty(),
           "the reported host limit starts and is maximal");
    auto embedded = pool;
    embedded.req.paths = {"embedding"};
    embedded.req.sessions = 1;
    embedded.context = 262144;
    available = 4 * GiB;
    expect(plan(embedded, full).why.find("512 MiB available") != std::string::npos,
           "the mapped token embedding has already taken 1536 MiB of the host budget");
    available = (2048 + 1536 + 1056) * MiB;
    expect(plan(embedded, full).why.empty(), "one full host context fits exactly beside the embedding");
    embedded.req.vision = true;
    expect(plan(embedded, full).why.find("pinned RAM") != std::string::npos,
           "the pinned image encoder competes for the same RAM");
    available = 50 * GiB;
    pool.req.kv_host_vmm = false;

    ask.req.sessions = 3;
    const auto peer = plan(ask, full);
    expect(peer.why.empty() && peer.cards.size() == 2 && peer.cards[0].kv == 1464 * MiB && peer.cards[1].kv == 0,
           "peer floor belongs on the main card only");
    have_vmm = false;
    expect(plan(pool, 1).why.find("virtual memory management") != std::string::npos, "explicit floor needs VMM");
    have_vmm = true;
    pool.context = 262145;
    expect(plan(pool, full).why.find("--max-context") != std::string::npos, "the pool cannot extend one conversation");

    // One conversation plus the top ten copies: 168 cells + 12 slack + 383 state/graphs + 469 batch + 256 modules.
    // All 512 experts are pinned in RAM, so the card's page tables take 512 * unit / 512 bytes as well.
    pool.context = 32768;
    const auto base = plan(pool, 0);
    if (base.cards.empty()) return 1;
    pool.cards[0].free = base.cards[0].weights + (1288 + 4 + 512) * MiB + 10 * unit + unit;
    const auto exact = plan(pool, pool.context);
    expect(exact.why.empty() && exact.cards.size() == 1 && exact.cards[0].experts == 10 * layers &&
               exact.cards[0].kv == 488 * MiB, "one conversation must not cost twice");
    const auto refused = plan(pool, full);
    expect(refused.why.find("--kv-pool full (3x32768)") != std::string::npos &&
               refused.why.find("limit is --kv-pool 32768") != std::string::npos, "the largest affordable floor fits exactly");
    pool.req.diag_tier_frozen = true;
    pool.cards[0].free += 2 * 383 * MiB;
    expect(plan(pool, full).why.find("limit is --kv-pool 32768") != std::string::npos && plan(pool, 32768).why.empty(),
           "a frozen slot's state stays reserved when a floor is refused");
    pool.cards[0].free -= 2 * 383 * MiB;
    pool.req.diag_tier_frozen = false;
    --pool.cards[0].free;
    expect(plan(pool, pool.context).why.find("--kv-pool 32768") != std::string::npos, "one byte below least placement");

    auto fixed = pool;
    fixed.req.expert_cache = 16 * layers;
    fixed.cards[0].free += 6 * unit + 1;
    const auto fixed_limit = plan(fixed, full);
    const auto at_limit = plan(fixed, 32768);
    expect(fixed_limit.why.find("limit is --kv-pool 32768") != std::string::npos &&
               at_limit.why.empty() && at_limit.cards.front().experts == 16 * layers &&
               !plan(fixed, 32769).why.empty(), "an affordable floor must preserve the exact expert cache");
    fixed.req.diag_tier_vram = 15;
    expect(!plan(fixed, 0).why.empty() && plan(fixed, full).why.find("even without a floor") != std::string::npos,
           "a lower diagnostic cap cannot silently reduce the requested count");

    // A hundred slots per layer fit only if the extension can borrow the single card's idle prompt workspace.
    auto elastic = pool;
    elastic.req.mmap_experts = true;
    elastic.req.expert_cache = 100 * layers;
    elastic.cards[0].free = 14 * GiB;
    const auto extended = plan(elastic, full);
    expect(extended.why.empty() && extended.cards.front().experts == elastic.req.expert_cache &&
               extended.cards.front().kv == 3 * 488 * MiB, "a held floor must not double-charge the prompt workspace");
    // 12 homes and 88 copies per layer: 1071 and 7854 MiB of payload. Each arena has a guard,
    // so they map 1072 and 7856 MiB. The tier streams take another 2 MiB before the extension opens.
    elastic.cards[0].free = base.cards.front().weights + (4 + 1464 + 1416 + 512 + 1072 + 7856 + 2) * MiB;
    const auto split_fit = plan(elastic, full);
    expect(split_fit.why.empty() && split_fit.cards.front().experts == elastic.req.expert_cache,
           "an exact cache can fill the last page beside a full floor");
    --elastic.cards[0].free;
    constexpr int64_t last = 2 * 32768 + 166 * MiB / 5376;
    const auto split_limit = plan(elastic, full);
    const auto split_retry = plan(elastic, last);
    expect(split_limit.why.find("limit is --kv-pool " + std::to_string(last)) != std::string::npos &&
               split_retry.why.empty() && split_retry.cards.front().experts == elastic.req.expert_cache &&
               !plan(elastic, last + 1).why.empty(), "the suggested floor must leave both expert arenas room to open");

    auto homes = pool;
    homes.req.sessions = 1;
    homes.req.mmap_experts = true;
    homes.cards[0].free = base.cards.front().weights + (2400 + 4) * MiB;
    const auto nine = plan(homes, 1);
    expect(nine.why.empty() && nine.cards.front().experts == 9 * layers,
           "nine permanent homes do not need ten copy slots");
    auto mapped = homes;
    mapped.req.paths = {"embedding"};
    mapped.req.expert_cache = 9 * layers;
    // The 1.5 GiB embedding maps 3 MiB of page tables, in two 2 MiB pages, before the tier opens.
    mapped.cards[0].free = base.cards.front().weights + (1024 + 512 + 4 + 4) * MiB + 9 * unit;
    expect(plan(mapped, full).why.empty(), "the last nine homes fit beside the mapped embedding");
    --mapped.cards[0].free;
    expect(!plan(mapped, full).why.empty(), "mapping the embedding takes VRAM as well as RAM");
    unified = true;
    proxy = 240 * MiB;
    homes.cards[0].free = base.cards.front().weights + (1024 + 2048 + 4) * MiB + 10 * unit;
    const auto shared = plan(homes, full);
    expect(shared.why.empty() && shared.cards.front().reserve == 2 * GiB &&
               shared.cards.front().weights == base.cards.front().weights && shared.cards.front().experts == 10 * layers,
           "the verify head must not consume the unified-memory reserve");
    homes.cards[0].free += proxy;
    expect(plan(homes, full).cards.front().weights == base.cards.front().weights + proxy,
           "the verify head fits with another 240 MiB");
    unified = false;
    proxy = 0;

    auto many = pool;
    many.cards[0].free = 14 * GiB;
    many.req.sessions = 8;
    const auto all = plan(many, full);
    expect(all.why.empty() && all.cards.front().experts > 0 && all.cards.front().experts_full == all.cards.front().experts,
           "eight covered graphs do not displace an extra expert at full context");
    const auto half = plan(many, 4 * many.context);
    constexpr int64_t give = (4 * (488 + 64) * MiB + unit - 1) / unit;
    expect(half.why.empty() && half.cards.front().experts_full == half.cards.front().experts - give * layers,
           "four unheld slots still need both pages and graphs");

    m::Pack pack;
    std::string err;
    m::open_pack("metadata", pack, err);
    const auto sized = [&](int64_t floor, bool frozen, int drafts = 0) {
        pool.req.kv_floor = floor;
        pool.req.diag_tier_frozen = frozen;
        return m::size_start(pack.geo, m::KvFmt::Fp8, drafts > 0, drafts, pool.context, pool.req, pack.experts,
                             14 * GiB, 512, m::start_memory(pool.req));
    };
    expect(sized(0, false).need == 1288 * MiB && sized(0, true).need == 2054 * MiB, "frozen tier reserves all slot states");
    expect(sized(full, false).need == 1416 * MiB && sized(full, true).need == 1416 * MiB,
           "additional held slots still need graphs, not a second state allocation");
    expect(sized(0, false, m::kMaxDrafts).verify_rows == m::kRows, "batched verify stride");
    pool.req.sessions = 1;
    pool.context = 65536;
    expect(sized(0, false, m::kMaxDrafts).verify_rows == m::kSoloRows, "solo verify window");
    expect(sized(0, false).lendable == 168 * MiB && !sized(0, true).lendable && !sized(full, false).lendable,
           "only automatic copies can borrow the unheld context tail");
    pool.req.gpus = ask.req.gpus;
    expect(sized(0, false).lendable == 168 * MiB && !sized(full, false).lendable,
           "automatic peer copies may borrow the tail only without a floor");
    have_vmm = false;
    expect(!sized(0, false).lendable, "eager peer caches have no tail to lend");

    // Tensor mode stages the image encoder in host memory before fitting the expert store.
    {
        using namespace basalt::models::mistral5;
        available = 64 * GiB;
        basalt::model::MemoryAsk t;
        t.req.paths = {"vision"};
        t.req.gpus.mode = basalt::program::GpuMode::Tensor;
        t.req.sessions = 1;
        t.cards = ask.cards;
        t.context = 32768;
        t.kv = "fp8";
        t.host_available = available;
        basalt::model::MemoryPlan text, image, missing, multi, tight;
        plan_memory(t, text);
        t.req.vision = true;
        plan_memory(t, image);
        t.req.sessions = 2;
        plan_memory(t, multi);
        ask.req.gpus.mode = basalt::program::GpuMode::Tensor;
        ask.req.sessions = 1;
        ask.req.vision = true;
        plan_memory(ask, missing);
        available = t.host_available = 3 * GiB;
        plan_memory(t, tight);
        Pack pack;
        std::string err;
        open_pack("vision", pack, err);
        if (!text.why.empty() || !image.why.empty() || image.cards.size() != 2 ||
            image.host.pinned != text.host.pinned + ImageEncoder::staged_bytes_full(pack.geo) ||
            tight.host.pinned != text.host.pinned + ImageEncoder::staged_bytes_ring(pack.geo) || tight.why.empty() ||
            missing.why.find("no image encoder") == std::string::npos ||
            multi.why.find("--max-running 1") == std::string::npos) {
            std::fprintf(stderr, "tensor vision: %s / %s / %s / %s\n", text.why.c_str(), image.why.c_str(),
                         missing.why.c_str(), multi.why.c_str());
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
