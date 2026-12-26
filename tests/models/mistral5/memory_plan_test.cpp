// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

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
uint64_t available = 50 * GiB;
bool have_vmm = true;
bool unified = false;
uint64_t proxy = 0;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
uint64_t ram_budget(bool*, bool) { std::abort(); }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t) { std::abort(); }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// Only the single-card verify proxy is available; the tensor-mode draft path must not run.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { return proxy; }
size_t mx_vhead_scratch_bytes() { return 0; }
bool mx_vhead_supported(int, int, int) { return proxy != 0; }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { std::abort(); }
std::vector<float> tp_layer_slot_weights(int) { std::abort(); }
uint64_t tp_cache_side_bytes(uint64_t, uint64_t, int, int, int) { std::abort(); }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { std::abort(); }

bool open_pack(const std::string& path, Pack& p, std::string&) {
    if (path == "embedding") {
        p.tensors["token_embd"].bytes = 1536 * MiB;
        p.geo.vision = true;
        p.geo.n_embd = 4096;
        p.geo.v_width = 1024;
        p.geo.v_ff = 4096;
        p.geo.v_layers = 2;
    }
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.context_length = 262144;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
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
    // Give the tier room for the RAM mapping's page tables before sizing the base and extension arenas.
    // One byte short of full RAM coverage switches from copies to homes plus temporary copies.
    check(GiB, 11, 85);
    check(30 * GiB, 344, 85);
    check(unit - 1, 0, 85);
    check(experts * unit - 1, experts - 52, 85);
    check(experts * unit, experts, 142);
    check(64 * GiB, experts, 142);
    check(0, experts, 142);
    check(0, experts, 16, 448);
    check(30 * GiB, 344, 16, 448);

    // Keep the file cache beside both reserves, pin tracking and one spare, even with a large cap.
    available = 12 * GiB;
    check(0, 43, 85);
    check(GiB, 11, 85);
    check(4 * GiB, 43, 85);   // 45 slots fit the cap alone
    check(30 * GiB, 43, 85);

    // Both cards must map the RAM tier. The resident cap still applies to the remaining experts.
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, 43, 85, 0, 85);
    check(GiB, 11, 85, 0, 85);
    check(4 * GiB, 43, 85, 0, 85);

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
        std::fprintf(stderr, "floor %lld: expected %llu MiB device, %llu MiB host. %s%s\n", (long long) floor,
                     (unsigned long long) held, (unsigned long long) pinned, p.reason.c_str(), p.why.c_str());
        ++failures;
    };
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
    return failures ? 1 : 0;
}
