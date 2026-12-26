// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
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
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t) { std::abort(); }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
uint64_t ExpertTier::least_free(const ExpertTierSpec& spec, const Reserve& reserve) {
    return reserve.copies + (uint64_t) spec.vram_reserve_mib * MiB + (uint64_t) spec.top_k * unit;
}
bool vmm::supported() { return have_vmm; }
uint64_t vmm::granularity() { return have_vmm ? 2 * MiB : 0; }
uint64_t vmm::host_granularity() { return 2 * MiB; }
}  // namespace basalt::core

// The single-card and peer dry runs must never enter the tensor-mode path.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { std::abort(); }
size_t mx_vhead_scratch_bytes() { std::abort(); }
bool mx_vhead_supported(int, int, int) { std::abort(); }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { std::abort(); }
std::vector<float> tp_layer_slot_weights(int) { std::abort(); }
uint64_t tp_cache_side_bytes(uint64_t, uint64_t, int, int, int) { std::abort(); }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { std::abort(); }

bool open_pack(const std::string&, Pack& p, std::string&) {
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

bool peer_lazy_kv(const model::LoadRequest& req) { return !req.gpus.cards.empty() && have_vmm; }
uint64_t slot_bytes(const Geometry&, bool, int rows) { return (rows == kSoloRows ? 351 : 319) * MiB + kSlotGraphs; }
uint64_t cell_bytes(const Geometry&, KvFmt, bool) { return 5376; }
uint64_t batch_bytes(const Geometry&, int rows, int, int64_t, bool, bool, bool) { return (rows ? 469 : 213) * MiB; }
uint64_t PromptPath::reserve_bytes(const Geometry&, int64_t) { return 5 * GiB; }
uint64_t vhead_bytes(const Geometry&, const std::vector<ExpertLayer>&, const Sizing&, int, uint64_t, uint64_t) { return 0; }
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
    // One byte short of full RAM coverage switches from 143 copies to 53 homes (two staging blobs per
    // off-card expert). After staging, 33 more temporary copies bring the starting count to 86.
    check(GiB, 11, 86);
    check(30 * GiB, 344, 86);
    check(unit - 1, 0, 86);
    check(experts * unit - 1, experts - 53, 86);
    check(experts * unit, experts, 143);
    check(64 * GiB, experts, 143);
    check(0, experts, 143);
    check(0, experts, 16, 448);
    check(30 * GiB, 344, 16, 448);

    // Keep the file cache beside both reserves, pin tracking and one spare, even with a large cap.
    available = 12 * GiB;
    check(0, 43, 86);
    check(GiB, 11, 86);
    check(4 * GiB, 43, 86);   // 45 slots fit the cap alone
    check(30 * GiB, 43, 86);

    // A second card holds another 86 experts per layer. The resident cap still applies to the remaining experts.
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, 43, 86, 0, 86);
    check(GiB, 11, 86, 0, 86);
    check(4 * GiB, 43, 86, 0, 86);

    namespace m = basalt::models::mistral5;
    constexpr auto full = basalt::core::kKvFloorFull;
    available = pool.host_available = 50 * GiB;
    pool.req.sessions = 3;
    pool.context = 32769;   // 168 MiB plus one token, separately rounded from the 319 MiB state
    const auto plan = [](basalt::model::MemoryAsk& a, int64_t floor) {
        a.req.kv_floor = floor;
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
    expect(plan(pool, full).why.find("pinned RAM") != std::string::npos, "host floor respects the RAM reserve");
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

    // Exactly one conversation plus the top ten copies: 168 cells + 12 slack + 383 state/graphs +
    // 469 batch + 256 modules = 1288 MiB, beside the driver's 4 MiB and the 512 MiB VRAM reserve.
    pool.context = 32768;
    const auto base = plan(pool, 0);
    if (base.cards.empty()) return 1;
    pool.cards[0].free = base.cards[0].weights + (1288 + 4 + 512) * MiB + 10 * unit;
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

    m::Pack pack;
    std::string err;
    m::open_pack("metadata", pack, err);
    const auto sized = [&](int64_t floor, bool frozen, int drafts = 0) {
        pool.req.kv_floor = floor;
        pool.req.diag_tier_frozen = frozen;
        return m::size_start(pack.geo, m::KvFmt::Fp8, drafts > 0, drafts, pool.context, pool.req, pack.experts, 14 * GiB, 512);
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
    return failures ? 1 : 0;
}
