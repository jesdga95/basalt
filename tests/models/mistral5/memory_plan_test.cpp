// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB;
bool allow_tensor = false;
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
uint64_t ram_padded(uint64_t b) {
    if (!allow_tensor) std::abort();
    return b;
}
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// The single-card and peer dry runs must never enter the tensor-mode path.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) {
    if (!allow_tensor) std::abort();
    return 16ull << 20;
}
size_t mx_vhead_scratch_bytes() {
    if (!allow_tensor) std::abort();
    return 4ull << 20;
}
bool mx_vhead_supported(int, int, int) {
    if (!allow_tensor) std::abort();
    return true;
}
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int, bool, int, const std::vector<float>&) {
    if (!allow_tensor) std::abort();
    TpSlotSplit s;
    for (int r = 0; r < 2; ++r) {
        const int64_t per = std::min<int64_t>(n_expert, avail[r] / std::max(1, n_moe));
        s.counts[r].assign((size_t) n_moe, per);
    }
    return s;
}
std::vector<float> tp_layer_slot_weights(int n) {
    if (!allow_tensor) std::abort();
    return std::vector<float>((size_t) n, 1.0f);
}
uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t, int, int, int) {
    if (!allow_tensor) std::abort();
    return floor + (16ull << 20);
}
int verify_window_rows(const model::LoadRequest&, int) {
    if (!allow_tensor) std::abort();
    return 1;
}
uint64_t tp_slot_bytes(const Geometry&, bool, int) {
    if (!allow_tensor) std::abort();
    return 8ull << 20;
}
uint64_t tp_batch_aux_bytes(const Geometry&, bool) {
    if (!allow_tensor) std::abort();
    return 1ull << 20;
}
uint64_t batch_bytes(const Geometry&, int br, int vr, int64_t, bool, bool, bool, bool) {
    if (!allow_tensor) std::abort();
    return ((uint64_t) std::max(br, vr) + 1) << 20;
}

bool open_pack(const std::string&, Pack& p, std::string&) {
    p.geo.n_embd = 4096;
    p.geo.n_vocab = 131072;
    p.geo.n_head = 32;
    p.geo.head_dim = 128;
    p.geo.n_ff = 1024;
    p.geo.n_latent = 768;
    p.geo.gdp.heads = 24;
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.context_length = 262144;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
    return true;
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>&, uint64_t) {
    Sizing z;
    z.slots = req.sessions > 0 ? req.sessions : 1;
    z.verify_rows = 1;
    z.resident = req.kv_resident > 0 ? std::min(req.kv_resident, context) : context;
    if (req.kv_host_vmm) {
        z.kv_per_token = 1152;
        z.kv_host_bytes = 4224ull * (uint64_t) context;
    } else {
        z.kv_per_token = 5376;
    }
    return z;
}
uint64_t vhead_bytes(const Geometry&, const std::vector<ExpertLayer>&, const Sizing&, int, uint64_t, uint64_t) { return 0; }
core::ExpertTier::Reserve tier_reserve(const Sizing&) {
    core::ExpertTier::Reserve r;
    r.copies = GiB;
    r.homes = r.beside_homes = 6 * GiB;   // no extra slots past the homes
    return r;
}
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    if (g.sdsa_layers() == 0) return 0;
    const uint64_t idx = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * basalt::models::mistral5::kIdxRowBytes;
    const uint64_t kvr = (uint64_t) g.sdsa_layers() * basalt::models::mistral5::kv_row_bytes(kv) +
                         (mtp ? basalt::models::mistral5::kv_row_bytes(basalt::models::mistral5::KvFmt::Bf16) : 0);
    return idx + kvr;
}
uint64_t slot_bytes(const Geometry&, bool, int) { return 0; }
uint64_t scratch_bytes(const Geometry&, int, int, int64_t, bool) { return 0; }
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
    // The card holds 143 copies per layer or 86 homes. One byte short of full RAM coverage switches to homes.
    check(GiB, 11, 86);
    check(30 * GiB, 344, 86);
    check(unit - 1, 0, 86);
    check(experts * unit - 1, experts - 86, 86);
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

    // Host KV reports indexer-only device bytes per token and counts host-VMM KV bytes in host.pinned.
    {
        basalt::model::MemoryAsk h_ask;
        h_ask.req.paths = {"metadata"};
        h_ask.req.vram_reserve_given = true;
        h_ask.req.vram_reserve_mib = 512;
        h_ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        h_ask.context = 32768;
        h_ask.kv = "fp8";
        h_ask.host_available = 64 * GiB;
        basalt::model::MemoryPlan p_dev, p_host;
        basalt::models::mistral5::plan_memory(h_ask, p_dev);
        h_ask.req.kv_host_vmm = true;
        basalt::models::mistral5::plan_memory(h_ask, p_host);
        if (p_dev.cards[0].kv_per_token != 5376 || p_host.cards[0].kv_per_token != 1152 ||
            p_host.host.pinned != p_dev.host.pinned + 4224ull * 32768ull) {
            std::fprintf(stderr, "host KV plan mismatch: dev_tok=%llu host_tok=%llu dev_pin=%llu host_pin=%llu\n",
                         (unsigned long long) p_dev.cards[0].kv_per_token, (unsigned long long) p_host.cards[0].kv_per_token,
                         (unsigned long long) p_dev.host.pinned, (unsigned long long) p_host.host.pinned);
            ++failures;
        }
    }

    // Tensor mode (--gpu-mode tensor) supports --max-running 1..kTpMaxSlots and refuses above that bound.
    allow_tensor = true;
    available = 60 * GiB;
    basalt::model::MemoryAsk task;
    task.req.paths = {"metadata"};
    task.req.spec = 0;
    task.req.vram_reserve_given = true;
    task.req.vram_reserve_mib = 512;
    task.req.gpus.mode = basalt::program::GpuMode::Tensor;
    task.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "tensor", 14 * GiB}};
    task.cards = {{0, 0, 14 * GiB, 16 * GiB}, {1, 1, 14 * GiB, 16 * GiB}};
    task.context = 32768;
    task.kv = "fp8";
    task.host_available = available;
    uint64_t prev_kv = 0, prev_ws0 = 0;
    for (int s : {1, 2, 4, 8}) {
        task.req.sessions = s;
        basalt::model::MemoryPlan tp;
        basalt::models::mistral5::plan_memory(task, tp);
        const bool ws_ok = (s == 2) ? (tp.cards[0].workspace > prev_ws0) : (tp.cards[0].workspace >= prev_ws0);
        if (!tp.reason.empty() || !tp.why.empty() || tp.cards.size() != 2u ||
            tp.cards[0].kv <= prev_kv || !ws_ok ||
            tp.cards[0].workspace <= tp.cards[1].workspace) {
            std::fprintf(stderr, "tensor --max-running %d failed: %s %s\n", s, tp.reason.c_str(), tp.why.c_str());
            ++failures;
        }
        prev_kv = tp.cards[0].kv;
        prev_ws0 = tp.cards[0].workspace;
    }
    task.req.sessions = basalt::models::mistral5::kTpMaxSlots + 1;
    {
        basalt::model::MemoryPlan tp;
        basalt::models::mistral5::plan_memory(task, tp);
        if (tp.why.find("--max-running") == std::string::npos || tp.why.find("at most") == std::string::npos) {
            std::fprintf(stderr, "tensor --max-running %d should have been refused, got: %s\n",
                         task.req.sessions, tp.why.c_str());
            ++failures;
        }
    }

    // --kv-pool N|full shape & host tail sizing (split --kv-resident vs fully resident).
    {
        using namespace basalt::models::mistral5;
        Geometry g;
        g.n_moe = 28;
        for (int i = 0; i < 7; ++i) g.blocks.push_back(Block{i, i, Kind::Sdsa, -1});
        const uint64_t kv_b = (uint64_t) g.sdsa_layers() * kv_row_bytes(KvFmt::Fp8) + kv_row_bytes(KvFmt::Bf16);
        const uint64_t gran = 2ull << 20;
        const uint64_t slot_fixed = 50ull << 20;
        const int64_t ctx = 1048576, res = 20480;
        // Split shape: 3x1M floor scales both index and resident prefixes + slot fixed per conversation.
        const auto sh = kv_floor_shape("CUDA0", g, KvFmt::Fp8, true, 3, ctx, res, slot_fixed, 1ull << 30, gran);
        const uint64_t one = sh.plan.conv(ctx);
        const uint64_t three = sh.plan.bytes(basalt::core::kKvFloorFull);
        const uint64_t two_half = sh.plan.bytes(2 * ctx + ctx / 2);
        const uint64_t expected_one = basalt::core::kv_pages(slot_fixed, gran) +
                                      basalt::core::kv_pages((uint64_t) ctx * 8 * kIdxRowBytes, gran) +
                                      basalt::core::kv_pages((uint64_t) res * kv_b, gran);
        if (one != expected_one || three != 3 * one || two_half != 2 * one + sh.plan.conv(ctx / 2)) {
            std::fprintf(stderr, "kv_floor_shape split mismatch: one=%llu expected=%llu three=%llu\n",
                         (unsigned long long) one, (unsigned long long) expected_one, (unsigned long long) three);
            ++failures;
        }
        // Fully resident shape uses one combined cell slab + fixed slab per conversation.
        const auto sh_full = kv_floor_shape("CUDA0", g, KvFmt::Fp8, true, 2, 65536, 65536, slot_fixed, 1ull << 30, gran);
        const uint64_t expected_full = basalt::core::kv_pages(slot_fixed, gran) +
                                       basalt::core::kv_pages(65536ull * cell_bytes(g, KvFmt::Fp8, true), gran);
        if (sh_full.plan.bytes(basalt::core::kKvFloorFull) != 2 * expected_full) {
            std::fprintf(stderr, "kv_floor_shape resident mismatch\n");
            ++failures;
        }
        // host_tail_bytes: elastic preserves default; full scales across all slots; partial N clamps to [ctx, slots*ctx].
        const uint64_t def_tail = 123456;
        const uint64_t pages_1m = (uint64_t) ((ctx - res + kKvPage - 1) / kKvPage);
        const uint64_t tail_1m = pages_1m * kKvPage * kv_b;
        if (host_tail_bytes(0, 3, ctx, res, kv_b, def_tail) != def_tail ||
            host_tail_bytes(basalt::core::kKvFloorFull, 3, ctx, res, kv_b, def_tail) != 3 * tail_1m ||
            host_tail_bytes(2 * ctx, 3, ctx, res, kv_b, def_tail) != 2 * tail_1m ||
            host_tail_bytes(512, 3, ctx, res, kv_b, def_tail) != tail_1m ||
            host_tail_bytes(basalt::core::kKvFloorFull, 3, ctx, ctx, kv_b, def_tail) != def_tail) {
            std::fprintf(stderr, "host_tail_bytes mismatch\n");
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
