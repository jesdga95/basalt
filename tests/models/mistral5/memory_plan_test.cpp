// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB, container = ~uint64_t{0}, container_limit = ~uint64_t{0};
uint64_t phys_total = 64 * GiB, reserve_bytes = 2 * GiB;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = available;
    h.cgroup_available = container;
    h.cgroup_limit = container_limit;
    h.available = h.pinnable = std::min(available, container);
    return true;
}
uint64_t total_physical_memory() { return phys_total; }
uint64_t ram_reserve() { return reserve_bytes; }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t bytes) { return bytes; }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
}  // namespace basalt::core

// The tensor dry run uses a fixed window and no draft or verify proxy.
namespace basalt::kernels {
bool mx_screen_supported(int) noexcept { std::abort(); }
size_t mx_screen_bytes(int, int64_t) { std::abort(); }
size_t mx_vproxy_bytes(int, int64_t) { std::abort(); }
size_t mx_vhead_scratch_bytes() { std::abort(); }
bool mx_vhead_supported(int, int, int) { return false; }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t[2], int, int, int, bool, int, const std::vector<float>&) { return {}; }
std::vector<float> tp_layer_slot_weights(int) { return {}; }
uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t, int, int, int) { return floor; }
int verify_window_rows(const model::LoadRequest& req, int) {
    if (req.gpus.mode != program::GpuMode::Tensor) std::abort();
    return 1;
}
uint64_t tp_slot_bytes(const Geometry&, bool, int) { return 0; }
uint64_t batch_bytes(const Geometry&, int, int, int64_t, bool, bool, bool) { return 0; }

bool open_pack(const std::string& path, Pack& p, std::string&) {
    if (path == "vision") {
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
    p.tensors["token_embd"].bytes = GiB;   // page-locked beside the tier
    return true;
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>&, uint64_t) {
    Sizing z;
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
uint64_t cell_bytes(const Geometry&, KvFmt, bool) { return 0; }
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

    // The routed reads' host room: counted where the start opens it, and only from RAM the experts leave. The same start with
    // --reproducible never opens it, so the two plans differ by the room or by nothing.
    using basalt::model::MemoryPlan;
    const auto plan = [&](bool reproducible) {
        ask.req.reproducible = reproducible;
        ask.host_available = available;
        MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        ask.req.reproducible = false;
        return p;
    };
    const auto room = basalt::models::mistral5::routed_room(experts, 10, 768);
    enum Kind { Bad, None, Counted };
    const auto routed = [&] {
        const MemoryPlan with = plan(false), without = plan(true);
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
    container = 50 * GiB;
    want(None, "a container that holds every expert and not the room");
    if (plan(false).host.expert_bytes != experts * unit) std::fprintf(stderr, "the container does not hold every expert\n"), ++failures;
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
        const MemoryPlan p = plan(true);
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
        const MemoryPlan p = plan(false);
        const uint64_t taken = p.host.total() + spare;
        const uint64_t used = basalt::core::plan_reserve(basalt::platform::ram_reserve()) + taken + basalt::core::pin_tracking_bytes(taken);
        if (p.host.expert_bytes == ram * unit && used <= available + 64 && used + 64 >= available) return;
        std::fprintf(stderr, "routed room at the boundary, %llu bytes: %llu used\n", (unsigned long long) available, (unsigned long long) used);
        ++failures;
    };
    boundary(0, experts, 0, 50 * GiB, 60 * GiB);                             // copies on the card: no spare place
    ask.req.kv_host_vmm = true;                                              // the KV cells in RAM go before the room
    boundary(0, experts, 0, 50 * GiB, 60 * GiB);
    ask.req.kv_host_vmm = false;
    boundary(experts * unit - 1, experts - 86, unit, 41 * GiB, 60 * GiB);    // homes: one a layer
    ask.req.resident_budget = 0;
    available = 12 * GiB;

    // A second card holds another 86 experts per layer. The resident cap still applies to the remaining experts.
    ask.req.gpus.mode = basalt::program::GpuMode::Peer;
    ask.req.gpus.cards = {{0, {}, 0, "main", 14 * GiB}, {1, {}, 1, "peer", 8 * GiB}};
    ask.req.peer_reserve_mib = 512;
    ask.cards.push_back({1, 1, 8 * GiB, 8 * GiB});
    check(0, 43, 86, 0, 86);
    check(GiB, 11, 86, 0, 86);
    check(4 * GiB, 43, 86, 0, 86);
    ask.req.resident_budget = 0;
    available = 52 * GiB;
    want(None, "a second card");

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
    // Host reclaim (--plan-reclaim-mib host:MIB) credits the live HostMemory reading used by the RAM tier and routed room.
    {
        available = 12 * GiB;
        container = container_limit = ~uint64_t{0};
        phys_total = 64 * GiB;
        reserve_bytes = 2 * GiB;
        basalt::model::MemoryAsk r = ask;
        r.req.gpus = {};
        r.req.paths = {"metadata"};
        r.req.resident_budget = 0;
        r.req.expert_cache = 0;
        r.req.vision = false;
        r.req.sessions = 1;
        r.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        r.host_available = available;
        basalt::model::MemoryPlan tight_p, reclaimed_p, direct_p;
        basalt::models::mistral5::plan_memory(r, tight_p);
        basalt::model::reclaim_host(r, 40 * GiB, 64 * GiB);
        basalt::models::mistral5::plan_memory(r, reclaimed_p);
        available = 52 * GiB;
        basalt::model::MemoryAsk direct = r;
        direct.host_reclaimed = direct.host_reclaim_requested = 0;
        direct.host_available = available;
        basalt::models::mistral5::plan_memory(direct, direct_p);
        if (!tight_p.why.empty() || !reclaimed_p.why.empty() || !direct_p.why.empty() ||
            tight_p.host.expert_bytes >= reclaimed_p.host.expert_bytes ||
            reclaimed_p.host.expert_bytes != direct_p.host.expert_bytes ||
            reclaimed_p.host.pinned != direct_p.host.pinned ||
            reclaimed_p.host.pageable != direct_p.host.pageable ||
            reclaimed_p.cards[0].experts != direct_p.cards[0].experts) {
            std::fprintf(stderr, "host reclaim mismatch: tight=%llu reclaimed=%llu direct=%llu\n",
                         (unsigned long long) tight_p.host.expert_bytes,
                         (unsigned long long) reclaimed_p.host.expert_bytes,
                         (unsigned long long) direct_p.host.expert_bytes);
            ++failures;
        }
    }
    // Host reclaim in plan_tensor and single-card --vision: upgrades vision staging from ring to full and satisfies tp_ram_fits.
    {
        using namespace basalt::models::mistral5;
        Pack pack;
        std::string err;
        open_pack("vision", pack, err);
        available = 3 * GiB;
        container = container_limit = ~uint64_t{0};
        phys_total = 64 * GiB;
        reserve_bytes = 2 * GiB;
        basalt::platform::HostMemory live_hm;
        basalt::platform::host_available_memory(live_hm);
        basalt::model::MemoryAsk t;
        t.req.paths = {"vision"};
        t.req.gpus.mode = basalt::program::GpuMode::Tensor;
        t.req.sessions = 1;
        t.req.vision = true;
        t.cards = {{0, 0, 14 * GiB, 16 * GiB}, {1, 1, 8 * GiB, 8 * GiB}};
        t.context = 32768;
        t.kv = "fp8";
        basalt::model::apply_host_reclaim(t, live_hm, 0, phys_total);
        basalt::model::MemoryPlan tp_tight, tp_reclaimed, tp_direct;
        plan_memory(t, tp_tight);
        basalt::model::apply_host_reclaim(t, live_hm, 61 * GiB, phys_total);
        plan_memory(t, tp_reclaimed);
        available = 64 * GiB;
        basalt::platform::HostMemory direct_hm;
        basalt::platform::host_available_memory(direct_hm);
        basalt::model::apply_host_reclaim(t, direct_hm, 0, phys_total);
        plan_memory(t, tp_direct);
        if (tp_tight.why.empty() || !tp_reclaimed.why.empty() || !tp_direct.why.empty() ||
            tp_reclaimed.host.pinned != tp_direct.host.pinned ||
            tp_tight.host.pinned >= tp_reclaimed.host.pinned) {
            std::fprintf(stderr, "tensor host reclaim vision mismatch: tight_why='%s' rec_why='%s' pin=%llu/%llu\n",
                         tp_tight.why.c_str(), tp_reclaimed.why.c_str(),
                         (unsigned long long) tp_reclaimed.host.pinned,
                         (unsigned long long) tp_direct.host.pinned);
            ++failures;
        }
        // Single-card --vision: tight 3 GiB uses ring staging; reclaiming 61 GiB upgrades to full staging.
        available = 3 * GiB;
        basalt::platform::host_available_memory(live_hm);
        basalt::model::MemoryAsk v;
        v.req.paths = {"vision"};
        v.req.vram_reserve_given = true;
        v.req.vram_reserve_mib = 512;
        v.req.vision = true;
        v.req.reproducible = true;   // isolate vision staging from routed_room_opens
        v.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        v.context = 32768;
        v.kv = "fp8";
        basalt::model::apply_host_reclaim(v, live_hm, 0, phys_total);
        basalt::model::MemoryPlan v_tight, v_reclaimed;
        plan_memory(v, v_tight);
        basalt::model::apply_host_reclaim(v, live_hm, 61 * GiB, phys_total);
        plan_memory(v, v_reclaimed);
        const uint64_t delta = ImageEncoder::staged_bytes_full(pack.geo) - ImageEncoder::staged_bytes_ring(pack.geo);
        if (!v_tight.why.empty() || !v_reclaimed.why.empty() || v_reclaimed.host.pinned - v_tight.host.pinned != delta) {
            std::fprintf(stderr, "single-card vision host reclaim mismatch: tight=%llu rec=%llu want_delta=%llu\n",
                         (unsigned long long) v_tight.host.pinned, (unsigned long long) v_reclaimed.host.pinned,
                         (unsigned long long) delta);
            ++failures;
        }
    }
    // Split-domain cgroup with high --ram-reserve-mib: apply_host_reclaim keeps raw requested reclaim so mistral5 clamps
    // host domain to phys (128G) and leaf cgroup to 72G independently, holding every expert in RAM without false SSD spill.
    {
        phys_total = 128 * GiB;
        reserve_bytes = 32 * GiB;
        available = 40 * GiB;
        container = 60 * GiB;
        container_limit = 72 * GiB;
        basalt::platform::HostMemory live_hm;
        basalt::platform::host_available_memory(live_hm);
        basalt::model::MemoryAsk cg;
        cg.req.paths = {"metadata"};
        cg.req.vram_reserve_given = true;
        cg.req.vram_reserve_mib = 512;
        cg.req.reproducible = true;
        cg.cards = {{0, 0, 14 * GiB, 16 * GiB}};
        cg.context = 32768;
        cg.kv = "fp8";
        basalt::model::apply_host_reclaim(cg, live_hm, 60 * GiB, phys_total);
        basalt::model::MemoryPlan cg_reclaimed, cg_direct;
        basalt::models::mistral5::plan_memory(cg, cg_reclaimed);
        available = 100 * GiB;
        container = 72 * GiB;
        basalt::platform::HostMemory direct_hm;
        basalt::platform::host_available_memory(direct_hm);
        basalt::model::apply_host_reclaim(cg, direct_hm, 0, phys_total);
        basalt::models::mistral5::plan_memory(cg, cg_direct);
        if (!cg_reclaimed.why.empty() || !cg_direct.why.empty() ||
            cg_reclaimed.host.expert_bytes != experts * unit ||
            cg_reclaimed.host.expert_bytes != cg_direct.host.expert_bytes ||
            cg_reclaimed.cards[0].experts != cg_direct.cards[0].experts) {
            std::fprintf(stderr, "mistral5 split-domain cgroup reclaim mismatch: rec=%llu direct=%llu want=%llu\n",
                         (unsigned long long) cg_reclaimed.host.expert_bytes,
                         (unsigned long long) cg_direct.host.expert_bytes,
                         (unsigned long long) (experts * unit));
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
