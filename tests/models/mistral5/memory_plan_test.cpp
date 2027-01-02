// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"
#include "tiny_pack.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB, container = ~uint64_t{0};

// A pack with an MTP block and the block drafter's section, and what that drafter takes.
const std::string drafter_pack = std::string(BASALT_TEST_TMPDIR) + "/mistral5_plan_dflash2.basalt";
constexpr int vocab = 131072;
constexpr uint64_t MiB = 1ull << 20, drafter_weights = 1100 * MiB, draft_rows = 64 * MiB, drafter_work = 300 * MiB;
bool drafter_ok = true;
int work_head_rows = 0, work_window_rows = 0, work_slots = 0;
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    h.cgroup_available = container;
    return true;
}
uint64_t total_physical_memory() { return 64 * GiB; }
uint64_t ram_reserve() { return 2 * GiB; }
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

bool Dflash::parse(const core::Json&, const Geometry&, uint64_t section_bytes, DflashGeometry& d, std::string& err) {
    if (section_bytes == 0) std::abort();
    d.block = 16;
    if (!drafter_ok) err = "dflash2: a record this engine does not run";
    return drafter_ok;
}
uint64_t Dflash::weight_bytes(const Pack&) { return drafter_weights; }
uint64_t Dflash::work_bytes(const DflashGeometry&, const Geometry&, int head_rows, int window_rows, int slots) {
    work_head_rows = head_rows, work_window_rows = window_rows, work_slots = slots;
    return drafter_work;
}
uint64_t draft_rows_bytes(const Geometry&, size_t) { return draft_rows; }

bool open_drafter_pack(Pack& p, std::string& err) {
    p.geo.mtp_layers = 1;
    p.geo.mtp_depth = 3;
    p.geo.n_vocab = vocab;
    p.experts.push_back(p.experts.back());
    for (const char* name : {"enorm", "hnorm", "norm", "attn_norm", "ffn_norm", "eh_proj", "attn_qkv", "attn_out", "idx_q", "idx_kw",
                             "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b", "moe_norm", "moe_router_bias",
                             "moe_lat_norm", "moe_router", "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down"})
        p.tensors[std::string("mtp.") + name].bytes = MiB;
    return p.file.open(drafter_pack, err);
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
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
    return path != drafter_pack || open_drafter_pack(p, err);
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>&, uint64_t) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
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

namespace {
// The block drafter's start against the same pack's starts that keep the MTP block or run no drafter.
int check_drafter() {
    using basalt::program::GpuMode;
    if (!write_tiny_pack(drafter_pack, "dflash2")) {
        std::fprintf(stderr, "cannot write %s\n", drafter_pack.c_str());
        return 1;
    }
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) std::fprintf(stderr, "block drafter: %s\n", what), ++failures;
    };
    available = 60 * GiB;
    const auto plan = [&](int spec, int sessions = 1, GpuMode mode = GpuMode::One, uint64_t free = 14 * GiB) {
        basalt::model::MemoryAsk ask;
        ask.req.paths = {drafter_pack};
        ask.req.vram_reserve_given = true;
        ask.req.vram_reserve_mib = 512;
        ask.req.spec = spec;
        ask.req.sessions = sessions;
        ask.req.gpus.mode = mode;
        ask.cards = {{0, 0, free, 16 * GiB}};
        ask.req.gpus.cards = {{0, {}, 0, "main", free}};
        if (mode != GpuMode::One) {
            ask.req.gpus.cards.push_back({1, {}, 1, "second", 14 * GiB});
            ask.req.peer_reserve_mib = 512;
            ask.cards.push_back({1, 1, 14 * GiB, 16 * GiB});
        }
        ask.context = 32768;
        ask.kv = "fp8";
        ask.host_available = available;
        basalt::model::MemoryPlan p;
        basalt::models::mistral5::plan_memory(ask, p);
        return p;
    };
    const int64_t target = (int64_t) layers * experts, with_mtp = target + experts;
    const auto off = plan(0), block = plan(16);
    check(off.reason.empty() && off.why.empty() && block.reason.empty() && block.why.empty(), "a start that fits is refused");
    if (off.cards.empty() || block.cards.empty()) return failures + 1;
    const uint64_t plain = off.cards[0].weights;
    check(off.experts_total == target && off.cards[0].workspace == 0, "--spec 0 counts a drafter");
    check(block.experts_total == target, "the MTP block's experts stay");
    check(block.cards[0].weights == plain + drafter_weights + draft_rows, "its weights");
    check(block.cards[0].workspace == drafter_work, "its scratch and rings");
    check(block.cards[0].experts < off.cards[0].experts, "the expert copies do not make room for it");
    check(work_head_rows == vocab && work_window_rows == basalt::models::mistral5::kRows, "the rows its scratch is sized for");

    // the tier keeps the scratch and rings free: a card a byte short of them is refused for the context's room
    const uint64_t least = block.cards[0].weights + 512 * MiB + drafter_work;
    const char* room = "available after weights";
    check(plan(16, 1, GpuMode::One, least - 1).why.find(room) != std::string::npos, "a card short of its scratch is taken");
    check(plan(16, 1, GpuMode::One, least).why.find(room) == std::string::npos, "a card with its scratch's room is refused for it");

    // several slots run it as one does, their rings beside the scratch
    for (const auto& p : {plan(16, 2), plan(16, 2, GpuMode::Peer)}) {
        check(p.reason.empty() && p.experts_total == target, "a start of several slots keeps the MTP block's experts");
        check(!p.cards.empty() && p.cards[0].weights == block.cards[0].weights, "a start of several slots leaves the block drafter out");
        check(work_slots == 2, "the slots its rings are counted for");
    }
    check(plan(4, 1, GpuMode::Tensor).experts_total == with_mtp, "a tensor pair leaves the MTP block's experts out");
    // beside a peer the block drafter runs as on one card
    const auto peer = plan(16, 1, GpuMode::Peer);
    check(peer.reason.empty() && peer.experts_total == target, "a peer start keeps the MTP block's experts");
    check(!peer.cards.empty() && peer.cards[0].weights == block.cards[0].weights && peer.cards[0].workspace == drafter_work,
          "a peer start leaves the block drafter out");

    drafter_ok = false;
    check(plan(16).reason == "mistral5: dflash2: a record this engine does not run", "a refused record's message");
    check(plan(0).reason.empty() && plan(4, 1, GpuMode::Tensor).reason.empty(), "a start without the block drafter reads its record");
    drafter_ok = true;
    std::remove(drafter_pack.c_str());
    return failures;
}
}  // namespace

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
    // The card holds 143 copies per layer or 86 homes. One byte short of full RAM coverage switches to homes. With experts
    // in the file the budget also pays for the places' slack.
    check(GiB, 11, 86);
    check(30 * GiB, 343, 86);
    check(unit - 1, 0, 86);
    check(experts * unit - 1, experts - 86, 86);
    check(experts * unit, experts, 143);
    check(64 * GiB, experts, 143);
    check(0, experts, 143);
    check(0, experts, 16, 448);
    check(30 * GiB, 343, 16, 448);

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
    failures += check_drafter();
    return failures ? 1 : 0;
}
