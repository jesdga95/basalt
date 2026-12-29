// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/routed_split.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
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
uint64_t available = 50 * GiB, container = ~uint64_t{0};
bool allow_tensor = false;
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
size_t mx_vproxy_bytes(int, int64_t) { return 16ull << 20; }
size_t mx_vhead_scratch_bytes() { return 4ull << 20; }
bool mx_vhead_supported(int, int, int) { return allow_tensor; }
}  // namespace basalt::kernels

namespace basalt::models::mistral5 {
TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int, bool, int, const std::vector<float>&, int) {
    TpSlotSplit s;
    for (int r = 0; r < 2; ++r) {
        const int64_t per = std::min<int64_t>(n_expert, avail[r] / std::max(1, n_moe));
        s.counts[r].assign((size_t) n_moe, per);
    }
    return s;
}
std::vector<float> tp_layer_slot_weights(int n) { return std::vector<float>((size_t) n, 1.0f); }
uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t, int, int, int) { return floor + (16ull << 20); }
int verify_window_rows(const model::LoadRequest& req, int) {
    if (req.gpus.mode != program::GpuMode::Tensor) std::abort();
    return 1;
}
uint64_t tp_slot_bytes(const Geometry&, bool, int) { return 8ull << 20; }
uint64_t slot_bytes(const Geometry&, bool, int) { return 0; }
uint64_t batch_bytes(const Geometry&, int br, int vr, int64_t, bool, bool, bool, bool, bool) {
    return ((uint64_t) std::max(br, vr) + 1) << 20;
}
uint64_t tp_batch_aux_bytes(const Geometry&, int rank, int br, int, int, int64_t, bool, bool) {
    return br > 0 ? (rank == 0 ? 4ull << 20 : 2ull << 20) : 0;
}

bool open_pack(const std::string& path, Pack& p, std::string&) {
    if (path == "vision") {
        p.geo.vision = true;
        p.geo.v_width = 1024;
        p.geo.v_ff = 4096;
        p.geo.v_patch = 16;
        p.geo.v_layers = 4;
    }
    if (path == "tensor_kv") {
        p.geo.blocks.assign(8, Block{});
        for (int i = 0; i < 8; ++i) {
            Block& b = p.geo.blocks[(size_t) i];
            b.layer = i;
            b.kind = Kind::Sdsa;
            const std::string n = "blk." + std::to_string(i) + ".";
            for (const char* t : {"attn_norm", "attn_read", "attn_write", "attn_retain", "attn_qkv", "attn_out",
                                  "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
                p.tensors[n + t].bytes = 4096;
        }
    }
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
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    const uint64_t idx = (kIdxRowBytes + 15ull) & ~15ull;
    const uint64_t kv_b = (kv_row_bytes(kv) + 15ull) & ~15ull;
    const uint64_t mtp_b = mtp ? (((kv_row_bytes(KvFmt::Bf16) + 15ull) & ~15ull) + idx) : 0;
    return (uint64_t) g.sdsa_layers() * (kv_b + idx) + mtp_b;
}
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
        t.req.sessions = basalt::kernels::kWindowSegsMax + 1;
        plan_memory(t, multi);
        ask.req.gpus.mode = basalt::program::GpuMode::Tensor;
        ask.req.sessions = 1;
        ask.req.vision = true;
        plan_memory(ask, missing);
        available = t.host_available = 3 * GiB;
        t.req.sessions = 1;
        plan_memory(t, tight);
        Pack pack;
        std::string err;
        open_pack("vision", pack, err);
        if (!text.why.empty() || !image.why.empty() || image.cards.size() != 2 ||
            image.host.pinned != text.host.pinned + ImageEncoder::staged_bytes_full(pack.geo) ||
            tight.host.pinned != text.host.pinned + ImageEncoder::staged_bytes_ring(pack.geo) || tight.why.empty() ||
            missing.why.find("no image encoder") == std::string::npos ||
            multi.why.find("exceeds maximum") == std::string::npos) {
            std::fprintf(stderr, "tensor vision: %s / %s / %s / %s\n", text.why.c_str(), image.why.c_str(),
                         missing.why.c_str(), multi.why.c_str());
            ++failures;
        }
    }
    // Tensor-mode --kv-resident host: 1x shared host-VMM KV RAM and per-card VRAM indexer rows.
    {
        using namespace basalt::models::mistral5;
        available = 64 * GiB;
        Geometry lg;
        lg.blocks.assign(8, Block{});
        for (Block& b : lg.blocks) b.kind = basalt::models::mistral5::Kind::Sdsa;
        const TpKvSizing dev_s = tp_kv_sizing(lg, KvFmt::Fp8, false, 32768, false);
        const TpKvSizing host_s = tp_kv_sizing(lg, KvFmt::Fp8, false, 32768, true);
        const TpKvSizing host_mtp = tp_kv_sizing(lg, KvFmt::Fp8, true, 32768, true);
        const TpKvSizing host_sh = tp_kv_sizing(lg, KvFmt::Fp8, false, 32769, true, true);
        const TpKvSizing host_mtp_sh = tp_kv_sizing(lg, KvFmt::Fp8, true, 32769, true, true);
        const uint64_t tail_s = (uint64_t) lg.sdsa_layers() *
                                (basalt::models::mistral5::kv_tail_data_bytes(KvFmt::Fp8) +
                                 basalt::models::mistral5::kv_tail_tag_bytes());
        const uint64_t tail_mtp = tail_s + basalt::models::mistral5::kv_tail_data_bytes(KvFmt::Bf16) +
                                  basalt::models::mistral5::kv_tail_tag_bytes();
        if (dev_s.vram_row != 5376 || dev_s.host_bytes != 0 || dev_s.state_slack != 0 ||
            host_s.vram_row != 1152 || host_s.host_bytes != 4224ull * 32768ull ||
            host_s.state_slack != (4ull << 20) + tail_s ||
            host_s.cells != 1152ull * 32768ull + (4ull << 20) ||
            host_mtp.vram_row != 1296 || host_mtp.host_bytes != 5248ull * 32768ull ||
            host_mtp.state_slack != (4ull << 20) + tail_mtp ||
            host_sh.vram_row != 576 || host_sh.host_bytes != 4224ull * 32769ull ||
            host_sh.cells != 1152ull * 16385ull + (4ull << 20) ||
            host_mtp_sh.vram_row != 648 || host_mtp_sh.host_bytes != 5248ull * 32769ull ||
            host_mtp_sh.cells != 1296ull * 16385ull + (4ull << 20)) {
            std::fprintf(stderr,
                         "tp_kv_sizing mismatch: dev=%llu/%llu host=%llu/%llu/%llu mtp=%llu/%llu sh=%llu/%llu\n",
                         (unsigned long long) dev_s.vram_row, (unsigned long long) dev_s.host_bytes,
                         (unsigned long long) host_s.vram_row, (unsigned long long) host_s.host_bytes,
                         (unsigned long long) host_s.state_slack,
                         (unsigned long long) host_mtp.vram_row, (unsigned long long) host_mtp.host_bytes,
                         (unsigned long long) host_sh.vram_row, (unsigned long long) host_sh.cells);
            ++failures;
        }
        basalt::model::MemoryAsk t;
        t.req.paths = {"tensor_kv"};
        t.req.gpus.mode = basalt::program::GpuMode::Tensor;
        t.req.sessions = 1;
        t.req.vram_reserve_given = true;
        t.req.vram_reserve_mib = 512;
        t.cards = {{0, 0, 14 * GiB, 16 * GiB}, {1, 1, 14 * GiB, 16 * GiB}};
        t.context = 65536;
        t.kv = "fp8";
        t.host_available = available;
        basalt::model::MemoryPlan p_dev, p_host;
        plan_memory(t, p_dev);
        t.req.kv_host_vmm = true;
        plan_memory(t, p_host);
        const bool have_hvmm =
            basalt::core::vmm::host_granularity() > 0 && basalt::core::vmm::host_mappable(1);
        const uint64_t want_tok =
            have_hvmm ? (basalt::models::mistral5::tp_idx_sharded_env() ? 576ull : 1152ull) : 5376ull;
        const uint64_t want_pin = p_dev.host.pinned + (have_hvmm ? 4224ull * 65536ull : 0ull);
        if (!p_dev.why.empty() || !p_host.why.empty() || p_host.cards.size() != 2 ||
            p_host.cards[0].kv_per_token != want_tok || p_host.cards[1].kv_per_token != want_tok ||
            p_host.host.pinned != want_pin) {
            std::fprintf(stderr,
                         "tensor host KV plan mismatch (hvmm=%d): tok=%llu/%llu pin=%llu/%llu (%s / %s)\n",
                         have_hvmm ? 1 : 0, (unsigned long long) p_host.cards[0].kv_per_token,
                         (unsigned long long) p_host.cards[1].kv_per_token,
                         (unsigned long long) p_host.host.pinned, (unsigned long long) want_pin,
                         p_dev.why.c_str(), p_host.why.c_str());
            ++failures;
        }
    }

    // Tensor mode (--gpu-mode tensor) supports --max-running 1..kWindowSegsMax and refuses above that bound.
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
        if (!tp.reason.empty() || !tp.why.empty() || tp.cards.size() != 2u ||
            tp.cards[0].kv <= prev_kv || (s <= 2 ? tp.cards[0].workspace <= prev_ws0 : tp.cards[0].workspace < prev_ws0) ||
            tp.cards[0].workspace <= tp.cards[1].workspace) {
            std::fprintf(stderr, "tensor --max-running %d failed: %s %s\n", s, tp.reason.c_str(), tp.why.c_str());
            ++failures;
        }
        prev_kv = tp.cards[0].kv;
        prev_ws0 = tp.cards[0].workspace;
    }
    task.req.sessions = basalt::kernels::kWindowSegsMax + 1;
    {
        basalt::model::MemoryPlan tp;
        basalt::models::mistral5::plan_memory(task, tp);
        if (tp.why.find("--max-running") == std::string::npos || tp.why.find("exceeds maximum") == std::string::npos) {
            std::fprintf(stderr, "tensor --max-running %d should have been refused, got: %s\n",
                         task.req.sessions, tp.why.c_str());
            ++failures;
        }
    }
    // --kv-pool N|full shape & host-VMM RAM scaling.
    {
        using namespace basalt::models::mistral5;
        Geometry g;
        g.n_moe = 28;
        for (int i = 0; i < 7; ++i) g.blocks.push_back(Block{i, i, basalt::models::mistral5::Kind::Sdsa, -1});
        const uint64_t idx_row = 8ull * ((kIdxRowBytes + 15ull) & ~15ull);
        const uint64_t full_row = cell_bytes(g, KvFmt::Fp8, true);
        const uint64_t gran = 2ull << 20;
        const uint64_t slot_fixed = 50ull << 20;
        const int64_t ctx = 1048576;
        const auto sh_host = kv_floor_shape("CUDA0", g, KvFmt::Fp8, true, 3, ctx, true, slot_fixed, 1ull << 30, gran);
        const uint64_t one_host = sh_host.plan.conv(ctx);
        const uint64_t exp_host = basalt::core::kv_pages(slot_fixed, gran) +
                                  basalt::core::kv_pages((uint64_t) ctx * idx_row, gran);
        if (one_host != exp_host || sh_host.plan.bytes(basalt::core::kKvFloorFull) != 3 * one_host ||
            sh_host.plan.bytes(2 * ctx + ctx / 2) != 2 * one_host + sh_host.plan.conv(ctx / 2)) {
            std::fprintf(stderr, "kv_floor_shape host-VMM mismatch\n");
            ++failures;
        }
        const auto sh_idx = kv_floor_shape("CUDA0", g, KvFmt::Fp8, true, 3, ctx, true, slot_fixed, 1ull << 30, gran, true);
        const uint64_t exp_idx = basalt::core::kv_pages(slot_fixed, gran) +
                                 basalt::core::kv_pages((uint64_t) ((ctx + 1) >> 1) * idx_row, gran);
        const uint64_t exp_idx_odd = basalt::core::kv_pages(slot_fixed, gran) +
                                     basalt::core::kv_pages(2ull * idx_row, gran);
        if (sh_idx.plan.conv(ctx) != exp_idx || sh_idx.plan.conv(3) != exp_idx_odd ||
            sh_idx.plan.bytes(basalt::core::kKvFloorFull) != 3 * exp_idx) {
            std::fprintf(stderr, "kv_floor_shape sharded idx mismatch\n");
            ++failures;
        }
        const auto sh_vram = kv_floor_shape("CUDA0", g, KvFmt::Fp8, true, 2, 65536, false, slot_fixed, 1ull << 30, gran);
        const uint64_t exp_vram = basalt::core::kv_pages(slot_fixed, gran) +
                                  basalt::core::kv_pages(65536ull * full_row, gran);
        if (sh_vram.plan.bytes(basalt::core::kKvFloorFull) != 2 * exp_vram) {
            std::fprintf(stderr, "kv_floor_shape VRAM mismatch\n");
            ++failures;
        }
        const uint64_t hrow = full_row - idx_row;
        if (host_kv_pool_bytes(0, 3, ctx, hrow, 123456) != 123456 ||
            host_kv_pool_bytes(basalt::core::kKvFloorFull, 3, ctx, hrow, 123456) != 3ull * ctx * hrow ||
            host_kv_pool_bytes(2 * ctx, 3, ctx, hrow, 123456) != 2ull * ctx * hrow ||
            host_kv_pool_bytes(512, 3, ctx, hrow, 123456) != (uint64_t) ctx * hrow) {
            std::fprintf(stderr, "host_kv_pool_bytes mismatch\n");
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
