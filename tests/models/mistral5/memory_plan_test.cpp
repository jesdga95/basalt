// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/routed_split.hpp"
#include "models/mistral5/split_plan.hpp"

#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstdlib>

namespace {
constexpr uint64_t GiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int layers = 28, experts = 512;
constexpr uint64_t blob = 3342336;   // two MXFP4 matrices of 768 x 4096
constexpr uint64_t unit = layers * blob;
uint64_t available = 50 * GiB;
uint64_t physical = 64 * GiB;
uint64_t container = ~uint64_t{0};
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    h.cgroup_available = container;
    return true;
}
uint64_t total_physical_memory() { return physical; }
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

// Linker stubs only, so split_plan.cpp links without prompt.cpp; they are not reservation validation.
// The real PromptPath reservation is tested in mistral5_split_test, which links model_mistral5.
uint64_t PromptPath::reserve_bytes(const Geometry&, int64_t) { return 64 * kMiB; }
uint64_t PromptPath::buffer_bytes(const Geometry&, int64_t, int rows) { return (uint64_t) rows * 4096 + 32 * kMiB; }
uint64_t card_window_bytes(const Geometry&, int, int, int64_t) { return 4 * kMiB; }
uint64_t batch_card_bytes(const Geometry&, int, int64_t, int) { return 0; }
uint64_t batch_card_table_bytes(const Geometry&, int) { return 0; }
uint64_t batch_main_bytes(const Geometry&, int, int64_t, bool) { return 0; }

bool open_pack(const std::string& path, Pack& p, std::string&) {
    if (path == "split") {   // the two-block pack the split dry run plans, for the free entry point
        p.geo.n_embd = 2048;
        p.geo.n_ff = 2048;
        p.geo.n_vocab = 1024;
        p.geo.context_length = 4096;
        p.geo.n_head = 8;
        p.geo.head_dim = 256;
        p.geo.idx_heads = 4;
        p.geo.idx_dim = 128;
        p.geo.top_k = 256;
        p.geo.gdp.heads = 4;
        p.geo.gdp.n = 2;
        p.geo.gdp.conv = 3;
        p.geo.n_expert = 8;
        p.geo.n_used = 2;
        p.geo.n_ff_exp = 512;
        p.geo.n_latent = 512;
        Block b;
        b.layer = 0;
        b.kind = Kind::Gdp;
        b.moe = p.geo.n_moe++;
        p.geo.blocks.push_back(b);
        b.layer = 1;
        b.kind = Kind::Sdsa;
        b.moe = p.geo.n_moe++;
        p.geo.blocks.push_back(b);
        const auto add_tensor = [&](const std::string& name, uint64_t bytes) {
            TensorRef t;
            t.name = name;
            t.bytes = bytes;
            p.tensors[name] = t;
        };
        add_tensor("output", 16 * kMiB);
        add_tensor("output_norm", 0);
        add_tensor("readout", 0);
        for (const Block& bl : p.geo.blocks) {
            const std::string n = "blk." + std::to_string(bl.layer) + ".";
            add_tensor(n + "ffn_up", 64 * kMiB);
            add_tensor(n + "ffn_down", 0);
            for (const char* k : {"attn_norm", "attn_read", "attn_write", "attn_retain", "ffn_norm", "ffn_read", "ffn_write",
                                  "ffn_retain", "moe_read", "moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router",
                                  "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down", "attn_out", "idx_q", "idx_kw",
                                  "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
                add_tensor(n + k, 0);
            if (bl.kind == Kind::Gdp) {
                for (const char* k : {"gdp_in", "gdp_out", "gdp_ab", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"})
                    add_tensor(n + k, 0);
            } else {
                for (const char* k : {"attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm",
                                      "idx_k_norm_b"})
                    add_tensor(n + k, 0);
            }
        }
        p.experts.assign((size_t) p.geo.n_moe, ExpertLayer{39, 39, 0, 8 * kMiB});
        return true;
    }
    if (path == "vision") {
        p.geo.vision = true;
        p.geo.v_width = 1024;
        p.geo.v_ff = 4096;
        p.geo.v_patch = 16;
        p.geo.v_layers = 4;
        // The dry run checks vision-tensor presence (vision_missing) before pricing the staged encoder.
        for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
            p.tensors[n].bytes = 1;
        for (int l = 0; l < p.geo.v_layers; ++l)
            for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
                p.tensors["v.blk." + std::to_string(l) + "." + n].bytes = 1;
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
namespace m5 = basalt::models::mistral5;
namespace model = basalt::model;

// PromptPath reservation is validated against the real prompt.cpp in mistral5_split_test
// (which links model_mistral5); this target keeps only the linker stubs below.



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
    // Split dry run: each card's expert tier is sized by plan_tier, honoring the RAM budget and mmap-backed experts.
    {
        m5::Geometry g;
        g.n_embd = 2048;
        g.n_ff = 2048;
        g.n_vocab = 1024;
        g.context_length = 4096;
        g.n_head = 8;
        g.head_dim = 256;
        g.idx_heads = 4;
        g.idx_dim = 128;
        g.top_k = 256;
        g.gdp.heads = 4;
        g.gdp.n = 2;
        g.gdp.conv = 3;
        g.n_expert = 8;
        g.n_used = 2;
        g.n_ff_exp = 512;
        g.n_latent = 512;
        m5::Block b;
        b.layer = 0;
        b.kind = m5::Kind::Gdp;
        b.moe = g.n_moe++;
        g.blocks.push_back(b);
        b.layer = 1;
        b.kind = m5::Kind::Sdsa;
        b.moe = g.n_moe++;
        g.blocks.push_back(b);
        m5::Pack pack;
        pack.geo = g;
        const auto add_tensor = [&](const std::string& name, uint64_t bytes) {
            m5::TensorRef t;
            t.name = name;
            t.bytes = bytes;
            pack.tensors[name] = t;
        };
        add_tensor("output", 16 * kMiB);
        add_tensor("output_norm", 0);
        add_tensor("readout", 0);
        for (const m5::Block& bl : g.blocks) {
            const std::string n = "blk." + std::to_string(bl.layer) + ".";
            add_tensor(n + "ffn_up", 64 * kMiB);
            add_tensor(n + "ffn_down", 0);
            for (const char* k : {"attn_norm", "attn_read", "attn_write", "attn_retain", "ffn_norm", "ffn_read", "ffn_write",
                                  "ffn_retain", "moe_read", "moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router",
                                  "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down", "attn_out", "idx_q", "idx_kw",
                                  "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
                add_tensor(n + k, 0);
            if (bl.kind == m5::Kind::Gdp) {
                for (const char* k : {"gdp_in", "gdp_out", "gdp_ab", "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"})
                    add_tensor(n + k, 0);
            } else {
                for (const char* k : {"attn_qkv", "attn_out", "idx_q", "idx_kw", "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b"})
                    add_tensor(n + k, 0);
            }
        }
        pack.experts.assign((size_t) g.n_moe, m5::ExpertLayer{39, 39, 0, 8 * kMiB});
        available = 50 * GiB;
        model::MemoryAsk sask;
        sask.req.gpus.mode = basalt::program::GpuMode::Split;
        sask.req.gpus.given.assign(2, 0.5);
        sask.req.vram_reserve_given = true;
        sask.req.vram_reserve_mib = 256;
        sask.context = 4096;
        sask.kv = "fp8";
        sask.host_available = available;
        sask.cards = {{0, 0, 8 * GiB, 16 * GiB, 0}, {1, 1, 8 * GiB, 16 * GiB, 0}};
        const auto plan_split = [&](const model::MemoryAsk& a) {
            model::MemoryPlan out;
            m5::plan_memory_from_pack(a, pack, out);
            return out;
        };
        const model::MemoryPlan plain = plan_split(sask);
        if (!(plain.reason.empty() && plain.why.empty() && plain.cards.size() == 2 &&
              plain.cards[0].experts + plain.cards[1].experts + plain.host.experts == plain.experts_total &&
              plain.host.expert_bytes == plain.experts_total_bytes)) {
            std::fprintf(stderr, "split plain plan: why '%s' reason '%s' cards %zu experts %lld/%lld host %lld/%llu total %lld/%llu\n",
                         plain.why.c_str(), plain.reason.c_str(), plain.cards.size(),
                         (long long) (plain.cards.size() > 0 ? plain.cards[0].experts : -1),
                         (long long) (plain.cards.size() > 1 ? plain.cards[1].experts : -1), (long long) plain.host.experts,
                         (unsigned long long) plain.host.expert_bytes, (long long) plain.experts_total,
                         (unsigned long long) plain.experts_total_bytes);
            ++failures;
        }
        model::MemoryAsk bask = sask;
        bask.req.resident_budget = 16 * kMiB;   // two experts a layer on each one-layer card
        const model::MemoryPlan budget = plan_split(bask);
        if (!(budget.why.empty() && budget.cards.size() == 2 && budget.host.expert_bytes == 32 * kMiB)) {
            std::fprintf(stderr, "split budget plan: why '%s' cards %zu host bytes %llu (want %llu)\n", budget.why.c_str(),
                         budget.cards.size(), (unsigned long long) budget.host.expert_bytes,
                         (unsigned long long) (32 * kMiB));
            ++failures;
        }
        model::MemoryAsk mask = sask;
        mask.req.mmap_experts = true;
        const model::MemoryPlan mapped = plan_split(mask);
        if (!(mapped.why.empty() && mapped.cards.size() == 2 && mapped.host.expert_bytes == 0 &&
              mapped.cards[0].experts + mapped.cards[1].experts == mapped.experts_total)) {
            std::fprintf(stderr, "split mmap plan: why '%s' cards %zu host bytes %llu cards experts %lld/%lld\n",
                         mapped.why.c_str(), mapped.cards.size(), (unsigned long long) mapped.host.expert_bytes,
                         (long long) (mapped.cards.size() > 0 ? mapped.cards[0].experts : -1),
                         (long long) (mapped.cards.size() > 1 ? mapped.cards[1].experts : -1));
            ++failures;
        }
        model::MemoryAsk hostvmm = sask;
        hostvmm.req.kv_host_vmm = true;
        const model::MemoryPlan refused = plan_split(hostvmm);
        if (refused.why != "--kv-resident host is not supported with --gpu-mode split") {
            std::fprintf(stderr, "split host-VMM plan: why '%s' (want the split host-VMM refusal)\n", refused.why.c_str());
            ++failures;
        }
    }
    // Planned pinned host buffers (embedding + vision staging) are deducted from current host availability before
    // each split card's tier is sized, while total capacity keeps its own calculation.
    {
        m5::Geometry gt;
        gt.n_embd = 2048;
        gt.n_ff = 2048;
        gt.n_vocab = 1024;
        gt.context_length = 4096;
        gt.n_head = 8;
        gt.head_dim = 256;
        gt.idx_heads = 4;
        gt.idx_dim = 128;
        gt.top_k = 256;
        gt.gdp.heads = 4;
        gt.gdp.n = 2;
        gt.gdp.conv = 3;
        gt.n_expert = 8;
        gt.n_used = 2;
        gt.n_ff_exp = 512;
        gt.n_latent = 512;
        for (int i = 0; i < 6; ++i) {
            m5::Block b;
            b.layer = i;
            b.kind = m5::Kind::Gdp;
            b.moe = gt.n_moe++;
            gt.blocks.push_back(b);
        }
        gt.vision = true;
        gt.v_layers = 1;
        gt.v_width = 768;
        gt.v_ff = 2048;
        gt.v_heads = 12;
        gt.v_patch = 14;
        gt.v_image = 1540;
        gt.v_merge = 2;
        m5::Pack tp;
        tp.geo = gt;
        const auto add = [&](const std::string& name, uint64_t bytes) {
            m5::TensorRef t;
            t.name = name;
            t.bytes = bytes;
            tp.tensors[name] = t;
        };
        add("output", 16 * kMiB);
        add("output_norm", 0);
        add("readout", 0);
        for (const m5::Block& bl : gt.blocks) {
            const std::string n = "blk." + std::to_string(bl.layer) + ".";
            add(n + "ffn_up", 64 * kMiB);
            add(n + "ffn_down", 0);
            for (const char* k : {"attn_norm", "attn_read", "attn_write", "attn_retain", "ffn_norm", "ffn_read", "ffn_write",
                                  "ffn_retain", "moe_read", "moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router",
                                  "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down", "attn_out", "idx_q", "idx_kw",
                                  "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b", "gdp_in", "gdp_out", "gdp_ab",
                                  "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"})
                add(n + k, 0);
        }
        tp.experts.assign((size_t) gt.n_moe, m5::ExpertLayer{39, 39, 0, 8 * kMiB});
        for (const char* n : {"v.patch_embd", "v.ln_pre", "v.pre_proj_norm", "v.merger", "v.adapter_in", "v.adapter_out"})
            add(n, 1);
        for (int l = 0; l < gt.v_layers; ++l)
            for (const char* n : {"attn_qkv", "attn_out", "ffn_gate_up", "ffn_down", "attn_norm", "ffn_norm"})
                add("v.blk." + std::to_string(l) + "." + n, 1);
        const uint64_t emb = 8 * kMiB;
        add("token_embd", emb);
        const uint64_t pinned = emb + m5::ImageEncoder::staged_bytes_ring(gt);
        const uint64_t card_ram = (uint64_t) (gt.n_moe / 2) * 8 * kMiB;
        available = basalt::core::plan_reserve(basalt::platform::ram_reserve()) + pinned + 8 * card_ram;
        physical = 64 * GiB;
        model::MemoryAsk task;
        task.req.gpus.mode = basalt::program::GpuMode::Split;
        task.req.gpus.given.assign(2, 0.5);
        task.req.gpus.diag_cut = 3;
        task.req.vram_reserve_given = true;
        task.req.vram_reserve_mib = 256;
        task.req.vision = true;
        task.context = 4096;
        task.kv = "fp8";
        task.host_available = available;
        task.cards = {{0, 0, 8 * GiB, 16 * GiB, 0}, {1, 1, 8 * GiB, 16 * GiB, 0}};
        model::MemoryPlan out;
        m5::plan_memory_from_pack(task, tp, out);
        if (!(out.reason.empty() && out.why.empty() && out.cards.size() == 2 && out.host.pinned == pinned &&
              out.host.expert_bytes == 0 && out.host.experts == 0 && out.cards[0].experts == 8 * 3 &&
              out.cards[1].experts == 8 * 3)) {
            std::fprintf(stderr, "tight pinned host plan: why '%s' reason '%s' cards %zu pinned %llu (want %llu) host bytes %llu experts %lld/%lld host %lld\n",
                         out.why.c_str(), out.reason.c_str(), out.cards.size(), (unsigned long long) out.host.pinned,
                         (unsigned long long) pinned, (unsigned long long) out.host.expert_bytes,
                         (long long) (out.cards.size() > 0 ? out.cards[0].experts : -1),
                         (long long) (out.cards.size() > 1 ? out.cards[1].experts : -1), (long long) out.host.experts);
            ++failures;
        }
    }

    // Per-slice host-RAM caps: each split card shares the whole machine's expert-RAM room by layer count.
    {
        m5::Geometry ga;
        ga.n_embd = 2048;
        ga.n_ff = 2048;
        ga.n_vocab = 1024;
        ga.context_length = 4096;
        ga.n_head = 8;
        ga.head_dim = 256;
        ga.idx_heads = 4;
        ga.idx_dim = 128;
        ga.top_k = 256;
        ga.gdp.heads = 4;
        ga.gdp.n = 2;
        ga.gdp.conv = 3;
        ga.n_expert = 8;
        ga.n_used = 2;
        ga.n_ff_exp = 512;
        ga.n_latent = 512;
        for (int i = 0; i < 7; ++i) {
            m5::Block b;
            b.layer = i;
            b.kind = m5::Kind::Gdp;
            b.moe = ga.n_moe++;
            ga.blocks.push_back(b);
        }
        m5::Pack ap;
        ap.geo = ga;
        const auto add = [&](const std::string& name, uint64_t bytes) {
            m5::TensorRef t;
            t.name = name;
            t.bytes = bytes;
            ap.tensors[name] = t;
        };
        add("output", 1 * kMiB);
        add("output_norm", 0);
        add("readout", 0);
        for (const m5::Block& bl : ga.blocks) {
            const std::string n = "blk." + std::to_string(bl.layer) + ".";
            add(n + "ffn_up", 1 * kMiB);
            add(n + "ffn_down", 0);
            for (const char* k : {"attn_norm", "attn_read", "attn_write", "attn_retain", "ffn_norm", "ffn_read", "ffn_write",
                                  "ffn_retain", "moe_read", "moe_norm", "moe_router_bias", "moe_lat_norm", "moe_router",
                                  "moe_lat_down", "moe_lat_up", "shexp_up", "shexp_down", "attn_out", "idx_q", "idx_kw",
                                  "idx_q_norm", "idx_q_norm_b", "idx_k_norm", "idx_k_norm_b", "gdp_in", "gdp_out", "gdp_ab",
                                  "gdp_conv", "gdp_a_log", "gdp_dt_bias", "gdp_norm"})
                add(n + k, 0);
        }
        ap.experts.assign((size_t) ga.n_moe, m5::ExpertLayer{39, 39, 0, 1 * kMiB});
        available = 50 * GiB;
        physical = 4 * GiB + 116 * kMiB;
        model::MemoryAsk aask;
        aask.req.gpus.mode = basalt::program::GpuMode::Split;
        aask.req.gpus.given.assign(2, 0.5);
        aask.req.gpus.diag_cut = 4;
        aask.req.vram_reserve_given = true;
        aask.req.vram_reserve_mib = 256;
        aask.context = 4096;
        aask.kv = "fp8";
        aask.host_available = available;
        aask.cards = {{0, 0, 8 * GiB, 16 * GiB, 0}, {1, 1, 8 * GiB, 16 * GiB, 0}};
        model::MemoryPlan out;
        m5::plan_memory_from_pack(aask, ap, out);
        if (!(out.reason.empty() && out.why.empty() && out.cards.size() == 2 && out.host.expert_bytes == 0 &&
              out.host.experts == 0 && out.cards[0].experts == 8 * 4 && out.cards[1].experts == 8 * 3)) {
            std::fprintf(stderr, "asymmetric slice cap plan: why '%s' reason '%s' cards %zu host bytes %llu experts %lld/%lld host %lld\n",
                         out.why.c_str(), out.reason.c_str(), out.cards.size(), (unsigned long long) out.host.expert_bytes,
                         (long long) (out.cards.size() > 0 ? out.cards[0].experts : -1),
                         (long long) (out.cards.size() > 1 ? out.cards[1].experts : -1), (long long) out.host.experts);
            ++failures;
        }
    }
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
    // The free entry point dispatches Split to the split-aware planner, and check_ask's
    // --diag-gpu-same refusal reaches One and Peer through it (not only plan_memory_from_pack).
    {
        available = 50 * GiB;
        model::MemoryAsk sask;
        sask.req.paths = {"split"};
        sask.req.gpus.mode = basalt::program::GpuMode::Split;
        sask.req.gpus.given.assign(2, 0.5);
        sask.req.vram_reserve_given = true;
        sask.req.vram_reserve_mib = 256;
        sask.context = 4096;
        sask.kv = "fp8";
        sask.host_available = available;
        sask.cards = {{0, 0, 8 * GiB, 16 * GiB, 0}, {1, 1, 8 * GiB, 16 * GiB, 0}};
        model::MemoryPlan out;
        basalt::models::mistral5::plan_memory(sask, out);
        if (!(out.reason.empty() && out.why.empty() && out.cards.size() == 2 && out.cards[0].role == "main" &&
              out.cards[1].role == "split" &&
              out.cards[0].experts + out.cards[1].experts + out.host.experts == out.experts_total &&
              out.host.expert_bytes == out.experts_total_bytes)) {
            std::fprintf(stderr, "free plan_memory split dispatch: why '%s' reason '%s' cards %zu roles %s/%s experts %lld/%lld host %lld/%llu total %lld/%llu\n",
                         out.why.c_str(), out.reason.c_str(), out.cards.size(),
                         out.cards.size() > 0 ? out.cards[0].role.c_str() : "-",
                         out.cards.size() > 1 ? out.cards[1].role.c_str() : "-",
                         (long long) (out.cards.size() > 0 ? out.cards[0].experts : -1),
                         (long long) (out.cards.size() > 1 ? out.cards[1].experts : -1), (long long) out.host.experts,
                         (unsigned long long) out.host.expert_bytes, (long long) out.experts_total,
                         (unsigned long long) out.experts_total_bytes);
            ++failures;
        }
        const auto diag_same = [&](basalt::program::GpuMode mode, size_t ncards) {
            model::MemoryAsk a;
            a.req.paths = {"metadata"};
            a.req.gpus.mode = mode;
            a.req.gpus.diag_same = true;
            a.context = 4096;
            a.kv = "fp8";
            a.host_available = available;
            for (size_t i = 0; i < ncards; ++i) a.cards.push_back({(int) i, (int) i, 8 * GiB, 16 * GiB, 0});
            model::MemoryPlan p;
            basalt::models::mistral5::plan_memory(a, p);
            if (p.reason.find("--diag-gpu-same needs --gpu-mode split") == std::string::npos || !p.cards.empty()) {
                std::fprintf(stderr, "free plan_memory --diag-gpu-same (%s): reason '%s' cards %zu\n",
                             mode == basalt::program::GpuMode::One ? "one" : "peer", p.reason.c_str(), p.cards.size());
                ++failures;
            }
        };
        diag_same(basalt::program::GpuMode::One, 1);
        diag_same(basalt::program::GpuMode::Peer, 2);
    }
    return failures ? 1 : 0;
}
