// Mistral 5's real dry run and shared tier planner, with fixed pack metadata, host readings and workspace sizes.
// The CPU test links neither the loader nor the kernels that query the device for scratch sizes.
#include "models/mistral5/model.hpp"
#include "models/mistral5/prompt.hpp"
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
}  // namespace

namespace basalt::platform {
bool host_available_memory(HostMemory& h, const std::string&, const std::string&, const std::string&) {
    h.host_available = h.host_pinnable = h.available = h.pinnable = available;
    return true;
}
uint64_t total_physical_memory() { return physical; }
uint64_t ram_reserve() { return 2 * GiB; }
}  // namespace basalt::platform

namespace basalt::core {
uint64_t ram_padded(uint64_t) { std::abort(); }
void PeerExperts::set_capacity(int64_t) {}
uint64_t PeerExperts::device_overhead_bytes(int64_t, int64_t) { return 0; }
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
int verify_window_rows(const model::LoadRequest&, int) { std::abort(); }
uint64_t tp_slot_bytes(const Geometry&, bool, int) { std::abort(); }
uint64_t batch_bytes(const Geometry&, int, int, int64_t, bool, bool, bool) { std::abort(); }

// Split dry-run cases use these fixed workspace sizes.
uint64_t PromptPath::reserve_bytes(const Geometry&, int64_t context) {
    // The reservation test uses a literal 64 MiB home buffer plus the real 256 MiB launch margin.
    // Other dry-run cases retain the original 64 MiB stub.
    return context == 0x5eed ? 320 * kMiB : 64 * kMiB;
}
uint64_t PromptPath::buffer_bytes(const Geometry&, int64_t, int rows) { return (uint64_t) rows * 4096 + 32 * kMiB; }
uint64_t card_window_bytes(const Geometry&, int, int, int64_t) { return 4 * kMiB; }
uint64_t batch_card_bytes(const Geometry&, int, int64_t, int) { return 0; }
uint64_t batch_card_table_bytes(const Geometry&, int) { return 0; }
uint64_t batch_main_bytes(const Geometry&, int, int64_t, bool) { return 0; }

bool open_pack(const std::string&, Pack& p, std::string&) {
    p.geo.n_moe = layers;
    p.geo.n_expert = experts;
    p.geo.n_used = 10;
    p.geo.context_length = 262144;
    p.experts.assign(layers, ExpertLayer{39, 39, 0, blob});
    for (const char* name : {"output", "output_norm", "readout"}) p.tensors[name].bytes = 4096;
    return true;
}

Sizing size_start(const Geometry&, KvFmt, bool, int, int64_t, const model::LoadRequest&,
                  const std::vector<ExpertLayer>&, uint64_t) { return {}; }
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

int test_prefill_reserve_matches_existing() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (ok) return;
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    };
    m5::Geometry g;
    g.n_embd = 2048;
    g.n_used = 2;
    g.n_expert = 8;
    g.n_moe = 2;
    // This context selects the literal reservation fixture above.  The expected values are hand-computed:
    // buffer_bytes(kHomeChunk) = 64 MiB, reserve_bytes = 320 MiB, and one pass row is 24,584 bytes.
    const int64_t ctx = 0x5eed;
    const int rows = m5::PromptPath::kHomeChunk;
    const int short_rows = 1024;
    const uint64_t one = m5::PromptPath::reserve_bytes_for_rows(g, ctx, rows, 1);
    const uint64_t short_one = m5::PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 1);
    const uint64_t multi = m5::PromptPath::reserve_bytes_for_rows(g, ctx, rows, 3);
    const uint64_t short_multi = m5::PromptPath::reserve_bytes_for_rows(g, ctx, short_rows, 2);
    check(one == 335544320ULL, "the real PromptPath one-chunk home reservation is 320 MiB");
    check(short_one == 306184192ULL, "the real PromptPath different-row reservation keeps the 256 MiB margin");
    check(multi == 738328576ULL, "three real PromptPath chunks add two hand-computed pass rows");
    check(short_multi == 331358208ULL, "two real PromptPath chunks use the actual different-row pass width");
    return failures;
}



int main() {
    basalt::model::MemoryAsk ask;
    ask.req.paths = {"metadata"};
    ask.req.vram_reserve_given = true;
    ask.req.vram_reserve_mib = 512;
    ask.cards = {{0, 0, 14 * GiB, 16 * GiB}};
    ask.context = 32768;
    ask.kv = "fp8";
    int failures = 0;
    failures += test_prefill_reserve_matches_existing();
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

    return failures ? 1 : 0;
}
