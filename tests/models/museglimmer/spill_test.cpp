// tests/models/museglimmer/spill_test.cpp - CPU unit tests for Muse Glimmer single-card host-RAM offload planning
// (mapped token_embd + interleaved double-buffered PCIe layer streaming).
#include "models/museglimmer/spill.hpp"
#include "models/museglimmer/model.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;

mg::Pack make_synthetic_pack(bool with_drafter) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    mg::Pack p;
    mg::Geometry& g = p.geo;
    g.n_layers = 52;
    g.n_embd = 6656;
    g.n_ff = 19968;
    g.n_head = 32;
    g.n_kv = 2;
    g.hd = 128;
    g.window = 2048;
    g.n_vocab = 202048;
    g.context_length = 1048576;
    g.swa.assign(52, true);
    for (int l = 3; l < 52; l += 4) g.swa[(size_t) l] = false;
    const int64_t Vr = g.vocab_rows();
    auto add = [&](const std::string& name, int type, uint64_t bytes) {
        mg::TensorRef r;
        r.type = type;
        r.bytes = bytes;
        p.tensors.emplace(name, r);
    };
    add("token_embd.weight", 45, (uint64_t) nvfp4p::bytes(Vr, g.n_embd));
    add("output.weight", 45, (uint64_t) nvfp4p::bytes(Vr, g.n_embd));
    add("output_norm.weight", 30, (uint64_t) g.n_embd * 2);
    // Vision tensors that must NOT be counted in card VRAM weights
    add("v.blk.0.attn_qkv.weight", 46, 1700ull * kMiB);
    if (with_drafter) {
        g.draft.layers = 5;
        g.draft.block = 16;
        g.draft.n_head = 32;
        g.draft.n_kv = 2;
        g.draft.hd = 128;
        g.draft.n_ff = 19968;
        g.draft.conv_group = 64;
        g.draft.rank = 256;
        g.draft.window = 2048;
        add("dflash.blk.0.attn_q.weight", 45, 1780ull * kMiB);
    }
    return p;
}

}  // namespace

int main() {
    // 1. Interleaved layer ordering invariants
    {
        const auto none = mg::interleaved_spill_order(52, 0);
        int count = 0;
        for (int v : none) count += (v >= 0);
        check(count == 0, "n_spill=0 marks no layers");

        const auto ten = mg::interleaved_spill_order(52, 10);
        int seen = 0, last_idx = -1;
        for (int l = 0; l < 52; ++l) {
            if (ten[(size_t) l] >= 0) {
                check(ten[(size_t) l] == seen, "spill indices strictly increase in layer order");
                if (last_idx >= 0) check(l - last_idx >= 4, "interleaved spacing leaves VRAM layers between spills");
                last_idx = l;
                ++seen;
            }
        }
        check(seen == 10 && ten[0] == -1, "n_spill=10 marks 10 layers and leaves layer 0 on card");

        const auto all = mg::interleaved_spill_order(52, 52);
        bool all_ok = true;
        for (int l = 0; l < 52; ++l) all_ok &= (all[(size_t) l] == l);
        check(all_ok, "n_spill=52 marks every layer 0..51");
    }

    // 2. 32 GB card: zero offload (leaves 24/32 GB GPUs untouched)
    {
        const mg::Pack pack = make_synthetic_pack(true);
        model::LoadRequest req;
        req.draft = true;
        req.sessions = 1;
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        std::string err;
        const bool ok = mg::compute_spill_plan(pack, req, 31ull * kGiB, 64ull * kGiB, 65536, mg::KvType::I8, sp, lay, err);
        check(ok && !sp.embd_host && sp.n_spill == 0 && sp.host_bytes == 0, "32 GB card keeps 100% of weights on card");
    }

    // 3. 16 GB card with DFlash-2 + 64K int8 KV: maps token_embd + spills overflow layers cleanly
    {
        const mg::Pack pack = make_synthetic_pack(true);
        model::LoadRequest req;
        req.draft = true;
        req.sessions = 1;
        req.vram_reserve_given = true;
        req.vram_reserve_mib = 384;
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        std::string err;
        const bool ok = mg::compute_spill_plan(pack, req, 15500ull * kMiB, 22ull * kGiB, 65536, mg::KvType::I8, sp, lay, err);
        check(ok && sp.embd_host && sp.n_spill > 0 && sp.n_spill < 20, "16 GB card fits DFlash-2 + 64K int8 with partial spill");
        check(sp.vram_saved > 2ull * kGiB, "net VRAM saved accounts for 2-slot staging cost");
        // Verify v.* vision tensor (1700 MiB) was excluded from full_card_weight_bytes
        const uint64_t fw = mg::full_card_weight_bytes(pack, req, 65536);
        check(fw < 17ull * kGiB, "full_card_weight_bytes excludes host-staged vision tensors");
    }

    // 4. Tight host RAM guard refuses cleanly instead of over-pinning
    {
        const mg::Pack pack = make_synthetic_pack(true);
        model::LoadRequest req;
        req.draft = true;
        req.sessions = 1;
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        std::string err;
        const bool ok = mg::compute_spill_plan(pack, req, 15500ull * kMiB, 3ull * kGiB, 65536, mg::KvType::I8, sp, lay, err);
        check(!ok && !err.empty(), "insufficient host RAM refuses cleanly with message");
    }

    // A mixed pack pays the raw tensor allocations for that layer, and never selects the GGUF layer for PCIe spill.
    {
        mg::Pack pack = make_synthetic_pack(true);
        model::LoadRequest req;
        req.draft = true;
        req.sessions = 1;
        req.vram_reserve_given = true;
        req.vram_reserve_mib = 320;
        constexpr int64_t ctx = 131072;
        const uint64_t original = mg::full_card_weight_bytes(pack, req, ctx);
        mg::Geometry& g = pack.geo;
        g.gguf_layers.resize((size_t) g.n_layers);
        constexpr int raw_layer = 4;
        g.gguf_layers[raw_layer] = true;
        int i = 0;
        uint64_t raw_bytes = 0;
        constexpr int ggml_types[] = {12, 13, 18, 21};
        for (const auto& m : mg::gguf_projections(g)) {
            mg::TensorRef r;
            r.type = ggml_types[i++ % 4];
            r.bytes = (uint64_t) m.rows * kernels::iq_row_bytes(r.type, m.cols);
            raw_bytes += mg::gguf_slot_bytes(r.bytes);
            pack.tensors.emplace(std::string("blk.4.") + m.name + ".weight", r);
        }
        const uint64_t expected = original - mg::make_spill_layout(g).layer_vram_saved + core::cuda_malloc_bytes(raw_bytes);
        check(mg::full_card_weight_bytes(pack, req, ctx) == expected, "mixed weights use the GGUF row byte counts");
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        std::string err;
        const bool ok = mg::compute_spill_plan(pack, req, 15ull * kGiB, 32ull * kGiB, ctx, mg::KvType::N4, sp, lay, err);
        check(ok && sp.n_spill > 0 && sp.layer_order[raw_layer] < 0, "only NVFP4 layers are selected to spill");
    }

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
