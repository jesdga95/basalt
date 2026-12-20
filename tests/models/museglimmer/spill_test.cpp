// tests/models/museglimmer/spill_test.cpp - CPU unit tests for Muse Glimmer single-card host-RAM offload planning
// (mapped token_embd + interleaved double-buffered PCIe layer streaming).
#include "models/museglimmer/spill.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

#include <array>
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

int probe_pack(const char* path) {
    mg::Pack pack;
    std::string err;
    if (!mg::open_pack(path, pack, err)) {
        std::printf("%s\n", err.c_str());
        return 1;
    }
    model::MemoryAsk ask;
    ask.req.paths = {path};
    ask.req.draft = ask.req.vision = ask.req.vram_reserve_given = true;
    ask.req.sessions = 1;
    ask.host_available = 64 * kGiB;
    ask.kv = "nvfp4";
    ask.cards = {{.free = 15037 * kMiB, .total = 16303 * kMiB}};

    mg::vision::Geometry vg;
    const auto* meta = pack.file.meta().get("gguf_kv");
    if (!meta || !mg::vision::read_geometry(*meta, pack.geo.n_embd, pack.geo.rms_eps, vg, err)) return 1;
    std::printf("vision max=%.2f MiB, reserved extra=%.2f MiB, prompt=%.2f MiB, chunk=%d, selector host=%.2f MiB\n",
                (double) mg::vision::region_bytes(vg) / kMiB, (double) mg::vision_room(pack, true) / kMiB,
                (double) mg::PromptPath::bytes(pack.geo, true, pack.has_stq) / kMiB, mg::chunk_rows(pack.geo),
                (double) mg::drafter_host_bytes(pack) / kMiB);
    for (const auto& [w, h] : {std::pair{1920, 1080}, {1170, 980}}) {
        const auto image = mg::vision::plan_image(w, h, vg.max_image_tokens);
        std::printf("image=%dx%d cells=%d actual_region=%.2f MiB\n", w, h, image.cells(),
                    (double) mg::vision::region_bytes(vg, image.cells()) / kMiB);
    }
    for (const auto& m : mg::gguf_projections(pack.geo)) {
        std::array<int, 4> count{};
        for (int l = 0; l < pack.geo.n_layers; ++l) {
            const auto* t = pack.find("blk." + std::to_string(l) + "." + m.name + ".weight");
            if (!t) continue;
            const std::array<int, 4> types{12, 13, 18, 21};
            for (size_t i = 0; i < types.size(); ++i) count[i] += t->type == types[i];
        }
        std::printf("%s M=%lld K=%lld Q4_K=%d Q5_K=%d IQ3_XXS=%d IQ3_S=%d\n", m.name, (long long) m.rows,
                    (long long) m.cols, count[0], count[1], count[2], count[3]);
    }
    auto plan = [&](int64_t mib, int& spilled, bool& mapped, std::string& why) {
        ask.cards[0].free = mib * kMiB;
        model::MemoryPlan p;
        mg::plan_memory(ask, p);
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        const bool ok = mg::compute_spill_plan(pack, ask.req, ask.cards[0].free, ask.host_available,
                                               ask.context, mg::KvType::N4, sp, lay, why);
        if (why.empty()) why = p.why.empty() ? p.reason : p.why;
        spilled = sp.n_spill;
        mapped = sp.embd_host;
        return ok && why.empty();
    };
    for (int ctx : {131072, 262144}) {
        ask.context = ctx;
        for (int reserve : {64, 128}) {
            ask.req.vram_reserve_mib = reserve;
            int lo = 10000, hi = 24000;
            for (; lo < hi;) {
                const int mid = (lo + hi) / 2;
                int n = 0;
                bool mapped = false;
                std::string why;
                if (plan(mid, n, mapped, why) && n == 0) hi = mid;
                else lo = mid + 1;
            }
            for (int free : {lo, 15037, 13037}) {
                int n = 0;
                bool mapped = false;
                std::string why;
                const bool ok = plan(free, n, mapped, why);
                std::printf("ctx=%d reserve=%d free=%d MiB %s spill=%d/%d embedding=%s %s\n", ctx, reserve, free,
                            ok ? "fits" : "refused", n, pack.geo.n_layers, mapped ? "host" : "card", why.c_str());
            }
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 2) return probe_pack(argv[1]);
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
        // The raw layer keeps one FP32 tensor-scale slot per projection on the card (one allocation, 8 floats).
        const uint64_t expected = original - mg::make_spill_layout(g).layer_vram_saved + core::cuda_malloc_bytes(raw_bytes) +
                                  core::cuda_malloc_bytes((uint64_t) mg::gguf_projections(g).size() * sizeof(float));
        check(mg::full_card_weight_bytes(pack, req, ctx) == expected, "mixed weights use the GGUF row byte counts");
        mg::SpillPlan sp;
        mg::SpillLayout lay;
        std::string err;
        const bool ok = mg::compute_spill_plan(pack, req, 15ull * kGiB, 32ull * kGiB, ctx, mg::KvType::N4, sp, lay, err);
        check(ok && sp.n_spill > 0 && sp.slot_bytes >= lay.stage_bytes, "mixed packs plan layer streaming");
    }

    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
