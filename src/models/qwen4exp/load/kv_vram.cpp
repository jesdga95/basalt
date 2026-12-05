// src/models/qwen4exp/load/kv_vram.cpp - see kv_vram.hpp.
//
// A peer run keeps the KV cache's authoritative copy in pinned RAM when it does not fit the main card, and the other
// cards' free memory sits unused. A kernel on the main card cannot read a peer's memory (consumer cards have no peer
// access, and the resolve copy runs inside the captured graph). A layer split holds each card's own layers' cache in
// that card's VRAM. When that split fits, the load becomes one; when it does not, the peer run is unchanged.
#include "kv_vram.hpp"

#include "split.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/meta.hpp"

#include <set>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::engine_local {

namespace {

// The same reserves layer_plan books, plus the 280 MiB qfn_run adds to the reserve when a two-card pipeline is on.
// The slack is what the real cut loses between here and there: the embedding's hot rows and the loader's contexts.
constexpr int kWindowMib = 96;
constexpr int kDrafterMib = 1000;
constexpr int kDflashMib = 2048;   // DFlash 2's weights, its tap buffers and the head copy, on the first stage
constexpr int kHeadMib = 600;
constexpr int kPairMib0 = 280;
constexpr int kPairMibLater = 160;
constexpr uint64_t kProbeSlack = 512ull << 20;

}  // namespace

bool hold_kv_in_vram(Options& o, const basalt::core::PackFiles& pack, bool dense) {
    if (!kv_vram_split_candidate(o.gpus.mode == basalt::program::GpuMode::Peer, (int) o.gpus.cards.size(), o.kv_resident,
                                 o.max_context, dense, !o.expert_profile.empty(), o.serve) ||
        o.native_shards.empty() || o.peer_exclusive || o.gpu_only_full || o.gpu_stages || o.gpus.diag_same)
        return false;

    // A stage cannot take a partial expert share. A card under a full link stays a peer, and one such card keeps
    // the whole peer run: the slow card would otherwise sit on every token.
    for (size_t i = 1; i < o.gpus.cards.size(); ++i) {
        const basalt::core::OnDevice on(o.gpus.cards[i].device);
        std::string bursts;
        const double bw = basalt::core::probe_h2d_gbps(&bursts);
        if (kv_vram_stage_link(bw)) continue;
        basalt::log::info("basalt generate",
                          "CUDA%d's link is %.1f GB/s (best of %s), below a layer stage; the peer run stays",
                          o.gpus.cards[i].device, bw, bursts.c_str());
        return false;
    }

    basalt::core::ModelGeometry g;
    try {
        const basalt::GgufFile pack_meta(o.native_shards.front());
        if (const std::string refused = geometry_from_meta(pack_meta, g); !refused.empty() || g.dense()) return false;
    } catch (const std::exception&) {
        return false;
    }
    select_shape(g);
    // session_bytes prices the cache from these, and the load sets them only later. Match the configured format
    // (`q4` is the `q4_0` alias; an empty --kv is fp16), and price a resident cache. The load sets them again from
    // the options, including the resident cap when this returns without switching.
    const std::string kv = o.kv == "q4" ? std::string("q4_0") : o.kv;
    basalt::core::qsa_set_kv_int8(kv == "int8");
    basalt::core::qsa_set_kv_q4(kv == "q4_0" || kv == "nvfp4");
    basalt::core::qsa_set_kv_fp4(kv == "nvfp4");
    basalt::core::qsa_set_kv_hybrid(kv == "k8v4");
    basalt::core::qsa_set_kv_k8v5(kv == "k8v5");
    basalt::core::qsa_set_kv_resident(0);

    std::set<std::string> skip;
    std::string err;
    if (!basalt::core::NativeDense::served_names(o.native_shards, true, skip, err)) return false;
    skip.insert("output.weight");
    if (!basalt::core::NativeDense::keep_unquantized_ple_key(pack, skip, err)) return false;
    skip.insert("token_embd.weight");

    const bool pipe = o.gpus.cards.size() == 2 && !o.mtp.empty() && o.batch <= 0;
    const int reserve_mib = o.vram_reserve_mib + (pipe ? kPairMib0 : 0);
    const size_t n = o.gpus.cards.size();
    basalt::model::GpuCards cards = o.gpus;
    cards.mode = basalt::program::GpuMode::Split;

    LayerSplit split;
    LayerSplit::Open in;
    in.pack = &pack;
    in.native_shards = &o.native_shards;
    in.skip = &skip;
    in.g = &g;
    in.k = g.n_expert_used > 0 ? g.n_expert_used : 10;
    in.max_context = o.max_context;
    in.room = [&](size_t i) -> uint64_t {
        const basalt::core::OnDevice on(i == 0 ? -1 : cards.cards[i].device);
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return 0;
        const bool later = i > 0;
        const int64_t extra = i == 0 ? (!o.dflash2.empty() ? kDflashMib : kDrafterMib) : i + 1 == n ? kHeadMib : 0;
        const int64_t reserve =
            ((int64_t) reserve_mib + (later ? kWindowMib + (pipe ? kPairMibLater : 0) : 0) + extra) << 20;
        const int64_t room = (int64_t) free_b - reserve - (int64_t) kProbeSlack;
        return room > 0 ? (uint64_t) room : 0;
    };
    std::vector<int64_t> split_at;
    std::vector<int> split_devs;
    in.split_at = &split_at;
    in.split_devs = &split_devs;
    split.set_open(in);
    if (!split.split_open(cards, err)) return false;

    o.gpus.mode = basalt::program::GpuMode::Split;
    o.kv_resident = 0;
    basalt::log::info("basalt generate", "KV cache stays in VRAM: layers split across %zu cards", n);
    return true;
}

}  // namespace basalt::models::qwen4exp::engine_local
