// src/models/qwen4exp/load/memory_plan.cpp - the dry run of a qwen4exp start (memory_plan.hpp): what the start places on
// the main card before it sizes the expert cache, the cache from what is left, the elastic KV's tail, a peer card's
// experts, and the host's share, all from the pack's metadata and small sections.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "context.hpp"
#include "models/qwen4exp/meta.hpp"

namespace basalt::models::qwen4exp {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

// the KV format's switches, as run_engine sets them for the session's sizes; cleared on the way out
struct KvSwitches {
    explicit KvSwitches(const std::string& kv) {
        basalt::core::qsa_set_kv_int8(kv == "int8");
        basalt::core::qsa_set_kv_fp4(kv == "nvfp4");
        basalt::core::qsa_set_kv_hybrid(kv == "k8v4");
        basalt::core::qsa_set_kv_k8v5(kv == "k8v5");
    }
    ~KvSwitches() {
        basalt::core::qsa_set_kv_int8(false);
        basalt::core::qsa_set_kv_fp4(false);
        basalt::core::qsa_set_kv_hybrid(false);
        basalt::core::qsa_set_kv_k8v5(false);
    }
};

uint64_t tensor_bytes(const core::Json* tensors, const std::string& name) {
    const core::Json* t = tensors ? tensors->get(name) : nullptr;
    const core::Json* b = t ? t->get("bytes") : nullptr;
    return b ? b->u64() : 0;
}

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const Options& o = static_cast<const Options&>(*ask.o);
    const bool peer = o.gpus.mode == program::GpuMode::Peer && ask.cards.size() == 2;
    if (ask.cards.size() != 1 && !peer) {
        p.reason = "qwen4exp: the dry run covers one card and one card beside a peer";
        return;
    }
    std::string err;
    core::ModelFile mf;
    if (!mf.open(ask.req.paths.front(), err) || !mf.load_meta(err) || !mf.register_gguf_view(err)) {
        p.reason = "qwen4exp: " + err;
        return;
    }
    core::ModelSources srcs;
    core::model_sources(mf, srcs);
    core::ModelGeometry g;
    try {
        const GgufFile meta(ask.req.paths.front());
        if (const std::string refused = geometry_from_meta(meta, g); !refused.empty()) {
            p.reason = "qwen4exp: " + refused;
            return;
        }
        select_shape(g);
    } catch (const std::exception& e) {
        p.reason = std::string("qwen4exp: ") + e.what();
        return;
    }
    if (g.dense()) {
        p.reason = "qwen4exp: the dry run covers the models with routed experts";
        return;
    }
    {
        std::vector<uint8_t> text;
        if (!core::read_range(srcs.experts_layout, text, err) ||
            !kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g.n_layers, g.n_expert, err,
                                                   g.n_embd, g.n_ff)) {
            p.reason = "qwen4exp: " + err;
            return;
        }
    }
    const auto& lay = kernels::cpu::expert_layout();
    const uint64_t slot = (lay.max_blob + 255) / 256 * 256;   // a profiled cache's stride (cache_size)
    uint64_t experts_bytes = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) experts_bytes += lay.layer_total_bytes(l);
    const int64_t n_experts = g.n_layers * g.n_expert;
    const int64_t want = ask.context > 0 ? ask.context : o.max_context;
    const int sessions = std::max(o.batch, 1);
    p.kv = ask.kv;
    p.context = want;
    const core::Json* kvs = mf.meta().get("gguf_kv");
    const core::Json* longest = kvs ? kvs->get("qwen4exp.context_length") : nullptr;
    p.longest = longest ? (int64_t) longest->u64() : want;
    p.experts_total = n_experts;
    p.experts_total_bytes = experts_bytes;
    const core::Json& meta = mf.meta();
    const core::Json* tensors = meta.get("tensors");

    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    const bool a3b = shape_of(g) == kA3bShape && !platform::gpu_memory_pages();
    const program::VramReserve reserve = program::resolve_vram_reserve(
        o.vram_reserve_given, o.vram_reserve_mib, a3b ? kQwen4A3bReserve.mib : kQwen4expReserve.mib, 0);
    c.reserve = (uint64_t) reserve.mib * kMiB;

    // the weights the start lays out before the cache: the dense arena, the int8 projections, the hyper-connection
    // copies, the embedding's hot rows, the head, the block drafter less the codebooks it keeps in host memory
    c.weights += core::cuda_malloc_bytes(srcs.dense.bytes);
    if (const core::Json* di = meta.get("dense_i8")) {
        std::set<std::string> names;
        generate::for_each_index_name(core::PackFiles::from(srcs).index, [&](const std::string& n) { names.insert(n); });
        DenseI8 i8;
        if (!i8.open(di, names, err)) {
            p.reason = "qwen4exp: " + err;
            return;
        }
        c.weights += core::cuda_malloc_bytes(i8.bytes(0, g.n_layers, true));
    }
    const core::FileRange hc = mf.range("hc_fp8");
    c.weights += core::cuda_malloc_bytes(hc.bytes > 0 ? hc.bytes : srcs.hc8.bytes);
    const uint64_t embd = tensor_bytes(tensors, "token_embd.weight");
    const core::Json* et = tensors ? tensors->get("token_embd.weight") : nullptr;
    const core::Json* es = et ? et->get("shape") : nullptr;
    if (!es || es->items.size() != 2) {
        p.reason = "qwen4exp: token_embd.weight has no shape";
        return;
    }
    const int64_t n_vocab = (int64_t) es->items[1].u64();
    c.weights += core::cuda_malloc_bytes(embd / (uint64_t) n_vocab * (uint64_t) std::min<int64_t>(core::NativeEmbed::kHotRows, n_vocab));
    p.host.pinned += embd;   // the embedding, mapped
    uint64_t head = 0;
    if (!core::NativeHead::plan_bytes({ask.req.paths.front()}, mf, head, err)) {
        p.reason = "qwen4exp: " + err;
        return;
    }
    c.weights += core::cuda_malloc_bytes(head);
    // the block drafter where one card runs the whole stack and speculation is on (run_engine; the default --spec is 8)
    const bool dflash2 = !srcs.dflash2.empty() && (o.drafter.empty() || o.drafter == "dflash2") && (!o.spec_given || o.spec >= 2);
    if (dflash2) {
        core::Dflash2Config dc;
        if (!core::Dflash2Config::from_meta(meta, g, srcs.dflash2.bytes, dc, err)) {
            p.reason = "qwen4exp: " + err;
            return;
        }
        const core::Json* d2 = meta.get("dflash2");
        const core::Json* d2t = d2 ? d2->get("tensors") : nullptr;
        const uint64_t book = tensor_bytes(d2t, "candidate_selector.predecessor_codebook");
        const uint64_t all = core::Dflash2Drafter::plan_bytes(dc, g, sessions, window_rows(o), srcs.dflash2.bytes, head);
        c.weights += core::cuda_malloc_bytes(srcs.dflash2.bytes - 2 * book);
        c.workspace += all - srcs.dflash2.bytes;
        p.host.pinned += 2 * book;
    }
    c.workspace += core::cuda_malloc_bytes((uint64_t) n_vocab * 4);   // the logits

    // the session: the elastic KV backs its first cells at start, the rest come out of the cache's last slots
    {
        const KvSwitches kv(ask.kv);
        const int64_t floor = o.serve && want > core::kElasticKvBaseBatch ? (o.batch > 0 ? core::kElasticKvBaseBatch : core::kElasticKvBase) : 0;
        const uint64_t at = core::session_bytes(g, want, g.n_expert_used);
        const uint64_t base = core::session_bytes(g, floor > 0 ? floor : want, g.n_expert_used);
        const uint64_t more = core::session_bytes(g, want + 1024, g.n_expert_used);
        c.kv = base;
        c.kv_full = at;
        c.kv_per_token = (more - at) / 1024;
    }

    // what the start allocates after the cache, beside the reserve (cache_size's late and first terms)
    // the checkpoint pool: the conversations --prompt-cache keeps and one for a save, each a running state, up to its limit
    const uint64_t checkpoints = o.prompt_cache > 0 ? std::min<uint64_t>((uint64_t) o.checkpoint_pool_mib * kMiB,
                                                                         (uint64_t) (o.prompt_cache + 1) * serve::kRunningStateBytes)
                                                    : 0;
    const bool solo_slot = o.batch > 0;   // slot 0 is the solo session: its graphs beside the home session's
    c.runtime = serve::kStartRuntimeBytes + serve::kHistSlots * sizeof(int32_t) + serve::kSoloGraphBytes * (solo_slot ? 2 : 1) +
                kernels::sampler_wide_bytes((int) n_vocab) + serve::kPromptLateBytes + serve::kVerifyArenaBytes +
                serve::kRunningStateBytes + serve::kPromptHandleBytes +
                // the page-locked RAM the server maps after the cache: the experts' RAM copy and the checkpoint pool
                core::pin_mapping_bytes(experts_bytes + checkpoints);

    // the RAM copy of the experts and its mapping on the card
    const int64_t room = (int64_t) c.free - (int64_t) (c.weights + c.workspace + c.kv + c.reserve + c.runtime);
    // the cache holds at most the profile's pairs (every expert); the elastic KV's tail takes the slots past the room
    // that leaves first, then the cache's own
    const int64_t room_slots = std::max<int64_t>(room, 0) / (int64_t) slot;
    int64_t slots = std::min(room_slots, n_experts);
    if (o.expert_cache > 0) slots = std::min<int64_t>(slots, o.expert_cache);
    const uint64_t tail = c.kv_full > c.kv ? c.kv_full - c.kv : 0;
    const int64_t left = room_slots - (int64_t) ((tail + slot - 1) / slot);
    const int64_t full = std::clamp<int64_t>(left, 0, slots);
    c.experts = slots;
    c.experts_full = full;
    c.expert_bytes = (uint64_t) slots * slot;
    p.cards.push_back(c);

    int64_t on_gpus_full = full;
    if (peer) {   // the peer holds the experts the main card lacks, then copies of its coldest (cache_size's peer room)
        model::CardMemory q;
        q.device = ask.cards[1].device;
        q.role = "peer";
        q.free = ask.cards[1].free;
        q.total = ask.cards[1].total;
        q.reserve = (uint64_t) std::max(o.peer_reserve_mib, 128) * kMiB;
        q.runtime = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) + (o.prefill_chunk > 0 ? prefill::Prefill::peer_bytes(o.prefill_chunk, q.device) : 0);
        const int64_t peer_room = (int64_t) q.free - (int64_t) (q.reserve + q.runtime);
        // the experts the main card lacks, then copies of its coldest (those the elastic KV takes first), as many as the
        // room holds: TierPeers deals them in the profile's order
        uint64_t peer_slot = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) peer_slot = std::max(peer_slot, core::PeerExperts::slot_bytes(l));
        q.experts = std::min<int64_t>(std::max<int64_t>(peer_room, 0) / (int64_t) std::max<uint64_t>(peer_slot, 1), n_experts);
        q.experts_full = q.experts;
        q.expert_bytes = (uint64_t) q.experts * peer_slot;
        on_gpus_full = std::min<int64_t>(n_experts, full + q.experts);
        p.cards.push_back(q);
    }

    // the host: every expert the cards do not hold, page-locked (resident RAM), and the PLE table under --ple-io ram
    // the host: the experts the cards do not hold once the full context's KV has taken its slots run from RAM, from a
    // page-locked copy the start sizes up to the whole expert set (the cache's complement, the prompt path's loans and the
    // adaptive swaps' spares); the start refuses a machine whose RAM cannot hold every expert (weights)
    p.host.experts = n_experts - on_gpus_full;
    p.host.expert_bytes = experts_bytes;
    p.host.pinned += checkpoints;
    if (const uint64_t ple = tensor_bytes(tensors, "per_layer_token_embd.weight"); ple > 0) {
        p.host.ple_mode = ask.req.ple_io;
        if (ask.req.ple_io == "ram") p.host.ple = ple;
    }
    p.host.available = ask.host_available;

    // a token reads K experts in every layer: a cache that the full context's KV leaves fewer slots than that cannot run
    const int64_t least = g.n_expert_used * g.n_layers;
    if (left < least) {
        p.why = "--max-context " + std::to_string(want) + ": its KV leaves the main card's expert cache " +
                std::to_string(std::max<int64_t>(left, 0)) + " slots, a token needs " + std::to_string(least);
    } else if (room < (int64_t) slot) {
        p.why = "the main card has " + std::to_string(c.free >> 20) + " MiB free; the dense weights, the session and the reserve take " +
                std::to_string((c.weights + c.workspace + c.kv + c.reserve + c.runtime) >> 20) + " MiB, which leaves no expert cache";
    } else if (!o.mmap_experts && experts_bytes > ask.host_available) {
        p.why = "the experts need " + std::to_string(experts_bytes >> 30) + " GiB of RAM, " +
                std::to_string(ask.host_available >> 30) + " GiB is available";
    }
}

}  // namespace basalt::models::qwen4exp
