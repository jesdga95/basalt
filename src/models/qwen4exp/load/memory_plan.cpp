// src/models/qwen4exp/load/memory_plan.cpp - the dry run of a qwen4exp start (memory_plan.hpp): what the start places on
// the main card before it sizes the expert cache, the cache from what is left, the elastic KV's tail, the peers' experts as
// the start deals them, or each card's layers and cache at the start's layer split, and the host's share, all from the
// pack's metadata and small sections.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "context.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "models/qwen4exp/serve/pool_floor_room.hpp"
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

// The elastic KV's base cells per session (elastic_kv_floor), 0 when the start backs the whole context.
int64_t elastic_base(const Options& o, int64_t want) {
    const int64_t base = o.batch > 0 ? core::kElasticKvBaseBatch : core::kElasticKvBase;
    return o.serve && o.kv_resident == 0 && !o.vram_elastic && want > base ? base : 0;
}

// The KV floor (--kv-pool full|N) on the card of layers [lo, hi): a conversation's pages (the start's own count,
// core::session_kv_floor_bytes of serve::floor_conv_cells), the first slot's the card's own session (it owns the rope
// table and its state is not a slot's), and the pages its start backs already (`held`: the own session's `elastic` cells).
// `draft`: the MTP drafter's geometry when it runs on this card: a slot's draft K/V store beside its session, the main
// sequence's store beside the own session's, or without slots the drafter's working K/V (Engine::hold_pool_floor).
model::KvFloorAt floor_at(const Options& o, const core::ModelGeometry& g, const core::ModelGeometry* draft, int64_t elastic, int64_t want,
                          int lo, int hi, const std::string& label) {
    const uint64_t gran = core::vmm::granularity();
    const bool stores = draft != nullptr && o.batch > 0;
    const auto drafter = [&o, draft, stores, want, gran](bool own, int64_t cells) -> uint64_t {
        if (draft == nullptr) return 0;
        const auto store = [&](int64_t slot) { return core::MtpDrafter::store_floor_bytes(*draft, want, slot, o.spec, o.mtp_window, gran, cells); };
        if (stores) return store(want) + (own ? store(-1) : 0);
        return own ? core::qsa_kv_floor_bytes(*draft, want, 1, false, gran, cells, true) : 0;
    };
    const auto conv = [&o, &g, drafter, elastic, want, lo, hi, gran](bool own) {
        return [&o, &g, drafter, elastic, want, lo, hi, gran, own](int64_t q) {
            const int64_t cells = serve::floor_conv_cells(o.batch, elastic, want, q, basalt::kernels::kVerifySegMaxT);
            return core::session_kv_floor_bytes(g, want, lo, hi, own, gran, cells) + drafter(own, cells);
        };
    };
    model::KvFloorAt c;
    c.shape.label = label;
    c.shape.plan = {std::max(o.batch, 1), want, conv(false), conv(true)};
    // the slots' sessions and stores map from their first cell; the own session, the main store and the working K/V back
    // `elastic` cells at start
    const int64_t base = std::min(elastic, want);
    c.held = core::session_kv_floor_bytes(g, want, lo, hi, true, gran, base) +
             (draft == nullptr ? 0 : stores ? core::MtpDrafter::store_floor_bytes(*draft, want, -1, o.spec, o.mtp_window, gran, base)
                                            : core::qsa_kv_floor_bytes(*draft, want, 1, false, gran, base, true));
    return c;
}

uint64_t tensor_bytes(const core::Json* tensors, const std::string& name) {
    const core::Json* t = tensors ? tensors->get(name) : nullptr;
    const core::Json* b = t ? t->get("bytes") : nullptr;
    return b ? b->u64() : 0;
}

// gpu-mode peer (TierPeers): the experts the main card's `slots` leave out, then copies of its coldest unless
// --peer-exclusive, dealt over the peers by model::deal_peers; each peer keeps its tier's buffers and the first one its
// prompt buffers before the deal
std::vector<model::CardMemory> peer_cards(const model::MemoryAsk& ask, const Options& o, const core::ModelGeometry& g, int64_t slots,
                                          model::MemoryPlan& p) {
    const int64_t n_experts = g.n_layers * g.n_expert;
    model::PeerSpec s;
    s.deal = model::PeerDeal::Experts;
    s.reserve = (uint64_t) std::max(o.peer_reserve_mib, 128) * kMiB;
    const int64_t units = (n_experts - std::min(slots, n_experts)) + (o.peer_exclusive ? 0 : std::min(slots, n_experts));
    for (int64_t k = 0; k < units; ++k) s.unit.push_back(core::PeerExperts::slot_bytes(k % g.n_layers));
    std::vector<uint64_t> keep(ask.cards.size(), 0);
    for (size_t i = 1; i < ask.cards.size(); ++i)
        keep[i] = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) +
                  (i == 1 && o.prefill_chunk > 0 ? prefill::Prefill::peer_bytes(o.prefill_chunk, ask.cards[i].device) : 0);
    const size_t first = p.cards.size();
    model::plan_peers(o.gpus, ask.cards, s, keep, p);
    return {p.cards.begin() + (std::ptrdiff_t) first, p.cards.end()};
}

// gpu-mode split (layer_plan): the cut by the shares over what each card holds before its experts (LayerSplit's bytes),
// within each card's free memory past the reserve and the cut's estimates; each card's expert cache, of its own layers'
// experts, fills what is left, and the elastic KV's tail comes out of its last slots. False with p.reason.
bool split_cards(const model::MemoryAsk& ask, const Options& o, const core::ModelSources& srcs, const core::ModelGeometry& g,
                 const core::ModelGeometry* draft, const DenseI8& i8, uint64_t reserve, uint64_t slot, int64_t want, model::MemoryPlan& p, int64_t& on_gpus_full) {
    using engine_local::LayerSplit;
    const size_t n = ask.cards.size();
    const int64_t K = g.n_expert_used;
    // chain B's pair beside the first card's reserve (engine_run), two cards serving batches with the MTP drafter
    const bool pair = n == 2 && o.serve && o.batch > 1 && !srcs.mtp_dense.empty() && (o.drafter.empty() || o.drafter == "mtp") &&
                      !o.reproducible && !o.vision && cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident);
    const uint64_t keep = reserve + (pair ? (uint64_t) serve::kPipeReserveMib * kMiB : 0);
    std::vector<uint64_t> extra(n, 0);
    for (size_t i = 0; i < n; ++i)
        extra[i] = (uint64_t) (i == 0 ? engine_local::kSplitDrafterMib
                                      : engine_local::kSplitWindowMib + (pair ? engine_local::kSplitPairLaterMib : 0) + (i + 1 == n ? engine_local::kSplitHeadMib : 0)) * kMiB;
    const int64_t floor = elastic_base(o, want);
    const int64_t cells = floor > 0 ? floor : want;
    const core::PackFiles pack = core::PackFiles::from(srcs);
    const std::vector<std::string> shards = {ask.req.paths.front()};
    const std::set<std::string> skip;
    LayerSplit split;
    LayerSplit::Open in;
    in.pack = &pack;
    in.native_shards = &shards;
    in.skip = &skip;
    in.g = &g;
    in.dense_i8 = &i8;
    in.k = K;
    in.max_context = cells;
    in.room = [&](size_t i) -> uint64_t {
        const uint64_t held = keep + extra[i];
        return ask.cards[i].free > held ? ask.cards[i].free - held : 0;
    };
    split.set_open(in);
    const model::SplitSpec spec = split.bytes(o.gpus);
    if (spec.layer.size() != (size_t) g.n_layers) {
        p.reason = "qwen4exp: the dense weights by layer cannot be read from the pack";
        return false;
    }
    model::SplitKv kv;
    const uint64_t sess0 = core::session_bytes(g, cells, K, 0, 0), full0 = core::session_bytes(g, want, K, 0, 0);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint64_t at = core::session_bytes(g, want, K, l, l + 1);
        kv.layer.push_back(core::session_bytes(g, cells, K, l, l + 1) - sess0);
        kv.layer_full.push_back(at - full0);
        kv.layer_token.push_back((core::session_bytes(g, want + 1024, K, l, l + 1) - at) / 1024);
    }
    kv.fixed.assign(n, sess0);
    kv.fixed_full.assign(n, full0);
    const model::SplitCut cut = model::plan_split(o.gpus, ask.cards, spec, kv, p);
    on_gpus_full = 0;
    // the KV floor (--kv-pool), held once everything else is placed: each card's layers' conversations beside the room its
    // cache leaves above the slots a token needs (the start's hold_pool_floor)
    std::vector<model::KvFloorLaid> laid(p.cards.size());
    const uint64_t headroom = serve::pool_graph_headroom(o.batch > 0, cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident));
    if (o.kv_floor != 0 && floor > 0 && p.why.empty()) {
        std::vector<model::KvFloorAt> at;
        for (size_t i = 0; i < p.cards.size(); ++i) {
            const int lo = cut.first[i], end = i + 1 < cut.first.size() ? cut.first[i + 1] : (int) g.n_layers;
            model::KvFloorAt c = floor_at(o, g, i == 0 ? draft : nullptr, floor, want, lo, end, "CUDA" + std::to_string(ask.cards[i].device));
            const int64_t cache = (int64_t) spec.room[i] - (int64_t) cut.need[i] - (int64_t) headroom;
            c.free = (uint64_t) std::max<int64_t>(0, cache - (int64_t) ((uint64_t) (K * (end - lo)) * slot));
            at.push_back(std::move(c));
        }
        p.why = model::plan_kv_floor(o.kv_floor, at, laid);
        for (size_t i = 0; i < p.cards.size(); ++i) model::lay_kv_floor(p.cards[i], laid[i]);
    }
    for (size_t i = 0; i < p.cards.size(); ++i) {
        model::CardMemory& m = p.cards[i];
        m.reserve = keep;
        m.runtime = extra[i];
        const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : (int) g.n_layers;
        const int64_t mine = (int64_t) (end - cut.first[i]) * g.n_expert;
        const int64_t room = (int64_t) spec.room[i] - (int64_t) cut.need[i] - (int64_t) laid[i].extra;
        const int64_t slots = std::min<int64_t>(std::max<int64_t>(room, 0) / (int64_t) slot, mine);
        const uint64_t tail = m.kv_full > m.kv ? m.kv_full - m.kv : 0;
        const int64_t left = (std::max<int64_t>(room, 0) - (int64_t) tail) / (int64_t) slot;
        m.experts = slots;
        m.experts_full = std::clamp<int64_t>(left, 0, slots);
        m.expert_bytes = (uint64_t) slots * slot;
        on_gpus_full += m.experts_full;
        const int64_t least = K * (end - cut.first[i]);
        if (p.why.empty() && left < least)
            p.why = "--max-context " + std::to_string(want) + ": its KV leaves " + o.gpus.cards[i].label + "'s expert cache " +
                    std::to_string(std::max<int64_t>(left, 0)) + " slots, its layers " + std::to_string(cut.first[i]) + "-" +
                    std::to_string(end - 1) + " need " + std::to_string(least);
    }
    return true;
}

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const Options& o = static_cast<const Options&>(*ask.o);
    const size_t n_cards = ask.cards.size();
    const bool peer = n_cards > 1 && o.gpus.mode == program::GpuMode::Peer;
    const bool split = n_cards > 1 && o.gpus.mode == program::GpuMode::Split;
    if (n_cards > 1 && !peer && !split) {
        p.reason = std::string("qwen4exp: gpu-mode ") + program::gpu_mode_name(o.gpus.mode) + " has no dry run";
        return;
    }
    if (o.gpus.diag_same || o.gpus.cards.size() != n_cards) {
        p.reason = "qwen4exp: the dry run covers the chosen cards, not --diag-gpu-same";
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
    DenseI8 i8;
    {
        std::set<std::string> names;
        generate::for_each_index_name(core::PackFiles::from(srcs).index, [&](const std::string& n) { names.insert(n); });
        if (!i8.open(meta.get("dense_i8"), names, err)) {
            p.reason = "qwen4exp: " + err;
            return;
        }
    }
    c.weights += core::cuda_malloc_bytes(i8.bytes(0, g.n_layers, true));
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
    const bool dflash2 = !split && !srcs.dflash2.empty() && (o.drafter.empty() || o.drafter == "dflash2") && (!o.spec_given || o.spec >= 2);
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
    // the MTP drafter where the block drafter does not run (run_engine): its K/V on CUDA0 counts toward the KV floor
    const bool has_mtp = !srcs.mtp_dense.empty() && !srcs.mtp_dense_index.empty() && !srcs.mtp_experts.empty();
    const core::ModelGeometry draft = has_mtp && !dflash2 ? core::MtpDrafter::draft_geometry(core::MtpFiles::from(srcs), g) : core::ModelGeometry{};
    const core::ModelGeometry* draft_ptr = has_mtp && !dflash2 ? &draft : nullptr;

    int64_t kv_floor_elastic = 0;   // the elastic KV's base cells, 0 when the whole context is backed
    // the session: the elastic KV backs its first cells at start, the rest come out of the cache's last slots
    {
        const KvSwitches kv(ask.kv);
        const int64_t floor = elastic_base(o, want);
        const uint64_t at = core::session_bytes(g, want, g.n_expert_used);
        const uint64_t base = core::session_bytes(g, floor > 0 ? floor : want, g.n_expert_used);
        const uint64_t more = core::session_bytes(g, want + 1024, g.n_expert_used);
        c.kv = base;
        c.kv_full = at;
        c.kv_per_token = (more - at) / 1024;
        kv_floor_elastic = floor;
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

    int64_t on_gpus_full = 0;
    if (split) {
        if (!split_cards(ask, o, srcs, g, draft_ptr, i8, c.reserve, slot, want, p, on_gpus_full)) return;
    } else {
        // the RAM copy of the experts and its mapping on the card
        // the KV floor (--kv-pool), held once everything else is placed (Engine::hold_pool_floor): the conversations of every slot
        // beside the room the cache leaves above the slots a token needs; the cells the start backs count toward it
        // (with the whole context backed at start, the floor is held already)
        const int64_t least = g.n_expert_used * g.n_layers;
        const uint64_t headroom = serve::pool_graph_headroom(o.batch > 0, cli::kv_has_batch_kernels(o.kv, (int) o.kv_resident));
        if (o.kv_floor != 0 && kv_floor_elastic > 0) {
            model::KvFloorAt fc = floor_at(o, g, draft_ptr, kv_floor_elastic, want, 0, -1, "");
            const int64_t cache = (int64_t) c.free - (int64_t) (c.weights + c.workspace + c.kv + c.reserve + c.runtime + headroom) - least * (int64_t) slot;
            fc.free = (uint64_t) std::max<int64_t>(0, cache);
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(o.kv_floor, {fc}, laid);
            model::lay_kv_floor(c, laid[0]);
        }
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
        on_gpus_full = full;
        if (peer) {   // the peers hold the experts the main card lacks, then copies of its coldest (TierPeers)
            int64_t dealt = 0;
            for (const model::CardMemory& q : peer_cards(ask, o, g, slots, p)) dealt += q.experts;
            on_gpus_full = std::min<int64_t>(n_experts, full + dealt);
        }
        // a token reads K experts in every layer: a cache that the full context's KV leaves fewer slots than that cannot run
        // (a KV floor's refusal stands)
        if (p.why.empty() && left < least) {
            p.why = "--max-context " + std::to_string(want) + ": its KV leaves the main card's expert cache " +
                    std::to_string(std::max<int64_t>(left, 0)) + " slots, a token needs " + std::to_string(least);
        } else if (p.why.empty() && room < (int64_t) slot) {
            p.why = "the main card has " + std::to_string(c.free >> 20) + " MiB free; the dense weights, the session and the reserve take " +
                    std::to_string((c.weights + c.workspace + c.kv + c.reserve + c.runtime) >> 20) + " MiB, which leaves no expert cache";
        }
    }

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

    if (p.why.empty() && !o.mmap_experts && experts_bytes > ask.host_available) {
        p.why = "the experts need " + std::to_string(experts_bytes >> 30) + " GiB of RAM, " +
                std::to_string(ask.host_available >> 30) + " GiB is available";
    }
}

}  // namespace basalt::models::qwen4exp
