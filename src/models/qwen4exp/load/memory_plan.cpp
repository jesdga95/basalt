// src/models/qwen4exp/load/memory_plan.cpp - the dry run of a qwen4exp start (memory_plan.hpp): what the start places on
// the main card before it sizes the expert cache, the cache from what is left, the elastic KV's tail, the peers' experts as
// the start deals them, or each card's layers and cache at the start's layer split, and the host's share, all from the
// pack's metadata and small sections.
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/exact_slots.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "models/qwen4exp/decode/layer_internal.hpp"
#include "basalt/models/qwen4exp/decode/gdn_head_split.hpp"
#include "basalt/models/qwen4exp/decode/gdn_split_plan.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/program/image_loan.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "context.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "elastic_plan.hpp"
#include "late_bytes.hpp"
#include "dense_i8.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "tensor_budget.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "peer_deal.hpp"
#include "peer_keep.hpp"
#include "pin_plan.hpp"
#include "profile_cache.hpp"
#include "split_budget.hpp"
#include "window_rows.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/qwen4exp/serve/pool_floor_room.hpp"
#include "models/qwen4exp/serve/runtime_figures.hpp"
#include "models/qwen4exp/meta.hpp"

namespace basalt::models::qwen4exp {
namespace {

constexpr uint64_t kMiB = 1ull << 20;

// The session sizes use the same KV format and resident window as run_engine. Clear both on the way out.
struct KvSwitches {
    KvSwitches(const std::string& kv, int64_t resident, const std::string& disk_dir, int window_rows) {
        basalt::core::qsa_set_kv_int8(kv == "int8");
        basalt::core::qsa_set_kv_fp4(kv == "nvfp4");
        basalt::core::qsa_set_kv_hybrid(kv == "k8v4");
        basalt::core::qsa_set_kv_k8v5(kv == "k8v5");
        basalt::core::qsa_set_kv_resident(resident);
        basalt::core::qsa_set_kv_disk_dir(disk_dir);
        // the streamed KV's floor and the disk's staging follow the window this run resolves
        basalt::core::qsa_set_kv_window_rows(window_rows);
    }
    ~KvSwitches() {
        basalt::core::qsa_set_kv_int8(false);
        basalt::core::qsa_set_kv_fp4(false);
        basalt::core::qsa_set_kv_hybrid(false);
        basalt::core::qsa_set_kv_k8v5(false);
        basalt::core::qsa_set_kv_resident(0);
        basalt::core::qsa_set_kv_disk_dir("");
        basalt::core::qsa_set_kv_window_rows(0);   // back to main's 8
    }
};

// The --kv-pool calculation uses the same session pages as the memory plan for these layers.
model::KvFloorAt floor_at(const Options& o, const core::ModelGeometry& g, const core::ModelGeometry* draft, int spec,
                          int64_t elastic, int64_t want, int lo, int hi, const std::string& label) {
    using generate::SessionPages;
    const SessionPages pages{o, g, draft, spec, want, lo, hi};
    const auto conv = [&](SessionPages::Use use) {
        return [pages, elastic, use](int64_t q) {
            const int64_t cells = serve::floor_conv_cells(pages.o.batch, elastic, pages.want, q, basalt::kernels::kVerifySegMaxT);
            return pages.bytes(use, cells);
        };
    };
    model::KvFloorAt c;
    c.shape.label = label;
    c.shape.plan = {std::max(o.batch, 1), want, conv(SessionPages::Extra), conv(SessionPages::First)};
    c.held = pages.bytes(SessionPages::Startup, elastic);
    return c;
}

// Where the start's KV floor may cut its expert cache of `slots` slots of `slot` bytes (Engine::hold_pool_floor's
// lowest_cut): the cache's segments as its open lays them out (core::ExpertCache::segments: 1 GiB ones, then granules
// over the elastic tail of `kv_unbacked` with the reserve and the headroom), and the slots a prompt loan keeps
// (Engine::lend_floor_slots: a chunk of the smallest loan's buffers and the 128 slots a loan leaves; with --prefill auto at
// least the share a lend may take). The lowest segment start that leaves them.
int64_t loan_cut(const Options& o, const core::ModelGeometry& g, int64_t want, int64_t slots,
                 const std::vector<int64_t>& blobs, uint64_t slot, uint64_t kv_unbacked, int64_t reserve,
                 int64_t headroom) {
    const int64_t gran = (int64_t) std::max<uint64_t>(core::vmm::granularity(), 1);
    const uint64_t bytes = generate::bytes_for_slot_count(blobs, slots, slot);
    const core::ExpertCache::Segments sg =
        core::ExpertCache::segments(bytes, 0, program::kv_tail_bytes((int64_t) kv_unbacked, reserve, headroom, gran), (uint64_t) gran);
    int64_t floor = 0;
    if (o.prefill_chunk > 0) {
        core::SessionState ss;   // the prompt part's session as the start carves it, for its loan's buffers
        core::prompt_session_carve(g, want, g.n_expert_used, reinterpret_cast<void*>(uint64_t{1} << 20), ss, 0, -1);
        const uint64_t need = prefill::Prefill::bytes_needed(g, ss, o.prefill_auto ? 256 : generate::explicit_loan_floor(o.prefill_chunk));
        delete[] ss.qsa_states;
        int64_t k = 0;
        if (need > 0) {
            if (blobs.empty()) {
                k = (int64_t) ((need - 1) / slot + 1);
            } else if (slots <= 0 || bytes == 0 || need > bytes) {
                k = slots + 1;
            } else {
                uint64_t covered = 0;
                while (k < slots && covered < need) {
                    covered += generate::aligned_blob_bytes(blobs[(size_t) (slots - 1 - k)]);
                    ++k;
                }
            }
        }
        floor = k + generate::kLendKeepSlots;
        if (o.prefill_auto) floor = std::max<int64_t>(floor, (k * 100 + generate::kMinLendPct - 1) / generate::kMinLendPct);
        floor = std::min(floor, slots);
    }
    const int64_t total = (int64_t) sg.total, n = (int64_t) sg.off.size();
    const serve::CacheTail tail{total, [&sg, n](int64_t pos) { return sg.start_below(pos, n); },
                                [&sg, n, slots, slot, &blobs](int64_t keep) {
                                    const int64_t kept = sg.kept_after_shrink(keep, n);
                                    const int64_t past = blobs.empty() ? 0 : (int64_t) core::ExpertCache::kReadPast;   // as slots_within
                                    return kept < 0
                                               ? slots
                                               : std::min<int64_t>(slots, generate::slots_within_budget(blobs, kept - past, slot));
                                }};
    return serve::lowest_cut(tail, floor);
}

uint64_t tensor_bytes(const core::Json* tensors, const std::string& name) {
    const core::Json* t = tensors ? tensors->get(name) : nullptr;
    const core::Json* b = t ? t->get("bytes") : nullptr;
    return b ? b->u64() : 0;
}

// Bound the weights at BF16 width for the same key-head slice the start takes.
uint64_t gdn_split_bound(const core::ModelGeometry& g, int nk0) {
    const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, S = (int) g.ssm_state_size, HIST = (int) g.ssm_d_conv - 1;
    const int64_t N = g.n_embd;
    if (nk0 <= 0 || nk0 >= HK) return 0;
    const core::GdnHeadSlice sl{HK, HV, S, nk0, HK - nk0};
    const int64_t C1 = sl.c(), Z1 = sl.zv(), V1 = sl.nv();
    int64_t b = 0, layers = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (core::is_qsa_layer(g, l)) continue;
        b += 2 * (N * C1 + N * Z1 + Z1 * N + 48) + C1 * (HIST + 1) * 4 + V1 * N * 4 + V1 * 8 + (int64_t) S * 4 +
             (int64_t) core::gdn_slice_state_floats(sl, HIST) * 4;
        ++layers;
    }
    return (uint64_t) (b + layers * (2 << 20));   // the mixer's rows and per-allocation rounding
}

// The verify head's and the GDN mixer's rows the first peer loads after its tier fills (cache_fill's peer_split_bytes
// at the start): the head's share from the pack's planned head form - the pack's int8 head has none, as at the start -
// and the mixer's as an upper bound; 0 when the geometry takes no mixer split, or the pack's formats keep the
// device-planned MoE tail off (EXL3/STQ beside a peer), which loads them.
uint64_t peer_split_bound(const Options& o, const core::ModelGeometry& g, const core::NativeHead::Form& head,
                          int64_t n_vocab, int dev0, int dev1) {
    if (dev1 < 0 || dev1 == dev0 || !core::verify_detail::gdn_peer_supported(dev1)) return 0;
    if (!generate::peer_moe_tail_ok()) return 0;
    const double bw0 = core::verify_detail::card_bandwidth(dev0), bw1 = core::verify_detail::card_bandwidth(dev1);
    const int nk0 = core::verify_detail::gdn_keep_heads(g, bw0, bw1);
    const int max_t = kernels::solo_window_rows(o.batch, o.spec);   // one window's rows, as the start's splits hold them
    // If streaming the mixer's weights cannot save time even without displaced experts, the start never takes this split.
    if (nk0 == 0 || core::verify_detail::gdn_stream_saving(1.0, bw0, bw1, max_t) <= 0.0) return 0;
    const uint64_t gs = gdn_split_bound(g, nk0);
    if (gs == 0) return 0;
    const int64_t hs = head.type >= 0
                           ? core::Verifier::hs_peer_bytes(head.row_bytes(), head.type, n_vocab, g.n_embd, max_t,
                                                           dev0, dev1)
                           : 0;
    // as gs_init: the peer's mixer kernel holds kDmMixMaxT rows of a window - a wider window runs the mixer on
    // CUDA0 and moves only the head's split, so only the head's reserve is priced on the peer
    return (uint64_t) (hs + (max_t > (int) basalt::kernels::kDmMixMaxT ? 0 : (int64_t) gs));
}

// gpu-mode peer (TierPeers): the experts the main card's `slots` leave out, then copies of its coldest unless
// --peer-exclusive, dealt over the peers by model::deal_peers; each peer keeps what the deal's room leaves out of its
// card - one sizing with the start's keep (peer_keep.hpp): the tier's own loads, which the plan's idle figure has not
// paid, the mappings locked after the cache, and the first peer's split and prompt rows beside them
std::vector<model::CardMemory> peer_cards(const model::MemoryAsk& ask, const Options& o, const core::ModelGeometry& g,
                                          int64_t slots, const std::vector<uint64_t>& peer_slots, uint64_t pinned,
                                          const core::NativeHead::Form& head,
                                          int64_t n_vocab, uint64_t prompt_bytes, uint64_t adapters, model::MemoryPlan& p) {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Experts;
    s.reserve = (uint64_t) std::max(o.peer_reserve_mib, 128) * kMiB;
    for (size_t i = 0; i < o.peer_reserves_mib.size(); ++i) s.reserves.push_back((uint64_t) std::max(o.peer_reserve_for(i), 128) * kMiB);
    if (!peer_slots.empty()) {
        s.unit = engine_local::peer_deal_bytes(peer_slots, (size_t) slots, !o.peer_exclusive);
    } else {
        const int64_t units = g.n_layers * g.n_expert - (o.peer_exclusive ? slots : 0);
        for (int64_t k = 0; k < units; ++k) s.unit.push_back(core::PeerExperts::slot_bytes(k % g.n_layers));
    }
    std::vector<uint64_t> keep(ask.cards.size(), 0);
    for (size_t i = 1; i < ask.cards.size(); ++i) {
        engine_local::PeerKeep t;
        t.tier = core::PeerExperts::device_overhead_bytes(g.n_embd, g.n_ff) + serve::kStartRuntimeBytes;
        t.pin_map = core::pin_mapping_bytes(pinned);
        t.split = i == 1 ? peer_split_bound(o, g, head, n_vocab, ask.cards[0].device, ask.cards[i].device) : 0;
        t.prompt = (i == 1 ? prompt_bytes : 0) + adapters;
        keep[i] = engine_local::peer_keep_bytes(t, i == 1);
    }
    const size_t first = p.cards.size();
    model::plan_peers(o.gpus, ask.cards, s, keep, p);
    return {p.cards.begin() + (std::ptrdiff_t) first, p.cards.end()};
}

// gpu-mode split (layer_plan): the cut by the shares over what each card holds before its experts (LayerSplit's bytes),
// within each card's free memory past the reserve and the cut's estimates; each card's expert cache, of its own layers'
// experts, fills what is left, and the elastic KV's tail comes out of its last slots. False with p.reason.
bool split_cards(const model::MemoryAsk& ask, const Options& o, const core::ModelSources& srcs, const core::ModelGeometry& g,
                 const core::ModelGeometry* draft, int draft_spec, const engine_local::LayerSplit::DenseBytes& dense, uint64_t reserve, uint64_t slot, int64_t want,
                 const std::vector<std::pair<int32_t, int32_t>>& profile_order, model::MemoryPlan& p,
                 int64_t& on_gpus_full, uint64_t adapters) {   // (`adapters`: their factors on a card, an even share of the experts')
    using engine_local::LayerSplit;
    const size_t n = ask.cards.size();
    const int64_t K = g.n_expert_used;
    const auto& lay = kernels::cpu::expert_layout();
    const auto stage_blobs = [&](int lo, int end) {
        std::vector<int64_t> blobs;
        if (!profile_order.empty()) {
            for (const auto& pr : profile_order)
                if (pr.first >= lo && pr.first < end) blobs.push_back((int64_t) lay.blob_size(pr.first, pr.second));
        } else {
            for (int l = lo; l < end; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e)
                    blobs.push_back((int64_t) lay.blob_size((int32_t) l, (int32_t) e));
        }
        return blobs;
    };
    // chain B's pair beside the first card's reserve (engine_run), two cards serving batches with an MTP or DFlash 2 drafter
    const bool has_split_drafter =
        (!srcs.dflash2.empty() && (o.drafter.empty() || o.drafter == "dflash2")) ||
        (!srcs.mtp_dense.empty() && (o.drafter.empty() || o.drafter == "mtp"));
    const bool pair = n == 2 && o.serve && o.batch > 1 && has_split_drafter &&
                      !o.reproducible && !o.vision_in_engine && cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident);
    const uint64_t keep = reserve + (pair ? (uint64_t) serve::kPipeReserveMib * kMiB : 0);
    std::vector<uint64_t> extra(n, 0);
    for (size_t i = 0; i < n; ++i)
        extra[i] = (uint64_t) (i == 0 ? engine_local::kSplitDrafterMib
                                      : engine_local::kSplitWindowMib + (pair ? engine_local::kSplitPairLaterMib : 0) + (i + 1 == n ? engine_local::kSplitHeadMib : 0)) * kMiB + adapters;
    const int64_t floor = generate::elastic_kv_floor_cells(o, want, true);
    LayerSplit split;
    LayerSplit::Open in;
    in.g = &g;
    in.k = K;
    in.max_context = want;
    in.kv_floor = floor;
    in.room = [&](size_t i) -> uint64_t {
        const uint64_t held = keep + extra[i];
        return ask.cards[i].free > held ? ask.cards[i].free - held : 0;
    };
    split.set_open(in);
    model::SplitKv kv;
    const model::SplitSpec spec = split.bytes(o.gpus, kv, dense);
    if (spec.layer.size() != (size_t) g.n_layers) {
        p.reason = "qwen4exp: the dense weights by layer cannot be read from the pack";
        return false;
    }
    const model::SplitCut cut = model::plan_split(o.gpus, ask.cards, spec, kv, p);
    // The cut estimates a layer at a time. Size each stage's full session range before pricing any KV floor or cache.
    // Slot 0 is each stage's own session, as on one card (sessions.cpp): the slots after it have state of their own.
    for (size_t i = 0; i < p.cards.size(); ++i) {
        const int end = i + 1 < cut.first.size() ? cut.first[i + 1] : (int) g.n_layers;
        generate::size_sessions(p.cards[i], o, g, i == 0 ? draft : nullptr, draft_spec, want, floor,
                                o.serve ? std::max(o.batch - 1, 0) : 0, cut.first[i], end);
    }
    on_gpus_full = 0;
    // the KV floor (--kv-pool), held once everything else is placed: each card's layers' conversations beside the room its
    // cache leaves above the slots a token needs (the start's hold_pool_floor)
    std::vector<model::KvFloorLaid> laid(p.cards.size());
    const uint64_t headroom = serve::pool_graph_headroom(o.batch > 0, cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident));
    if (o.kv_floor != 0 && floor > 0 && p.why.empty()) {
        std::vector<model::KvFloorAt> at;
        for (size_t i = 0; i < p.cards.size(); ++i) {
            const int lo = cut.first[i], end = i + 1 < cut.first.size() ? cut.first[i + 1] : (int) g.n_layers;
            const auto blobs = stage_blobs(lo, end);
            model::KvFloorAt c = floor_at(o, g, i == 0 ? draft : nullptr, draft_spec, floor, want, lo, end,
                                          "CUDA" + std::to_string(ask.cards[i].device));
            const int64_t cache = (int64_t) spec.room[i] - (int64_t) (p.cards[i].weights + p.cards[i].kv) - (int64_t) headroom;
            c.free = (uint64_t) std::max<int64_t>(
                0, cache - (int64_t) generate::bytes_for_slot_count(blobs, K * (end - lo), slot));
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
        const auto blobs = stage_blobs(cut.first[i], end);
        // Each stage backs its own streamed layers in host RAM, including every extra slot.
        const int copies = o.serve ? std::max(o.batch, 1) : 1;
        p.host.pinned += (uint64_t) copies * core::session_host_bytes(g, want, cut.first[i], end);
        const int64_t mine = (int64_t) (end - cut.first[i]) * g.n_expert;
        const int64_t room = (int64_t) spec.room[i] - (int64_t) (m.weights + m.kv);
        const int64_t slots = std::min<int64_t>(generate::slots_within_budget(blobs, room, slot), mine);
        const uint64_t tail = m.kv_full > m.kv ? m.kv_full - m.kv : 0;
        const int64_t left = generate::slots_within_budget(blobs, room - (int64_t) tail, slot);
        m.experts = slots;
        m.experts_full = std::clamp<int64_t>(left, 0, slots);
        m.expert_bytes = generate::bytes_for_slot_count(blobs, slots, slot);
        on_gpus_full += m.experts_full;
        const int64_t least = K * (end - cut.first[i]);
        if (p.why.empty() && left < least)
            p.why = "--max-context " + std::to_string(want) + ": its KV leaves " + o.gpus.cards[i].label + "'s expert cache " +
                    std::to_string(std::max<int64_t>(left, 0)) + " slots, its layers " + std::to_string(cut.first[i]) + "-" +
                    std::to_string(end - 1) + " need " + std::to_string(least);
    }
    return true;
}

// What the dry run reads from the pack (model::PackReads), once for every plan of an ask: its header and metadata, the
// geometry they state, the expert layout, the dense index's names and the sizes the start reads from its sections at load.
// The asked KV format and context change none of them (the flags and the cards are the ask's); `reason` is set when the
// pack cannot be planned.
struct PlanPack {
    std::string reason;
    core::ModelFile mf;
    core::ModelSources srcs;
    core::ModelGeometry g;
    std::string profile;   // the engine's expert profile for this model, when it ships one
    generate::ProfileCache cache;
    std::vector<std::pair<int32_t, int32_t>> profile_pairs;
    std::vector<int64_t> profile_blobs;
    std::vector<uint64_t> peer_slots;   // the peer tier sizes a slot by layer, in the same profile order
    std::set<std::string> names;
    core::FileRange hc_fp8;
    uint64_t arena = 0, native = 0;
    DenseI8 i8;
    DenseStq stq;
    engine_local::LayerSplit::DenseBytes split_dense;
    int64_t n_vocab = 0;
    core::NativeHead::Form head_form;
    bool dflash2 = false;   // the block drafter runs (run_engine; the default --spec is 8)
    core::Dflash2Config dc;
    uint64_t dflash2_book = 0, dflash2_all = 0;
    core::ModelGeometry draft;   // the MTP drafter's, where the block drafter does not run
    bool has_mtp = false;
    uint64_t mtp_layer = 0;
    uint64_t draft_bind = 0;
    kernels::cpu::ExpertLayout tensor_half;   // each card's half of the experts
};

void read_pack(const model::MemoryAsk& ask, const Options& o, bool split, PlanPack& k) {
    const std::string& path = ask.req.paths.front();
    std::string err;
    const auto refuse = [&k](const std::string& why) { k.reason = "qwen4exp: " + why; };
    if (!k.mf.open(path, err) || !k.mf.load_meta(err) || !k.mf.register_gguf_view(err)) return refuse(err);
    core::model_sources(k.mf, k.srcs);
    core::ModelGeometry& g = k.g;
    try {
        const GgufFile meta(path);
        if (const std::string refused = geometry_from_meta(meta, g); !refused.empty()) return refuse(refused);
        select_shape(g);
    } catch (const std::exception& e) {
        return refuse(e.what());
    }
    if (g.dense()) return refuse("the dry run covers the models with routed experts");
    {
        std::vector<uint8_t> text;
        if (!core::read_range(k.srcs.experts_layout, text, err) ||
            !kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), g.n_layers, g.n_expert, err,
                                                   g.n_embd, g.n_ff))
            return refuse(err);
    }
    if (split) {
        const auto& lay = kernels::cpu::expert_layout();
        for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
            const auto& f = lay.fmt[(size_t) l];
            const std::string why = generate::split_expert_format_refusal(
                l, f.gu_type, f.d_type, ggml_type_name((uint32_t) f.gu_type), ggml_type_name((uint32_t) f.d_type));
            if (!why.empty()) return refuse(why);
        }
    }
    const core::Json& meta = k.mf.meta();
    if (o.expert_profile.empty()) {
        const std::string key = cli::profile_key(meta);
        const std::string prof = platform::install_root() + "/data/profiles/" + key + ".prof";
        uint64_t prof_bytes = 0;
        if (!key.empty() && platform::file_size(prof, prof_bytes) && prof_bytes > 0) k.profile = prof;
    }
    const std::string& profile = o.expert_profile.empty() ? k.profile : o.expert_profile;
    if (!profile.empty()) {
        // Use the start's ranking (model.cpp), including a saved adaptive order when it is valid.
        std::vector<std::pair<int32_t, int32_t>> pairs;
        int64_t slots = 0;
        uint64_t bytes = 0;
        if (!o.expert_profile.empty() && (!platform::file_size(profile, bytes) || !bytes))
            return refuse("--expert-profile " + profile + ": no such file, or it is empty");
        std::string save_err;
        const bool learned = o.serve && !o.expert_profile_save.empty() &&
            core::read_expert_profile(core::FileRange(o.expert_profile_save), g.n_layers, g.n_expert, pairs, slots, save_err);
        if (!learned && !core::read_expert_profile(core::FileRange(profile), g.n_layers, g.n_expert, pairs, slots, err))
            return refuse(err);
        if (!split && ask.cards.size() == 2 && o.gpus.given.size() == 2) {
            size_t at = 0, fill = 0;
            engine_local::peer_hot_share_order(pairs, o.gpus.given[1], at, fill);
        }
        const auto& layout = kernels::cpu::expert_layout();
        k.profile_blobs.reserve(pairs.size());
        for (const auto& pair : pairs) k.profile_blobs.push_back((int64_t) layout.blob_size(pair.first, pair.second));
        k.profile_pairs = std::move(pairs);
        k.cache.reset(k.profile_blobs);
        if (ask.cards.size() > 1) {
            k.peer_slots.reserve(pairs.size());
            for (const auto& pair : pairs) k.peer_slots.push_back(core::PeerExperts::slot_bytes(pair.first));
        }
    }
    const core::Json* tensors = meta.get("tensors");
    // the weights the start lays out before the cache (weights): the dense arena of the tensors no other copy serves, the
    // native projections, the int8 projections, the hyper-connection copies, the embedding's hot rows, the head, the
    // block drafter less the codebooks it keeps in host memory
    const core::PackFiles pack = core::PackFiles::from(k.srcs);
    const std::vector<std::string> shards = {path};
    std::set<std::string> skip;
    generate::for_each_index_name(pack.index, [&](const std::string& n) { k.names.insert(n); });
    // the hyper-connection matrices: a pack's FP8 copies are their only form (read at load); without them one card holds
    // the down/up matrices only as 8-bit copies (layer_plan)
    k.hc_fp8 = k.mf.range("hc_fp8");
    const bool hc8_copies = kernels::hc8_only() && k.hc_fp8.bytes == 0 && !split;
    if (hc8_copies)
        for (const std::string& n : k.names)
            if ((n.rfind("blk.", 0) == 0 && (n.ends_with(".hc_attn_down.weight") || n.ends_with(".hc_attn_up.weight") ||
                                             n.ends_with(".hc_ffn_down.weight") || n.ends_with(".hc_ffn_up.weight"))) ||
                n == "output_hc_down.weight" || n == "output_hc_up.weight")
                skip.insert(n);
    if (!generate::arena_skip(shards, meta, pack, skip, err) || !core::WeightTable::pool_bytes(pack, k.arena, err, &skip) ||
        !core::NativeDense::plan_bytes(shards, true, 0, -1, k.native, err))
        return refuse(err);
    if (!k.i8.open(meta.get("dense_i8"), k.names, err)) return refuse(err);
    if (!k.stq.open(meta.get("dense_stq"), k.names, err)) return refuse(err);
    g.dense_stq = !k.stq.empty();
    if (g.dense_stq) k.stq.prompt_bounds(0, g.n_layers, true, g.dense_stq_max_in, g.dense_stq_max_out, g.dense_stq_max_ff);
    if (split && !k.split_dense.read(pack, shards, g.n_layers, k.i8, &k.stq, nullptr))
        return refuse("the dense weights by layer cannot be read from the pack");
    const core::Json* et = tensors ? tensors->get("token_embd.weight") : nullptr;
    const core::Json* es = et ? et->get("shape") : nullptr;
    if (!es || es->items.size() != 2) return refuse("token_embd.weight has no shape");
    k.n_vocab = (int64_t) es->items[1].u64();
    // Startup checks an explicit vocabulary even when speculation is off.
    if (!o.draft_vocab.empty()) {
        std::string vocab_error = k.n_vocab > 0 ? "" : "the pack has no token_embd.weight to size the vocabulary";
        if (vocab_error.empty() && !core::draft_list_read(o.draft_vocab, k.n_vocab, k.srcs.mtp_draft_vocab, vocab_error))
            vocab_error = vocab_error.empty() ? "cannot be read" : vocab_error;
        if (!vocab_error.empty()) return refuse("--draft-vocab " + o.draft_vocab + ": " + vocab_error);
    }
    if (!core::NativeHead::plan_form({path}, k.mf, k.head_form, err)) return refuse(err);
    const uint64_t head = k.head_form.bytes();
    const int sessions = std::max(o.batch, 1);
    k.dflash2 = !k.srcs.dflash2.empty() && (o.drafter.empty() || o.drafter == "dflash2") && (!o.spec_given || o.spec >= 2);
    if (k.dflash2) {
        if (!core::Dflash2Config::from_meta(meta, g, k.srcs.dflash2.bytes, k.dc, err)) return refuse(err);
        const core::Json* d2 = meta.get("dflash2");
        k.dflash2_book = tensor_bytes(d2 ? d2->get("tensors") : nullptr, "candidate_selector.predecessor_codebook");
        if (o.gpus.mode != program::GpuMode::Tensor)
            k.dflash2_all = core::Dflash2Drafter::plan_bytes(k.dc, g, sessions, window_rows(o), k.srcs.dflash2.bytes, head);
    }
    k.has_mtp = !k.srcs.mtp_dense.empty() && !k.srcs.mtp_dense_index.empty() && !k.srcs.mtp_experts.empty() && !k.dflash2;
    if (k.has_mtp) k.draft = core::MtpDrafter::draft_geometry(core::MtpFiles::from(k.srcs), g);
    if (o.gpus.mode == program::GpuMode::Tensor && !core::hc_fp8_read(k.mf, err)) return refuse(err);
    const bool mtp_on = k.has_mtp && o.plan_spec >= 2;
    if (mtp_on && !split && !core::MtpDrafter::plan_bytes(core::MtpFiles::from(k.srcs), k.draft, k.mtp_layer, err)) return refuse(err);
    if (o.serve && k.dflash2 && o.gpus.mode != program::GpuMode::Tensor)
        k.draft_bind = core::Dflash2Drafter::bind_bytes(k.dc, k.srcs.mtp_draft_vocab, g.n_embd, sessions, k.head_form, k.n_vocab);
    else if (mtp_on)
        k.draft_bind = core::MtpDrafter::bind_bytes(core::MtpFiles::from(k.srcs), g.n_embd, o.plan_spec, k.head_form, k.n_vocab);
    if (o.gpus.mode == program::GpuMode::Tensor) {
        if (!k.stq.empty()) return refuse("gpu-mode tensor does not support meta.dense_stq packs yet");
        const auto* head_i8 = meta.get("head_i8");
        if (k.i8.empty() || k.mf.range(k.i8.section()).empty() || !k.hc_fp8.bytes || !k.head_form.i8 ||
            !head_i8 || !head_i8->get("scales_offset") || k.mf.range("head_i8").empty() || k.n_vocab <= 0)
            return refuse("tensor needs dense_i8, hc_fp8 and head_i8");
        if (o.drafter == "dflash2" && k.srcs.dflash2.empty()) return refuse("pack has no DFlash 2");
        if (o.drafter == "mtp" && !k.has_mtp) return refuse("pack has no MTP");
        const auto& layout = kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l)
            if (layout.has_per_expert(l)) return refuse("tensor requires uniform NVFP4 experts");
        if (k.dflash2) {
            const auto* df = meta.get("dflash2");
            const auto* tables = df ? df->get("tensors") : nullptr;
            uint64_t a = 0, b = 0;
            const uint64_t bytes = (uint64_t) k.n_vocab * k.dc.rank * 2;
            if (!tables || !bytes ||
                !core::dflash2_span(tables->get("candidate_selector.predecessor_codebook"), bytes, k.srcs.dflash2.bytes, a) ||
                !core::dflash2_span(tables->get("candidate_selector.successor_codebook"), bytes, k.srcs.dflash2.bytes, b))
                return refuse("invalid DFlash 2 codebooks");
            // Only a listed vocabulary with aligned, disjoint tables can cut them from the device slab.
            if (k.srcs.mtp_draft_vocab.empty() || bytes % 256 || std::min(a, b) + bytes > std::max(a, b))
                k.dflash2_book = 0;
        }
        if (!kernels::cpu::expert_layout_halved(layout, k.tensor_half, err)) return refuse(err);
    }
}

#include "tensor_cards.inc"

}  // namespace

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const Options& raw_o = static_cast<const Options&>(*ask.o);
    const size_t n_cards = ask.cards.size();
    const bool peer = n_cards > 1 && raw_o.gpus.mode == program::GpuMode::Peer;
    const bool split = n_cards > 1 && raw_o.gpus.mode == program::GpuMode::Split;
    const bool tensor = raw_o.gpus.mode == program::GpuMode::Tensor && !raw_o.gpu_plan;   // the start's plan only
    if (tensor && n_cards != 2) { p.reason = "qwen4exp: tensor requires two cards"; return; }
    if (n_cards > 1 && !peer && !split && !tensor) {
        p.reason = std::string("qwen4exp: gpu-mode ") + program::gpu_mode_name(raw_o.gpus.mode) + " has no dry run";
        return;
    }
    if (raw_o.gpus.diag_same || raw_o.gpus.cards.size() != n_cards) {
        p.reason = "qwen4exp: the dry run covers the chosen cards, not --diag-gpu-same";
        return;
    }
    if (tensor) {
        if (!raw_o.serve) p.reason = "tensor requires --serve";
        else if (raw_o.drafter == "dmtp") p.reason = "tensor does not support dmtp";
        else if (!raw_o.adapters.empty()) p.reason = "tensor does not support adapters";
        else if (!raw_o.images.empty() || !raw_o.image_at.empty()) p.reason = "tensor does not support one-shot image blocks";
        else if (raw_o.peer_exclusive) p.reason = "--peer-exclusive requires peer";
        for (const auto& card : raw_o.gpus.cards)
            if (!core::cuda_cc_is_ours(card.info.cc_major, card.info.cc_minor))   // as the start (engine_run)
                p.reason = "tensor requires two " + core::cuda_cc_name() + " cards";
        if (!p.reason.empty()) return;
    }
    if (const char* reason = cli::kv_streaming_error(ask.kv, raw_o.kv_resident)) {
        p.reason = std::string("qwen4exp: ") + reason;
        return;
    }
    if (const char* reason = cli::spec_window_error(raw_o)) {
        p.reason = std::string("qwen4exp: ") + reason;
        return;
    }
    {
        Options ask_o = raw_o;
        ask_o.kv = ask.kv;
        if (const char* reason = cli::kv_disk_error(ask_o, split)) {
            p.reason = std::string("qwen4exp: ") + reason;
            return;
        }
    }
    // every size below is the asked KV format's: the sessions', the floor's conversations' (read by plan_kv_floor) and the
    // drafter's.  The window width follows the asked batch: if the run's slots fall back to solo, the start narrows
    // --spec back to this window (sessions.cpp) and never widens past it, so no run outgrows the sized page tables
    const KvSwitches kv_switches(ask.kv, raw_o.kv_resident, raw_o.kv_disk, cli::kv_stream_window_rows(raw_o));
    const PlanPack& k = ask.reads->get<PlanPack>([&](PlanPack& t) { read_pack(ask, raw_o, split, t); });
    if (!k.reason.empty()) {
        p.reason = k.reason;
        return;
    }
    Options o = raw_o;
    o.kv = ask.kv;
    if (o.batch != 0 && cli::batch_slots_off_reason(o.serve, o.batch, false, split, ask.kv, (int) o.kv_resident) != nullptr)
        o.batch = 0;
    const core::ModelSources& srcs = k.srcs;
    core::ModelGeometry g = k.g;
    basalt::adapter::Cost adapters;
    if (!o.adapters.empty()) {
        std::string why;
        if (!basalt::adapter::cost(adapter_places(g), o.adapters, adapters, why)) {
            p.reason = "qwen4exp: " + why;
            return;
        }
        g.adapter_rank = std::max(1, adapters.rank);
    }
    const auto& lay = kernels::cpu::expert_layout();
    const uint64_t slot = (lay.max_blob + 255) / 256 * 256;   // a profiled cache's stride (cache_size)
    uint64_t experts_bytes = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) experts_bytes += lay.layer_total_bytes(l);
    const int64_t n_experts = g.n_layers * g.n_expert;
    const int64_t ranked = k.profile_blobs.empty() ? n_experts : (int64_t) k.profile_blobs.size();
    const int64_t cap = o.expert_cache > 0 ? std::min<int64_t>(o.expert_cache, ranked) : n_experts;
    const int64_t want = ask.context > 0 ? ask.context : o.max_context;
    const int sessions = std::max(o.batch, 1);
    p.kv = ask.kv;
    p.context = want;
    const core::Json& meta = k.mf.meta();
    const core::Json* kvs = meta.get("gguf_kv");
    const core::Json* longest = kvs ? kvs->get("qwen4exp.context_length") : nullptr;
    p.longest = longest ? (int64_t) longest->u64() : want;
    p.experts_total = n_experts;
    p.experts_total_bytes = experts_bytes;
    // the options as the start resolves them before it loads (engine_run): a server reads the engine's expert profile for
    // this model, then the built-in defaults (resolve_model_options: the prompt chunks, the experts' RAM copy); the
    // drafter's windows are the planned ones (planned_spec)
    Options r = o;
    if (r.expert_profile.empty()) r.expert_profile = k.profile;
    if (cli::resolve_model_options(r, split) && tensor) {
        p.reason = "invalid tensor load options";
        return;
    }
    if (tensor) {
        if (r.expert_profile.empty()) { p.reason = "tensor needs an expert profile for serving"; return; }
        r.spec = o.plan_spec;
        // the runtime sizes read the process-wide layout: it holds the halves for this sizing only
        const kernels::cpu::ExpertLayoutScope halves(k.tensor_half);
        tensor_cards(ask, r, k, p);
        return;
    }
    const int spec = o.plan_spec;
    r.spec = spec;
    std::vector<int64_t> profile_blobs = k.profile_blobs;
    if (profile_blobs.empty()) {
        profile_blobs.reserve((size_t) n_experts);
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e)
                profile_blobs.push_back((int64_t) lay.blob_size((int32_t) l, (int32_t) e));
    }
    const auto peer_prompt = o.serve && peer && r.prefill_chunk > 0
        ? prefill::Prefill::peer_memory(g, r.prefill_chunk)
        : prefill::Prefill::PeerMemory{};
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

    // the weights the start lays out before the cache (read_pack), and the adapters' factors
    c.weights += adapters.dense + (split ? 0 : adapters.experts);
    c.weights += core::cuda_malloc_bytes(k.arena) + core::cuda_malloc_bytes(k.native);
    c.weights += core::cuda_malloc_bytes(k.i8.bytes(0, g.n_layers, true));
    c.weights += core::cuda_malloc_bytes(k.stq.bytes(0, g.n_layers, true));
    c.weights += k.hc_fp8.bytes > 0 ? core::cuda_malloc_bytes(k.hc_fp8.bytes)
                                    : core::Verifier::hc8_plan_bytes([&](const std::string& n) { return k.names.count(n) > 0; }, g);
    const uint64_t embd = tensor_bytes(tensors, "token_embd.weight");
    const int64_t n_vocab = k.n_vocab;
    c.weights += core::cuda_malloc_bytes(embd / (uint64_t) n_vocab * (uint64_t) std::min<int64_t>(core::NativeEmbed::kHotRows, n_vocab));
    p.host.pinned += embd;   // the embedding, mapped
    const core::NativeHead::Form& head_form = k.head_form;
    c.weights += core::cuda_malloc_bytes(head_form.bytes());
    // the block drafter when speculation is on
    const bool dflash2 = k.dflash2;
    if (dflash2) {
        c.weights += core::cuda_malloc_bytes(srcs.dflash2.bytes - 2 * k.dflash2_book);
        c.workspace += k.dflash2_all - srcs.dflash2.bytes;
        p.host.pinned += 2 * k.dflash2_book;
    }
    c.workspace += core::cuda_malloc_bytes((uint64_t) n_vocab * 4);   // the logits
    // the MTP drafter where the block drafter does not run (run_engine): its K/V on CUDA0 counts toward the KV floor
    const core::ModelGeometry* draft_ptr = k.has_mtp ? &k.draft : nullptr;
    const bool mtp_on = draft_ptr != nullptr && spec >= 2;
    const core::ModelGeometry* active_draft = mtp_on ? draft_ptr : nullptr;
    const int64_t kv_floor_elastic = generate::elastic_kv_floor_cells(o, want, split);
    if (mtp_on && !split) {   // the draft layer, loaded before the cache (sessions): its weights, then its K/V and buffers
        c.weights += k.mtp_layer;
        c.workspace += generate::mtp_working_bytes(k.draft, g.n_expert_used, want, spec, o.mtp_window,
                                                   std::max(o.batch, 0), kv_floor_elastic);
        // a draft K/V store per batch slot and the main sequence's, mapped whole at load unless the elastic KV backs them
        // with the slots' cells
        if (kv_floor_elastic == 0)
            c.workspace += core::MtpDrafter::stores_bytes(k.draft, want, want, std::max(o.batch, 0), spec, o.mtp_window);
    }

    // Without a layer split the solo session doubles as slot 0.
    const uint64_t kv_unbacked = generate::size_sessions(c, o, g, split ? nullptr : active_draft, spec, want,
                                                         kv_floor_elastic, o.serve ? sessions - 1 : 0);
    // Streamed target K/V and the MTP ring's backing are page-locked in RAM. What one card's start has
    // registered by the time it sizes its cache (the n-gram table read from RAM, the embedding, the block drafter's
    // codebooks, those K/V copies) costs that card the mapping's page tables out of the free memory the cache is sized from.
    // With the RAM pool (--kv-ram-pool-mib) the start pins only the solo session's first cells; the rest of the budget is
    // claimed (platform::ram_claim): the experts' RAM copy and the checkpoints are sized beside it, and cache_size counts
    // its mapping with what is pinned after the cache (sessions.cpp).
    // The pool runs where the start's options take it (options.cpp): serving, one card, a context past --kv-resident, not
    // K8V5; the start refuses the rest, and below the context that streams it is not counted.
    const bool kv_ram_pool = o.kv_ram_pool_mib > 0 && o.serve && o.kv_resident > 0 && ask.kv != "k8v5" &&
                             want > std::max<int64_t>(o.kv_resident, core::qsa_kv_resident_min());
    const uint64_t kv_ram_budget = kv_ram_pool && !split && !peer ? (uint64_t) o.kv_ram_pool_mib * kMiB : 0;
    uint64_t kv_ram_claim = 0, kv_ram_held = 0;
    if (mtp_on) p.host.pinned += core::MtpDrafter::host_bytes(k.draft, want, spec, o.mtp_window, std::max(o.batch, 0));
    if (!split) {
        uint64_t kv_host = (uint64_t) (o.serve ? sessions : 1) * core::session_host_bytes(g, want);
        if (kv_ram_budget > 0) {
            // the solo session's first cells, backed for the start's warm passes (sessions.cpp)
            kv_ram_held = (uint64_t) g.n_qsa_layers() *
                          core::qsa_state_host_pool_bytes(g, want, std::min<int64_t>(core::kElasticKvBaseBatch, want),
                                                          core::vmm::host_granularity());
            kv_host = std::min(kv_ram_held, kv_ram_budget);
            kv_ram_claim = kv_ram_budget - kv_host;
        }
        p.host.pinned += kv_host;
        // The kv-disk tier's shared backing store is one allocation per start when streaming is active
        // (matching session_init's slots < pages check): add its pinned, pageable, and VRAM bytes once.
        if (!o.kv_disk.empty() && (ask.kv == "int8" || ask.kv == "fp16") && o.kv_resident > 0 && g.n_qsa_layers() > 0) {
            const basalt::kernels::QsaShapes sh = basalt::core::qsa_shapes(g);
            const int64_t pages = (want + sh.page_size - 1) / sh.page_size;
            const int64_t slots =
                (std::max(o.kv_resident, basalt::core::qsa_kv_resident_min()) + sh.page_size - 1) / sh.page_size;
            if (slots < pages) {
                const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
                const int n_qsa = (int) std::max<int64_t>(g.n_layers / I, g.n_qsa_layers() > 0 ? 1 : 0);
                const basalt::kernels::KvDiskBytes b = basalt::kernels::kv_disk_bytes(
                    sh, n_qsa, pages,
                    basalt::kernels::kv_disk_staging_blocks(sh, basalt::core::qsa_kv_window_rows()),
                    ask.kv == "fp16" ? basalt::kernels::kKvF16 : basalt::kernels::kKvInt8);
                p.host.pinned += b.pinned;
                p.host.pageable += b.pageable;
                c.workspace += b.vram;
            }
        }
        const uint64_t ple = ask.req.ple_io == "ram" ? tensor_bytes(tensors, "per_layer_token_embd.weight") : 0;
        c.workspace += core::pin_mapping_bytes(p.host.pinned + ple);
    }

    // what the start allocates after the cache, beside the reserve: cache_size's late terms, from the same functions
    // (late_bytes.hpp), at the window rows the start picks from the memory free when it sizes its cache, or the bound
    // an explicit partial cache on one card gives them (explicit_partial_window_rows)
    const bool slot_windows = o.batch > 0 && cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident);
    const bool batch_windows = o.serve && o.batch >= 2 && !split;
    generate::LateAsk la;
    la.g = &g;
    la.head = &head_form;
    la.n_vocab = n_vocab;
    la.k = g.n_expert_used;
    la.max_cells = want;
    la.serve = o.serve;
    la.solo = generate::solo_verify(o);
    la.one_card = !split;
    la.slot0_is_solo = o.batch > 0 && !split;
    la.mtp = mtp_on;
    la.prompt_reads = r.prefill_chunk > 0;
    la.window_slots = slot_windows ? sessions : 0;
    // the start's DMTP drafter (engine_run's pick) runs the MTP beside its block: no fold
    const bool whole_stack = o.gpus.mode == program::GpuMode::One || o.gpus.mode == program::GpuMode::Peer;
    const bool dmtp_on = !k.srcs.dmtp.empty() && o.gpus.mode != program::GpuMode::Split &&
                         (o.drafter == "dmtp" || (o.drafter.empty() && whole_stack));
    la.gdn_fold = core::Verifier::fold_rule(g, o.serve, o.batch, o.gpus.mode == program::GpuMode::One, slot_windows, mtp_on && !dmtp_on, o.vision, spec);
    la.checkpoint_layers = o.serve && o.prompt_cache > 0 ? g.n_layers : 0;
    la.draft_bind = k.draft_bind;
    la.peer_prompt = peer_prompt.main;
    // the free memory the start sizes its cache from: after the prompt path's handle and the windows' kernel tables
    const int64_t sizing_free = (int64_t) c.free - (int64_t) (c.weights + c.workspace + c.kv + serve::kPromptHandleBytes);
    const auto window_b = [&la](int rows) -> int64_t { return (int64_t) generate::window_bytes(la, rows); };
    const generate::LateBytes bare = generate::late_bytes(la, 0, 0, false);
    const int64_t fixed = (int64_t) c.reserve + (int64_t) (bare.held() + bare.first);
    const int auto_rows = generate::auto_window_rows(o.batch, spec, g.n_expert_used, batch_windows, split, sizing_free - fixed,
                                                (int64_t) experts_bytes, window_b);
    const int explicit_rows =
        generate::explicit_partial_window_rows(o.serve, n_cards == 1, o.batch, spec, r.expert_cache, n_experts);
    const int rows = explicit_rows > 0 ? explicit_rows : auto_rows;
    r.window_rows = rows;
    const uint64_t graph_budget =
        generate::batch_graph_budget(rows, sizing_free - fixed - window_b(rows) - (int64_t) experts_bytes, batch_windows);
    // what the slots' first use takes that a cache without the elastic KV's tail leaves out for them (cache_size)
    const uint64_t batch_first =
        o.serve && kv_floor_elastic == 0
            ? generate::batch_first_bytes(slot_windows, rows, graph_budget, o.batch,
                                          batch_windows && k.dflash2 ? core::Dflash2Drafter::ring_set_bytes(k.dc) : 0,
                                          core::vmm::granularity())
            : 0;
    // the checkpoint pool: the conversations --prompt-cache keeps and one for a save, each a running state, up to its limit
    const uint64_t running = la.checkpoint_layers > 0 ? generate::late_bytes(la, 0, 0, false).checkpoint : 0;
    const uint64_t checkpoints = o.prompt_cache > 0 ? std::min<uint64_t>((uint64_t) o.checkpoint_pool_mib * kMiB,
                                                                         (uint64_t) (o.prompt_cache + 1) * running)
                                                    : 0;
    if (!split) {   // the host bytes the server locks after the cache (pin_plan.hpp): the RAM copy of the experts and the checkpoints
        generate::PinFacts pf;
        pf.experts_in_ram = r.resident_cpu_experts;
        pf.pin = r.resident_pin;
        pf.expert_bytes = experts_bytes;
        const generate::LateBytes sized = generate::late_bytes(la, rows, graph_budget, false);
        pf.cache_room = (uint64_t) std::max<int64_t>(0, sizing_free - (int64_t) c.reserve - (int64_t) (sized.held() + sized.first + batch_first));
        if (o.expert_cache > 0 && !k.profile_blobs.empty()) pf.cache_room = k.cache.fit(pf.cache_room, 0, cap).bytes;
        pf.profile_blobs = k.profile_blobs;
        if (pf.profile_blobs.empty()) {
            for (int64_t l = 0; l < g.n_layers; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e) pf.profile_blobs.push_back((int64_t) lay.blob_size((int32_t) l, (int32_t) e));
        }
        pf.prompt_lends = r.prefill_chunk > 0;
        pf.lend_auto = r.prefill_auto;
        pf.kv_tail_bytes = kv_unbacked;
        pf.resident_budget = r.resident_budget;
        pf.ram_known = true;
        pf.pinnable = ask.host_available - std::min(ask.host_available, kv_ram_budget);
        pf.checkpoints = checkpoints;
        la.pinned = generate::pinned_after_cache(pf).total() + kv_ram_claim;
    }
    const generate::LateBytes sized = generate::late_bytes(la, rows, graph_budget, false);   // what the cache is sized beside
    const generate::LateBytes held = generate::late_bytes(la, rows, graph_budget, true);    // what is out when the floor is held
    c.runtime = serve::kPromptHandleBytes + sized.held() + sized.first + batch_first;

    int64_t on_gpus_full = 0;
    if (split) {
        if (!split_cards(ask, o, srcs, g, active_draft, spec, k.split_dense, c.reserve, slot, want, k.profile_pairs, p, on_gpus_full,
                         adapters.dense + adapters.experts / n_cards))
            return;
    } else {
        // the RAM copy of the experts and its mapping on the card
        // the KV floor (--kv-pool), held once everything else is placed (Engine::hold_pool_floor): the conversations of every slot
        // beside the room the cache leaves above the slots a token needs; the cells the start backs count toward it
        // (with the whole context backed at start, the floor is held already)
        const int64_t least = g.n_expert_used * g.n_layers;
        const uint64_t headroom = serve::pool_graph_headroom(o.batch > 0, cli::kv_has_batch_kernels(ask.kv, (int) o.kv_resident));
        if (o.kv_floor != 0 && kv_floor_elastic > 0) {
            model::KvFloorAt fc = floor_at(o, g, active_draft, spec, kv_floor_elastic, want, 0, -1, "");
            // the room the start's hold finds (pool_floor_room): its free memory above the reserve and the headroom, and the
            // cache down to the lowest segment that leaves a prompt loan its slots (lowest_cut); the cache's own size cancels
            const int64_t cache_slots = std::clamp<int64_t>(
                generate::slots_within_budget(profile_blobs,
                                              sizing_free - (int64_t) (c.reserve + sized.held() + sized.first), slot),
                0, cap);
            const int64_t cut = loan_cut(r, g, want, cache_slots, profile_blobs, slot, kv_unbacked,
                                         (int64_t) c.reserve, slot_windows ? (int64_t) serve::kGraphHeadroom : 0);
            fc.free = (uint64_t) std::max<int64_t>(0, sizing_free - (int64_t) (held.held() + c.reserve + headroom) - cut);
            std::vector<model::KvFloorLaid> laid;
            p.why = model::plan_kv_floor(o.kv_floor, {fc}, laid);
            model::lay_kv_floor(c, laid[0]);
        }
        const int64_t room = (int64_t) c.free - (int64_t) (c.weights + c.workspace + c.kv + c.reserve + c.runtime);
        // Keep the whole-slot budgets used by the start and the minimum-room check. The profile can pack more
        // than one small expert into the bytes granted for a single largest blob.
        const int64_t room_slots = std::max<int64_t>(room, 0) / (int64_t) slot;
        const uint64_t tail = c.kv_full > c.kv ? c.kv_full - c.kv : 0;
        const int64_t left = room_slots - (int64_t) ((tail + slot - 1) / slot);
        if (!k.profile_blobs.empty()) {
            // With an explicit count the last pair can use the bytes left over after the last whole stride.
            const uint64_t available = (uint64_t) std::max<int64_t>(room, 0);
            const auto fit = o.expert_cache > 0
                ? k.cache.fit(available, available > tail ? available - tail : 0, cap)
                : k.cache.fit((uint64_t) room_slots * slot, (uint64_t) std::max<int64_t>(left, 0) * slot);
            if (o.expert_cache > 0 && fit.slots < cap && p.why.empty())
                p.why = core::exact_slots_refusal(o.expert_cache, fit.slots, "", available + c.reserve, reserve.mib);
            c.experts = fit.slots;
            c.experts_full = fit.full;
            c.expert_bytes = fit.bytes;
        } else {
            c.experts = std::min(room_slots, n_experts);
            if (o.expert_cache > 0) c.experts = std::min<int64_t>(c.experts, o.expert_cache);
            c.experts_full = std::clamp<int64_t>(left, 0, c.experts);
            c.expert_bytes = (uint64_t) c.experts * slot;
        }
        p.cards.push_back(c);
        on_gpus_full = c.experts_full;
        if (peer && p.why.empty()) {   // peers can take the rest of the ranking, then copies unless exclusive
            const auto peers = peer_cards(ask, r, g, c.experts, k.peer_slots, la.pinned, head_form, n_vocab, peer_prompt.peer,
                                          adapters.dense + adapters.experts, p);
            int64_t dealt = 0;
            for (const model::CardMemory& q : peers) dealt += q.experts;
            on_gpus_full = std::min(ranked, c.experts_full + dealt);
        }
        // A token reads K experts per layer. A packed profile can leave more slots than the largest stride
        // predicts. A short profile or an explicit cap does not reduce the room available for a token.
        const int64_t working = std::max(left, c.experts_full);
        if (p.why.empty() && working < least) {
            p.why = "--max-context " + std::to_string(want) + ": its KV leaves the main card's expert cache " +
                    std::to_string(working) + " slots, a token needs " + std::to_string(least);
        } else if (p.why.empty() && room < (int64_t) slot) {
            p.why = "the main card has " + std::to_string(c.free >> 20) + " MiB free; the dense weights, the session and the reserve take " +
                    std::to_string((c.weights + c.workspace + c.kv + c.reserve + c.runtime) >> 20) + " MiB, which leaves no expert cache";
        }
    }

    // The CPU count is for a full context. The host copy is chosen at load, before the KV grows.
    p.host.experts = n_experts - on_gpus_full;
    const bool skip_copy = n_cards == 1 && !r.resident_budget_given && !p.cards.empty() &&
                           p.cards.front().experts == n_experts && !k.profile_blobs.empty() && core::current_device_integrated();
    p.host.expert_bytes = generate::host_expert_bound(experts_bytes, r.mmap_experts, r.resident_cpu_experts,
                                                     r.resident_budget, skip_copy);
    p.host.pinned += checkpoints + peer_prompt.host + kv_ram_claim;
    if (const uint64_t ple = tensor_bytes(tensors, "per_layer_token_embd.weight"); ple > 0) {
        p.host.ple_mode = ask.req.ple_io;
        if (ask.req.ple_io == "ram") p.host.ple = ple;
    }
    p.host.available = ask.host_available;

    if (p.why.empty() && !r.mmap_experts && experts_bytes > ask.host_available) {
        p.why = "the experts need " + std::to_string(experts_bytes >> 30) + " GiB of RAM, " +
                std::to_string(ask.host_available >> 30) + " GiB is available";
    }
    // the RAM pool's refusals, in the start's order (options.cpp, then sessions.cpp after the experts' RAM)
    if (p.why.empty() && o.kv_ram_pool_mib > 0 && o.serve && o.kv_resident > 0) {
        platform::HostMemory hm;
        const uint64_t reserve = platform::ram_reserve(), keep = core::plan_reserve(reserve);
        if (ask.kv == "k8v5") {
            p.why = "--kv-ram-pool-mib does not support --kv k8v5";
        } else if (kv_ram_pool) {   // a context --kv-resident holds whole streams nothing: the pool is not counted there
            if (split || peer)
                p.why = "--kv-ram-pool-mib runs on one GPU";
            else if (core::vmm::host_granularity() == 0)
                p.why = "--kv-ram-pool-mib needs a driver that maps pinned RAM piece by piece (host VMM)";
            else if (platform::host_available_memory(hm) &&
                     platform::ram_usable(hm, reserve) < kv_ram_budget + (keep - reserve))
                p.why = "--kv-ram-pool-mib " + std::to_string(o.kv_ram_pool_mib) + ": " + std::to_string(hm.pinnable >> 20) +
                        " MiB of RAM can be pinned and " + std::to_string(keep >> 20) + " MiB stay free; lower the pool";
            else if (kv_ram_held > kv_ram_budget)
                p.why = "--kv-ram-pool-mib " + std::to_string(o.kv_ram_pool_mib) + ": the first " +
                        std::to_string(std::min<int64_t>(core::kElasticKvBaseBatch, want)) + " cells alone take " +
                        std::to_string(kv_ram_held >> 20) + " MiB; raise the pool";
        }
    }
}

}  // namespace basalt::models::qwen4exp
