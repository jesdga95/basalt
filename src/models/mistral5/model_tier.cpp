// src/models/mistral5/model_tier.cpp - the model's expert tiers: the descriptor each card's tier opens from (its
// own slice of the expert layers with a split, on a one-card GpuCards so no peer machinery opens) and the per-card
// open that fills tiers_ and pins the CPU pool rows beside every card's device.
#include "models/mistral5/model.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_rows.hpp"
#include "basalt/model/flag_defaults.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/spec/draft_vocab.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <iterator>

namespace basalt::models::mistral5 {

namespace {


bool automatic_placement(const model::LoadRequest& req) {
    return automatic_vram_placement(req.expert_cache, req.diag_tier_frozen, req.diag_tier_vram, req.diag_tier_ram);
}

bool automatic_copies(const model::LoadRequest& req) {
    return req.gpus.mode == program::GpuMode::One && automatic_placement(req);
}

// The lendable tail is only usable when the KV array can back lazily (VMM); an eagerly backed
// array would have to fit the whole context beside the copies at startup. Any failure (no cards,
// no device, unsupported VMM, device restore) means no grant: the full reserve is the safe sizing.
bool vmm_lazy_ok(const model::LoadRequest& req) {
    if (req.gpus.cards.empty()) return false;
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) return false;
    const int dev = req.gpus.cards[0].device;
    if (dev == cur) return core::vmm::supported();
    if (cudaSetDevice(dev) != cudaSuccess) return false;
    const bool ok = core::vmm::supported();
    return cudaSetDevice(cur) == cudaSuccess && ok;
}
}  // namespace


// The tier descriptor of card `card`: with one card every routed layer of the pack, with a split only that card's slice
// of the expert layers (its block MoE layers in order, then the MTP layer on card 0) on a one-card GpuCards so the tier
// opens no peer machinery and joins the split's one shared CPU pool.
core::ExpertTierSpec Mistral5Model::tier_spec(int card) const {
    const Geometry& g = pack_.geo;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    if (split()) {
        const TierLayerSlice slice = split_tier_slice(g, cut_first_, card, mtp_, (int) pack_.experts.size());
        s.n_layers = (int) slice.layers.size();
        for (int gi : slice.layers) {
            const ExpertLayer& el = pack_.experts[(size_t) gi];
            core::ExpertTierSpec::Layer lay;
            lay.gu_type = el.gu_type;
            lay.d_type = el.d_type;
            lay.offset = el.offset;
            lay.blob_bytes = el.blob_bytes;
            lay.relu2 = g.clamp;
            s.layers.push_back(lay);
        }
        s.layer_weights = slice.weights;
        s.gpus.mode = program::GpuMode::One;
        s.gpus.cards.clear();
        s.gpus.cards.push_back(model::GpuCards::Card{});
        s.gpus.cards.back().device = card_device(card);
        const int total_profile_layers = g.mtp_layers > 0 ? g.n_moe + 1 : g.n_moe;
        if (!slice.layers.empty() && total_profile_layers > 0 && (int) slice.layers.size() <= total_profile_layers) {
            s.profile_layers = total_profile_layers;
            s.profile_layer_lo = 0;
            s.profile_layer_ids = slice.layers;
        }
        const kernels::cpu::PoolAffinity aff =
            flags_.pool_affinity_given ? flags_.pool_affinity : kernels::cpu::PoolAffinity::All;
        if (!split_pool_)
            split_pool_ = std::make_shared<kernels::cpu::ExpertPool>(
                kernels::cpu::start_pool_workers(flags_.pool_workers, flags_.pool_affinity_given, aff), aff);
        s.shared_pool = split_pool_;
    } else {
        const int layers = (int) pack_.experts.size();
        s.n_layers = layers;
        for (const ExpertLayer& el : pack_.experts) {
            core::ExpertTierSpec::Layer lay;
            lay.gu_type = el.gu_type;
            lay.d_type = el.d_type;
            lay.offset = el.offset;
            lay.blob_bytes = el.blob_bytes;
            lay.relu2 = g.clamp;
            s.layers.push_back(lay);
        }
        s.gpus = flags_.gpus;
        if (layers == (int) std::size(kLayerSlotWeights) || layers == (int) std::size(kLayerSlotWeights) - 1)
            s.layer_weights.assign(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + layers);
        if (g.mtp_layers > 0 && layers == g.n_moe) {
            s.profile_layers = g.n_moe + 1;
            s.profile_layer_lo = 0;
        }
        // The final layer is the drafter. Its weights keep the pack layout when sector packing is off.
        // Keep this assignment outside profile_layers: the drafter layer is what enables it.
        s.mxfp4_sector_layers = mxfp4_sector_layers_of(g, layers, mtp_, slots_, flags_);
    }
    s.path = flags_.paths.empty() ? std::string() : flags_.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.diag_tier_ram = flags_.diag_tier_ram;
    s.diag_tier_vram = flags_.diag_tier_vram;
    s.diag_tier_frozen = flags_.diag_tier_frozen;
    s.keep_homes = flags_.mmap_experts;
    s.visit_reads = true;   // the doorbell's thread computes a window's misses, the lookups follow a window later (TierExperts)
    if (flags_.mmap_experts) {
        s.diag_tier_ram = 0;   // keep VRAM homes pinned, back all off-card experts directly from MappedFile (0 pinned RAM)
        basalt::log::info("basalt mistral5", "mmap-experts: VRAM homes pinned, off-card experts backed by mmap (0 pinned RAM)");
    }
    s.vram_reserve_mib = split() && card != 0 ? (int) (kSplitMargin >> 20) : reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = flags_.peer_reserve_mib;
    s.peer_reserves_mib = flags_.peer_reserves_mib;
    s.peer_split = !split() && flags_.gpus.cards.size() > 2;   // with several second cards, each holds a share of every layer
    // Prompt passes stage every off-card expert. Leave room on the peer to map the RAM sources.
    if (!split() && flags_.gpus.mode == program::GpuMode::Peer && flags_.gpus.cards.size() == 2 &&
        !flags_.peer_reserve_given && flags_.peer_reserves_mib.empty() &&
        flags_.peer_reserve_mib == model::flag_default::peer_reserve_mib && !flags_.resident_budget &&
        s.diag_tier_ram < 0) {
        uint64_t slot = 0;
        for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
        const uint64_t unit = slot * (uint64_t) pack_.experts.size();
        const uint64_t bytes = unit * (g.n_expert + 1);   // one swap spare per layer
        s.peer_prefill_reserve_bytes =
            core::host_vmm_peer_reserve(flags_.gpus.cards[1].device, flags_.peer_reserve_mib * kMiB, bytes, unit);
        if (s.peer_prefill_reserve_bytes)
            basalt::log::info(s.area.c_str(), "peer headroom for prompt copies: %.1f MiB extra",
                              (double) s.peer_prefill_reserve_bytes / kMiB);
    }
    s.expert_cache = flags_.expert_cache;
    s.resident_budget = flags_.resident_budget;
    s.pool_workers = flags_.pool_workers;
    s.pool_affinity = flags_.pool_affinity;
    s.pool_affinity_given = flags_.pool_affinity_given;
    s.expert_profile = flags_.expert_profile;
    s.admit_uses = kAdmitUses;
    s.claims_per_row = kClaimsPerRow;
    s.victim_half_life = kVictimHalfLife;
    s.admit_margin = kAdmitMargin;
    s.lead_copies = true;
    s.shared_ram_ok = true;  // pool replicas may share one canonical RAM expert region (ExpertTier gates it)
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    s.sparse_down = true;
    s.lead_quantizer = true;   // the decode experts' activations: bk::native_quantize_q8_1 (session_forward.cpp)
    if (flags_.gpus.cards.size() <= 1 && flags_.expert_cache <= 0 && !flags_.diag_tier_frozen &&
        flags_.diag_tier_ram < 0 && flags_.diag_tier_vram < 0)
        s.weight_home_copies = true;
    if (flags_.gpus.cards.size() <= 1 && !flags_.diag_tier_frozen && flags_.diag_tier_ram < 0 && flags_.diag_tier_vram < 0)
        s.prefer_copy_on_cold_tie = s.refill_beside_windows = true;
    return s;
}

// The tiers: copies of the experts on each card beside what its context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, const Sizing& sizing, core::LoadPlan& reads, std::string& err) {
    return open_tier_cards(req, sizing, {}, reads, err);
}

bool Mistral5Model::open_tier(const model::LoadRequest& req, const std::vector<uint64_t>& need, core::LoadPlan& reads,
                              std::string& err) {
    return open_tier_cards(req, Sizing{}, need, reads, err);
}

bool Mistral5Model::open_tier_cards(const model::LoadRequest& req, const Sizing& sizing, const std::vector<uint64_t>& need,
                                    core::LoadPlan& reads, std::string& err) {
    const Geometry& g = pack_.geo;
    const uint64_t slot = expert_slot(pack_.experts);
    stage_slot_ = slot;
    const int ncards = split() ? cards() : 1;
    tiers_.clear();
    tiers_.resize((size_t) ncards);
    experts_.clear();
    experts_.resize((size_t) ncards);
    tier_rows_.assign((size_t) ncards, nullptr);
    prompt_reserve_card_.assign((size_t) ncards, 0);
    // With every part on card 0 (--diag-gpu-same), each tier keeps its own part's need and every later part's free:
    // a tier opened first must not take room the later parts' tiers and sessions still need.
    std::vector<uint64_t> reserved;
    if (split_same()) {
        reserved.assign((size_t) ncards, 0);
        const auto need_at = [&](int i) {
            return (size_t) i < need.size() ? need[(size_t) i] : (need.empty() ? 0 : need.front());
        };
        uint64_t tail = 0;
        for (int i = ncards - 1; i >= 0; --i) {
            tail += need_at(i);
            reserved[(size_t) i] = tail;
        }
    }
    for (int c = 0; c < ncards; ++c) {
        const core::OnDevice on(card_device(c));
        core::ExpertTierSpec s = tier_spec(c);
        if (!split() && sizing.kv_host_bytes > 0) {   // host-VMM KV rows are pinned host RAM, counted once
            const uint64_t kv_host = sizing.kv_host_bytes;
            s.host.bytes = [kv_host] { return kv_host; };
            reads.planned_ram_bytes += kv_host;
        }
        float* rows = nullptr;
        if (cudaHostAlloc((void**) &rows, (size_t) window_rows() * g.n_used * g.n_latent * sizeof(float),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot pin the experts' host rows";
            return false;
        }
        tier_rows_[(size_t) c] = rows;
        if (!split() || req.gpus.mode == program::GpuMode::Peer)
            core::PeerExperts::set_capacity(window_rows() * g.n_used);   // a second card takes a whole window's pairs in one launch
        auto tier = std::make_unique<core::ExpertTier>(std::move(s));
        const uint64_t card_need =
            !reserved.empty()
                ? reserved[(size_t) c]
                : (split() ? ((size_t) c < need.size() ? need[(size_t) c] : (need.empty() ? 0 : need.front()))
                           : sizing.need);
        Sizing szc = sizing;
        szc.need = card_need;
        if (split()) {
            szc.slot = slot;
            szc.prompt_room = PromptPath::reserve_bytes(g, ctx_);
        }
        prompt_reserve_card_[(size_t) c] = szc.prompt_room;
        const core::ExpertTier::Reserve res = tier_reserve(szc);
        if (!tier->open(res, rows, reads, err)) return false;
        tiers_[(size_t) c] = std::move(tier);
    }
    prompt_reserve_bytes_ = prompt_reserve_card_.empty() ? 0 : prompt_reserve_card_.front();
    const uint64_t keep = platform::ram_reserve();
    if (platform::HostMemory hm; platform::host_available_memory(hm))
        tier_ram_room_ = core::ram_tier_room(hm, keep, true, core::plan_reserve(keep) - keep);
    kv_host_bytes_ = sizing.kv_host_bytes;
    tier_ram_room_ -= std::min(tier_ram_room_, kv_host_bytes_);   // host KV cells are backed only as a conversation grows
    stage_experts_ = g.n_expert;
    return true;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    const bool kv_host_vmm = req.kv_host_vmm && req.gpus.mode != program::GpuMode::Split &&
                             !(req.gpus.cards.size() > 1 && req.gpus.mode == program::GpuMode::Tensor) &&
                             core::vmm::host_granularity() > 0;
    const uint64_t full_row = cell_bytes(g, kv, mtp);
    const uint64_t idx_row = (uint64_t) (g.sdsa_layers() + (mtp ? 1 : 0)) * ((kIdxRowBytes + 15ull) & ~15ull);
    const uint64_t vram_row = kv_host_vmm ? idx_row : full_row;
    z.kv_per_token = vram_row;
    z.kv_host_bytes = kv_host_vmm && full_row > idx_row ? (full_row - idx_row) * (uint64_t) context : 0;
    z.cells = vram_row * (uint64_t) context + (uint64_t) z.slots * (4ull << 20);
    // Admission and the pool still count the whole context. Automatic copies can use the unbacked
    // tail past the default context; Session::ensure returns segments as the cells map. A peer
    // primary with roomy RAM homes is copies-only (0 main-card homes; plan_homes homes places on
    // the main card only when RAM falls short, and those placements keep the tier's lend guards),
    // so the same lendable tail applies there; the temporary decode copies gated by
    // automatic_copies stay single-card only. The VMM probe runs last, inside the slot/context
    // guards, so ineligible starts never touch the device.
    const bool peer_auto = req.gpus.mode == program::GpuMode::Peer && automatic_placement(req);
    if (context > kDefaultContext && z.slots == 1 && (automatic_copies(req) || (peer_auto && vmm_lazy_ok(req))))
        z.lendable = vram_row * (uint64_t) (context - kDefaultContext);
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    const uint64_t state_slack = kv_host_vmm ? (uint64_t) z.slots * (4ull << 20) : 0;
    const uint64_t all_states = (uint64_t) z.slots * state + state_slack;
    z.pool = z.cells + all_states;
    const uint64_t need_states = kv_host_vmm ? all_states : core::policy::slot_state_room(state, z.slots, req.diag_tier_frozen);
    z.need = z.cells + need_states + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
    uint64_t one_each = 0;
    for (const ExpertLayer& el : layers) {
        const uint64_t aligned = (el.blob_bytes + 255) / 256 * 256;
        z.slot = std::max(z.slot, aligned);
        one_each += aligned;
    }
    // One text session budgets the full KV beside homes. The image encoder can borrow copies, never fixed homes.
    if (req.vision || z.slots > 1 || req.gpus.cards.size() > 1 ||
        core::policy::staging_possible(free_b, one_each, 2 * z.slot, g.n_expert))
        z.prompt_room = PromptPath::reserve_bytes(g, context);
    z.fill_prompt_room = req.gpus.cards.size() <= 1;
    return z;
}


// The MTP head's tokens: --draft-vocab, else the shipped list (one for another vocabulary is skipped); `none` or no list
// leaves the whole head. The list's leading multiple of 16 tokens (the most used first) get their rows on the card, gathered
// from the head at attach.
std::string read_draft_ids(int V, std::vector<int32_t>& ids, std::string& path, std::string& note) {
    path = draft_vocab_file();
    ids.clear();
    note.clear();
    const bool given = !path.empty();
    if (path == "none") return "";
    if (!given) path = platform::install_root() + "/data/draft-vocab/mistral5-mtp.txt";
    if (const std::string e = spec::read_draft_vocab(path, given, V, V, 16, ids, note); !e.empty()) return "--draft-vocab " + path + ": " + e;
    ids.resize(ids.size() / 16 * 16);
    return "";
}

uint64_t draft_head_bytes(const Geometry& g, size_t ids) {
    const int64_t rows = ids ? (int64_t) ids + kDraftCtxRows : (int64_t) g.n_vocab;
    uint64_t sum = core::cuda_malloc_bytes(basalt::kernels::mx_screen_bytes((int) g.n_embd, rows));
    if (ids)
        sum += core::cuda_malloc_bytes(mx8_bytes(rows, g.n_embd)) + core::cuda_malloc_bytes((uint64_t) rows * 4) +
               core::cuda_malloc_bytes((uint64_t) kDraftCtxRows * 4);
    return sum;
}

bool Mistral5Model::draft_vocab(std::string& err) {
    const int V = (int) pack_.geo.n_vocab;
    std::vector<int32_t> ids;
    std::string path, note;
    if (const std::string e = read_draft_ids(V, ids, path, note); !e.empty()) {
        err = e;
        return false;
    }
    if (ids.empty()) {
        basalt::log::info("basalt mistral5", "draft head: the whole vocabulary%s%s", note.empty() ? "" : " (the list is ",
                          note.empty() ? "" : (note + ")").c_str());
        return true;
    }
    // spare rows after the list's: a request's tokens the list lacks (draft_ctx). Until given a token they repeat the
    // list's last row and token, which ties lose to the row itself.
    dbase_ = (int64_t) ids.size();
    dctx_.init(V, ids.data(), dbase_, kDraftCtxRows, kDraftCtxPromptRows);
    ids.resize((size_t) (dbase_ + kDraftCtxRows), ids.back());
    const int64_t n = (int64_t) ids.size(), K = head_.K;
    auto* w = static_cast<uint8_t*>(device_buf(mx8_bytes(n, K)));
    auto* map = static_cast<int32_t*>(device_buf((uint64_t) n * 4));
    if (!w || !map || cudaMemcpy(map, ids.data(), (size_t) n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    if (!(dctx_ids_ = static_cast<int32_t*>(device_buf((uint64_t) kDraftCtxRows * 4))) ||
        cudaMallocHost((void**) &dctx_host_, (size_t) kDraftCtxRows * 4) != cudaSuccess) {
        err = "out of device memory for the draft head";
        return false;
    }
    dhead_.w = w;
    dhead_.rows = n;
    dhead_.K = K;
    dhead_.paired = false;
    dmap_ = map;
    basalt::log::info("basalt mistral5", "draft head: %lld of %d tokens (%s, %.0f MiB)", (long long) n, V, path.c_str(),
                      (double) mx8_bytes(n, K) / 1048576.0);
    return true;
}


bool Mistral5Model::pack_paired_downs(int card, std::string& err) {
    if (slots_ > 1) return true;   // batch windows can exceed 32 rows; keep paired layout for solo windows
    namespace mx = basalt::prefill::mxfp8;
    // tp2 keeps each rank's full block list; split keeps the global list and each card's range.
    const bool r1 = tp2_ && card == 1;
    std::vector<BlockWeights>& blocks = r1 ? tp_r1_.blocks : blocks_;
    MtpWeights& mtp_w = r1 ? tp_r1_.mtp_w : mtp_w_;
    const int begin = tp2_ ? 0 : block_begin(card);
    const int end = tp2_ ? (int) blocks.size() : block_end(card);
    const bool with_mtp = mtp_ && (tp2_ || card == 0);
    auto fits = [](const Mx8& m) {
        if (!m.w || m.rows != 3072 || (m.K != 2048 && m.K != 4096 && m.K != 6144 && m.K != 12288)) return false;
        return mx::dense_paired_shape_fits(m.K, m.rows, m.w);
    };
    size_t max_b = 0;
    auto check_m = [&](const Mx8& m) {
        if (fits(m)) max_b = std::max(max_b, mx8_bytes(m.rows, m.K));
    };
    for (int i = begin; i < end; ++i) {
        const BlockWeights& b = blocks[(size_t) i];
        if (b.b.kind == Kind::Mlp) check_m(b.down);
        if (b.moe.layer >= 0) check_m(b.moe.sh_down);
    }
    if (with_mtp) check_m(mtp_w.moe.sh_down);
    if (max_b == 0) return true;
    void* scr = nullptr;
    const size_t sb = max_b + 64;
    if (cudaMalloc(&scr, sb) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "out of device memory packing paired MXFP8 down weights";
        return false;
    }
    bool ok = true;
    auto pack_m = [&](Mx8& m) {
        if (!ok || !fits(m)) return;
        bool packed = false;
        if (!kernels::native_mxfp8_pairs(const_cast<uint8_t*>(m.w), (int) m.K, scr, sb, packed)) {
            err = "paired MXFP8 down pack failed";
            ok = false;
            return;
        }
        m.paired = packed;
    };
    for (int i = begin; i < end; ++i) {
        BlockWeights& b = blocks[(size_t) i];
        if (b.b.kind == Kind::Mlp) pack_m(b.down);
        if (b.moe.layer >= 0) pack_m(b.moe.sh_down);
    }
    if (with_mtp) pack_m(mtp_w.moe.sh_down);
    cudaFree(scr);
    return ok;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (tp2_) return attach_tp2(sessions);
    std::string err;
    const bool decode_copies = automatic_copies(req) && !req.reproducible;
    const int ncards = split() ? cards() : 1;
    experts_.resize((size_t) ncards);
    for (int c = 0; c < ncards; ++c) {
        const core::OnDevice on(card_device(c));
        core::ExpertTier* t = tier(c);
        if (!t) return {model::Status::Error, "mistral5: no expert tier on card " + std::to_string(c)};
        if (!t->attach(err) || !(experts_[(size_t) c] = TierExperts::make(*this, c, *t, tier_rows_[(size_t) c], decode_copies, err)))
            return {model::Status::Error, "mistral5: " + err};
        if (!pack_paired_downs(c, err)) return {model::Status::Error, "mistral5: " + err};
        // With homes on the card the base homes cannot be lent; elastic ext_ copy slots beside them shrink on demand
        // during PromptPath::begin(), so KV growth credits ext_ toward this soft prompt reserve target (and drops any
        // remaining soft headroom down to free_floor() before shrinking or refusing). Copies-only, a prompt borrows the
        // copies (PromptPath::begin) and the floor stays the tier's own. The staging counts every expert that
        // has no home on the card: a prompt drops the copies beside the homes first and stages their experts too.
        // most_off_without_ext clamps its layer count to this card's tier, so the global expert count is safe with a split.
        if (t->main_card_homes() == 0) {
            prompt_reserve_card_[(size_t) c] = 0;
        } else if (prompt_reserve_card_[(size_t) c] > 0) {
            const int max_off = t->most_off_without_ext((int) pack_.experts.size());
            prompt_reserve_card_[(size_t) c] += 2ull * (uint64_t) max_off * stage_slot_;
            const std::string prefix = ncards > 1 ? "card " + std::to_string(c) + ": " : "";
            basalt::log::info("basalt mistral5", "%sprompt reserve: %.0f MiB free above the VRAM reserve (%d expert%s a layer staged)",
                              prefix.c_str(), (double) prompt_reserve_card_[(size_t) c] / 1048576.0, max_off,
                              max_off == 1 ? "" : "s");
        }
    }
    if (core::ExpertTier* t0 = tier(0))
        prompt_peer_windows_ = !t0->peers().empty() && !req.reproducible && !req.diag_tier_frozen &&
                               prompt_peer_resident(t0->gpu_slots(), (int64_t) pack_.geo.n_expert * pack_.geo.n_moe,
                                                    t0->peer_homes(), pack_.geo.n_expert);
    {
        const core::OnDevice on(card_device(0));
        if (dmap_) {   // the head's rows are on card 0 now
            kernels::gather_rows(head_.w, (int64_t) mx8_bytes(1, head_.K), dmap_, dhead_.rows,
                                 const_cast<uint8_t*>(dhead_.w), nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's rows did not copy"};
        }
        if (head_screen_) {   // the draft head is on card 0 now
            basalt::kernels::mx_screen_pack(draft_head().w, (int) pack_.geo.n_embd, draft_head().rows, head_screen_, nullptr);
            if (cudaDeviceSynchronize() != cudaSuccess) return {model::Status::Error, "mistral5: the draft head's copy failed"};
        }
    }
    if (!vproxy_.empty() && vproxy_[0]) {
        const bool zeroed = cudaMemset(vhead_scr_, 0, basalt::kernels::mx_vhead_scratch_bytes()) == cudaSuccess;
        basalt::kernels::mx_vproxy_pack(head_.w, (int) pack_.geo.n_embd, head_.rows, vproxy_[0], nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess || !zeroed) return {model::Status::Error, "mistral5: the verify head's copy failed"};
    }
    if (!shared_init(err)) return {model::Status::Error, "mistral5: " + err};
    for (int i = 0; i < slots_; ++i) {
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "mistral5: " + err};
        sessions.push_back(std::move(s));
    }
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    for (auto& pr : prompts_)
        if (!pr->start_routed(err)) return {model::Status::Error, "mistral5: " + err};
    return {};
}


bool Mistral5Model::init_split_vhead(std::string& err) {
    if (!split() || tp2_ || !split_optional_ready_ || split_optional_.cards.empty()) return true;
    const SplitOptionalCardPlan& plan = split_optional_.cards[0];
    if (plan.vhead_proxy == 0 || plan.vhead_scratch == 0) return true;
    const int E = (int) pack_.geo.n_embd;
    const int64_t V = pack_.geo.n_vocab;
    if (!basalt::kernels::mx_vhead_supported(E, (int) V, kRows)) return true;
    const core::OnDevice on(card_device(0));
    if (vproxy_.empty()) vproxy_.assign(1, nullptr);
    if (vproxy_[0] != nullptr || vhead_scr_ != nullptr) return true;   // already packed
    const auto release = [&](void* p) {
        if (!p) return;
        for (auto it = dev_.begin(); it != dev_.end(); ++it) {
            if (it->ptr == p) {
                const core::OnDevice on(it->device);
                cudaFree(p);
                dev_.erase(it);
                return;
            }
        }
    };
    vproxy_[0] = static_cast<uint8_t*>(device_buf(basalt::kernels::mx_vproxy_bytes(E, V)));
    vhead_scr_ = vproxy_[0] ? device_buf(plan.vhead_scratch) : nullptr;
    if (!vproxy_[0] || !vhead_scr_) {
        basalt::log::warn("basalt mistral5", "split verify head skipped (insufficient VRAM)");
        release(vproxy_[0]);
        release(vhead_scr_);
        vproxy_[0] = nullptr;
        vhead_scr_ = nullptr;
        return true;   // degrade: every window runs the exact head
    }
    if (cudaMemset(vhead_scr_, 0, plan.vhead_scratch) != cudaSuccess) {
        err = "the split verify head's copy failed";
        release(vproxy_[0]);
        release(vhead_scr_);
        vproxy_[0] = nullptr;
        vhead_scr_ = nullptr;
        return false;
    }
    basalt::kernels::mx_vproxy_pack(head_.w, E, head_.rows, vproxy_[0], nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "the split verify head's copy failed";
        release(vproxy_[0]);
        release(vhead_scr_);
        vproxy_[0] = nullptr;
        vhead_scr_ = nullptr;
        return false;
    }
    basalt::log::info("basalt mistral5", "split verify head: a 2-bit copy of its %lld rows, %.0f MiB", (long long) V,
                      (double) plan.vhead_proxy / (double) kMiB);
    return true;
}

}  // namespace basalt::models::mistral5
