// src/models/mistral5/model_sizing.inc - placement and sizing helpers extracted from model.cpp.
#pragma once

namespace {

// What the start takes after the plan beside the KV pool and the shared scratch (the experts' hand-off, the kernel modules
// a first window loads): the pool's first pages map after it, above the VRAM reserve.
constexpr uint64_t kModuleRoom = 256ull << 20;
// The tier's admission constants and kLayerSlotWeights live in pack.hpp so ExpertTier and TpExpertStore share them.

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

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // Keep the segmented batch at kRows. Its only active decoder may use the independent solo work area.
    if (req.sessions == 2 && drafts == kMaxDrafts && req.gpus.mode == program::GpuMode::Peer &&
        req.gpus.cards.size() == 2 && req.peer_reserve_mib >= 1280 && req.adapters.empty() &&
        !req.reproducible && !req.kv_host_vmm && !req.diag_tier_frozen)
        return kSoloRows;
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

Sizing size_start(const Geometry& g, KvFmt kv, bool mtp, int drafts, int64_t context, const model::LoadRequest& req,
                  const std::vector<ExpertLayer>& layers, uint64_t free_b) {
    Sizing z;
    z.slots = std::max(1, req.sessions);
    z.batch_rows = z.slots > 1 ? std::max(kRows, model::batch_window_rows(z.slots, drafts + 1, kBatchCap)) : 0;
    z.verify_rows = verify_window_rows(req, drafts);
    const bool kv_host_vmm = req.kv_host_vmm && core::vmm::host_granularity() > 0;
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
    // Each slot keeps its own default context.
    const bool peer_auto = req.gpus.mode == program::GpuMode::Peer && automatic_placement(req);
    const int64_t kept = kDefaultContext * z.slots;
    if (context > kept && ((z.slots == 1 && automatic_copies(req)) || (peer_auto && vmm_lazy_ok(req))))
        z.lendable = vram_row * (uint64_t) (context - kept);
    const uint64_t state = slot_bytes(g, mtp, z.verify_rows);
    const uint64_t state_slack = kv_host_vmm ? (uint64_t) z.slots * (4ull << 20) : 0;
    const uint64_t all_states = (uint64_t) z.slots * state + state_slack;
    z.pool = z.cells + all_states;
    const uint64_t tail_cache = kv_host_vmm
                                    ? (uint64_t) z.slots * ((uint64_t) g.sdsa_layers() * kv_tail_layer_bytes(kv) +
                                                            (mtp ? kv_tail_layer_bytes(KvFmt::Bf16) : 0))
                                    : 0;
    const uint64_t need_states = kv_host_vmm ? all_states : core::policy::slot_state_room(state, z.slots, req.diag_tier_frozen);
    z.need = z.cells + need_states + tail_cache + batch_bytes(g, z.batch_rows, z.verify_rows, context) + kModuleRoom;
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

core::ExpertTier::Reserve tier_reserve(const Sizing& sizing) {
    core::ExpertTier::Reserve res;
    res.copies = sizing.need - sizing.lendable;
    // Prompt buffers for at least an 8K-row chunk and staging for a layer's two-ahead copies of off-card experts.
    res.homes = sizing.need + sizing.prompt_room;
    res.per_off = sizing.prompt_room ? 2 * sizing.slot : 0;
    // Elastic ext_ copy slots live inside the idle prompt workspace during decode and are shrunk on demand by
    // PromptPath::begin(), so beside_homes reserves only the session/KV/scratch room (not the 8K prompt chunk). Beside a
    // second card a prompt closes all of them, and loads them again before its first token: the prompt room stays free there.
    const uint64_t room = sizing.fill_prompt_room ? res.copies : res.homes;
    res.beside_homes = room > kModuleRoom ? room - kModuleRoom : 0;
    res.modules = kModuleRoom;
    return res;
}

uint64_t vhead_bytes(const Geometry& g, const std::vector<ExpertLayer>& experts, const Sizing& sizing,
                     int expert_cache, uint64_t free, uint64_t reserve) {
    if (experts.empty() || !basalt::kernels::mx_vhead_supported(g.n_embd, g.n_vocab, 1)) return 0;
    const uint64_t slot = sizing.slot, layers = experts.size();
    const uint64_t bytes = basalt::kernels::mx_vproxy_bytes(g.n_embd, g.n_vocab) + basalt::kernels::mx_vhead_scratch_bytes();
    uint64_t room = sizing.need + (uint64_t) g.n_used * layers * slot;   // the fewest slots the tier opens with
    if (expert_cache > 0) {   // a given count, with what the tier keeps free beside homes (the larger of its reserves)
        const uint64_t n = std::min<uint64_t>((uint64_t) expert_cache / layers, (uint64_t) g.n_expert);
        const core::ExpertTier::Reserve res = tier_reserve(sizing);
        room = std::max(room, res.homes + ((uint64_t) g.n_expert - n) * res.per_off + n * layers * slot);
    }
    return free >= room + reserve + bytes ? bytes : 0;
}

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    if (tp2_) {   // the second card's work on its own thread, then the first card's, then the pair's sync objects
        tp_abort_all();
        if (stream_[0]) cudaStreamSynchronize(stream_[0]);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (stream_[1]) cudaStreamSynchronize(stream_[1]);
                batch_[1].reset();
                for (cudaEvent_t e : {fork_ev_[1], join_ev_[1]})
                    if (e) cudaEventDestroy(e);
                if (side_[1]) cudaStreamDestroy(side_[1]);
                if (stream_[1]) cudaStreamDestroy(stream_[1]);
            });
        }
        batch_[0].reset();
        tp_prompt_.reset();
        for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
            if (e) cudaEventDestroy(e);
        if (side_[0]) cudaStreamDestroy(side_[0]);
        if (stream_[0]) cudaStreamDestroy(stream_[0]);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_pf_, tp_mtp_, tp_lat_, tp_dec_}) basalt::kernels::tp_sync_free(p);
        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                for (void* p : dev_[1]) cudaFree(p);
                dev_[1].clear();
            });
            tp_worker_->stop();
        }
        for (void* p : dev_[0]) cudaFree(p);
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_[0]) cudaStreamSynchronize(stream_[0]);
    batch_[0].reset();
    prompt_.reset();
    for (cudaEvent_t e : {fork_ev_[0], join_ev_[0]})
        if (e) cudaEventDestroy(e);
    if (side_[0]) cudaStreamDestroy(side_[0]);
    if (stream_[0]) cudaStreamDestroy(stream_[0]);
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) cudaFreeHost(tier_rows_);
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (void* p : dev_[0]) cudaFree(p);
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : tier_.get(); }

