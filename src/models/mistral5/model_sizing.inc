// src/models/mistral5/model_sizing.inc - placement and sizing helpers extracted from model.cpp.
#pragma once

int verify_window_rows(const model::LoadRequest& req, int drafts) {
    // A single slot drafting kMaxDrafts verifies kSoloRows rows on one card, on a tensor pair and beside a peer alike.
    if (req.sessions <= 1 && drafts == kMaxDrafts &&
        (req.gpus.mode == program::GpuMode::One || req.gpus.mode == program::GpuMode::Tensor ||
         req.gpus.mode == program::GpuMode::Peer))
        return kSoloRows;
    return kRows;
}

uint64_t expert_slot(const std::vector<ExpertLayer>& layers) {
    uint64_t slot = 0;
    for (const ExpertLayer& el : layers) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    return slot;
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
        if (stream_) {
            const core::OnDevice on(device_);
            cudaStreamSynchronize(stream_);
        }
        tp_prompt_.reset();

        if (tp_worker_ && tp_worker_->active()) {
            tp_worker_->run([this] {
                if (tp_r1_.stream) cudaStreamSynchronize(tp_r1_.stream);
                tp_r1_.batch.reset();
                for (cudaEvent_t e : {tp_r1_.fork_ev, tp_r1_.join_ev})
                    if (e) cudaEventDestroy(e);
                if (tp_r1_.side) cudaStreamDestroy(tp_r1_.side);
                if (tp_r1_.stream) cudaStreamDestroy(tp_r1_.stream);
            });
        }
        batch_.reset();
        for (cudaEvent_t e : {fork_ev_, join_ev_})
            if (e) cudaEventDestroy(e);
        if (side_) cudaStreamDestroy(side_);
        if (stream_) cudaStreamDestroy(stream_);
        tp_experts_.reset();
        for (basalt::kernels::TpSync* p : {tp_dec_, tp_lat_, tp_mtp_, tp_pf_}) basalt::kernels::tp_sync_free(p);
        for (const DevBuf& d : dev_) {
            if (tp_worker_ && tp_worker_->active() && d.device == dev1_) {
                tp_worker_->run([&d] { cudaFree(d.ptr); });
            } else {
                const core::OnDevice on(d.device);
                cudaFree(d.ptr);
            }
        }
        dev_.clear();
        if (tp_worker_ && tp_worker_->active()) tp_worker_->stop();
        if (dctx_row_host_) cudaFreeHost(dctx_row_host_);
        if (dctx_host_) cudaFreeHost(dctx_host_);
        if (embd_host_) cudaFreeHost(embd_host_);
        if (fd_ >= 0) platform::close_fd(fd_);
        return;
    }
    if (stream_) {
        const core::OnDevice on(card_device(0));
        cudaStreamSynchronize(stream_);
    }
    split_shared_.reset();
    for (int c = (int) prompts_.size() - 1; c >= 0; --c) {
        const core::OnDevice on(card_device(c));
        prompts_[(size_t) c].reset();
    }
    prompts_.clear();
    {
        const core::OnDevice on(card_device(0));
        batch_.reset();
        for (cudaEvent_t e : {fork_ev_, join_ev_})
            if (e) cudaEventDestroy(e);
        if (side_) cudaStreamDestroy(side_);
        if (stream_) cudaStreamDestroy(stream_);
    }
    for (int c = (int) std::max(experts_.size(), tiers_.size()) - 1; c >= 0; --c) {
        const core::OnDevice on(card_device(c));
        if (c < (int) experts_.size()) experts_[(size_t) c].reset();   // its thread first, then the tier it reads
        if (c < (int) tiers_.size()) tiers_[(size_t) c].reset();
        if (c < (int) tier_rows_.size() && tier_rows_[(size_t) c]) {
            cudaFreeHost(tier_rows_[(size_t) c]);
            tier_rows_[(size_t) c] = nullptr;
        }
    }
    if (dctx_host_) cudaFreeHost(dctx_host_);
    for (const DevBuf& d : dev_) {
        const core::OnDevice on(d.device);
        cudaFree(d.ptr);
    }
    if (embd_host_) cudaFreeHost(embd_host_);
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tp2_ ? nullptr : (split() ? nullptr : tier(0)); }
