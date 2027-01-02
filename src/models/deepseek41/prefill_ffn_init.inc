// src/models/deepseek41/prefill_ffn_init.inc - PrefillFfnImpl::init() and detach() extracted from prefill_ffn.cpp.
#pragma once

bool PrefillFfnImpl::init(std::string& err, bool peer_windows) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    namespace iq = basalt::prefill::iq;
    all_stq_ = !m_.pack().experts.empty();
    const bool pair1_geom = (g_.n_embd % 128 == 0) && (g_.n_ff_exp % 128 == 0);
    const bool exp_adapters = m_.adapters() && m_.adapters()->experts();
    for (size_t il = 0; il < m_.pack().experts.size(); ++il) {
        const ExpertLayer& e = m_.pack().experts[il];
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            if (exp_adapters) need_exl3_dq_ = true;
            auto check_ex = [&](int gt, int dt) {
                if (pair1_geom && kernels::cpu::stq_pair_supported(gt) && kernels::cpu::stq_pair_supported(dt))
                    has_pair1_ = true;
                else
                    need_exl3_dq_ = true;
            };
            if (e.has_per_expert()) {
                for (int i = 0; i < g_.n_expert; ++i) check_ex(e.gu_type_of(i), e.d_type_of(i));
            } else {
                check_ex(e.gu_type, e.d_type);
            }
            continue;
        }
        all_stq_ = false;
        if (prefillp::iq_prefill_allowed(m_.cards(), false, e.has_per_expert()) &&
            iq::supported(e.gu_type, e.d_type, g_.n_embd, g_.n_ff_exp, g_.n_expert))
            has_iq_ = true;
        if (!validate_mmq_expert_layer(e, (int) il, g_.n_ff_exp, g_.n_embd, mmq::fits, err)) return false;
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_->expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    if (prefillp::stq_file_reader_allowed(m_.cards(), tier_->peer() != nullptr, all_stq_) && host.ring) {
        const auto stride = prefillp::file_stride(slot_, platform::DirectFile::alignment());
        if (stride * prefillp::kFileBanks * prefillp::kFileBatch <= slot_ * host.ring_pieces) file_stride_ = stride;
    }
    const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
    max_rows_ = prefillp::stage_rows(K, cap_, g_.n_expert);
    const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
    const int64_t nf = (int64_t) ff * std::max(g_.n_shared, 1);
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For legacy EXL3 (non-PAIR1) packs xq1_/xq2_ also double as the FP16 activation buffers for kStqChunkRows rows.
    const size_t xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                              need_exl3_dq_ ? (size_t) kStqChunkRows * n * 2 : 0);
    const size_t xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                              need_exl3_dq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
    const size_t xq_tok_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) cap_, g_.n_embd),
                                                 has_iq_ ? iq::act_bytes((int64_t) cap_, g_.n_embd) : 0);
    bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, xq_tok_bytes) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    const size_t gu_bytes = R * 2 * ff * 4;
    gu_bytes_ = gu_bytes;
    ok = ok && dev(gu_, gu_bytes);
    if (!all_stq_ && m_.adapters() && m_.adapters()->experts()) ok = ok && dev(h_ad_, R * ff * 4);
    const auto dims = m_.prompt_dims();
    peer_windows_ = peer_windows;
    if (peer_windows_ && E * n * sizeof(float) < dims.attn_scratch) {
        err = "deepseek41: expert workspace too small for attention";
        return false;
    }
    ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
    if (has_iq_) {
        const size_t bl_bytes = (size_t) g_.n_expert * sizeof(const void*);
        ok = ok && dev(iq_scr_, iq::group_bytes((int64_t) E, g_.n_expert)) && dev(iq_src_, E * 4) &&
             dev(iq_blobs_d_, bl_bytes) && pin(iq_blobs_h_[0], bl_bytes) && pin(iq_blobs_h_[1], bl_bytes);
    }
    if (has_stq_) {
        ok = ok && dev(tok_all_, E * 4);
        if (has_pair1_) {
            // Reuse `gu_` (zero extra VRAM) on larger chunks; fall back to compact dedicated scratch on short chunks.
            static constexpr std::pair<int64_t, int> kPair1Cands[] = {{2048, 32}, {1024, 16}, {512, 8}};
            for (const auto& [cr, mg] : kPair1Cands) {
                if (basalt::prefill::stq::scratch_bytes(cr, mg, g_.n_embd, g_.n_ff_exp) <= gu_bytes) {
                    stq_scr_ = gu_;
                    stq_cap_rows_ = cr;
                    stq_max_group_ = mg;
                    break;
                }
            }
            if (!stq_scr_) {
                stq_cap_rows_ = 512;
                stq_max_group_ = 8;
                ok = ok && dev(stq_scr_, basalt::prefill::stq::scratch_bytes(stq_cap_rows_, stq_max_group_,
                                                                             g_.n_embd, g_.n_ff_exp));
            }
        }
        if (need_exl3_dq_) {
            stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
            // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
            int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
                else hi = mid - 1;
            }
            stq_v8_max_rows_ = lo;
            ok = ok &&
                 dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
                 dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
                 pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
                 dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
                 pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
            for (int i = 0; i < 2; ++i) {
                ok = ok && dev(dq_gu_[i], 2 * ff * n * sizeof(uint16_t)) &&
                     dev(dq_dn_[i], n * ff * sizeof(uint16_t)) &&
                     cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
            }
            ok = ok && cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
        }
    }
    // Dense EXL3 shared experts (a dense-mul1 hybrid pack): the three shexp tensors are dense EXL3 on every layer or
    // on none; a mixed set is refused here, naming the tensors and types.
    int shared_form = -1;   // 0: MMQ, 1: dense EXL3
    for (int il = 0; il < g_.n_layers; ++il) {
        const DevTensor *gt = m_.tensor(il, "ffn_gate_shexp.weight"), *up = m_.tensor(il, "ffn_up_shexp.weight"),
                        *dn = m_.tensor(il, "ffn_down_shexp.weight");
        if (!gt || !up || !dn) continue;   // shared() reports missing tensors
        const int k2gt = kernels::dense_exl3_k2(gt->type), k2up = kernels::dense_exl3_k2(up->type),
                  k2dn = kernels::dense_exl3_k2(dn->type);
        if ((k2gt || k2up || k2dn) && !(k2gt && k2up && k2dn)) {
            err = "deepseek41: layer " + std::to_string(il) +
                  " mixes dense EXL3 shared experts (ffn_gate_shexp.weight ggml type " + std::to_string(gt->type) +
                  ", ffn_up_shexp.weight " + std::to_string(up->type) + ", ffn_down_shexp.weight " +
                  std::to_string(dn->type) + "): the pack must use dense EXL3 for all three or none";
            return false;
        }
        const int form = k2gt ? 1 : 0;
        if (shared_form < 0) shared_form = form;
        else if (shared_form != form) {
            err = "deepseek41: layer " + std::to_string(il) + " uses " + (form ? "dense EXL3" : "non-dense") +
                  " shared experts while other layers use " + (shared_form ? "dense EXL3" : "non-dense") +
                  " (ffn_gate_shexp.weight ggml type " + std::to_string(gt->type) + ")";
            return false;
        }
    }
    if (shared_form == 1) {
        const size_t cols = std::max(n, (size_t) nf);
        q8w_bytes_ = std::max(kernels::dense_q8_scratch_bytes(nf, (int64_t) n),
                              kernels::dense_q8_scratch_bytes((int64_t) n, nf));
        ok = ok && dev(q8w_, q8w_bytes_) && dev(q8_act_, prefill::q8::act_bytes(kSharedRows, (int64_t) cols)) &&
             dev(h_, (size_t) kSharedRows * (size_t) nf * sizeof(float));
    }
    ok = ok && pin(h_ids_, E * 4);
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    const size_t stage_cap = all_stq_ ? 1 : (size_t) kStageExperts;
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && dev(b.blobs, slot_ * stage_cap + (has_iq_ ? 16 : 0)) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&x_f16_ev_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&cpu_hrows_done_ev_, cudaEventDisableTiming) == cudaSuccess &&
         cudaEventCreateWithFlags(&ring_free_, cudaEventDisableTiming) == cudaSuccess;
    file_ready_ = std::vector<core::FileReads::ReadState>((size_t) g_.n_expert);
    if (!ok) {
        err = "out of memory for the prefill expert buffers";
        return false;
    }
    mmq::iota(ident_, (int64_t) E, nullptr);
    cudaDeviceSynchronize();
    // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
    // for the expert copies queued on the card
    std::vector<std::pair<int, int64_t>> routed, all;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
        add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
        add(routed, e.d_type, g_.n_embd);
        if (!iq_layer(e) || (m_.adapters() && m_.adapters()->experts())) {
            add(all, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(all, e.d_type, g_.n_embd);
        }
    }
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            // dense EXL3 tensors are decoded from the blob at prompt time (dense_exl3_prompt.hpp), not preloaded as MMQ
            if (const DevTensor* t = m_.tensor(il, name);
                t && kernels::dense_exl3_k2(t->type) == 0 && mmq::fits(t->type, rows)) add(all, t->type, rows);
    for (const auto& [t, rows] : all) mmq::load(t, rows);
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows);
        }
    // --gpu-mode peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the main
    // card. In --gpu-mode split the tier has no peer card, so this stays empty and the single-card path is
    // untouched; a card whose buffers do not fit falls back to the main card staging its experts.
    if (has_stq_ && tier_ && tier_->peer()) {
        uint64_t max_blob = 0;
        for (const ExpertLayer& e : m_.pack().experts) {
            if (!layer_is_exl3(e)) continue;
            for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
        }
        stq_peers_.resize(tier_->peers().size());
        for (size_t c = 0; c < tier_->peers().size(); ++c) {
            StqPeerPrefill::Dims dims;
            dims.main_device = device_;
            dims.peer_device = tier_->peers()[c]->device();
            dims.n_embd = g_.n_embd;
            dims.n_ff = g_.n_ff_exp;
            dims.max_tokens = cap_;
            dims.max_rows = (int64_t) cap_ * g_.n_used;
            dims.max_blob_bytes = max_blob;
            dims.peer_reserve_bytes = tier_->peer_reserve_bytes(c);
            dims.enable_reduce = (tier_->peer_homes() == 0);
            dims.allow_fp16_x = (x_f16_ != nullptr);
            auto sp = std::make_unique<StqPeerPrefill>();
            std::string pe;
            if (!sp->open(dims, pe)) {
                basalt::log::warn("basalt deepseek41",
                                  "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                  dims.peer_device, pe.c_str());
                continue;
            }
            if (sp->fp16_x_only()) {
                basalt::log::info("basalt deepseek41",
                                  "peer STQ prefill on card %d opened in FP16-activation mode (tight peer VRAM)",
                                  dims.peer_device);
            }
            stq_peers_[c] = std::move(sp);
        }
    }
    return true;
}

void PrefillFfnImpl::detach() {
    core::OnDevice here(device_);
    stop_prefetch();
    blob_reads_.finish();
    if (stq_reads_.busy()) {
        std::string ignored;
        stq_reads_.wait(ignored);
    }
    primed_.clear();
    forget_rows();   // the next prompt bound to this workspace may be another slot's
    nx_layer_ = -1;  // a read that ended between two layers left copies ahead and their times behind
    for (AheadTimes& t : nx_times_) t.layer = -1;
    if (copy_) cudaStreamSynchronize(copy_);
    for (auto ev : file_free_)
        if (ev) cudaEventSynchronize(ev);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (const auto& o : pf_out_) pf_events_.push_back(o.first);
    pf_out_.clear();
    pf_ready_ = 0;
    pf_released_ = 0;
    pf_failed_ = false;
    pf_stop_ = false;
    issued_ = 0;
    consumed_ = 0;
    ahead_blob_issued_ = 0;
    std::fill(std::begin(ahead_slot_owner_), std::end(ahead_slot_owner_), int64_t{-1});
    ops_ = nullptr;
    tier_ = nullptr;
    tier_tried_ = false;
    split_share_ = nullptr;
    split_rates_ = {};
    split_stq_ = nullptr;
    split_stq_rates_ = {};
    ahead_ = false;
    ahead_primed_ = false;
    ids_staged_layer_ = -1;
    ids_staged_tokens_ = 0;
    ids_x_f16_ready_ = false;
    early_layer_ = -1;
    for (auto& s : early_.slots) s = {};
}

