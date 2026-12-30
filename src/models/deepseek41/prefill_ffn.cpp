// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_ffn_lab.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <algorithm>
#include <iterator>

namespace basalt::models::deepseek41 {


PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
    for (auto& p : stq_peers_)
        if (p) p->close();
    (void) stop_prefetch();
    next_reads_.reset();
    if (copy_) cudaStreamSynchronize(copy_);
    if (back_) cudaStreamSynchronize(back_);
    if (votes_dev_) cudaFree(votes_dev_);   // behind the last sync of the layers' stream
    if (votes_) cudaFreeHost(votes_);
    for (auto ev : file_free_) if (ev) cudaEventDestroy(ev);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
    }
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) cublasDestroy(blas_);
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    for (const auto& o : pf_out_) cudaEventDestroy(o.first);
    for (Stage& b : stage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (Stage& b : dstage_) {
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    for (int i = 0; i < 2; ++i)
        if (h_done_[i]) cudaEventDestroy(h_done_[i]);
    if (cpu_hrows_done_ev_) cudaEventDestroy(cpu_hrows_done_ev_);
    if (ring_free_) cudaEventDestroy(ring_free_);
    if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
    if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
    if (x_f16_ev_) cudaEventDestroy(x_f16_ev_);
    if (ids_st_) cudaStreamDestroy(ids_st_);
    if (copy_) cudaStreamDestroy(copy_);
    if (back_) cudaStreamDestroy(back_);
    for (cudaEvent_t e : {out_ev_, in_ev_, sum_done_, stage_[0].back, stage_[1].back})
        if (e) cudaEventDestroy(e);
    for (void* p : dev_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

bool PrefillFfnImpl::iq_layer(const ExpertLayer& el) const {
    return has_iq_ && prefillp::iq_prefill_allowed(m_.cards(), layer_is_exl3(el), el.has_per_expert()) &&
           basalt::prefill::iq::supported(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp, g_.n_expert);
}

int PrefillFfnImpl::iq_vram_slice_tokens(int T) const {
    if (T <= 0) return 0;
    const size_t per_tok = basalt::prefill::iq::act_bytes(g_.n_used, g_.n_ff_exp);
    if (per_tok == 0 || gu_bytes_ < per_tok) return 0;
    const int64_t max_slice = (int64_t) (gu_bytes_ / per_tok);
    if (T <= max_slice) return T;
    const int64_t n_slices = (T + max_slice - 1) / max_slice;
    return (int) ((T + n_slices - 1) / n_slices);
}

bool PrefillFfnImpl::all_vram_iq(int il, int T) const {
    if (!tier_ || has_share() || il < tier_lo_) return false;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    if (!iq_layer(el) || iq_vram_slice_tokens(T) <= 0) return false;
    const int tl = il - tier_lo_;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!tier_->locate(tl, e).dev) return false;
    return true;
}

bool PrefillFfnImpl::chunk_all_vram_iq(int T) const {
    if (!has_iq_ || !tier_ || has_share() || run_layers_ <= 0) return false;
    for (int l = 0; l < run_layers_; ++l)
        if (!all_vram_iq(tier_lo_ + l, T)) return false;
    return true;
}

basalt::prefill::iq::Geom PrefillFfnImpl::iq_geom(int il, const ExpertLayer& el,
                                                  const kernels::NativeExpertLayout& L) const {
    basalt::prefill::iq::Geom g;
    g.gu_type = el.gu_type;
    g.d_type = el.d_type;
    g.n_embd = g_.n_embd;
    g.n_ff = g_.n_ff_exp;
    g.gu_row = L.gu_row;
    g.d_row = L.d_row;
    g.up_off = L.up_off;
    g.down_off = L.down_off;
    g.clamp = g_.clamp_exp[(size_t) il];
    return g;
}

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!ctx_.reserve()) {
        err = "out of device memory for the prompt's products";
        return false;
    }
    namespace iq = basalt::prefill::iq;
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
        if (prefillp::iq_prefill_allowed(m_.cards(), false, e.has_per_expert()) &&
            iq::supported(e.gu_type, e.d_type, g_.n_embd, g_.n_ff_exp, g_.n_expert))
            has_iq_ = true;
        if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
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
    const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
    // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
    // For STQ/EXL3 packs xq1_/xq2_ also double as the FP16 activation buffers for kStqChunkRows rows.
    const size_t xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                              has_stq_ ? (size_t) kStqChunkRows * n * 2 : 0);
    const size_t xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                              has_stq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
    const int64_t tiles_most = prefill::iq1s::most_tiles((int64_t) R, kStageExperts);
    tiles_on_ = lab_tiles() >= 2 && tiles_.reserve();
    const size_t xq_tok_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) cap_, g_.n_embd),
                                                 has_iq_ ? iq::act_bytes((int64_t) cap_, g_.n_embd) : 0);
    bool ok = dev(xq1_, tiles_on_ ? std::max(xq1_bytes, prefill::iq1s::tile_bytes(tiles_most, g_.n_embd)) : xq1_bytes) &&
              dev(xq2_, tiles_on_ ? std::max(xq2_bytes, prefill::iq1s::tile_bytes(tiles_most, g_.n_ff_exp)) : xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, xq_tok_bytes) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    const size_t gu_bytes = R * 2 * ff * 4;
    gu_bytes_ = gu_bytes;
    ok = ok && dev(gu_, gu_bytes);
    ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
    if (has_iq_) {
        const size_t bl_bytes = (size_t) g_.n_expert * sizeof(const void*);
        ok = ok && dev(iq_scr_, iq::group_bytes((int64_t) E, g_.n_expert)) && dev(iq_src_, E * 4) &&
             dev(iq_blobs_d_, bl_bytes) && pin(iq_blobs_h_[0], bl_bytes) && pin(iq_blobs_h_[1], bl_bytes);
    }
    if (has_stq_) {
        stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
        // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
        int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
        while (lo < hi) {
            const int64_t mid = (lo + hi + 1) / 2;
            if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
            else hi = mid - 1;
        }
        stq_v8_max_rows_ = lo;
        ok = ok && dev(tok_all_, E * 4) &&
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
    ok = ok && pin(h_ids_, E * 4) && (prompt_skip() <= 0.0 || pin(h_w_, E * 4));
    for (int i = 0; i < 2; ++i) {
        ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
             cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
    }
    stage_n_ = prefillp::stage_experts(cap_);
    const size_t stage_cap = all_stq_ ? 1 : (size_t) stage_n_;
    for (int i = 0; i < 2; ++i) {
        Stage& b = stage_[i];
        b.host = host.stage[i];
        ok = ok && dev(b.blobs, slot_ * stage_cap + (has_iq_ ? 16 : 0)) && dev(b.tok, R * 4) &&
             dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
             pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        if (tiles_on_) ok = ok && dev(b.plan, prefill::iq1s::plan_bytes((int64_t) R, kStageExperts)) && pin(b.h_plan, prefill::iq1s::plan_bytes((int64_t) R, kStageExperts));
    }
    ok = ok && cudaStreamCreateWithFlags(&back_, cudaStreamNonBlocking) == cudaSuccess;
    for (cudaEvent_t* e : {&out_ev_, &in_ev_, &sum_done_, &stage_[0].back, &stage_[1].back}) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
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
        if (!iq_layer(e)) {
            add(all, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(all, e.d_type, g_.n_embd);
        }
    }
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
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
    if (copy_) cudaStreamSynchronize(copy_);
    lab_detach();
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

bool PrefillFfnImpl::rebind(LayerOps& ops, std::string& err) {
    detach();
    ops_ = &ops;
    tier_tried_ = true;
    tier_ = ops_->expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        ops_ = nullptr;
        tier_tried_ = false;
        return false;
    }
    return true;
}

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens) {
    core::OnDevice here(device_);
    blob_reads_.finish();
    if (ids_staged_layer_ >= 0) {
        cudaEventSynchronize(ids_ev_out_);
        ids_staged_layer_ = -1;
    }
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
    early_layer_ = -1;
    if (!has_stq_) recent_.resize(tokens.size());
}

bool PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x, std::string& err, const float* w) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    ids_x_f16_ready_ = false;
    if (il == tier_lo_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        ahead_primed_ = true;
        if (!has_stq_ && tier_ && reads_ahead(T) && !chunk_all_vram_iq(T)) {
            ahead_ = start_ahead();
            if (ahead_) {
                const int lim =
                    (has_share() && (int64_t) T * (int64_t) g_.n_embd * 4 >= (128ll << 20)) ? 0 : -1;
                while (can_issue_next(lim))
                    if (!issue_next(err)) return false;
            }
        }
    }
    if (!ahead_ && all_vram_iq(il, T)) return true;
    const size_t bytes = (size_t) T * (size_t) g_.n_used * sizeof(*ids);
    if (!stage_ok(cudaEventRecord(ids_ev_in_, st), err) ||
        !stage_ok(cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0), err) ||
        !stage_ok(cudaMemcpyAsync(h_ids_, ids, bytes, cudaMemcpyDeviceToHost, ids_st_), err)) return false;
    w_staged_ = w != nullptr && h_w_ != nullptr;
    if (w_staged_ && !stage_ok(cudaMemcpyAsync(h_w_, w, bytes, cudaMemcpyDeviceToHost, ids_st_), err)) return false;   // (a float each, as wide as an id)
    if (!stage_ok(cudaEventRecord(ids_ev_out_, ids_st_), err)) return false;
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    if (x && has_stq_ && x_f16_ && T >= 64 && layer_is_exl3(m_.pack().experts[(size_t) il]) &&
        stq_peer_for(il - tier_lo_) != nullptr) {
        cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) g_.n_embd, st);
        if (!stage_ok(cudaEventRecord(x_f16_ev_, st), err)) return false;
        ids_x_f16_ready_ = true;
    }
    return true;
}

// Give the next layer's first groups a head start while attention runs. Only pinned RAM can supply an early copy.
bool PrefillFfnImpl::stage_next(int il, std::string& err) {
    const int next = il + 1 - tier_lo_;
    if (!tier_ || (size_t) next >= recent_.size()) return true;
    if (all_vram_iq(il + 1, layer_tokens_[(size_t) next])) return true;
    const ExpertLayer& layer = m_.pack().experts[(size_t) (il + 1)];
    const int count = prefillp::EarlyExperts::limit(layer_tokens_[(size_t) next], layer.has_per_expert());
    if (!count || !direct_weights(layer, g_) || stage_n_ < kStageExperts) return true;
    // The current layer has consumed both groups, including any slots exchanged between the two buffers.
    if (!stage_ok(cudaStreamWaitEvent(copy_, h_done_[il & 1], 0), err)) return false;
    const size_t stride = staged_stride(layer);
    for (int i = 0; i < prefillp::EarlyExperts::kSlots; ++i) {
        Stage& b = stage_[(launch_ + i / kStageExperts) & 1];
        early_.slots[i] = {-1, nullptr, b.blobs + stride * (size_t) (i % kStageExperts)};
    }
    int n = 0;
    auto issue = [&](int e) {
        const auto* src = tier_->locate(next, e).pinned;
        if (!src) return true;
        auto& slot = early_.slots[n++];
        slot.expert = e;
        slot.src = src;
        return stage_ok(cudaMemcpyAsync(slot.dst, src, layer.blob_bytes, cudaMemcpyHostToDevice, copy_), err);
    };
    const auto& recent = recent_[(size_t) next];
    for (int e : recent) {
        if (n == count) break;
        if (!issue(e)) return false;
    }
    for (int e = 0; e < g_.n_expert && n < count; ++e)
        if (!std::binary_search(recent.begin(), recent.end(), e) && !issue(e)) return false;
    if (n) early_layer_ = il + 1;
    return true;
}

bool PrefillFfnImpl::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
            std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    namespace iq = basalt::prefill::iq;
    struct Leave {   // reads made ahead for this layer do not outlive it, however it ends
        prefillp::PromptFileReads<core::FileReads>& reads;
        ~Leave() { reads.finish(); }
    } const leave{blob_reads_};
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_ && ops_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_->expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    if (!layer_is_exl3(el) && il == tier_lo_ && !ahead_primed_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        if (!has_stq_ && tier_ && reads_ahead(T) && !chunk_all_vram_iq(T))
            ahead_ = start_ahead();
    }
    if (!layer_is_exl3(el) && !ahead_ && all_vram_iq(il, T)) {
        ahead_primed_ = false;
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
        ids_staged_layer_ = -1;
        early_layer_ = -1;
        const int tl = il - tier_lo_;
        const int buf = il & 1;
        if (!stage_ok(cudaEventSynchronize(h_done_[buf]), err)) return false;
        for (int e = 0; e < g_.n_expert; ++e) iq_blobs_h_[buf][(size_t) e] = tier_->locate(tl, e).dev;
        if (!stage_ok(cudaMemcpyAsync(iq_blobs_d_, iq_blobs_h_[buf], (size_t) g_.n_expert * sizeof(const void*),
                                      cudaMemcpyHostToDevice, st), err))
            return false;
        const iq::Geom geom = iq_geom(il, el, L);
        const int step = iq_vram_slice_tokens(T);
        for (int t0 = 0; t0 < T; t0 += step) {
            const int nt = std::min(step, T - t0);
            const size_t n_embd = (size_t) g_.n_embd;
            iq::quantize_act(x + (size_t) t0 * n_embd, nt, g_.n_embd, xq_tok_, st);
            iq::group(ids + (size_t) t0 * K, (int64_t) nt * K, K, g_.n_expert, iq_blobs_d_, iq_scr_, map_, iq_src_,
                      nullptr, st);
            iq::run(geom, g_.n_expert, (int64_t) nt * K, iq_blobs_d_, iq_scr_, xq_tok_, iq_src_, gu_, rows_, nullptr,
                    st);
            weighted_sum_tokens(rows_, map_, w + (size_t) t0 * K, nt, K, g_.n_embd, out + (size_t) t0 * n_embd, st);
        }
        if (!stage_ok(cudaEventRecord(h_done_[buf], st), err)) return false;
        return stage_next(il, err);
    }
    auto& pc = lab::PromptClock::get();
    auto lap = lab::PromptClock::C::now();
    // All remaining paths consume the same host IDs and reuse a map from two layers ago.
    const bool staged = ids_staged_layer_ == il && ids_staged_tokens_ == T;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    if (!staged) {
        if (!stage_ok(cudaStreamSynchronize(st), err)) return false;
        if (!stage_ok(core::device_copy(h_ids_, ids, (size_t) T * K * sizeof(*ids), cudaMemcpyDeviceToHost), err))
            return false;
    }
    pc.lap(pc.ids, lap);
    ++pc.layers;
    if (!lab_trace(il, T, w, st, err)) return false;
    // lab: LAB_PTRACE_X names a file; for the layers in LAB_PTRACE_L (3,12,22,32,38) {layer, tokens, n_embd, 2} int32, the ids int32, their weights fp32, a scale fp32 for every row and the rows the experts read, int8
    static std::FILE* const labx = [] { const char* v = std::getenv("LAB_PTRACE_X"); return v != nullptr ? std::fopen(v, "wb") : nullptr; }();
    if (labx != nullptr) {
        static const std::string layers = [] { const char* v = std::getenv("LAB_PTRACE_L"); return "," + std::string(v != nullptr ? v : "3,12,22,32,38") + ","; }();
        if (layers.find("," + std::to_string(il) + ",") != std::string::npos) {
            static std::mutex mu;
            std::vector<float> hw((size_t) T * K), hx((size_t) T * g_.n_embd);
            if (!stage_ok(cudaStreamSynchronize(st), err) || !stage_ok(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost), err) ||
                !stage_ok(cudaMemcpy(hx.data(), x, hx.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
            std::lock_guard<std::mutex> lk(mu);
            const int32_t head[4] = {il, T, g_.n_embd, 3};
            std::fwrite(head, sizeof head, 1, labx);
            std::fwrite(h_ids_, 4, (size_t) T * K, labx);
            std::fwrite(hw.data(), 4, hw.size(), labx);
            // the rows as int8 behind their scales (the largest number of each row is 127 of them)
            std::vector<int8_t> small(hx.size());
            std::vector<float> scale((size_t) T);
            for (int t = 0; t < T; ++t) {
                const float* const r = hx.data() + (size_t) t * g_.n_embd;
                float m = 1e-9f;
                for (int i = 0; i < g_.n_embd; ++i) m = std::max(m, std::fabs(r[i]));
                scale[(size_t) t] = m / 127.0f;
                for (int i = 0; i < g_.n_embd; ++i) small[(size_t) t * g_.n_embd + i] = (int8_t) std::lround(r[i] / scale[(size_t) t]);
            }
            std::fwrite(scale.data(), 4, scale.size(), labx);
            std::fwrite(small.data(), 1, small.size(), labx);
            std::fflush(labx);
        }
    }
    const int buf = il & 1;
    if (!stage_ok(cudaEventSynchronize(h_done_[buf]), err)) return false;
    if (layer_is_exl3(el)) {
        ahead_primed_ = false;
        if (m_.cards() > 1 && (run_layers_ <= 0 || il == tier_lo_ + run_layers_ - 1) && !wait_cpu_rows(err))
            return false;
        return routed_stq(il, T, x, staged && ids_x_f16_ready_, w, out, st, err);
    }
    const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    ahead_primed_ = false;
    const cudaEvent_t input_ready = staged ? ids_ev_in_ : nullptr;
    if (ahead_) return routed_ahead(il, T, x, w, out, st, err, input_ready);
    int32_t* const map_h = h_map_[buf];
    std::vector<std::vector<int32_t>>& by = by_;   // pair = t * K + slot
    by.resize((size_t) g_.n_expert);
    for (auto& v : by) v.clear();
    for (int e = 0; e < T * K; ++e) {
        if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
            err = "deepseek41: router returned a bad expert id";
            return false;
        }
        by[(size_t) h_ids_[e]].push_back(e);
    }
    std::vector<int> used;
    for (int e = 0; e < g_.n_expert; ++e)
        if (!by[(size_t) e].empty()) used.push_back(e);
    const int tl = il - tier_lo_;
    // Keep launch order for every miss the attention-time reads did not cover.
    const bool primed = blob_reads_.finish(il);
    next_routed(il, by);
    // lab: LAB_PROMPT_HEAT: the prompt's hottest file experts go from the card's stage back into RAM, into places of RAM experts that
    // the chunk does not use or whose own copy to the card is queued already (the same stream keeps the order)
    const bool heat = tier_ && core::ExpertTier::prompt_heat() > 0.0;
    std::vector<int32_t> heat_in, heat_out, card_in, card_out;
    if (heat) {
        tier_->heat_add(il - tier_lo_, h_ids_, T, K, lab_mark_.size() >= (size_t) T ? lab_mark_.data() + (lab_mark_.size() - (size_t) T) : nullptr);
        tier_->heat_plan_card(il - tier_lo_, card_in, card_out);
    }
    if (!lab_skip(il, T, w, staged, by, used, map_h, st, err)) return false;
    // The reads of all the layer's file experts start now, in launch order: the drive works while the launches run.
    // lab: LAB_NEXT's reads have the ring to themselves, and an order that changes below starts them there.
    LayerFiles files;
    const bool rolling = tier_ && next_ready(el), reorders = (lab_tiles() > 0 && tier_) || (up_layer_ == il && !up_.empty());
    const auto start_layer = [&] {
        std::copy_if(used.begin(), used.end(), std::back_inserter(files.experts),
                     [&](int e) { return !(primed && primed_[e]) && in_file(tl, e); });
        return files.experts.empty() || start_files(files, tl, err);
    };
    if (!rolling && !reorders && !start_layer()) return false;
    Share share;
    if (tier_ && !plan_share(il, T, x, w, by, used, share, map_h, stream, err, input_ready)) return false;
    // lab: the CPU and the other card read the places of the experts they compute until the layer's end: those stay
    std::vector<uint8_t> stays(heat ? (size_t) g_.n_expert : 0, 0);
    if (heat) {
        for (int e = 0; e < g_.n_expert; ++e) stays[(size_t) e] = !by[(size_t) e].empty();
        for (int e : used) stays[(size_t) e] = 0;
    }

    const bool ups = up_layer_ == il && !up_.empty();
    lab_order(il, by, used);
    std::vector<uint8_t> passed((size_t) g_.n_expert, 0);   // the experts of the groups so far
    if (!rolling && reorders && !start_layer()) return false;
    next_need(il, used);
    pc.lap(pc.plan, lap);
    const bool use_iq = iq_layer(el);
    const bool zero_copy = use_iq || direct_weights(el, g_);
    const bool early = il == early_layer_;
    early_layer_ = -1;
    if ((size_t) tl < recent_.size())
        recent_[(size_t) tl].assign(used.begin(),
                                    used.begin() + std::min<size_t>(used.size(), prefillp::EarlyExperts::kSlots));
    const uint64_t first = launch_;
    const size_t stride = staged_stride(el);

    // lab: LAB_TILES=2: the IQ1_S kernels read an expert where it lies, so only those that are copied to the card count against the stage's places
    const bool tiled = tiles_on_ && !use_iq && zero_copy && tier_ && prefill::iq1s::fits(el.gu_type, 2 * (int64_t) g_.n_ff_exp, g_.n_embd);
    const bool tiled_down = tiled && prefill::iq1s::fits(el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool wide = tiled && !early;
    if (!used.empty()) {
        if (use_iq) iq::quantize_act(x, T, g_.n_embd, xq_tok_, st);
        else mmq::quantize(x, nullptr, xq_tok_, tiled ? prefill::iq1s::kRowsType : el.gu_type, g_.n_embd, g_.n_embd, T, st);
    }
    // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
    int swaps = 0;   // lab: LAB_COLDEST
    std::vector<uint8_t> moved;   // lab: experts that a swap has just sent to RAM: their bytes are on their way on another stream than the file experts', so their places stay until the layer's end
    int64_t pos = 0;
    size_t bnd_off = 0;
    for (size_t b0 = 0; b0 < used.size();) {
        // experts of this launch: up to kStageExperts, up to max_rows_ rows
        int nb = 0, staged = 0;
        int64_t rows = 0, max_rows = 0;
        bool on_card[kStageExperts] = {};
        while (b0 + (size_t) nb < used.size() && nb < (wide ? kStageExperts : stage_n_)) {
            const int e = used[b0 + (size_t) nb];
            const int64_t c = (int64_t) by[(size_t) e].size();
            if (nb > 0 && rows + c > max_rows_) break;
            if (wide) {
                on_card[nb] = tier_->locate(il - tier_lo_, e).dev != nullptr;
                if (!on_card[nb] && staged == stage_n_) break;
                if (const Up* const u = ups && !on_card[nb] ? crossed(il, e) : nullptr; nb > 0 && u != nullptr && u->stage != (int) (launch_ & 1)) break;   // it lies in the other stage
                staged += !on_card[nb];
            }
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        const uint64_t group = launch_ - first;
        if (early && group == 0) early_.match(used, nb);
        Stage& B = stage_[launch_++ & 1];
        // Reuse the pinned arrays once copied, and the same set of device slots once consumed.
        lap = lab::PromptClock::C::now();
        if (!stage_ok(cudaEventSynchronize(B.copied), err) || !stage_ok(cudaStreamWaitEvent(copy_, B.done, 0), err) || !stage_ok(cudaStreamWaitEvent(copy_, B.back, 0), err))
            return false;
        pc.lap(pc.stage, lap);
        ++pc.groups, pc.used += nb;
        const auto* slots = early ? early_.slots + (group & 1) * kStageExperts : nullptr;
        int place[kStageExperts];
        bool here[kStageExperts] = {}, full[kStageExperts] = {};
        for (int q = 0, k = 0; q < nb; ++q) place[q] = on_card[q] ? 0 : k++;
        if (ups && group < 2) {
            for (int q = 0; q < nb; ++q)
                if (const Up* const u = crossed(il, used[b0 + (size_t) q]); u != nullptr && u->stage == (int) (&B - stage_)) place[q] = u->slot, here[q] = full[u->slot] = true, ++pc.up_used;
            for (int q = 0, k = 0; q < nb; ++q)
                if (!here[q] && !on_card[q]) {
                    while (full[k]) ++k;
                    place[q] = k++;
                }
        }
        for (int q = 0; q < nb; ++q) passed[(size_t) used[b0 + (size_t) q]] = 1;
        auto destination = [&](int q) { return slots ? slots[q].dst : B.blobs + stride * (size_t) place[q]; };
        struct DownCopy {
            uint8_t* dst;
            const uint8_t* src;
        } down[kStageExperts];
        int nd = 0;
        std::vector<int> from_file, from_ring, took;
        const int parity = (int) (&B - stage_);
        if (rolling) next_free(parity);   // its copies were waited for above
        for (int q = 0; q < nb; ++q) {
            const int e = used[b0 + (size_t) q];
            uint8_t* dst = destination(q);
            core::ExpertTier::Source src;
            if (tier_) src = tier_->locate(tl, e);
            if (src.dev && zero_copy) {
                B.h_w_gu[q] = src.dev;
                B.h_w_dn[q] = src.dev + L.down_off;
                continue;
            } else if (src.dev) {
                if (!stage_ok(cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_), err)) return false;
            } else if (here[q] && zero_copy) {   // it has crossed ahead of the routing
            } else if (src.pinned) {
                if (!slots || !slots[q].ready(group, e, src.pinned)) {
                    const size_t bytes = zero_copy ? L.down_off : L.bytes;
                    if (!stage_ok(cudaMemcpyAsync(dst, src.pinned, bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
                    if (zero_copy) down[nd++] = {dst + L.down_off, src.pinned + L.down_off};
                }
            } else if (primed && primed_[e]) {
                ++pc.ahead_used, ++pc.blobs, pc.mb += 1e-6 * (double) L.bytes;
                if (!stage_ok(cudaMemcpyAsync(dst, primed_[e], L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
            } else {
                int k = -1;
                if (rolling) {
                    const bool guessed = next_piece(il, e) >= 0 && std::find(need_.begin(), need_.end(), e) == need_.end();
                    pc.ahead_used += guessed;
                    if ((k = next_piece(il, e)) < 0) next_pump(), k = next_piece(il, e);
                    if (k < 0) {   // the places are all taken: those the other stage copies from are free when it has them
                        if (!stage_ok(cudaEventSynchronize(stage_[1 - parity].copied), err)) return false;
                        next_free(1 - parity);
                        next_pump(), k = next_piece(il, e);
                    }
                    if (k < 0) need_.erase(std::remove(need_.begin() + (ptrdiff_t) need_at_, need_.end(), e), need_.end());   // read as before
                }
                if (k >= 0) {
                    lap = lab::PromptClock::C::now();
                    const bool ok = next_reads_->wait(&next_[(size_t) k]->job);
                    pc.lap(pc.read, lap);
                    if (ok) {
                        if (!stage_ok(cudaMemcpyAsync(dst, next_[(size_t) k]->job.dst, L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
                        from_ring.push_back(q), took.push_back(k);
                        ++pc.blobs, pc.mb += 1e-6 * (double) L.bytes;
                    } else {
                        next_[(size_t) k]->expert = -1;
                        k = -1;
                    }
                }
                if (k < 0) from_file.push_back(q);
            }
            B.h_w_gu[q] = dst;
            B.h_w_dn[q] = dst + L.down_off;
        }
        if (rolling && !from_file.empty()) {   // lab: what found no place in the ring
            const size_t cap = m_.prompt_host().stage_cap;   // the whole launch, or a few at a time beside the ring (LAB_NEXT)
            for (size_t i0 = 0; i0 < from_file.size(); i0 += cap) {
            const size_t i1 = std::min(i0 + cap, from_file.size());
            std::vector<core::FileReads::Blob> blobs;
            for (size_t i = i0; i < i1; ++i) {
                const uint64_t e = (uint64_t) used[b0 + (size_t) from_file[i]];
                blobs.push_back({m_.pack().experts_range.offset + el.offset + e * el.blob_bytes, (uint64_t) L.bytes, B.host + slot_ * (i - i0)});
            }
            if (i0 > 0 && !stage_ok(cudaStreamSynchronize(copy_), err)) return false;   // the ones before have left the stage
            lap = lab::PromptClock::C::now();
            if (!read_blobs(blobs, err)) return false;
            pc.lap(pc.read, lap);
            pc.blobs += (long) blobs.size(), pc.mb += 1e-6 * (double) L.bytes * (double) blobs.size();
            for (size_t i = i0; i < i1; ++i)
                if (!stage_ok(cudaMemcpyAsync(destination(from_file[i]), B.host + slot_ * (i - i0), L.bytes, cudaMemcpyHostToDevice,
                                              copy_), err)) return false;
            }
        } else {
            for (int q : from_file) {
                lap = lab::PromptClock::C::now();
                const uint8_t* const src = take_file(files, tl, used[b0 + (size_t) q], err);
                pc.lap(pc.read, lap);
                ++pc.blobs, pc.mb += 1e-6 * (double) L.bytes;
                if (!src || !stage_ok(cudaMemcpyAsync(destination(q), src, L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
            }
        }
        from_file.insert(from_file.end(), from_ring.begin(), from_ring.end());   // new to the memory like the ones read now
        if (zero_copy) {
            const size_t bytes = (size_t) nb * sizeof(void*);
            if (!stage_ok(cudaMemcpyAsync(B.w_gu, B.h_w_gu, bytes, cudaMemcpyHostToDevice, copy_), err) ||
                (!use_iq && !stage_ok(cudaMemcpyAsync(B.w_dn, B.h_w_dn, bytes, cudaMemcpyHostToDevice, copy_), err)))
                return false;
        }
        int32_t* const tok_h = h_tok_[buf] + pos;
        int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
        int32_t tok_n = 0;
        bnd_h[0] = 0;
        for (int q = 0; q < nb; ++q) {
            for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        bnd_off += (size_t) (nb + 1);
        const prefill::iq1s::Plan plan = tiled ? prefill::iq1s::plan(bnd_h, nb, B.h_plan) : prefill::iq1s::Plan{};
        if (tiled && !stage_ok(cudaMemcpyAsync(B.plan, B.h_plan, plan.bytes(), cudaMemcpyHostToDevice, copy_), err)) return false;
        // Queue the row indices before the down weights so the products start as soon as the gate/up weights land.
        if (!stage_ok(cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaEventRecord(B.copied, copy_), err) || !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err))
            return false;
        for (int k : took) next_[(size_t) k]->expert = -1, next_[(size_t) k]->drain = parity;   // free again once that event is through
        if (rolling) next_pump();
        if (tiled) tiles_.gather(xq_tok_, T, B.tok, plan, B.plan, g_.n_embd, xq1_, st);
        else if (!use_iq) mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        for (int i = 0; i < nd; ++i)
            if (!stage_ok(cudaMemcpyAsync(down[i].dst, down[i].src, L.bytes - L.down_off, cudaMemcpyHostToDevice, copy_),
                          err)) return false;
        if (nd && !stage_ok(cudaEventRecord(B.copied, copy_), err)) return false;
        if (use_iq) {
            iq::group_from_bounds(bnd_d, nb, iq_scr_, st);
            const iq::Geom geo = iq_geom(il, el, L);
            iq::gate_up(geo, nb, rows, B.w_gu, iq_scr_, xq_tok_, B.tok, gu_, st);
            if (nd && !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err)) return false;
            iq::down(geo, nb, rows, B.w_gu, iq_scr_, gu_, rows_ + (size_t) pos * g_.n_embd, nullptr, st);
        } else {
            const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);   // NVFP4's scale tails reach the activation with the down rows
            std::vector<int> each((size_t) nb);
            for (int q = 0; q < nb; ++q) each[(size_t) q] = (int) by[(size_t) used[b0 + (size_t) q]].size();
            mmq::Product p;
            p.w = zero_copy ? nullptr : B.blobs;
            p.w_ptrs = zero_copy ? B.w_gu : nullptr;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = stride;
            p.n = nb;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            if (lab_tiles() > 0) p.opt_rows = best_tile(each);
            if (tiled) tiles_.product(el.gu_type, B.w_gu, plan, B.plan, p.w_rows, p.w_cols, xq1_, gu_, p.ld_dst, st);
            else ctx_.run(p, st);
            if (nd && !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err)) return false;
            if (tiled_down) {
                tiles_.gate(gu_, plan, B.plan, g_.n_ff_exp, g_.clamp_exp[(size_t) il], xq2_, st);
                tiles_.product(el.d_type, B.w_dn, plan, B.plan, g_.n_embd, g_.n_ff_exp, xq2_, rows_ + pos * g_.n_embd, g_.n_embd, st);
            } else {
                mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
                mmq::Product d = p;
                d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
                d.w_ptrs = zero_copy ? B.w_dn : nullptr;
                d.type = el.d_type;
                d.w_rows = g_.n_embd;
                d.w_cols = g_.n_ff_exp;
                d.xq = xq2_;
                d.ids = ident_ + pos;
                d.dst = rows_;
                d.ld_dst = g_.n_embd;
                ctx_.run(d, st);
            }
        }
        LabGroup lg{tl, nb, swaps, L.bytes, used.data() + b0, by, stays, passed, moved, from_file, card_in, card_out, heat_in, heat_out, destination, B, st};
        if (!lab_keep_hot(lg, heat, err)) return false;
        if (!stage_ok(cudaEventRecord(B.done, st), err)) return false;
        b0 += (size_t) nb;
        pos += rows;
    }
    if ((primed || files.reader) && !stage_ok(cudaEventRecord(ring_free_, copy_), err)) return false;
    // The other card reuses the pinned staging once these copies finish.
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
        if (!stage_ok(cudaStreamSynchronize(copy_), err) || !stage_ok(cudaStreamSynchronize(back_), err)) return false;
        next_end();
    }
    // lab: LAB_EARLY_UP: the lists that the sum waits for go over the copies' own stream, before the next layer's experts: the card's copy engine takes the streams' copies as they come, and a few KB stood behind 16 experts
    const bool lists_first = heat && early_up_most() > 0;
    if (lists_first && !stage_ok(cudaStreamWaitEvent(copy_, sum_done_, 0), err)) return false;   // the sum before reads the map and the rows
    if (!finish_share(share, stream, err, lists_first ? (void*) copy_ : stream)) return false;
    if (m_.cards() > 1 && (run_layers_ <= 0 || il == tier_lo_ + run_layers_ - 1) && !wait_cpu_rows(err))
        return false;
    if (!stage_ok(cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, lists_first ? copy_ : st), err) ||
        !stage_ok(cudaEventRecord(h_done_[buf], lists_first ? copy_ : st), err)) return false;
    if (lists_first && !stage_ok(cudaStreamWaitEvent(st, h_done_[buf], 0), err)) return false;
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
    if (lists_first && !stage_ok(cudaEventRecord(sum_done_, st), err)) return false;
    if (heat) tier_->heat_stamp(il - tier_lo_);
    if (heat && early_up_most() > 0) return early_up(il, err);
    return stage_next(il, err);
}

bool PrefillFfnImpl::shared(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    core::OnDevice here(device_);
    auto Tn = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
        err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
        return false;
    }
    float* sg = gu_;
    float* su = gu_ + (size_t) kSharedRows * nf;
    // the three dense products over sub-chunks of kSharedRows tokens
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
        dense(gt, nf, n, xq1_, nc, sg, stream);
        if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
        dense(up, nf, n, xq1_, nc, su, stream);
        if (ops_) {
            ops_->adapt_chunk(il, At::Gate, x + (size_t) t0 * n, sg, nc, stream);
            ops_->adapt_chunk(il, At::Up, x + (size_t) t0 * n, su, nc, stream);
        }
        mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
        dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        if (ops_ && ops_->adapts_chunk(il, At::Down)) {   // the hidden rows in FP32, behind gate and up (gu_ holds a launch's expert rows)
            float* h = su + (size_t) kSharedRows * nf;
            kernels::swiglu_clamped(sg, su, g_.clamp_shexp[(size_t) il], h, nc, nf, nf, stream);
            ops_->adapt_chunk(il, At::Down, h, out + (size_t) t0 * n, nc, stream);
        }
        if (ops_) ops_->adapt_chunk(il, At::DownAfter, out + (size_t) t0 * n, out + (size_t) t0 * n, nc, stream);
    }
    return true;
}

void PrefillFfnImpl::set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
    split_share_ = share;
    split_rates_ = rates;
}

void PrefillFfnImpl::set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) {
    split_stq_ = peer;
    split_stq_rates_ = rates;
}

bool PrefillFfnImpl::dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!mmq::fits(type, rows)) return false;
    int step = kSharedRows;   // a wider row than the experts' takes more of the buffer: fewer at a time then
    while (mmq::q8_bytes(step, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) step /= 2;
    if (step < 64) return false;
    for (int t0 = 0; t0 < T; t0 += step) {
        const int nc = std::min(step, T - t0);
        const int32_t b[2] = {0, nc};
        put_words(b, sbnd_, 2, stream);
        mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
        basalt::prefill::mmq::Product p;
        p.w = w;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
        p.n = 1;
        p.xq = xq1_;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = out + (size_t) t0 * rows;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }
    return true;
}

// y[nc][rows] = x . W^T over bounds {0, nc}
void PrefillFfnImpl::dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
    basalt::prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = w->type;
    p.w_rows = rows;
    p.w_cols = cols;
    p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
    p.n = 1;
    p.xq = xq;
    p.bounds = sbnd_;
    p.ids = ident_;
    p.total_rows = nc;
    p.max_rows = nc;
    p.dst = dst;
    p.ld_dst = rows;
    ctx_.run(p, stream);
}

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
