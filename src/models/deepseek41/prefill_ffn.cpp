// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <algorithm>
#include <iterator>

namespace basalt::models::deepseek41 {

PrefillFfnImpl::~PrefillFfnImpl() {
    core::OnDevice here(device_);
    for (auto& p : stq_peers_)
        if (p) p->close();
    (void) stop_prefetch();
    if (copy_) cudaStreamSynchronize(copy_);
    for (auto ev : file_free_) if (ev) cudaEventDestroy(ev);
    if (dq_st_) cudaStreamSynchronize(dq_st_);
    if (ids_st_) cudaStreamSynchronize(ids_st_);
    if (cpu_hrows_pending_ && cpu_hrows_done_ev_) {
        cudaEventSynchronize(cpu_hrows_done_ev_);
        cpu_hrows_pending_ = false;
    }
    for (int i = 0; i < 2; ++i) {
        if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
        if (h_done1_[i]) cudaEventSynchronize(h_done1_[i]);
    }
    ids1_staged_layer_ = -1;
    ids1_staged_tokens_ = 0;
    for (int i = 0; i < 2; ++i) {
        if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
        if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
    }
    if (dq_st_) cudaStreamDestroy(dq_st_);
    if (blas_) cublasDestroy(blas_);
    for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
    if (nx_ready_) cudaEventDestroy(nx_ready_);
    if (nx_free_) cudaEventDestroy(nx_free_);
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
    release_dual();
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
    if (peer_windows_ || !tier_ || has_share() || il < tier_lo_) return false;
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

// The copy-ahead buffer, taken at the first long layer: by then every part of the workspace is allocated, so it takes only
// what really is left beside the margin, and never costs a prompt its chunk size.  Without it the read is as before.
void PrefillFfnImpl::take_ahead() {
    nx_tried_ = true;
    // not with a peer card: its planner prices the RAM experts, and one copied ahead would leave its list unpriced
    if (!tier_ || !all_stq_ || m_.cards() != 1 || tier_->peer() || file_stride_ || cap_ < prefillp::kStqAheadFrom) return;
    const size_t bytes = slot_ * (size_t) prefillp::kStqAhead;
    const uint64_t margin = std::max<uint64_t>(prefillp::kMargin, tier_->free_floor());
    size_t free_b = 0, total_b = 0;
    const bool known = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    const bool room = known && free_b >= bytes + margin;
    const bool on = room && dev(nx_buf_, bytes) &&
                    cudaEventCreateWithFlags(&nx_ready_, cudaEventDisableTiming) == cudaSuccess &&
                    cudaEventCreateWithFlags(&nx_free_, cudaEventDisableTiming) == cudaSuccess;
    if (on) {
        nx_slot_.assign((size_t) g_.n_expert, -1);
        rows_seen_.assign((size_t) g_.n_layers, std::vector<uint32_t>((size_t) g_.n_expert, 0));
        basalt::log::info("basalt deepseek41", "prompt chunks of %d: copies ahead: up to %d experts a layer, %zu MiB", cap_,
                          prefillp::kStqAhead, bytes >> 20);
    } else {
        drop_ahead();   // taken, but an event was not
        basalt::log::info("basalt deepseek41", "prompt chunks of %d: no copies ahead: %zu MiB free, they need %zu MiB beside %zu MiB",
                          cap_, free_b >> 20, bytes >> 20, (size_t) (margin >> 20));
        if (!known || room) cudaGetLastError();   // a call of ours failed: the read goes on without the buffer
    }
}

bool PrefillFfnImpl::drop_ahead() {
    const bool held = nx_buf_ != nullptr;
    if (held) {
        cudaDeviceSynchronize();   // nothing queued reads or fills it
        cudaFree(nx_buf_);
        dev_.erase(std::remove(dev_.begin(), dev_.end(), (void*) nx_buf_), dev_.end());
        nx_buf_ = nullptr;
        nx_layer_ = -1;
    }
    for (cudaEvent_t* ev : {&nx_ready_, &nx_free_}) {
        if (*ev) cudaEventDestroy(*ev);
        *ev = nullptr;
    }
    return held;
}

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
    forget_rows();   // the next prompt bound to this workspace may be another slot's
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
    if (ids1_staged_layer_ >= 0) {
        cudaEventSynchronize(ids1_ev_out_);
        ids1_staged_layer_ = -1;
    }
    run_layers_ = (int) tokens.size();
    layer_tokens_ = tokens;
    early_layer_ = -1;
    if (!has_stq_) recent_.resize(tokens.size());
}

static bool stage_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}

bool PrefillFfnImpl::prepare_routed(int il, int T, const int32_t* ids, void* stream, const float* x, std::string& err) {
    core::OnDevice here(device_);
    cudaStream_t st = (cudaStream_t) stream;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    ids_x_f16_ready_ = false;
    if (il == tier_lo_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        ahead_primed_ = true;
        if (!peer_windows_ && !has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs && !chunk_all_vram_iq(T)) {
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
        !stage_ok(cudaMemcpyAsync(h_ids_, ids, bytes, cudaMemcpyDeviceToHost, ids_st_), err) ||
        !stage_ok(cudaEventRecord(ids_ev_out_, ids_st_), err)) return false;
    ids_staged_layer_ = il;
    ids_staged_tokens_ = T;
    if (StqPeerPrefill* sp = (x && has_stq_ && T >= 64 && layer_is_exl3(m_.pack().experts[(size_t) il]))
                                 ? stq_peer_for(il - tier_lo_)
                                 : nullptr) {
        if (x_f16_ && (need_exl3_dq_ || sp->fp16_x_only()))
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
    if (!count || !direct_weights(layer, g_)) return true;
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
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_ && ops_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_->expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    const bool ed = ops_ && ops_->adapts_chunk(il, At::ExpertDown);
    if (!layer_is_exl3(el) && il == tier_lo_ && !ahead_primed_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        if (!ed && !peer_windows_ && !has_stq_ && tier_ && (int64_t) T * K >= prefillp::kAheadPairs &&
            !chunk_all_vram_iq(T))
            ahead_ = start_ahead();
    }
    if (!ed && !layer_is_exl3(el) && !ahead_ && all_vram_iq(il, T)) {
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
    // All remaining paths consume the same host IDs and reuse a map from two layers ago.
    const bool staged = ids_staged_layer_ == il && ids_staged_tokens_ == T;
    if (ids_staged_layer_ >= 0 && !stage_ok(cudaEventSynchronize(ids_ev_out_), err)) return false;
    ids_staged_layer_ = -1;
    if (!staged) {
        if (!stage_ok(cudaStreamSynchronize(st), err)) return false;
        if (!stage_ok(core::device_copy(h_ids_, ids, (size_t) T * K * sizeof(*ids), cudaMemcpyDeviceToHost), err))
            return false;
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
    if (ahead_ && !ed) return routed_ahead(il, T, x, w, out, st, err, input_ready);
    if (ahead_ && ed) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
    }
    int32_t* const map_h = h_map_[buf];
    std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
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
    LayerFiles files;
    std::copy_if(used.begin(), used.end(), std::back_inserter(files.experts),
                 [&](int e) { return !(primed && primed_[e]) && in_file(tl, e); });
    if (!files.experts.empty() && !start_files(files, tl, err)) return false;
    Share leading, share;
    // The first layer sees the whole chunk. Later layers can route just its suffix.
    const int split = !ed && peer_windows_ && tier_ ? prefillp::peer_split(layer_tokens_.front(), T) : 0;
    if (split) {
        // Reproduce the two smaller dispatches. Only local products span both windows.
        std::vector<std::vector<int32_t>> local(g_.n_expert);
        for (int off : {0, split}) {
            const int n = off ? T - split : split;
            Share& part = off ? share : leading;
            part.prefix_rows = true;
            std::vector<std::vector<int32_t>> routes(g_.n_expert);
            for (int p = 0; p < n * K; ++p) routes[h_ids_[off * K + p]].push_back(p);
            std::vector<int> ids;
            for (int e : used)
                if (!routes[e].empty()) ids.push_back(e);
            if (!plan_share(il, n, x + (size_t) off * g_.n_embd, w ? w + off * K : nullptr, routes, ids, part,
                            map_h + off * K, stream, err, input_ready)) return false;
            for (int e : ids)
                for (int p : routes[e]) local[e].push_back(p + off * K);
            if (!off) {
                if (!finish_share(leading, stream, err)) return false;
                share.cpu_at = leading.cpu_at + leading.cpu.pair.size();
            }
        }
        by.swap(local);
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return by[e].empty(); }), used.end());
    } else if (!ed && tier_ && !plan_share(il, T, x, w, by, used, share, map_h, stream, err, input_ready)) return false;
    const int remote = split ? (int) (share.cpu_at + share.cpu.pair.size()) : 0;
    float* const down_rows = rows_ + (size_t) remote * g_.n_embd;
    if (split) {
        int at = remote;
        for (int e : used)
            for (int p : by[e]) map_h[p] = at++;
        if (at > T * K) {
            err = "deepseek41: routed output exceeded layer capacity";
            return false;
        }
        if (!stage_ok(cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st), err)) return false;
    }

    const bool use_iq = !ed && iq_layer(el);
    const bool zero_copy = use_iq || direct_weights(el, g_);
    const bool early = il == early_layer_;
    early_layer_ = -1;
    if ((size_t) tl < recent_.size())
        recent_[(size_t) tl].assign(used.begin(),
                                    used.begin() + std::min<size_t>(used.size(), prefillp::EarlyExperts::kSlots));
    const uint64_t first = launch_;
    const size_t stride = staged_stride(el);
    if (!used.empty()) {
        if (use_iq) iq::quantize_act(x, T, g_.n_embd, xq_tok_, st);
        else mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);
    }

    // pos counts only local routes, in launch order.
    int64_t pos = 0;
    size_t bnd_off = 0;
    for (size_t b0 = 0; b0 < used.size();) {
        // experts of this launch: up to kStageExperts, up to max_rows_ rows
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
            const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
            if (nb > 0 && rows + c > max_rows_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        const uint64_t group = launch_ - first;
        if (early && group == 0) early_.match(used, nb);
        Stage& B = stage_[launch_++ & 1];
        // Reuse the pinned arrays once copied, and the same set of device slots once consumed.
        if (!stage_ok(cudaEventSynchronize(B.copied), err) || !stage_ok(cudaStreamWaitEvent(copy_, B.done, 0), err))
            return false;
        const auto* slots = early ? early_.slots + (group & 1) * kStageExperts : nullptr;
        auto destination = [&](int q) { return slots ? slots[q].dst : B.blobs + stride * (size_t) q; };
        struct DownCopy {
            uint8_t* dst;
            const uint8_t* src;
        } down[kStageExperts];
        int nd = 0;
        std::vector<int> from_file;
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
            } else if (src.pinned) {
                if (!slots || !slots[q].ready(group, e, src.pinned)) {
                    const size_t bytes = zero_copy ? L.down_off : L.bytes;
                    if (!stage_ok(cudaMemcpyAsync(dst, src.pinned, bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
                    if (zero_copy) down[nd++] = {dst + L.down_off, src.pinned + L.down_off};
                }
            } else if (primed && primed_[e]) {
                if (!stage_ok(cudaMemcpyAsync(dst, primed_[e], L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
            } else {
                from_file.push_back(q);
            }
            B.h_w_gu[q] = dst;
            B.h_w_dn[q] = dst + L.down_off;
        }
        for (int q : from_file) {
            const uint8_t* const src = take_file(files, tl, used[b0 + (size_t) q], err);
            if (!src || !stage_ok(cudaMemcpyAsync(destination(q), src, L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
        }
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
                if (!split) map_h[(size_t) p] = (int32_t) (pos + tok_n);
                tok_h[tok_n++] = p / K;
            }
            bnd_h[q + 1] = tok_n;
        }
        int32_t* const bnd_d = bnd_all_ + bnd_off;
        bnd_off += (size_t) (nb + 1);
        // Queue the row indices before the down weights so gate/up starts as soon as gate/up weights land.
        if (!stage_ok(cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaEventRecord(B.copied, copy_), err) || !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err))
            return false;
        if (!use_iq) mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        for (int i = 0; i < nd; ++i)
            if (!stage_ok(cudaMemcpyAsync(down[i].dst, down[i].src, L.bytes - L.down_off, cudaMemcpyHostToDevice, copy_),
                          err)) return false;
        if (nd && !stage_ok(cudaEventRecord(B.copied, copy_), err)) return false;
        if (use_iq) {
            iq::group_from_bounds(bnd_d, nb, iq_scr_, st);
            const iq::Geom geo = iq_geom(il, el, L);
            iq::gate_up(geo, nb, rows, B.w_gu, iq_scr_, xq_tok_, B.tok, gu_, st);
            if (nd && !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err)) return false;
            iq::down(geo, nb, rows, B.w_gu, iq_scr_, gu_, down_rows + (size_t) pos * g_.n_embd, nullptr, st);
        } else {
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
            ctx_.run(p, st);
            // NVFP4 scale tails reach the activation with the down rows.
            if (nd && !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err)) return false;
            const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
            d.w_ptrs = zero_copy ? B.w_dn : nullptr;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = stride;
            d.n = nb;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = ident_ + pos;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = down_rows;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
            if (ed && h_ad_ != nullptr) {
                const ExpertTails et = tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb, false);
                swiglu_split_clamped(gu_, h_ad_, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st,
                                     et.n > 0 ? &et : nullptr);
                int32_t eids[kStageExperts];
                for (int q = 0; q < nb; ++q) eids[q] = (int32_t) used[b0 + (size_t) q];
                ops_->adapt_chunk_experts(il, eids, nb, rows, bnd_d, h_ad_, adapter::Num::F32,
                                          down_rows + (size_t) pos * g_.n_embd, nullptr, st);
            }
        }
        if (!stage_ok(cudaEventRecord(B.done, st), err)) return false;
        b0 += (size_t) nb;
        pos += rows;
    }
    if ((primed || files.reader) && !stage_ok(cudaEventRecord(ring_free_, copy_), err)) return false;
    // The other card reuses the pinned staging once these copies finish.
    if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1 && !stage_ok(cudaStreamSynchronize(copy_), err)) return false;
    if (!finish_share(share, stream, err)) return false;
    if (m_.cards() > 1 && (run_layers_ <= 0 || il == tier_lo_ + run_layers_ - 1) && !wait_cpu_rows(err))
        return false;
    if (split) {
        weighted_sum_tokens(rows_, map_, w, split, K, g_.n_embd, out, st, leading.peer_acc);
        weighted_sum_tokens(rows_, map_ + split * K, w + split * K, T - split, K, g_.n_embd,
                            out + (size_t) split * g_.n_embd, st, share.peer_acc);
        if (!stage_ok(cudaEventRecord(h_done_[buf], st), err)) return false;
        return stage_next(il, err);
    }
    if (!stage_ok(cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st), err) ||
        !stage_ok(cudaEventRecord(h_done_[buf], st), err)) return false;
    weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st, share.peer_acc);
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
    if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
    for (int t0 = 0; t0 < T; t0 += kSharedRows) {
        const int nc = std::min(kSharedRows, T - t0);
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
                                             int card, bool peer_windows) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err, peer_windows)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
