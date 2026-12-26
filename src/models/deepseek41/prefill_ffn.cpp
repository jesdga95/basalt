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

bool PrefillFfnImpl::init(std::string& err) {
    core::OnDevice here(device_);
    namespace mmq = basalt::prefill::mmq;
    if (!ctx_.reserve()) {
        err = "out of device memory for the prompt's products";
        return false;
    }
    all_stq_ = !m_.pack().experts.empty();
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) {
            has_stq_ = true;
            continue;
        }
        all_stq_ = false;
        if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
            err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
            return false;
        }
    }
    // the host buffers were allocated with the tier, before it took the free RAM
    tier_tried_ = true;
    tier_ = ops_.expert_tier(err);
    if (!tier_) {
        if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
        return false;
    }
    PromptHost& host = m_.prompt_host();
    slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
    if (all_stq_ && host.ring && m_.cards() == 1 && !tier_->peer() && core::current_device_integrated()) {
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
    bool ok = dev(xq1_, tiles_on_ ? std::max(xq1_bytes, prefill::iq1s::tile_bytes(tiles_most, g_.n_embd)) : xq1_bytes) &&
              dev(xq2_, tiles_on_ ? std::max(xq2_bytes, prefill::iq1s::tile_bytes(tiles_most, g_.n_ff_exp)) : xq2_bytes) &&
              (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                        : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                           (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
    const size_t gu_bytes = R * 2 * ff * 4;
    ok = ok && dev(gu_, gu_bytes);
    ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
         dev(bnd_all_, bnd_cap * 4);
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
        ok = ok && dev(b.blobs, slot_ * stage_cap) && dev(b.tok, R * 4) &&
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
    std::vector<std::pair<int, int64_t>> routed, all, pointers;
    auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
        if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
    };
    for (const ExpertLayer& e : m_.pack().experts) {
        if (layer_is_exl3(e)) continue;
        add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
        add(routed, e.d_type, g_.n_embd);
        if (direct_weights(e, g_)) {
            add(pointers, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(pointers, e.d_type, g_.n_embd);
        }
    }
    all = routed;
    const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
    const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                     {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
    for (int il = 0; il < g_.n_layers; ++il)
        for (const auto& [name, rows] : shexp)
            if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
    auto pointer_weights = [&](int t, int64_t rows) {
        return std::find(pointers.begin(), pointers.end(), std::make_pair(t, rows)) != pointers.end();
    };
    for (const auto& [t, rows] : all) mmq::load(t, rows, pointer_weights(t, rows));
    if (tier_->peer_share())   // every second card runs its block's prompt products
        for (const auto& p : tier_->peers()) {
            const core::OnDevice od(p->device());
            for (const auto& [t, rows] : routed) mmq::load(t, rows, pointer_weights(t, rows));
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

void PrefillFfnImpl::chunk_layers(const std::vector<int>& tokens) {
    core::OnDevice here(device_);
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
    if (il == tier_lo_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        ahead_primed_ = true;
        if (!has_stq_ && tier_ && reads_ahead(T)) {
            ahead_ = start_ahead();
            if (ahead_) {
                const int lim =
                    (has_share() && (int64_t) T * (int64_t) g_.n_embd * 4 >= (128ll << 20)) ? 0 : -1;
                while (can_issue_next(lim))
                    if (!issue_next(err)) return false;
            }
        }
    }
    return true;
}

// Give the next layer's first groups a head start while attention runs. Only pinned RAM can supply an early copy.
bool PrefillFfnImpl::stage_next(int il, std::string& err) {
    const int next = il + 1 - tier_lo_;
    if (!tier_ || (size_t) next >= recent_.size()) return true;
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
    const int K = g_.n_used;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    cudaStream_t st = (cudaStream_t) stream;
    if (!tier_ && !tier_tried_) {
        tier_tried_ = true;
        std::string terr;
        tier_ = ops_.expert_tier(terr);
        if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
    }
    auto& pc = lab::PromptClock::get();
    auto lap = lab::PromptClock::C::now();
    // All three paths consume the same host IDs and reuse a map from two layers ago.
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
    // lab: LAB_PTRACE names a file; every layer of every prompt chunk appends {layer, tokens, k, 1} int32, the ids int32 and their weights fp32
    static std::FILE* const lab = [] { const char* v = std::getenv("LAB_PTRACE"); return v != nullptr ? std::fopen(v, "wb") : nullptr; }();
    if (lab != nullptr) {
        static std::mutex mu;
        std::vector<float> hw((size_t) T * K);
        if (!stage_ok(cudaStreamSynchronize(st), err) || !stage_ok(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
        std::lock_guard<std::mutex> lk(mu);
        const int32_t head[4] = {il, T, K, 1};
        std::fwrite(head, sizeof head, 1, lab);
        std::fwrite(h_ids_, 4, (size_t) T * K, lab);
        std::fwrite(hw.data(), 4, hw.size(), lab);
        std::fflush(lab);
    }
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
    if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        if (!has_stq_ && tier_ && reads_ahead(T)) ahead_ = start_ahead();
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
    next_routed(il, by);
    // lab: LAB_PROMPT_HEAT: the prompt's hottest file experts go from the card's stage back into RAM, into places of RAM experts that
    // the chunk does not use or whose own copy to the card is queued already (the same stream keeps the order)
    const bool heat = tier_ && core::ExpertTier::prompt_heat() > 0.0;
    std::vector<int32_t> heat_in, heat_out, card_in, card_out;
    if (heat) {
        tier_->heat_add(il - tier_lo_, h_ids_, T, K, lab_mark_.size() >= (size_t) T ? lab_mark_.data() + (lab_mark_.size() - (size_t) T) : nullptr);
        tier_->heat_plan_card(il - tier_lo_, card_in, card_out);
    }
    // lab: LAB_PROMPT_SKIP=P: of the experts that would have to be read from the file, those that carry the least routed
    // weight are left out (their entries add nothing), up to the part P of the layer's weight. No word may lose more than
    // the part LAB_PROMPT_LOSS of its own, a mark or first word LAB_PROMPT_MARK. Changes the output.
    many_hw_.clear();
    if (prompt_skip() > 0.0 && tier_) {
        std::vector<float>& hw = many_hw_;
        hw.resize((size_t) T * K);
        if (staged && w_staged_) std::copy(h_w_, h_w_ + hw.size(), hw.begin());   // (they came with the ids: the card goes on with the shared expert and the votes meanwhile)
        else if (!stage_ok(cudaStreamSynchronize(st), err) || !stage_ok(cudaMemcpy(hw.data(), w, hw.size() * 4, cudaMemcpyDeviceToHost), err)) return false;
        // LAB_PROMPT_SKIP_RAM=r: experts that RAM holds may go too, judged by their price: one costs the part r of what a read from the drive costs (0.1: 0.25 against 2.5 ms), so it has to be that much lighter. The part P stays the same for both together
        static const double ram_price = [] { const char* v = std::getenv("LAB_PROMPT_SKIP_RAM"); return v != nullptr ? std::atof(v) : 0.0; }();
        struct Light {
            double key, s;
            int e;
            bool ram;
        };
        std::vector<Light> file;
        double all = 0.0, lost = 0.0, weight = 0.0, weight_lost = 0.0, fourth = 0.0, fourth_lost = 0.0;
        int left = 0, left_ram = 0, of_file = 0;
        std::vector<double> sum((size_t) T, 0.0), gone((size_t) T, 0.0), one((size_t) g_.n_expert, 0.0), four((size_t) g_.n_expert, 0.0);
        for (int p = 0; p < T * K; ++p) sum[(size_t) (p / K)] += hw[(size_t) p];
        for (int e : used) {
            double s = 0.0;
            for (int32_t p : by[(size_t) e]) {
                const double w1 = hw[(size_t) p], part = w1 / (sum[(size_t) (p / K)] + 1e-30);
                one[(size_t) e] += w1, four[(size_t) e] += part * part * part * part;
                double worth = part;
                for (int i = 1; i < prompt_power(); ++i) worth *= part;
                s += prompt_power() == 1 ? w1 : worth;
            }
            weight += one[(size_t) e], fourth += four[(size_t) e];
            all += s;
            const core::ExpertTier::Source src = tier_->locate(il - tier_lo_, e);
            if (!src.dev && !src.pinned && !src.peer && next_piece(il, e) < 0) file.push_back({s, s, e, false}), ++of_file;
            else if (ram_price > 0.0 && !src.dev && src.pinned && crossed(il, e) == nullptr) file.push_back({s / ram_price, s, e, true});   // (one that has crossed already costs nothing more)
        }
        std::sort(file.begin(), file.end(), [](const Light& a, const Light& b) { return a.key != b.key ? a.key < b.key : a.e < b.e; });
        const size_t shift = lab_mark_.size() > (size_t) T ? lab_mark_.size() - (size_t) T : 0;   // late layers take the chunk's last rows only
        const auto most = [&](int t) { return (size_t) t + shift < lab_mark_.size() && lab_mark_[(size_t) t + shift] ? prompt_mark() : prompt_loss(); };
        for (const auto& [key, s, e, ram] : file) {
            if (lost + s > skip_ * all) break;
            bool fits = true;
            for (int32_t p : by[(size_t) e]) {
                const int t = p / K;
                if (gone[(size_t) t] + hw[(size_t) p] > most(t) * sum[(size_t) t] + 1e-9) { fits = false; break; }
            }
            if (!fits) continue;
            for (int32_t p : by[(size_t) e]) gone[(size_t) (p / K)] += hw[(size_t) p];
            lost += s;
            weight_lost += one[(size_t) e], fourth_lost += four[(size_t) e];
            ++(ram ? left_ram : left);
            for (int32_t p : by[(size_t) e]) map_h[(size_t) p] = -1;
            by[(size_t) e].clear();
        }
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return by[(size_t) e].empty(); }), used.end());
        if (il % 10 == 0)
            basalt::log::info("basalt deepseek41", "lab prompt skip: layer %d, %d tokens: %d of %d experts from the file left out, %d of RAM's, %.2f%% of the weight, %.2f%% of its fourth powers", il, T,
                              left, of_file, left_ram, 100.0 * weight_lost / weight, 100.0 * fourth_lost / fourth);
    }
    // The reads of all the layer's file experts start now, in launch order: the drive works while the launches run.
    // lab: LAB_NEXT's reads have the ring to themselves, and an order that changes below starts them there.
    files_ = {};
    struct Drain {   // no read outlives the layer
        core::FileReads& reads;
        ~Drain() {
            std::string ignored;
            (void) reads.wait(ignored);
        }
    } const drain{blob_reads_};
    const bool rolling = tier_ && next_ready(el), reorders = (lab_tiles() > 0 && tier_) || (up_layer_ == il && !up_.empty());
    const auto start_layer = [&] {
        std::copy_if(used.begin(), used.end(), std::back_inserter(files_.experts), [&](int e) { return in_file(tl, e); });
        return files_.experts.empty() || start_files(tl, err);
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

    // lab: LAB_TILES=1: a launch computes tiles of one width for all of its experts, as wide as the most used one asked for: with 42 rows an expert on average and one of 120 among eight, two thirds of the
    // columns were empty. The experts go by use, so that those of a launch are alike, card and RAM mixed evenly as before (the bus is busy all the time), and each launch takes the width that costs least
    if (lab_tiles() > 0 && tier_) {
        std::vector<int> there, here, later;   // on the card; to be copied to it; still to come from the drive: with LAB_TILES=2 those go last, so that the drive reads while the card computes the others
        for (int e : used) {
            const core::ExpertTier::Source src = tier_->locate(il - tier_lo_, e);
            const int k = src.dev || src.pinned || src.peer || lab_tiles() < 2 ? -1 : next_piece(il, e);
            const bool waits = lab_tiles() >= 2 && !src.dev && !src.pinned && !src.peer && (k < 0 || next_[(size_t) k]->job.state.load(std::memory_order_acquire) == 0);
            (src.dev ? there : waits ? later : here).push_back(e);
        }
        const auto more = [&](int a, int b) { const size_t x = by[(size_t) a].size(), y = by[(size_t) b].size(); return x != y ? x > y : a < b; };
        for (std::vector<int>* v : {&there, &here, &later}) std::sort(v->begin(), v->end(), more);
        used.clear();
        for (size_t i = 0, k = 0; i < there.size() || k < here.size();) {
            const bool card = k == here.size() || (i < there.size() && i * here.size() <= k * there.size());
            used.push_back(card ? there[i++] : here[k++]);
        }
        used.insert(used.end(), later.begin(), later.end());
    }
    // lab: LAB_EARLY_UP: the experts that have crossed already come first, those of a stage in the group that takes it; the rest behind them in their order
    const bool ups = up_layer_ == il && !up_.empty();
    if (ups) {
        std::vector<int> part[2], rest;
        for (int e : used) {
            const Up* const u = crossed(il, e);
            if (u != nullptr) part[(size_t) ((uint64_t) u->stage ^ (launch_ & 1))].push_back(e);
            else rest.push_back(e);
        }
        used.clear();
        size_t r = 0;
        for (int g = 0; g < 2; ++g) {
            used.insert(used.end(), part[g].begin(), part[g].end());
            for (int i = (int) part[g].size(); i < stage_n_ && r < rest.size(); ++i) used.push_back(rest[r++]);
        }
        used.insert(used.end(), rest.begin() + (ptrdiff_t) r, rest.end());
    }
    std::vector<uint8_t> passed((size_t) g_.n_expert, 0);   // the experts of the groups so far
    if (!rolling && reorders && !start_layer()) return false;
    next_need(il, used);
    pc.lap(pc.plan, lap);
    const bool zero_copy = direct_weights(el, g_);
    const bool early = il == early_layer_;
    early_layer_ = -1;
    if ((size_t) tl < recent_.size())
        recent_[(size_t) tl].assign(used.begin(),
                                    used.begin() + std::min<size_t>(used.size(), prefillp::EarlyExperts::kSlots));
    const uint64_t first = launch_;
    const size_t stride = staged_stride(el);

    // lab: LAB_TILES=2: the IQ1_S kernels read an expert where it lies, so only those that are copied to the card count against the stage's places
    const bool tiled = tiles_on_ && zero_copy && tier_ && prefill::iq1s::fits(el.gu_type, 2 * (int64_t) g_.n_ff_exp, g_.n_embd);
    const bool tiled_down = tiled && prefill::iq1s::fits(el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool wide = tiled && !early;
    if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, tiled ? prefill::iq1s::kRowsType : el.gu_type, g_.n_embd, g_.n_embd, T, st);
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
                const uint8_t* const src = take_file(tl, used[b0 + (size_t) q], err);
                pc.lap(pc.read, lap);
                ++pc.blobs, pc.mb += 1e-6 * (double) L.bytes;
                if (!src || !stage_ok(cudaMemcpyAsync(destination(q), src, L.bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
            }
        }
        from_file.insert(from_file.end(), from_ring.begin(), from_ring.end());   // new to the memory like the ones read now
        if (zero_copy) {
            const size_t bytes = (size_t) nb * sizeof(void*);
            if (!stage_ok(cudaMemcpyAsync(B.w_gu, B.h_w_gu, bytes, cudaMemcpyHostToDevice, copy_), err) ||
                !stage_ok(cudaMemcpyAsync(B.w_dn, B.h_w_dn, bytes, cudaMemcpyHostToDevice, copy_), err)) return false;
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
        // Queue the row indices before the down weights so the gather need only wait for gate/up.
        if (!stage_ok(cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, copy_), err) ||
            !stage_ok(cudaEventRecord(B.copied, copy_), err) || !stage_ok(cudaStreamWaitEvent(st, B.copied, 0), err))
            return false;
        for (int k : took) next_[(size_t) k]->expert = -1, next_[(size_t) k]->drain = parity;   // free again once that event is through
        if (rolling) next_pump();
        if (tiled) tiles_.gather(xq_tok_, T, B.tok, plan, B.plan, g_.n_embd, xq1_, st);
        else mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
        for (int i = 0; i < nd; ++i)
            if (!stage_ok(cudaMemcpyAsync(down[i].dst, down[i].src, L.bytes - L.down_off, cudaMemcpyHostToDevice, copy_),
                          err)) return false;
        if (nd && !stage_ok(cudaEventRecord(B.copied, copy_), err)) return false;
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
        // the hottest go from the stage into slots of the card's coldest whose products are queued (this stream keeps the order);
        // then RAM takes the next ones from the file, planned anew because the experts gone to the card count as held twice
        // lab: LAB_COLDEST=N: a new expert takes the place of the coldest that card and RAM hold together. As it was, the hottest went to the card and what left the card was gone, however cold RAM's own were: 40% more reads
        // for the prompts of an agent. Then up to N experts of a layer that RAM holds change places with much colder ones of the card, so that the reply finds the hot ones there
        static const int coldest = [] { const char* v = std::getenv("LAB_COLDEST"); return v != nullptr ? std::atoi(v) : -1; }();
        if (heat && coldest >= 0) {
            std::vector<uint8_t> free((size_t) g_.n_expert);
            moved.resize((size_t) g_.n_expert);
            for (int e = 0; e < g_.n_expert; ++e) free[(size_t) e] = !stays[(size_t) e] && !moved[(size_t) e] && (passed[(size_t) e] || by[(size_t) e].empty());
            const auto hot = [&](int q) { return tier_->heat_of(tl, used[b0 + (size_t) q]); };
            std::sort(from_file.begin(), from_file.end(), [&](int a, int b) { return hot(a) != hot(b) ? hot(a) > hot(b) : a < b; });
            // The order of the copies: what leaves the card goes over back_, behind this group's copies to the card (they read the RAM places that are given up) and behind the products and slot copies
            // queued so far; a slot is written again on the products' stream once its bytes have left.
            struct Copy {
                uint8_t* to;
                const uint8_t* from;
            };
            std::vector<Copy> fresh, slots_in, out, in;
            for (int q : from_file) {
                const core::ExpertTier::Coldest c = tier_->heat_coldest(tl, free, false);
                if (c.expert < 0) break;
                if (!c.twice && hot(q) <= c.heat + 0.5f) continue;
                const int e = used[b0 + (size_t) q];
                if (c.on_card) slots_in.push_back({tier_->heat_take_card(tl, e, c.expert), destination(q)});
                else fresh.push_back({tier_->heat_take(tl, e, c.expert), destination(q)});
                moved[(size_t) e] = 1, free[(size_t) e] = 0;   // its bytes are on their way
            }
            std::vector<int> ram;
            for (int q = 0; q < nb && swaps < coldest; ++q)
                if (const core::ExpertTier::Source src = tier_->locate(tl, used[b0 + (size_t) q]); !src.dev && src.pinned && std::find(from_file.begin(), from_file.end(), q) == from_file.end()) ram.push_back(q);
            std::sort(ram.begin(), ram.end(), [&](int a, int b) { return hot(a) != hot(b) ? hot(a) > hot(b) : a < b; });
            for (int q : ram) {
                if (swaps >= coldest) break;
                const core::ExpertTier::Coldest c = tier_->heat_coldest(tl, free, true);
                if (c.expert < 0 || hot(q) <= 1.5f * c.heat + 4.0f) break;
                uint8_t *slot = nullptr, *place = nullptr;
                const int e = used[b0 + (size_t) q];
                if (!tier_->heat_swap(tl, e, c.expert, slot, place)) continue;
                ++swaps;
                moved[(size_t) c.expert] = moved[(size_t) e] = 1, free[(size_t) c.expert] = free[(size_t) e] = 0;
                out.push_back({place, slot}), in.push_back({slot, destination(q)});
            }
            const auto copy_all = [&](const std::vector<Copy>& v, cudaMemcpyKind kind, cudaStream_t on) {
                for (const Copy& c : v)
                    if (!stage_ok(cudaMemcpyAsync(c.to, c.from, L.bytes, kind, on), err)) return false;
                return true;
            };
            if (!copy_all(slots_in, cudaMemcpyDeviceToDevice, st)) return false;
            if (!fresh.empty() || !out.empty()) {
                if (!stage_ok(cudaEventRecord(in_ev_, st), err) || !stage_ok(cudaStreamWaitEvent(back_, in_ev_, 0), err) || !stage_ok(cudaStreamWaitEvent(back_, B.copied, 0), err)) return false;
                if (!copy_all(out, cudaMemcpyDeviceToHost, back_) || !stage_ok(cudaEventRecord(out_ev_, back_), err)) return false;
                if (!copy_all(fresh, cudaMemcpyDeviceToHost, back_) || !stage_ok(cudaEventRecord(B.back, back_), err)) return false;
                if (!out.empty() && (!stage_ok(cudaStreamWaitEvent(st, out_ev_, 0), err) || !copy_all(in, cudaMemcpyDeviceToDevice, st))) return false;
            }
        } else {
        if (!card_in.empty())
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                if (std::find(card_in.begin(), card_in.end(), e) == card_in.end()) continue;
                const auto o = std::find_if(card_out.begin(), card_out.end(), [&](int32_t v) { return v >= 0 && (passed[(size_t) v] || by[(size_t) v].empty()); });
                if (o == card_out.end()) break;
                uint8_t* const to = tier_->heat_take_card(tl, e, *o);
                *o = -1;
                if (!stage_ok(cudaMemcpyAsync(to, destination(q), L.bytes, cudaMemcpyDeviceToDevice, st), err)) return false;
            }
        if (heat && !from_file.empty()) tier_->heat_plan(tl, heat_in, heat_out);
        if (heat && !from_file.empty() && !heat_in.empty())
            for (int q : from_file) {
                const int e = used[b0 + (size_t) q];
                if (std::find(heat_in.begin(), heat_in.end(), e) == heat_in.end()) continue;
                const auto o = std::find_if(heat_out.begin(), heat_out.end(), [&](int32_t v) { return v >= 0 && !stays[(size_t) v] && (passed[(size_t) v] || by[(size_t) v].empty()); });
                if (o == heat_out.end()) break;
                uint8_t* const to = tier_->heat_take(tl, e, *o);
                *o = -1;
                if (!stage_ok(cudaMemcpyAsync(to, destination(q), L.bytes, cudaMemcpyDeviceToHost, copy_), err)) return false;
            }
        }
        if (!stage_ok(cudaEventRecord(B.done, st), err)) return false;
        b0 += (size_t) nb;
        pos += rows;
    }
    if (!files_.experts.empty() && !stage_ok(cudaEventRecord(ring_free_, copy_), err)) return false;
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
        ops_.adapt_chunk(il, At::Gate, x + (size_t) t0 * n, sg, nc, stream);
        ops_.adapt_chunk(il, At::Up, x + (size_t) t0 * n, su, nc, stream);
        mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
        dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        if (ops_.adapts_chunk(il, At::Down)) {   // the hidden rows in FP32, behind gate and up (gu_ holds a launch's expert rows)
            float* h = su + (size_t) kSharedRows * nf;
            kernels::swiglu_clamped(sg, su, g_.clamp_shexp[(size_t) il], h, nc, nf, nf, stream);
            ops_.adapt_chunk(il, At::Down, h, out + (size_t) t0 * n, nc, stream);
        }
        ops_.adapt_chunk(il, At::DownAfter, out + (size_t) t0 * n, out + (size_t) t0 * n, nc, stream);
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
