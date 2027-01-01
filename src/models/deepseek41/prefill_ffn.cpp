// src/models/deepseek41/prefill_ffn.cpp - PrefillFfnImpl setup, the routed and shared experts' main path and the dense matvec.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/lab_clock.hpp"
#include "models/deepseek41/prefill_ffn_internal.hpp"
#include "models/deepseek41/prefill_ffn_lab.hpp"
#include "basalt/core/gpu_mem_info.hpp"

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

#include "prefill_ffn_init.inc"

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
        if (!peer_windows_ && !has_stq_ && tier_ && reads_ahead(T) && !chunk_all_vram_iq(T)) {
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
    const bool ed = ops_ && ops_->adapts_chunk(il, At::ExpertDown);
    if (!layer_is_exl3(el) && il == tier_lo_ && !ahead_primed_) {
        if (!stage_ok(stop_prefetch(), err)) return false;
        ahead_ = false;
        if (!ed && !peer_windows_ && !has_stq_ && tier_ && reads_ahead(T) && !chunk_all_vram_iq(T))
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
    const bool heat = tier_ && !peer_windows_ && core::ExpertTier::prompt_heat() > 0.0;
    std::vector<int32_t> heat_in, heat_out, card_in, card_out;
    if (heat) {
        tier_->heat_add(il - tier_lo_, h_ids_, T, K);
        tier_->heat_plan_card(il - tier_lo_, card_in, card_out);
    }
    if (!peer_windows_ && !lab_skip(il, T, w, staged, by, used, map_h, st, err)) return false;
    // The reads of all the layer's file experts start now, in launch order: the drive works while the launches run.
    // lab: LAB_NEXT's reads have the ring to themselves, and an order that changes below starts them there.
    LayerFiles files;
    const bool rolling = tier_ && !peer_windows_ && next_ready(el), reorders = !peer_windows_ && ((lab_tiles() > 0 && tier_) || (up_layer_ == il && !up_.empty()));
    const auto start_layer = [&] {
        std::copy_if(used.begin(), used.end(), std::back_inserter(files.experts),
                     [&](int e) { return !(primed && primed_[e]) && in_file(tl, e); });
        return files.experts.empty() || start_files(files, tl, err);
    };
    if (!rolling && !reorders && !start_layer()) return false;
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
    // lab: the CPU and the other card read the places of the experts they compute until the layer's end: those stay
    std::vector<uint8_t> stays(heat ? (size_t) g_.n_expert : 0, 0);
    if (heat) {
        for (int e = 0; e < g_.n_expert; ++e) stays[(size_t) e] = !by[(size_t) e].empty();
        for (int e : used) stays[(size_t) e] = 0;
    }

    const bool ups = up_layer_ == il && !up_.empty();
    if (!peer_windows_) lab_order(il, by, used);
    std::vector<uint8_t> passed((size_t) g_.n_expert, 0);   // the experts of the groups so far
    if (!rolling && reorders && !start_layer()) return false;
    next_need(il, used);
    pc.lap(pc.plan, lap);
    const bool use_iq = !ed && iq_layer(el);
    const bool zero_copy = use_iq || direct_weights(el, g_);
    const bool early = il == early_layer_;
    early_layer_ = -1;
    if ((size_t) tl < recent_.size())
        recent_[(size_t) tl].assign(used.begin(),
                                    used.begin() + std::min<size_t>(used.size(), prefillp::EarlyExperts::kSlots));
    const uint64_t first = launch_;
    const size_t stride = staged_stride(el);

    // lab: LAB_TILES=2: the IQ1_S kernels read an expert where it lies, so only those that are copied to the card count against the stage's places
    const bool tiled = tiles_on_ && !ed && !peer_windows_ && !use_iq && zero_copy && tier_ && prefill::iq1s::fits(el.gu_type, 2 * (int64_t) g_.n_ff_exp, g_.n_embd);
    const bool tiled_down = tiled && prefill::iq1s::fits(el.d_type, g_.n_embd, g_.n_ff_exp);
    const bool wide = tiled && !early;
    if (!used.empty()) {
        if (use_iq) iq::quantize_act(x, T, g_.n_embd, xq_tok_, st);
        else mmq::quantize(x, nullptr, xq_tok_, tiled ? prefill::iq1s::kRowsType : el.gu_type, g_.n_embd, g_.n_embd, T, st);
    }
    int swaps = 0;   // lab: LAB_COLDEST
    std::vector<uint8_t> moved;   // lab: experts that a swap has just sent to RAM: their bytes are on their way on another stream than the file experts', so their places stay until the layer's end
    // pos counts only local routes, in launch order.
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
            } else if (src.peer) {
                // A peer-resident expert reaches here only on the adapted path, which runs no peer
                // share: stage its blob like a local expert's (the file sequence was planned without
                // it, so it must not fall through to take_file). The main card holds every expert's
                // routed factors, so the adapted lump runs here as for a local expert. The source
                // sits on the peer card, so it is copied peer-to-device like the STQ prefill: a
                // plain device-to-device copy is only defined within one device (or a P2P-enabled
                // pair) and fails on other topologies.
                auto* peer = tier_ ? tier_->peer_for(tl) : nullptr;
                if (!peer) {
                    err = "deepseek41: peer-resident expert has no peer card to stage it from";
                    return false;
                }
                if (!stage_ok(cudaMemcpyPeerAsync(dst, device_, src.peer, peer->device(), L.bytes, copy_), err))
                    return false;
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
                if (!split) map_h[(size_t) p] = (int32_t) (pos + tok_n);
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
            iq::down(geo, nb, rows, B.w_gu, iq_scr_, gu_, down_rows + (size_t) pos * g_.n_embd, nullptr, st);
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
                tiles_.product(el.d_type, B.w_dn, plan, B.plan, g_.n_embd, g_.n_ff_exp, xq2_, down_rows + pos * g_.n_embd, g_.n_embd, st);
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
                d.dst = down_rows;
                d.ld_dst = g_.n_embd;
                ctx_.run(d, st);
            }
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
    if (split) {
        weighted_sum_tokens(rows_, map_, w, split, K, g_.n_embd, out, st, leading.peer_acc);
        weighted_sum_tokens(rows_, map_ + split * K, w + split * K, T - split, K, g_.n_embd,
                            out + (size_t) split * g_.n_embd, st, share.peer_acc);
        if (!stage_ok(cudaEventRecord(h_done_[buf], st), err)) return false;
        return stage_next(il, err);
    }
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
                                             int card, bool peer_windows) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<PrefillFfnImpl>(model, ops, max_tokens, card);
    if (!p->init(err, peer_windows)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
