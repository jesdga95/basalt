// src/models/qwen4exp/decode/dflash2_solo.cpp - DFlash2 solo draft graph capture, launch, and mapped completion.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/compiler.hpp"
#include "mapped_wait.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <string>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

bool solo_draft_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("dflash2: draft: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace

void Dflash2Drafter::emit_solo_draft(int sess, cudaStream_t s) {
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    const int32_t* pos3 = tok_ + B;
    const kernels::PdlScope pdl(true, true);
    {
        kernels::MappedSegs sg;
        sg.add(tok_, m_solo_ctl_->meta, (int64_t) (4 * B));
        kernels::copy_i32_segs_from_mapped(sg, s);
    }
    kernels::copy_bytes_from_mapped(d_solo_draw_, &m_solo_ctl_->draw, sizeof(kernels::CandidateDraw), s);
    native_embed()->gather_dev(tok_, B, x_, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        pre_attn(l, s, l > 0);
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 0, s, c_.head_dim, false, cap_, pos3);
        kernels::GqaWindowSeg gs{};
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = 0;
        gs.T = B;
        gs.hi = B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = 0;
        gs.pos_dev = pos3;
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
        const float* next_norm = (l + 1 < c_.layers) ? L_[(size_t) (l + 1)].attn_norm : norm_;
        const int next_norm_row0 = (l + 1 < c_.layers) ? 0 : 1;
        post_attn(l, s, next_norm, next_norm_row0);
    }
    // rows 1 .. B - 1 are already normed by the final layer's fused post_attn epilogue
    // The solo window policy uses confidence conditional on the candidates.
    kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, vocab_map_.map(),
                            vocab_map_.on() ? vocab_map_.rows() : n_vocab_, lp_, kernels::kLogprobStride, topk_scr_, s, false);
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, solo_ids_, conf_,
                            kernels::CandidateDraw{}, s, nullptr, nullptr, pairs_, {col_of_, pred_all_, succ_all_},
                            d_solo_draw_, false);
    kernels::dflash2_finish_signal(solo_ids_, conf_, m_ids_, m_conf_, D1, m_take_done_, &m_solo_ctl_->take_seq, s);
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    solo_graph_in_flight_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    bool pos_ok = pos >= 0 && pos + B <= INT_MAX && B <= Dflash2Config::kMaxBlock && topk_scr_ != nullptr &&
                  h_solo_ctl_ != nullptr && h_take_done_ != nullptr && d_solo_draw_ != nullptr;
    if (pos_ok) {
        std::lock_guard<std::mutex> guard(from_mu_);
        if (from_[(size_t) sess] > 0 && pos - c_.window < from_[(size_t) sess]) pos_ok = false;
    }
    if (graphs_ && pos_ok && solo_warmed_) {
        SoloGraph* sg = nullptr;
        for (size_t i = 0; i < solo_graphs_.size(); ++i) {
            if (solo_graphs_[i].sess == sess) {
                if (i + 1 < solo_graphs_.size())
                    std::rotate(solo_graphs_.begin() + (ptrdiff_t) i, solo_graphs_.begin() + (ptrdiff_t) (i + 1),
                                solo_graphs_.end());
                sg = &solo_graphs_.back();
                break;
            }
        }
        if (sg == nullptr && !solo_vram_declined_) {
            if (solo_graphs_.size() < kMaxSoloGraphs) {
                if (vram_allows_graph()) {
                    solo_graphs_.push_back(SoloGraph{sess, nullptr, false});
                    sg = &solo_graphs_.back();
                } else {
                    solo_vram_declined_ = true;
                }
            } else {
                // Retire the idle LRU solo graph so >16 solo sessions keep single-graph launches without growing VRAM.
                if (!solo_draft_ok(cudaStreamSynchronize(s), err)) {
                    batch_failed_ = true;
                    return false;
                }
                if (solo_graphs_.front().exec != nullptr) cudaGraphExecDestroy(solo_graphs_.front().exec);
                solo_graphs_.erase(solo_graphs_.begin());
                solo_graphs_.push_back(SoloGraph{sess, nullptr, false});
                sg = &solo_graphs_.back();
            }
        }
        if (sg != nullptr && sg->exec == nullptr && !sg->tried) {
            sg->tried = true;
            if (!solo_draft_ok(cudaStreamSynchronize(s), err)) {
                batch_failed_ = true;
                return false;
            }
            const cudaError_t bc = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
            if (bc == cudaSuccess) {
                emit_solo_draft(sess, s);
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(s, &graph);
                cudaGraphExec_t exec = nullptr;
                const cudaError_t ie =
                    (ce == cudaSuccess && graph != nullptr) ? cudaGraphInstantiateWithFlags(&exec, graph, 0) : cudaSuccess;
                const cudaError_t ue =
                    (ce == cudaSuccess && graph != nullptr && ie == cudaSuccess) ? cudaGraphUpload(exec, s) : cudaSuccess;
                const cudaError_t se = (ce == cudaSuccess && graph != nullptr && ie == cudaSuccess && ue == cudaSuccess)
                                           ? cudaStreamSynchronize(s)
                                           : cudaSuccess;
                if (ce == cudaSuccess && graph != nullptr && ie == cudaSuccess && ue == cudaSuccess && se == cudaSuccess) {
                    sg->exec = exec;
                } else {
                    const cudaError_t cap_err = ce != cudaSuccess   ? ce
                                                : ie != cudaSuccess ? ie
                                                : ue != cudaSuccess ? ue
                                                : se != cudaSuccess ? se
                                                                    : cudaGetLastError();
                    (void) cudaGetLastError();
                    if (exec != nullptr) cudaGraphExecDestroy(exec);
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    graph = nullptr;
                    if (!solo_draft_ok(se != cudaSuccess ? se : cudaStreamSynchronize(s), err)) {
                        batch_failed_ = true;
                        return false;
                    }
                    basalt::log::warn("basalt dflash2",
                                      "solo draft graph capture failed for session %d (%s); falling back to eager",
                                      sess, cudaGetErrorString(cap_err));
                }
                if (graph != nullptr) cudaGraphDestroy(graph);
            } else {
                (void) cudaGetLastError();
                if (!solo_draft_ok(cudaStreamSynchronize(s), err)) {
                    batch_failed_ = true;
                    return false;
                }
                basalt::log::warn("basalt dflash2",
                                  "solo draft graph begin capture failed for session %d (%s); falling back to eager",
                                  sess, cudaGetErrorString(bc));
            }
        }
        if (sg != nullptr && sg->exec != nullptr) {
            if (vocab_map_.on()) {
                Dflash2CtxRows::Upload cu;
                if (!vocab_map_.send(&anchor, 1, s, "dflash2", err, &cu)) return false;
                sync_selector_ctx(cu, s);
            }
            for (int t = 0; t < B; ++t) {
                h_solo_ctl_->meta[t] = t == 0 ? anchor : c_.mask_id;
                int32_t* p3 = h_solo_ctl_->meta + B + 3 * t;
                p3[0] = p3[1] = p3[2] = (int32_t) (pos + t);
            }
            kernels::CandidateDraw draw{};
            if (draw_in != nullptr && draw_in->temperature > 0.0f) {
                draw = *draw_in;
                bind_draw_bank(draw, nullptr, 0, D1, c_.top_k, q_ids_, q_p_);
            }
            h_solo_ctl_->draw = draw;
            uint32_t want = ++take_seq_;
            if (want == 0u) want = ++take_seq_;
            h_solo_ctl_->take_seq = want;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            const cudaError_t le = cudaGraphLaunch(sg->exec, s);
            if (le != cudaSuccess) {
                cudaGraphExecDestroy(sg->exec);
                sg->exec = nullptr;
                batch_failed_ = true;
                return solo_draft_ok(le, err);
            }
            const cudaError_t qe = cudaStreamQuery(s);
            if (qe != cudaSuccess && qe != cudaErrorNotReady) {
                batch_failed_ = true;
                return solo_draft_ok(qe, err);
            }
            solo_graph_in_flight_ = true;
            take_want_seq_ = want;
            ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            ++rounds;
            return true;
        }
    }
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!solo_draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err))
            return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    if (!solo_draft_ok(cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s), err))
        return false;
    const int32_t* pos3 = tok_ + 1;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on()) {
        Dflash2CtxRows::Upload cu;
        if (!vocab_map_.send(&anchor, 1, s, "dflash2", err, &cu)) return false;
        sync_selector_ctx(cu, s);
    }
    if (!solo_draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s), err))
        return false;
    // the first draft runs its kernels directly, so every kernel has run once before a capture
    if (parts_.empty() && rounds > 0) parts_.assign((size_t) c_.layers + 1, nullptr);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        run_part(l, s);
        // attention, between the convolution's two halves: the session's rings and the position, so outside the graphs
        const kernels::PdlScope pdl(true, true);
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v,
                                 pos, s, c_.head_dim, false, cap_);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = pos;
        gs.T = B;
        gs.hi = pos + B;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        { std::lock_guard<std::mutex> guard(from_mu_); gs.min_pos = std::min(from_[(size_t) sess], pos); }
        // wide (NTL=2) matches draft_batch bitwise, avoids the 512-CTA tail wave and quarters split-KV scratch
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
    }
    // a sampled draft draws per request, so its head runs outside the graphs
    if (draw_in != nullptr && draw_in->temperature > 0.0f) part(c_.layers, s, draw_in);
    else run_part(c_.layers, s);
    if (!solo_draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !solo_draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err))
        return false;
    solo_warmed_ = true;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    if (solo_graph_in_flight_ && h_take_done_ != nullptr) {
        const MappedWaitResult wr = wait_mapped_done(h_take_done_, take_want_seq_, s, true);
        if (!solo_draft_ok(wr.cuda_err, err)) return false;
        if (wr.missing_seq) {
            err = "dflash2: mapped completion sequence missing (got " + std::to_string(wr.observed) + ", want " +
                  std::to_string(take_want_seq_) + ")";
            return false;
        }
        solo_graph_in_flight_ = false;
        scratch_in_flight_ = false;
    } else {
        if (!solo_draft_ok(cudaStreamSynchronize(s), err)) return false;
        scratch_in_flight_ = false;
    }
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    out_n = n;
    return true;
}

}  // namespace basalt::core
