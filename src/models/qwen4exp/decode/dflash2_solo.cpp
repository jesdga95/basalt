// src/models/qwen4exp/decode/dflash2_solo.cpp - the DFlash2 drafter's solo draft: one captured graph a session, else its
// parts between the attention calls as graphs, else its kernels one by one; and its readback.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/sync_yield.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "mapped_wait.hpp"

#include <algorithm>
#include <atomic>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {

// The whole draft with its tokens, positions and draw read from mapped memory as it runs: the anchor and the mask rows, every
// layer, the head's candidates and the path through them, then the drafts, their chances and the number the host waits for.
cudaError_t Dflash2Drafter::emit_solo(int sess, cudaStream_t s) {
    const int B = c_.block;
    const int32_t* pos3 = tok_ + B;
    const kernels::PdlScope pdl(true, true);
    {
        kernels::MappedSegs sg;
        sg.add(tok_, m_solo_->meta, (int64_t) 4 * B);
        kernels::copy_i32_segs_from_mapped(sg, s);
    }
    kernels::copy_bytes_from_mapped(d_solo_draw_, &m_solo_->draw, sizeof(kernels::CandidateDraw), s);
    native_embed()->gather_dev(tok_, 1, x_, s);
    // The first ungraphed draft already gathered the mask rows. Only the anchor changes.
    const auto copy = cudaMemcpyAsync(x_ + n_embd_, mask_x_, (size_t) (B - 1) * n_embd_ * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s);
    if (copy != cudaSuccess) return copy;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    for (int l = 0; l < c_.layers; ++l) {
        pre_attn(l, s, l > 0);
        const Layer& D = L_[(size_t) l];
        const Ring& rg = rings_[(size_t) sess][(size_t) l];
        kernels::attn_qk_prepare(q_, kb_, vb_, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, c_.n_head, c_.n_kv, qo_, rg.k, rg.v, 0, s,
                                 c_.head_dim, false, cap_, pos3);
        kernels::GqaWindowSeg gs;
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
        post_attn(l, s);
    }
    head_pick(s, nullptr, d_solo_draw_);
    kernels::draft_finish_signal(solo_ids_, conf_, m_solo_->ids, m_solo_->conf, B - 1, &m_solo_->done, &m_solo_->seq, s);
    return cudaSuccess;
}

// Capture does not run the graph. The first regular draft still populates the mask and warms the kernels.
bool Dflash2Drafter::warm_solo_graph(cudaStream_t s, std::string& err) {
    cudaGraphExec_t exec = nullptr;
    return !graphs_ || !topk_scr_ || !has_rings(0) || solo_graph(0, s, exec, err);
}

// Session `sess`'s graph, captured at warmup or on first use; the least recently used session's
// goes when kMaxSoloGraphs are held.  Null: none, and the parts run.  False: the device failed.
bool Dflash2Drafter::solo_graph(int sess, cudaStream_t s, cudaGraphExec_t& exec, std::string& err) {
    exec = nullptr;
    auto it = std::find_if(solo_graphs_.begin(), solo_graphs_.end(), [&](const SoloGraph& g) { return g.sess == sess; });
    if (it != solo_graphs_.end()) {
        std::rotate(it, it + 1, solo_graphs_.end());   // the most recently used last
        exec = solo_graphs_.back().exec;
        return true;
    }
    if (solo_declined_) return true;
    if (solo_graphs_.size() < kMaxSoloGraphs) {
        const GraphRoom room = graph_room(true);
        if (!room.ok) {
            (void) cudaGetLastError();
            if (room.status != cudaSuccess) {
                basalt::log::warn("basalt dflash2", "session %d's draft graph skipped (gpu_mem_info failed: %s); its parts run",
                                  sess, cudaGetErrorString(room.status));
            } else {
                basalt::log::warn("basalt dflash2", "session %d's draft graph skipped (%zu MiB free, need %lld MiB); its parts run",
                                  sess, room.free_bytes >> 20, (long long) room.min_mib);
            }
            solo_declined_ = true;
            return true;
        }
    }
    if (!draft_ok(cudaStreamSynchronize(s), err)) return false;
    if (solo_graphs_.size() >= kMaxSoloGraphs) {
        if (solo_graphs_.front().exec != nullptr) cudaGraphExecDestroy(solo_graphs_.front().exec);
        solo_graphs_.erase(solo_graphs_.begin());
    }
    cudaError_t e = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal);
    if (e == cudaSuccess) {
        kernels::pdl_count() = 0;
        const cudaError_t emitted = emit_solo(sess, s);
        const long pdl_n = kernels::pdl_count();
        cudaGraph_t graph = nullptr;
        size_t nodes = 0;
        e = cudaStreamEndCapture(s, &graph);
        if (e == cudaSuccess) e = emitted;
        if (e == cudaSuccess) (void) cudaGraphGetNodes(graph, nullptr, &nodes);
        if (e == cudaSuccess) e = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        if (e == cudaSuccess) e = cudaGraphUpload(exec, s);
        if (graph != nullptr) cudaGraphDestroy(graph);
        if (e == cudaSuccess)
            basalt::log::info("basalt dflash2", "captured session %d's draft graph (%zu nodes, %ld PDL)", sess, nodes, pdl_n);
        else if (exec != nullptr) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
    }
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        basalt::log::warn("basalt dflash2", "session %d's draft graph failed to capture (%s); its parts run", sess, cudaGetErrorString(e));
    }
    if (!draft_ok(cudaStreamSynchronize(s), err)) {
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        exec = nullptr;
        return false;
    }
    solo_graphs_.push_back({sess, exec});
    return true;
}

// The draft as its session's graph; `launched` false: this one runs in parts (no graph, or a position it cannot take).
bool Dflash2Drafter::draft_graph(int sess, int32_t anchor, int64_t pos, cudaStream_t s, const kernels::CandidateDraw* draw_in,
                                 bool& launched, std::string& err) {
    const int B = c_.block;
    if (!graphs_ || !solo_warmed_ || !mask_x_set_ || topk_scr_ == nullptr || !graph_position_ok(sess, pos, B)) return true;
    cudaGraphExec_t exec = nullptr;
    if (!solo_graph(sess, s, exec, err)) return false;
    if (exec == nullptr) return true;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !send_vocab(&anchor, 1, s, err)) return false;
    for (int t = 0; t < B; ++t) {
        h_solo_->meta[t] = t == 0 ? anchor : c_.mask_id;
        int32_t* p3 = h_solo_->meta + B + 3 * t;
        p3[0] = p3[1] = p3[2] = (int32_t) (pos + t);
    }
    kernels::CandidateDraw draw;
    if (draw_in != nullptr && draw_in->temperature > 0.0f) {
        draw = *draw_in;
        bind_draw_bank(draw, nullptr, 0, B - 1, c_.top_k, q_ids_, q_p_);
    }
    if (B == 8 && c_.top_k == 16 && pair_weight_ && pairs_ && !draw.q_ids)
        draw.alternate = m_solo_->alt;
    h_solo_->draw = draw;
    if (++h_solo_->seq == 0u) ++h_solo_->seq;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    if (!draft_ok(cudaGraphLaunch(exec, s), err)) return false;
    solo_signalled_ = launched = true;
    return true;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    bool launched = false;
    if (!draft_graph(sess, anchor, pos, s, draw_in, launched, err)) return false;
    if (launched) {
        ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++rounds;
        return true;
    }
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
        native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        mask_x_set_ = true;
    }
    // the anchor, then 3 positions a row, in one copy (the mask rows' ids at tok_ + 1 are used once, above)
    if (!draft_ok(cudaMemcpyAsync(tok_, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s), err)) return false;
    const int32_t* pos3 = tok_ + 1;
    // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
    if (vocab_map_.on() && !send_vocab(&anchor, 1, s, err)) return false;
    if (!draft_ok(cudaMemcpyAsync(x_ + N, mask_x_, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s), err)) return false;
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
        // the wide layout, as the captured draft and a batch's: the same bits on every path
        kernels::gqa_window_attn_segs(qo_, c_.n_head, c_.n_kv, c_.head_dim, &gs, 1, att_scr_, att_cells_, nullptr, s, true,
                                      static_cast<uint16_t*>(act_));
    }
    // a sampled draft draws per request, so its head runs outside the graphs
    if (draw_in != nullptr && draw_in->temperature > 0.0f) part(c_.layers, s, draw_in);
    else run_part(c_.layers, s);
    if (!draft_ok(cudaMemcpyAsync(h_ids_, solo_ids_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
        !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
    if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Only a completed solo draft warms the kernels the graphs use.
    if (parts_.empty()) parts_.assign((size_t) c_.layers + 1, nullptr);
    solo_warmed_ = true;
    ++rounds;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    scratch_in_flight_ = false;
    const bool signalled = std::exchange(solo_signalled_, false);
    if (signalled) {
        const MappedWait w = wait_mapped_done(&h_solo_->done, h_solo_->seq, s);
        if (!draft_ok(w.error, err)) return false;
        if (w.missing) {
            err = "dflash2: a draft ended without its number (" + std::to_string(w.seen) + ", not " + std::to_string(h_solo_->seq) + ")";
            return false;
        }
    } else if (!draft_ok(basalt::core::sync_yield::stream_sync(s), err)) {
        return false;
    }
    const int n = std::min(drafts(), max_n);
    alt_ready_ = signalled && h_solo_->draw.alternate;
    std::copy_n(signalled ? h_solo_->ids : h_ids_, n, ids);
    std::copy_n(signalled ? h_solo_->conf : h_conf_, n, conf);
    out_n = n;
    return true;
}

}  // namespace basalt::core
