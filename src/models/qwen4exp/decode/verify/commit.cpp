#include "common.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <algorithm>
#include <atomic>
#include <exception>
#include <string>

namespace basalt::core {
using namespace verify_detail;

namespace verify_detail {
bool g_commit_async = false;   // see Verifier::set_commit_async
}

basalt::kernels::GdnCommitLayers Verifier::commit_gdn_layer(int64_t gdn_index) const {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    GdnCommitLayers ga;
    ga.state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    ga.h = h_L_ + (size_t) gdn_index * MT * C; ga.qkv = qkv_L_ + (size_t) gdn_index * MT * C;
    ga.gate = gate_L_ + (size_t) gdn_index * MT * HV; ga.beta = beta_L_ + (size_t) gdn_index * MT * HV;
    ga.state_stride = gdn_floats; ga.h_stride = (size_t) MT * C; ga.gb_stride = (size_t) MT * HV;
    ga.C = (int) C; ga.h_k = (int) g.ssm_k_heads; ga.h_v = (int) HV; ga.n_keep = commit_;
    ga.in_place = commit_ + 2 + MT + gdn_index;
    ga.n_layers = 1;
    return ga;
}

// the stage's GDN layers from its first (only that one when the later ones are lazy)
basalt::kernels::GdnCommitLayers Verifier::commit_gdn_args() const {
    const ModelGeometry& g = *g_;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < lb_; ++l) gdn_index += is_qsa_layer(g, l) ? 0 : 1;
    basalt::kernels::GdnCommitLayers ga = commit_gdn_layer(gdn_index);
    ga.n_layers = 0;
    for (int64_t l = lb_; l < le_; ++l) ga.n_layers += is_qsa_layer(g, l) ? 0 : 1;
    ga.n_layers += (int) loop_extra_gdn(g, lp_, lb_, le_);   // the looped adapter's slots follow the base rows
    if (lazy_on()) ga.n_layers = std::min(ga.n_layers, 1);
    return ga;
}

bool Verifier::finisher_on() const {
    return g_commit_async && next_ == nullptr && lb_ == 0 && le_ >= g_->n_layers && commit_ctl_ != nullptr &&
           fin_blocks_ > 0;
}

bool Verifier::lazy_on() const {
    // main's tail_on() replaces the old `dm_ != nullptr` check; `!loop_` is the looped adapter's
    // own guard: a looping run commits its layers pass by pass, so the finisher form that claims
    // every layer of a window in one launch does not apply to it.
    return finisher_on() && !prof_on_ && tail_on() && gs_nk0_ == 0 && lz_s_ != nullptr && !loop_;
}

bool Verifier::settle_commit(std::string& err) {
    if (!wait_commit(err)) return false;   // the commit's graph and its lazy layers, in the form they were launched in
    if (!finisher_on()) return true;       // (no window claims from the epoch's counters)
    const OnDevice on_device(device_);
    try {
        // the finisher a window of the same graphs would have started with: nothing is left to claim, it marks the epoch
        basalt::kernels::gdn_commit_finish(commit_gdn_args(), commit_ctl_, cs_, fin_blocks_, last_keep_,
                                           "gdn_commit_finish@settle_commit");
    } catch (const std::exception& e) {
        err = std::string("verify: settling the commit: ") + e.what();
        return false;
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: settling the commit: ") + cudaGetErrorString(se); return false; }
    // the epoch's begin kernel left the lazy claims at zero when its commit took every layer itself
    if (!basalt::kernels::gdn_commit_lazy_none(commit_ctl_)) { err = "verify: settling the commit: the lazy claims"; return false; }
    return true;
}

// the stage's GDN layers after its first, the lazy ones
basalt::kernels::GdnCommitLayers Verifier::commit_gdn_lazy_args() const {
    const ModelGeometry& g = *g_;
    int64_t gdn_index = 0, n = 0;
    for (int64_t l = 0; l < lb_; ++l) gdn_index += is_qsa_layer(g, l) ? 0 : 1;
    for (int64_t l = lb_; l < le_; ++l) n += is_qsa_layer(g, l) ? 0 : 1;
    basalt::kernels::GdnCommitLayers ga = commit_gdn_layer(gdn_index + 1);
    ga.n_layers = (int) std::max<int64_t>(n - 1, 0);
    return ga;
}

// every lazy layer the last commit still owes, on the commit's stream (what a window already took is done)
void Verifier::apply_lazy() {
    if (!lz_pending_) return;
    lz_pending_ = false;
    const basalt::kernels::GdnCommitLayers la = commit_gdn_lazy_args();
    basalt::kernels::gdn_commit_lazy(la, commit_ctl_, la.n_layers, nullptr, 0, cm_, fin_blocks_, nullptr, last_keep_);
    cudaEventRecord(commit_done_, cm_);
    commit_pending_ = true;
}

bool Verifier::commit_begun() const {
    const Clock::time_point t0 = Clock::now();
    while (*(volatile uint32_t*) h_pend_ != commit_epoch_) {
        if (ms_since(t0) > 0.5) return false;
    }
    return true;
}

void Verifier::order_after_commit(bool solo) {
    if (!solo) apply_lazy();
    if (commit_pending_) cudaStreamWaitEvent(cs_, commit_done_, 0);
}

// The commit on its own stream: the epoch's counters, the indexer and PLE commits, then the GDN items from `kCommitBlocks`
// blocks that claim them one at a time (the next window's finisher claims what is left).
bool Verifier::capture_commit_bucket(int b, std::string& err) {
    cudaGraphExec_t& exec_c = commit_exec_[lazy_on() ? 1 : 0][b];
    bool& stale_c = stale_commit_[lazy_on() ? 1 : 0][b];
    if (exec_c != nullptr && !stale_c) return true;
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t ID = g.idx_key_dim, MT = max_t_;
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * ple_hc_dim();
    if (cudaStreamBeginCapture(cm_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        if (prof_on_) gpu_stamp(prof_, (int) (g.n_layers * kProfPer + 3), cm_);
        const int64_t nG = g.n_gdn_layers() + loop_extra_gdn(g, lp_, lb_, le_);
        copy_i32_from_mapped(commit_, m_commit_, 2 + MT + nG, cm_);
        gdn_commit_begin(commit_ctl_, m_commit_ + 2 + MT + nG, m_pend_, cm_);
        {   // every QSA step's indexer appends in launches of up to kQsaCommitMaxLayers, every GDN slot's replay in one
            const GdnCommitLayers ga = commit_gdn_args();
            QsaCommitLayers qa;
            qa.pos = commit_ + 2; qa.epsilon = EPS; qa.n_tok = (int) MT;
            // the kept rows rotate as the window's appends did (pos_ holds them until the next window, after this graph)
            qa.rope_pos = pos_ + MT * g.n_head; qa.rope_stride = (int) g.n_head_kv;
            for (const LoopStep& stp : steps_) {
                if (stp.qsa_slot < 0) continue;
                const LayerView v(*wt_, stp.layer);
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                if (qa.n_layers == kQsaCommitMaxLayers) {
                    native_qsa_indexer_commit_layers(qa, s, rope_scaling(), cm_);
                    qa.n_layers = 0;
                }
                const QsaState& st = ss.qsa_states[stp.qsa_slot];
                QsaCommitLayer& q = qa.layer[qa.n_layers++];
                q.raw = idx_raw_L_ + (size_t) (stp.qsa_slot * MT) * ID;
                q.tail_snap = tail_snap_ + (size_t) stp.qsa_slot * TS;
                q.gamma = (const float*) wikn->data;
                q.tail = st.idx_tail; q.dead = st.idx_dead; q.pooled = st.idx_pooled; q.block_pos = st.idx_block_pos;
                q.max_cells = (int) st.max_cells; q.pooled_stride = (int) st.idx_pooled_stride;
            }
            if (ok) native_qsa_indexer_commit_layers(qa, s, rope_scaling(), cm_);
            if (ok && ss.ple.ready() && ple_stage()) copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cm_);
            if (ok) gdn_commit_layers_dyn(ga, commit_ctl_, cm_, ar_on() ? kCommitBlocksResident : kCommitBlocks,
                                          b == 0 ? 8 : (b == 1 ? basalt::kernels::kSegMaxT : basalt::kernels::kVerifySegMaxT));
        }
        if (prof_on_) gpu_stamp(prof_, (int) (g.n_layers * kProfPer + 4), cm_);
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cm_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || !place_graph(exec_c, stale_c, graph, 0)) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphDestroy(graph);
    return true;
}

// Every bucket this window can commit into: a commit keeps at most T rows, so its bucket is one of those up to T's
// (the kept rows are not known before the window runs; capture the lower buckets too, else a rejected draft launches
// a null or stale graph).
bool Verifier::capture_commit(int T, std::string& err) {
    for (int b = 0, last = commit_bucket(T); b <= last; ++b)
        if (!capture_commit_bucket(b, err)) return false;
    return true;
}

void Verifier::set_commit_async(bool on) { g_commit_async = on; }

// a one-row solo window keeps its row, and the window already wrote what the commit graph would: every GDN layer's
// state and conv history in place (the mid chain), the indexer appends (on the live tail, as the commit's restore and
// re-append would) and the PLE history (the window's last row)
bool Verifier::commit_in_window() const {
    if (last_t_ != 1 || last_batch_ || in_place_run_ < 0 || lazy_on() || gs_split_ || gs_commit_pending_) return false;
    const std::vector<uint8_t>& ip = in_place_[in_place_run_];
    for (const LoopStep& stp : steps_) {
        if (stp.gdn_slot < 0) continue;
        if ((size_t) stp.gdn_slot >= ip.size() || ip[(size_t) stp.gdn_slot] == 0) return false;
    }
    return true;
}

void Verifier::stage_commit(int n_keep) {
    const int64_t nG = g_->n_gdn_layers() + loop_extra_gdn(*g_, lp_, lb_, le_);
    h_commit_[0] = n_keep;
    h_commit_[1] = n_keep - 1;
    for (int t = 0; t < max_t_; ++t) h_commit_[2 + t] = t < n_keep ? (int32_t) (last_pos0_ + t) : -1;
    for (int64_t i = 0; i < nG; ++i)
        h_commit_[2 + max_t_ + i] = in_place_run_ >= 0 && (size_t) i < in_place_[in_place_run_].size() ? in_place_[in_place_run_][(size_t) i] : 0;
    if (++commit_epoch_ == 0) ++commit_epoch_;
    h_commit_[2 + max_t_ + nG] = (int32_t) commit_epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

bool Verifier::commit_defer(int n_keep, std::string& err) {
    if (!commit_flush(err) || !commit(n_keep, err, 2)) return false;
    commit_deferred_ = n_keep;
    // the commit follows the window, not the drafts queued behind it on cs_: its graph runs beside them
    if (cudaEventRecord(ev_commit_go_, cs_) != cudaSuccess) { err = "verify: commit event failed"; return false; }
    go_recorded_ = true;
    return true;
}

bool Verifier::commit_flush(std::string& err) {
    if (commit_deferred_ == 0) return true;
    const int n_keep = commit_deferred_;
    commit_deferred_ = 0;
    return commit(n_keep, err, 1);
}

bool Verifier::commit_early(std::string& err) {
    static const bool on = basalt::core::exp_flag("commit_early", 0) != 0;
    // the previous epoch's graph has read h_commit_ once its begin kernel ran (h_pend_)
    if (!on || early_ || last_batch_ || last_t_ != 1 || next_ != nullptr || tp_peer_ != nullptr || !g_commit_async || gs_split_ ||
        commit_deferred_ != 0 || commit_exec_[lazy_on() ? 1 : 0][0] == nullptr || stale_commit_[lazy_on() ? 1 : 0][0] ||
        !commit_begun())
        return true;
    if (!commit(1, err, 1)) return false;
    early_ = true;
    return true;
}

bool Verifier::can_fork(int T, int64_t pos) const {
    if (!fork_offsets(T) || !fork_ready_[T] || !exec_[T] || stale_[T] || T > solo_max_t() ||
        !ss_ || ss_->adapter >= 0 || prof_on_ || phase_.active() || T > mid_max_t_ || ple_dev_ ||
        !ss_->ple.ready() || !ple_stage() || !hist_snap_ || g_->ssm_v_heads != 32 ||
        g_->n_qsa_layers() > basalt::kernels::kQsaCommitMaxLayers ||
        next_ || tp_sync_ || lb_ != 0 || le_ < g_->n_layers || !head_sampling_ || staged_ ||
        !head_ || !head_->i8p() || !head_mixed_ || !head_logits_ || head_from_ != 0) return false;
    const auto s = shapes_of(*g_);
    if (pos < 0 || pos + T > s.idx_top_k || s.n_head != s.n_head_kv * 8) return false;
    for (int i = 0; i < g_->n_qsa_layers(); ++i) {
        const auto& k = ss_->qsa_states[i];
        const bool ok_int8 = !k.kv_mode && !k.kv_rot && k.kv_int8 && k.k_q && k.v_q && k.k_scale && k.v_scale;
        const bool ok_fp4 = !k.kv_mode && k.kv_q4 && k.kv_fp4 && k.kv_rot && k.k_q4 && k.v_q4;
        if ((!ok_int8 && !ok_fp4) || k.kv_disk || k.kv_hybrid || k.kv_k8v5 || pos + T > k.max_cells || !k.page_table)
            return false;
    }
    return true;
}

// Move all state consumed by a subsequent prefix commit. The head can be
// rescored for logprobs or grammar masks, so move its inputs as well.
void Verifier::keep_fork(int src, int dst) {
    using namespace basalt::kernels;
    const auto& g = *g_;
    const auto s = shapes_of(g);
    ForkRows p{};
    static_assert(kQsaCommitMaxLayers == sizeof(p.pool) / sizeof(p.pool[0]));
    p.h = h_L_; p.qkv = qkv_L_; p.gate = gate_L_; p.beta = beta_L_;
    p.index = idx_raw_L_; p.history = hist_snap_; p.taps = df_taps_;
    p.channels = (int) g.ssm_conv_channels; p.heads = (int) g.ssm_v_heads; p.index_dim = (int) g.idx_key_dim;
    p.history_dim = NG_HIST * ple_hc_dim(); p.tap_dim = (int) df_ld_;
    p.layers = (int) g.n_gdn_layers(); p.qsa = (int) g.n_qsa_layers(); p.mt = max_t_;
    p.first = (int) last_pos0_; p.from = src; p.to = dst;
    p.page = (int) s.page_size; p.kv_heads = (int) s.n_head_kv; p.width = (int) s.head_dim;
    p.nvfp4_row_bytes = (p.qsa > 0 && ss_->qsa_states[0].kv_q4 && ss_->qsa_states[0].kv_fp4)
                            ? (int) kv_q4_bytes_per_head((int) s.head_dim)
                            : 0;
    for (int i = 0; i < p.qsa; ++i) {
        auto& r = ss_->qsa_states[i];
        p.pool[i] = {r.k_q, r.v_q, r.k_scale, r.v_scale, r.k_q4, r.v_q4, r.page_table};
    }
    p.mixed = head_mixed_;
    p.logits = head_logits_;
    p.dim = (int) g.n_embd;
    p.vocab = (int) n_vocab_;
    compact_fork(p, cs_);
    last_tokens_[dst] = last_tokens_[src];
    if (top_valid_) std::copy_n(h_top_ + src * kTopIds, kTopIds, h_top_ + dst * kTopIds);
}

bool Verifier::commit(int n_keep, std::string& err, int parts) {
    if (!commit_flush(err)) return false;
    const int orig_parts = parts;
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    last_keep_ = n_keep;   // the epoch's bound, for its finisher and its lazy layers
    const bool go_recorded = go_recorded_ && (parts & 1);
    if (parts & 1) go_recorded_ = false;
    if (early_ && (parts & 1)) {   // the device side went out behind the window (commit_early)
        early_ = false;
        if (n_keep != 1) { err = "verify: a one-row window keeps its row"; return false; }
        parts &= ~1;
    }
    const Clock::time_point t0 = Clock::now();
    if ((parts & 1) && commit_in_window()) {   // no commit graph and no epoch: the next window's finisher returns at once
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            commit_pending_ = true;
        }
        decode_gaps().mark(4);
    } else if (parts & 1) {
        if (gs_commit_pending_) {
            const OnDevice on(gs_dev_);
            gs_commit_pending_ = false;
            const cudaError_t pe = gs_commit_done_ != nullptr ? cudaEventSynchronize(gs_commit_done_) : cudaStreamSynchronize(dm_->ps);
            if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
        }
        stage_commit(n_keep);
        // after the window that produced the rows, on the commit's own stream
        if (!go_recorded) cudaEventRecord(ev_commit_go_, cs_);
        cudaStreamWaitEvent(cm_, ev_commit_go_, 0);
        decode_events().record(DecodeEvents::kCommitPre, cm_);
        const cudaError_t le = cudaGraphLaunch(commit_exec_[lazy_on() ? 1 : 0][commit_bucket(n_keep)], cm_);
        decode_events().record(DecodeEvents::kCommitPost, cm_);
        if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        if (gs_split_ && gs_live_) {   // the peer's heads, on its stream behind its window
            const OnDevice on(gs_dev_);
            gs_ca_.n_keep = h_commit_;
            basalt::kernels::gdn_commit_layers(gs_ca_, dm_->ps, kCommitBlocks, n_keep);   // the peer's commit holds this window's kept rows, like the graph above
        }
        // set_commit_async: no wait here - the next window's first node waits for the epoch (the host names it in
        // h_pend_), and the drafter (its own stream) reads only this window's final rows and its own K/V.  h_commit_ is
        // next written after the next window's results are read, i.e. after this graph has run.  Everything else waits
        // on commit_done_ (wait_commit).
        if (!g_commit_async || next_ != nullptr) {
            const cudaError_t se = cudaStreamSynchronize(cm_);
            if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
            if (gs_split_ && gs_live_) {
                const OnDevice on(gs_dev_);
                const cudaError_t pe = cudaStreamSynchronize(dm_->ps);
                if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
            }
        } else {
            const cudaError_t re = cudaEventRecord(commit_done_, cm_);
            if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
            (void) cudaStreamQuery(cm_);
            commit_pending_ = true;
            lz_pending_ = lazy_on();   // its later GDN layers: the next window, or apply_lazy
            if (gs_split_ && gs_live_) {
                const OnDevice on(gs_dev_);
                if (gs_commit_done_ == nullptr &&
                    cudaEventCreateWithFlags(&gs_commit_done_, cudaEventDisableTiming) != cudaSuccess) {
                    const cudaError_t pe = cudaStreamSynchronize(dm_->ps);
                    if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
                } else if (cudaEventRecord(gs_commit_done_, dm_->ps) != cudaSuccess) {
                    err = std::string("verify: peer commit event: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                } else {
                    (void) cudaStreamQuery(dm_->ps);
                    gs_commit_pending_ = true;
                }
            }
        }
        decode_gaps().mark(4);
    }
    if ((parts & 2) && ple_stage())   // stages that share one session must advance it once
        for (int t = 0; t < n_keep; ++t) {
            ss_->ple_prev[0] = ss_->ple_prev[1];
            ss_->ple_prev[1] = last_tokens_[t];
        }
    if ((orig_parts & 1) && ss_->kv_disk != nullptr && next_ == nullptr) {
        const int64_t complete_blocks = (fl_.pos0 + n_keep) / shapes_of(*g_).page_size;
        bool synced_cm = false;
        for (int64_t qi = ss_->qsa_ord0; qi < ss_->qsa_ord0 + ss_->qsa_alloc; ++qi) {
            const QsaState& qst = ss_->qsa_states[qi];
            if (qst.kv_disk == nullptr || qst.kv_disk_layer < 0) continue;
            const int64_t prev_fl = qst.kv_disk->flushed_blocks(qst.kv_disk_layer);
            if (complete_blocks - prev_fl < 64) continue;
            if (!qst.kv_disk->flush_committed(qst.kv_disk_layer, complete_blocks, err)) return false;
            if (!synced_cm && commit_pending_) {
                cudaStreamWaitEvent(cs_, commit_done_, 0);
                synced_cm = true;
            }
            basalt::kernels::kv_disk_idx_q8p_quantize_range(qst.idx_pooled, qst.idx_pooled_stride,
                                                            qst.kv_disk->prefetch_dev(qst.kv_disk_layer), prev_fl,
                                                            complete_blocks, cs_);
        }
    }
    ms_commit += ms_since(t0);
    // tensor mode: rank 1's verifier commits the same rows (its own KV and states) in the same call
    if (tp_peer_ != nullptr && !tp_peer_->commit(n_keep, err, orig_parts)) return false;
    return next_ == nullptr || next_->commit(n_keep, err, parts);
}

bool Verifier::wait_commit(std::string& err) {
    if (!commit_flush(err)) return false;
    if (prof_on_) decode_gaps().hlast = {};
    if (commit_pending_ || lz_pending_) {
        const OnDevice on_device(device_);
        apply_lazy();
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    if (gs_commit_pending_) {
        const OnDevice on(gs_dev_);
        gs_commit_pending_ = false;
        const cudaError_t pe = gs_commit_done_ != nullptr ? cudaEventSynchronize(gs_commit_done_) : cudaStreamSynchronize(dm_->ps);
        if (pe != cudaSuccess) { err = std::string("verify: peer commit: ") + cudaGetErrorString(pe); return false; }
    }
    if (gs_live_ && !gs_move(false, err)) return false;
    if (tp_peer_ != nullptr && !tp_peer_->wait_commit(err)) return false;
    return next_ == nullptr || next_->wait_commit(err);
}

}  // namespace basalt::core
