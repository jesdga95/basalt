// src/models/qwen4exp/decode/dflash2.cpp - the DFlash2 drafter's runtime: bind, rings and commit.
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/head_topk.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_segs.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/dflash2_checks.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <optional>
#include <vector>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr int kGgmlQ8_0 = 8;

}  // namespace


void Dflash2Drafter::destroy_batch_graphs() {
    {
        const OnDevice on(device_);
        for (BatchGraph& g : batch_graphs_)
            if (g.exec != nullptr) {
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
    }
    if (tp_on_ && tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (BatchGraph& g : batch_graphs_)
            if (g.exec1 != nullptr) {
                cudaGraphExecDestroy(g.exec1);
                g.exec1 = nullptr;
            }
    }
    batch_graphs_.clear();
    batch_warmed_ = false;
}

void Dflash2Drafter::clear_draft_graphs() {
    {
        const OnDevice on(device_);
        for (cudaGraphExec_t& g : draft_graphs_) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    if (tp_on_ && tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (cudaGraphExec_t& g : tp_.draft_graphs) {
            if (g != nullptr) {
                cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_warmed_ = false;
}

void Dflash2Drafter::reset_tp_vocab_map() {
    const OnDevice on(device_);
    if (tp_stage_pending_ && tp_stage_done_ != nullptr) (void) cudaEventSynchronize(tp_stage_done_);
    tp_stage_pending_ = false;
    if (tp_stage_done_ != nullptr) { cudaEventDestroy(tp_stage_done_); tp_stage_done_ = nullptr; }
    if (tp_h_stage_ != nullptr) { cudaFreeHost(tp_h_stage_); tp_h_stage_ = nullptr; }
    if (tp_r1_lp_ != nullptr && tp_link_ == kernels::TpLink::Host) cudaFreeHost(tp_r1_lp_);
    tp_r1_lp_ = nullptr;
    tp_map_ = nullptr;
    tp_n_base0_ = 0;
    tp_n_rows_ = 0;
}

Dflash2Drafter::~Dflash2Drafter() {
    destroy_batch_graphs();
    clear_draft_graphs();
    if (tp_sync_ready_) {
        kernels::tp_sync_free(tp_sync_);
        tp_sync_ready_ = false;
    }
    if (tp_.dev >= 0) {
        const OnDevice on1(tp_.dev);
        for (void* p : tp_.allocs) cudaFree(p);
        for (Lane& ln : tp_.lane)
            if (ln.h_pos) cudaFreeHost(ln.h_pos);
        if (tp_.own) cudaStreamDestroy(tp_.own);
        if (tp_.early) cudaStreamDestroy(tp_.early);
        if (tp_.draft_s) cudaStreamDestroy(tp_.draft_s);
        if (tp_.early_done) cudaEventDestroy(tp_.early_done);
        if (tp_.draft_done) cudaEventDestroy(tp_.draft_done);
    }
    const OnDevice on(device_);
    reset_tp_vocab_map();
    vocab_map_.reset();
    for (void* p : allocs_) cudaFree(p);
    if (h_meta_) cudaFreeHost(h_meta_);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_conf_) cudaFreeHost(h_conf_);
    if (h_draws_) cudaFreeHost(h_draws_);
    if (pred_host_) cudaFreeHost(pred_host_);
    if (succ_host_) cudaFreeHost(succ_host_);
    for (float* p : relay_ver_)
        if (p) cudaFreeHost(p);
    for (float* p : relay_prefill_)
        if (p) cudaFreeHost(p);
    for (Lane& ln : lane_)
        if (ln.h_pos) cudaFreeHost(ln.h_pos);
    if (own_) cudaStreamDestroy(own_);
    if (early_) cudaStreamDestroy(early_);
    if (early_done_) cudaEventDestroy(early_done_);
    if (lane0_ev_) cudaEventDestroy(lane0_ev_);
    if (solo_ids_host_) cudaFreeHost(solo_ids_host_);
    for (int b = 0; b < kOutBanks; ++b) {
        if (ids_host_[b]) cudaFreeHost(ids_host_[b]);
        if (q_ids_host_[b]) cudaFreeHost(q_ids_host_[b]);
        if (q_p_host_[b]) cudaFreeHost(q_p_host_[b]);
    }
}

void* Dflash2Drafter::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

void* Dflash2Drafter::tp_dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(tp_.allocs, bytes, ok);
    if (!p) (void) cudaGetLastError();
    return p;
}

int Dflash2Drafter::tap_slot(int64_t l) const {
    for (size_t k = 0; k < c_.targets.size(); ++k)
        if (c_.targets[k] == l) return (int) k;
    return -1;
}

// the native head's logits for `rows` quantized rows: a Q8_0 head held as bit planes is read by its own kernel
void Dflash2Drafter::head_logits(const void* x_q8_1, int rows, cudaStream_t s) {
    if (head_->planes())
        kernels::q80p_mmvq(head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
    else
        kernels::native_mmvq(head_->type(), head_->weights(), x_q8_1, logits_, (int) n_embd_, (int) n_vocab_, rows, s);
}

uint64_t Dflash2Drafter::bind_bytes(const Dflash2Config& c, const FileRange& vocab, int64_t n_embd, int sessions,
                                    const NativeHead::Form& head, int64_t n_vocab) {
    if (head.i8 && n_embd == kernels::head_topk::kHidden && c.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab, n_vocab, c.top_k, c.block * std::min(std::max(sessions, 1), kBatchSlots));
    return (uint64_t) c.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c.block, (int) n_vocab) * 4;
}

bool Dflash2Drafter::bind(const NativeHead* head, int64_t n_vocab, std::string& err) {
    const OnDevice on(device_);
    if (head == nullptr || !head->loaded() || (head->i8p() == nullptr && !kernels::native_mmvq_supported(head->type()))) {
        err = "dflash2: the target's head is not in a form the drafter reads";
        return false;
    }
    if (native_embed() == nullptr) { err = "dflash2: the target's embedding is not the native table"; return false; }
    if ((device_ != 0 || tp_on_) && !native_embed()->portable()) {
        err = "dflash2: the target's embedding is not in portable pinned memory for a non-primary GPU";
        return false;
    }
    if (sel_rows_ != n_vocab) { err = "dflash2: the selector's vocabulary is not the target's"; return false; }
    head_ = head;
    destroy_batch_graphs();
    clear_draft_graphs();
    draft_graphs_.assign(rings_.size(), nullptr);
    if (tp_on_) tp_.draft_graphs.assign(rings_.size(), nullptr);
    vocab_map_.reset();
    reset_tp_vocab_map();
    tp_.n_base1 = 0;
    mask_x_set_ = false;   // the mask rows again from the embedding bound now
    n_vocab_ = n_vocab;
    bool ok = true;
    const int B = c_.block;
    if (head->i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop) {
        // the int8 rows' 16 best per column, no logits: over the draft vocabulary's rows and the context rows when the pack
        // lists one, else over every row.  In tensor mode a listed vocabulary is split in two halves across the ranks.
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        const bool want_tp_head = tp_on_ && tp_.norm != nullptr &&
                                  dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed;
        bool split_done = false;
        int64_t scored = n_vocab;
        if (want_tp_head) {
            std::vector<int32_t> base;
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            const int64_t n_base = (int64_t) base.size();
            if (n_base >= 256) {
                // Rank 0 also scores Dflash2CtxRows::kRows context rows, so balance total scored rows across ranks.
                const int64_t nb0 = n_base > Dflash2CtxRows::kRows + 256
                                        ? (((n_base - Dflash2CtxRows::kRows) / 2) & ~127LL)
                                        : ((n_base / 2) & ~127LL);
                const int64_t nb1 = n_base - nb0;
                const int64_t nb1_pad = ((nb1 + 127) / 128) * 128;
                const int64_t nr0 = (nb0 + Dflash2CtxRows::kRows + 127) / 128 * 128;
                tp_n_base0_ = nb0;
                tp_n_rows_ = nr0;
                tp_map_ = (int32_t*) dev((size_t) nr0 * 4, ok);
                if (ok && cudaHostAlloc((void**) &tp_h_stage_, (size_t) Dflash2CtxRows::kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
                    tp_h_stage_ = nullptr;
                    ok = false;
                }
                if (ok && cudaEventCreateWithFlags(&tp_stage_done_, cudaEventDisableTiming) != cudaSuccess) {
                    tp_stage_done_ = nullptr;
                    ok = false;
                }
                if (!ok) { (void) cudaGetLastError(); err = "dflash2: out of device memory for the draft vocabulary"; return false; }
                tp_ctx_.reset(n_vocab, base.data(), n_base);
                if (cudaMemcpy(tp_map_, base.data(), (size_t) nb0 * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
                    cudaMemset(tp_map_ + nb0, 0xff, (size_t) (nr0 - nb0) * 4) != cudaSuccess) {   // -1: unused
                    err = "dflash2: the draft vocabulary's map did not reach the device";
                    return false;
                }
                if (tp_link_ == kernels::TpLink::P2P) {
                    tp_r1_lp_ = (float*) dev((size_t) rows_max_ * kernels::kLogprobStride * 4, ok);
                } else if (ok && cudaHostAlloc((void**) &tp_r1_lp_, (size_t) rows_max_ * kernels::kLogprobStride * 4,
                                               cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    tp_r1_lp_ = nullptr;   // host link: rank 1's top-k pairs land in mapped host memory
                    ok = false;
                }
                std::vector<int32_t> h_local((size_t) nb1_pad, -1);
                for (int64_t i = 0; i < nb1; ++i) h_local[(size_t) i] = (int32_t) i;
                bool ok1 = ok;
                {
                    const OnDevice on1(tp_.dev);
                    tp_.head_planes = (uint8_t*) tp_dev((size_t) nb1 * (size_t) n_embd_, ok1);
                    tp_.head_scales = (float*) tp_dev((size_t) nb1 * sizeof(float), ok1);
                    tp_.head_ids = (int32_t*) tp_dev((size_t) nb1 * sizeof(int32_t), ok1);
                    tp_.head_local_ids = (int32_t*) tp_dev((size_t) nb1_pad * sizeof(int32_t), ok1);
                    tp_.topk_scr = tp_dev(kernels::head_topk::scratch_bytes(nb1_pad, rows_max_), ok1);
                    tp_.lp = (float*) tp_dev((size_t) rows_max_ * kernels::kLogprobStride * 4, ok1);
                    if (ok1 &&
                        (cudaMemcpy(tp_.head_ids, base.data() + nb0, (size_t) nb1 * sizeof(int32_t),
                                    cudaMemcpyHostToDevice) != cudaSuccess ||
                         cudaMemcpy(tp_.head_local_ids, h_local.data(), (size_t) nb1_pad * sizeof(int32_t),
                                    cudaMemcpyHostToDevice) != cudaSuccess)) {
                        ok1 = false;
                    }
                }
                if (ok1) {
                    const OnDevice on0(device_);
                    // gathered on rank 0, then copied across (cudaMemcpyPeer needs no peer access)
                    int32_t* d_ids0 = nullptr;
                    uint8_t* g_planes = nullptr;
                    float* g_scales = nullptr;
                    if (cudaMalloc(&d_ids0, (size_t) nb1 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMalloc(&g_planes, (size_t) nb1 * (size_t) n_embd_) == cudaSuccess &&
                        cudaMalloc(&g_scales, (size_t) nb1 * sizeof(float)) == cudaSuccess &&
                        cudaMemcpy(d_ids0, base.data() + nb0, (size_t) nb1 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess) {
                        kernels::tp_gather_i8_rows(i8_planes_, i8_scales_, d_ids0, (int) nb1, (int) n_embd_,
                                                   g_planes, g_scales, nullptr);
                        if (cudaDeviceSynchronize() == cudaSuccess &&
                            cudaMemcpyPeer(tp_.head_planes, tp_.dev, g_planes, device_, (size_t) nb1 * (size_t) n_embd_) == cudaSuccess &&
                            cudaMemcpyPeer(tp_.head_scales, tp_.dev, g_scales, device_, (size_t) nb1 * sizeof(float)) == cudaSuccess)
                            tp_.n_base1 = nb1_pad;
                    }
                    if (d_ids0) cudaFree(d_ids0);
                    if (g_planes) cudaFree(g_planes);
                    if (g_scales) cudaFree(g_scales);
                    (void) cudaGetLastError();
                }
                if (tp_.n_base1 == 0) {
                    err = "dflash2 TP=2: failed to set up rank 1 draft head_topk slice";
                    return false;
                }
                // Warm-load head_topk's CUDA module on Rank 1 before any TP=2 all-reduce is in flight
                // (avoids lazy module load stalling the host thread while Rank 1 spins in Draft #1).
                {
                    const OnDevice on1(tp_.dev);
                    const int D1 = c_.block - 1;
                    cudaMemsetAsync(tp_.act, 0, (size_t) D1 * (size_t) n_embd_ * 2, tp_.draft_s);
                    kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), D1, D1, D1, tp_.head_planes, tp_.head_scales,
                                            tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, tp_.draft_s);
                    cudaStreamSynchronize(tp_.draft_s);
                }
                basalt::log::info("basalt dflash2",
                                  "TP=2 draft head_topk split: rank 0 %lld+%lld rows, rank 1 %lld rows (%.1f MiB on CUDA%d)",
                                  (long long) nb0, (long long) Dflash2CtxRows::kRows, (long long) nb1,
                                  (double) ((size_t) nb1 * (size_t) n_embd_) / 1048576.0, tp_.dev);
                scored = nr0;
                split_done = true;
            }
        }
        if (!split_done) {
            if (!vocab_map_.init(vocab_, n_vocab, c_.top_k, "dflash2", err)) return false;
            scored = vocab_map_.on() ? vocab_map_.rows() : n_vocab;
        }
        topk_scr_ = dev(kernels::head_topk::scratch_bytes(scored, rows_max_), ok);
        if (!ok) { err = "dflash2: out of device memory for the head's top-k scratch"; return false; }
        return true;
    }
    if (head->weights() == nullptr) { err = "dflash2: the int8 head's top-k takes a 2048-wide model and top_k 16 or less"; return false; }
    logits_ = (float*) dev((size_t) B * n_vocab * 4, ok);
    lp_scr_ = (float*) dev(kernels::row_logprobs_scratch_floats(B, (int) n_vocab) * 4, ok);
    if (!ok) { err = "dflash2: out of device memory for the head's rows"; return false; }
    return true;
}

void Dflash2Drafter::note_prompt(const int32_t* ids, int64_t n) {
    if (tp_.n_base1 > 0 && tp_map_ != nullptr) {
        if (ids == nullptr) return;
        const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
        tp_ctx_.note_prompt(ids, n);
        return;
    }
    vocab_map_.note_prompt(ids, n);
}

bool Dflash2Drafter::send_vocab(const int32_t* anchors, int n, cudaStream_t s, std::string& err) {
    if (tp_.n_base1 > 0 && tp_map_ != nullptr) {
        if (tp_stage_pending_) {
            if (cudaEventSynchronize(tp_stage_done_) != cudaSuccess) {
                err = "dflash2: the context rows' upload failed";
                return false;
            }
            tp_stage_pending_ = false;
            const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
            tp_ctx_.released();
        }
        Dflash2CtxRows::Upload u;
        {
            const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
            for (int i = 0; i < n; ++i) tp_ctx_.note(anchors[i]);
            u = tp_ctx_.stage(tp_h_stage_);
            if (u.spans == 0 && tp_ctx_.busy()) { err = "dflash2: the context rows' staging is lost"; return false; }
        }
        if (u.spans == 0) return true;
        bool ok = true;
        for (int k = 0; k < u.spans; ++k)
            ok = ok && cudaMemcpyAsync(tp_map_ + tp_n_base0_ + u.first[k], tp_h_stage_ + u.first[k], (size_t) u.n[k] * 4,
                                       cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (!ok || cudaEventRecord(tp_stage_done_, s) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cudaStreamSynchronize(s) == cudaSuccess) {
                const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
                tp_ctx_.released();
            }
            err = "dflash2: the context rows' upload failed";
            return false;
        }
        tp_stage_pending_ = true;
        const std::lock_guard<std::mutex> lock(tp_ctx_mu_);
        tp_ctx_.sent(u);
        return true;
    }
    if (vocab_map_.on()) return vocab_map_.send(anchors, n, s, "dflash2", err);
    return true;
}

void Dflash2Drafter::gemm(const Mat* const* w, const int64_t* rows, float* const* y, int n, int64_t K, const void* act,
                          int T, const kernels::wgemm::Workspace& ws, cudaStream_t s, kernels::q8mma::Table table) const {
    if (w[0]->fmt == wg::Format::Q8 && kernels::q8mma::takes(table, K, T)) {
        for (int i0 = 0; i0 < n; i0 += kernels::q8mma::kMaxSegs) {   // each matrix's rows are its own in any group
            const int m = std::min(kernels::q8mma::kMaxSegs, n - i0);
            kernels::q8mma::Seg sg[kernels::q8mma::kMaxSegs];
            for (int i = 0; i < m; ++i)
                sg[i] = {w[i0 + i]->w, w[i0 + i]->w + rows[i0 + i] * K, (int) rows[i0 + i], y[i0 + i], rows[i0 + i]};
            kernels::q8mma::run(table, sg, m, K, static_cast<const uint16_t*>(act), T, s);
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += wg::kMaxMatrices) {   // each matrix's rows are its own in any group
        wg::Call cl;
        cl.fmt = w[0]->fmt;
        cl.K = K;
        cl.n = std::min(wg::kMaxMatrices, n - i0);
        for (int i = 0; i < cl.n; ++i) cl.m[i] = {w[i0 + i]->w, rows[i0 + i], w[i0 + i]->scale, y[i0 + i], rows[i0 + i]};
        wg::gemm(cl, act, T, ws, s);
    }
}

// layers l0 .. l1 - 1's K and V rows of the committed context (ln.act, T rows) in one launch: layer l's at kb / vb +
// (l - l0) * T * KV.  kv_layers(ln, T): the layers whose rows fit the lane's buffers together, at most kTapRows rows.
int Dflash2Drafter::kv_layers(const Lane& ln, int T) const {
    const int t = std::max(T, 1);
    return std::max(1, std::min({c_.layers, kTapRows / t, ln.kv_rows / t}));
}
void Dflash2Drafter::kv_project(Lane& ln, const std::vector<Layer>& layers, int T, int l0, int l1, cudaStream_t s) const {
    const int64_t KV = (int64_t) n_kv_local_ * c_.head_dim;
    const size_t m = 2 * (size_t) (l1 - l0);
    std::vector<const Mat*> w(m);
    std::vector<int64_t> r(m, KV);
    std::vector<float*> y(m);
    for (int l = l0; l < l1; ++l) {
        const size_t i = 2 * (size_t) (l - l0);
        w[i] = &layers[(size_t) l].k;
        w[i + 1] = &layers[(size_t) l].v;
        y[i] = ln.kb + (size_t) (l - l0) * T * KV;
        y[i + 1] = ln.vb + (size_t) (l - l0) * T * KV;
    }
    gemm(w.data(), r.data(), y.data(), (int) m, n_embd_, ln.act, T, ln.ws, s);
}

uint64_t Dflash2Drafter::ring_set_bytes() const {
    return (uint64_t) c_.layers * 2 * (uint64_t) cap_ * (uint64_t) n_kv_local_ * (uint64_t) c_.head_dim * 2;
}

uint64_t Dflash2Drafter::ring_set_bytes(const Dflash2Config& c) {
    return (uint64_t) c.layers * 2 * (uint64_t) ring_cells(c) * (uint64_t) c.n_kv * (uint64_t) c.head_dim * 2;
}

void Dflash2Drafter::forget_before(int sess, int64_t pos) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::max<int64_t>(pos, 0);
}

void Dflash2Drafter::skip_prompt_gap(int sess, int64_t tail) {
    std::lock_guard<std::mutex> guard(from_mu_);
    if (sess >= 0 && (size_t) sess < from_.size() && from_[(size_t) sess] > 0)
        from_[(size_t) sess] = std::max(from_[(size_t) sess], tail);
}

bool Dflash2Drafter::rings_for(int sess, std::string& err) {
    const OnDevice on(device_);
    if (sess < 0 || (size_t) sess >= rings_.size()) {
        err = "dflash2: rings for a session the drafter does not hold";
        return false;
    }
    if (has_rings(sess)) return true;
    // one allocation a set: a ring's bytes alone would each round up to the driver's page
    const uint64_t one = (uint64_t) cap_ * (uint64_t) n_kv_local_ * (uint64_t) c_.head_dim * 2, bytes = ring_set_bytes();
    auto alloc_one = [&](int dev_id, std::vector<void*>& list, std::vector<Ring>& rs) -> bool {
        const OnDevice on_d(dev_id);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            err = std::string("dflash2: a session's rings: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
            err = std::string("dflash2: zeroing a session's rings: ") + cudaGetErrorString(cudaGetLastError());
            cudaFree(p);
            return false;
        }
        list.push_back(p);
        uint8_t* base = (uint8_t*) p;
        for (size_t l = 0; l < rs.size(); ++l) {
            rs[l].k = (uint16_t*) (base + (2 * l) * one);
            rs[l].v = (uint16_t*) (base + (2 * l + 1) * one);
        }
        return true;
    };
    if (!alloc_one(device_, allocs_, rings_[(size_t) sess])) return false;
    if (tp_on_ && !alloc_one(tp_.dev, tp_.allocs, tp_.rings[(size_t) sess])) {
        const OnDevice on0(device_);
        cudaFree(allocs_.back());
        allocs_.pop_back();
        rings_[(size_t) sess].assign((size_t) c_.layers, Ring{});
        return false;
    }
    if (sess > 0)
        basalt::log::info("basalt dflash2", "session %d's ring set: %.1f MiB on the device", sess, (double) bytes / 1048576.0);
    return true;
}

void Dflash2Drafter::commit_rank(int rank, int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, int relay_slot,
                                 const float* taps_override) {
    Lane& ln = rank == 1 ? tp_.lane[lane] : lane_[lane];
    const Mat& fc = rank == 1 ? tp_.fc : fc_;
    const float* hnorm = rank == 1 ? tp_.hidden_norm : hidden_norm_;
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const std::vector<Ring>& rgs = (rank == 1 ? tp_.rings : rings_)[(size_t) sess];
    const int64_t N = n_embd_, KV = (int64_t) n_kv_local_ * c_.head_dim, K = tap_ld();
    // the staging is a ring: lane 0's stream is synced each round (take), lane 1's commits return once run, and the rows
    // committed between two syncs are far fewer than the ring holds
    if (ln.at + n > (int64_t) kStages * ln.rows) ln.at = 0;
    int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
    ln.at += n;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    cudaMemcpyAsync(ln.pos3, hp, (size_t) n * 3 * 4, cudaMemcpyHostToDevice, s);
    if (rank == 0) copy_remote_taps(lane, row0, n, relay_slot, s);
    std::optional<kernels::PdlScope> pdl(std::in_place, true, true);
    const float* src_taps = taps_override != nullptr ? taps_override : ln.taps;
    wg::pack(src_taps + (size_t) row0 * K, K, K, n, ln.act, s);
    {
        const Mat* w[1] = {&fc};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.act, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hnorm, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, layers, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = layers[(size_t) l];
            const Ring& rg = rgs[(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, n_kv_local_, nullptr, rg.k, rg.v, pos, s, c_.head_dim,
                                     false, cap_);
        }
    }
    pdl.reset();
}

bool Dflash2Drafter::commit(int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, std::string& err,
                            const float* taps_override, int relay_slot) {
    if (n <= 0) return true;
    if (lane < 0 || lane > 1 || sess < 0 || (size_t) sess >= rings_.size() || row0 < 0 || row0 + n > lane_[lane].rows) {
        err = "dflash2: a commit outside the drafter's rows";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a commit for a session without its rings"; return false; }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    // Launch Rank 1 first so both GPUs run concurrently
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        cudaStream_t s1 = lane == 1 ? tp_.own : tp_.draft_s;
        commit_rank(1, lane, sess, row0, n, pos, s1, 0);
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2 TP=2: rank 1 commit failed"; return false; }
    }
    {
        const OnDevice on0(device_);
        cudaStream_t s0 = lane == 1 ? own_ : s;
        commit_rank(0, lane, sess, row0, n, pos, s0, relay_slot, taps_override);
        if (lane == 1 && cudaStreamSynchronize(s0) != cudaSuccess) { err = "dflash2: a prompt commit failed"; return false; }
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: commit failed on the device"; return false; }
    }
    if (tp_on_ && lane == 1) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamSynchronize(tp_.own) != cudaSuccess) { err = "dflash2 TP=2: rank 1 prompt commit failed"; return false; }
    }
    return true;
}

bool Dflash2Drafter::commit_after(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s, std::string& err,
                                  int ver_slot, cudaEvent_t tp_after) {
    if (n <= 0) return true;
    if (sess < 0 || (size_t) sess >= rings_.size() || n > lane_[0].rows || !has_rings(sess)) {
        err = "dflash2: early commit outside the drafter's rows";
        return false;
    }
    if (tp_on_ && tp_after == nullptr) {
        err = "dflash2 TP=2: missing rank 1 taps event for early commit";
        return false;
    }
    { std::lock_guard<std::mutex> guard(from_mu_); from_[(size_t) sess] = std::min(from_[(size_t) sess], pos); }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamWaitEvent(tp_.early, tp_after, 0) != cudaSuccess) {
            err = "dflash2 TP=2: rank 1 early commit could not wait";
            return false;
        }
        commit_rank(1, 0, sess, 0, n, pos, tp_.early, 0);
        if (cudaEventRecord(tp_.early_done, tp_.early) != cudaSuccess ||
            cudaStreamWaitEvent(tp_.draft_s, tp_.early_done, 0) != cudaSuccess) {
            err = "dflash2 TP=2: rank 1 early commit could not be joined";
            return false;
        }
    }
    {
        const OnDevice on0(device_);
        if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess) { err = "dflash2: an early commit could not wait"; return false; }
        commit_rank(0, 0, sess, 0, n, pos, early_, ver_slot);
        if (cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
            err = "dflash2: an early commit could not be joined";
            return false;
        }
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: early commit failed on the device"; return false; }
    }
    return true;
}

bool Dflash2Drafter::commit_window(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                   cudaStream_t s, std::string& err, const float* taps_override, int ver_slot) {
    int T = 0;
    for (int i = 0; i < count; ++i) {
        if (sess[i] < 0 || (size_t) sess[i] >= rings_.size() || row0[i] < 0 || n[i] < 0 || row0[i] + n[i] > lane_[0].rows) {
            err = "dflash2: a commit outside the drafter's rows";
            return false;
        }
        if (!has_rings(sess[i])) { err = "dflash2: a commit for a session without its rings"; return false; }
        T = std::max(T, row0[i] + n[i]);
    }
    if (T == 0) return true;
    if (count > kernels::kWindowSegsMax || row0[0] != 0) {
        err = "dflash2: a commit's windows do not start at row 0 or exceed the segments of a launch";
        return false;
    }
    for (int i = 0; i + 1 < count; ++i)
        if (row0[i + 1] <= row0[i]) {
            err = "dflash2: a commit's windows are not in row order";
            return false;
        }
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i)
            if (n[i] > 0) from_[(size_t) sess[i]] = std::min(from_[(size_t) sess[i]], pos[i]);
    }
    auto run_rank = [&](int rank, cudaStream_t sr) -> bool {
        const OnDevice on(rank == 1 ? tp_.dev : device_);
        Lane& ln = rank == 1 ? tp_.lane[0] : lane_[0];
        const Mat& fc = rank == 1 ? tp_.fc : fc_;
        const float* hnorm = rank == 1 ? tp_.hidden_norm : hidden_norm_;
        const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
        const auto& all_rings = rank == 1 ? tp_.rings : rings_;
        const int64_t N = n_embd_, KV = (int64_t) n_kv_local_ * c_.head_dim, K = tap_ld();
        if (ln.at + T > (int64_t) kStages * ln.rows) {
            if (rank == 0 && lane0_ev_recorded_ && lane0_ev_ != nullptr) {
                const cudaError_t q = cudaEventQuery(lane0_ev_);
                if (q == cudaErrorNotReady) {
                    if (cudaEventSynchronize(lane0_ev_) != cudaSuccess) return false;
                } else if (q != cudaSuccess) {
                    return false;
                }
            }
            ln.at = 0;
        }
        int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
        ln.at += T;
        for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < n[i]; ++t) {
                int32_t* h = hp + (size_t) (row0[i] + t) * 3;
                h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
            }
        if (rank == 0 && lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(sr, lane0_ev_, 0) != cudaSuccess)
            return false;
        cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, sr);
        if (rank == 0 && taps_override == nullptr) copy_remote_taps(0, 0, T, ver_slot, sr);
        const kernels::PdlScope pdl(true, true);
        const float* src_taps = (rank == 0 && taps_override != nullptr) ? taps_override : ln.taps;
        wg::pack(src_taps, K, K, T, ln.act, sr);
        {
            const Mat* w[1] = {&fc};
            const int64_t r[1] = {N};
            float* y[1] = {ln.ctx};
            gemm(w, r, y, 1, K, ln.act, T, ln.ws, sr, kernels::q8mma::Table::Fc);
        }
        wg::norm_pack(ln.ctx, hnorm, c_.eps, N, T, ln.act, nullptr, sr);
        kernels::RopeSpec rope;
        rope.rot = c_.head_dim;
        rope.theta = c_.theta;
        const int per = kv_layers(ln, T);
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = layers[(size_t) l];
            const int l0 = l - l % per;
            if (l == l0) kv_project(ln, layers, T, l0, std::min(c_.layers, l0 + per), sr);
            const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
            const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
            kernels::PrepSegs ps;
            ps.n = count;
            for (int i = 0; i < count; ++i) {
                const Ring& rg = all_rings[(size_t) sess[i]][(size_t) l];
                ps.row0[i] = row0[i];
                ps.kc[i] = rg.k;
                ps.vc[i] = rg.v;
                ps.cell_host[i] = pos[i];
            }
            ps.row0[count] = T;
            kernels::attn_qk_prepare_segs(nullptr, kb, vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, 0, n_kv_local_, nullptr, ps, sr,
                                          c_.head_dim, false, cap_);
        }
        if (rank == 0 && lane0_ev_ != nullptr) {
            if (cudaEventRecord(lane0_ev_, sr) != cudaSuccess) return false;
            lane0_ev_recorded_ = true;
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (tp_on_ && !run_rank(1, tp_.draft_s)) { err = "dflash2 TP=2: rank 1 commit_window failed"; return false; }
    if (!run_rank(0, s)) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

}  // namespace basalt::core
