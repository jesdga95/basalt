// src/models/qwen4exp/decode/dflash2.cpp - the DFlash2 drafter's runtime: bind, commit, draft and take.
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

bool draft_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("dflash2: draft: ") + cudaGetErrorString(rc);
    return false;
}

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

uint64_t Dflash2Drafter::bind_bytes(const NativeHead& head, int64_t n_vocab) const {
    if (head.i8p() != nullptr && n_embd_ == kernels::head_topk::kHidden && c_.top_k <= kernels::head_topk::kTop)
        return Dflash2VocabMap::plan_bytes(vocab_, n_vocab, c_.top_k, rows_max_);
    return (uint64_t) c_.block * (uint64_t) n_vocab * 4 + kernels::row_logprobs_scratch_floats(c_.block, (int) n_vocab) * 4;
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
        // lists one, else over every row.  Under TP=2 with dflash2_tp_head=1, split the listed vocabulary 50/50 across ranks.
        i8_planes_ = static_cast<const uint8_t*>(head->i8p());
        i8_scales_ = reinterpret_cast<const float*>(i8_planes_ + (((size_t) n_vocab * (size_t) n_embd_ + 15) & ~(size_t) 15));
        static const bool tp_head_flag = basalt::core::exp_flag("dflash2_tp_head", 1.0) != 0.0;
        const bool want_tp_head = tp_on_ && tp_head_flag && tp_.norm != nullptr &&
                                  dflash2_head_mode(vocab_.empty() ? 0 : vocab_.size()) == Dflash2Head::Listed;
        bool split_done = false;
        int64_t scored = n_vocab;
        if (want_tp_head) {
            std::vector<int32_t> base;
            if (!dflash2_read_list(vocab_, n_vocab, c_.top_k, base, err)) return false;
            const int64_t n_base = (int64_t) base.size();
            if (n_base >= 256) {
                const int64_t nb0 = (n_base / 2) & ~127LL;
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
                tp_r1_lp_ = (float*) dev((size_t) rows_max_ * kernels::kLogprobStride * 4, ok);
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
                    int32_t* d_ids0 = nullptr;
                    if (cudaMalloc(&d_ids0, (size_t) nb1 * sizeof(int32_t)) == cudaSuccess &&
                        cudaMemcpy(d_ids0, base.data() + nb0, (size_t) nb1 * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess) {
                        kernels::tp_gather_i8_rows(i8_planes_, i8_scales_, d_ids0, (int) nb1, (int) n_embd_,
                                                   tp_.head_planes, tp_.head_scales, nullptr);
                        if (cudaDeviceSynchronize() == cudaSuccess) tp_.n_base1 = nb1_pad;
                    }
                    if (d_ids0) cudaFree(d_ids0);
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

void Dflash2Drafter::commit_rank(int rank, int lane, int sess, int row0, int n, int64_t pos, cudaStream_t s, int relay_slot) {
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
    wg::pack(ln.taps + (size_t) row0 * K, K, K, n, ln.act, s);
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
                            int relay_slot) {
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
        commit_rank(0, lane, sess, row0, n, pos, s0, relay_slot);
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
                                   cudaStream_t s, std::string& err, int ver_slot) {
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
        if (ln.at + T > (int64_t) kStages * ln.rows) ln.at = 0;
        int32_t* hp = ln.h_pos + (size_t) ln.at * 3;
        ln.at += T;
        for (int t = 0; t < T; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = 0;   // rows no slot keeps: projected, not stored
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < n[i]; ++t) {
                int32_t* h = hp + (size_t) (row0[i] + t) * 3;
                h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
            }
        cudaMemcpyAsync(ln.pos3, hp, (size_t) T * 3 * 4, cudaMemcpyHostToDevice, sr);
        if (rank == 0) copy_remote_taps(0, 0, T, ver_slot, sr);
        const kernels::PdlScope pdl(true, true);
        wg::pack(ln.taps, K, K, T, ln.act, sr);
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
            for (int i = 0; i < count; ++i) {
                if (n[i] <= 0) continue;
                const Ring& rg = all_rings[(size_t) sess[i]][(size_t) l];
                kernels::attn_qk_prepare(nullptr, kb + (size_t) row0[i] * KV, vb + (size_t) row0[i] * KV, nullptr, D.k_norm,
                                         c_.eps, rope, ln.pos3 + (size_t) row0[i] * 3, n[i], 0, n_kv_local_, nullptr, rg.k, rg.v,
                                         pos[i], sr, c_.head_dim, false, cap_);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    };
    if (tp_on_ && !run_rank(1, tp_.draft_s)) { err = "dflash2 TP=2: rank 1 commit_window failed"; return false; }
    if (!run_rank(0, s)) { err = "dflash2: commit failed on the device"; return false; }
    return true;
}

bool Dflash2Drafter::retire_scratch(std::string& err) {
    if (!scratch_in_flight_) return true;
    scratch_in_flight_ = false;
    batch_failed_ = !draft_ok(cudaStreamSynchronize(scratch_stream_), err);
    return !batch_failed_;
}

// Static-shaped solo draft body up through head_topk + sel_h (+ TP head merge): captured per session when use_pos_dev is true.
// candidate_path + D2H copies run after this on Rank 0 so Leviathan CandidateDraw (temperature/seed/pos0) stays dynamic.
void Dflash2Drafter::record_draft_body_rank(int rank, int sess, int64_t pos, int64_t min_pos, bool use_pos_dev, bool use_pdl,
                                            cudaStream_t s) {
    const int B = c_.block, D1 = B - 1;
    const int64_t N = n_embd_, AQ = (int64_t) n_head_local_ * c_.head_dim, KV = (int64_t) n_kv_local_ * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const std::vector<Ring>& rgs = (rank == 1 ? tp_.rings : rings_)[(size_t) sess];
    Lane& ln0 = rank == 1 ? tp_.lane[0] : lane_[0];
    void* act = rank == 1 ? tp_.act : act_;
    float* xn = rank == 1 ? tp_.xn : xn_;
    float* kb = rank == 1 ? tp_.kb : kb_;
    float* vb = rank == 1 ? tp_.vb : vb_;
    float* x = rank == 1 ? tp_.x : x_;
    float* dyn = rank == 1 ? tp_.dyn : dyn_;
    float* q = rank == 1 ? tp_.q : q_;
    float* qo = rank == 1 ? tp_.qo : qo_;
    float* tmp = rank == 1 ? tp_.tmp : tmp_;
    float* g = rank == 1 ? tp_.g : g_;
    float* u = rank == 1 ? tp_.u : u_;
    float* att_scr = rank == 1 ? tp_.att_scr : att_scr_;
    float* mask_x = rank == 1 ? tp_.mask_x : mask_x_;
    int32_t* tok = rank == 1 ? tp_.tok : tok_;

    // the anchor, then 3 positions a row, in one copy
    cudaMemcpyAsync(tok, h_meta_, (size_t) (1 + 3 * B) * 4, cudaMemcpyHostToDevice, s);
    const int32_t* pos3 = tok + 1;
    cudaMemcpyAsync(x + N, mask_x, (size_t) D1 * N * 4, cudaMemcpyDeviceToDevice, s);
    native_embed()->gather_dev(tok, 1, x, s);
    kernels::WindowSegs segs;
    segs.n = 1;
    segs.row0[1] = B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    std::optional<kernels::PdlScope> pdl;
    if (use_pdl) pdl.emplace(true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = layers[(size_t) l];
        const Ring& rg = rgs[(size_t) l];
        wg::norm_pack(x, D.attn_norm, c_.eps, N, B, act, xn, s);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, B, ln0.ws, s);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_a, act, B, N, c_.conv_group, s, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q, kb, vb};
            gemm(w, r, y, 3, N, act, B, ln0.ws, s);
        }
        kernels::attn_qk_prepare(q, kb, vb, D.q_norm, D.k_norm, c_.eps, rope, pos3, B, n_head_local_, n_kv_local_, qo, rg.k, rg.v,
                                 use_pos_dev ? 0 : pos, s, c_.head_dim, false, cap_, use_pos_dev ? pos3 : nullptr);
        kernels::GqaWindowSeg gs;
        gs.k_cache = rg.k;
        gs.v_cache = rg.v;
        gs.pos0 = use_pos_dev ? 0 : pos;
        gs.T = B;
        gs.hi = use_pos_dev ? B : pos + B;
        gs.pos_dev = use_pos_dev ? pos3 : nullptr;
        gs.window = c_.window;
        gs.cap = cap_;
        gs.causal = c_.causal;
        gs.min_pos = use_pos_dev ? 0 : min_pos;
        // one segment: every split of the context the plain layout gives (a batch draft's many segments take the wide one)
        kernels::gqa_window_attn_segs(qo, n_head_local_, n_kv_local_, c_.head_dim, &gs, 1, att_scr, att_cells_, nullptr, s, false,
                                      static_cast<uint16_t*>(act));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, AQ, act, B, ln0.ws, s, kernels::q8mma::Table::Projection);
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, B * (int) N, tp_sync_[rank], s);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, x, B, N, c_.conv_group, s, &segs);
        wg::norm_pack(x, D.post_norm, c_.eps, N, B, act, xn, s);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, B, ln0.ws, s);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_f, act, B, N, c_.conv_group, s, &segs);
        if (D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4) {
            wg::Call gu;
            gu.fmt = wg::Format::Nvfp4;
            gu.K = N;
            gu.n = 2;
            gu.epi = wg::Epilogue::SwiGLU;
            gu.m[0] = {D.gate.w, ff_local_, D.gate.scale, nullptr, ff_local_};
            gu.m[1] = {D.up.w, ff_local_, D.up.scale, nullptr, ff_local_};
            gu.act_out = g;
            wg::gemm(gu, act, B, ln0.ws, s);
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, ff_local_, g, B, ln0.ws, s, kernels::q8mma::Table::Projection);
        } else {
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {ff_local_, ff_local_};
                float* y[2] = {g, u};
                gemm(w, r, y, 2, N, act, B, ln0.ws, s, kernels::q8mma::Table::SwiGLU);
            }
            kernels::swiglu_bf16(g, u, act, B, ff_local_, ff_local_, s);
            {
                const Mat* w[1] = {&D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp};
                gemm(w, r, y, 1, ff_local_, act, B, ln0.ws, s, kernels::q8mma::Table::Projection);
            }
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, B * (int) N, tp_sync_[rank], s);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, x, B, N, c_.conv_group, s, &segs);
    }
    if (rank == 1) {
        if (tp_.n_base1 > 0 && tp_.topk_scr != nullptr) {
            wg::norm_pack(tp_.x + N, tp_.norm, c_.eps, N, D1, tp_.act, tp_.xn, s);
            kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), D1, D1, D1, tp_.head_planes, tp_.head_scales,
                                    tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, s);
            kernels::tp_dflash2_push_lp(tp_.lp, tp_.head_ids, tp_r1_lp_, D1, D1, D1,
                                        kernels::kLogprobStride, c_.top_k, tp_sync_[1], s);
        }
        pdl.reset();
        return;
    }
    // rows 1 .. B - 1: the head's candidates and the selector's projection
    wg::norm_pack(x_ + N, norm_, c_.eps, N, D1, act_, xn_, s);
    if (topk_scr_ != nullptr) {
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), D1, D1, D1, i8_planes_, i8_scales_, head_map(),
                                head_rows(), lp_, kernels::kLogprobStride, topk_scr_, s);
    } else {
        kernels::native_quantize_q8_1(xn_, hq_, (int) N, D1, s);
        head_logits(hq_, D1, s);
        kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_, lp_scr_, s);
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, D1, lane_[0].ws, s);
    }
    if (tp_on_ && tp_.n_base1 > 0 && topk_scr_ != nullptr) {
        kernels::tp_dflash2_merge_lp(lp_, tp_r1_lp_, D1, D1, D1, kernels::kLogprobStride, c_.top_k, tp_sync_[0], s);
    }
    pdl.reset();
}

bool Dflash2Drafter::ensure_draft_graph(int sess, cudaStream_t s) {
    if ((size_t) sess >= draft_graphs_.size()) draft_graphs_.resize(rings_.size(), nullptr);
    if (tp_on_ && (size_t) sess >= tp_.draft_graphs.size()) tp_.draft_graphs.resize(rings_.size(), nullptr);
    if (draft_graphs_[(size_t) sess] != nullptr && (!tp_on_ || tp_.draft_graphs[(size_t) sess] != nullptr)) return true;

    // Drain any prior cross-stream waits once before capturing the graph.
    {
        const OnDevice on0(device_);
        if (cudaStreamSynchronize(s) != cudaSuccess) { (void) cudaGetLastError(); draft_graph_off_ = true; return false; }
    }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        if (cudaStreamSynchronize(tp_.draft_s) != cudaSuccess) { (void) cudaGetLastError(); draft_graph_off_ = true; return false; }
    }

    auto capture_one = [&](int rank, cudaStream_t sr, bool try_pdl, cudaGraphExec_t& out) -> bool {
        const OnDevice on(rank == 1 ? tp_.dev : device_);
        if (cudaStreamBeginCapture(sr, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        record_draft_body_rank(rank, sess, 0, 0, true, try_pdl, sr);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(sr, &graph);
        if (ce != cudaSuccess || graph == nullptr) {
            if (graph) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            return false;
        }
        cudaGraphExec_t ex = nullptr;
        cudaError_t ie = cudaGraphInstantiateWithFlags(&ex, graph, cudaGraphInstantiateFlagUseNodePriority);
        if (ie != cudaSuccess) {
            (void) cudaGetLastError();
            ie = cudaGraphInstantiate(&ex, graph, 0);
        }
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || ex == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaGraphUpload(ex, sr) != cudaSuccess || cudaStreamSynchronize(sr) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaGraphExecDestroy(ex);
            return false;
        }
        out = ex;
        return true;
    };

    for (int attempt = 0; attempt < 2; ++attempt) {
        const bool try_pdl = !draft_graph_pdl_off_ && attempt == 0;
        cudaGraphExec_t g0 = nullptr, g1 = nullptr;
        const bool ok0 = capture_one(0, s, try_pdl, g0);
        const bool ok1 = ok0 && (!tp_on_ || capture_one(1, tp_.draft_s, try_pdl, g1));
        if (ok0 && ok1) {
            draft_graphs_[(size_t) sess] = g0;
            if (tp_on_) tp_.draft_graphs[(size_t) sess] = g1;
            basalt::log::info("basalt dflash2", "captured%s draft graph for session %d (block=%d, layers=%d, pdl=%s)",
                              tp_on_ ? " TP=2" : "", sess, c_.block, c_.layers, try_pdl ? "on" : "off");
            return true;
        }
        if (g0) { const OnDevice on0(device_); cudaGraphExecDestroy(g0); }
        if (g1) { const OnDevice on1(tp_.dev); cudaGraphExecDestroy(g1); }
        if (try_pdl) { draft_graph_pdl_off_ = true; continue; }
        basalt::log::warn("basalt dflash2", "draft graph capture failed: running uncaptured");
        draft_graph_off_ = true;
        return false;
    }
    draft_graph_off_ = true;
    return false;
}

bool Dflash2Drafter::draft(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                           const kernels::CandidateDraw* draw_in) {
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = false;
    return draft_block(sess, anchor, pos, s, err, draw_in, false);
}

// One block for session `sess`.  `slot_bank`: a batch draft of one slot (its proposals in the slot's bank, its drafts in
// the batch rows), else a solo draft (the solo bank and rows).
bool Dflash2Drafter::draft_block(int sess, int32_t anchor, int64_t pos, cudaStream_t s, std::string& err,
                                 const kernels::CandidateDraw* draw_in, bool slot_bank) {
    if (sess < 0 || (size_t) sess >= rings_.size() || head_ == nullptr) {
        err = "dflash2: a draft for a session the drafter does not hold";
        return false;
    }
    if (!has_rings(sess)) { err = "dflash2: a draft for a session without its rings"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    const int B = c_.block, D1 = B - 1;
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    h_meta_[0] = anchor;
    for (int t = 0; t < B; ++t) h_meta_[1 + 3 * t] = h_meta_[2 + 3 * t] = h_meta_[3 + 3 * t] = (int32_t) (pos + t);
    int64_t min_pos = 0;
    bool pos_ok = pos >= 0 && pos + B <= INT_MAX;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        min_pos = std::min(from_[(size_t) sess], pos);
        if (from_[(size_t) sess] > 0 && pos - c_.window < from_[(size_t) sess]) pos_ok = false;
    }
    if (!mask_x_set_) {   // the mask rows once: a draft gathers only its anchor
        const std::vector<int32_t> mk((size_t) D1, c_.mask_id);
        {
            const OnDevice on0(device_);
            if (!draft_ok(cudaMemcpyAsync(tok_ + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, s), err)) return false;
            native_embed()->gather_dev(tok_ + 1, D1, mask_x_, s);
        }
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            cudaMemcpyAsync(tp_.tok + 1, mk.data(), (size_t) D1 * 4, cudaMemcpyHostToDevice, tp_.draft_s);
            native_embed()->gather_dev(tp_.tok + 1, D1, tp_.mask_x, tp_.draft_s);
        }
        mask_x_set_ = true;
    }
    {
        const OnDevice on0(device_);
        // a window keeps drafts (scored tokens), then the anchor: the one kept token the rows may lack
        if (!send_vocab(&anchor, 1, s, err)) return false;
    }
    static const bool graph_on = basalt::core::exp_flag("dflash2_graph", 1) != 0;
    if (graph_on && !draft_graph_off_ && draft_warmed_ && pos_ok && ensure_draft_graph(sess, s)) {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            const cudaError_t le1 = cudaGraphLaunch(tp_.draft_graphs[(size_t) sess], tp_.draft_s);
            if (le1 != cudaSuccess) {
                err = std::string("dflash2 TP=2: rank 1 draft graph launch: ") + cudaGetErrorString(le1);
                return false;
            }
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            const cudaError_t le0 = cudaGraphLaunch(draft_graphs_[(size_t) sess], s);
            if (le0 != cudaSuccess) {
                if (tp_on_) kernels::tp_sync_abort(tp_sync_[0]);
                err = std::string("dflash2: draft graph launch: ") + cudaGetErrorString(le0);
                return false;
            }
        }
    } else {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            record_draft_body_rank(1, sess, pos, min_pos, false, true, tp_.draft_s);
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            record_draft_body_rank(0, sess, pos, min_pos, false, true, s);
        }
        draft_warmed_ = true;
    }
    {
        const OnDevice on0(device_);
        kernels::CandidateDraw draw;
        if (draw_in != nullptr && draw_in->temperature > 0.0f) {
            draw = *draw_in;
            bind_draw_bank(draw, slot_bank ? &sess : nullptr, 0, D1, c_.top_k, q_ids_, q_p_);
        }
        int32_t* const out_ids = slot_bank ? ids_ : solo_ids_;
        kernels::candidate_path(lp_, kernels::kLogprobStride, c_.top_k, selh_, pred_, succ_, c_.rank, tok_, D1, out_ids, conf_, draw,
                                s, nullptr, nullptr, pairs_, {col_of_, pred_all_, succ_all_});
        if (!draft_ok(cudaMemcpyAsync(h_ids_, out_ids, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
            !draft_ok(cudaMemcpyAsync(h_conf_, conf_, (size_t) D1 * 4, cudaMemcpyDeviceToHost, s), err)) return false;
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: draft failed on the device"; return false; }
    }
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++rounds;
    return true;
}

bool Dflash2Drafter::draft_batch(const int* sess, const int32_t* anchor, const int64_t* pos, int count, cudaStream_t s,
                                 std::string& err, const kernels::CandidateDraw* draws) {
    const OnDevice on(device_);
    if (head_ == nullptr || !batch_plan_valid(sess, count)) {
        err = "dflash2: invalid batch draft slots or missing head";
        return false;
    }
    for (int i = 0; i < count; ++i)
        if (!has_rings(sess[i])) {
            err = "dflash2: a draft for a session without its rings";
            return false;
        }
    if (!retire_scratch(err)) return false;
    ++launch_gen_;
    batch_count_ = 0;
    batch_failed_ = batch_synced_ = false;
    if (count == 1) {   // one slot: the solo block's captured graph, its drafts and proposals where a batch's go
        if (!draft_block(sess[0], anchor[0], pos[0], s, err, draws, true)) return false;
        batch_count_ = 1;
        return true;
    }
    scratch_in_flight_ = true;
    scratch_stream_ = s;
    const auto t0 = std::chrono::steady_clock::now();
    if (!send_vocab(anchor, count, s, err)) return false;   // every pass's anchors in one upload
    const int pass = pass_slots();
    for (int i0 = 0; i0 < count; i0 += pass)
        if (!draft_pass(sess + i0, anchor + i0, pos + i0, std::min(pass, count - i0), i0, s, err,
                        draws != nullptr ? draws + i0 : nullptr))
            return false;
    batch_count_ = count;
    ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rounds += count;
    return true;
}

// Static-shaped body of draft_pass up through sel_h + head_topk (+ TP head merge): captured per active slot-set key
// `[out0, sess[0..count-1]]` when use_pos_dev is true (reading each slot's position from the uploaded device pos3 buffer).
void Dflash2Drafter::emit_draft_pass_rank(int rank, const int* sess, const int64_t* pos, const int64_t* min_pos, int count,
                                          int out0, bool use_pos_dev, bool use_pdl, cudaStream_t sr) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    const int64_t N = n_embd_, AQ = (int64_t) n_head_local_ * c_.head_dim, KV = (int64_t) n_kv_local_ * c_.head_dim;
    const int groups = (int) (N / c_.conv_group);
    const std::vector<Layer>& layers = rank == 1 ? tp_.L : L_;
    const auto& all_rings = rank == 1 ? tp_.rings : rings_;
    Lane& ln0 = rank == 1 ? tp_.lane[0] : lane_[0];
    void* act = rank == 1 ? tp_.act : act_;
    float* xn = rank == 1 ? tp_.xn : xn_;
    float* kb = rank == 1 ? tp_.kb : kb_;
    float* vb = rank == 1 ? tp_.vb : vb_;
    float* x = rank == 1 ? tp_.x : x_;
    float* dyn = rank == 1 ? tp_.dyn : dyn_;
    float* q = rank == 1 ? tp_.q : q_;
    float* qo = rank == 1 ? tp_.qo : qo_;
    float* tmp = rank == 1 ? tp_.tmp : tmp_;
    float* g = rank == 1 ? tp_.g : g_;
    float* u = rank == 1 ? tp_.u : u_;
    float* att_scr = rank == 1 ? tp_.att_scr : att_scr_;
    int32_t* tok = rank == 1 ? tp_.tok : tok_;

    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    cudaMemcpyAsync(tok, ht, (size_t) RB * 4 * 4, cudaMemcpyHostToDevice, sr);   // tokens, then positions (3 a row)
    native_embed()->gather_dev(tok, RB, x, sr);
    const int32_t* pos3 = tok + RB;
    kernels::WindowSegs segs;
    segs.n = count;
    for (int i = 0; i <= count; ++i) segs.row0[i] = i * B;
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    kernels::GqaWindowSeg gs[kernels::kWindowSegsMax];
    std::optional<kernels::PdlScope> pdl;
    if (use_pdl) pdl.emplace(true, true);
    for (int l = 0; l < c_.layers; ++l) {
        const Layer& D = layers[(size_t) l];
        wg::norm_pack(x, D.attn_norm, c_.eps, N, RB, act, xn, sr);
        {
            const Mat* w[1] = {&D.conv_a};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, RB, ln0.ws, sr);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_a, act, RB, N, c_.conv_group, sr, &segs);
        {
            const Mat* w[3] = {&D.q, &D.k, &D.v};
            const int64_t r[3] = {AQ, KV, KV};
            float* y[3] = {q, kb, vb};
            gemm(w, r, y, 3, N, act, RB, ln0.ws, sr);
        }
        kernels::PrepSegs ps;   // the blocks' q/k preparation and ring writes in one launch
        ps.n = count;
        for (int i = 0; i <= count; ++i) ps.row0[i] = i * B;
        for (int i = 0; i < count; ++i) {
            const Ring& rg = all_rings[(size_t) sess[i]][(size_t) l];
            ps.kc[i] = rg.k;
            ps.vc[i] = rg.v;
            if (use_pos_dev) {
                ps.cell0[i] = pos3 + (size_t) (i * B) * 3;
                ps.cell_host[i] = 0;
            } else {
                ps.cell_host[i] = pos[i];
            }
            kernels::GqaWindowSeg& gseg = gs[i];
            gseg = kernels::GqaWindowSeg{};
            gseg.k_cache = rg.k;
            gseg.v_cache = rg.v;
            gseg.pos0 = use_pos_dev ? 0 : pos[i];
            gseg.T = B;
            gseg.hi = use_pos_dev ? B : pos[i] + B;
            gseg.window = c_.window;
            gseg.cap = cap_;
            gseg.causal = c_.causal;
            gseg.min_pos = use_pos_dev ? 0 : min_pos[i];
            gseg.pos_dev = use_pos_dev ? pos3 + (size_t) (i * B) * 3 : nullptr;
        }
        kernels::attn_qk_prepare_segs(q, kb, vb, D.q_norm, D.k_norm, c_.eps, rope, pos3, n_head_local_, n_kv_local_, qo, ps, sr,
                                      c_.head_dim, false, cap_);
        kernels::gqa_window_attn_segs(qo, n_head_local_, n_kv_local_, c_.head_dim, gs, count, att_scr, att_cells_, nullptr, sr, true,
                                      static_cast<uint16_t*>(act));
        {
            const Mat* w[1] = {&D.o};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, AQ, act, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, RB * (int) N, tp_sync_[rank], sr);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_a + 2 * N, x, RB, N, c_.conv_group, sr, &segs);
        wg::norm_pack(x, D.post_norm, c_.eps, N, RB, act, xn, sr);
        {
            const Mat* w[1] = {&D.conv_f};
            const int64_t r[1] = {4LL * groups};
            float* y[1] = {dyn};
            gemm(w, r, y, 1, N, act, RB, ln0.ws, sr);
        }
        kernels::dyn_conv2_bf16(xn, dyn, 4LL * groups, D.base_f, act, RB, N, c_.conv_group, sr, &segs);
        if (D.gate.fmt == wg::Format::Nvfp4 && D.up.fmt == wg::Format::Nvfp4) {
            wg::Call gu;
            gu.fmt = wg::Format::Nvfp4;
            gu.K = N;
            gu.n = 2;
            gu.epi = wg::Epilogue::SwiGLU;
            gu.m[0] = {D.gate.w, ff_local_, D.gate.scale, nullptr, ff_local_};
            gu.m[1] = {D.up.w, ff_local_, D.up.scale, nullptr, ff_local_};
            gu.act_out = g;
            wg::gemm(gu, act, RB, ln0.ws, sr);
            const Mat* w[1] = {&D.down};
            const int64_t r[1] = {N};
            float* y[1] = {tmp};
            gemm(w, r, y, 1, ff_local_, g, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
        } else {
            {
                const Mat* w[2] = {&D.gate, &D.up};
                const int64_t r[2] = {ff_local_, ff_local_};
                float* y[2] = {g, u};
                gemm(w, r, y, 2, N, act, RB, ln0.ws, sr, kernels::q8mma::Table::SwiGLU);
            }
            kernels::swiglu_bf16(g, u, act, RB, ff_local_, ff_local_, sr);
            {
                const Mat* w[1] = {&D.down};
                const int64_t r[1] = {N};
                float* y[1] = {tmp};
                gemm(w, r, y, 1, ff_local_, act, RB, ln0.ws, sr, kernels::q8mma::Table::Projection);
            }
        }
        if (tp_on_) kernels::tp_allreduce_f32(tmp, tmp, RB * (int) N, tp_sync_[rank], sr);
        kernels::dyn_conv2_add(tmp, dyn + 2 * groups, 4LL * groups, D.base_f + 2 * N, x, RB, N, c_.conv_group, sr, &segs);
    }
    if (rank == 1) {
        if (tp_.n_base1 > 0 && tp_.topk_scr != nullptr) {
            wg::norm_pack(tp_.x, tp_.norm, c_.eps, N, RB, tp_.act, tp_.xn, sr);
            kernels::head_topk::run(static_cast<const uint16_t*>(tp_.act), count * D1, B, D1, tp_.head_planes, tp_.head_scales,
                                    tp_.head_local_ids, tp_.n_base1, tp_.lp, kernels::kLogprobStride, tp_.topk_scr, sr);
            kernels::tp_dflash2_push_lp(tp_.lp, tp_.head_ids, tp_r1_lp_, count * D1, B, D1,
                                        kernels::kLogprobStride, c_.top_k, tp_sync_[1], sr);
        }
        pdl.reset();
        return;
    }
    // every row through the head's norm (rows 1 .. B - 1 of each block are the candidates), the selector's projection
    wg::norm_pack(x_, norm_, c_.eps, N, RB, act_, xn_, sr);
    if (topk_scr_ != nullptr) {   // rows 1 .. B - 1 of each block
        kernels::head_topk::run(static_cast<const uint16_t*>(act_), count * D1, B, D1, i8_planes_, i8_scales_, head_map(),
                                head_rows(), lp_, kernels::kLogprobStride, topk_scr_, sr);
    } else {   // the head's logits a block at a time (its rows are one block's)
        for (int i = 0; i < count; ++i) {
            const size_t r1 = (size_t) i * B + 1;
            kernels::native_quantize_q8_1(xn_ + r1 * N, hq_, (int) N, D1, sr);
            head_logits(hq_, D1, sr);
            kernels::row_logprobs(logits_, D1, (int) n_vocab_, picks_, c_.top_k, lp_ + r1 * kernels::kLogprobStride, lp_scr_, sr);
        }
    }
    {
        const Mat* w[1] = {&sel_h_};
        const int64_t r[1] = {c_.rank};
        float* y[1] = {selh_};
        gemm(w, r, y, 1, N, act_, RB, lane_[0].ws, sr);
    }
    if (tp_on_ && tp_.n_base1 > 0 && topk_scr_ != nullptr) {
        kernels::tp_dflash2_merge_lp(lp_, tp_r1_lp_, count * D1, B, D1, kernels::kLogprobStride, c_.top_k, tp_sync_[0], sr);
    }
    pdl.reset();
}

// One pass of draft_batch: the blocks of slots out0 .. out0 + count - 1 of the call.  Each pass stages its tokens and
// positions in its own part of the pinned metadata and lands its drafts in its own part of the pinned drafts, so no pass
// waits for the one before it on the host.
bool Dflash2Drafter::draft_pass(const int* sess, const int32_t* anchor, const int64_t* pos, int count, int out0, cudaStream_t s,
                                std::string& err, const kernels::CandidateDraw* draws) {
    const int B = c_.block, D1 = B - 1, RB = B * count;
    if (count < 1 || RB > rows_max_ || count > kernels::kWindowSegsMax || out0 + count > kBatchSlots) {
        err = "dflash2: a batch draft past the drafter's rows";
        return false;
    }
    // the blocks' tokens (the anchor, then the mask token) and positions, one upload
    int32_t* ht = h_meta_ + (size_t) 4 * B * out0;
    int32_t* hp = ht + RB;
    int64_t min_pos[kernels::kWindowSegsMax] = {};
    bool pos_ok = true;
    {
        // pos_ok gates the unclamped graph path (emit_draft_pass_rank runs with min_pos=0 there), so this
        // read must hold from_mu_ like every other from_ access: a concurrent skip_prompt_gap (read
        // worker) or forget_before (slot checkpoint) can raise from_[sess] for the same session.
        std::lock_guard<std::mutex> guard(from_mu_);
        for (int i = 0; i < count; ++i) {
            if (pos[i] < 0 || pos[i] + B > INT_MAX) pos_ok = false;
            const int64_t f = from_[(size_t) sess[i]];
            min_pos[i] = std::min(f, pos[i]);
            if (f > 0 && pos[i] - c_.window < f) pos_ok = false;
        }
    }
    for (int i = 0; i < count; ++i)
        for (int t = 0; t < B; ++t) {
            ht[i * B + t] = t == 0 ? anchor[i] : c_.mask_id;
            int32_t* p3 = hp + (size_t) (i * B + t) * 3;
            p3[0] = p3[1] = p3[2] = (int32_t) (pos[i] + t);
        }
    bool launched_graph = false;
    if (df_batch_graph_on_ && pos_ok && topk_scr_ != nullptr) {
        std::vector<int> key;
        key.reserve((size_t) count + 1);
        key.push_back(out0);
        for (int i = 0; i < count; ++i) key.push_back(sess[i]);
        BatchGraph* bg = nullptr;
        for (BatchGraph& g : batch_graphs_)
            if (g.key == key) { bg = &g; break; }
        if (bg == nullptr && batch_graphs_.size() < 16) {
            batch_graphs_.push_back(BatchGraph{key, nullptr, nullptr, false});
            bg = &batch_graphs_.back();
        }
        auto launch_pair = [&](BatchGraph& g) -> bool {
            if (g.exec == nullptr || (tp_on_ && g.exec1 == nullptr)) return false;
            if (tp_on_) {
                const OnDevice on1(tp_.dev);
                const cudaError_t le1 = cudaGraphLaunch(g.exec1, tp_.draft_s);
                if (le1 != cudaSuccess) {
                    basalt::log::warn("basalt dflash2", "TP=2 rank 1 batch draft graph launch failed (%s); falling back to eager",
                                      cudaGetErrorString(le1));
                    cudaGraphExecDestroy(g.exec1);
                    g.exec1 = nullptr;
                    {
                        const OnDevice on0(device_);
                        cudaGraphExecDestroy(g.exec);
                        g.exec = nullptr;
                    }
                    return false;
                }
                cudaEventRecord(tp_.draft_done, tp_.draft_s);
            }
            {
                const OnDevice on0(device_);
                const cudaError_t le0 = cudaGraphLaunch(g.exec, s);
                if (le0 == cudaSuccess) return true;
                if (tp_on_) {
                    // Rank 1 already launched its paired graph; abort any spinning all-reduce before reporting failure.
                    kernels::tp_sync_abort(tp_sync_[0]);
                    err = std::string("dflash2 TP=2: rank 0 batch draft graph launch failed: ") + cudaGetErrorString(le0);
                    return false;
                }
                basalt::log::warn("basalt dflash2", "batch draft graph launch failed (%s); falling back to eager",
                                  cudaGetErrorString(le0));
                cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
                return false;
            }
        };
        if (bg != nullptr && bg->exec != nullptr && (!tp_on_ || bg->exec1 != nullptr)) {
            launched_graph = launch_pair(*bg);
            if (!err.empty()) return false;
        } else if (!batch_warmed_) {
            batch_warmed_ = true;
        } else if (bg != nullptr && !bg->tried) {
            bg->tried = true;
            const int64_t min_mb = (int64_t) basalt::core::exp_flag("df_graph_min_mb", 450);
            auto check_vram = [&](int dev_id) {
                const OnDevice on(dev_id);
                size_t vfree = 0, vtot = 0;
                const bool ok_v = basalt::core::gpu_mem_info(&vfree, &vtot) == cudaSuccess &&
                                  (min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull);
                if (!ok_v) (void) cudaGetLastError();
                return ok_v;
            };
            auto capture_rank = [&](int rank, cudaStream_t sr, cudaGraphExec_t& out, size_t& nnodes, long& pdl_n) -> bool {
                const OnDevice on(rank == 1 ? tp_.dev : device_);
                if (cudaStreamSynchronize(sr) != cudaSuccess ||
                    cudaStreamBeginCapture(sr, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
                    (void) cudaGetLastError();
                    return false;
                }
                kernels::pdl_count() = 0;
                emit_draft_pass_rank(rank, sess, pos, nullptr, count, out0, true, true, sr);
                pdl_n = kernels::pdl_count();
                cudaGraph_t graph = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(sr, &graph);
                if (ce != cudaSuccess || graph == nullptr) {
                    if (graph != nullptr) cudaGraphDestroy(graph);
                    (void) cudaGetLastError();
                    return false;
                }
                (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
                cudaGraphExec_t exec = nullptr;
                const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
                cudaGraphDestroy(graph);
                if (ie != cudaSuccess || exec == nullptr ||
                    cudaGraphUpload(exec, sr) != cudaSuccess ||
                    cudaStreamSynchronize(sr) != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (exec != nullptr) cudaGraphExecDestroy(exec);
                    return false;
                }
                out = exec;
                return true;
            };
            const bool vram_ok = check_vram(device_) && (!tp_on_ || check_vram(tp_.dev));
            if (vram_ok) {
                cudaGraphExec_t ex0 = nullptr, ex1 = nullptr;
                size_t nn0 = 0, nn1 = 0;
                long pdl0 = 0, pdl1 = 0;
                const bool ok0 = capture_rank(0, s, ex0, nn0, pdl0);
                const bool ok1 = ok0 && (!tp_on_ || capture_rank(1, tp_.draft_s, ex1, nn1, pdl1));
                if (ok0 && ok1) {
                    bg->exec = ex0;
                    bg->exec1 = ex1;
                    basalt::log::info("basalt dflash2", "captured%s batch draft graph (count=%d, %zu nodes, %ld PDL)",
                                      tp_on_ ? " TP=2" : "", count, nn0, pdl0);
                    launched_graph = launch_pair(*bg);
                    if (!err.empty()) return false;
                } else {
                    if (ex0 != nullptr) { const OnDevice on0(device_); cudaGraphExecDestroy(ex0); }
                    if (ex1 != nullptr) { const OnDevice on1(tp_.dev); cudaGraphExecDestroy(ex1); }
                }
            }
        }
    }
    if (!launched_graph) {
        if (tp_on_) {
            const OnDevice on1(tp_.dev);
            emit_draft_pass_rank(1, sess, pos, min_pos, count, out0, false, true, tp_.draft_s);
            cudaEventRecord(tp_.draft_done, tp_.draft_s);
        }
        {
            const OnDevice on0(device_);
            emit_draft_pass_rank(0, sess, pos, min_pos, count, out0, false, true, s);
        }
    }
    {
        const OnDevice on0(device_);
        const kernels::CandidateDraw* d_draws = nullptr;
        if (draws != nullptr) {
            kernels::CandidateDraw* hd = h_draws_ + out0;
            for (int i = 0; i < count; ++i) {
                hd[i] = draws[i];
                bind_draw_bank(hd[i], sess, i, D1, c_.top_k, q_ids_, q_p_);
            }
            if (!draft_ok(cudaMemcpyAsync(d_draws_ + out0, hd, (size_t) count * sizeof(*hd), cudaMemcpyHostToDevice, s), err))
                return false;
            d_draws = d_draws_ + out0;
        }
        int32_t* pass_ids = ids_ + (size_t) out0 * (size_t) D1;
        float* pass_conf = conf_ + (size_t) out0 * (size_t) D1;
        kernels::candidate_path_slots(lp_ + (size_t) kernels::kLogprobStride, kernels::kLogprobStride, c_.top_k, selh_ + (size_t) c_.rank,
                                      pred_, succ_, c_.rank, tok_, D1, pass_ids, pass_conf, count, (int64_t) B * kernels::kLogprobStride,
                                      (int64_t) B * c_.rank, B, D1, s, {col_of_, pred_all_, succ_all_}, d_draws);
        if (!draft_ok(cudaMemcpyAsync(h_ids_ + (size_t) out0 * D1, pass_ids, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err) ||
            !draft_ok(cudaMemcpyAsync(h_conf_ + (size_t) out0 * D1, pass_conf, (size_t) count * D1 * 4, cudaMemcpyDeviceToHost, s), err))
            return false;
        if (cudaGetLastError() != cudaSuccess) { err = "dflash2: batch draft failed on the device"; return false; }
    }
    return true;
}

bool Dflash2Drafter::take_batch(uint64_t gen, int i, cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    if (gen == 0 || gen != launch_gen_ || batch_failed_ || i < 0 || i >= batch_count_) {
        err = "dflash2: unavailable batch draft readback";
        return false;
    }
    if (!batch_synced_) {
        scratch_in_flight_ = false;
        {
            const OnDevice on0(device_);
            batch_failed_ = !draft_ok(cudaStreamSynchronize(s), err);
        }
        if (!batch_failed_ && tp_on_) {
            const OnDevice on1(tp_.dev);
            batch_failed_ = !draft_ok(cudaEventSynchronize(tp_.draft_done), err);
        }
        if (batch_failed_) return false;
        batch_synced_ = true;
    }
    const int D1 = drafts(), n = std::min(D1, max_n);
    std::copy(h_ids_ + (size_t) i * D1, h_ids_ + (size_t) i * D1 + n, ids);
    std::copy(h_conf_ + (size_t) i * D1, h_conf_ + (size_t) i * D1 + n, conf);
    out_n = n;
    return true;
}

bool Dflash2Drafter::take(cudaStream_t s, int32_t* ids, float* conf, int max_n, int& out_n, std::string& err) {
    out_n = 0;
    scratch_in_flight_ = false;
    {
        const OnDevice on0(device_);
        if (!draft_ok(cudaStreamSynchronize(s), err)) return false;
    }
    if (tp_on_) {
        const OnDevice on1(tp_.dev);
        if (!draft_ok(cudaEventSynchronize(tp_.draft_done), err)) return false;
    }
    const int n = std::min(drafts(), max_n);
    std::copy(h_ids_, h_ids_ + n, ids);
    std::copy(h_conf_, h_conf_ + n, conf);
    out_n = n;
    return true;
}

}  // namespace basalt::core
