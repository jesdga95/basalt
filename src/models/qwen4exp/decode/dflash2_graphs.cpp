// src/models/qwen4exp/decode/dflash2_graphs.cpp - selector context mirror and CUDA-graph capture helpers for
// DFlash 2 solo commit and batched commit_window passes (solo draft graph lives in dflash2_solo.cpp).
#include "basalt/models/qwen4exp/decode/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/compiler.hpp"

#include <atomic>
#include <climits>
#include <cstring>
#include <optional>

namespace basalt::core {
namespace wg = basalt::kernels::wgemm;

namespace {

constexpr size_t kMaxCommitWinGraphs = 16;

}  // namespace

bool Dflash2Drafter::vram_allows_graph() {
    size_t vfree = 0, vtot = 0;
    const int64_t min_mb = (int64_t) basalt::core::exp_flag("df_graph_min_mb", 450);
    if (basalt::core::gpu_mem_info(&vfree, &vtot) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return min_mb <= 0 || vfree >= (size_t) min_mb * 1048576ull;
}

void Dflash2Drafter::sync_selector_ctx(const Dflash2CtxRows::Upload& u, cudaStream_t s) {
    if (u.spans == 0 || ctx_slot_dev_ == nullptr || pred_rw_ == nullptr || succ_rw_ == nullptr || col_of_rw_ == nullptr ||
        pred_all_ == nullptr || succ_all_ == nullptr || vocab_map_.ctx_ring_dev() == nullptr)
        return;
    const int count = (int) (u.n[0] + u.n[1]);
    kernels::selector_ctx_sync(vocab_map_.ctx_ring_dev(), (int) u.first[0], count, (int) Dflash2CtxRows::kRows, ctx_slot_dev_,
                               (int) vocab_map_.base_rows(), c_.rank, pred_rw_, succ_rw_, pred_all_, succ_all_, col_of_rw_, s);
}

bool Dflash2Drafter::can_inline_commit(int sess, int n) const {
    return graphs_ && n > 0 && n <= lane_[0].rows && has_rings(sess) && lane_[0].d_commit_pos != nullptr &&
           lane_[0].h_commit_pos != nullptr;
}

bool Dflash2Drafter::record_inline_commit(int sess, int n, cudaStream_t s, bool allow_pdl, std::string& err) {
    if (!can_inline_commit(sess, n) || s == nullptr) return false;
    return emit_commit_body(sess, n, s, err, allow_pdl);
}

void Dflash2Drafter::stage_inline_commit(int sess, int n, int64_t pos) {
    if (n <= 0 || lane_[0].h_commit_pos == nullptr) return;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        if (sess >= 0 && (size_t) sess < from_.size()) from_[(size_t) sess] = std::min(from_[(size_t) sess], pos);
    }
    int32_t* hp = lane_[0].h_commit_pos;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
}

bool Dflash2Drafter::emit_commit_body(int sess, int n, cudaStream_t s, std::string& err, bool allow_pdl) {
    (void) err;
    Lane& ln = lane_[0];
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    kernels::copy_i32_from_mapped(ln.pos3, ln.d_commit_pos, (int64_t) n * 3, s);
    std::optional<kernels::PdlScope> pdl(std::in_place, allow_pdl, true);
    {
        const Mat* w[1] = {&fc_};
        const int64_t r[1] = {N};
        float* y[1] = {ln.ctx};
        gemm(w, r, y, 1, K, ln.taps, n, ln.ws, s, kernels::q8mma::Table::Fc);
    }
    wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, n, ln.act, nullptr, s);
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    const int per = kv_layers(ln, n);
    for (int l0 = 0; l0 < c_.layers; l0 += per) {
        const int l1 = std::min(c_.layers, l0 + per);
        kv_project(ln, n, l0, l1, s);
        for (int l = l0; l < l1; ++l) {
            const Layer& D = L_[(size_t) l];
            const Ring& rg = rings_[(size_t) sess][(size_t) l];
            kernels::attn_qk_prepare(nullptr, ln.kb + (size_t) (l - l0) * n * KV, ln.vb + (size_t) (l - l0) * n * KV, nullptr,
                                     D.k_norm, c_.eps, rope, ln.pos3, n, 0, c_.n_kv, nullptr, rg.k, rg.v, 0, s, c_.head_dim,
                                     false, cap_, ln.pos3);
        }
    }
    pdl.reset();
    return true;
}

bool Dflash2Drafter::warm_commit_graphs_impl(int sess, std::string& err) {
    if (!graphs_ || !has_rings(sess) || lane_[0].d_commit_pos == nullptr || own_ == nullptr) return true;
    if (!vram_allows_graph()) return true;
    const int max_n = std::min(c_.block, lane_[0].rows);
    int captured = 0;
    for (int n = 1; n <= max_n; ++n) {
        bool exists = false;
        for (const CommitGraph& g : commit_graphs_)
            if (g.sess == sess && g.n == n && g.exec != nullptr) { exists = true; break; }
        if (exists) continue;
        if (cudaStreamBeginCapture(own_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        const bool emitted = emit_commit_body(sess, n, own_, err);
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(own_, &graph);
        if (!emitted || ce != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            (void) cudaGetLastError();
            break;
        }
        cudaGraphExec_t exec = nullptr;
        const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
        cudaGraphDestroy(graph);
        if (ie != cudaSuccess || exec == nullptr || cudaGraphUpload(exec, own_) != cudaSuccess ||
            cudaStreamSynchronize(own_) != cudaSuccess) {
            (void) cudaGetLastError();
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            break;
        }
        commit_graphs_.push_back(CommitGraph{sess, n, exec});
        ++captured;
    }
    if (captured > 0)
        basalt::log::info("basalt dflash2", "captured %d solo commit graphs for session %d (n=1..%d)", captured, sess, max_n);
    return true;
}

bool Dflash2Drafter::try_commit_after_graph(cudaEvent_t after, int sess, int n, int64_t pos, cudaStream_t s,
                                            std::string& err, bool& ok) {
    ok = false;
    if (!graphs_ || pos < 0 || pos + n > INT_MAX || lane_[0].h_commit_pos == nullptr) return false;
    if (early_done_recorded_ && cudaEventQuery(early_done_) != cudaSuccess) return false;
    cudaGraphExec_t exec = nullptr;
    for (const CommitGraph& g : commit_graphs_)
        if (g.sess == sess && g.n == n && g.exec != nullptr) { exec = g.exec; break; }
    if (exec == nullptr) return false;
    {
        std::lock_guard<std::mutex> guard(from_mu_);
        from_[(size_t) sess] = std::min(from_[(size_t) sess], pos);
    }
    int32_t* hp = lane_[0].h_commit_pos;
    for (int t = 0; t < n; ++t) hp[t * 3] = hp[t * 3 + 1] = hp[t * 3 + 2] = (int32_t) (pos + t);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    if (cudaStreamWaitEvent(early_, after, 0) != cudaSuccess || cudaGraphLaunch(exec, early_) != cudaSuccess ||
        cudaEventRecord(early_done_, early_) != cudaSuccess || cudaStreamWaitEvent(s, early_done_, 0) != cudaSuccess) {
        err = std::string("dflash2: commit graph launch failed: ") + cudaGetErrorString(cudaGetLastError());
        ok = false;
        return true;
    }
    early_done_recorded_ = true;
    ok = true;
    return true;
}

bool Dflash2Drafter::try_commit_window_graph(const int* sess, const int* row0, const int* n, const int64_t* pos, int count,
                                             int T, cudaStream_t s, std::string& err, bool& ok) {
    ok = false;
    if (!df_batch_graph_on_ || lane_[0].h_cw_pos == nullptr) return false;
    if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaEventQuery(lane0_ev_) != cudaSuccess) return false;
    for (int i = 0; i < count; ++i)
        if (pos[i] < 0 || pos[i] + n[i] > INT_MAX) return false;
    std::vector<int> key;
    key.reserve((size_t) count * 3 + 1);
    key.push_back(count);
    for (int i = 0; i < count; ++i) key.push_back(sess[i]);
    for (int i = 0; i < count; ++i) key.push_back(row0[i]);
    for (int i = 0; i < count; ++i) key.push_back(n[i]);
    BatchGraph* cg = nullptr;
    for (BatchGraph& g : commit_win_graphs_)
        if (g.key == key) { cg = &g; break; }
    if (cg == nullptr && commit_win_graphs_.size() < kMaxCommitWinGraphs) {
        commit_win_graphs_.push_back(BatchGraph{key, nullptr, false});
        cg = &commit_win_graphs_.back();
    }
    Lane& ln = lane_[0];
    const auto stage_cw_pos = [&] {
        int32_t* hp = ln.h_cw_pos;
        std::memset(hp, 0, (size_t) T * 3 * sizeof(int32_t));
        for (int i = 0; i < count; ++i)
            for (int t = 0; t < n[i]; ++t) {
                int32_t* h = hp + (size_t) (row0[i] + t) * 3;
                h[0] = h[1] = h[2] = (int32_t) (pos[i] + t);
            }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
    };
    if (cg != nullptr && cg->exec != nullptr) {
        stage_cw_pos();
        if (lane0_ev_recorded_ && lane0_ev_ != nullptr && cudaStreamWaitEvent(s, lane0_ev_, 0) != cudaSuccess) {
            err = "dflash2: waiting on lane-0 event failed";
            return true;
        }
        if (cudaGraphLaunch(cg->exec, s) != cudaSuccess) {
            (void) cudaGetLastError();
            cudaGraphExecDestroy(cg->exec);
            cg->exec = nullptr;
            return false;
        }
        if (lane0_ev_ != nullptr) {
            if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
                err = "dflash2: recording lane-0 event failed";
                return true;
            }
            lane0_ev_recorded_ = true;
        }
        ok = true;
        return true;
    }
    if (!cw_warmed_) {
        cw_warmed_ = true;
        return false;
    }
    if (cg == nullptr || cg->tried || !vram_allows_graph()) return false;
    cg->tried = true;
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("dflash2: commit_window sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return true;
    }
    const int64_t N = n_embd_, KV = (int64_t) c_.n_kv * c_.head_dim, K = tap_ld();
    kernels::RopeSpec rope;
    rope.rot = c_.head_dim;
    rope.theta = c_.theta;
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    kernels::copy_i32_from_mapped(ln.pos3, ln.d_cw_pos, (int64_t) T * 3, s);
    {
        const kernels::PdlScope pdl(true, true);
        {
            const Mat* w[1] = {&fc_};
            const int64_t r[1] = {N};
            float* y[1] = {ln.ctx};
            gemm(w, r, y, 1, K, ln.taps, T, ln.ws, s, kernels::q8mma::Table::Fc);
        }
        wg::norm_pack(ln.ctx, hidden_norm_, c_.eps, N, T, ln.act, nullptr, s);
        const int per = kv_layers(ln, T);
        for (int l = 0; l < c_.layers; ++l) {
            const Layer& D = L_[(size_t) l];
            const int l0 = l - l % per;
            if (l == l0) kv_project(ln, T, l0, std::min(c_.layers, l0 + per), s);
            const float* kb = ln.kb + (size_t) (l - l0) * T * KV;
            const float* vb = ln.vb + (size_t) (l - l0) * T * KV;
            kernels::PrepSegs ps;
            ps.n = count;
            for (int i = 0; i < count; ++i) {
                const Ring& rg = rings_[(size_t) sess[i]][(size_t) l];
                ps.row0[i] = row0[i];
                ps.kc[i] = rg.k;
                ps.vc[i] = rg.v;
                ps.cell0[i] = ln.pos3 + (size_t) row0[i] * 3;
                ps.cell_host[i] = 0;
            }
            ps.row0[count] = T;
            kernels::attn_qk_prepare_segs(nullptr, kb, vb, nullptr, D.k_norm, c_.eps, rope, ln.pos3, 0, c_.n_kv, nullptr, ps, s,
                                          c_.head_dim, false, cap_);
        }
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(s, &graph);
    if (ce != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) cudaGraphDestroy(graph);
        (void) cudaGetLastError();
        return false;
    }
    cudaGraphExec_t exec = nullptr;
    size_t nnodes = 0;
    (void) cudaGraphGetNodes(graph, nullptr, &nnodes);
    const cudaError_t ie = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess || exec == nullptr || cudaGraphUpload(exec, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        return false;
    }
    cg->exec = exec;
    basalt::log::info("basalt dflash2", "captured commit_window graph (count=%d, T=%d, %zu nodes)", count, T, nnodes);
    stage_cw_pos();
    if (cudaGraphLaunch(exec, s) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (lane0_ev_ != nullptr) {
        if (cudaEventRecord(lane0_ev_, s) != cudaSuccess) {
            err = "dflash2: recording lane-0 event failed";
            return true;
        }
        lane0_ev_recorded_ = true;
    }
    ok = true;
    return true;
}

}  // namespace basalt::core
