#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    bool ok = false;
    // Early return or exception skips Run::finish(); Chunk has already unwound and joined the
    // issuer thread while Run's OnDevice guard is still active. Abort any shared TP PLE wait before
    // Run::~Run() blocks on ple_next, then drain all prefill streams so callers can safely refill
    // borrowed cache slots, preserving the first error.
    struct FailDrain {
        Run& run;
        bool& ok;
        ~FailDrain() noexcept {
            if (ok) return;
            if (run.m.tp_ple != nullptr) {
                try {
                    run.m.tp_ple->abort();
                } catch (...) {}
            }
            auto drain = [&](cudaStream_t stream) noexcept {
                const cudaError_t st = cudaStreamSynchronize(stream);
                if (st != cudaSuccess) {
                    try {
                        if (run.err.empty()) run.err = std::string("prefill: ") + cudaGetErrorString(st);
                    } catch (...) {}
                    (void) cudaGetLastError();
                }
            };
            if (run.ss.kv_disk != nullptr) {
                try {
                    std::string ferr;
                    if (!run.ss.kv_disk->wait_async_flush(ferr) && run.err.empty()) run.err = ferr;
                } catch (...) {}
            }
            drain(run.m.cs);
            if (run.m.copy != nullptr) drain(run.m.copy);
            if (run.m.history_copy != nullptr) drain(run.m.history_copy);
            run.m.history_busy = false;
            if (run.m.cpu_s != nullptr) drain(run.m.cpu_s);
            if (run.m.dq_s != nullptr) drain(run.m.dq_s);
            if (const cudaError_t last = cudaGetLastError(); last != cudaSuccess) {
                try {
                    if (run.err.empty()) run.err = std::string("prefill: ") + cudaGetErrorString(last);
                } catch (...) {}
            }
        }
    } fail_drain{run, ok};
    ok = run.execute();
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    owner.rows_in_place_ = false;
    if (m.tp_sync != nullptr && basalt::kernels::tp_sync_timed_out(*m.tp_sync)) {
        err = "tensor mode: prefill link is aborted and must be recovered before reuse";
        return false;
    }
    if (m.hist_on && !rows_in_place) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed here, on this thread: a warm-up running
    // beside the prompt path's own launches can stall the driver's submission path; none during a beside read
    if (ple_batch && !owner.beside_) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
            const int64_t cl = chunk_len(c0), sb = std::min(cl, sb_max);
            for (const int64_t rows : {sb, cl % sb})
                if (rows > 0 && rows != 4096 && rows != 16384 && rows != 32768) basalt::prefill::Gemm::warm_ple_products(rows);
        }
    }
    bool grouped_handled = false;
    const bool grouped_ok = execute_grouped(grouped_handled);
    if (grouped_handled) return grouped_ok;
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        // The drain names an error at the boundary it was first seen at, and fails the read on it; a clean drain
        // proves nothing on its own - a queued kernel may not have faulted yet.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
            err = "prefill: a CUDA error was pending between chunks";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (m.tp_sync != nullptr && basalt::kernels::tp_sync_timed_out(*m.tp_sync)) {
        err = "tensor mode: an all-reduce between the cards timed out in this prompt; the link resets before the next one";
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (ss.kv_disk != nullptr && !ss.kv_disk->wait_async_flush(err)) return false;
    if (!m.sync_history_copy(err)) return false;
    // The drains run at the top of a chunk or layer: after the last layer's work, nothing else would.
    if (!core::cuda_drain_error("an error was first seen after the prompt read's last layer")) {
        err = "prefill: a CUDA error was pending after the last layer";
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    if (!grouped || grouped_last) ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    const auto& la = basalt::kernels::loop_adapter();
    const int64_t step_lo = la.loaded() ? 0 : c_lb;
    const int64_t last = la.loaded() ? la.n_steps() : c_le;
    for (int64_t step = step_lo; step < last; ++step) {
        // As at the chunk boundaries, and without it a one-chunk read's layers have no bounded interval - the
        // chunk loop's drain ran before any of them.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's layers")) {
            err = "prefill: a CUDA error was pending between layers";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        cur_step = step;
        const int64_t l = la.loaded() ? la.step(step).phys_layer : step;
        if (!layer(l)) return false;
        if (c0 == 0) {   // this run's first chunk: c0 is the offset within it, pos0 the absolute one
            static const bool per_layer = [] {
                const char* v = std::getenv("BASALT_PREFILL_CHECKPOINT");
                return v != nullptr && std::string(v) == "layers";
            }();
            if (per_layer || step == step_lo) {
                char what[96];
                if (per_layer)
                    std::snprintf(what, sizeof what, "a prompt layer (layer %lld) of the first chunk", (long long) l);
                else
                    std::snprintf(what, sizeof what, "the first prompt layer's kernels");
                // the checkpoint logs the error under `what`; a sticky failure poisons the context, so end the
                // process - the server restarts it on the next request, as after any error exit.  Beside the windows
                // only this run's stream is waited for: the device refuses a wait while another thread captures a graph
                if (!core::cuda_checkpoint(what, owner.beside_ ? m.cs : nullptr)) core::end_engine(1);
            }
        }
        if (!la.loaded()) continue;
        const auto& st = la.step(step);
        if (st.is_prelude_end) {
            r_widen(m.Rb, T * D, m.cs);
            if (cudaMemcpyAsync(m.loop_anchor, m.R, (size_t) T * D * sizeof(float),
                                cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                err = "prefill: loop anchor copy failed";
                return false;
            }
            r_narrow(m.Rb, T * D, m.cs);
        }
        if (st.is_core_end) {
            r_widen(m.Rb, T * D, m.cs);
            if (st.pass == 0 && la.loopcd_omega() != 0.0f && m.loop_m0 != nullptr) {
                if (cudaMemcpyAsync(m.loop_m0, m.R, (size_t) T * D * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: loop m0 copy failed";
                    return false;
                }
            }
            if (st.pass == la.num_passes() - 1 && la.loopcd_omega() != 0.0f) {
                const float* m_ref = la.loopcd_ref_penult() ? m.loop_mprev : m.loop_m0;
                basalt::kernels::loop_cd_hidden(m.R, m_ref, m.R, HC, N, T, la.loopcd_omega(), true,
                                                la.loopcd_outlier_thresh(), EPS, m.cs);
            }
            if (st.pass + 1 < la.num_passes()) {
                if (cudaMemcpyAsync(m.loop_mprev, m.R, (size_t) T * D * sizeof(float),
                                    cudaMemcpyDeviceToDevice, m.cs) != cudaSuccess) {
                    err = "prefill: loop mprev copy failed";
                    return false;
                }
                const int next_pass = st.pass + 1;
                const int64_t rk = la.rank();
                float* rms_a = m.loop_rms;
                float* rms_s = m.loop_rms + (size_t) T * HC;
                basalt::kernels::loop_entry_prep_bf16(m.loop_anchor, m.loop_mprev, la.d_entry_norm_a,
                                                      la.d_entry_norm_s, m.loop_cat16, rms_a, rms_s, HC, N, T, EPS,
                                                      m.cs);
                m.gemm.bf16(m.loop_cat16, la.d_entry_a, m.loop_mid, T, rk, 2 * D);
                basalt::kernels::loop_f32_to_bf16(m.loop_mid, m.loop_mid16, T * rk, m.cs);
                m.gemm.bf16(m.loop_mid16, la.d_entry_b, m.loop_delta, T, D, rk);
                basalt::kernels::loop_entry_finish(m.loop_anchor, m.loop_mprev, la.d_entry_norm_s, rms_a, rms_s,
                                                   m.loop_delta, la.d_entry_gs_tanh[(size_t) next_pass],
                                                   la.d_entry_gm_eff[(size_t) next_pass], m.R, HC, N, T,
                                                   la.delta_rms_match(), EPS, m.cs);
                normed = false;
            }
            r_narrow(m.Rb, T * D, m.cs);
        }
    }
    return true;
}

}  // namespace basalt::prefill
