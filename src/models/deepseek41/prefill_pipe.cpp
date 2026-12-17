// src/models/deepseek41/prefill_pipe.cpp - the first layers of a long chunk on a peer pair as two interleaved
// sub-chunks (PrefillImpl::pipe_layers).
#include "models/deepseek41/prefill_impl.hpp"

namespace basalt::models::deepseek41 {

int PrefillImpl::pipe_layers(int T, int64_t pos0, int off, int n_run, int yl, bool pictures, const HcArgs& hca,
                             const RouterArgs& ra, const std::function<bool(int)>& stage_ahead,
                             const std::function<bool(size_t)>& stage_one, const std::function<bool()>& stage_wait,
                             const std::vector<uint8_t>& staged, bool* held, float*& pre_prev) {
    piped_ = false;
    if (nc_ != 1 || pictures || !dump_dir_.empty() || !cd_[0].ffn) return 0;
    const int P = yl > 0 ? std::min(yl, n_run) : n_run;
    const int r = ((T / 2 + 512) / 1024) * 1024;
    if (P < 2 || r < 1024 || T - r < 1024) return 0;
    Card& cd = cd_[0];
    cudaStream_t st = st_[0];
    core::OnDevice here(dev_[0]);
    if (T - r < kDsparkWindow || !cd.ffn->pipe_open(T, r, P)) return 0;
    piped_ = true;
    const size_t n = (size_t) g_.n_embd;
    const int K = g_.n_used, NE = g_.n_expert;
    const EngramInfo& en = m_.pack().engram;
    const int n_cols = en.hash.n_cols();
    std::string err;
    auto rows_of = [&](int s, int& r0, int& Tx) {
        r0 = s ? r : 0;
        Tx = s ? T - r : r;
    };
    // sub-chunk s of layer il up to its routing: Engram, attention, the FFN's mix and norm, router, shared, its
    // peer share started
    const auto front = [&](int il, int s) -> bool {
        int r0, Tx;
        rows_of(s, r0, Tx);
        float* const x = cd.x + (size_t) r0 * 4 * n;
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if (en.layers[k] != il) continue;
            if (s == 0) {
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                if (!stage_wait()) return false;
                cudaEventRecord(cd.wait_ev[2 * k], st);
                if (cudaStreamWaitEvent(st, cd.stage_ready, 0) != cudaSuccess) return fail("cannot wait for the Engram rows");
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
            }
            const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
            const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
            if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
            const int in = n_cols * 256;
            float* const kv = cd.ffn->pipe_scratch(s);
            const float* const rows = cd.rows_all + (size_t) r0 * in;
            if (!cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, rows, Tx, kv, st))
                for (int t0 = 0; t0 < Tx; t0 += 8) {
                    const int nc = std::min(8, Tx - t0);
                    dense_f32(*kvw, rows + (size_t) t0 * in, cd.q8, kv + (size_t) t0 * 5 * n, in, (int) (5 * n), nc, st);
                }
            EngramArgs ea;
            ea.n_embd = (int) n;
            engram_apply(kv, (const float*) gw->ptr, nullptr, Tx, ea, x, st);
            if (s == 1) {
                if (cudaEventRecord(cd.stage_free, st) != cudaSuccess) return fail("cannot record the Engram rows' use");
                held[0] = false;
                if (!stage_ahead(il)) return false;
            }
        }
        // the drafter's features are the chunk's last rows: sub-chunk 1's
        if (s == 1 && layer_tap) layer_tap(il, x, Tx, st);
        hc_mixes_prompt(x, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), Tx,
                        hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
        if (il > 0) {
            hc_pre_rms_norm(x, cd.coef_f[(il - 1) & 1] + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Tx,
                            (int) n, g_.rms_eps, cd.cur + (size_t) r0 * n, cd.normed + (size_t) r0 * n, st);
        } else {   // the first layer's collapse input is each token's stream 0
            cudaMemcpy2DAsync(cd.cur + (size_t) r0 * n, n * sizeof(float), x, 4 * n * sizeof(float), n * sizeof(float),
                              (size_t) Tx, cudaMemcpyDeviceToDevice, st);
            rms_norm(cd.cur + (size_t) r0 * n, wf(il, "attn_norm.weight"), Tx, (int) n, g_.rms_eps,
                     cd.normed + (size_t) r0 * n, st);
        }
        if (s == 0) cudaEventRecord(ev_[(size_t) il * 3], st);
        if (!op_[0]->attention_part(il, pos0, T, r0, Tx, cd.normed + (size_t) r0 * n, cd.attn + (size_t) r0 * n, st, err))
            return fail(err);
        hc_post(cd.attn + (size_t) r0 * n, x, cd.coef_a + (size_t) r0 * kHcCoef, kHcCoef, Tx, (int) n,
                cd.x2 + (size_t) r0 * 4 * n, st);
        float* const coef_f = cd.coef_f[il & 1] + (size_t) r0 * kHcCoef;
        hc_mixes_prompt(cd.x2 + (size_t) r0 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                        wf(il, "hc_ffn_base.weight"), Tx, hca, cd.hc_ws, coef_f, st);
        hc_pre_rms_norm(cd.x2 + (size_t) r0 * 4 * n, cd.coef_a + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"),
                        Tx, (int) n, g_.rms_eps, cd.cur + (size_t) r0 * n, cd.normed + (size_t) r0 * n, st);
        const float* bias = wf(il, "exp_probs_b.bias");
        const float* nx = cd.normed + (size_t) r0 * n;
        if (Tx >= 256 && n % 32 == 0) {
            kernels::f32_rows_dot(nx, wf(il, "ffn_gate_inp.weight"), cd.rlogits + (size_t) r0 * NE, Tx, NE, (int64_t) n, st);
            router_select(cd.rlogits + (size_t) r0 * NE, bias, Tx, ra, cd.ids + (size_t) r0 * K, cd.rw + (size_t) r0 * K, st);
        } else {
            router(nx, wf(il, "ffn_gate_inp.weight"), bias, Tx, ra, cd.rlogits + (size_t) r0 * NE, cd.ids + (size_t) r0 * K,
                   cd.rw + (size_t) r0 * K, st);
        }
        cd.ffn->pipe_ids(s, cd.ids, st);
        if (!cd.ffn->shared(il, Tx, nx, cd.sh + (size_t) r0 * n, st, err)) return fail(err);
        if (!cd.ffn->pipe_route(il, s, cd.normed, cd.rw, st, err)) return fail(err);
        return true;
    };
    // sub-chunk s of layer il from its experts' sum on: the layer's output rows
    const auto back = [&](int il, int s) -> bool {
        int r0, Tx;
        rows_of(s, r0, Tx);
        if (!cd.ffn->pipe_finish(il, s, cd.rw, cd.moe, st, err)) return fail(err);
        add(cd.moe + (size_t) r0 * n, cd.sh + (size_t) r0 * n, cd.sum + (size_t) r0 * n, (int) (Tx * n), st);
        hc_post(cd.sum + (size_t) r0 * n, cd.x2 + (size_t) r0 * 4 * n, cd.coef_f[il & 1] + (size_t) r0 * kHcCoef, kHcCoef,
                Tx, (int) n, cd.x + (size_t) r0 * 4 * n, st);
        return true;
    };
    for (int il = 0; il < P; ++il) {
        if (!pictures && !stage_ahead(il)) return -1;
        if (!front(il, 0)) return -1;
        if (il > 0 && !back(il - 1, 1)) return -1;
        if (!front(il, 1)) return -1;
        cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
        if (!cd.ffn->pipe_products(il, cd.normed, st, err)) {
            fail(err);
            return -1;
        }
        if (!back(il, 0)) return -1;
        cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
        if (live && il + 1 < n_run) {
            ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
            cudaLaunchHostFunc(st, &PrefillImpl::tick, &ticks_[(size_t) il]);
        }
    }
    if (!back(P - 1, 1)) return -1;
    cudaEventRecord(ev_[(size_t) (P - 1) * 3 + 2], st);
    pre_prev = cd.coef_f[(P - 1) & 1];
    return P;
}

}  // namespace basalt::models::deepseek41
