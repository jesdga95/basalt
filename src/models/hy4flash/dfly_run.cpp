// src/models/hy4flash/dfly_run.cpp - the DFly block pass over the target caches and the sequential heads (dfly.hpp).
#include "models/hy4flash/dfly_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/hy4flash/dfly_kernels.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::models::hy4flash {
namespace {
namespace bk = basalt::kernels;
}  // namespace

struct DflyRunner::Impl {
    Env env;
    const DflyWeights* w = nullptr;
    DflyDims d;
    std::vector<void*> bufs;
    std::vector<void*> pinned;
    float *X = nullptr, *X1 = nullptr, *xn = nullptr, *o = nullptr, *o2 = nullptr, *mlp = nullptr, *z = nullptr;
    float *qa = nullptr, *qan = nullptr, *q = nullptr, *kvraw = nullptr, *qabs = nullptr, *qcur = nullptr, *olat = nullptr,
          *vout = nullptr, *gate = nullptr, *g = nullptr, *u = nullptr, *h = nullptr;
    uint16_t* ctx = nullptr;   ///< the rows a layer attends, fp16: the selected ones, then the block's own
    uint8_t* packed = nullptr;   ///< block rows in the target's packed format before decoding into ctx
    int32_t *meta_d = nullptr, *meta_h = nullptr;   ///< per layer, the rows' first cells (0) and counts
    void* attw = nullptr;                           ///< the attention's workspace (zeroed once)
    float *cat = nullptr, *fused = nullptr, *emb0 = nullptr, *hg = nullptr, *hu = nullptr, *hh = nullptr,
          *hd = nullptr, *hcout = nullptr, *craw = nullptr;
    void* screen = nullptr;   ///< the head screen's scratch
    float *logits = nullptr, *delta = nullptr;
    int32_t* pick = nullptr;
    float *h_emb = nullptr, *h_conf = nullptr;
    int32_t* h_tok = nullptr;
    float* mask = nullptr;   ///< immutable mask rows for fusion and the ungated tail
    float bias = 0.f;          ///< the confidence head's bias
    bool ready = false;        ///< the mask row and the bias are read (at the first block: a session is made before the weights are placed)
    int n = 0;                 ///< drafts of the block begin() enqueued
    int32_t anchor = 0;
    int device = -1;
    bool pending = false;

    ~Impl() {
        const core::OnDevice on(device);
        for (void* p : bufs) cudaFree(p);
        for (void* p : pinned) cudaFreeHost(p);
    }
    float* dev(size_t floats, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(floats * 4, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return (float*) p;
    }
    float* host(size_t floats, bool& ok) {
        void* p = nullptr;
        if (!ok || cudaMallocHost(&p, std::max<size_t>(floats * 4, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        pinned.push_back(p);
        return (float*) p;
    }

    // y[r] = W x[r] for `rows` (at most a block's) packed rows, W [n_out][n_in] in its GGML format: the rows in q8_1,
    // then MMVQ
    void mm(const void* wt, const float* x, int ldx, float* y, int ldy, int n_in, int n_out, int rows, void* st, int type = GGML_TYPE_Q8_0) {
        if (ldx != n_in || ldy != n_out || rows > kDflyMaxDrafts) throw std::logic_error("dfly: a projection's rows are not packed");
        bk::native_quantize_q8_1(x, act_q8, n_in, rows, st);
        mmq(wt, act_q8, y, n_in, n_out, rows, st, type);
    }
    // the MMVQ alone, over rows already in q8_1
    void mmq(const void* wt, const void* xq, float* y, int n_in, int n_out, int rows, void* st, int type = GGML_TYPE_Q8_0) {
        if (rows > kDflyMaxDrafts) throw std::logic_error("dfly: a projection's rows are not packed");
        bk::native_mmvq(type, wt, xq, y, n_in, n_out, rows, st);
    }
    void* act_q8 = nullptr;   // a projection's input rows in q8_1
    void* in_q8 = nullptr;    // rows that several projections read, in q8_1 once
};

std::unique_ptr<DflyRunner> DflyRunner::create(const Env& env, std::string& err) {
    int dev = env.device;
    if (dev < 0) cudaGetDevice(&dev);
    const core::OnDevice on(dev);
    std::unique_ptr<DflyRunner> r(new DflyRunner());
    r->p_ = std::make_unique<Impl>();
    Impl& p = *r->p_;
    p.device = dev;
    p.env = env;
    p.env.device = dev;
    p.w = env.w;
    p.d = env.w->dims;
    const DflyDims& d = p.d;
    const size_t R = kDflyMaxDrafts, E = (size_t) d.E, H = (size_t) d.heads;
    bool ok = true;
    p.X = p.dev(R * E, ok); p.X1 = p.dev(R * E, ok); p.xn = p.dev(R * E, ok); p.o = p.dev(R * E, ok); p.o2 = p.dev(R * E, ok);
    p.mlp = p.dev(R * E, ok); p.z = p.dev(R * E, ok);
    p.qa = p.dev(R * d.q_lora, ok); p.qan = p.dev(R * d.q_lora, ok); p.q = p.dev(R * H * 256, ok); p.kvraw = p.dev(R * kDflyRowWidth, ok);
    p.qabs = p.dev(R * H * kDflyRank, ok); p.qcur = p.dev(R * H * kDflyRowWidth, ok); p.olat = p.dev(R * H * kDflyRank, ok);
    p.vout = p.dev(R * H * kDflyV, ok); p.gate = p.dev(R * H * kDflyV, ok);
    p.g = p.dev(R * d.ffn, ok); p.u = p.dev(R * d.ffn, ok); p.h = p.dev(R * d.ffn, ok);
    p.ctx = (uint16_t*) p.dev((size_t) (env.sel_cap + kDflyMaxDrafts) * kDflyRowWidth / 2 + 1, ok);
    if (kv_packed(env.row)) p.packed = (uint8_t*) p.dev((size_t) kDflyMaxDrafts * kv_row_bytes(env.row) / 4, ok);
    p.meta_d = (int32_t*) p.dev(kDflyMaxLayers * 16, ok);
    const size_t attw = mla_attend_work_bytes((int) H, env.sel_cap + kDflyMaxDrafts, kDflyMaxDrafts);
    p.attw = p.dev((attw + 3) / 4, ok);
    if (ok) cudaMemset(p.attw, 0, attw);
    p.cat = p.dev(2 * E, ok); p.fused = p.dev(E, ok); p.emb0 = p.dev(E, ok);
    p.hg = p.dev(d.hc_ffn, ok); p.hu = p.dev(d.hc_ffn, ok); p.hh = p.dev(d.hc_ffn, ok);
    p.hcout = p.dev(E + d.lc_rank, ok);
    p.craw = p.dev(1, ok);
    if (d.lc_rank) {
        p.logits = p.dev(R * d.vocab, ok);
        p.delta = p.dev(d.vocab, ok);
    } else {
        p.hd = p.dev(E, ok);
        p.screen = p.dev(bk::q80_screen_scratch_bytes(d.vocab) / 4 + 1, ok);
    }
    const int widest_in = std::max({2 * d.E, d.q_lora, d.heads * (int) kDflyV, d.ffn, d.hc_ffn});
    p.act_q8 = p.dev(bk::native_q8_1_bytes(widest_in, kDflyMaxDrafts) / 4 + 1, ok);
    p.in_q8 = p.dev(bk::native_q8_1_bytes(widest_in, kDflyMaxDrafts) / 4 + 1, ok);
    p.pick = (int32_t*) p.dev(1, ok);
    p.h_emb = p.host(E, ok); p.h_conf = p.host(1, ok);
    p.mask = p.dev((size_t) d.mask_rows() * E, ok);
    p.h_tok = (int32_t*) p.host(1, ok);
    p.meta_h = (int32_t*) p.host(kDflyMaxLayers * 16, ok);
    if (!ok) {
        err = "out of memory for the drafter's scratch";
        return nullptr;
    }
    return r;
}

DflyRunner::~DflyRunner() = default;

bool DflyRunner::begin(int32_t anchor, int64_t pos, int n, const DflyTap& tap, int row, const void* const* cache, void* stream,
                       std::string& err, int64_t rope_pos) {
    Impl& p = *p_;
    const core::OnDevice on(p.device);
    const DflyDims& d = p.d;
    const DflyWeights& w = *p.w;
    if (n < 1 || n > d.max_drafts() || row < 0) {
        err = "dfly: a block of " + std::to_string(n) + " drafts";
        return false;
    }
    cudaStream_t st = (cudaStream_t) stream;
    if (p.pending) cudaStreamSynchronize(st);   // the host rows the last block copied from are free again
    const int R = d.query_rows(n), E = d.E, H = d.heads;
    if (!p.ready) {   // a session is made before the load places the embedding and the weights: these are read now
        std::vector<float> mask((size_t) d.mask_rows() * E);
        if (!p.env.embed || !p.env.embed(d.mask_id, mask.data())) {
            err = "no embedding row for the drafter's mask token";
            return false;
        }
        for (int r = 1; r < d.mask_rows(); ++r) std::copy_n(mask.data(), E, mask.data() + (size_t) r * E);
        if (core::device_copy(p.mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
            core::device_copy(&p.bias, w.conf_b, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "dfly: failed to initialize mask embeddings or confidence bias";
            return false;
        }
        p.ready = true;
    }
    try {
        if (!p.env.embed(anchor, p.h_emb)) {
            err = "dfly: the anchor token has no embedding row";
            return false;
        }
        cudaMemcpyAsync(p.emb0, p.h_emb, (size_t) E * 4, cudaMemcpyHostToDevice, st);
        const int first = d.fusion_rows();
        if (R > first) cudaMemcpyAsync(p.X + first * E, p.mask, (size_t) (R - first) * E * sizeof(float), cudaMemcpyDeviceToDevice, st);

        // Gated Fusion on the anchor's row: x0 = e + gate * eh_proj(enorm(e) :: hnorm(h))
        bk::rms_norm_rows(p.emb0, w.enorm, p.cat, 1, E, d.rms_eps, st, 2 * E);
        bk::rms_norm_rows(tap.hidden_row(row), w.hnorm, p.cat + E, 1, E, d.rms_eps, st, 2 * E);
        p.mm(w.eh_proj, p.cat, 2 * E, p.fused, E, 2 * E, E, 1, st);
        dfly_gate_add(p.emb0, p.fused, w.fuse_gate, E, p.X, st);
        if (d.lc_rank && R > 1) {
            dfly_gate_add(p.mask, p.fused, w.gate1, E, p.X + E, st);
            if (R > 2) dfly_gate_add(p.mask, p.fused, w.gate2, E, p.X + 2 * E, st);
        }

        MlaArgs a;
        a.row = p.env.row;
        a.block_local = true;
        a.heads = H;
        a.nope = kDflyNope;
        a.rope = kDflyRopeDim;
        a.rank = kDflyRank;
        a.rope_base = d.rope_base;
        a.scale = 1.0f / std::sqrt((float) (kDflyNope + kDflyRopeDim));
        a.rms_eps = d.rms_eps;
        const int QW = 256;
        // the rows each layer attends: nctx of the target's (the cells its row selected, or every position before the anchor),
        // then the block's rows up to the query's own
        int nctxs[kDflyMaxLayers];
        for (int i = 0; i < d.layers; ++i) {
            const int cnt = tap.count(i, row);
            nctxs[i] = cnt < 0 ? (int) pos : cnt;
            if (nctxs[i] < 0 || nctxs[i] + R > 4096 || nctxs[i] > p.env.sel_cap) {
                err = "dfly: " + std::to_string(nctxs[i]) + " selected rows";
                return false;
            }
            for (int r = 0; r < kDflyMaxDrafts; ++r) {
                p.meta_h[i * 16 + r] = 0;
                p.meta_h[i * 16 + 8 + r] = r < R ? nctxs[i] + r + 1 : 1;
            }
        }
        cudaMemcpyAsync(p.meta_d, p.meta_h, (size_t) d.layers * 16 * 4, cudaMemcpyHostToDevice, st);
        for (int i = 0; i < d.layers; ++i) {
            const DflyLayer& L = w.layer[(size_t) i];
            // the target's rows this block reads: the cells its row selected (or every position before the anchor)
            const int cnt = tap.count(i, row), nctx = nctxs[i];
            const int32_t* cells = cnt < 0 ? nullptr : tap.cells(i, row);
            if (kv_packed(a.row)) dfly_gather_packed((const uint8_t*) cache[i], cells, nctx, a.row, p.ctx, st);
            else if (a.row == KvRow::F32) dfly_gather_rows((const float*) cache[i], cells, nctx, kDflyRowWidth, p.ctx, st);
            else dfly_gather_rows((const uint16_t*) cache[i], cells, nctx, kDflyRowWidth, p.ctx, st);

            {
            bk::PdlScope pdl(true, /*first_plain=*/true);
            bk::rms_norm_rows(p.X, L.in_ln, p.xn, R, E, d.rms_eps, st);
            bk::native_quantize_q8_1(p.xn, p.in_q8, E, R, st);   // q_a, kv_a and the gate read it
            if (E == 3072) {
                const Q8xMat mats[2] = {
                    {L.q_a, p.in_q8, p.qa, d.q_lora},
                    {L.kv_a, p.in_q8, p.kvraw, kDflyRowWidth},
                };
                q8x_mmvq(mats, 2, E, R, st);
                bk::rms_norm_rows(p.qa, L.q_a_ln, p.qan, R, d.q_lora, d.rms_eps, st);
                p.mm(L.q_b, p.qan, d.q_lora, p.q, H * QW, d.q_lora, H * QW, R, st);
            } else {
                p.mmq(L.q_a, p.in_q8, p.qa, E, d.q_lora, R, st);
                bk::rms_norm_rows(p.qa, L.q_a_ln, p.qan, R, d.q_lora, d.rms_eps, st);
                p.mm(L.q_b, p.qan, d.q_lora, p.q, H * QW, d.q_lora, H * QW, R, st);
                p.mmq(L.kv_a, p.in_q8, p.kvraw, E, kDflyRowWidth, R, st);
            }
            if (d.gguf_q8)
                q8_0_heads_gemv(L.k_b, p.q, QW, H * QW, H, kDflyRank, kDflyNope, R, p.qabs, st);
            else
                dfly_absorb_k(L.kv_b, p.q, H * QW, QW, R, H, p.qabs, st);
            // the block's rows land after the selected ones, turned by their rotary positions: position rp + r of this base is
            // row nctx + r of ctx
            const int64_t rp = rope_pos < 0 ? pos : rope_pos;
            if (kv_packed(a.row)) {
                mla_prepare(p.q, p.qabs, p.kvraw, L.kv_a_ln, a, (int) rp, R, 0, p.qcur, p.packed, st);
                dfly_gather_packed(p.packed, nullptr, R, a.row, p.ctx + (int64_t) nctx * kDflyRowWidth, st);
            } else {
                mla_prepare(p.q, p.qabs, p.kvraw, L.kv_a_ln, a, (int) rp, R, 0, p.qcur, p.ctx + (int64_t) nctx * kDflyRowWidth, st);
            }
            RowSpans rs;
            rs.firsts = p.meta_d + i * 16;
            rs.counts = p.meta_d + i * 16 + 8;
            mla_attend(p.qcur, p.ctx, rs, R, L.sink, a, 0, p.env.sel_cap + kDflyMaxDrafts, p.attw, p.olat, st);
            if (d.gguf_q8)
                q8_0_heads_gemv(L.v_b, p.olat, kDflyRank, H * kDflyRank, H, kDflyV, kDflyRank, R, p.vout, st);
            else
                dfly_expand_v(L.kv_b, p.olat, R, H, p.vout, st);
            const int proj_type = d.gate_mlp_type();
            p.mmq(L.gate, p.in_q8, p.gate, E, H * kDflyV, R, st, proj_type);
            mul_sigmoid(p.gate, p.vout, R * H * kDflyV, st);
            p.mm(L.o, p.vout, H * kDflyV, p.o, E, H * kDflyV, E, R, st, proj_type);
            bk::rms_norm_rows(p.o, L.post_proj_ln, p.o2, R, E, d.rms_eps, st);
            add_vectors(p.X, p.o2, p.X1, R * E, st);
            bk::rms_norm_rows(p.X1, L.post_attn_ln, p.xn, R, E, d.rms_eps, st);
            bk::native_quantize_q8_1(p.xn, p.in_q8, E, R, st);   // the MLP's gate and up read it
            p.mmq(L.mlp_gate, p.in_q8, p.g, E, d.ffn, R, st, proj_type);
            p.mmq(L.mlp_up, p.in_q8, p.u, E, d.ffn, R, st, proj_type);
            bk::swiglu_scaled(p.g, p.u, nullptr, nullptr, p.h, R, d.ffn, d.ffn, st);
            p.mm(L.mlp_down, p.h, d.ffn, p.mlp, E, d.ffn, E, R, st, proj_type);
            add_vectors(p.X1, p.mlp, p.X, R * E, st);
            }
        }
        bk::rms_norm_rows(p.X, w.final_norm, p.z, R, E, d.rms_eps, st);
    } catch (const std::exception& e) {
        err = std::string("dfly: ") + e.what();
        return false;
    }
    const cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) {
        err = std::string("dfly: CUDA: ") + cudaGetErrorString(ce);
        return false;
    }
    p.n = n;
    p.anchor = anchor;
    p.pending = true;
    return true;
}

void DflyRunner::copy_block(float* host, int rows, void* stream, float* logits) const {
    const core::OnDevice on(p_->device);
    cudaMemcpyAsync(host, p_->z, (size_t) rows * p_->d.E * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    if (logits && p_->d.lc_rank)
        cudaMemcpyAsync(logits, p_->logits, (size_t) rows * p_->d.vocab * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream);
    cudaStreamSynchronize((cudaStream_t) stream);
}

bool DflyRunner::finish(int32_t* ids, float* conf, int& made, void* stream, std::string& err,
                        const std::function<void(int, int32_t)>& on_row, const std::function<bool(const float*, int)>& need, bool sampled_chance) {
    Impl& p = *p_;
    const core::OnDevice on(p.device);
    made = 0;
    if (!p.pending) {
        err = "dfly: no block was begun";
        return false;
    }
    p.pending = false;
    const DflyDims& d = p.d;
    const DflyWeights& w = *p.w;
    cudaStream_t st = (cudaStream_t) stream;
    const int E = d.E;
    std::string why;
    const auto synced = [&] {
        if (cudaStreamSynchronize(st) == cudaSuccess) return true;
        why = std::string("dfly: CUDA: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    };
    // Check the draft's chance before selecting its token. A rejected first slot skips the entire vocabulary pass.
    const auto step = [&](int j, int32_t prev, int32_t& tok, float& chance, bool& go) {
        try {
            // begin() already uploaded the anchor. Each later pick synchronizes before we reuse its staging row.
            if (j > 0) {
                if (!p.env.embed(prev, p.h_emb)) {
                    why = "dfly: a draft token has no embedding row";
                    return false;
                }
                cudaMemcpyAsync(p.emb0, p.h_emb, (size_t) E * 4, cudaMemcpyHostToDevice, st);
            }
            const float* zrow = p.z + (size_t) (d.lc_rank ? j : j + 1) * E;
            if (d.lc_rank) cudaMemcpyAsync(p.hcout, zrow, E * sizeof(float), cudaMemcpyDeviceToDevice, st);
            {
            bk::PdlScope pdl(true, /*first_plain=*/true);
            bk::rms_norm_rows(zrow, w.hc_hidden_norm, p.cat, 1, E, d.rms_eps, st, 2 * E);
            bk::rms_norm_rows(p.emb0, w.hc_embed_norm, p.cat + E, 1, E, d.rms_eps, st, 2 * E);
            bk::native_quantize_q8_1(p.cat, p.in_q8, 2 * E, 1, st);   // the gate and up read it
            if (2 * E == 6144) {
                const Q8xMat mats[2] = {
                    {w.hc_gate, p.in_q8, p.hg, d.hc_ffn},
                    {w.hc_up, p.in_q8, p.hu, d.hc_ffn},
                };
                q8x_mmvq(mats, 2, 2 * E, 1, st);
            } else {
                p.mmq(w.hc_gate, p.in_q8, p.hg, 2 * E, d.hc_ffn, 1, st);
                p.mmq(w.hc_up, p.in_q8, p.hu, 2 * E, d.hc_ffn, 1, st);
            }
            bk::swiglu_scaled(p.hg, p.hu, nullptr, nullptr, p.hh, 1, d.hc_ffn, d.hc_ffn, st);
            if (d.lc_rank) {
                p.mm(w.hc_down, p.hh, d.hc_ffn, p.hcout + E, d.lc_rank, d.hc_ffn, d.lc_rank, 1, st);
                bk::scale_values(p.hcout + E, w.slot_scale + j, d.lc_rank, st);
            } else {
                p.mm(w.hc_down, p.hh, d.hc_ffn, p.hd, E, d.hc_ffn, E, 1, st);
                add_vectors(zrow, p.hd, p.hcout, E, st);
            }
            f32_gemm_rows(p.hcout, w.conf_w, 1, E + d.lc_rank, 1.0f, 1, p.craw, st);
            }
            cudaMemcpyAsync(p.h_conf, p.craw, 4, cudaMemcpyDeviceToHost, st);
            if (need) {
                // The previous pick is final. Overlap its Engram reads with this slot's
                // confidence work, including when the policy stops before the next pick.
                if (on_row && j > 0) on_row(j, prev);
                if (!synced()) return false;
                chance = 1.0f / (1.0f + std::exp(-(*p.h_conf + p.bias)));   // conf[j]: the chances so far
                if (!need(conf, j)) {
                    go = false;
                    return true;
                }
            }
            if (d.lc_rank) {
                // Only the correction depends on the previous token. Share the target head read across the block.
                if (j == 0) p.mm(w.head, p.z, E, p.logits, d.vocab, E, d.vocab, p.n, st, w.head_type);
                p.mm(w.lc_out, p.hcout + E, d.lc_rank, p.delta, d.vocab, d.lc_rank, d.vocab, 1, st);
                bk::add_scaled(p.delta, p.logits + (size_t) j * d.vocab, nullptr, d.vocab, st);
                if (sampled_chance && need) {
                    // need already consumed the raw confidence. Reuse its buffers for the winner's probability.
                    if (!bk::sample_greedy_top_prob(p.delta, 1, d.vocab, nullptr, p.pick, p.craw, st)) {
                        why = "dfly: corrected top probability unavailable";
                        return false;
                    }
                    cudaMemcpyAsync(p.h_conf, p.craw, sizeof(float), cudaMemcpyDeviceToHost, st);
                } else if (!bk::sample_greedy_cluster(p.delta, 1, d.vocab, p.pick, st)) {
                    why = "dfly: corrected greedy selection unavailable";
                    return false;
                }
            } else {
                bk::native_quantize_q8_1(p.hcout, p.act_q8, E, 1, st);
                bk::q80_screen_top1(w.head_screen, w.head, p.act_q8, E, d.vocab, p.screen, p.pick, st);
            }
            cudaMemcpyAsync(p.h_tok, p.pick, 4, cudaMemcpyDeviceToHost, st);
            if (!need && on_row && j > 0) on_row(j, prev);
            if (!synced()) return false;
        } catch (const std::exception& e) {
            why = std::string("dfly: ") + e.what();
            return false;
        }
        tok = *p.h_tok;
        if (sampled_chance && need && d.lc_rank) chance = dfly_sampled_chance(chance, *p.h_conf);
        if (!need) chance = 1.0f / (1.0f + std::exp(-(*p.h_conf + p.bias)));
        return true;
    };
    if (!dfly_draft_loop(p.n, p.anchor, step, ids, conf, made)) {
        err = why.empty() ? "dfly: the heads failed" : why;
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
