// src/models/glm5next/forward_attn.cpp - the forward pass's attention: KDA, DSA cell selection, MLA and the MTP drafter.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"

#include "basalt/artifact/dequant.hpp"        // the host dequantizers for an embedding row the pack stores packed
#include "basalt/artifact/gguf_reader.hpp"  // ggml_type_name, for the dense types a pack carries
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"   // add_inplace, the drafter block's residual adds
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/platform/file.hpp"  // pread_all, for one embedding row
#include "basalt/prefill/moe_mmq.hpp"  // the wide-window product against a packed weight

#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/kernels/head_transpose.hpp"
#include "models/glm5next/kernels/idx_score.hpp"
#include "models/glm5next/kernels/idx_select.hpp"
#include "models/glm5next/kernels/kda.hpp"
#include "models/glm5next/kernels/kda_front.hpp"
#include "models/glm5next/kernels/kda_norm.hpp"
#include "models/glm5next/kernels/kpool.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

namespace {

constexpr int32_t kNoCell = INT32_MIN;      // cell_expand's sentinel for a missing cell

}  // namespace

/// The KDA (linear-attention) attention of one layer over a window. The recurrence is one token at a time, so the conv
/// window walks with it: kda_front reads the (conv-1) positions before a token from `hist` and never writes it, so the
/// caller shifts the window on after each token and writes the cache back at the end.
bool GlmForward::kda_attention(int layer, int kda_layer, float* normed, int T, std::string& err) {
    const int E = geo_.n_embd, nH = geo_.n_head, HD = geo_.kda_head_dim, D = nH * HD, CONV = geo_.conv;
    Scratch* s = s_;
    float* qn = s->front;
    float* kn = qn + D;
    float* vout = qn + 2 * D;
    float* gdec = qn + 3 * D;
    float* beta = qn + 4 * D;
    const float* ssm_a = weight(layer, "ssm_a", err);
    const float* dt = weight(layer, "ssm_dt.bias", err);
    const float* wnorm = weight(layer, "ssm_norm.weight", err);
    if (!ssm_a || !dt || !wnorm) return false;
    // One [T][D] slab per stream: the release pack keeps these three projections Q5_K, so each is its own product,
    // and kda_front walks the slabs by the window's token count rather than a contiguous q|k|v row.
    const size_t TD = (size_t) T * D;
    // Six projections read this one activation, so it is quantized once for all of them - and all six of them run
    // before any product over a_mid or z_mid, because those quantize their own input into the same block: run one of
    // them in between and the next reader of `normed` silently takes the other activation's blocks. That is what
    // ssm_g_a and ssm_beta did before this ordering.
    const bool q8 = T <= kMmvqCols;
    if (q8 && !quantize_act(normed, T, E, err)) return false;
    if (!proj(model_.tensor(layer, "attn_q.weight"), normed, s->qkv, T, D, E, err, q8) ||
        !proj(model_.tensor(layer, "attn_k.weight"), normed, s->qkv + TD, T, D, E, err, q8) ||
        !proj(model_.tensor(layer, "attn_v.weight"), normed, s->qkv + 2 * TD, T, D, E, err, q8)) return false;

    if (!proj(model_.tensor(layer, "ssm_f_a.weight"), normed, s->a_mid, T, HD, E, err, q8)) return false;
    if (!proj(model_.tensor(layer, "ssm_g_a.weight"), normed, s->z_mid, T, HD, E, err, q8)) return false;
    if (!proj(model_.tensor(layer, "ssm_beta.weight"), normed, s->b_raw, T, nH, E, err, q8)) return false;
    adapt(layer, {{At::Q, s->qkv, D}, {At::K, s->qkv + TD, D}, {At::V, s->qkv + 2 * TD, D}}, normed, T);
    adapt(layer, {{At::Fa, s->a_mid, HD}, {At::Ga, s->z_mid, HD}, {At::Beta, s->b_raw, nH}}, normed, T);
    if (!proj(model_.tensor(layer, "ssm_f_b.weight"), s->a_mid, s->a, T, D, HD, err)) return false;
    adapt(layer, {{At::Fb, s->a, D}}, s->a_mid, T);
    if (!proj(model_.tensor(layer, "ssm_g_b.weight"), s->z_mid, s->z, T, D, HD, err)) return false;
    adapt(layer, {{At::Gb, s->z, D}}, s->z_mid, T);

    float* state = session_.caches().kda_state(0, kda_layer);
    // The cache's conv window is the window the front reads: it shifts and takes each arriving row in place.
    float* hist = session_.caches().kda_conv(0, kda_layer);
    const float* convp = conv_pack_ + (size_t) kda_layer * 3 * CONV * D;
    const size_t win = (size_t) (CONV - 1) * 3 * D;
    // A drafted window saves where its first row leaves the layer, for the engine keeping only that row.
    float* first = kda_first_ && T > 1 && T <= kExpertRows ? kda_first_ + (size_t) kda_layer * kda_first_floats(geo_)
                                                           : nullptr;

    // A window of several tokens: kKdaRows at a time, their conv windows gathered once, their fronts in one launch and
    // the recurrence in one more, each token's the same bits as its own launches.
    for (int r0 = 0; T > 1 && r0 < T; r0 += prefillp::kKdaRows) {
        const int R = std::min(prefillp::kKdaRows, T - r0);
        if (!ck(cudaMemcpyAsync(s->kda_ext, hist, win * sizeof(float), cudaMemcpyDeviceToDevice, session_.stream()),
                "conv window", err) ||
            !ck(cudaMemcpy2DAsync(s->kda_ext + win, 3 * D * sizeof(float), s->qkv + (size_t) r0 * D, D * sizeof(float),
                                  D * sizeof(float), R, cudaMemcpyDeviceToDevice, session_.stream()), "conv rows", err) ||
            !ck(cudaMemcpy2DAsync(s->kda_ext + win + D, 3 * D * sizeof(float), s->qkv + TD + (size_t) r0 * D,
                                  D * sizeof(float), D * sizeof(float), R, cudaMemcpyDeviceToDevice, session_.stream()),
                "conv rows", err) ||
            !ck(cudaMemcpy2DAsync(s->kda_ext + win + 2 * D, 3 * D * sizeof(float), s->qkv + 2 * TD + (size_t) r0 * D,
                                  D * sizeof(float), D * sizeof(float), R, cudaMemcpyDeviceToDevice, session_.stream()),
                "conv rows", err))
            return false;
        kda_front_rows(s->kda_ext, convp, s->a + (size_t) r0 * D, dt, ssm_a, s->b_raw + (size_t) r0 * nH, s->kda_fr, R, nH,
                       HD, session_.stream());
        float* first_state = r0 == 0 ? first : nullptr;
        if (first_state && CONV > 1 &&
            !ck(cudaMemcpyAsync(first_state + (size_t) D * HD, s->kda_ext + (size_t) 3 * D, win * sizeof(float),
                                cudaMemcpyDeviceToDevice, session_.stream()), "first row's conv window", err))
            return false;
        if (!kda_scan(state, s->kda_fr, s->kda_o + (size_t) r0 * D, R, nH, HD, HD, session_.stream(), first_state)) {
            err = "glm5next forward: the KDA scan has no kernel for this head width";
            return false;
        }
        if (!ck(cudaMemcpyAsync(hist, s->kda_ext + (size_t) R * 3 * D, win * sizeof(float), cudaMemcpyDeviceToDevice,
                                session_.stream()), "conv window", err))
            return false;
    }
    for (int t = 0; T == 1 && t < T; ++t) {
        kda_front(s->qkv + (size_t) t * D, TD, hist, convp, s->a + (size_t) t * D, dt, ssm_a,
                  s->b_raw + (size_t) t * nH, qn, kn, vout, gdec, beta, nH, HD, session_.stream());
        kda_step(state, qn, kn, vout, gdec, beta, s->kda_o + (size_t) t * D, nH, HD, HD, session_.stream());
        // The window moves on a row: one copy per row, oldest first, so no copy reads bytes another writes (a single
        // copy of the overlapping rows is undefined and moved them in an order that changed from run to run).
        for (int r = 0; r + 2 < CONV; ++r)
            if (!ck(cudaMemcpyAsync(hist + (size_t) r * 3 * D, hist + (size_t) (r + 1) * 3 * D,
                                    (size_t) 3 * D * sizeof(float), cudaMemcpyDeviceToDevice, session_.stream()),
                    "conv shift", err)) return false;
        // The arriving position enters the window as one contiguous q|k|v row, gathered from the three slabs.
        float* row = hist + win - (size_t) 3 * D;
        if (!ck(cudaMemcpy2DAsync(row, (size_t) D * sizeof(float), s->qkv + (size_t) t * D, TD * sizeof(float),
                                  (size_t) D * sizeof(float), 3, cudaMemcpyDeviceToDevice, session_.stream()),
                "conv append", err)) return false;
    }
    // the gated norm: z is the raw out gate (ssm_g_b's output), the weights are per head channel
    kda_norm(s->kda_o, s->z, wnorm, s->kda_n, T * nH, HD, geo_.rms_eps, session_.stream());
    if (!proj(model_.tensor(layer, "attn_output.weight"), s->kda_n, s->attn_out, T, E, D, err)) return false;
    adapt(layer, {{At::Out, s->attn_out, E}}, s->kda_n, T);
    adapt(layer, {{At::OutAfter, s->attn_out, E}}, s->attn_out, T);
    return true;
}

/// The indexer's pool bookkeeping and the cells this window attends.
///
/// A pool is complete when its kpool-th token arrives: its first kpool-1 rows are then the whole pending window, in
/// order, and the kpool-th is the token being computed - which is why the cache holds kpool-1 rows and why the pending
/// slot of position g is g % kpool.
///
/// The tail cells are the one place this pass reads more into the reference than the kernels prove. mla_sparse attends
/// exactly the ids cell_expand emits, and a token that attends nothing is undefined, so tail slot 0 always holds a
/// token's own cell and the rest hold the cells of its own pool before it (padded with the sentinel). That guarantees
/// the causal diagonal. cell_expand masks a tail cell whose pool this token already attends, because the pool's own
/// expansion emitted that cell: attending it twice doubles the weight of the freshest kpool-1 rows, which is most of a
/// short context and nothing in a long one. Checked against the reference in §5.6.
bool GlmForward::dsa_cells(int layer, int idx_layer, int T, int64_t pos, int& n_sel, std::string& err) {
    const int IDD = geo_.idx_dim, KP = geo_.kpool;
    Scratch* s = s_;
    float* pend = session_.caches().idx_pending(0, idx_layer);
    float* pooled = session_.caches().idx_pooled(0, idx_layer);
    const int pend_slots = KP - 1;
    // the pending window's kpool-1 keys, then its kpool-1 gates: the gates start past the last key slot
    const size_t pend_rows = (size_t) pend_slots;
    // The pools this window completes, gathered from the pending slots and the window's rows, and the pending slots
    // moved on to the window's last tokens: two launches whatever the window's length.
    kpool_stage(s->ik, s->ig, pend, pend_rows, s->stage_k, s->stage_g, pos, T, KP, IDD, session_.stream());
    const int n_new = (int) ((pos + T) / KP - pos / KP);
    const int n_pool = (int) ((pos + T) / KP);
    if (n_new > 0) {
        const float* ape = weight(layer, "indexer_compressor_ape.weight", err);
        if (!ape) return false;
        kpool_compress(s->stage_k, s->stage_g, ape, pooled + (size_t) (n_pool - n_new) * IDD, n_new, KP, IDD,
                       session_.stream());
    }

    // the tail: each token's own cell, then the cells of its own pool before it. Held on the host because the cells
    // are pure position arithmetic, and built once per window: every sparse layer of the window reads the same table.
    if (tail_T_ != T || tail_pos_ != pos) {
        std::vector<int32_t> tail((size_t) std::max(1, pend_slots) * T, kNoCell);
        for (int t = 0; t < T; ++t) {
            const int64_t gi = pos + t, start = (gi / KP) * KP;
            for (int sl = 0; sl < pend_slots; ++sl) {
                const int64_t cell = gi - sl;
                tail[(size_t) sl * T + t] = cell >= start ? (int32_t) cell : kNoCell;
            }
        }
        if (!ck(cudaMemcpyAsync(s->tail_idxs, tail.data(), tail.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                session_.stream()), "tail cells", err)) return false;
        tail_pos_ = pos;
        tail_T_ = T;
    }

    int n_top = 0;
    if (n_pool > 0) {
        n_top = std::max(1, std::min(n_pool, geo_.idx_top_k / KP));
        const float w_scale = 1.0f / std::sqrt((float) (IDD * geo_.idx_heads));
        idx_score(s->iq, s->iw, pooled, s->pos_i32, s->scores, T, n_pool, geo_.idx_heads, IDD, KP, w_scale,
                  session_.stream());
        idx_select(s->scores, s->sel_pools, s->out_n, T, n_pool, n_top, session_.stream());
        // A pool's member cells are `pool * kpool + slot`, which is how the latent cache is laid out, so the member
        // table is the identity over the pools that exist: the same table for every sparse layer of the window, and it
        // only grows when a pool completes.
        if (pool_table_n_ != n_pool) {
            std::vector<int32_t> host((size_t) KP * n_pool);
            for (int p = 0; p < n_pool; ++p)
                for (int sl = 0; sl < KP; ++sl) host[(size_t) sl * n_pool + p] = (int32_t) ((int64_t) p * KP + sl);
            if (!ck(cudaMemcpyAsync(s->pool_idxs, host.data(), host.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                    session_.stream()), "pool members", err)) return false;
            pool_table_n_ = n_pool;
        }
    }
    // With no pool complete yet (the first tokens of a sequence) n_top is 0 and only the tail is attended, which is
    // what keeps the very first token's attention defined.
    cell_expand(s->sel_pools, s->pool_idxs, s->tail_idxs, kNoCell, s->ids, T, n_pool, KP, n_top, true,
                session_.stream());
    n_sel = cell_expand_n_sel(KP, n_top, true);
    return true;
}

/// The sparse MLA attention of one layer: the low-rank projections, this window's latents appended to the cache, the
/// indexer's cell list, then attention over those cells with the key projection absorbed into the query and the value
/// projection into the output.
bool GlmForward::mla_latents(int layer, float* normed, int T, int64_t first_pos, float* latent, std::string& err) {
    const int E = geo_.n_embd, nH = geo_.n_head, QL = geo_.q_lora, KV = geo_.kv_lora, QK = geo_.qk_dim;
    Scratch* s = s_;
    // The query latent and the compressed latent read the same input: one quantization serves both, before the query's
    // own projection quantizes its normed row over the same block.
    const bool q8 = T <= kMmvqCols;
    if (q8 && !quantize_act(normed, T, E, err)) return false;
    if (!proj(model_.tensor(layer, "attn_q_a.weight"), normed, s->q_lat, T, QL, E, err, q8)) return false;
    if (!proj(model_.tensor(layer, "attn_kv_a_mqa.weight"), normed, s->latent_row, T, KV, E, err, q8)) return false;
    adapt(layer, {{At::Qa, s->q_lat, QL}, {At::Kv, s->latent_row, KV}}, normed, T);
    kernels::rms_norm_rows(s->q_lat, weight(layer, "attn_q_a_norm.weight", err), T, QL, geo_.rms_eps, s->q_norm,
                           session_.stream());
    if (err.size()) return false;
    if (!proj(model_.tensor(layer, "attn_q_b.weight"), s->q_norm, s->q, T, nH * QK, QL, err)) return false;
    adapt(layer, {{At::Qb, s->q, nH * QK}}, s->q_norm, T);
    kernels::rms_norm_rows(s->latent_row, weight(layer, "attn_kv_a_norm.weight", err), T, KV, geo_.rms_eps,
                           s->lat_norm, session_.stream());
    if (err.size()) return false;
    return ck(cudaMemcpyAsync(latent + (size_t) first_pos * KV, s->lat_norm, (size_t) T * KV * sizeof(float),
                              cudaMemcpyDeviceToDevice, session_.stream()), "latent cache", err);
}

bool GlmForward::mla_read(int layer, int T, float* latent, const int32_t* ids, int n_sel, const int32_t* host_len,
                          std::string& err) {
    const int E = geo_.n_embd, nH = geo_.n_head, KV = geo_.kv_lora, QK = geo_.qk_dim, V = geo_.v_dim;
    Scratch* s = s_;
    // Absorb the key projection into the query: q_abs[t][h] = W_kb[h] . q[t][h] over qk_dim, into kv_lora. W_kb is
    // [qk_dim][kv_lora][n_head], one matrix a head, so this is a per-head product, not one wide one.
    if (!proj_heads(model_.tensor(layer, "attn_k_b.weight"), s->q, s->q_abs, T, nH, KV, QK, err)) return false;
    // run() uploads the window's lengths once; the drafter's own window still brings its own.
    if (host_len != host_len_.data() &&
        !ck(cudaMemcpyAsync(s->cache_len, host_len, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice,
                            session_.stream()), "cache lengths", err))
        return false;
    // kMlaRows rows a read: a row's attention is its own (its split partials are combined per row), so the rows come
    // out the same however the window is cut, and the workspace stays the size of one read
    for (int t0 = 0; t0 < T; t0 += prefillp::kMlaRows) {
        const int nt = std::min(prefillp::kMlaRows, T - t0);
        mla_sparse(s->q_abs + (size_t) t0 * nH * KV, latent, ids + (size_t) t0 * n_sel, s->cache_len + t0,
                   s->attn_h + (size_t) t0 * nH * KV, 1.0f / std::sqrt((float) QK), nt, nH, n_sel, s->mla_ws,
                   session_.stream());
    }
    if (!ck(cudaGetLastError(), "mla_sparse", err)) return false;
    // The attention's per-head latents, each through its own [kv_lora][v_dim] matrix, into the [n_head*v_dim] row
    // the output projection reads. `attn_h` is [T][n_head][kv_lora], so this is the same per-head product as the key
    // absorb above; multiplying it as one [n_head*kv_lora] row would give every head but the first the wrong slice.
    if (!proj_heads(model_.tensor(layer, "attn_v_b.weight"), s->attn_h, s->tmp, T, nH, V, KV, err)) return false;
    if (!proj(model_.tensor(layer, "attn_output.weight"), s->tmp, s->attn_out, T, E, nH * V, err)) return false;
    adapt(layer, {{At::Out, s->attn_out, E}}, s->tmp, T);
    adapt(layer, {{At::OutAfter, s->attn_out, E}}, s->attn_out, T);
    return true;
}

bool GlmForward::mla_attention(int layer, int mla_layer, float* normed, int T, int64_t pos, std::string& err) {
    const int E = geo_.n_embd, QL = geo_.q_lora;
    Scratch* s = s_;
    float* latent = session_.caches().mla_latent(0, mla_layer);
    if (!mla_latents(layer, normed, T, pos, latent, err)) return false;

    // the indexer: its query comes from the same normed low-rank query the attention's heads come from, its key and
    // its compressor gate from the hidden state
    if (!proj(model_.tensor(layer, "indexer.attn_q_b.weight"), s->q_norm, s->iq, T, geo_.idx_heads * geo_.idx_dim, QL,
              err)) return false;
    // The indexer's key, its compressor gate and its weight read this same activation: one quantization for the three.
    const bool q8 = T <= kMmvqCols;
    if (q8 && !quantize_act(normed, T, E, err)) return false;
    if (!proj(model_.tensor(layer, "indexer.attn_k.weight"), normed, s->ik, T, geo_.idx_dim, E, err, q8)) return false;
    if (!proj(model_.tensor(layer, "indexer_compressor_gate.weight"), normed, s->ig, T, geo_.idx_dim, E, err, q8))
        return false;
    {
        const float* kw = weight(layer, "indexer.k_norm.weight", err);
        const float* kb = weight(layer, "indexer.k_norm.bias", err);
        if (!kw || !kb) return false;
        if (!layernorm_rows(s->ik, kw, kb, s->ln_key, T, geo_.idx_dim, geo_.ln_eps, err)) return false;
    }
    if (!ck(cudaMemcpyAsync(s->ik, s->ln_key, (size_t) T * geo_.idx_dim * sizeof(float), cudaMemcpyDeviceToDevice,
                            session_.stream()), "indexer key", err)) return false;
    if (!proj(model_.tensor(layer, "indexer.proj.weight"), normed, s->iw, T, geo_.idx_heads, E, err, q8)) return false;

    int n_sel = 0;
    if (!dsa_cells(layer, mla_layer, T, pos, n_sel, err)) return false;   // the indexer lives on the sparse layers
    // The drafter's block has no indexer of its own (the pack's `index_share_mtp`); it reads these cells after the
    // pass leaves them, so the last indexer's choice is the pass's to remember.
    last_n_sel_ = n_sel;
    return mla_read(layer, T, latent, s->ids, n_sel, host_len_.data(), err);
}

/// The drafter's block, in the shape the pack describes it: `eh_proj` over the normed embedding of the token that
/// follows a position beside the normed hidden *at* it, then one ordinary transformer block - attention over latents
/// of its own and the routed experts - and `shared_head_norm` before the shared output head. It is not part of the
/// mHC streams: the merge leaves a single stream, and the block carries it with the plain residual adds its
/// `attn_norm` and `ffn_norm` imply. Its indexer is the model's own (`index_share_mtp`), so its attention reads the
/// cells the last indexer chose rather than choosing its own.
bool GlmForward::mtp_block(const float* h, const float* emb_next, int T, int64_t first_pos, const int32_t* ids,
                           int n_sel, std::string& err) {
    const int E = geo_.n_embd;
    const int layer = mtp_layer();
    Scratch* s = s_;
    host_mtp_len_.resize((size_t) T);
    for (int t = 0; t < T; ++t) host_mtp_len_[t] = (int32_t) (first_pos + t + 1);

    const float* ew = weight(layer, "nextn.enorm.weight", err);
    const float* hw = weight(layer, "nextn.hnorm.weight", err);
    if (!ew || !hw) return false;
    // The two norms stage in the attention's and the FFN's output rows: both are dead by the time the block runs, and
    // the copy below reads them before either projection writes them again.
    kernels::rms_norm_rows(emb_next, ew, T, E, geo_.rms_eps, s->attn_out, session_.stream());
    kernels::rms_norm_rows(h, hw, T, E, geo_.rms_eps, s->ffn_out, session_.stream());
    if (err.size()) return false;
    auto cat = [&](const float* src, size_t off, const char* what) {
        return ck(cudaMemcpy2DAsync(s->mtp_cat + off, 2 * E * sizeof(float), src, E * sizeof(float), E * sizeof(float),
                                    T, cudaMemcpyDeviceToDevice, session_.stream()),
                  what, err);
    };
    if (!cat(s->attn_out, 0, "drafter merge") || !cat(s->ffn_out, (size_t) E, "drafter merge")) return false;
    if (!proj(model_.tensor(layer, "nextn.eh_proj.weight"), s->mtp_cat, s->cur, T, E, 2 * E, err)) return false;

    const float* aw = weight(layer, "attn_norm.weight", err);
    if (!aw) return false;
    kernels::rms_norm_rows(s->cur, aw, T, E, geo_.rms_eps, s->normed, session_.stream());
    if (err.size()) return false;
    float* latent = session_.caches().draft_latent(0, 0);
    if (!mla_latents(layer, s->normed, T, first_pos, latent, err)) return false;
    if (!mla_read(layer, T, latent, ids, n_sel, host_mtp_len_.data(), err)) return false;
    kernels::add_inplace(s->cur, s->attn_out, (int64_t) T * E, session_.stream());

    const float* fw = weight(layer, "ffn_norm.weight", err);
    if (!fw) return false;
    kernels::rms_norm_rows(s->cur, fw, T, E, geo_.rms_eps, s->normed, session_.stream());
    if (err.size()) return false;
    if (core::ExpertTier* dt = model_.draft_tier()) dt->begin_token(T);
    if (!mlp(layer, s->normed, T, err)) return false;
    kernels::add_inplace(s->cur, s->ffn_out, (int64_t) T * E, session_.stream());
    return ck(cudaGetLastError(), "the drafter's block", err);
}

/// The cache rows a window lets the block complete. Its attention reads its own latents at every position the model's
/// indexer names, so those rows have to have been written: for each position the window carries the token after, the
/// block can run - and for the one before the window, the hidden and the cells the pass kept last time round are
/// enough. A position the block never ran leaves a stale row, never a wrong one that survives: the same position is
/// computed again the moment the window that carries its next token arrives.
bool GlmForward::mtp_rows(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    const int E = geo_.n_embd;
    Scratch* s = s_;
    if (!embed(tokens, T, s->mtp_e, err)) return false;   // row t wants the token after position pos+t-1: tokens[t]
    // The row before the window, as long as a kept hidden still covers that position.
    if (const int row = mtp_keep_row(pos - 1); row >= 0) {
        if (!mtp_block(mtp_prev_h_ + (size_t) row * E, s->mtp_e, 1, pos,
                       mtp_prev_ids_ + (size_t) row * mtp_sel_stride_, mtp_prev_n_sel_[row], err))
            return false;
    }
    // The window's own rows: hsum row t is position pos+t, the token after it is tokens[t+1], and the indexer's row t
    // is the cells that position attended - all three in the same row order.
    if (T > 1 && !mtp_block(s->hsum, s->mtp_e + (size_t) E, T - 1, pos + 1, s->ids, last_n_sel_, err)) return false;

    // Keep this window's last rows for the one after it - and for a draft that follows a rejected draft, whose anchor
    // is the row before the last one the pass ran.
    const int n = T < kMtpKeep ? T : kMtpKeep;
    if (!ck(cudaMemcpyAsync(mtp_prev_h_, s->hsum + (size_t) (T - n) * E, (size_t) n * E * sizeof(float),
                            cudaMemcpyDeviceToDevice, session_.stream()), "drafter hidden", err))
        return false;
    // The indexer writes packed rows; the kept rows reserve the largest possible selection.
    if (!ck(cudaMemsetAsync(mtp_prev_ids_, 0, (size_t) kMtpKeep * mtp_sel_stride_ * sizeof(int32_t), session_.stream()),
            "empty drafter cells", err) ||
        !ck(cudaMemcpy2DAsync(mtp_prev_ids_, (size_t) mtp_sel_stride_ * sizeof(int32_t),
                             s->ids + (size_t) (T - n) * last_n_sel_, (size_t) last_n_sel_ * sizeof(int32_t),
                             (size_t) last_n_sel_ * sizeof(int32_t), n, cudaMemcpyDeviceToDevice, session_.stream()),
            "drafter cells", err))
        return false;
    for (int i = 0; i < kMtpKeep; ++i) mtp_prev_n_sel_[i] = i < n ? last_n_sel_ : 0;
    mtp_keep_ = n;
    mtp_prev_pos_ = pos + T - 1;
    return true;
}

/// One draft: the block over the anchor's row, then `shared_head_norm` and the shared output head it shares with the
/// model, so the draft token is drawn the way the model draws its own.
bool GlmForward::draft(int32_t anchor, int64_t pos, int32_t& id, float& conf, std::string& err) {
    if (!drafts_) {
        err = "glm5next forward: this pack carries no drafter this build can run";
        return false;
    }
    if (pos < 1 || pos >= (int64_t) session_.caches().context()) {
        err = "glm5next forward: the draft anchor sits at position " + std::to_string(pos) + ", outside the cache";
        return false;
    }
    const int row = mtp_keep_row(pos - 1);
    if (row < 0) {
        err = "glm5next forward: the draft needs the hidden of position " + std::to_string(pos - 1) +
              ", and the last pass left its tail at position " + std::to_string(mtp_prev_pos_);
        return false;
    }
    if (!s_ && !grow(1, err)) return false;
    Scratch* s = s_;
    const int E = geo_.n_embd;
    if (!embed(&anchor, 1, s->mtp_e, err)) return false;
    if (!mtp_block(mtp_prev_h_ + (size_t) row * E, s->mtp_e, 1, pos,
                   mtp_prev_ids_ + (size_t) row * mtp_sel_stride_, mtp_prev_n_sel_[row], err))
        return false;
    const float* nw = weight(mtp_layer(), "nextn.shared_head_norm.weight", err);
    if (!nw) return false;
    kernels::rms_norm_rows(s->cur, nw, 1, E, geo_.rms_eps, s->normed, session_.stream());
    if (err.size()) return false;
    if (!proj(model_.tensor("output.weight"), s->normed, mtp_logits_, 1, geo_.n_vocab, E, err)) return false;
    mtp_host_.resize((size_t) geo_.n_vocab);
    if (!ck(cudaMemcpy(mtp_host_.data(), mtp_logits_, (size_t) geo_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost),
            "drafter logits", err))
        return false;
    const int V = geo_.n_vocab;
    int best = 0;
    float best_v = mtp_host_[0];
    for (int v = 1; v < V; ++v)
        if (mtp_host_[v] > best_v) {
            best_v = mtp_host_[v];
            best = v;
        }
    double sum = 0.0;
    for (int v = 0; v < V; ++v) sum += std::exp((double) mtp_host_[v] - (double) best_v);
    id = best;
    conf = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
    return ck(cudaGetLastError(), "the drafter", err);
}

}  // namespace basalt::models::glm5next
