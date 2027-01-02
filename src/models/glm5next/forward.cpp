// src/models/glm5next/forward.cpp - see forward.hpp. The layer composition follows the sibling DeepSeek 4.1 session,
// which runs the same shared mHC kernels: a sublayer's mixes run beside its collapse, the attention sublayer's `pre`
// collapses the streams for the FFN, and the previous layer's FFN `pre` feeds this layer's attention.
//
// One product helper (`proj`) sits under everything: y[t][n] = x[t] . w[n], over fp32 rows or - when the pack stores
// that weight packed - through the engine's mmvq kernels with the activations quantized to q8_1. Two weights the
// kernels want contiguous are packed once at init - the KDA front's q|k|v, and the three conv tap streams - and those
// two only come out of an fp32 pack.
//
// The DSA indexer scores POOLS, so the pool still being filled lives in the session's pending rows: kpool-1 of them,
// because the kpool-th token of a pool is the one being computed. See dsa_cells for the tail cells, the one place this
// pass reads more into the reference than the kernels prove.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"

#include "basalt/adapter/apply.hpp"
#include "basalt/artifact/dequant.hpp"        // the host dequantizers for an embedding row the pack stores packed
#include "basalt/artifact/gguf_reader.hpp"  // ggml_type_name, for the dense types a pack carries
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/adapter.hpp"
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

constexpr int kHcCoef = kernels::kHcCoef;   // 24: pre(4) + post(4) + comb(16)
constexpr int kHcMult = kernels::kHcMult;   // the stream count

int draft_selection_stride(const Geometry& g, uint64_t context) {
    const int pools = (int) (context / (uint64_t) g.kpool);
    return cell_expand_n_sel(g.kpool, std::max(1, std::min(pools, g.idx_top_k / g.kpool)), true);
}

}  // namespace

/// One KDA layer's saved state and conv window, as kda_first_ keeps them.
size_t kda_first_floats(const Geometry& g) {
    const size_t D = (size_t) g.n_head * g.kda_head_dim;
    return D * g.kda_head_dim + 3 * (size_t) (g.conv > 0 ? g.conv - 1 : 0) * D;
}

GlmForward::GlmForward(GlmSession& session, std::string& err)
    : session_(session), model_(session.model()), geo_(session.model().geo()) {
    const int E = geo_.n_embd, D = geo_.n_head * geo_.kda_head_dim;
    if (E <= 0 || D <= 0 || geo_.n_vocab <= 0 || geo_.kpool <= 0 || geo_.idx_top_k <= 0 || geo_.conv < 2 ||
        geo_.kda_head_dim > 1024) {
        err = "glm5next forward: the pack's geometry is not usable";
        return;
    }
    // The sparse-MLA stage is written against a fixed contract (mla_sparse.hpp): a latent row is
    // mqa::kLatent = 512 floats wide, and the heads are processed in groups of eight. A launcher outside that
    // contract returns without launching, so the branch contributes exactly zero and reads as a small attention
    // rather than as a refusal: geometry the kernels cannot serve is refused here, at the load.
    if (geo_.kv_lora != 512 || geo_.n_head % 8) {
        err = "glm5next forward: the sparse-MLA kernels want kv_lora_rank == 512 and head_count % 8 == 0";
        return;
    }
    // Each of these is another launcher that returns without launching, so the branch would contribute exactly zero
    // and only show up as an attention that looks small: kda.cu caps the KDA key head width at its kMaxDk
    // shared-memory row, idx_select.cu caps the selected pools at its kIdxTopkMax, and head_transpose.cu moves
    // float4, so a per-head width it is given must be a multiple of 4.
    if (geo_.kda_head_dim > 256 || geo_.kda_head_dim % 4 || geo_.idx_dim % 4 || geo_.v_dim % 4 || geo_.kv_lora % 4 ||
        geo_.idx_top_k / geo_.kpool > 2048) {
        err = "glm5next forward: a geometry the kernels refuse - kda head_dim at most 256 and a multiple of 4, "
              "index_head_dim/value_length_mla/index_kpool-selected-pools all within the kernels' rows (top_k / "
              "kpool at most 2048)";
        return;
    }
    // The KDA front bakes the reference's bounded-decay constant into the kernel. A pack with another bound would
    // otherwise be decayed by a number its checkpoint never had, and every magnitude downstream stays plausible.
    if (geo_.gate_lower_bound != kGateLowerBound) {
        err = "glm5next forward: the pack's kda.gate_lower_bound is " + std::to_string(geo_.gate_lower_bound) +
              ", but the KDA kernel is built for " + std::to_string(kGateLowerBound);
        return;
    }
    if (E % 128 || geo_.n_expert % 32 || D % 16 || E % 16) {
        err = "glm5next forward: a geometry the kernels refuse - the router wants n_embd % 128 and n_expert % 32, the "
              "fp32 product wants every input width a multiple of 16";
        return;
    }
    // A dense tensor is either fp32, which the fp32 product reads, or a packed type this engine has an mmvq kernel
    // for, which `proj` reads against activations quantized to q8_1. Anything else is refused here: a weight read in
    // the wrong format is a wrong answer, not a failure. The byte count is checked against the same kernel's idea of
    // the shape, so a pack whose packed rows are laid out differently is refused too - and the widest input of the
    // lot sizes the q8_1 activation block grow() allocates.
    for (const auto& [name, t] : model_.dev_tensors()) {
        if (t.type == 0) continue;
        if (!kernels::native_mmvq_supported((int) t.type)) {
            err = "glm5next forward: dense tensor '" + name + "' is " + ggml_type_name(t.type) +
                  ", which this engine has no product kernel for";
            return;
        }
        if (t.shape.empty()) {
            err = "glm5next forward: dense tensor '" + name + "' carries no shape";
            return;
        }
        uint64_t out_rows = 1;
        for (size_t a = 1; a < t.shape.size(); ++a) out_rows *= t.shape[a];
        const size_t want = kernels::native_mmvq_weight_bytes((int) t.type, (int) t.shape[0], (int) out_rows);
        if (want != t.bytes) {
            err = "glm5next forward: dense tensor '" + name + "' is " + ggml_type_name(t.type) + " " +
                  std::to_string(t.shape[0]) + "x" + std::to_string(out_rows) + " in " + std::to_string(t.bytes) +
                  " bytes, the product kernel wants " + std::to_string(want);
            return;
        }
        if ((int) t.shape[0] > kqmax_) kqmax_ = (int) t.shape[0];
    }
    // A packed dense projection's activations: one q8_1 row per column of a decode window, wide enough for the
    // widest packed weight in the pack, plus slack the mmvq kernels may read past the last block - zeroed, so that
    // read multiplies nothing (deepseek41/dspark.cpp allows the same for its q8_1 rows). Like the expert buffers,
    // this is not the window's worth, so it is not what grow() allocates and prefillp::window_units bounds.
    if (err.empty() && kqmax_ > 0) {
        const size_t qbytes = kernels::native_q8_1_bytes(kqmax_, kMmvqCols) + kQ8Slack;
        if (!ck(cudaMalloc(&dq8_, qbytes), "quantized projection activations", err) ||
            !ck(cudaMemset(dq8_, 0, qbytes), "quantized projection activations", err)) {
            if (dq8_) cudaFree(dq8_);
            dq8_ = nullptr;
        } else {
            held_bytes_ += qbytes;
        }
    }
    // A window wider than those eight columns multiplies a packed weight through the engine's prefill MMQ path: the
    // weight stays in the pack's own bytes, the activations round to q8_1, and int8 tensor cores do the sum. Whether
    // this build has it is a fact about the build, so the context is made here and `proj` says which way a wide
    // product goes rather than discovering it in the middle of a prompt.
    if (err.empty() && kqmax_ > 0 && prefill::mmq::built()) {
        mmq_ = new prefill::mmq::Context;
        if (!mmq_) {
            err = "glm5next forward: out of memory for the wide-window product";
            return;
        }
    }
    // The routed experts' device buffers, one block of tokens' worth: the rows the card's own experts write, the q8_1
    // activations they read, the grouped kernels' scratch, and the two plans (the experts the tier homes, then the ones
    // its link is still copying in). A block is the tier's window, not the prompt chunk's, so these do not grow with
    // the window: they are not part of what grow() allocates and prefillp::window_units bounds.
    if (model_.tier()) {
        if (!ck(cudaMalloc(&x_q8_, kernels::native_q8_1_bytes(E, kExpertRows)), "expert activations", err) ||
            !ck(cudaMalloc(&ex_scr_, kernels::native_expert_scratch_bytes(kMaxSumRows, geo_.n_ff_exp)),
                "expert scratch", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&ex_rows_), (size_t) kMaxSumRows * E * sizeof(float)),
                "expert rows", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&plan_dev_[0]), sizeof(ExpertPlan)), "expert plan", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&plan_dev_[1]), sizeof(ExpertPlan)), "expert plan 2", err))
            return;
        held_bytes_ += kernels::native_q8_1_bytes(E, kExpertRows) +
                       kernels::native_expert_scratch_bytes(kMaxSumRows, geo_.n_ff_exp) +
                       (uint64_t) kMaxSumRows * E * sizeof(float) + 2 * sizeof(ExpertPlan);
        // The word the sums of blocks whose rows the CPU pool or a second card fill queue behind. The card spins on
        // it in host memory, mapped like the rows those writers land.
        if (!ck(cudaHostAlloc(&h_join_, 64, cudaHostAllocMapped | cudaHostAllocPortable), "join word", err) ||
            !ck(cudaHostGetDevicePointer(&d_join_, h_join_, 0), "join word mapping", err))
            return;
        std::memset(h_join_, 0, 64);   // pinned memory comes unzeroed: a stale value would let the first sum pass early
        // A prompt chunk's experts batched per expert, when the MMQ products cover every layer's formats; otherwise a
        // chunk runs through the blocks a decode window does.
        if (prompt_moe_usable(model_.pack())) {
            prompt_ = new PromptMoe(model_, session_.stream());
            if (!prompt_->init(err)) return;
            held_bytes_ += prompt_moe_fixed_bytes(model_.pack());
        }
    }
    // Pack the KDA conv taps once. They arrive as three [conv,1,D] tensors (D contiguous) and kda_front wants
    // [3][conv][D] (D contiguous), so each tap stream is transposed. The projections themselves are not packed:
    // the release pack keeps them Q5_K, three 23 MB matrices a layer, which is a product per token, not a copy.
    int n_kda = 0;
    for (int l = 0; l < geo_.n_model_layers(); ++l) if (!geo_.is_mla(l)) ++n_kda;
    if (n_kda == 0) { ok_ = true; return; }
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&conv_pack_),
                       (size_t) n_kda * 3 * geo_.conv * D * sizeof(float)), "packed KDA conv", err)) return;
    held_bytes_ += (uint64_t) n_kda * 3 * geo_.conv * D * sizeof(float);
    std::vector<float> host, trans;
    int kl = 0;
    // err doubles as the stop flag: the first failure ends the pass, and the pack is rejected as a whole rather than
    // left with some KDA layers packed and others not.
    for (int l = 0; l < geo_.n_model_layers() && err.empty(); ++l) {
        if (geo_.is_mla(l)) continue;
        const char* pn[3] = {"q", "k", "v"};
        for (int s = 0; s < 3 && err.empty(); ++s) {
            const DevTensor* c = model_.tensor(l, (std::string("ssm_conv1d_") + pn[s] + ".weight").c_str());
            if (!c || c->shape.size() < 3 || (int) c->shape[0] != geo_.conv || (int) c->shape[2] != D) {
                err = "glm5next forward: layer " + std::to_string(l) +
                      " does not carry the KDA conv taps the geometry describes";
                break;
            }
            if (c->type != 0) {
                err = "glm5next forward: layer " + std::to_string(l) + " carries a KDA conv tap of type " +
                      ggml_type_name(c->type) + ", and this front packs the taps out of fp32 rows";
                break;
            }
            host.resize((size_t) geo_.conv * D);
            if (!ck(cudaMemcpy(host.data(), c->ptr, host.size() * sizeof(float), cudaMemcpyDeviceToHost),
                    "KDA conv tap", err)) break;
            // The pack's dim 0 (the taps) is contiguous: element (tap, chan) sits at chan*conv + tap. kda_front wants
            // conv[s][tap][chan] with chan contiguous, so the two axes swap here, on the host, once per layer.
            // kda_front pairs the pack's last tap with the current token, the reference causal conv's convention. The
            // four weights say nothing about which end is which, so a run is the only arbitration there: pairing them
            // the other way round changes a real prompt's logits measurably (mean |diff| 1.23 against a logit rms of
            // 1.73, every argmax moving) and leaves them just as void of vocabulary structure either way, so the
            // direction is live in the pass and is not what is wrong.
            trans.resize((size_t) geo_.conv * D);
            for (int d = 0; d < D; ++d)
                for (int tap = 0; tap < geo_.conv; ++tap)
                    trans[(size_t) tap * D + d] = host[(size_t) d * geo_.conv + tap];
            if (!ck(cudaMemcpy(conv_pack_ + ((size_t) kl * 3 + s) * geo_.conv * D, trans.data(),
                              trans.size() * sizeof(float), cudaMemcpyHostToDevice), "packed KDA conv", err)) break;
        }
        if (!err.empty()) break;
        ++kl;
    }
    if (err.empty() && kl != n_kda) err = "glm5next forward: the pack has " + std::to_string(kl) +
                                          " KDA layers with the geometry's projections, its geometry describes " +
                                          std::to_string(n_kda);
    ok_ = err.empty();
    // The drafter runs when the pack carries the block, shares its indexer with the model's, and its experts have both
    // a grouped kernel and a tier of their own. Short of any of that every token stays a full forward, which is what
    // the line below says in so many words.
    if (ok_ && geo_.nextn > 0 && geo_.index_share_mtp && model_.has_draft_experts() && model_.draft_tier()) {
        mtp_sel_stride_ = draft_selection_stride(geo_, session_.context());
        if (ck(cudaMalloc(reinterpret_cast<void**>(&mtp_prev_h_), (size_t) kMtpKeep * E * sizeof(float)),
               "drafter hidden", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&mtp_prev_ids_), (size_t) kMtpKeep * mtp_sel_stride_ * sizeof(int32_t)),
               "drafter cells", err) &&
            ck(cudaMalloc(reinterpret_cast<void**>(&mtp_logits_), (size_t) geo_.n_vocab * sizeof(float)),
               "drafter logits", err) &&
            ck(cudaMemset(mtp_prev_h_, 0, (size_t) kMtpKeep * E * sizeof(float)), "empty drafter hidden", err) &&
            ck(cudaMemset(mtp_prev_ids_, 0, (size_t) kMtpKeep * mtp_sel_stride_ * sizeof(int32_t)), "empty drafter cells", err)) {
            drafts_ = true;
            held_bytes_ += ((uint64_t) kMtpKeep * (E + mtp_sel_stride_) + geo_.n_vocab) * sizeof(float);
        }
    } else if (ok_ && geo_.nextn > 0 && model_.drafting_asked()) {
        // Only a start that asked for drafts has anything to be told about: without --spec the block's experts were never
        // asked for, and a full forward per token is the answer the start chose.
        basalt::log::warn("basalt glm5next",
                          "blk.%d is a next-n drafter the pass cannot run (its indexer is %s, its experts %s): every "
                          "token is a full forward",
                          mtp_layer(), geo_.index_share_mtp ? "shared with the model" : "its own, which this pass does "
                          "not run",
                          model_.has_draft_experts() ? "have no tier" : "have no grouped kernel for the card");
    }
    if (ok_ && model_.wide_windows_asked()) {
        const uint64_t b = (uint64_t) n_kda * kda_first_floats(geo_) * sizeof(float);
        if (ck(cudaMalloc(reinterpret_cast<void**>(&kda_first_), b), "drafted window's KDA state", err))
            held_bytes_ += b;
    }
    ok_ = ok_ && err.empty();
    if (!ok_) {
        cudaFree(kda_first_);
        kda_first_ = nullptr;
        cudaFree(conv_pack_);
        conv_pack_ = nullptr;
        cudaFree(mtp_prev_h_);
        cudaFree(mtp_prev_ids_);
        cudaFree(mtp_logits_);
        mtp_prev_h_ = mtp_logits_ = nullptr;
        mtp_prev_ids_ = nullptr;
        drafts_ = false;
        if (err.empty()) err = "glm5next forward: the pack has fewer KDA layers than its geometry describes";
    } else if (drafts_) {
        basalt::log::info("basalt glm5next",
                          "blk.%d runs as a drafter: the block reads the model's indexer cells and its own latents, "
                          "and drafts one token per step",
                          mtp_layer());
    }
}

GlmForward::~GlmForward() {
    free_scratch();
    cudaFree(big_val_);
    for (float* p : fp32_val_)
        if (p) cudaFree(p);
    if (conv_pack_) cudaFree(conv_pack_);
    if (x_q8_) cudaFree(x_q8_);
    if (dq8_) cudaFree(dq8_);
    if (hq8_) cudaFree(hq8_);
    if (mmq_xq_) cudaFree(mmq_xq_);
    if (mmq_ids_) cudaFree(mmq_ids_);
    if (mmq_bounds_) cudaFree(mmq_bounds_);
    if (row_rows_) cudaFree(row_rows_);
    if (kda_first_) cudaFree(kda_first_);
    if (mtp_prev_h_) cudaFree(mtp_prev_h_);
    if (mtp_prev_ids_) cudaFree(mtp_prev_ids_);
    if (mtp_logits_) cudaFree(mtp_logits_);
    for (void* p : mmq_pad_)
        if (p) cudaFree(p);
    delete mmq_;
    if (ex_scr_) cudaFree(ex_scr_);
    if (ex_rows_) cudaFree(ex_rows_);
    for (void* p : plan_dev_)
        if (p) cudaFree(p);
    if (h_join_) cudaFreeHost(h_join_);
    delete prompt_;
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_x_) cudaFreeHost(h_x_);
    delete s_;
}

void GlmForward::free_scratch() {
    for (void* b : scratch_blocks_) cudaFree(b);
    scratch_blocks_.clear();
    scratch_units_ = 0;
    cap_ = 0;
    pool_table_n_ = -1;   // the cell tables lived in the blocks just freed
    tail_pos_ = -1;
    tail_T_ = -1;
    if (prompt_) prompt_->forget();
    delete s_;
    s_ = nullptr;
}

bool GlmForward::pin_rows(int T, std::string& err) {
    if (T <= pin_cap_) return true;
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_x_) cudaFreeHost(h_x_);
    h_ids_ = nullptr;
    h_x_ = nullptr;
    pin_cap_ = 0;
    if (!ck(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), (size_t) T * geo_.n_used * sizeof(int32_t),
                          cudaHostAllocDefault), "pinned expert ids", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_x_), (size_t) T * geo_.n_embd * sizeof(float),
                          cudaHostAllocDefault), "pinned expert activations", err))
        return false;
    pin_cap_ = T;
    return true;
}

void GlmForward::release_wide_window() {
    if (cap_ <= kExpertRows) return;
    cudaStreamSynchronize(session_.stream());
    free_scratch();
}

/// (Re)allocate the window scratch. Every block is one cudaMalloc in scratch_blocks_, so a resize frees the old set
/// exactly; the packed KDA weights are not in that list and outlive every resize.
bool GlmForward::grow(int max_tokens, std::string& err) {
    const int E = geo_.n_embd, nH = geo_.n_head, HD = geo_.kda_head_dim, D = nH * HD, KV = geo_.kv_lora;
    const int T = max_tokens, KP = geo_.kpool, IDD = geo_.idx_dim;
    const uint64_t n_pool_max = session_.caches().context() / (uint64_t) KP;
    const int n_sel_max = draft_selection_stride(geo_, session_.context());
    const int n_top_max = (n_sel_max - KP + 1) / KP;
    const int sh = geo_.shared_ffn() * geo_.n_shared;
    const int wide = std::max(geo_.n_ff, geo_.n_ff_exp);
    const int wider = std::max(KV, nH * geo_.v_dim);

    free_scratch();
    s_ = new Scratch;
    Scratch* s = s_;
    auto alloc = [&](float** p, size_t n, const char* what) {
        if (!n) return true;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(float)), what, err)) return false;
        scratch_blocks_.push_back(*p);
        scratch_units_ += n;
        return true;
    };
    auto alloc_i = [&](int32_t** p, size_t n, const char* what) {
        if (!n) return true;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(int32_t)), what, err)) return false;
        scratch_blocks_.push_back(*p);
        scratch_units_ += n;
        return true;
    };
    const size_t TE = (size_t) T * E, TD = (size_t) T * D;
    bool good = true;
    good &= alloc(&s->streams[0], TE * kHcMult, "streams");
    good &= alloc(&s->streams[1], TE * kHcMult, "streams");
    good &= alloc(&s->cur, TE, "collapsed streams");
    good &= alloc(&s->normed, TE, "normed streams");
    good &= alloc(&s->coef_a, (size_t) T * kHcCoef, "mHC coefficients");
    good &= alloc(&s->coef_f, (size_t) T * kHcCoef, "mHC coefficients");
    good &= alloc(&s->hc_ws, kernels::hc_mixes_workspace_floats(T), "mHC workspace");
    good &= alloc(&s->hc_head, (size_t) T * kHcMult, "the head collapse");
    good &= alloc(&s->hsum, TE, "head collapse");
    good &= alloc(&s->qkv, (size_t) 3 * T * D, "KDA q|k|v");   // three D-wide slabs: the front strides by T*D, not T*E
    good &= alloc(&s->a_mid, (size_t) T * HD * 2, "KDA gate projections");
    s->z_mid = s->a_mid + (size_t) T * HD;
    good &= alloc(&s->a, TD, "KDA decay");
    good &= alloc(&s->z, TD, "KDA out gate");
    good &= alloc(&s->b_raw, (size_t) T * nH, "KDA beta");
    good &= alloc(&s->front, (size_t) D * 4 + nH, "KDA recurrence inputs");
    good &= alloc(&s->kda_o, TD, "KDA read");
    good &= alloc(&s->kda_n, TD, "KDA normed read");
    good &= alloc(&s->q_lat, (size_t) T * geo_.q_lora, "MLA query latent");
    good &= alloc(&s->q_norm, (size_t) T * geo_.q_lora, "MLA normed query latent");
    good &= alloc(&s->lat_norm, (size_t) T * KV, "MLA normed latent");
    good &= alloc(&s->q, (size_t) T * nH * geo_.qk_dim, "MLA query");
    good &= alloc(&s->latent_row, (size_t) T * KV, "MLA latent");
    good &= alloc(&s->ik, (size_t) T * IDD * 3, "indexer keys and gates");
    s->ln_key = s->ik + (size_t) T * IDD; s->ig = s->ik + (size_t) T * IDD * 2;
    good &= alloc(&s->iq, (size_t) T * geo_.idx_heads * IDD, "indexer query");
    good &= alloc(&s->iw, (size_t) T * geo_.idx_heads, "indexer query weights");
    good &= alloc(&s->q_abs, (size_t) T * nH * KV, "MLA absorbed query");
    good &= alloc(&s->attn_h, (size_t) T * nH * KV, "MLA attention");
    good &= alloc(&s->head_t, (size_t) T * nH * std::max(geo_.qk_dim, KV), "MLA head-major rows");
    head_wide_ = std::max(KV, geo_.v_dim);
    good &= alloc(&s->head_out, (size_t) T * head_wide_, "MLA per-head product rows");
    good &= alloc(&s->tmp, (size_t) T * wider, "scratch rows");
    if (T > 1) {
        const size_t R = (size_t) std::min(T, prefillp::kKdaRows);
        good &= alloc(&s->kda_ext, ((size_t) geo_.conv - 1 + R) * 3 * D, "KDA conv rows");
        good &= alloc(&s->kda_fr, R * (4 * (size_t) D + 2 * (size_t) nH), "KDA fronts");
    }
    good &= alloc(&s->stage_k, ((size_t) T / KP + 2) * KP * IDD, "pool staging");
    good &= alloc(&s->stage_g, ((size_t) T / KP + 2) * KP * IDD, "pool staging");
    good &= alloc(&s->mla_ws, mla_sparse_workspace_floats(std::min(T, prefillp::kMlaRows), nH, n_sel_max), "MLA workspace");
    good &= alloc(&s->attn_out, TE, "attention output");
    good &= alloc(&s->ffn_out, TE, "FFN output");
    if (drafts_) {
        good &= alloc(&s->mtp_e, TE, "drafter embeddings");
        good &= alloc(&s->mtp_cat, TE * 2, "drafter merge rows");
    }
    good &= alloc(&s->g_d, (size_t) T * wide, "MLP gate");
    good &= alloc(&s->u_d, (size_t) T * wide, "MLP up");
    good &= alloc(&s->h_d, (size_t) T * wide, "MLP activation");
    good &= alloc(&s->sh_g, (size_t) T * sh, "shared expert gate");
    good &= alloc(&s->sh_u, (size_t) T * sh, "shared expert up");
    good &= alloc(&s->sh_h, (size_t) T * sh, "shared expert activation");
    good &= alloc(&s->rlogits, (size_t) T * geo_.n_expert, "router logits");
    good &= alloc(&s->rweights, (size_t) T * geo_.n_used, "router weights");
    good &= alloc_i(&s->rids, (size_t) T * geo_.n_used, "expert ids");
    good &= alloc(&s->scores, (size_t) T * n_pool_max, "indexer scores");
    good &= alloc_i(&s->sel_pools, (size_t) T * n_top_max, "chosen pools");
    good &= alloc_i(&s->ids, (size_t) T * n_sel_max, "attended cells");
    good &= alloc_i(&s->out_n, (size_t) T, "chosen pool counts");
    good &= alloc_i(&s->pos_i32, (size_t) T, "positions");
    good &= alloc_i(&s->cache_len, (size_t) T, "cache lengths");
    good &= alloc_i(&s->pool_idxs, (size_t) KP * n_pool_max, "pool members");
    good &= alloc_i(&s->tail_idxs, (size_t) std::max(1, KP - 1) * T, "tail cells");
    if (geo_.adapter_rank > 0) {
        const size_t ad_z_n = std::max(
            kernels::adapter::scratch_floats(3, T, geo_.adapter_rank),
            kernels::adapter::scratch_floats(1, (int64_t) T * kHcMult, geo_.adapter_rank));
        good &= alloc(&s->ad_z, ad_z_n, "adapter scratch");
        good &= alloc_i(&s->tok_ids, (size_t) T, "adapter token ids");
    }
    // a prompt chunk's routed experts, batched per expert: a decode window never takes that path
    if (good && prompt_ && T > kExpertRows)
        good = prompt_->size(T, [&](void** p, uint64_t units) { return alloc(reinterpret_cast<float**>(p), units, "prompt experts"); });
    if (!good) { free_scratch(); return false; }

    // The head takes the unweighted mean of the four streams: the pack carries no head mix of its own because there is
    // nothing to learn - the reference model's HyperHead is a mean over the streams, unlike deepseek41, whose head
    // collapses with learned pre weights (feeding it the last block's FFN pre instead summed the streams at ~2, not 1,
    // and mixed them by the FFN's idea of which stream matters).
    std::vector<float> h((size_t) T * kHcMult, 1.0f / kHcMult);
    if (!ck(cudaMemcpy(s->hc_head, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "the head collapse",
            err)) { free_scratch(); return false; }
    if (mmq_ && !grow_mmq(T, err)) { free_scratch(); return false; }
    cap_ = T;
    return true;
}

/// The KDA caches back to where the last drafted window's first row left them (kda_first_).
bool GlmForward::first_row_back(std::string& err) {
    const size_t lf = kda_first_floats(geo_), sf = (size_t) geo_.n_head * geo_.kda_head_dim * geo_.kda_head_dim;
    int kl = 0;
    for (int l = 0; l < geo_.n_model_layers(); ++l) {
        if (geo_.is_mla(l)) continue;
        const float* src = kda_first_ + (size_t) kl * lf;
        if (!ck(cudaMemcpyAsync(session_.caches().kda_state(0, kl), src, sf * sizeof(float), cudaMemcpyDeviceToDevice,
                                session_.stream()), "KDA state back", err) ||
            (lf > sf && !ck(cudaMemcpyAsync(session_.caches().kda_conv(0, kl), src + sf, (lf - sf) * sizeof(float),
                                            cudaMemcpyDeviceToDevice, session_.stream()), "KDA conv back", err)))
            return false;
        ++kl;
    }
    return true;
}

bool GlmForward::settle_at(int64_t pos, std::string& err) {
    if (pos == kda_end_ || (pos == 0 && kda_end_ < 0)) return true;
    if (kda_first_ && pos > 0 && pos == kda_first_pos_) {
        if (!first_row_back(err)) return false;
        kda_end_ = pos;
        kda_first_pos_ = -1;
        return true;
    }
    err = "glm5next: the recurrent state stands at position " + std::to_string(kda_end_) + ", not " +
          std::to_string(pos);
    return false;
}

size_t GlmForward::checkpoint_bytes(const Geometry& g, uint64_t context) {
    return g.nextn > 0 ? 2 * sizeof(int32_t) +
           ((size_t) g.n_embd + draft_selection_stride(g, context)) * sizeof(float) : 0;
}

bool GlmForward::running_state(int64_t pos, bool save, core::RunningState& state, std::string& err) {
    if (!drafts_) return true;
    const int row = save && pos > 0 ? mtp_keep_row(pos - 1) : 0;
    if (row < 0) {
        err = "glm5next: the checkpoint has no predecessor hidden for its drafter";
        return false;
    }
    const int32_t head[2] = {1, save && pos > 0 ? mtp_prev_n_sel_[row] : 0};
    state.head.resize(sizeof head);
    if (save) std::memcpy(state.head.data(), head, sizeof head);
    state.regions.push_back({mtp_prev_h_ + (size_t) row * geo_.n_embd, (size_t) geo_.n_embd * sizeof(float)});
    state.regions.push_back({mtp_prev_ids_ + (size_t) row * mtp_sel_stride_, (size_t) mtp_sel_stride_ * sizeof(int32_t)});
    return true;
}

bool GlmForward::restored(int64_t pos, const uint8_t* head, std::string& err) {
    int32_t saved[2]{};
    if (drafts_) {
        if (head) std::memcpy(saved, head, sizeof saved);
        if (!head || saved[0] != 1 || saved[1] < 0 || saved[1] > mtp_sel_stride_ ||
            (pos > 0 && saved[1] == 0) || (pos == 0 && saved[1] != 0)) {
            err = "glm5next: invalid drafter checkpoint";
            return false;
        }
    }
    kda_end_ = pos;
    kda_first_pos_ = -1;
    mtp_keep_ = drafts_ && pos > 0 ? 1 : 0;
    mtp_prev_pos_ = mtp_keep_ ? pos - 1 : -1;
    mtp_prev_n_sel_[0] = saved[1];
    mtp_prev_n_sel_[1] = 0;
    return true;
}

void GlmForward::adapt(int layer, std::initializer_list<AdDest> dests, const float* x, int T) {
    const adapter::Bank* bank = model_.adapters();
    const int ad = session_.active_adapter();
    if (!bank || ad < 0 || layer < 0 || layer >= geo_.n_model_layers()) return;
    adapter::Step steps[kernels::adapter::kMaxDests];
    int n = 0;
    for (const AdDest& d : dests) steps[n++] = {place_of(layer, d.at), d.y, d.ld};
    adapter::chunk(*bank, model_.device(), ad, {steps, (size_t) n}, x, adapter::Num::F32, adapter::Num::F32, T,
                   s_->ad_z, session_.stream());
}

void GlmForward::adapt_place(int place, float* y, int64_t ld, const float* x, int64_t rows) {
    const adapter::Bank* bank = model_.adapters();
    const int ad = session_.active_adapter();
    if (!bank || ad < 0) return;
    const adapter::Step step{place, y, ld};
    adapter::chunk(*bank, model_.device(), ad, {&step, 1}, x, adapter::Num::F32, adapter::Num::F32, rows,
                   s_->ad_z, session_.stream());
}

bool GlmForward::run(int seq, const int32_t* tokens, int n_tokens, int64_t pos, std::string& err, int logit_rows) {
    logit_rows_ = 1;
    if (!ok_) { err = "glm5next forward: this pack is not usable"; return false; }
    if (n_tokens <= 0) { err = "glm5next forward: an empty window"; return false; }
    if (seq != 0) {
        err = "glm5next forward: the indexer's pending-window bookkeeping is kept for one sequence at a time";
        return false;
    }
    const uint64_t end = (uint64_t) pos + (uint64_t) n_tokens;
    if (pos < 0 || end > session_.caches().context()) {
        err = "glm5next forward: the window reaches position " + std::to_string(end) + ", past the " +
              std::to_string(session_.caches().context()) + "-token cache";
        return false;
    }
    if (n_tokens > cap_ && !grow(n_tokens, err)) return false;
    // A window that starts one row into the last one: the engine kept only that window's first row, so the KDA caches
    // go back to where that row left them. Every other cache is indexed by position and is written again in order.
    if (kda_first_ && pos > 0 && pos != kda_end_ && pos == kda_first_pos_ && !first_row_back(err)) return false;
    kda_first_pos_ = kda_first_ && n_tokens > 1 && n_tokens <= kExpertRows ? pos + 1 : -1;
    kda_end_ = pos + n_tokens;
    // The tier counts tokens for its placement bookkeeping; a window is one row per token.
    if (core::ExpertTier* tier = model_.tier()) {
        tier->begin_token(n_tokens);
        if (prompt_ && n_tokens > kExpertRows) {
            tier->settle();   // a prompt reads the places, so the copies land first
            prompt_->ring_begin(n_tokens);
        }
    }
    Scratch* s = s_;
    const int E = geo_.n_embd;
    host_pos_.resize(n_tokens);
    host_len_.resize(n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        host_pos_[t] = (int32_t) (pos + t);
        host_len_[t] = (int32_t) (pos + t + 1);
    }
    // The window's positions and cache lengths, once for every sparse layer that reads them.
    if (!ck(cudaMemcpyAsync(s->pos_i32, host_pos_.data(), (size_t) n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice,
                            session_.stream()), "positions", err) ||
        !ck(cudaMemcpyAsync(s->cache_len, host_len_.data(), (size_t) n_tokens * sizeof(int32_t),
                            cudaMemcpyHostToDevice, session_.stream()), "cache lengths", err))
        return false;

    if (!embed(tokens, n_tokens, s->normed, err, /*adapt_embed=*/true)) return false;
    // The embedding seeds every stream, so the head of layer 0 (stream 0 of the row) sees the embedding itself. The
    // streams are [T][4][E], so each stream i is one strided copy of the [T][E] embedding.
    for (int i = 0; i < kHcMult; ++i) {
        if (!ck(cudaMemcpy2DAsync(s->streams[0] + (size_t) i * E, kHcMult * E * sizeof(float), s->normed,
                                  E * sizeof(float), E * sizeof(float), n_tokens, cudaMemcpyDeviceToDevice,
                                  session_.stream()), "streams", err)) return false;
    }

    kernels::HcArgs hca;
    hca.n_embd = E;
    hca.rms_eps = geo_.rms_eps;   // the mHC input norm is the model's own unweighted rms norm
    hca.hc_eps = geo_.hc_eps;
    hca.sinkhorn_iters = geo_.sinkhorn_iters;

    int kda_layer = 0, mla_layer = 0;
    float* x = s->streams[0];
    float* other = s->streams[1];
    for (int il = 0, nl = geo_.n_model_layers(); il < nl; ++il) {
        // --- the attention sublayer: its own mixes first, then the collapse those mixes feed, then the expansion
        // back. Each sublayer collapses with its own hyper-connection's `pre` (the reference's attn_hc / ffn_hc), and
        // the same mix set also carries the post/comb that expand that sublayer's own branch output.
        const float* hfn = weight(il, "hc_attn_fn.weight", err);
        const float* hsc = weight(il, "hc_attn_scale.weight", err);
        const float* hbs = weight(il, "hc_attn_base.weight", err);
        const float* aw = weight(il, "attn_norm.weight", err);
        if (!hfn || !hsc || !hbs || !aw) return false;
        kernels::hc_mixes(x, hfn, hsc, hbs, n_tokens, hca, s->hc_ws, s->coef_a, session_.stream());
        kernels::hc_pre_rms_norm(x, s->coef_a, kHcCoef, aw, n_tokens, E, geo_.rms_eps, s->cur, s->normed,
                                 session_.stream());
        if (geo_.is_mla(il)) {
            if (!mla_attention(il, mla_layer, s->normed, n_tokens, pos, err)) return false;
            ++mla_layer;
        } else {
            if (!kda_attention(il, kda_layer, s->normed, n_tokens, err)) return false;
            ++kda_layer;
        }
        kernels::hc_post(s->attn_out, x, s->coef_a, kHcCoef, n_tokens, E, other, session_.stream());
        // --- the FFN sublayer: its own mixes, then the collapse those same mixes feed
        const float* ffn = weight(il, "hc_ffn_fn.weight", err);
        const float* fsc = weight(il, "hc_ffn_scale.weight", err);
        const float* fbs = weight(il, "hc_ffn_base.weight", err);
        const float* fw = weight(il, "ffn_norm.weight", err);
        if (!ffn || !fsc || !fbs || !fw) return false;
        kernels::hc_mixes(other, ffn, fsc, fbs, n_tokens, hca, s->hc_ws, s->coef_f, session_.stream());
        kernels::hc_pre_rms_norm(other, s->coef_f, kHcCoef, fw, n_tokens, E, geo_.rms_eps, s->cur, s->normed,
                                 session_.stream());
        if (!mlp(il, s->normed, n_tokens, err)) return false;
        kernels::hc_post(s->ffn_out, other, s->coef_f, kHcCoef, n_tokens, E, x, session_.stream());
        adapt_place(place_of(il, At::Stream), x, E, x, (int64_t) n_tokens * kHcMult);
        // The block ends where it began: `x` holds the streams its FFN left, and the next block reads `x`. The two
        // hc_posts alternate inside the block - attention reads `x` and writes `other`, the FFN reads `other` and
        // writes `x` - so swapping buffers here would drop this block's FFN out of the residual stream.
    }

    // the head: the unweighted mean of the four streams, its norm, then the projection of the window's last row
    kernels::hc_pre(x, s->hc_head, kHcMult, n_tokens, E, s->hsum, session_.stream());
    const float* ow = weight(-1, "output_norm.weight", err);
    if (!ow) return false;
    kernels::rms_norm_rows(s->hsum, ow, n_tokens, E, geo_.rms_eps, s->normed, session_.stream());
    // A drafted window needs a pick per row, so its rows all go through the output projection. Their buffer is the one
    // allocation here that the window plan does not count: at most a few rows of vocab floats, inside the reserve the
    // tier is told to leave for the pass.
    const int rows = std::min(std::max(logit_rows, 1), n_tokens);
    if (rows == 1) {
        const float* last = s->normed + (size_t) (n_tokens - 1) * E;
        if (!proj(model_.tensor("output.weight"), last, session_.logits(), 1,
                  geo_.n_vocab, E, err)) return false;
        adapt_place(head_place(geo_), session_.logits(), geo_.n_vocab, last, 1);
    } else {
        const uint64_t bytes = (uint64_t) rows * geo_.n_vocab * sizeof(float);
        if (bytes > row_bytes_) {
            cudaFree(row_rows_);
            row_rows_ = nullptr;
            row_bytes_ = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&row_rows_), bytes) != cudaSuccess) {
                err = "glm5next forward: the row logits of a " + std::to_string(rows) + "-row window: out of memory";
                return false;
            }
            row_bytes_ = bytes;
        }
        const float* tail = s->normed + (size_t) (n_tokens - rows) * E;
        if (!proj(model_.tensor("output.weight"), tail, row_rows_, rows,
                  geo_.n_vocab, E, err)) {
            cudaFree(row_rows_);
            row_rows_ = nullptr;
            row_bytes_ = 0;
            return false;
        }
        adapt_place(head_place(geo_), row_rows_, geo_.n_vocab, tail, rows);
        logit_rows_ = rows;
    }
    // The drafter's cache rows this window completes. It runs inside the window's own pass because everything it
    // reads - the collapsed hiddens, the indexer's cells, the scratch - belongs to this window.
    if (drafts_ && !mtp_rows(tokens, n_tokens, pos, err)) return false;
    return ck(core::window_sync::host_sync(session_.stream()), "the forward pass", err);
}

bool GlmForward::copy_logits(float* out, std::string& err) {
    return ck(cudaMemcpy(out, session_.logits(), (size_t) geo_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost),
              "logits", err);
}

bool GlmForward::copy_row_logits(float* out, std::string& err) {
    if (!logit_rows_) {
        err = "glm5next forward: this window kept no row logits";
        return false;
    }
    return ck(cudaMemcpy(out, row_rows_, (size_t) logit_rows_ * geo_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost),
              "row logits", err);
}

uint64_t forward_footprint_bytes(const Geometry& g, const Pack& p, bool wide) {
    // The widest packed input sets the q8_1 activation block; the constructor measures the same thing over the tensors
    // it accepts, and the pack's table is that set plus anything it refuses, so the answer here is never smaller.
    int kqmax = 0;
    uint64_t memo = 0;
    for (const auto& [name, t] : p.tensors) {
        if (t.type == 0) continue;
        if (!t.shape.empty() && (int) t.shape[0] > kqmax) kqmax = (int) t.shape[0];
        uint64_t values = 1;
        for (uint64_t d : t.shape) values *= d;
        if (values < kFp32SlotValues) memo += values * sizeof(float);
    }
    const int D = g.n_head * g.kda_head_dim;
    uint64_t bytes = kQ8Slack;
    if (kqmax > 0) bytes += kernels::native_q8_1_bytes(kqmax, kMmvqCols);
    bytes += kernels::native_q8_1_bytes(g.n_embd, kExpertRows);
    bytes += kernels::native_expert_scratch_bytes(kMaxSumRows, g.n_ff_exp);
    bytes += (uint64_t) kMaxSumRows * g.n_embd * sizeof(float);
    bytes += 2 * sizeof(ExpertPlan);
    bytes += prompt_moe_fixed_bytes(p);
    int n_kda = 0;
    for (int l = 0; l < g.n_model_layers(); ++l) if (!g.is_mla(l)) ++n_kda;
    if (D > 0) bytes += (uint64_t) n_kda * 3 * g.conv * D * sizeof(float);
    if (wide) bytes += (uint64_t) n_kda * kda_first_floats(g) * sizeof(float);
    if (g.nextn > 0) {
        const int stride = cell_expand_n_sel(g.kpool, std::max(1, g.idx_top_k / g.kpool), true);
        bytes += (2ull * (g.n_embd + stride) + g.n_vocab) * sizeof(float);
    }
    // A window wider than the narrow product's columns multiplies a packed weight through MMQ, which steps along its
    // rows 256 values at a time: a weight whose rows are shorter than a whole tile gets a padded copy of its own bytes,
    // kept for the rest of the session. Which of them that is comes from the same kernel's rule.
    for (const auto& [name, t] : p.tensors)
        if (t.type != 0 && !t.shape.empty() && prefill::mmq::read_past_bytes(t.type, (int64_t) t.shape[0]))
            bytes += t.bytes;
    return bytes + memo;
}

}  // namespace basalt::models::glm5next
