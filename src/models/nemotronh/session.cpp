// src/models/nemotronh/session.cpp - one nemotronh conversation and its forward pass.
//
// A layer is x += mixer(rms_norm(x)): the Mamba-2 mixer (in_proj into z | xBC | dt, the causal conv and SiLU on xBC, the
// selective scan, the gated group norm with z, out_proj), attention (q, k, v, no positional encoding, the fp16 KV cache,
// o_proj), the MoE (the router on the normed row, the experts on its latent projection through the expert tier, their
// weighted sum projected back, the shared expert beside them), or a dense relu^2 MLP. The head is the final norm and
// output.weight on the rows the caller asks logits for.
#include "models/nemotronh/session.hpp"

#include "basalt/artifact/dequant.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "models/nemotronh/kernels/ops.hpp"
#include "models/nemotronh/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kQ6_K = 14, kIQ4_NL = 20, kIQ4_XS = 23, kBF16 = 30;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("nemotronh: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

int max_input(const Geometry& g) {
    return std::max({g.n_embd, g.ssm_inner, g.n_ff_shexp, g.n_ff, g.expert_io(), g.n_head * g.head_dim, 32,
                     g.nextn_kinds.empty() ? 0 : 2 * g.n_embd});   // the MTP block's eh_proj reads two rows of the width
}

}  // namespace

uint64_t state_bytes(const Geometry& g, uint64_t context) {
    const uint64_t nm = (uint64_t) g.count('M'), na = (uint64_t) g.count('*');
    const uint64_t ssm = nm * (uint64_t) g.ssm_heads * g.ssm_head_dim() * g.ssm_state * sizeof(float);
    const uint64_t conv = nm * (uint64_t) std::max(g.ssm_conv - 1, 0) * g.conv_dim() * sizeof(float);
    const uint64_t kv = na * 2ull * context * (uint64_t) g.n_head_kv * g.head_dim * sizeof(uint16_t);
    return ssm + conv + kv;
}

/// The window's device buffers, each [T][width].
struct NemotronSession::Scratch {
    float* x = nullptr;         // the residual stream [T][E]
    float* normed = nullptr;    // [T][E]
    float* mix = nullptr;       // a mixer's output [T][E]
    float* aux = nullptr;       // a second [T][E]: the shared expert's output
    float* zxbcdt = nullptr;    // [T][in_proj rows]
    float* xbc = nullptr;       // [T][conv_dim]
    float* y = nullptr;         // [T][inner]
    float* yn = nullptr;        // [T][inner]
    float* q = nullptr;         // [T][n_head * hd]
    float* k = nullptr;         // [T][n_kv * hd]
    float* v = nullptr;
    float* ao = nullptr;        // [T][n_head * hd]
    float* up = nullptr;        // [T][max(n_ff, shared ff)]
    float* latent = nullptr;    // [T][width]
    float* esum = nullptr;      // [T][width]
    float* rlogits = nullptr;   // [T][n_expert]
    float* rweights = nullptr;  // [T][n_used]
    int32_t* rids = nullptr;    // [T][n_used]
    std::vector<void*> blocks;
};

uint64_t window_scratch_bytes(const Geometry& g, int T) {
    const uint64_t t = (uint64_t) T;
    const uint64_t floats = t * (4ull * g.n_embd + g.in_proj_rows() + g.conv_dim() + 2ull * g.ssm_inner + 2ull * g.n_head * g.head_dim +
                                 2ull * g.n_head_kv * g.head_dim + std::max(g.n_ff, g.n_ff_shexp) + 2ull * g.expert_io() +
                                 g.n_expert + g.n_used) +
                            (uint64_t) kMaxSumRows * g.expert_io();
    const uint64_t q8 = t * (uint64_t) max_input(g) / 32 * 36 + t * (uint64_t) g.expert_io() / 32 * 36;
    const uint64_t logits = (uint64_t) kMaxWindow * g.n_vocab * sizeof(float);
    return floats * sizeof(float) + q8 + kernels::native_expert_scratch_bytes(kMaxSumRows, std::max(g.n_ff_exp, 32)) + logits;
}

NemotronSession::NemotronSession(NemotronModel& model, std::string& err) : model_(model), g_(model.geo()) {
    const Geometry& g = g_;
    n_vocab_ = g.n_vocab;
    context_ = (uint64_t) model.context();
    if (g.ssm_state % 32 || g.ssm_state > 1024 || g.ssm_head_dim() * (g.ssm_state / 32) > 1024) {
        err = "nemotronh: the scan takes a state of whole 32-column runs and at most 1024 threads a head; this pack has " +
              std::to_string(g.ssm_head_dim()) + " x " + std::to_string(g.ssm_state);
        return;
    }
    if (g.count('*') > 0 && g.head_dim != 128) {
        err = "nemotronh: the attention kernel takes heads of 128 values, this pack's are " + std::to_string(g.head_dim);
        return;
    }
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        err = "nemotronh: cannot create a CUDA stream";
        return;
    }
    int nm = 0, na = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        mamba_index_.push_back(g.kind(l) == 'M' ? nm++ : -1);
        attn_index_.push_back(g.kind(l) == '*' ? na++ : -1);
    }
    mtp_ = model.mtp_on();
    if (mtp_) mtp_attn_ = na++;   // the MTP block's attention keeps a cache of its own after the stack's
    const size_t ssm = (size_t) nm * g.ssm_heads * g.ssm_head_dim() * g.ssm_state;
    const size_t conv = (size_t) nm * std::max(g.ssm_conv - 1, 0) * g.conv_dim();
    const size_t kv = (size_t) na * context_ * g.n_head_kv * g.head_dim;
    if ((ssm && !ck(cudaMalloc(reinterpret_cast<void**>(&ssm_state_), ssm * sizeof(float)), "the Mamba-2 states", err)) ||
        (conv && !ck(cudaMalloc(reinterpret_cast<void**>(&conv_hist_), conv * sizeof(float)), "the conv histories", err)) ||
        (kv && (!ck(cudaMalloc(reinterpret_cast<void**>(&kv_k_), kv * sizeof(uint16_t)), "the KV cache", err) ||
                !ck(cudaMalloc(reinterpret_cast<void**>(&kv_v_), kv * sizeof(uint16_t)), "the KV cache", err))))
        return;
    if (mtp_ && ((ssm && !ck(cudaMalloc(reinterpret_cast<void**>(&ssm_snap_), ssm * sizeof(float)), "the drafted window's states", err)) ||
                 (conv && !ck(cudaMalloc(reinterpret_cast<void**>(&conv_snap_), conv * sizeof(float)), "the drafted window's histories", err))))
        return;
    reset_states();
    s_ = std::make_unique<Scratch>();
    const int T = kMaxWindow, W = g.expert_io();
    if (!alloc_scratch(*s_, T, err)) return;
    cur_ = s_.get();
    for (float** q : {&ex_rows_, &rows_}) {
        const size_t n = q == &ex_rows_ ? (size_t) kMaxSumRows * W : (size_t) kMaxWindow * n_vocab_;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(q), n * sizeof(float)), "the window scratch", err)) return;
    }
    if (!err.empty()) return;
    if (!ck(cudaMalloc(&dq8_, (size_t) T * max_input(g) / 32 * 36), "the q8_1 rows", err) ||
        !ck(cudaMalloc(&x_q8_, (size_t) T * W / 32 * 36), "the experts' q8_1 rows", err) ||
        !ck(cudaMalloc(&ex_scr_, kernels::native_expert_scratch_bytes(kMaxSumRows, std::max(g.n_ff_exp, 32))), "the experts' scratch", err) ||
        !ck(cudaMalloc(&plan_dev_[0], sizeof(ExpertPlan)), "the expert plan", err) ||
        !ck(cudaMalloc(&plan_dev_[1], sizeof(ExpertPlan)), "the expert plan", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&pick_), kMaxWindow * sizeof(int32_t)), "the pick", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_ids_), (size_t) T * std::max(g.n_used, 1) * sizeof(int32_t), cudaHostAllocDefault),
            "the pinned picks", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_x_), (size_t) T * W * sizeof(float), cudaHostAllocDefault), "the pinned rows", err) ||
        !ck(cudaHostAlloc(&h_join_, 64, cudaHostAllocMapped | cudaHostAllocPortable), "the join word", err) ||
        !ck(cudaHostGetDevicePointer(&d_join_, h_join_, 0), "the join word's mapping", err) ||
        !ck(cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming), "the picks' event", err))
        return;
    pend_ = std::make_unique<PendingCpu>();
    if (mtp_) {
        const size_t rows = (size_t) std::max(kPromptChunk, kMaxWindow);
        if (!ck(cudaMalloc(reinterpret_cast<void**>(&hring_), (size_t) kRing * g.n_embd * sizeof(float)), "the MTP ring", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&mh_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&mx_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&me_), rows * g.n_embd * sizeof(float)), "the MTP rows", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&mcat_), rows * 2 * g.n_embd * sizeof(float)), "the MTP rows", err) ||
            !ck(cudaMalloc(reinterpret_cast<void**>(&mlogits_), (size_t) n_vocab_ * sizeof(float)), "the draft's logits", err))
            return;
        h_mlogits_.resize((size_t) n_vocab_);
    }
    std::memset(h_join_, 0, 64);
    std::string why;
    if (!open_prompt_path(why)) {
        basalt::log::warn("basalt nemotronh session", "prompt path off (%s): prompts are read %d tokens a window", why.c_str(), kMaxWindow);
        pmoe_.reset();
        if (ws_)
            for (void* q : ws_->blocks) cudaFree(q);
        ws_.reset();
    }
    basalt::log::info("basalt nemotronh session", "context=%llu caches=%.1f MiB window scratch=%.1f MiB prompt chunk=%d", (unsigned long long) context_,
                      state_bytes(g, context_) / 1048576.0, window_scratch_bytes(g, kMaxWindow) / 1048576.0, ws_ ? kPromptChunk : 0);
}

bool NemotronSession::alloc_scratch(Scratch& sc, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, W = g.expert_io();
    auto f = [&](float*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n, 1) * sizeof(float)) != cudaSuccess) {
            cudaGetLastError();
            err = "nemotronh: out of device memory for a pass's scratch";
            return;
        }
        sc.blocks.push_back(v);
        q = (float*) v;
    };
    f(sc.x, (size_t) T * E);
    f(sc.normed, (size_t) T * E);
    f(sc.mix, (size_t) T * E);
    f(sc.aux, (size_t) T * E);
    f(sc.zxbcdt, (size_t) T * g.in_proj_rows());
    f(sc.xbc, (size_t) T * g.conv_dim());
    f(sc.y, (size_t) T * g.ssm_inner);
    f(sc.yn, (size_t) T * g.ssm_inner);
    f(sc.q, (size_t) T * g.n_head * g.head_dim);
    f(sc.k, (size_t) T * g.n_head_kv * g.head_dim);
    f(sc.v, (size_t) T * g.n_head_kv * g.head_dim);
    f(sc.ao, (size_t) T * g.n_head * g.head_dim);
    f(sc.up, (size_t) T * std::max(g.n_ff, g.n_ff_shexp * std::max(g.n_shared, 1)));
    f(sc.latent, (size_t) T * W);
    // the experts' input rows past the model's width stay zero: only the first expert_width() columns are written
    if (err.empty() && cudaMemset(sc.latent, 0, (size_t) T * W * sizeof(float)) != cudaSuccess) err = "nemotronh: clearing the experts' rows failed";
    f(sc.esum, (size_t) T * W);
    f(sc.rlogits, (size_t) T * std::max(g.n_expert, 1));
    f(sc.rweights, (size_t) T * std::max(g.n_used, 1));
    f(reinterpret_cast<float*&>(sc.rids), (size_t) T * std::max(g.n_used, 1));
    return err.empty();
}

bool NemotronSession::open_prompt_path(std::string& err) {
    namespace mmq = prefill::mmq;
    const Geometry& g = g_;
    const Pack& p = model_.pack();
    if (!prompt_moe_usable(p)) {
        err = "the build or the experts' formats have no MMQ product";
        return false;
    }
    // every projection a chunk multiplies needs an MMQ product at its rows
    for (int l = 0; l < g.n_layers; ++l) {
        std::vector<std::pair<const char*, int>> names;
        switch (g.kind(l)) {
            case 'M': names = {{"ssm_in.weight", g.in_proj_rows()}, {"ssm_out.weight", g.n_embd}}; break;
            case '*': names = {{"attn_q.weight", g.n_head * g.head_dim}, {"attn_k.weight", g.n_head_kv * g.head_dim},
                               {"attn_v.weight", g.n_head_kv * g.head_dim}, {"attn_output.weight", g.n_embd}}; break;
            case 'E':
                if (g.latent > 0) names = {{"ffn_latent_down.weight", g.expert_width()}, {"ffn_latent_up.weight", g.n_embd}};
                if (g.n_shared > 0) {
                    names.push_back({"ffn_up_shexp.weight", g.n_ff_shexp * g.n_shared});
                    names.push_back({"ffn_down_shexp.weight", g.n_embd});
                }
                break;
            default: names = {{"ffn_up.weight", g.n_ff}, {"ffn_down.weight", g.n_embd}}; break;
        }
        for (const auto& [name, rows] : names) {
            const DevTensor* t = model_.tensor(l, name);
            if (!t || !mmq::supported(t->type) || !mmq::fits(t->type, rows)) {
                err = "blk." + std::to_string(l) + "." + name + " has no MMQ product";
                return false;
            }
            const int64_t tile = ((int64_t) t->type << 32) | (uint32_t) rows;
            if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) mmq_tiles_.push_back(tile);
        }
    }
    if (mtp_) {
        const int L0 = g.n_layers, L1 = g.n_layers + 1;
        std::vector<std::pair<int, std::pair<const char*, int>>> more = {
            {L0, {"nextn.eh_proj.weight", g.n_embd}}, {L0, {"attn_q.weight", g.n_head * g.head_dim}},
            {L0, {"attn_k.weight", g.n_head_kv * g.head_dim}}, {L0, {"attn_v.weight", g.n_head_kv * g.head_dim}},
            {L0, {"attn_output.weight", g.n_embd}}};
        if (g.latent > 0) {
            more.push_back({L1, {"ffn_latent_down.weight", g.expert_width()}});
            more.push_back({L1, {"ffn_latent_up.weight", g.n_embd}});
        }
        if (g.n_shared > 0) {
            more.push_back({L1, {"ffn_up_shexp.weight", g.n_ff_shexp * g.n_shared}});
            more.push_back({L1, {"ffn_down_shexp.weight", g.n_embd}});
        }
        for (const auto& [l, nr] : more) {
            const DevTensor* t = model_.tensor(l, nr.first);
            if (!t || !mmq::supported(t->type) || !mmq::fits(t->type, nr.second)) {
                err = "blk." + std::to_string(l) + "." + nr.first + " has no MMQ product";
                return false;
            }
            const int64_t tile = ((int64_t) t->type << 32) | (uint32_t) nr.second;
            if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) mmq_tiles_.push_back(tile);
        }
    }
    ws_ = std::make_unique<Scratch>();
    if (!alloc_scratch(*ws_, kPromptChunk, err)) return false;
    mmq_ = std::make_unique<mmq::Context>();
    pmoe_ = std::make_unique<PromptMoe>(model_, stream_);
    if (!ck(cudaMalloc(&wxq_, mmq::q8_bytes(kPromptChunk, max_input(g))), "the prompt chunk's activations", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&wbounds_), 2 * sizeof(int32_t)), "the prompt chunk's bounds", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&wids_), (kPromptChunk + 512) * sizeof(int32_t)), "the prompt chunk's rows", err) ||
        !ck(cudaHostAlloc(reinterpret_cast<void**>(&h_wids_), (size_t) kPromptSpan * std::max(g.n_used, 1) * sizeof(int32_t),
                          cudaHostAllocDefault), "the prompt span's pinned picks", err) ||
        !pmoe_->init(kPromptSpan, err))
        return false;
    const size_t S = kPromptSpan, E = (size_t) g.n_embd, W = (size_t) g.expert_io(), K = (size_t) std::max(g.n_used, 1);
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&sx_), S * E * sizeof(float)), "the prompt span", err) ||
        (mtp_ && !ck(cudaMalloc(reinterpret_cast<void**>(&sx2_), S * E * sizeof(float)), "the prompt span", err)) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&slat_), S * W * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMemset(slat_, 0, S * W * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sesum_), S * W * sizeof(float)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sids_), S * K * sizeof(int32_t)), "the prompt span", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&sw_), S * K * sizeof(float)), "the prompt span", err))
        return false;
    mmq::iota(wids_, kPromptChunk + 512, stream_);
    // every tile a chunk's projections take, readied now: their modules then count before the expert tier is sized
    for (int64_t tile : mmq_tiles_) mmq::load((int) (tile >> 32), (int64_t) (uint32_t) tile);
    return ck(cudaDeviceSynchronize(), "the prompt path", err);
}

NemotronSession::~NemotronSession() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (s_)
        for (void* p : s_->blocks) cudaFree(p);
    for (void* p : {(void*) ssm_state_, (void*) conv_hist_, (void*) kv_k_, (void*) kv_v_, dq8_, x_q8_, ex_scr_, plan_dev_[0], plan_dev_[1],
                    (void*) pick_, (void*) d_bias_, (void*) d_resample_bias_, (void*) d_mask_, (void*) lp_, (void*) lp_pick_})
        if (p) cudaFree(p);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_x_) cudaFreeHost(h_x_);
    if (pend_) finish_pending();
    for (void* q : {(void*) hring_, (void*) mh_, (void*) mx_, (void*) me_, (void*) mcat_, (void*) mlogits_, (void*) ssm_snap_, (void*) conv_snap_})
        if (q) cudaFree(q);
    if (h_join_) cudaFreeHost(h_join_);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    pmoe_.reset();
    if (ws_)
        for (void* q : ws_->blocks) cudaFree(q);
    for (void* q : {wxq_, (void*) wbounds_, (void*) wids_, (void*) sx_, (void*) sx2_, (void*) slat_, (void*) sesum_, (void*) sids_, (void*) sw_})
        if (q) cudaFree(q);
    for (void* q : mmq_pad_) cudaFree(q);
    if (h_wids_) cudaFreeHost(h_wids_);
    if (stream_) cudaStreamDestroy(stream_);
}

void NemotronSession::finish_pending() {
    if (!pend_ || !pend_->on) return;
    core::ExpertTier* tier = model_.tier();
    tier->finish_cpu();
    pend_->jw.raise();
    tier->promote(pend_->layer, pend_->lk);
    pend_->on = false;
}

void NemotronSession::reset_states() {
    const Geometry& g = g_;
    const int nm = g.count('M');
    if (ssm_state_) cudaMemsetAsync(ssm_state_, 0, (size_t) nm * g.ssm_heads * g.ssm_head_dim() * g.ssm_state * sizeof(float), stream_);
    if (conv_hist_) cudaMemsetAsync(conv_hist_, 0, (size_t) nm * std::max(g.ssm_conv - 1, 0) * g.conv_dim() * sizeof(float), stream_);
}

const DevTensor* NemotronSession::need(int layer, const char* suffix, std::string& err) const {
    const DevTensor* t = layer < 0 ? model_.tensor(suffix) : model_.tensor(layer, suffix);
    if (!t || !t->ptr) err = "nemotronh: the pack has no " + (layer < 0 ? std::string() : "blk." + std::to_string(layer) + ".") + suffix;
    return t;
}

bool NemotronSession::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready) {
    if (!w) return false;
    uint64_t rows = 1;
    for (size_t a = 1; a < w->shape.size(); ++a) rows *= w->shape[a];
    if (w->shape.empty() || w->shape[0] != (uint64_t) K || rows != (uint64_t) N) {
        err = "nemotronh: '" + w->name + "' is not the " + std::to_string(K) + " x " + std::to_string(N) + " the geometry wants";
        return false;
    }
    if (wide_) return wide_proj(w, x, y, T, N, K, err);
    if (!kernels::native_mmvq_supported(w->type)) {
        err = "nemotronh: '" + w->name + "' is " + ggml_type_name((uint32_t) w->type) + ", which the decode product does not take";
        return false;
    }
    if (!q8_ready) kernels::native_quantize_q8_1(x, dq8_, K, T, stream_);
    kernels::native_mmvq(w->type, w->ptr, dq8_, y, K, N, T, stream_);
    return true;
}

bool NemotronSession::embed(const int32_t* tokens, int T, float* out, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || te->shape.empty() || (int) te->shape[0] != E) {
        err = "nemotronh: token_embd.weight is not the geometry's width";
        return false;
    }
    uint64_t row = 0;
    int blck = 1;
    switch (te->type) {
        case kF32: row = 4ull * E; break;
        case kBF16: row = 2ull * E; break;
        case kQ8_0: blck = 32; row = (uint64_t) E / 32 * 34; break;
        case kQ6_K: blck = 256; row = (uint64_t) E / 256 * 210; break;
        case kIQ4_NL: blck = 32; row = (uint64_t) E / 32 * 18; break;
        case kIQ4_XS: blck = 256; row = (uint64_t) E / 256 * 136; break;
        default: break;
    }
    if (!row || E % blck) {
        err = "nemotronh: token_embd.weight is " + std::string(ggml_type_name((uint32_t) te->type)) + ", which the pass does not read";
        return false;
    }
    std::vector<float> host((size_t) T * E);
    std::vector<uint8_t> buf(row);
    for (int t = 0; t < T; ++t) {
        const int32_t v = tokens[t];
        if (v < 0 || v >= g.n_vocab) {
            err = "nemotronh: token id " + std::to_string(v) + " is outside the vocabulary";
            return false;
        }
        if (!platform::pread_all(model_.read_fd(), buf.data(), row, te->offset + (uint64_t) v * row)) {
            err = "nemotronh: cannot read the embedding of token " + std::to_string(v);
            return false;
        }
        float* dst = host.data() + (size_t) t * E;
        const uint8_t* p = buf.data();
        switch (te->type) {
            case kF32: dequantize_f32(p, dst, E); break;
            case kBF16: dequantize_bf16(p, dst, E); break;
            case kQ8_0: for (int b = 0; b < E / 32; ++b) dequantize_q8_0(p + b * 34, dst + b * 32); break;
            case kQ6_K: for (int b = 0; b < E / 256; ++b) dequantize_q6_K(p + b * 210, dst + b * 256); break;
            case kIQ4_NL: for (int b = 0; b < E / 32; ++b) dequantize_iq4_nl(p + b * 18, dst + b * 32); break;
            case kIQ4_XS: for (int b = 0; b < E / 256; ++b) dequantize_iq4_xs(p + b * 136, dst + b * 256); break;
            default: break;
        }
    }
    return ck(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream_), "the embedding", err);
}

bool NemotronSession::mamba(int layer, int mi, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, R = g.in_proj_rows(), C = g.conv_dim(), K = g.ssm_conv, I = g.ssm_inner;
    const int H = g.ssm_heads, P = g.ssm_head_dim(), G = g.ssm_groups, N = g.ssm_state;
    const DevTensor *in = need(layer, "ssm_in.weight", err), *outp = need(layer, "ssm_out.weight", err),
                    *cw = need(layer, "ssm_conv1d.weight", err), *cb = need(layer, "ssm_conv1d.bias", err),
                    *a = need(layer, "ssm_a", err), *d = need(layer, "ssm_d", err), *dtb = need(layer, "ssm_dt.bias", err),
                    *nw = need(layer, "ssm_norm.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    if (!proj(in, normed, s->zxbcdt, T, R, E, err)) return false;
    float* hist = conv_hist_ + (size_t) mi * std::max(K - 1, 0) * C;
    float* state = ssm_state_ + (size_t) mi * H * P * N;
    const float* xbc_in = s->zxbcdt + I;   // z | xBC | dt
    mamba_conv(xbc_in, R, (const float*) cw->ptr, (const float*) cb->ptr, hist, s->xbc, T, C, K, stream_);
    float* snap = nullptr;
    if (snap_rows_) {   // the history and the state after the window's first row, for a draft the next window drops
        float* hsnap = conv_snap_ + (size_t) mi * std::max(K - 1, 0) * C;
        cudaMemcpyAsync(hsnap, hist, (size_t) std::max(K - 1, 0) * C * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        conv_hist_update(hsnap, xbc_in, R, 1, C, K, stream_);
        snap = ssm_snap_ + (size_t) mi * H * P * N;
    }
    conv_hist_update(hist, xbc_in, R, T, C, K, stream_);
    ssd_scan(s->xbc, s->zxbcdt + I + C, R, (const float*) a->ptr, (const float*) d->ptr, (const float*) dtb->ptr, state, s->y, T, H, P,
             G, N, stream_, snap, 0);
    gated_group_norm(s->y, s->zxbcdt, R, (const float*) nw->ptr, s->yn, T, I, G, g.rms_eps, stream_);
    return proj(outp, s->yn, out, T, E, I, err);
}

bool NemotronSession::attention(int layer, int ai, const float* normed, float* out, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
    const DevTensor *wq = need(layer, "attn_q.weight", err), *wk = need(layer, "attn_k.weight", err),
                    *wv = need(layer, "attn_v.weight", err), *wo = need(layer, "attn_output.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    if (!wide_) kernels::native_quantize_q8_1(normed, dq8_, E, T, stream_);   // the three projections read the same row
    if (!proj(wq, normed, s->q, T, NH * HD, E, err, !wide_) || !proj(wk, normed, s->k, T, NKV * HD, E, err, !wide_) ||
        !proj(wv, normed, s->v, T, NKV * HD, E, err, !wide_))
        return false;
    const size_t layer_cells = context_ * (size_t) NKV * HD;
    uint16_t* kc = kv_k_ + (size_t) ai * layer_cells;
    uint16_t* vc = kv_v_ + (size_t) ai * layer_cells;
    kv_write(s->k, s->v, kc, vc, pos, T, NKV, HD, stream_);
    attn128(s->q, kc, vc, s->ao, pos, T, NH, NKV, stream_);
    return proj(wo, s->ao, out, T, E, NH * HD, err);
}

bool NemotronSession::mlp(int layer, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const DevTensor *up = need(layer, "ffn_up.weight", err), *down = need(layer, "ffn_down.weight", err);
    if (!err.empty()) return false;
    if (!proj(up, normed, cur_->up, T, g.n_ff, g.n_embd, err)) return false;
    relu2(cur_->up, (int64_t) T * g.n_ff, stream_);
    return proj(down, cur_->up, out, T, g.n_embd, g.n_ff, err);
}

bool NemotronSession::moe(int layer, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, W = g.expert_io(), K = g.n_used;
    core::ExpertTier* tier = model_.tier();
    if (!tier || !model_.has_experts(layer)) {
        err = "nemotronh: layer " + std::to_string(layer) + " routes to experts and the model opened no expert tier for them";
        return false;
    }
    const kernels::NativeExpertLayout& L = model_.expert_layout(layer);
    const DevTensor *gate = need(layer, "ffn_gate_inp.weight", err), *bias = need(layer, "exp_probs_b.bias", err);
    const DevTensor *sh_up = g.n_shared > 0 ? need(layer, "ffn_up_shexp.weight", err) : nullptr;
    const DevTensor *sh_down = g.n_shared > 0 ? need(layer, "ffn_down_shexp.weight", err) : nullptr;
    const DevTensor *lat_down = g.latent > 0 ? need(layer, "ffn_latent_down.weight", err) : nullptr;
    const DevTensor *lat_up = g.latent > 0 ? need(layer, "ffn_latent_up.weight", err) : nullptr;
    if (!err.empty()) return false;
    if (gate->type != kF32 || bias->type != kF32) {
        err = "nemotronh: layer " + std::to_string(layer) + "'s router is not F32";
        return false;
    }
    Scratch* s = cur_;
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    kernels::router(normed, (const float*) gate->ptr, (const float*) bias->ptr, T, ra, s->rlogits, s->rids, s->rweights, stream_);
    // the experts' input: the latent projection of the normed row, or the row itself in whole tiles
    const float* lat = s->latent;
    if (lat_down) {
        if (!proj(lat_down, normed, s->latent, T, W, E, err)) return false;
    } else if (!ck(cudaMemcpy2DAsync(s->latent, (size_t) W * sizeof(float), normed, (size_t) E * sizeof(float), (size_t) E * sizeof(float), T,
                                     cudaMemcpyDeviceToDevice, stream_), "the experts' rows", err)) {
        return false;
    }
    if (!ck(cudaMemcpyAsync(h_ids_, s->rids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, lat, (size_t) T * W * sizeof(float), cudaMemcpyDeviceToHost, stream_), "expert activation", err) ||
        !ck(cudaEventRecord(ids_ready_, stream_), "expert ids", err))
        return false;
    // the shared expert on the normed row, on the card while the host and the CPU work on the routed experts
    if (sh_up && sh_down) {
        const int SF = g.n_ff_shexp * g.n_shared;
        if (!proj(sh_up, normed, s->up, T, SF, E, err)) return false;
        relu2(s->up, (int64_t) T * SF, stream_);
        if (!proj(sh_down, s->up, s->aux, T, E, SF, err)) return false;
    }
    // the layer before's CPU share ends here: the copies above are queued behind its word
    finish_pending();
    if (!ck(cudaEventSynchronize(ids_ready_), "expert ids", err)) return false;
    for (int t0 = 0; t0 < T; t0 += kBlockTokens) {
        const int nt = std::min(kBlockTokens, T - t0);
        tier->pump(layer, 2 + nt);
        kernels::native_quantize_q8_1(lat + (size_t) t0 * W, x_q8_, W, nt, stream_);
        int32_t uniq[kMaxSumRows];
        int uidx[kMaxSumRows];
        core::ExpertTier::Use use[kMaxSumRows];
        int nu = 0;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[(size_t) (t0 + t) * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu] = e;
                    use[nu] = core::ExpertTier::Use{};
                    ++nu;
                }
                uidx[t * K + k] = u;
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        core::ExpertTier::Lookup lk;
        if (!tier->lookup(layer, uniq, nu, lk, err)) return false;
        const int n_fetched = tier->fetch(layer, lk, use);
        bool cpu = false, reading = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
        }
        if (cpu) tier->start_cpu_window(layer, h_x_ + (size_t) t0 * W, lk, use, model_.host_rows());
        RowPtrs rp{};
        for (int r = 0; r < nt * K; ++r) {
            const int i = uidx[r];
            rp.p[r] = lk.dev[i] ? ex_rows_ + (size_t) r * W : lk.dropped[i] ? tier->zero_row() : model_.host_rows_dev() + (size_t) r * W;
        }
        const auto gpu_share = [&](ExpertPlan& pl, int ngroups, int nentries, void* dev_plan) {
            put_words(&pl, dev_plan, kPlanWords, stream_);
            const ExpertPlan* dp = (const ExpertPlan*) dev_plan;
            kernels::native_expert_grouped(L, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ngroups, nentries, x_q8_, ex_scr_, ex_rows_,
                                           stream_);
        };
        ExpertPlan held{}, fetched{};
        int ngh = 0, neh = 0, ngf = 0, nef = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i]) continue;
            ExpertPlan& pl = lk.fetched[i] ? fetched : held;
            int& ng = lk.fetched[i] ? ngf : ngh;
            int& ne = lk.fetched[i] ? nef : neh;
            pl.ptr[ng] = (unsigned long long) lk.dev[i];
            pl.start[ng] = ne;
            for (int j = 0; j < use[i].nt; ++j) {
                pl.dst[ne] = use[i].row[j];
                pl.tok[ne] = use[i].tok[j];
                ++ne;
            }
            ++ng;
        }
        held.start[ngh] = neh;
        held.ng[0] = ngh;
        if (ngh) gpu_share(held, ngh, neh, plan_dev_[0]);
        if (n_fetched) {
            fetched.start[ngf] = nef;
            fetched.ng[0] = ngf;
            tier->await_fetch(stream_);
            if (ngf) gpu_share(fetched, ngf, nef, plan_dev_[1]);
        }
        core::JoinWord jw;
        if (cpu || reading) {
            jw.word = (uint32_t*) h_join_;
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_flag_ge((const uint32_t*) d_join_, jw.value, stream_);
        }
        weighted_sum_block(rp, s->rweights + (size_t) t0 * K, nt, K, W, s->esum + (size_t) t0 * W, stream_);
        if (cpu && !reading && T <= kBlockTokens) {
            // the host goes on queueing the layers that follow, all behind the word; the CPU's share ends before the next
            // wait on the host (finish_pending)
            pend_->on = true;
            pend_->layer = layer;
            pend_->lk = lk;
            pend_->jw = jw;
            jw.armed = false;
            tier->mark_gap(stream_);
            break;
        }
        if (cpu) tier->finish_cpu();
        if (reading) {
            if (!tier->await_reads(err)) return false;
            tier->start_cpu_window(layer, h_x_ + (size_t) t0 * W, lk, use, model_.host_rows(), /*reading=*/true);
            tier->finish_cpu();
        }
        jw.raise();
        if (cpu || reading) tier->promote(layer, lk);
        tier->mark_gap(stream_);
    }
    // the experts' sum back to the model's width, and the shared expert beside it
    if (lat_up) {
        if (!proj(lat_up, s->esum, out, T, E, W, err)) return false;
    } else if (!ck(cudaMemcpy2DAsync(out, (size_t) E * sizeof(float), s->esum, (size_t) W * sizeof(float), (size_t) E * sizeof(float), T,
                                     cudaMemcpyDeviceToDevice, stream_), "the expert sum", err)) {
        return false;
    }
    if (sh_up && sh_down) kernels::add_scaled(out, s->aux, nullptr, (int64_t) T * E, stream_);
    return true;
}

bool NemotronSession::run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err) {
    if (T <= 0 || T > kMaxWindow) {
        err = "nemotronh: a window of " + std::to_string(T) + " tokens; the pass runs 1 to " + std::to_string(kMaxWindow);
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "nemotronh: the window reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    if (core::ExpertTier* tier = model_.tier()) tier->begin_token(T);
    cur_ = s_.get();
    wide_ = false;
    if (!embed(tokens, T, cur_->x, err)) return false;
    return layers(T, pos, logit_rows, err);
}

bool NemotronSession::run_span(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    if (!ws_ || T <= 0 || T > kPromptSpan) {
        err = "nemotronh: a prompt span of " + std::to_string(T) + " tokens without a prompt path for it";
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "nemotronh: the span reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) +
              "-token cache";
        return false;
    }
    cur_ = ws_.get();
    wide_ = true;
    bool ok = embed(tokens, T, sx_, err);
    for (int l = 0; ok && l < g.n_layers; ++l) {
        const char k = g.kind(l);
        ok = k == 'E' ? span_moe(l, sx_, T, err)
                      : span_mixer(l, k, k == 'M' ? mamba_index_[(size_t) l] : k == '*' ? attn_index_[(size_t) l] : -1, sx_, T, pos, err);
    }
    if (ok) {
        const DevTensor *on = need(-1, "output_norm.weight", err), *head = need(-1, "output.weight", err);
        ok = on && head;
        if (ok) {
            kernels::rms_norm_rows(sx_ + (size_t) (T - 1) * E, (const float*) on->ptr, ws_->normed, 1, E, g.rms_eps, stream_);
            wide_ = false;   // the head reads one row
            ok = proj(head, ws_->normed, rows_, 1, g.n_vocab, E, err);
            wide_ = true;
        }
    }
    if (ok) {
        logit_rows_ = 1;
        ran_ = true;
        // the MTP block reads the ring's row before the span, which the span's own rows may overwrite
        if (mtp_) ok = mtp_span(tokens, T, pos, err);
        if (ok && mtp_) keep_hidden(sx_, 0, T, pos);
    }
    cur_ = s_.get();
    wide_ = false;
    return ok && ck(cudaGetLastError(), "the prompt span", err);
}

bool NemotronSession::span_mixer(int layer, char kind, int index, float* X, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    const DevTensor* nw = need(layer, "attn_norm.weight", err);
    if (!nw) return false;
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        float* x = X + (size_t) off * E;
        kernels::rms_norm_rows(x, (const float*) nw->ptr, ws_->normed, n, E, g.rms_eps, stream_);
        const bool ok = kind == 'M'   ? mamba(layer, index, ws_->normed, ws_->mix, n, err)
                        : kind == '*' ? attention(layer, index, ws_->normed, ws_->mix, n, pos + off, err)
                                      : mlp(layer, ws_->normed, ws_->mix, n, err);
        if (!ok) return false;
        kernels::add_scaled(x, ws_->mix, nullptr, (int64_t) n * E, stream_);
    }
    return true;
}

bool NemotronSession::span_moe(int layer, float* X, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, W = g.expert_io(), K = g.n_used;
    const DevTensor *nw = need(layer, "attn_norm.weight", err), *gate = need(layer, "ffn_gate_inp.weight", err),
                    *bias = need(layer, "exp_probs_b.bias", err);
    const DevTensor *sh_up = g.n_shared > 0 ? need(layer, "ffn_up_shexp.weight", err) : nullptr;
    const DevTensor *sh_down = g.n_shared > 0 ? need(layer, "ffn_down_shexp.weight", err) : nullptr;
    const DevTensor *lat_down = g.latent > 0 ? need(layer, "ffn_latent_down.weight", err) : nullptr;
    const DevTensor *lat_up = g.latent > 0 ? need(layer, "ffn_latent_up.weight", err) : nullptr;
    if (!err.empty()) return false;
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    // the router, the latent rows and the shared expert, a chunk at a time; the shared expert's output joins the
    // residual now, the routed experts' once they have run over the whole span
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        float* x = X + (size_t) off * E;
        kernels::rms_norm_rows(x, (const float*) nw->ptr, ws_->normed, n, E, g.rms_eps, stream_);
        kernels::router(ws_->normed, (const float*) gate->ptr, (const float*) bias->ptr, n, ra, ws_->rlogits, sids_ + (size_t) off * K,
                        sw_ + (size_t) off * K, stream_);
        if (lat_down) {
            if (!wide_proj(lat_down, ws_->normed, slat_ + (size_t) off * W, n, W, E, err)) return false;
        } else if (!ck(cudaMemcpy2DAsync(slat_ + (size_t) off * W, (size_t) W * sizeof(float), ws_->normed, (size_t) E * sizeof(float),
                                         (size_t) E * sizeof(float), n, cudaMemcpyDeviceToDevice, stream_), "the experts' rows", err)) {
            return false;
        }
        if (sh_up && sh_down) {
            const int SF = g.n_ff_shexp * g.n_shared;
            if (!wide_proj(sh_up, ws_->normed, ws_->up, n, SF, E, err)) return false;
            relu2(ws_->up, (int64_t) n * SF, stream_);
            if (!wide_proj(sh_down, ws_->up, ws_->aux, n, E, SF, err)) return false;
            kernels::add_scaled(x, ws_->aux, nullptr, (int64_t) n * E, stream_);
        }
    }
    if (!ck(cudaMemcpyAsync(h_wids_, sids_, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaStreamSynchronize(stream_), "expert ids", err))
        return false;
    if (!pmoe_->routed(layer, T, slat_, h_wids_, sw_, sesum_, err)) return false;
    for (int off = 0; off < T; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, T - off);
        float* x = X + (size_t) off * E;
        if (lat_up) {
            if (!wide_proj(lat_up, sesum_ + (size_t) off * W, ws_->mix, n, E, W, err)) return false;
            kernels::add_scaled(x, ws_->mix, nullptr, (int64_t) n * E, stream_);
        } else {
            if (!ck(cudaMemcpy2DAsync(ws_->mix, (size_t) E * sizeof(float), sesum_ + (size_t) off * W, (size_t) W * sizeof(float),
                                      (size_t) E * sizeof(float), n, cudaMemcpyDeviceToDevice, stream_), "the expert sum", err))
                return false;
            kernels::add_scaled(x, ws_->mix, nullptr, (int64_t) n * E, stream_);
        }
    }
    return true;
}

bool NemotronSession::mtp_span(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    // cell c reads the hidden state at c and the token at c + 1: this span covers cells pos - 1 .. pos + T - 2
    const Geometry& g = g_;
    const int E = g.n_embd, L0 = g.n_layers, L1 = g.n_layers + 1;
    const DevTensor *on = need(-1, "output_norm.weight", err), *eh = need(L0, "nextn.eh_proj.weight", err),
                    *en = need(L0, "nextn.enorm.weight", err), *hn = need(L0, "nextn.hnorm.weight", err);
    if (!err.empty()) return false;
    const int first = pos > 0 ? 0 : 1;
    const int Tm = T - first;
    const int64_t cell0 = pos - 1 + first;
    for (int off = 0; off < Tm; off += kPromptChunk) {
        const int n = std::min(kPromptChunk, Tm - off);
        const int64_t c0 = cell0 + off;
        // the rows' hidden states: the ring's for the cell before the span, the span's own after it
        int lead = 0;
        if (c0 == pos - 1) {
            cudaMemcpyAsync(mh_, hring_ + (size_t) ((pos - 1) % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            lead = 1;
        }
        if (n > lead)
            kernels::rms_norm_rows(sx_ + (size_t) (c0 + lead - pos) * E, (const float*) on->ptr, mh_ + (size_t) lead * E, n - lead, E,
                                   g.rms_eps, stream_);
        if (!embed(tokens + (c0 + 1 - pos), n, mx_, err)) return false;
        kernels::rms_norm_rows(mx_, (const float*) en->ptr, me_, n, E, g.rms_eps, stream_);
        cudaMemcpy2DAsync(mcat_, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), n, cudaMemcpyDeviceToDevice, stream_);
        kernels::rms_norm_rows(mh_, (const float*) hn->ptr, me_, n, E, g.rms_eps, stream_);
        cudaMemcpy2DAsync(mcat_ + E, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), n, cudaMemcpyDeviceToDevice, stream_);
        if (!wide_proj(eh, mcat_, sx2_ + (size_t) off * E, n, E, 2 * E, err)) return false;
    }
    if (Tm > 0 && (!span_mixer(L0, '*', mtp_attn_, sx2_, Tm, cell0, err) || !span_moe(L1, sx2_, Tm, err))) return false;
    mtp_next_ = pos + T - 1;
    return true;
}

bool NemotronSession::layers(int T, int64_t pos, int logit_rows, std::string& err) {
    const Geometry& g = g_;
    Scratch* s = cur_;
    const int E = g.n_embd;
    for (int l = 0; l < g.n_layers; ++l) {
        const DevTensor* nw = need(l, "attn_norm.weight", err);
        if (!nw) return false;
        kernels::rms_norm_rows(s->x, (const float*) nw->ptr, s->normed, T, E, g.rms_eps, stream_);
        bool ok = true;
        switch (g.kind(l)) {
            case 'M': ok = mamba(l, mamba_index_[(size_t) l], s->normed, s->mix, T, err); break;
            case '*': ok = attention(l, attn_index_[(size_t) l], s->normed, s->mix, T, pos, err); break;
            case 'E': ok = moe(l, s->normed, s->mix, T, err); break;
            default: ok = mlp(l, s->normed, s->mix, T, err); break;
        }
        if (!ok) {
            finish_pending();
            return false;
        }
        kernels::add_scaled(s->x, s->mix, nullptr, (int64_t) T * E, stream_);
    }
    const DevTensor* on = need(-1, "output_norm.weight", err);
    const DevTensor* head = need(-1, "output.weight", err);
    if (!on || !head) {
        finish_pending();
        return false;
    }
    const int rows = std::max(1, std::min(logit_rows, T));
    const float* last = s->x + (size_t) (T - rows) * E;
    kernels::rms_norm_rows(last, (const float*) on->ptr, s->normed, rows, E, g.rms_eps, stream_);
    wide_ = false;   // the head reads a window's rows at most
    const bool head_ok = proj(head, s->normed, rows_, rows, g.n_vocab, E, err);
    finish_pending();
    if (!head_ok) return false;
    logit_rows_ = rows;
    ran_ = true;
    return ck(cudaGetLastError(), "the forward pass", err);
}

model::Result NemotronSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "nemotronh: an empty decode window"};
    if (r.sampling && r.sampling->penalty_last_n > 0)
        return {model::Status::NotImplemented, "nemotronh: repetition penalties need the window's token history, which this session does not keep"};
    const int rows = r.row_tokens ? r.n_tokens : 1;
    if (r.n_tokens > kMaxWindow)
        return {model::Status::Refused, "nemotronh: a window of " + std::to_string(r.n_tokens) + " rows; at most " + std::to_string(kMaxWindow)};
    if (r.pos == 0) {
        reset_states();
        mtp_next_ = 0;
        last_pos0_ = -1;
    }
    if (mtp_ && snap_valid_ && r.pos == last_pos0_ + 1) {
        // the last window's draft was dropped: the states go back to where its first row left them
        const Geometry& g = g_;
        const int nm = g.count('M');
        cudaMemcpyAsync(ssm_state_, ssm_snap_, (size_t) nm * g.ssm_heads * g.ssm_head_dim() * g.ssm_state * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_);
        cudaMemcpyAsync(conv_hist_, conv_snap_, (size_t) nm * std::max(g.ssm_conv - 1, 0) * g.conv_dim() * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream_);
    }
    snap_valid_ = false;
    std::string err;
    snap_rows_ = mtp_ && r.n_tokens >= 2;
    const bool ran = run(r.tokens, r.n_tokens, r.pos, rows, err);
    snap_rows_ = false;
    if (!ran) return {model::Status::Error, err};
    if (mtp_) {
        keep_hidden(cur_->x, 0, r.n_tokens, r.pos);
        last_pos0_ = r.pos;
        last_T_ = r.n_tokens;
        last_tokens_.assign(r.tokens, r.tokens + r.n_tokens);
        snap_valid_ = r.n_tokens >= 2;
    }
    std::vector<int32_t> picks((size_t) rows, -1);
    const bool sampled = r.sampling && !r.sampling->greedy;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!sampled) sampling_.greedy = true;
    if (sampled) {
        kernels::SamplerParams sp = *r.sampling;
        sp.counter = draws_++;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        kernels::sample_tokens(rows_, rows, n_vocab_, nullptr, 0, sp, pick_, stream_);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(picks.data(), pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the sampled pick failed"};
        if (r.logits &&
            cudaMemcpy(r.logits, rows_ + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the logits copy failed"};
    } else {
        std::vector<float> host((size_t) rows * n_vocab_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(host.data(), rows_, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the logits copy failed"};
        if (r.logits) std::memcpy(r.logits, host.data() + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float));
        for (int i = 0; i < rows; ++i) {
            const float* lg = host.data() + (size_t) i * n_vocab_;
            int best = 0;
            float best_v = lg[0] + (bias_on_ ? host_bias_[0] : 0.0f);
            for (int v = 1; v < n_vocab_; ++v) {
                const float b = lg[v] + (bias_on_ ? host_bias_[(size_t) v] : 0.0f);
                if (b > best_v) {
                    best_v = b;
                    best = v;
                }
            }
            picks[(size_t) i] = best;
        }
    }
    if (r.row_tokens)
        for (int i = 0; i < rows; ++i) r.row_tokens[i] = picks[(size_t) i];
    if (r.next_token) *r.next_token = picks[(size_t) rows - 1];
    return {};
}

model::Result NemotronSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "nemotronh: an empty prompt chunk"};
    if (r.pos == 0) {
        reset_states();
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
        mtp_next_ = 0;
        last_pos0_ = -1;
    }
    snap_valid_ = false;
    std::string err;
    for (int done = 0; done < r.n_tokens;) {
        const int left = r.n_tokens - done;
        // spans through the prompt path while kPromptMin tokens or more are left, the rest in windows
        const bool span = ws_ && left >= kPromptMin;
        const int piece = span ? std::min(kPromptSpan, left) : std::min(kMaxWindow, left);
        const bool ok = span ? run_span(r.tokens + done, piece, r.pos + done, err) : run(r.tokens + done, piece, r.pos + done, 1, err);
        if (!ok) return {model::Status::Error, err};
        if (mtp_ && !span && !mtp_prompt(r.tokens + done, piece, r.pos + done, err)) return {model::Status::Error, err};
        done += piece;
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

const void* NemotronSession::mmq_weight(const DevTensor& w, int K, std::string& err) {
    const size_t past = prefill::mmq::read_past_bytes(w.type, K);
    if (!past) return w.ptr;
    // the products read the last row of a matrix whose rows are not whole 256-value tiles on to the next tile: such a
    // weight gets a copy of its own with a zeroed tail
    for (size_t i = 0; i < mmq_src_.size(); ++i)
        if (mmq_src_[i] == w.ptr) return mmq_pad_[i];
    void* pad = nullptr;
    if (!ck(cudaMalloc(&pad, w.bytes + past), w.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(pad, w.ptr, w.bytes, cudaMemcpyDeviceToDevice), w.name.c_str(), err) ||
        !ck(cudaMemset((uint8_t*) pad + w.bytes, 0, past), w.name.c_str(), err)) {
        cudaFree(pad);
        return nullptr;
    }
    mmq_src_.push_back(w.ptr);
    mmq_pad_.push_back(pad);
    return pad;
}

bool NemotronSession::wide_proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err) {
    namespace mmq = prefill::mmq;
    const void* wdev = mmq_weight(*w, K, err);
    if (!wdev) return false;
    const int64_t tile = ((int64_t) w->type << 32) | (uint32_t) N;   // a type's tiles are readied once per row count
    if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) {
        mmq::load(w->type, N);
        mmq_tiles_.push_back(tile);
    }
    mmq::quantize(x, nullptr, wxq_, w->type, K, K, T, stream_);
    if (wbounds_host_[1] != T) {
        wbounds_host_[0] = 0;
        wbounds_host_[1] = T;
        if (!ck(cudaMemcpyAsync(wbounds_, wbounds_host_, sizeof wbounds_host_, cudaMemcpyHostToDevice, stream_), "the chunk's bounds", err) ||
            !ck(cudaStreamSynchronize(stream_), "the chunk's bounds", err))
            return false;
    }
    mmq::Product q;
    q.w = wdev;
    q.type = w->type;
    q.w_rows = N;
    q.w_cols = K;
    q.expert_bytes = mmq::matrix_bytes(w->type, N, K);
    q.n = 1;
    q.xq = wxq_;
    q.bounds = wbounds_;
    q.ids = wids_;
    q.total_rows = T;
    q.max_rows = T;
    q.dst = y;
    q.ld_dst = N;
    mmq_->run(q, stream_);
    return true;
}

model::Result NemotronSession::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the logits copy failed"};
    return {};
}

model::Result NemotronSession::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_bias_), bytes) != cudaSuccess)
        return {model::Status::Error, "nemotronh: out of device memory for a logit bias"};
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the logit bias upload failed"};
    host_bias_.assign(bias, bias + n_vocab_);
    return {};
}

model::Result NemotronSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "nemotronh: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "nemotronh: row " + std::to_string(row) + " is outside the last window"};
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_ && cudaMalloc(reinterpret_cast<void**>(&d_mask_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotronh: out of device memory for a grammar mask"};
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the grammar mask upload failed"};
    }
    if (bias) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if (!d_resample_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_resample_bias_), bytes) != cudaSuccess)
            return {model::Status::Error, "nemotronh: out of device memory for a resample bias"};
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "nemotronh: the resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    kernels::sample_tokens(rows_ + (size_t) row * n_vocab_, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the masked draw failed"};
    token = got;
    return {};
}

model::Result NemotronSession::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "nemotronh: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "nemotronh: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    return {};
}

void NemotronSession::keep_hidden(const float* X, int T0, int T, int64_t pos) {
    const Geometry& g = g_;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int E = g.n_embd;
    for (int i = std::max(T0, T - kRing); i < T; ++i)
        kernels::rms_norm_rows(X + (size_t) i * E, (const float*) on->ptr, hring_ + (size_t) ((pos + i) % kRing) * E, 1, E,
                               g.rms_eps, stream_);
}

bool NemotronSession::mtp_rows(const float* hid, const int32_t* next, int Tm, int64_t cell0, bool logits, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, L0 = g.n_layers, L1 = g.n_layers + 1;
    const DevTensor *eh = need(L0, "nextn.eh_proj.weight", err), *en = need(L0, "nextn.enorm.weight", err),
                    *hn = need(L0, "nextn.hnorm.weight", err), *n0 = need(L0, "attn_norm.weight", err), *n1 = need(L1, "attn_norm.weight", err),
                    *sh = need(L1, "nextn.shared_head_norm.weight", err), *head = need(-1, "output.weight", err);
    if (!err.empty()) return false;
    Scratch* s = cur_;
    // eh_proj over [enorm(embedding of the next token) | hnorm(the hidden state)]
    if (!embed(next, Tm, mx_, err)) return false;
    kernels::rms_norm_rows(mx_, (const float*) en->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    kernels::rms_norm_rows(hid, (const float*) hn->ptr, me_, Tm, E, g.rms_eps, stream_);
    cudaMemcpy2DAsync(mcat_ + E, 2 * E * sizeof(float), me_, E * sizeof(float), E * sizeof(float), Tm, cudaMemcpyDeviceToDevice, stream_);
    if (!proj(eh, mcat_, mx_, Tm, E, 2 * E, err)) return false;
    // the attention block over the MTP cache, then the MoE block
    kernels::rms_norm_rows(mx_, (const float*) n0->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    if (!attention(L0, mtp_attn_, s->normed, s->mix, Tm, cell0, err)) return false;
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    kernels::rms_norm_rows(mx_, (const float*) n1->ptr, s->normed, Tm, E, g.rms_eps, stream_);
    if (!moe(L1, s->normed, s->mix, Tm, err)) {
        finish_pending();
        return false;
    }
    kernels::add_scaled(mx_, s->mix, nullptr, (int64_t) Tm * E, stream_);
    bool ok = true;
    if (logits) {
        kernels::rms_norm_rows(mx_ + (size_t) (Tm - 1) * E, (const float*) sh->ptr, s->normed, 1, E, g.rms_eps, stream_);
        const bool wide = wide_;
        wide_ = false;
        ok = proj(head, s->normed, mlogits_, 1, g.n_vocab, E, err);
        wide_ = wide;
    }
    finish_pending();
    return ok && ck(cudaGetLastError(), "the MTP block", err);
}

bool NemotronSession::mtp_prompt(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    // cell t reads the hidden state at t and the token at t + 1: this read covers cells pos - 1 .. pos + T - 2
    const Geometry& g = g_;
    const int E = g.n_embd;
    const DevTensor* on = model_.tensor("output_norm.weight");
    const int first = pos > 0 ? 0 : 1;   // no cell before position 0
    const int Tm = T - first;
    if (pos > 0)
        cudaMemcpyAsync(mh_, hring_ + (size_t) ((pos - 1) % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    if (T > 1) kernels::rms_norm_rows(cur_->x, (const float*) on->ptr, mh_ + (size_t) (pos > 0 ? 1 : 0) * E, T - 1, E, g.rms_eps, stream_);
    keep_hidden(cur_->x, 0, T, pos);
    if (Tm > 0 && !mtp_rows(mh_, tokens + first, Tm, pos - 1 + first, false, err)) return false;
    mtp_next_ = pos + T - 1;
    return true;
}

model::Result NemotronSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_ready_ = false;
    if (!mtp_ || n < 1 || pos < 1) return {};
    const Geometry& g = g_;
    const int E = g.n_embd;
    // the cells since the last one written: their hidden rows are in the ring, their next tokens the last window's
    int64_t first = std::max<int64_t>(mtp_next_, pos - kRing + 1);
    for (int64_t t = first; t < pos - 1; ++t)
        if (t + 1 < last_pos0_ || t + 1 >= last_pos0_ + last_T_) first = t + 1;   // a token this session never saw: skip ahead
    const int Tm = (int) (pos - first);
    std::vector<int32_t> next((size_t) Tm);
    for (int i = 0; i < Tm; ++i) {
        const int64_t t = first + i;
        next[(size_t) i] = t + 1 == pos ? anchor : last_tokens_[(size_t) (t + 1 - last_pos0_)];
        cudaMemcpyAsync(mh_ + (size_t) i * E, hring_ + (size_t) (t % kRing) * E, E * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    }
    std::string err;
    cur_ = s_.get();
    wide_ = false;
    if (!mtp_rows(mh_, next.data(), Tm, first, true, err)) return {model::Status::Error, err};
    mtp_next_ = pos;
    if (cudaMemcpyAsync(h_mlogits_.data(), mlogits_, h_mlogits_.size() * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "nemotronh: the draft's logits copy failed"};
    int best = 0;
    for (int v = 1; v < n_vocab_; ++v)
        if (h_mlogits_[(size_t) v] > h_mlogits_[(size_t) best]) best = v;
    double sum = 0.0;
    for (float v : h_mlogits_) sum += std::exp((double) v - h_mlogits_[(size_t) best]);
    draft_id_ = best;
    draft_conf_ = (float) (1.0 / sum);
    draft_ready_ = true;
    return {};
}

model::Result NemotronSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!draft_ready_) return {};
    n = std::min(max_n, 1);   // one MTP block, one draft
    if (n > 0) {
        ids[0] = draft_id_;
        if (conf) conf[0] = draft_conf_;
    }
    draft_ready_ = false;
    return {};
}

void NemotronSession::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

std::unique_ptr<model::ModelSession> make_session(NemotronModel& model, std::string& err) {
    auto s = std::make_unique<NemotronSession>(model, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::nemotronh
