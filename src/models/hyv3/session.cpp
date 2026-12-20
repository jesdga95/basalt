// src/models/hyv3/session.cpp - one hyv3 conversation and its forward pass.
//
// A layer is x += attention(rms_norm(x)), then x += mlp(rms_norm(x)): attention is q, k and v projections, a per-head RMS norm
// of q and k, rotary positions on both, the fp16 KV cache and o_proj. The mlp of the first layer is dense, one gated
// SwiGLU; every other layer is the router on the normed row, its routed experts through the expert tier and the shared expert
// beside them. The head is the final norm and output.weight on the rows the caller asks logits for.
#include "models/hyv3/session.hpp"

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
#include "models/hyv3/kernels/ops.hpp"
#include "models/hyv3/model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::hyv3 {

namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kQ6_K = 14, kIQ4_NL = 20, kIQ4_XS = 23, kBF16 = 30;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("hyv3: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

int max_input(const Geometry& g) { return std::max({g.n_embd, g.n_head * g.head_dim, g.n_ff, g.n_ff_shexp, 32}); }
int ff_width(const Geometry& g) { return std::max(g.n_ff, g.n_ff_shexp * std::max(g.n_shared, 1)); }

}  // namespace

uint64_t state_bytes(const Geometry& g, uint64_t context) {
    return (uint64_t) g.n_layers * 2ull * context * (uint64_t) g.n_head_kv * g.head_dim * sizeof(uint16_t);
}

/// The window's device buffers, each [T][width].
struct Hyv3Session::Scratch {
    float* x = nullptr;         // the residual stream [T][E]
    float* normed = nullptr;    // [T][E]
    float* mix = nullptr;       // a mixer's output [T][E]
    float* aux = nullptr;       // a second [T][E]: the shared expert's output
    float* q = nullptr;         // [T][n_head * hd]
    float* q2 = nullptr;        // the queries normed and rotated
    float* k = nullptr;         // [T][n_kv * hd]
    float* v = nullptr;
    float* ao = nullptr;        // [T][n_head * hd]
    float* gate = nullptr;      // [T][ff]
    float* up = nullptr;
    float* act = nullptr;
    float* rlogits = nullptr;   // [T][n_expert]
    float* rweights = nullptr;  // [T][n_used]
    int32_t* rids = nullptr;    // [T][n_used]
    std::vector<void*> blocks;
};

uint64_t window_scratch_bytes(const Geometry& g, int T) {
    const uint64_t t = (uint64_t) T;
    const uint64_t floats = t * (4ull * g.n_embd + 3ull * g.n_head * g.head_dim + 2ull * g.n_head_kv * g.head_dim +
                                 3ull * ff_width(g) + g.n_expert + g.n_used) +
                            (uint64_t) kMaxSumRows * g.n_embd;
    const uint64_t q8 = t * (uint64_t) max_input(g) / 32 * 36 + t * (uint64_t) g.n_embd / 32 * 36;
    const uint64_t logits = (uint64_t) kMaxWindow * g.n_vocab * sizeof(float);
    return floats * sizeof(float) + q8 + kernels::native_expert_scratch_bytes(kMaxSumRows, std::max(g.n_ff_exp, 32)) + logits;
}

Hyv3Session::Hyv3Session(Hyv3Model& model, std::string& err) : model_(model), g_(model.geo()) {
    const Geometry& g = g_;
    n_vocab_ = g.n_vocab;
    context_ = (uint64_t) model.context();
    if (cudaStreamCreate(&stream_) != cudaSuccess) {
        err = "hyv3: cannot create a CUDA stream";
        return;
    }
    const size_t kv = (size_t) g.n_layers * context_ * g.n_head_kv * g.head_dim;
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&kv_k_), kv * sizeof(uint16_t)), "the KV cache", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&kv_v_), kv * sizeof(uint16_t)), "the KV cache", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&d_pos_), kMaxWindow * 3 * sizeof(int32_t)), "the positions", err))
        return;
    rope_.rot = g.head_dim;
    rope_.theta = g.rope_theta;
    s_ = std::make_unique<Scratch>();
    const int T = kMaxWindow, W = g.n_embd;
    if (!alloc_scratch(*s_, T, err)) return;
    for (float** q : {&ex_rows_, &rows_}) {
        const size_t n = q == &ex_rows_ ? (size_t) kMaxSumRows * W : (size_t) kMaxWindow * n_vocab_;
        if (!ck(cudaMalloc(reinterpret_cast<void**>(q), n * sizeof(float)), "the window scratch", err)) return;
    }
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
    std::memset(h_join_, 0, 64);
    basalt::log::info("basalt hyv3 session", "context=%llu caches=%.1f MiB window scratch=%.1f MiB", (unsigned long long) context_,
                      state_bytes(g, context_) / 1048576.0, window_scratch_bytes(g, kMaxWindow) / 1048576.0);
}

bool Hyv3Session::alloc_scratch(Scratch& sc, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    auto f = [&]<typename P>(P*& q, size_t n) {
        if (!err.empty()) return;
        void* v = nullptr;
        if (cudaMalloc(&v, std::max<size_t>(n, 1) * sizeof(P)) != cudaSuccess) {
            cudaGetLastError();
            err = "hyv3: out of device memory for a pass's scratch";
            return;
        }
        sc.blocks.push_back(v);
        q = static_cast<P*>(v);
    };
    f(sc.x, (size_t) T * E);
    f(sc.normed, (size_t) T * E);
    f(sc.mix, (size_t) T * E);
    f(sc.aux, (size_t) T * E);
    f(sc.q, (size_t) T * g.n_head * g.head_dim);
    f(sc.q2, (size_t) T * g.n_head * g.head_dim);
    f(sc.k, (size_t) T * g.n_head_kv * g.head_dim);
    f(sc.v, (size_t) T * g.n_head_kv * g.head_dim);
    f(sc.ao, (size_t) T * g.n_head * g.head_dim);
    f(sc.gate, (size_t) T * ff_width(g));
    f(sc.up, (size_t) T * ff_width(g));
    f(sc.act, (size_t) T * ff_width(g));
    f(sc.rlogits, (size_t) T * std::max(g.n_expert, 1));
    f(sc.rweights, (size_t) T * std::max(g.n_used, 1));
    f(sc.rids, (size_t) T * std::max(g.n_used, 1));
    return err.empty();
}

Hyv3Session::~Hyv3Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    if (s_)
        for (void* p : s_->blocks) cudaFree(p);
    for (void* p : {(void*) kv_k_, (void*) kv_v_, (void*) d_pos_, (void*) ex_rows_, (void*) rows_, dq8_, x_q8_, ex_scr_, plan_dev_[0],
                    plan_dev_[1], (void*) pick_, (void*) d_bias_, (void*) d_resample_bias_, (void*) d_mask_, (void*) lp_,
                    (void*) lp_pick_})
        if (p) cudaFree(p);
    if (h_ids_) cudaFreeHost(h_ids_);
    if (h_x_) cudaFreeHost(h_x_);
    if (pend_) finish_pending();
    if (h_join_) cudaFreeHost(h_join_);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (stream_) cudaStreamDestroy(stream_);
}

void Hyv3Session::finish_pending() {
    if (!pend_ || !pend_->on) return;
    core::ExpertTier* tier = model_.tier();
    tier->finish_cpu();
    pend_->jw.raise();
    tier->promote(pend_->layer, pend_->lk);
    pend_->on = false;
}

const DevTensor* Hyv3Session::need(int layer, const char* suffix, std::string& err) const {
    const DevTensor* t = layer < 0 ? model_.tensor(suffix) : model_.tensor(layer, suffix);
    if (!t || !t->ptr) err = "hyv3: the pack has no " + (layer < 0 ? std::string() : "blk." + std::to_string(layer) + ".") + suffix;
    return t;
}

bool Hyv3Session::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err, bool q8_ready) {
    if (!w) return false;
    uint64_t rows = 1;
    for (size_t a = 1; a < w->shape.size(); ++a) rows *= w->shape[a];
    if (w->shape.empty() || w->shape[0] != (uint64_t) K || rows != (uint64_t) N) {
        err = "hyv3: '" + w->name + "' is not the " + std::to_string(K) + " x " + std::to_string(N) + " the geometry wants";
        return false;
    }
    if (!kernels::native_mmvq_supported(w->type)) {
        err = "hyv3: '" + w->name + "' is " + ggml_type_name((uint32_t) w->type) + ", which the decode product does not take";
        return false;
    }
    if (!q8_ready) kernels::native_quantize_q8_1(x, dq8_, K, T, stream_);
    kernels::native_mmvq(w->type, w->ptr, dq8_, y, K, N, T, stream_);
    return true;
}

bool Hyv3Session::embed(const int32_t* tokens, int T, float* out, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || te->shape.empty() || (int) te->shape[0] != E) {
        err = "hyv3: token_embd.weight is not the geometry's width";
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
        err = "hyv3: token_embd.weight is " + std::string(ggml_type_name((uint32_t) te->type)) + ", which the pass does not read";
        return false;
    }
    std::vector<float> host((size_t) T * E);
    std::vector<uint8_t> buf(row);
    for (int t = 0; t < T; ++t) {
        const int32_t v = tokens[t];
        if (v < 0 || v >= g.n_vocab) {
            err = "hyv3: token id " + std::to_string(v) + " is outside the vocabulary";
            return false;
        }
        if (!platform::pread_all(model_.read_fd(), buf.data(), row, te->offset + (uint64_t) v * row)) {
            err = "hyv3: cannot read the embedding of token " + std::to_string(v);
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

bool Hyv3Session::attention(int layer, const float* normed, float* out, int T, int64_t pos, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, HD = g.head_dim, NH = g.n_head, NKV = g.n_head_kv;
    const DevTensor *wq = need(layer, "attn_q.weight", err), *wk = need(layer, "attn_k.weight", err),
                    *wv = need(layer, "attn_v.weight", err), *wo = need(layer, "attn_output.weight", err),
                    *qn = need(layer, "attn_q_norm.weight", err), *kn = need(layer, "attn_k_norm.weight", err);
    if (!err.empty()) return false;
    Scratch* s = s_.get();
    kernels::native_quantize_q8_1(normed, dq8_, E, T, stream_);   // the three projections read the same row
    if (!proj(wq, normed, s->q, T, NH * HD, E, err, true) || !proj(wk, normed, s->k, T, NKV * HD, E, err, true) ||
        !proj(wv, normed, s->v, T, NKV * HD, E, err, true))
        return false;
    const size_t layer_cells = context_ * (size_t) NKV * HD;
    uint16_t* kc = kv_k_ + (size_t) layer * layer_cells;
    uint16_t* vc = kv_v_ + (size_t) layer * layer_cells;
    // q and k normed per head and rotated at their positions, k and v into the cache at cells pos .. pos + T - 1
    kernels::attn_qk_prepare(s->q, s->k, s->v, (const float*) qn->ptr, (const float*) kn->ptr, g.rms_eps, rope_, d_pos_, T, NH, NKV,
                             s->q2, kc, vc, pos, stream_, HD, /*gated=*/false);
    attn128(s->q2, kc, vc, s->ao, pos, T, NH, NKV, stream_);
    return proj(wo, s->ao, out, T, E, NH * HD, err);
}

bool Hyv3Session::swiglu_mlp(const DevTensor* gate, const DevTensor* up, const DevTensor* down, int ff, const float* normed, float* out,
                             int T, std::string& err) {
    const int E = g_.n_embd;
    Scratch* s = s_.get();
    kernels::native_quantize_q8_1(normed, dq8_, E, T, stream_);   // gate and up read the same row
    if (!proj(gate, normed, s->gate, T, ff, E, err, true) || !proj(up, normed, s->up, T, ff, E, err, true)) return false;
    kernels::swiglu_scaled(s->gate, s->up, nullptr, nullptr, s->act, T, ff, ff, stream_);
    return proj(down, s->act, out, T, E, ff, err);
}

bool Hyv3Session::moe(int layer, const float* normed, float* out, int T, std::string& err) {
    const Geometry& g = g_;
    const int E = g.n_embd, W = g.n_embd, K = g.n_used;
    core::ExpertTier* tier = model_.tier();
    if (!tier || !model_.has_experts(layer)) {
        err = "hyv3: layer " + std::to_string(layer) + " routes to experts and the model opened no expert tier for them";
        return false;
    }
    const kernels::NativeExpertLayout& L = model_.expert_layout(layer);
    const DevTensor *gate = need(layer, "ffn_gate_inp.weight", err), *bias = need(layer, "exp_probs_b.bias", err);
    const DevTensor *sh_gate = g.n_shared > 0 ? need(layer, "ffn_gate_shexp.weight", err) : nullptr;
    const DevTensor *sh_up = g.n_shared > 0 ? need(layer, "ffn_up_shexp.weight", err) : nullptr;
    const DevTensor *sh_down = g.n_shared > 0 ? need(layer, "ffn_down_shexp.weight", err) : nullptr;
    if (!err.empty()) return false;
    if (gate->type != kF32 || bias->type != kF32) {
        err = "hyv3: layer " + std::to_string(layer) + "'s router is not F32";
        return false;
    }
    Scratch* s = s_.get();
    kernels::RouterArgs ra;
    ra.n_expert = g.n_expert;
    ra.n_embd = E;
    ra.k = K;
    ra.weight_scale = g.expert_scale;
    ra.gate = kernels::RouterGate::Sigmoid;
    kernels::router(normed, (const float*) gate->ptr, (const float*) bias->ptr, T, ra, s->rlogits, s->rids, s->rweights, stream_);
    // the experts read the normed row itself
    const float* lat = normed;
    if (!ck(cudaMemcpyAsync(h_ids_, s->rids, (size_t) T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_), "expert ids", err) ||
        !ck(cudaMemcpyAsync(h_x_, lat, (size_t) T * W * sizeof(float), cudaMemcpyDeviceToHost, stream_), "expert activation", err) ||
        !ck(cudaEventRecord(ids_ready_, stream_), "expert ids", err))
        return false;
    // the shared expert on the normed row, on the card while the host and the CPU work on the routed experts
    if (sh_gate && sh_up && sh_down && !swiglu_mlp(sh_gate, sh_up, sh_down, g.n_ff_shexp * g.n_shared, normed, s->aux, T, err)) return false;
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
        weighted_sum_block(rp, s->rweights + (size_t) t0 * K, nt, K, W, out + (size_t) t0 * W, stream_);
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
    // the routed experts' sum is in `out`; the shared expert joins it
    if (sh_gate) kernels::add_scaled(out, s->aux, nullptr, (int64_t) T * E, stream_);
    return true;
}

bool Hyv3Session::run(const int32_t* tokens, int T, int64_t pos, int logit_rows, std::string& err) {
    if (T <= 0 || T > kMaxWindow) {
        err = "hyv3: a window of " + std::to_string(T) + " tokens; the pass runs 1 to " + std::to_string(kMaxWindow);
        return false;
    }
    if (pos < 0 || (uint64_t) pos + (uint64_t) T > context_) {
        err = "hyv3: the window reaches position " + std::to_string(pos + T) + ", past the " + std::to_string(context_) + "-token cache";
        return false;
    }
    if (core::ExpertTier* tier = model_.tier()) tier->begin_token(T);
    int32_t p3[kMaxWindow * 3];
    for (int t = 0; t < T; ++t) p3[t * 3] = p3[t * 3 + 1] = p3[t * 3 + 2] = (int32_t) (pos + t);
    if (!ck(cudaMemcpyAsync(d_pos_, p3, (size_t) T * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_), "the positions", err)) return false;
    if (!embed(tokens, T, s_->x, err)) return false;
    return layers(T, pos, logit_rows, err);
}

bool Hyv3Session::layers(int T, int64_t pos, int logit_rows, std::string& err) {
    const Geometry& g = g_;
    Scratch* s = s_.get();
    const int E = g.n_embd;
    for (int l = 0; l < g.n_layers; ++l) {
        const DevTensor *an = need(l, "attn_norm.weight", err), *fn = need(l, "ffn_norm.weight", err);
        if (!an || !fn) return false;
        kernels::rms_norm_rows(s->x, (const float*) an->ptr, s->normed, T, E, g.rms_eps, stream_);
        if (!attention(l, s->normed, s->mix, T, pos, err)) {
            finish_pending();
            return false;
        }
        kernels::add_scaled(s->x, s->mix, nullptr, (int64_t) T * E, stream_);
        kernels::rms_norm_rows(s->x, (const float*) fn->ptr, s->normed, T, E, g.rms_eps, stream_);
        bool ok = true;
        if (g.kind(l) == 'E') {
            ok = moe(l, s->normed, s->mix, T, err);
        } else {
            const DevTensor *gt = need(l, "ffn_gate.weight", err), *up = need(l, "ffn_up.weight", err), *dn = need(l, "ffn_down.weight", err);
            ok = gt && up && dn && swiglu_mlp(gt, up, dn, g.n_ff, s->normed, s->mix, T, err);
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
    const bool head_ok = proj(head, s->normed, rows_, rows, g.n_vocab, E, err);
    finish_pending();
    if (!head_ok) return false;
    logit_rows_ = rows;
    ran_ = true;
    return ck(cudaGetLastError(), "the forward pass", err);
}

model::Result Hyv3Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "hyv3: an empty decode window"};
    if (r.sampling && r.sampling->penalty_last_n > 0)
        return {model::Status::NotImplemented, "hyv3: repetition penalties need the window's token history, which this session does not keep"};
    const int rows = r.row_tokens ? r.n_tokens : 1;
    if (r.n_tokens > kMaxWindow)
        return {model::Status::Refused, "hyv3: a window of " + std::to_string(r.n_tokens) + " rows; at most " + std::to_string(kMaxWindow)};
    std::string err;
    if (!run(r.tokens, r.n_tokens, r.pos, rows, err)) return {model::Status::Error, err};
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
            return {model::Status::Error, "hyv3: the sampled pick failed"};
        if (r.logits &&
            cudaMemcpy(r.logits, rows_ + (size_t) (rows - 1) * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "hyv3: the logits copy failed"};
    } else {
        std::vector<float> host((size_t) rows * n_vocab_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess ||
            cudaMemcpy(host.data(), rows_, host.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "hyv3: the logits copy failed"};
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

model::Result Hyv3Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "hyv3: an empty prompt chunk"};
    if (r.pos == 0)
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
    std::string err;
    for (int done = 0; done < r.n_tokens;) {
        const int piece = std::min(kMaxWindow, r.n_tokens - done);
        if (!run(r.tokens + done, piece, r.pos + done, 1, err)) return {model::Status::Error, err};
        done += piece;
        if (r.progress) r.progress(done);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

model::Result Hyv3Session::copy_logits(int row, float* out) {
    if (!ran_) return {model::Status::Error, "hyv3: no window has run, so there are no logits to read"};
    if (row < 0 || row >= logit_rows_)
        return {model::Status::Error, "hyv3: row " + std::to_string(row) + " is outside the last window's " + std::to_string(logit_rows_) + " rows"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(out, rows_ + (size_t) row * n_vocab_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "hyv3: the logits copy failed"};
    return {};
}

model::Result Hyv3Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {};
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_bias_), bytes) != cudaSuccess)
        return {model::Status::Error, "hyv3: out of device memory for a logit bias"};
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "hyv3: the logit bias upload failed"};
    host_bias_.assign(bias, bias + n_vocab_);
    return {};
}

model::Result Hyv3Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!ran_) return {model::Status::Error, "hyv3: no window has run, so there is nothing to draw again"};
    if (row < 0 || row >= logit_rows_) return {model::Status::Error, "hyv3: row " + std::to_string(row) + " is outside the last window"};
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_ && cudaMalloc(reinterpret_cast<void**>(&d_mask_), bytes) != cudaSuccess)
            return {model::Status::Error, "hyv3: out of device memory for a grammar mask"};
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "hyv3: the grammar mask upload failed"};
    }
    if (bias) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if (!d_resample_bias_ && cudaMalloc(reinterpret_cast<void**>(&d_resample_bias_), bytes) != cudaSuccess)
            return {model::Status::Error, "hyv3: out of device memory for a resample bias"};
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "hyv3: the resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    kernels::sample_tokens(rows_ + (size_t) row * n_vocab_, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
    int32_t got = -1;
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess ||
        cudaMemcpy(&got, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "hyv3: the masked draw failed"};
    token = got;
    return {};
}

model::Result Hyv3Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (!ran_ || row0 < 0 || n < 1 || row0 + n > logit_rows_)
        return {model::Status::Error, "hyv3: the session keeps the last window's logits only"};
    const size_t scratch = kernels::row_logprobs_scratch_floats(kMaxWindow, n_vocab_);
    if (!lp_ && (cudaMalloc(reinterpret_cast<void**>(&lp_), (scratch + (size_t) kMaxWindow * kernels::kLogprobStride) * sizeof(float)) != cudaSuccess ||
                 cudaMalloc(reinterpret_cast<void**>(&lp_pick_), kMaxWindow * sizeof(int32_t)) != cudaSuccess))
        return {model::Status::Error, "hyv3: out of device memory for the log probabilities"};
    float* d_out = lp_ + scratch;
    if (cudaMemcpyAsync(lp_pick_, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "hyv3: the log probabilities failed"};
    kernels::row_logprobs(rows_ + (size_t) row0 * n_vocab_, n, n_vocab_, lp_pick_, top, d_out, lp_, stream_);
    if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "hyv3: the log probabilities failed"};
    return {};
}

void Hyv3Session::end_prompt() {
    if (core::ExpertTier* t = model_.tier()) t->grow();
}

std::unique_ptr<model::ModelSession> make_session(Hyv3Model& model, std::string& err) {
    auto s = std::make_unique<Hyv3Session>(model, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::hyv3
