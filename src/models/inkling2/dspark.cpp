// src/models/inkling2/dspark.cpp - Inkling 2's DSpark drafter (see dspark.hpp). The block reuses the shared kernels (RMS
// norms, Q8_0 MMVQ over q8_1 rows, attn_qk_prepare for the rotary heads and the cache writes, gqa_window_attn with the
// block's shared window, the fused SwiGLU quantize, BF16 MMVF); the mixes, the block's inputs, the recurrence, the pick and
// the folds are in kernels/dspark.cu.
//
// The forward follows vLLM's Inkling 2 DSpark draft (vllm/models/inkling2/nvidia/dspark.py, Apache-2.0, Copyright
// contributors to the vLLM project).
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device_take.hpp"
#include "models/inkling2/dspark.hpp"
#include "models/inkling2/dspark_internal.hpp"
#include "models/inkling2/dflash2.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/inkling2/dspark_kernels.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kFp4Mats = 7;                // a layer's block products in NVFP4 planes: q, k, v, o, gate, up, down

uint64_t q8_bytes(uint64_t rows, uint64_t n_in) { return rows * (n_in / 32) * 34; }

}  // namespace

// The window gemm's split-K scratch for the block's products: q + k + v, o, gate + up, down
void ws_need(const DsparkGeometry& d, size_t& partial, size_t& tickets) {
    namespace wg = bk::wgemm;
    partial = tickets = 0;
    const auto need = [&](int64_t K, std::initializer_list<int64_t> rows, wg::Epilogue epi) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        partial = std::max(partial, p);
        tickets = std::max(tickets, t);
    };
    need(kE, {kQ, kKV, kKV}, wg::Epilogue::Store);
    need(kQ, {kE}, wg::Epilogue::Add);
    need(kE, {d.n_ff, d.n_ff}, wg::Epilogue::SwiGLU);
    need(d.n_ff, {kE}, wg::Epilogue::Add);
}


// ---- weights --------------------------------------------------------------------------------------------------------------

DsparkWeights::DsparkWeights() = default;

DsparkWeights::~DsparkWeights() {
    for (void* p : allocs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* DsparkWeights::mapped(size_t bytes, bool& ok) {
    void* h = nullptr;
    void* d = nullptr;
    if (!ok || cudaHostAlloc(&h, std::max<size_t>(bytes, 16), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    pinned_.push_back(h);
    if (cudaHostGetDevicePointer(&d, h, 0) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    return d;
}

void* DsparkWeights::dev(size_t bytes, bool& ok) {
    void* const p = core::device_take(allocs_, bytes, ok);
    if (p) bytes_ += bytes;
    return p;
}

model::Result dspark_plan(const Pack& pack, core::LoadPlan& reads, int file, int device, std::unique_ptr<DsparkWeights>& out) {
    out.reset();
    if (pack.dflash2.present) {
        std::unique_ptr<Dflash2Weights> df2;
        if (model::Result r = dflash2_plan(pack, reads, file, device, df2); !r.ok()) return r;
        auto w = std::make_unique<DsparkWeights>();
        w->n_vocab = pack.geo.n_vocab;
        w->logit_softcap = pack.dflash2.logit_softcap;
        w->target_eps = pack.geo.rms_eps;
        w->bytes_ = df2->bytes();
        w->df2 = std::move(df2);
        out = std::move(w);
        return {};
    }
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return {};
    const Geometry& g = pack.geo;
    auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: the drafter: " + e}; };
    // the layout the kernels are built for
    if (d.n_layers != kDsMixes - 1 || d.block != kDsBlock || d.n_head != kHeads || d.n_head_kv != kKvHeads ||
        d.head_dim != kHeadDim || d.markov_rank != kDsRank || d.n_ff <= 0 || d.n_ff % 256 || d.window <= 0 ||
        (int) d.swa.size() != d.n_layers || (int) d.targets.size() != kDsTargets || g.n_embd != kE)
        return fail("a DSpark layout this engine does not run (3 layers of 24 query and 8 key/value heads of 128, a block of 8, "
                    "a rank-256 Markov head, 4 target features)");
    for (int k = 0; k + 1 < kDsTargets; ++k)
        if (d.targets[(size_t) k] < 0 || d.targets[(size_t) k] >= (int) g.visits.size() ||
            (k > 0 && d.targets[(size_t) k] <= d.targets[(size_t) k - 1]))
            return fail("its target visits are not in order within the target's visits");
    if (d.targets.back() != (int) g.visits.size()) return fail("its last target is not the target's final normed state");

    auto w = std::make_unique<DsparkWeights>();
    w->geo = d;
    w->n_vocab = g.n_vocab;
    w->logit_softcap = g.logit_softcap;
    bool ok = true;
    std::string err;
    // a tensor of the pack to the card: its type and size checked, read as it is or rounded as it loads
    auto load = [&](const std::string& name, int type, uint64_t values, core::Conv conv, uint64_t dst_bytes, bool host = false) -> void* {
        if (!ok) return nullptr;
        const TensorRef* t = pack.find(name);
        const uint64_t want = values * (type == kTypeF32 ? 4 : 2);
        if (!t || t->type != type || t->bytes != want) {
            err = name + (t ? " has another type or size" : " is missing");
            ok = false;
            return nullptr;
        }
        void* p = host ? w->mapped(dst_bytes, ok) : w->dev(dst_bytes, ok);
        if (!ok) {
            err = std::string("out of ") + (host ? "pinned host" : "device") + " memory for " + name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t->offset;
        it.bytes = t->bytes;
        if (host) it.host = (uint8_t*) w->pinned_.back();
        else it.dev = p;
        it.device = device;
        it.conv = conv;
        reads.add(it);
        return p;
    };
    auto f32 = [&](const std::string& name, uint64_t n) { return (float*) load(name, kTypeF32, n, core::Conv::Copy, n * 4); };
    auto bf16 = [&](const std::string& name, uint64_t n) { return (uint16_t*) load(name, kTypeBF16, n, core::Conv::Copy, n * 2); };
    auto q8 = [&](const std::string& name, uint64_t rows, uint64_t n_in) {
        return load(name, kTypeBF16, rows * n_in, core::Conv::Bf16ToQ8_0, q8_bytes(rows, n_in));
    };
    w->layer.assign((size_t) d.n_layers, DsparkLayer{});
    for (int l = 0; l < d.n_layers; ++l) {
        DsparkLayer& L = w->layer[(size_t) l];
        const std::string b = "dspark.blk." + std::to_string(l) + ".";
        L.local = d.swa[(size_t) l];
        L.wq = q8(b + "attn_q.weight", kQ, kE);
        L.wk = q8(b + "attn_k.weight", kKV, kE);
        L.wv = q8(b + "attn_v.weight", kKV, kE);
        L.wo = q8(b + "attn_output.weight", kE, kQ);
        L.k_ctx_p = q8(b + "attn_k_ctx.weight", kKV, kE);
        L.v_ctx_p = q8(b + "attn_v_ctx.weight", kKV, kE);
        L.k_ctx_sc_t = (uint16_t*) w->dev(basalt::prefill::q8::scale_plane_bytes(kKV, kE), ok);
        L.v_ctx_sc_t = (uint16_t*) w->dev(basalt::prefill::q8::scale_plane_bytes(kKV, kE), ok);
        L.gate = q8(b + "ffn_gate.weight", (uint64_t) d.n_ff, kE);
        L.up = q8(b + "ffn_up.weight", (uint64_t) d.n_ff, kE);
        L.down = q8(b + "ffn_down.weight", kE, (uint64_t) d.n_ff);
        L.attn_norm = f32(b + "attn_norm.weight", kE);
        L.post_norm = f32(b + "post_attention_norm.weight", kE);
        L.dflare_norm = f32(b + "dflare_norm.weight", kE);
        L.q_norm = f32(b + "attn_q_norm.weight", kHeadDim);
        L.k_norm = f32(b + "attn_k_norm.weight", kHeadDim);
        L.k_ctx_norm = f32(b + "attn_k_ctx_norm.weight", kHeadDim);
        L.fp4_scale = (float*) w->dev(kFp4Mats * 4, ok);
    }
    w->alpha = f32("dspark.fuse_weight", kDsMixes * kDsTargets);   // the raw weights; finish() softmaxes them in place
    w->mask = f32("dspark.mask_embed", kE);
    w->norm = f32("dspark.norm.weight", kE);
    w->markov_norm = f32("dspark.markov.dflare_norm.weight", kE);
    {   // the Markov head's token rows in mapped host memory: a step reads the previous draft's row
        const uint64_t n = (uint64_t) g.n_vocab * kDsRank;
        w->w1 = (uint16_t*) load("dspark.markov.w1.weight", kTypeBF16, n, core::Conv::Copy, n * 2, true);
    }
    w->rnn_w = bf16("dspark.markov.rnn.weight", (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE));
    w->rnn_b = f32("dspark.markov.rnn.bias", kDsRnn);
    w->out_w = bf16("dspark.markov.out.weight", (uint64_t) kE * kDsRank);
    w->out_b = f32("dspark.markov.out.bias", kE);
    if (!ok) return fail(err);
    w->w_sp = (uint16_t*) w->dev((size_t) kDsRnn * 2 * kDsRank * 2, ok);
    w->w_h = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->w_f = (uint16_t*) w->dev((size_t) kDsRnn * kE * 2, ok);
    w->fold = nullptr;
    w->fold_b = nullptr;
    w->fold_bp = (float*) w->dev((size_t) dspark_screen_rows(g.n_vocab) * 4, ok);
    w->head_sc = w->dev(dspark_screen_bytes(kE, g.n_vocab), ok);
    w->fold_sc = w->dev(dspark_screen_bytes(kDsRank, g.n_vocab), ok);
    if (!ok) return fail("out of device memory");
    basalt::log::info("basalt inkling2", "drafter: DSpark, %d layers reading target visits %d, %d, %d, %.2f GiB on the GPU (NVFP4 block products, Q8_0 context projections, the screen's copies), "
                      "%.0f MB of token rows in host memory",
                      d.n_layers, d.targets[0], d.targets[1], d.targets[2], (double) w->bytes() / (double) (1ull << 30),
                      (double) g.n_vocab * kDsRank * 2 / 1e6);
    out = std::move(w);
    return {};
}

model::Result DsparkWeights::finish(const void* head_q8, const uint16_t* emb, const float* en, void* stream) {
    head = head_q8;
    embedding = emb;
    embed_norm = en;
    if (df2) {
        model::Result r = df2->finish(head_q8, emb, en, target_eps, stream);
        bytes_ = df2->bytes();
        return r;
    }
    if (finished_) return {};
    const cudaStream_t s = (cudaStream_t) stream;
    float raw[kDsMixes * kDsTargets], al[kDsMixes * kDsTargets];
    if (basalt::core::device_copy(raw, alpha, sizeof(raw), cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "inkling2: the drafter's fuse weights cannot be read"};
    for (int j = 0; j < kDsMixes; ++j) {   // softmax over the targets, in double
        double m = raw[j * kDsTargets], z = 0;
        for (int k = 1; k < kDsTargets; ++k) m = std::max(m, (double) raw[j * kDsTargets + k]);
        for (int k = 0; k < kDsTargets; ++k) z += std::exp((double) raw[j * kDsTargets + k] - m);
        for (int k = 0; k < kDsTargets; ++k) al[j * kDsTargets + k] = (float) (std::exp((double) raw[j * kDsTargets + k] - m) / z);
    }
    cudaMemcpyAsync(alpha, al, sizeof(al), cudaMemcpyHostToDevice, s);
    void *tmp_fold = nullptr, *tmp_ctx = nullptr;
    float* tmp_fold_b = nullptr;
    struct TmpCleanup {
        void** a;
        float** b;
        void** c;
        ~TmpCleanup() {
            if (*a) cudaFree(*a);
            if (*b) cudaFree(*b);
            if (*c) cudaFree(*c);
        }
    } cleanup{&tmp_fold, &tmp_fold_b, &tmp_ctx};
    try {
        const size_t fold_b_sz = q8_bytes((uint64_t) n_vocab, kDsRank);
        const size_t ctx_b_sz = q8_bytes(kKV, kE);
        if (cudaMalloc(&tmp_fold, fold_b_sz) != cudaSuccess ||
            cudaMalloc(&tmp_fold_b, (size_t) n_vocab * 4) != cudaSuccess ||
            cudaMalloc(&tmp_ctx, ctx_b_sz) != cudaSuccess)
            throw std::runtime_error("out of device memory building DSpark screen folds");
        dspark_split_rnn(rnn_w, w_sp, w_h, w_f, s);
        dspark_fold(head, n_vocab, out_w, out_b, tmp_fold, tmp_fold_b, s);
        dspark_screen_pack(head, kE, n_vocab, head_sc, s);
        dspark_screen_pack(tmp_fold, kDsRank, n_vocab, fold_sc, s);
        dspark_screen_order(tmp_fold_b, n_vocab, fold_bp, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error("the drafter's folds failed");
        cudaFree(tmp_fold); tmp_fold = nullptr;
        cudaFree(tmp_fold_b); tmp_fold_b = nullptr;
        // Compact each layer's block products from Q8_0 directly into tight NVFP4-plane allocations and free the
        // oversized Q8_0 buffers right away (~118 MiB reclaimed before elastic spill sizes its GPU expert pool).
        // Also repack k_ctx_p/v_ctx_p in-place to Q8 planes + transposed scale planes (dropping duplicate Q8_0 copies).
        const uint64_t ff = (uint64_t) geo.n_ff;
        uint64_t reclaimed = 0;
        for (DsparkLayer& L : layer) {
            bk::wgemm::q8_planes(L.k_ctx_p, kKV, kE, tmp_ctx, s);
            cudaMemcpyAsync(L.k_ctx_p, tmp_ctx, ctx_b_sz, cudaMemcpyDeviceToDevice, s);
            const uint16_t* ksc = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(L.k_ctx_p) + (size_t) kKV * kE);
            basalt::prefill::q8::transpose_scales(ksc, kKV, kE, L.k_ctx_sc_t, s);
            bk::wgemm::q8_planes(L.v_ctx_p, kKV, kE, tmp_ctx, s);
            cudaMemcpyAsync(L.v_ctx_p, tmp_ctx, ctx_b_sz, cudaMemcpyDeviceToDevice, s);
            const uint16_t* vsc = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(L.v_ctx_p) + (size_t) kKV * kE);
            basalt::prefill::q8::transpose_scales(vsc, kKV, kE, L.v_ctx_sc_t, s);
            const struct { void** w; uint64_t rows, K; } m[kFp4Mats] = {
                {&L.wq, kQ, kE}, {&L.wk, kKV, kE}, {&L.wv, kKV, kE}, {&L.wo, kE, kQ}, {&L.gate, ff, kE}, {&L.up, ff, kE}, {&L.down, kE, ff}};
            for (int i = 0; i < kFp4Mats; ++i) {
                void* old_w = *m[i].w;
                const size_t fp4_b = bk::nvfp4p::bytes((int64_t) m[i].rows, (int64_t) m[i].K);
                const size_t q8_b = q8_bytes(m[i].rows, m[i].K);
                bool ok = true;
                void* fp4 = dev(fp4_b, ok);
                if (!ok) throw std::runtime_error("out of device memory compacting NVFP4 block products");
                bk::nvfp4p::from_q8(old_w, (int64_t) m[i].rows, (int64_t) m[i].K, fp4, L.fp4_scale + i, s);
                if (cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error("rounding its products failed");
                *m[i].w = fp4;
                if (auto it = std::find(allocs_.begin(), allocs_.end(), old_w); it != allocs_.end()) allocs_.erase(it);
                cudaFree(old_w);
                bytes_ -= q8_b;
                reclaimed += q8_b > fp4_b ? (uint64_t) (q8_b - fp4_b) : 0;
            }
        }
        if (cudaStreamSynchronize(s) != cudaSuccess) throw std::runtime_error("the drafter's context planes failed");
        cudaFree(tmp_ctx); tmp_ctx = nullptr;
        if (reclaimed > 0)
            basalt::log::info("basalt inkling2", "drafter: compacted NVFP4 block products, reclaimed %.1f MiB VRAM (no persistent fold, single Q8-plane k_ctx/v_ctx)",
                              (double) reclaimed / (double) (1ull << 20));
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("inkling2: the drafter: ") + e.what()};
    }
    // Drop load-only rnn_w; keep out_w (1.1 MiB) and out_b (9 KiB) for associative exact rescore (saving 40+ MiB vs Q8_0 fold).
    auto free_once = [&](void* ptr, uint64_t sz) {
        if (!ptr) return;
        if (auto it = std::find(allocs_.begin(), allocs_.end(), ptr); it != allocs_.end()) allocs_.erase(it);
        cudaFree(ptr);
        bytes_ -= sz;
    };
    free_once(rnn_w, (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE) * 2);
    rnn_w = nullptr;
    finished_ = true;
    return {};
}

uint64_t DsparkWeights::fold_reclaim_bytes() const {
    if (df2) return df2->fold_reclaim_bytes();
    if (finished_) return 0;
    const uint64_t ff = (uint64_t) geo.n_ff;
    const struct {
        uint64_t rows, K;
    } m[kFp4Mats] = {{kQ, kE}, {kKV, kE}, {kKV, kE}, {kE, kQ}, {ff, kE}, {ff, kE}, {kE, ff}};
    uint64_t per_layer = 0;
    for (int i = 0; i < kFp4Mats; ++i) {
        const size_t q8_b = q8_bytes(m[i].rows, m[i].K), fp4_b = bk::nvfp4p::bytes((int64_t) m[i].rows, (int64_t) m[i].K);
        if (q8_b > fp4_b) per_layer += q8_b - fp4_b;
    }
    uint64_t total = per_layer * (uint64_t) layer.size();
    if (rnn_w) total += (uint64_t) kDsRnn * (2 * kDsRank + 2 * kE) * 2;
    return total;
}

DsHead DsparkWeights::head_args() const {
    DsHead h;
    h.head = head;
    h.fold = fold;
    h.fold_b = fold_b;
    h.fold_bp = fold_bp;
    h.head_sc = head_sc;
    h.head_planes = true;
    h.fold_sc = fold_sc;
    h.n_vocab = n_vocab;
    h.cap = logit_softcap;
    return h;
}

uint64_t dspark_tap_bytes(int tap_rows) { return 4ull * (uint64_t) std::max(tap_rows, kSlice) * kE * 4; }

uint64_t dspark_session_bytes(const Pack& pack) {
    if (pack.dflash2.present) return dflash2_session_bytes(pack);
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    const uint64_t E = kE;
    uint64_t n = (kFrRing * E + 3 * kDsRank + E + kDsBlock) * 4 + 4096;
    for (int l = 0; l < d.n_layers; ++l)
        if (d.swa[(size_t) l]) n += 2ull * (uint64_t) ring_cells(d) * kKV * 2;
    return n;
}

uint64_t dspark_pool_bytes(const Pack& pack, int64_t positions, uint64_t gran, bool int8) {
    if (pack.dflash2.present) return dflash2_pool_bytes(pack, positions, gran);
    const DsparkGeometry& d = pack.dspark;
    if (!d.present) return 0;
    // a full layer's arrays: fp16 K and V, or int8 K and V codes and their scales (DsparkHook::init)
    const uint64_t cells = (uint64_t) full_cells(positions);
    const auto whole = [&](uint64_t b) { return (b + gran - 1) / gran * gran; };
    const uint64_t layer = int8 ? 2 * (whole(cells * kKV) + whole(cells * kKvScaleBytes)) : 2 * whole(cells * kKV * 2);
    uint64_t n = 0;
    for (int l = 0; l < d.n_layers; ++l)
        if (!d.swa[(size_t) l]) n += layer;
    return n;
}

const DsparkWeights::SharedScratch* DsparkWeights::ensure_shared_scratch(int64_t context, std::string& err) const {
    auto* self = const_cast<DsparkWeights*>(this);
    SharedScratch& s = self->shared_scr_;
    const int64_t want_cells = std::max(ring_cells(geo), full_cells(context));
    if (s.ready && s.att_cells >= want_cells) return &s;
    const size_t E = kE, V = (size_t) n_vocab, ff = (size_t) geo.n_ff, R = kDsBlock;
    const size_t allocs0 = self->allocs_.size();
    const uint64_t bytes0 = self->bytes_;
    SharedScratch next = s;
    bool ok = true;
    auto alloc_z = [&](size_t bytes) -> void* {
        void* p = self->dev(bytes, ok);
        if (p) cudaMemset(p, 0, std::max<size_t>(bytes, 16));
        return p;
    };
    auto f = [&](size_t count) { return (float*) alloc_z(count * 4); };
    if (!next.ready) {
        next.mix = f(3 * kSlice * E);
        next.pos3 = (int32_t*) alloc_z(kSlice * 3 * 4);
        next.ring_bounds = (int32_t*) alloc_z(2 * 4);
        if (ok) {
            const int32_t rb[2] = {0, (int32_t) ring_cells(geo)};
            if (basalt::core::device_copy(next.ring_bounds, rb, sizeof(rb), cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
        }
        next.kb = f(kSlice * kKV);
        next.vb = f(kSlice * kKV);
        next.act = alloc_z(bk::native_q8_1_bytes(kE, kSlice));
        next.x = f(R * E);
        next.h = f(R * E);
        next.q = f(R * kQ);
        next.qr = f(R * kQ);
        next.attn = f(R * kQ);
        next.act_a = alloc_z(bk::wgemm::act_bytes(kQ));
        next.act_h = alloc_z(bk::wgemm::act_bytes((int64_t) ff));
        size_t pf = 0, tk = 0;
        ws_need(geo, pf, tk);
        next.ws.partial = f(std::max<size_t>(pf, 1));
        next.ws.tickets = (int32_t*) alloc_z(std::max<size_t>(tk, 1) * 4);
        next.ws.partial_floats = pf;
        next.ws.tickets_n = tk;
        next.pos3b = (int32_t*) alloc_z(R * 3 * 4);
        next.approx = f((size_t) kDsDrafts * dspark_screen_rows((int64_t) V));
        next.hq = alloc_z(bk::native_q8_1_bytes(kE, kDsDrafts));
        next.ctx_h = f((size_t) kDsDrafts * kDsRnn);
        next.ctx_f = f(kDsRnn);
        next.lat_q = alloc_z(bk::native_q8_1_bytes(kDsRank, kDsDrafts));
        next.h_eff_q = alloc_z(bk::native_q8_1_bytes(kE, 1));
        next.head_scr = alloc_z(dspark_head_scratch_bytes((int64_t) V));
    }
    if (ok && next.att_cells < want_cells) {
        next.att_scr = f(bk::gqa_decode_scratch_floats(want_cells, kDsBlock, kHeads, kHeadDim));
        if (ok) next.att_cells = want_cells;
    }
    if (!ok) {
        while (self->allocs_.size() > allocs0) {
            cudaFree(self->allocs_.back());
            self->allocs_.pop_back();
        }
        self->bytes_ = bytes0;
        (void) cudaGetLastError();
        err = "out of device memory for the shared drafter scratch";
        return nullptr;
    }
    next.ready = true;
    s = next;
    return &s;
}

}  // namespace basalt::models::inkling2
