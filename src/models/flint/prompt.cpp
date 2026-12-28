// src/models/flint/prompt.cpp - the prompt path of a Flint session (prompt.hpp).
#include "models/flint/prompt.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "models/flint/experts.hpp"
#include "models/flint/model.hpp"
#include "models/flint/products.hpp"

#include <algorithm>

namespace basalt::models::flint {

namespace bk = basalt::kernels;
namespace wg = basalt::kernels::wgemm;
namespace fp4 = basalt::prefill::fp4;

constexpr int kProductRows = 512;   // rows a product's launch takes: the workspace grows with them

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g) {
    const size_t C = kChunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * kHeadDim, kd = (size_t) g.n_kv * kHeadDim;
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), xn_ = c.take<float>(C * E);
    q_ = c.take<float>(C * qd), qp_ = c.take<float>(C * qd), k_ = c.take<float>(C * kd), v_ = c.take<float>(C * kd);
    act_ = c.take<uint16_t>(C * std::max(E, qd)), act2_ = c.take<uint16_t>(C * (size_t) std::max(g.n_ff, g.n_ff_shexp));
    product_workspace(g, kProductRows, ws_.partial_floats, ws_.tickets_n);
    ws_.partial = c.take<float>(ws_.partial_floats), ws_.tickets = c.take<int32_t>(ws_.tickets_n);
    const size_t NE = (size_t) g.n_expert, P = C * (size_t) g.n_used, Fe = (size_t) g.n_ff_exp;
    tabs_ = c.take<unsigned long long>((size_t) g.moe_layers() * NE);
    rlog_ = c.take<float>(C * NE), rw_ = c.take<float>(P), ids_ = c.take<int32_t>(P);
    bounds_ = c.take<int32_t>(NE + 1), tile_off_ = c.take<int32_t>(NE + 1), blk_off_ = c.take<int32_t>(NE + 1);
    tok_ = c.take<int32_t>(P), dst_ = c.take<int32_t>(P), exp_ = c.take<int32_t>(P);
    sort_scr_ = c.take<uint8_t>(bk::moe_sort_scratch((int) P, (int) NE));
    a4x_ = c.take<uint8_t>(fp4::token_bytes((int64_t) C, 2 * (int64_t) E)), gsx_ = c.take<float>(C);
    a4h_ = c.take<uint8_t>(fp4::a4_bytes((int64_t) P, 2 * (int64_t) Fe, (int) NE));
    gsh_ = c.take<float>(fp4::scale_count((int64_t) P, (int) NE));
    h_ = c.take<float>(P * Fe), ex_ = c.take<float>(P * E);
}

uint64_t PromptPath::bytes(const Geometry& g) {
    PromptPath p;
    Carve c;
    p.layout(c, g);
    return c.at;
}

PromptPath::~PromptPath() {
    if (moe_) cudaStreamSynchronize(moe_);
    end();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], pace_[0], pace_[1], fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    if (moe_) cudaStreamDestroy(moe_);
    if (copy_) cudaStreamDestroy(copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const FlintModel& m, std::string& err) {
    m_ = &m;
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithPriority(&copy_, cudaStreamNonBlocking, lo) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, lo) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if ((cudaStreamCreateWithPriority(&moe_, cudaStreamNonBlocking, lo) != cudaSuccess ||
         cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot create the prompt path's MoE stream";
        return false;
    }
    Carve c;
    layout(c, m.geo());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo());
    if (ws_.tickets_n && cudaMemset(ws_.tickets, 0, ws_.tickets_n * 4) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot clear the products' tickets";
        return false;
    }
    return true;
}

bool PromptPath::begin(cudaStream_t st, std::string& err) {
    const FlintModel& m = *m_;
    const Geometry& g = m.geo();
    core::ExpertTier* tier = m.tier();
    if (!m.experts()->prompt_begin(st, err)) return false;
    // every copy lands (the promotions the last window queued too); with experts off the card, the copies beside the
    // homes give the staging its room (and when copies are lendable, lend if KV took VRAM)
    if (m.stage_experts() > 0) tier->shrink();
    tier->settle();
    const int NE = g.n_expert, n_moe = g.moe_layers();
    int most = 0;
    for (int attempt = 0;; ++attempt) {
        ram_.assign((size_t) n_moe, {});
        most = 0;
        for (int l = 0; l < n_moe; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        if (most > m.stage_experts()) {
            if (lent_) { std::string e; tier->reclaim(e, /*restore=*/true); lent_ = false; }
            if (m.stage_experts() > 0) tier->grow();
            err = "the prompt's staging holds " + std::to_string(m.stage_experts()) + " experts a layer, a layer has " +
                  std::to_string(most) + " off the card";
            return false;
        }
        if (most == 0) break;
        stage_n_ = most;
        // zeroed bytes after the last blob: the products' last loads read past it
        const size_t bytes = 2 * (size_t) most * m.stage_slot() + 4096;
        if (cudaMalloc((void**) &staging_, bytes) == cudaSuccess && cudaMemset(staging_, 0, bytes) == cudaSuccess) break;
        cudaGetLastError();
        if (staging_) { cudaFree(staging_); staging_ = nullptr; }
        stage_n_ = 0;
        if (attempt >= 2 || tier->frozen() || tier->main_card_homes() > 0) {
            if (lent_) { std::string e; tier->reclaim(e, /*restore=*/true); lent_ = false; }
            if (m.stage_experts() > 0) tier->grow();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
        const size_t max_bytes = 2 * (size_t) m.stage_experts() * m.stage_slot() + 4096;
        if (attempt == 0 && tier->partial_lend() && tier->lend(max_bytes)) {
            lent_ = true;
        } else {
            tier->lend_all();
            lent_ = true;
        }
    }
    began_ = true;
    std::vector<unsigned long long> tab((size_t) n_moe * NE);
    for (int l = 0; l < n_moe; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (s.dev) {
                tab[(size_t) l * NE + e] = (unsigned long long) s.dev;
                continue;
            }
            tab[(size_t) l * NE + e] = (unsigned long long) (staging_ + ((size_t) (l & 1) * stage_n_ + k) * m.stage_slot());
            ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m.layer(g.lead + l).blob_bytes});
        }
    }
    if (cudaMemcpyAsync(tabs_, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    return true;
}

void PromptPath::end() {
    if (!began_) return;
    began_ = false;
    if (staging_) {
        cudaStreamSynchronize(copy_);
        cudaFree(staging_);
        staging_ = nullptr;
        stage_n_ = 0;
    }
    if (lent_ && m_->tier()) {
        std::string e;
        if (!m_->tier()->reclaim(e, /*restore=*/true))
            basalt::log::warn("basalt flint", "the expert tier stays small after prompt: %s", e.c_str());
        lent_ = false;
    }
    if (m_->stage_experts() > 0 && m_->tier()) m_->tier()->grow();
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * m_->stage_slot(), x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::experts(int i, const LayerWeights& w, int rows) {
    const Geometry& g = m_->geo();
    const int NE = g.n_expert, k = g.n_used, E = g.n_embd, Fe = g.n_ff_exp, P = rows * k;
    bk::f32_rows_dot(xn_, w.router, rlog_, rows, NE, E, moe_);
    bk::router_select(rlog_, nullptr, rows, router_args(g), ids_, rw_, moe_);
    bk::moe_sort(ids_, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, moe_);
    if (staging_) cudaStreamWaitEvent(moe_, copied_[i & 1], 0);
    const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, Fe);
    fp4::plan_blocks(bounds_, NE, tile_off_, blk_off_, moe_);
    fp4::quantize_tokens(xn_, rows, E, E, a4x_, gsx_, moe_, true);
    fp4::Product up;
    up.blobs = tabs_ + (size_t) i * NE, up.blk_off = blk_off_, up.blocks = fp4::max_blocks(P, NE), up.n = NE;
    up.w_rows = 2 * Fe, up.w_cols = E, up.a4 = a4x_, up.gs = gsx_, up.bounds = bounds_, up.ids = tok_, up.tokens = rows;
    up.swiglu = true, up.tail_off = L.bytes - 16, up.dst = h_, up.ld_dst = Fe, up.two = true;
    fp4::run(up, moe_);
    fp4::quantize(h_, nullptr, bounds_, tile_off_, NE, a4h_, gsh_, Fe, Fe, P, moe_, true);
    fp4::Product dn = up;
    dn.swiglu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fe;
    dn.a4 = a4h_, dn.gs = gsh_, dn.tile_off = tile_off_, dn.dst = ex_, dn.dst_ids = dst_, dn.ld_dst = E;
    fp4::run(dn, moe_);
    if (staging_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[i & 1], moe_);
        if (i + 2 < g.moe_layers()) issue(i + 2);
    }
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const FlintModel& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * kHeadDim, kd = (int64_t) g.n_kv * kHeadDim;
    const float eps = g.rms_eps;
    uint16_t* const act = static_cast<uint16_t*>(act_);
    uint16_t* const act2 = static_cast<uint16_t*>(act2_);
    // the products' launches: kProductRows rows each
    const auto parts = [&](auto&& f) {
        for (int r = 0; r < rows; r += kProductRows) f((size_t) r, std::min(kProductRows, rows - r));
    };
    stage(tokens, rows, pos0, st);
    embed_rows(m.embedding(), io_, rows, E, x_, st);
    if (staging_)
        for (int i = 0; i < std::min(2, g.moe_layers()); ++i) issue(i);
    constexpr int kSlice = 2;   // layers a paced slice launches
    for (int l = 0; l < g.n_layers; ++l) {
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(model::beside_slice_cost(rows, std::min(kSlice, g.n_layers - l), g.n_layers, pos0));
        }
        const LayerWeights& w = m.layer(l);
        wg::norm_pack(x_, w.attn_norm, eps, E, rows, act_, nullptr, st);
        parts([&](size_t r, int n) {
            products({{&w.q, q_ + r * qd, qd}, {&w.k, k_ + r * kd, kd}, {&w.v, v_ + r * kd, kd}}, wg::Epilogue::Store, act + r * E, n, ws_, st);
        });
        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.pos = io_ + kChunk, p.q_norm = w.q_norm, p.k_norm = w.k_norm;
        p.rope = m.rope(), p.eps = eps, p.sh = w.sh, p.q_out = qp_, p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.sinks = w.sinks, a.sh = w.sh, a.kv = caches[(size_t) l];
        a.out = q_;   // the projections are spent
        attn_prompt(a, rows, st);
        wg::pack(q_, qd, qd, rows, act_, st);
        parts([&](size_t r, int n) { products({{&w.o, x_ + r * E, E}}, wg::Epilogue::Add, act + r * qd, n, ws_, st); });
        wg::norm_pack(x_, w.ffn_norm, eps, E, rows, act_, w.router ? xn_ : nullptr, st);
        if (w.router) {   // the routed experts on moe_ read xn_ while st adds the shared expert to x_
            cudaEventRecord(fork_ev_, st);
            cudaStreamWaitEvent(moe_, fork_ev_, 0);
            experts(l - g.lead, w, rows);
            cudaEventRecord(join_ev_, moe_);
        }
        parts([&](size_t r, int n) { mlp(w, x_ + r * E, E, act + r * E, act2 + r * w.gate.rows, n, ws_, st); });
        if (w.router) {
            cudaStreamWaitEvent(st, join_ev_, 0);
            MoeEnd e;
            e.x = x_, e.experts = ex_, e.weights = rw_, e.k = g.n_used, e.eps = eps;
            moe_end(e, rows, E, st);
        }
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == g.n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::flint
