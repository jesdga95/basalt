// src/models/gemma4/session.cpp - a Gemma 4 session's setup: the forward scratch its sessions share, the session's own
// buffers, and make_session.
#include "models/gemma4/session_internal.hpp"

namespace basalt::models::gemma4 {

Shared::~Shared() {
    if (owner) owner->set_prompt(nullptr);
    for (void* p : bufs) cudaFree(p);
}

bool Shared::init(const Gemma4Model& m, int rows, bool main, std::string& err) {
    R = rows;
    const Geometry& g = m.geo();
    const int64_t E = g.n_embd, F = m.n_ff_pad();
    int64_t qmax = 0, kmax = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        qmax = std::max<int64_t>(qmax, (int64_t) s.n_head * s.hd);
        kmax = std::max<int64_t>(kmax, (int64_t) s.n_kv * s.hd);
    }
    bool ok = true;
    auto a = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.push_back(p);
        return p;
    };
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    x = f(R * E), tmp = f(R * E), mlp = f(R * E), xr = f(R * E), xn = f(R * E);
    q = f(R * qmax), k = f(R * kmax), v = f(R * kmax), qp = f(R * qmax);
    g_alloc(f, R, F);
    act = a(wg::act_bytes(std::max({E, qmax, F})));
    attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)));   // (attn_rows' groups)
    // a batch window's logits (the side scratch reads prompts: no head)
    blog = main && m.sessions() > 1 ? f(R * g.n_vocab) : nullptr;
    io = (int32_t*) a(2 * R * 4);
    mlp_workspace(g, F, m.mlp_nvfp4(), ws.partial_floats, ws.tickets_n);
    if (ws.tickets_n) {
        ws.partial = f((int64_t) ws.partial_floats);
        ws.tickets = (int32_t*) a(ws.tickets_n * 4);
        if (ok && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    }
    if (g.moe()) {
        const int64_t P = R * g.n_used;
        rlog = f(R * g.n_expert), rw = f(P);
        ids = (int32_t*) a((size_t) P * 4);
        xq = a((size_t) R * (E / 32) * 36);   // q8_1 blocks of 32 values
        ex_ptr = (unsigned long long*) a((size_t) P * 8);
        ex_start = (int32_t*) a((size_t) (P + 2) * 4);
        ex_ng = (int32_t*) a(4);
        ex_dst = (int32_t*) a((size_t) P * 4);
        ex_tok = (int32_t*) a((size_t) P * 4);
        ex_scr = a(bk::native_expert_scratch_bytes(P, g.n_ff_exp));
        ex_rows = f(P * E);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    owner = &m;
    m.set_prompt(&prompt);
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    graphs_.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    const int eb = kv_elem_bytes(m_.kv_type());
    // with the KV pool the caches come from it as the conversation grows: the full layers' cells side by side in one
    // range of the context, the window layers' rings side by side in one range of the ring (mapped as far as the
    // conversation reaches, like vLLM's sliding-window blocks); the logits are a fixed region, mapped while the session
    // holds a conversation
    const size_t logit_bytes = (size_t) kRows * g_.n_vocab * 4, tap_bytes = m_.drafter() ? (size_t) kRows * g_.n_embd * 4 : 0;
    uint8_t* fixed = nullptr;
    std::vector<void*> full_at, ring_at;
    int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
    size_t full_next = 0, ring_next = 0;
    {
        fixed = (uint8_t*) pooled_.add_fixed(logit_bytes + tap_bytes + 1024, err);
        if (!fixed) return false;
        std::vector<uint64_t> full, ring;
        for (int l = 0; l < g_.n_layers; ++l) {
            const LayerShape s = g_.shape(l);
            const uint64_t cell = (uint64_t) s.n_kv * s.hd * eb;
            std::vector<uint64_t>& to = s.window > 0 ? ring : full;
            to.push_back(cell);
            if (!s.one) to.push_back(cell);
            if (s.window > 0) {
                if (ring_cap != 0 && ring_cap != (int64_t) s.window + kChunk) {
                    err = "gemma4: window layers of different windows";
                    return false;
                }
                ring_cap = (int64_t) s.window + kChunk;
            }
        }
        if (!full.empty() && (full_cs = pooled_.add_cells(full, m_.context(), full_at, err)) == 0) return false;
        if (!ring.empty() && (ring_cs = pooled_.add_cells(ring, ring_cap, ring_at, err)) == 0) return false;
    }
    const auto carve = [&](size_t bytes) {
        void* p = fixed;
        fixed += (bytes + 255) & ~(size_t) 255;
        return p;
    };
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerShape s = g_.shape(l);
        SegKv& c = caches_[(size_t) l];
        c.cap = s.window > 0 ? (int64_t) s.window + kChunk : m_.context();
        if (s.window > 0) {
            c.k = ring_at[ring_next++];
            if (!s.one) c.v = ring_at[ring_next++];
            c.cs = c.vcs = ring_cs;
        } else {
            c.k = full_at[full_next++];
            if (!s.one) c.v = full_at[full_next++];
            c.cs = c.vcs = full_cs;
        }
    }
    logits_ = (float*) carve(logit_bytes);
    {   // what a running slot takes from the pool at least, its window graphs counted in it
        pooled_.set_unmapped(kSessionGraphs);
        m_.set_least(pooled_.least_backing());
    }
    if (const DrafterWeights* dw = m_.drafter()) {
        tap_ = (float*) carve(tap_bytes);
        const int64_t E = g_.n_embd, DE = dw->n_embd, F = dw->n_ff_pad;
        int64_t qmax = 0;
        for (const DrafterLayer& l : dw->layers) qmax = std::max<int64_t>(qmax, (int64_t) l.sh.n_head * l.sh.hd);
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        ds_.in = f(2 * E), ds_.hs = f(DE), ds_.q = f(qmax), ds_.qp = f(qmax), ds_.att = f(qmax), ds_.tmp = f(DE), ds_.xn = f(DE);
        ds_.gt = f(F), ds_.up = f(F), ds_.h = f(F), ds_.mlp = f(DE), ds_.logits = f(g_.n_vocab);
        ds_.lp = f((int64_t) kRows * bk::kLogprobStride), ds_.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g_.n_vocab));
        ds_.attn_scr = f((int64_t) attn_scratch_floats(1, dw->layers[0].sh.n_head, std::max(g_.hd_swa, g_.hd_full)));
        ds_.act = alloc(wg::act_bytes(std::max({2 * E, qmax, F})), ok);
        ds_.io = (int32_t*) alloc((2 + kRows + 1) * 4, ok);
        if (ok && cudaMallocHost((void**) &ds_.io_h, (2 + kRows + 1) * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.io_h);
        if (ok && cudaMallocHost((void**) &ds_.lp_h, (size_t) kRows * bk::kLogprobStride * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.lp_h);
    }
    pick_ = (int32_t*) alloc(4 * 32, ok);
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    lp_ = (float*) alloc((bk::row_logprobs_scratch_floats(kRows, g_.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4, ok);
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 2 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::gemma4
