// src/models/gemma4/session.cpp - a Gemma 4 session's setup: the forward scratch its sessions share, the session's own
// buffers, and make_session.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"

namespace basalt::models::gemma4 {

Shared::~Shared() {
    if (device < 0) return;   // dry run
    core::OnDevice on(device);
    if (owner) owner->set_prompt(nullptr);
    batch.graphs.clear();
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. `blog`: the batch windows' logits.
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t F, bool mlp_nvfp4, int64_t R, bool blog, int lo, int hi, A&& a) {
    const int64_t E = g.n_embd;
    int64_t qmax = 0, kmax = 0;
    for (int l = lo; l < hi; ++l) {
        const LayerShape sh = g.shape(l);
        qmax = std::max<int64_t>(qmax, (int64_t) sh.n_head * sh.hd);
        kmax = std::max<int64_t>(kmax, (int64_t) sh.n_kv * sh.hd);
    }
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xr = f(R * E), s.xn = f(R * E);
    s.q = f(R * qmax), s.k = f(R * kmax), s.v = f(R * kmax), s.qp = f(R * qmax);
    s.g_alloc(f, R, F);
    s.act = a((size_t) R * (size_t) std::max({E, qmax, F}) * sizeof(uint16_t));
    s.attn_scr = f((int64_t) attn_scratch_floats(kRows, g.n_head, std::max(g.hd_swa, g.hd_full)));   // (attn_rows' groups)
    s.blog = blog ? f(R * g.n_vocab) : nullptr;   // a batch window's logits (the side scratch reads prompts: no head)
    s.io = (int32_t*) a(2 * R * 4);
    mlp_workspace(g, F, mlp_nvfp4, s.ws.partial_floats, s.ws.tickets_n, (int) R);
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (g.moe()) {
        const int64_t P = R * g.n_used;
        s.rlog = f(R * g.n_expert), s.rw = f(P);
        s.ids = (int32_t*) a((size_t) P * 4);
        s.xq = a((size_t) R * (E / 32) * 36);   // q8_1 blocks of 32 values
        s.ex_ptr = (unsigned long long*) a((size_t) P * 8);
        s.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
        s.ex_ng = (int32_t*) a(4);
        s.ex_dst = (int32_t*) a((size_t) P * 4);
        s.ex_tok = (int32_t*) a((size_t) P * 4);
        s.ex_scr = a(bk::native_expert_scratch_bytes(P, g.n_ff_exp));
        s.ex_rows = f(P * E);
    }
}

// A session's own buffers beside the pool, one allocation each through `a`: the drafter's chain (`d`: its widths, none
// without a drafter), the picks and the logprobs' rows. What Session::init allocates and what attach_bytes counts.
struct DraftWidths {
    int64_t n_embd = 0, n_ff_pad = 0, qmax = 0;
    int n_head = 0;
};
template <class A>
void lay_own(Drafts& ds, int32_t*& pick, float*& lp, const Geometry& g, const DraftWidths* d, bool head, A&& a) {
    if (d) {
        const int64_t E = g.n_embd, DE = d->n_embd, F = d->n_ff_pad, qmax = d->qmax;
        auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
        ds.in = f(2 * E), ds.hs = f(DE), ds.q = f(qmax), ds.qp = f(qmax), ds.att = f(qmax), ds.tmp = f(DE), ds.xn = f(DE);
        ds.gt = f(F), ds.up = f(F), ds.h = f(F), ds.mlp = f(DE), ds.logits = f(g.n_vocab);
        ds.lp = f((int64_t) kRows * bk::kLogprobStride), ds.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
        ds.attn_scr = f((int64_t) attn_scratch_floats(1, d->n_head, std::max(g.hd_swa, g.hd_full)));
        ds.act = a(wg::act_bytes(std::max({2 * E, qmax, F})));
        ds.io = (int32_t*) a((2 + kRows + 1) * 4);
    }
    if (head) {
        pick = (int32_t*) a(4 * 32);
        lp = (float*) a((bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (size_t) kRows * bk::kLogprobStride) * 4);
    }
}

}  // namespace

uint64_t attach_bytes(const Pack& pack, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool drafter, int sessions,
                      int lo, int hi, bool head, int rows, bool side_prompt) {
    const Geometry& g = pack.geo;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {   // core::device_take's and Shared's least
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    {
        Shared s;
        if (hi < 0) hi = g.n_layers;
        lay_shared(s, g, n_ff_pad, mlp_nvfp4, rows > 0 ? rows : window_rows(sessions, true), head && sessions > 1, lo, hi, count);
        if (side_prompt && sessions > 1) lay_shared(s, g, n_ff_pad, mlp_nvfp4, kRows, false, lo, hi, count);
    }
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8));
    DraftWidths d;
    if (drafter) {
        const DrafterGeometry& dg = g.drafter;
        const TensorRef* t = pack.find("assistant.blk.0.ffn_down.weight");
        d.n_embd = dg.n_embd;
        d.n_ff_pad = t && t->shape.size() == 2 ? (int64_t) t->shape[0] : 0;
        d.n_head = dg.n_head;
        int last_swa = -1, last_full = -1;
        for (int l = 0; l < g.n_layers; ++l) (g.swa[(size_t) l] ? last_swa : last_full) = l;
        for (int l = 0; l < dg.n_layers; ++l) {
            const int src = dg.swa[(size_t) l] ? last_swa : last_full;
            if (src >= 0) d.qmax = std::max<int64_t>(d.qmax, (int64_t) dg.n_head * g.shape(src).hd);
        }
    }
    Drafts ds;
    int32_t* pick = nullptr;
    float* lp = nullptr;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(ds, pick, lp, g, drafter ? &d : nullptr, head, count);
    return sum;
}

bool Shared::init(const Gemma4Model& m, int rows, bool main, int part, std::string& err) {
    device = m.card_device(part);
    R = rows;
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
    const int lo = part == 0 ? 0 : m.cut(), hi = m.split() && part == 0 ? m.cut() : m.geo().n_layers;
    lay_shared(*this, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), R, main && m.sessions() > 1, lo, hi, a);
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main && !m.split()) return true;
    if (!prompt.init(m, part, err)) return false;
    if (part == 0) {
        owner = &m;
        m.set_prompt(&prompt);
    }
    if (!m.split() && m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, false, 0, err)) return false;
    }
    return true;
}

Session::~Session() {
    const core::OnDevice on(m_.device());
    if (main_stream_) cudaStreamSynchronize(main_stream_);
    {
        const core::OnDevice draft(m_.card_device(m_.split() ? 1 : 0));
        if (second_stream_) cudaStreamSynchronize(second_stream_);
        ds_.graphs.clear();
        if (second_stream_) cudaStreamDestroy(second_stream_);
    }
    // stream_ aliases main_stream_ or second_stream_, both synced above; no sync through it here: after the
    // card-1 block it could name the already-destroyed second_stream_.
    graphs_.clear();
    for (int part = 0; part < (m_.split() ? 2 : 1); ++part) {
        const core::OnDevice here(m_.card_device(part));
        const MoeBranch& branch = moe_[part];
        if (branch.stream) cudaStreamSynchronize(branch.stream);
        if (branch.fork) cudaEventDestroy(branch.fork);
        if (branch.join) cudaEventDestroy(branch.join);
        if (branch.stream) cudaStreamDestroy(branch.stream);
        for (void* p : bufs_[part]) cudaFree(p);
    }
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    // stream_ is an alias of main_stream_ (or second_stream_ after set_card), never a third stream.
    if (main_stream_) cudaStreamDestroy(main_stream_);
}

bool Session::init(std::string& err) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    main_stream_ = stream_;
    if (m_.split()) {
        core::OnDevice here(m_.card_device(1));
        int plo = 0, phi = 0;
        cudaDeviceGetStreamPriorityRange(&plo, &phi);
        if (cudaStreamCreateWithPriority(&second_stream_, cudaStreamNonBlocking, phi) != cudaSuccess) {
            err = "cannot create the second card's stream";
            return false;
        }
    }
    if (g_.moe()) {
        for (int part = 0; part < (m_.split() ? 2 : 1); ++part) {
            const core::OnDevice here(m_.card_device(part));
            int plo = 0, phi = 0;
            cudaDeviceGetStreamPriorityRange(&plo, &phi);
            MoeBranch& branch = moe_[part];
            if (cudaStreamCreateWithPriority(&branch.stream, cudaStreamNonBlocking, phi) != cudaSuccess ||
                cudaEventCreateWithFlags(&branch.fork, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&branch.join, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot create the MoE branch stream";
                return false;
            }
        }
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // with the KV pool the caches come from it as the conversation grows: the full layers' cells side by side in one
    // range of the context, the window layers' rings side by side in one range of the ring (mapped as far as the
    // conversation reaches, like vLLM's sliding-window blocks); the logits are a fixed region, mapped while the session
    // holds a conversation
    const size_t logit_bytes = (size_t) kRows * g_.n_vocab * 4, tap_bytes = m_.drafter() ? (size_t) kRows * g_.n_embd * 4 : 0;
    std::array<uint8_t*, 2> fixed{};
    std::array<std::vector<void*>, 2> full_at, ring_at;
    std::array<int64_t, 2> full_cs{}, ring_cs{};
    int64_t ring_cap = 0;
    std::array<size_t, 2> full_next{}, ring_next{};
    const int cards = m_.split() ? 2 : 1;
    for (int card = 0; card < cards; ++card) {
        core::OnDevice here(m_.card_device(card));
        const size_t fixed_bytes = pool_fixed_bytes(g_, m_.drafter() && card == cards - 1, card == 0);
        if (fixed_bytes) {
            fixed[(size_t) card] = (uint8_t*) pooled_[(size_t) card].add_fixed(fixed_bytes, err);
            if (!fixed[(size_t) card]) return false;
        }
        std::vector<uint64_t> full, ring;
        const int lo = card == 0 ? 0 : m_.cut(), hi = m_.split() && card == 0 ? m_.cut() : g_.n_layers;
        if (!pool_cells(g_, m_.kv_type(), full, ring, ring_cap, lo, hi)) {
            err = "gemma4: window layers of different windows";
            return false;
        }
        if (!full.empty() && (full_cs[(size_t) card] = pooled_[(size_t) card].add_cells(full, m_.context(), full_at[(size_t) card], err)) == 0) return false;
        if (!ring.empty() && (ring_cs[(size_t) card] = pooled_[(size_t) card].add_cells(ring, ring_cap, ring_at[(size_t) card], err)) == 0) return false;
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        const size_t card = (size_t) m_.card_of(l);
        const LayerShape s = g_.shape(l);
        SegKv& c = caches_[(size_t) l];
        c.cap = s.window > 0 ? (int64_t) s.window + kChunk : m_.context();
        if (s.window > 0) {
            c.k = ring_at[card][ring_next[card]++];
            if (!s.one) c.v = ring_at[card][ring_next[card]++];
            c.cs = c.vcs = ring_cs[card];
        } else {
            c.k = full_at[card][full_next[card]++];
            if (!s.one) c.v = full_at[card][full_next[card]++];
            c.cs = c.vcs = full_cs[card];
        }
    }
    logits_ = (float*) fixed[0];
    for (int card = 0; card < cards; ++card) {
        pooled_[(size_t) card].set_unmapped(!m_.split() && card == 0 ? kSessionGraphs : 0);
        m_.set_least(pooled_[(size_t) card].least_backing(), card);
    }
    DraftWidths dwid;
    if (const DrafterWeights* dw = m_.drafter()) {
        tap_ = (float*) (m_.split() ? fixed[1] : fixed[0] + ((logit_bytes + 255) & ~(size_t) 255));
        dwid.n_embd = dw->n_embd;
        dwid.n_ff_pad = dw->n_ff_pad;
        dwid.n_head = dw->layers[0].sh.n_head;
        for (const DrafterLayer& l : dw->layers) dwid.qmax = std::max<int64_t>(dwid.qmax, (int64_t) l.sh.n_head * l.sh.hd);
    }
    if (m_.split() && tap_bytes) {
        const core::OnDevice on(m_.card_device(1));
        lay_own(ds_, pick_, lp_, g_, &dwid, false, [&](size_t bytes) { return core::device_take(bufs_[1], bytes, ok); });
    }
    lay_own(ds_, pick_, lp_, g_, !m_.split() && m_.drafter() ? &dwid : nullptr, true,
            [&](size_t bytes) { return core::device_take(bufs_[0], bytes, ok); });
    if (m_.drafter()) {
        if (ok && cudaMallocHost((void**) &ds_.io_h, (2 + kRows + 1) * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.io_h);
        if (ok && cudaMallocHost((void**) &ds_.lp_h, (size_t) kRows * bk::kLogprobStride * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(ds_.lp_h);
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = core::device_take(bufs_[0], bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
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
    sh_ = std::static_pointer_cast<Shared>(m_.shared(0).lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), true, 0, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared(0) = sh_;
    }
    x_ = sh_.get();
    if (m_.split()) {
        core::OnDevice here(m_.card_device(1));
        split_sh_ = std::static_pointer_cast<Shared>(m_.shared(1).lock());
        if (!split_sh_) {
            split_sh_ = std::make_shared<Shared>();
            if (!split_sh_->init(m_, m_.window_rows(), false, 1, err)) return false;
            m_.shared(1) = split_sh_;
        }
    }
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Gemma4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::gemma4
