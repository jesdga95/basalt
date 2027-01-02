// src/models/museglimmer/session.cpp - a Muse Glimmer session's setup: the forward scratch its sessions share, the session's
// own buffers, and make_session.
#include "models/museglimmer/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"

namespace basalt::models::museglimmer {

Shared::~Shared() {
    if (kv_copy) cudaStreamSynchronize(kv_copy);
    for (int i = 0; i < 2; ++i) {
        if (kv_copy_ready[i]) cudaEventDestroy(kv_copy_ready[i]);
        if (kv_copy_done[i]) cudaEventDestroy(kv_copy_done[i]);
    }
    if (kv_copy) cudaStreamDestroy(kv_copy);
    if (draft_done) cudaEventDestroy(draft_done);
    for (cudaEvent_t e : batch_ev)
        if (e) cudaEventDestroy(e);
    if (batch_dev_h) cudaFreeHost(batch_dev_h);
    for (void* p : bufs) cudaFree(p);
}

namespace {

// The forward's scratch of `R` rows, one allocation each through `a` (bytes -> pointer, null once one failed): what
// Shared::init allocates and what attach_bytes counts. Only the main window runs the head.
template <class A>
void lay_shared(Shared& s, const Geometry& g, int64_t R, int sessions, A&& a, Shared::Role role, bool drafter, bool has_stq,
                bool mx8, size_t kv_stage_bytes = 0, int kv_stage_slots = 0, bool text_split = false, bool split = false,
                bool has_stq_drafter = false) {
    const bool main = role == Shared::Role::Main;
    const bool blog = main && sessions > 1;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, QG = 2 * qd + 2 * (int64_t) g.n_kv * g.hd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    s.x = f(R * E), s.tmp = f(R * E), s.mlp = f(R * E), s.xn = f(R * E);
    s.qg = f(R * QG), s.qp = f(R * qd);
    s.act = a(wg::act_bytes(std::max<int64_t>(E, qd)));
    if (mx8) {
        s.mx_in = f(R * std::max<int64_t>(E, qd));
        s.mx_q = a(bk::native_q8_1_bytes((int) std::max<int64_t>({E, qd, (int64_t) g.n_ff}), (int) R));
        s.mx_gu = f(2 * R * g.n_ff);
    } else {
        s.act_h = a(wg::act_bytes(g.n_ff));
    }
    // A lone text split keeps its prompt buffers resident and stages host KV separately.
    // Its head runs between prompts. The image encoder can park these planes, so never
    // capture a pointer into them with vision enabled.
    const bool reuse = text_split && sessions == 1 && R > kRows && R * g.vocab_rows() <= (int64_t) g.chunk * E;
    const bool drafts = role != Shared::Role::Later && drafter && g.draft.layers > 0;
    const int64_t B = main ? (blog ? R : kRows) : 0;
    const int64_t attn = (int64_t) attn_scratch_floats(kRows, g.n_head, g.hd);   // (attn_rows' groups)
    const int64_t hraw = main && !reuse ? R * g.vocab_rows() : 0;
    float* battn = nullptr;
    if (main && !split) {
        // One buffer for three uses that follow each other: the layers' attention, the drafter block's, and the head's raw
        // rows, which either pass writes after its last attention and reads before the next pass starts. A split's cards
        // also stage KV in attn_scr, so they keep their own.
        s.attn_scr = s.hraw = f(std::max({attn, hraw, drafts && B > 0 ? draft_attn_floats(g.draft, B) : 0}));
        battn = s.attn_scr;
    } else {
        s.attn_scr = f(attn);
        s.hraw = hraw > 0 ? f(hraw) : nullptr;
    }
    s.blog = blog ? f(R * g.n_vocab) : nullptr;
    s.io = (int32_t*) a((g.adapter_rank > 0 ? 3 : 2) * R * 4);
    if (g.adapter_rank > 0) {
        s.gu = f(2 * R * g.n_ff);
        s.ad_z = f((int64_t) bk::adapter::scratch_floats(bk::adapter::kMaxDests, R, g.adapter_rank));
    }
    s.tree = (int32_t*) a((size_t) kRows * (kTreeSlots + 1) * 4);
    if (main && sessions > 1 && !split) {
        auto up16 = [](size_t n) { return (n + 15) & ~(size_t) 15; };
        constexpr size_t kChunks = kBatchRows / kRows;
        const int max_slots = std::min(sessions, bk::kWindowSegsMax);
        s.batch_dev_slots = max_slots;
        s.batch_dev_grp_off = up16(sizeof(bk::WindowSegs));
        s.batch_dev_kv_off = up16(s.batch_dev_grp_off + 2 * kChunks * sizeof(AttnGroupDev));
        const size_t kv_bytes = (size_t) max_slots * (size_t) g.n_layers * sizeof(SegKv);
        s.batch_dev_dmeta_off = up16(s.batch_dev_kv_off + kv_bytes);
        s.batch_dev_dkv_off = up16(s.batch_dev_dmeta_off + sizeof(bk::AttnBatchMeta));
        s.batch_dev_bytes = (size_t) batch_dev_bytes(g, drafts, max_slots);
        s.batch_dev = a(s.batch_dev_bytes);
    }
    // Side prefill runs body with zero head rows and commits the context. It never proposes a block.
    if (drafts) lay_draft(s.draft, g, R, B, a, battn);
    window_workspace(g, s.ws.partial_floats, s.ws.tickets_n, mx8);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;   // a call's groups each take their own part
    s.ws.partial_floats *= (size_t) groups;
    s.ws.tickets_n *= (size_t) groups;
    if (s.ws.tickets_n) {
        s.ws.partial = f((int64_t) s.ws.partial_floats);
        s.ws.tickets = (int32_t*) a(s.ws.tickets_n * 4);
    }
    if (has_stq || (drafts && has_stq_drafter)) {
        int64_t max_k = has_stq ? std::max<int64_t>(2 * std::max(E, qd), g.n_ff) : 0;
        int64_t max_out = has_stq ? std::max<int64_t>(g.n_ff, QG) : 0;
        if (drafts && has_stq_drafter) {
            const DraftGeometry& d = g.draft;
            const int64_t dq = (int64_t) d.n_head * d.hd, dk = (int64_t) d.n_kv * d.hd;
            const int64_t dyn = d.conv_group > 0 ? 4 * E / d.conv_group : 0;
            max_k = std::max<int64_t>({max_k, 2 * std::max<int64_t>(E, B > 0 ? dq : 0), B > 0 ? (int64_t) d.n_ff : 0});
            max_out = std::max<int64_t>({max_out, E, dk, B > 0 ? std::max<int64_t>({(int64_t) d.n_ff, dq, dyn, (int64_t) d.rank}) : 0});
        }
        void* p = a(stq_decode_scratch_bytes((int) R, max_k, max_out));
        stq_decode_scratch_init(s.stq, p, (int) R, max_k, max_out);
    }
    if (kv_stage_bytes > 0 && kv_stage_slots > 0) {
        // Ping-pong alternates layers. Each plane must hold every segment of the batch.
        if (kv_stage_slots == 2 && sessions > 1) kv_stage_bytes *= (size_t) sessions;
        for (int i = 0; i < kv_stage_slots; ++i) {
            s.kv_k[i] = a(kv_stage_bytes);
            s.kv_v[i] = a(kv_stage_bytes);
        }
        s.kv_cap_bytes = kv_stage_bytes;
        s.kv_stage_slots = kv_stage_slots;
    }
}

// A session's own buffers beside the pool: the picks and the logprobs' rows; with a drafter, its drafts (its rings are in
// the session's fixed region of the pool).
template <class A>
void lay_own(int32_t*& pick, float*& lp, DraftState* ds, const Geometry& g, int rows, A&& a) {
    pick = (int32_t*) a(4 * kBatchRows);   // the leader can draw the whole batch
    lp = (float*) a((bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride) * 4);
    const DraftGeometry& d = g.draft;
    if (!ds || d.layers == 0) return;
    ds->cells = draft_ring_cells(d);
    ds->anchor = (int32_t*) a(4);
    ds->blk = (int32_t*) a(4 * kRows * 4);
    ds->ids = (int32_t*) a(kRows * 4);
    ds->conf = (float*) a(kRows * 4);
    ds->tree = (bk::DraftTree*) a(sizeof(bk::DraftTree));
    ds->tree_scale = (float*) a(2 * kTreeNodes * 4);
}

}  // namespace

uint64_t batch_dev_bytes(const Geometry& g, bool drafter, int sessions) {
    auto up16 = [](size_t n) { return (n + 15) & ~(size_t) 15; };
    constexpr size_t kChunks = kBatchRows / kRows;
    const int max_slots = std::clamp(sessions, 1, bk::kWindowSegsMax);
    const size_t grp_off = up16(sizeof(bk::WindowSegs));
    const size_t kv_off = up16(grp_off + 2 * kChunks * sizeof(AttnGroupDev));
    const size_t kv_bytes = (size_t) max_slots * (size_t) g.n_layers * sizeof(SegKv);
    const size_t dmeta_off = up16(kv_off + kv_bytes);
    const size_t dkv_off = up16(dmeta_off + sizeof(bk::AttnBatchMeta));
    const size_t dkv_bytes = (drafter && g.draft.layers > 0)
        ? (size_t) max_slots * (size_t) g.draft.layers * sizeof(bk::AttnSegKv)
        : 0;
    return (uint64_t) up16(dkv_off + dkv_bytes);
}

uint64_t attach_bytes(const Pack& pack, int64_t context, KvType kv, int sessions, bool drafter, int rows, bool kv_host_vmm,
                      int kv_stage_slots, bool text_split, bool split) {
    const Geometry& g = pack.geo;
    const bool use_draft = drafter && g.draft.layers > 0;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    const int slots = kv_stage_slots >= 0 ? kv_stage_slots : (kv_host_vmm && sessions > 1 ? 1 : 0);
    const size_t kv_stage = (kv_host_vmm && slots > 0) ? (size_t) context * (size_t) kv_cell_bytes(kv, g.n_kv, g.hd) : 0;
    {
        Shared s;
        lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions, count, Shared::Role::Main, use_draft, pack.stq_trunk(), pack.mx8,
                   kv_stage, slots, text_split, split, pack.stq_drafter());
        if (sessions > 1)
            lay_shared(s, g, kRows, 1, count, Shared::Role::Side, use_draft, pack.stq_trunk(), pack.mx8, 0, 0, false, split,
                       pack.stq_drafter());
    }
    const int64_t stage_cells = kv_host_vmm ? context : 0;
    const size_t min_stage_bytes = (kv_host_vmm && sessions == 1) ? host_vmm_alias_bytes(g, context, kv) : 0;
    sum += core::cuda_malloc_bytes(PromptPath::bytes(g, use_draft, pack.stq_trunk(), stage_cells, pack.mx8, min_stage_bytes,
                                                     split, pack.stq_drafter(), pack.drafter_blas));
    int32_t* pick = nullptr;
    float* lp = nullptr;
    DraftState ds;
    for (int i = 0; i < std::max(sessions, 1); ++i) lay_own(pick, lp, use_draft ? &ds : nullptr, g, rows, count);
    return sum;
}

uint64_t later_card_bytes(const Geometry& g, int sessions, bool drafter, bool has_stq, bool mx8, int rows, int64_t stage_cells,
                          size_t kv_stage_bytes, int kv_stage_slots, bool has_stq_drafter, bool drafter_blas) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Shared s;
    lay_shared(s, g, std::max(rows, window_rows(sessions)), sessions, count, Shared::Role::Later, false, has_stq, mx8,
               kv_stage_bytes, kv_stage_slots);
    (void) has_stq_drafter;   // later split cards never project drafter taps or context
    return sum + core::cuda_malloc_bytes(
                     PromptPath::bytes(g, drafter && g.draft.layers > 0, has_stq, stage_cells, mx8, 0, !g.tensor, false, drafter_blas));
}

bool Shared::init(const MuseGlimmerModel& m, int rows, Role role, std::string& err) {
    R = rows;
    const bool main = role == Role::Main;
    const bool window = role != Role::Side;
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
    const int n_slots = (m.kv_host_vmm() && window) ? m.kv_stage_slots() : 0;
    const bool alias = main && m.kv_alias_prompt();
    const int alloc_slots = alias ? 0 : n_slots;
    const size_t cell_b = (size_t) kv_cell_bytes(m.kv_type(), m.geo().n_kv, m.geo().hd);
    const size_t kv_stage = alloc_slots > 0 ? (size_t) m.context() * cell_b : 0;
    lay_shared(*this, m.geo(), R, window ? m.sessions() : 1, a, role, m.has_drafter(), m.pack().stq_trunk(), m.pack().mx8, kv_stage,
               alloc_slots, main && m.cut().split() && !m.encoder().staged() && !alias, m.cut().split(), m.pack().stq_drafter());
    if (alias && m.kv_host_vmm()) {
        kv_alias_prompt = true;
        kv_alias_stride = (((size_t) m.context() * cell_b) + 255) & ~(size_t) 255;
        kv_stage_slots = n_slots;
        kv_cap_bytes = (size_t) m.context() * cell_b;
    }
    const bool ping_pong = m.kv_host_vmm() && window && n_slots >= 2;
    if (ok && ws.tickets_n && cudaMemset(ws.tickets, 0, ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (ok && batch_dev_bytes > 0) {
        if (cudaMallocHost(&batch_dev_h, (size_t) kStage * batch_dev_bytes) != cudaSuccess) ok = false;
        for (cudaEvent_t& e : batch_ev)
            if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    }
    if (ok && m.has_drafter() && cudaEventCreateWithFlags(&draft_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && ping_pong) {
        int lo = 0, hi = 0;
        cudaDeviceGetStreamPriorityRange(&lo, &hi);
        if (cudaStreamCreateWithPriority(&kv_copy, cudaStreamNonBlocking, hi) != cudaSuccess) ok = false;
        for (int i = 0; i < 2 && ok; ++i)
            if (cudaEventCreateWithFlags(&kv_copy_ready[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_copy_done[i], cudaEventDisableTiming) != cudaSuccess)
                ok = false;
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
        return false;
    }
    if (!main) return true;
    if (!prompt.init(m, err)) return false;
    if (!hraw) {
        if (!prompt.stage_v() || prompt.stage_bytes() < (size_t) R * m.geo().vocab_rows() * sizeof(float)) {
            err = "the prompt plane cannot hold the split head";
            return false;
        }
        hraw = static_cast<float*>(prompt.stage_v());
    }
    if (m.sessions() > 1) {   // a slot's short prompt chunk beside the batch windows
        side = std::make_unique<Shared>();
        if (!side->init(m, kRows, Role::Side, err)) return false;
    }
    return true;
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    split_sync();
    tensor_sync();
    clear_graphs();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    if (pipe_ev_) cudaEventDestroy(pipe_ev_);
    if (stream_) cudaStreamDestroy(stream_);
}

bool Session::init(std::string& err) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    bool ok = true;
    caches_.assign((size_t) g_.n_layers, SegKv{});
    // the caches come from the KV pool as the conversation grows: the global layers' cells side by side in one range of
    // the context, the window layers' rings side by side in one range of the ring; the logits are a fixed region, mapped
    // while the session holds a conversation. On a split each card's layers from its own pool.
    if (m_.tensor()) tensor_caches_.assign((size_t) g_.n_layers, SegKv{});
    pooled_.clear();
    pooled_.resize((size_t) m_.cards());
    uint8_t* fixed = (uint8_t*) pooled_[0].add_fixed(pool_fixed_bytes(g_, m_.has_drafter(), m_.verify_rows()), err);
    if (!fixed) return false;
    for (int card = 0; card < m_.cards(); ++card) {
        const core::OnDevice on(m_.device_of(card));
        core::PooledKv& pooled = pooled_[(size_t) card];
        const int l0 = m_.tensor() ? 0 : m_.cut().begin(card);
        const int l1 = m_.tensor() ? g_.n_layers : m_.cut().end(card);
        const int n_kv_ov = m_.tensor() ? g_.n_kv / 2 : 0;
        std::vector<void*> full_at, ring_at;
        int64_t full_cs = 0, ring_cs = 0, ring_cap = 0;
        std::vector<uint64_t> full, ring;
        pool_cells(g_, m_.kv_type(), full, ring, ring_cap, l0, l1, n_kv_ov);
        std::vector<uint64_t> dev_full;
        std::vector<void*> dev_at;
        int64_t dev_cs = 0;
        if (!full.empty()) {
            if (m_.kv_host_vmm()) {
                full_at.assign(full.size(), nullptr);
                size_t g_idx = 0;
                for (int l = l0; l < l1; ++l) {
                    if (g_.swa[(size_t) l]) continue;
                    const uint64_t cb = full[2 * g_idx];
                    if (m_.layer_host_vmm(l)) {
                        void* pk = pooled.add(cb, m_.context(), err, /*host_vmm=*/true);
                        void* pv = pooled.add(cb, m_.context(), err, /*host_vmm=*/true);
                        if (!pk || !pv) return false;
                        full_at[2 * g_idx] = pk;
                        full_at[2 * g_idx + 1] = pv;
                    } else {
                        dev_full.push_back(cb);
                        dev_full.push_back(cb);
                    }
                    ++g_idx;
                }
                if (!dev_full.empty()) {
                    dev_cs = pooled.add_cells(dev_full, m_.context(), dev_at, err, false);
                    if (dev_cs == 0) return false;
                    size_t di = 0;
                    g_idx = 0;
                    for (int l = l0; l < l1; ++l) {
                        if (g_.swa[(size_t) l]) continue;
                        if (!m_.layer_host_vmm(l)) {
                            full_at[2 * g_idx] = dev_at[di++];
                            full_at[2 * g_idx + 1] = dev_at[di++];
                        }
                        ++g_idx;
                    }
                }
            } else if ((full_cs = pooled.add_cells(full, m_.context(), full_at, err, false)) == 0) {
                return false;
            }
        }
        if (!ring.empty() && (ring_cs = pooled.add_cells(ring, ring_cap, ring_at, err, false)) == 0) return false;
        size_t full_next = 0, ring_next = 0;
        std::vector<SegKv>& dst = m_.tensor() && card == 1 ? tensor_caches_ : caches_;
        for (int l = l0; l < l1; ++l) {
            SegKv& c = dst[(size_t) l];
            if (g_.swa[(size_t) l]) {
                c.cap = ring_cap;
                c.k = ring_at[ring_next++];
                c.v = ring_at[ring_next++];
                c.cs = c.vcs = ring_cs;
            } else {
                const int64_t cb = (int64_t) full[full_next];
                c.cap = m_.context();
                c.k = full_at[full_next++];
                c.v = full_at[full_next++];
                c.cs = c.vcs = full_cs ? full_cs : (m_.layer_host_vmm(l) ? cb : dev_cs);
            }
        }
        pooled.set_unmapped(kSessionGraphs);   // what a running slot takes from the pool at least, its window graphs counted in it
    }
    logits_ = (float*) fixed;
    m_.set_least(pooled_[0].least_backing());
    if (m_.has_drafter()) ds_ = std::make_unique<DraftState>();
    lay_own(pick_, lp_, ds_.get(), g_, m_.verify_rows(), [&](size_t bytes) { return alloc(bytes, ok); });
    if (ds_ && ok) {
        float sc[2 * kTreeNodes];
        std::fill(sc, sc + 2 * kTreeNodes, 1.0f / kTreeTemp);
        if (cudaMemcpy(ds_->tree_scale, sc, sizeof sc, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    if (ds_ && ok) {   // the rings in the fixed region (new pages come cleared); the drafts' and the commits' pinned staging
        pool_draft_rings(g_, m_.verify_rows(), fixed, ds_->dk, ds_->dv);
        for (auto [p, n] : {std::pair<void**, size_t>{(void**) &ds_->ids_h, kRows * 4}, {(void**) &ds_->conf_h, kRows * 4},
                            {(void**) &ds_->tok_h, kRows * 4}, {(void**) &ds_->pos_h, kRows * 12}, {(void**) &ds_->cpos_h, kBatchRows * 12},
                            {(void**) &ds_->blk_h, 4 * kRows * 4}, {(void**) &ds_->tree_h, sizeof(bk::DraftTree)}}) {
            if (ok && cudaMallocHost(p, n) != cudaSuccess) ok = false;
            else if (ok) pinned_.push_back(*p);
        }
    }
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * kBatchRows) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * 3 * kBatchRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    if (ok && ds_ && cudaMallocHost((void**) &tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4) != cudaSuccess) ok = false;
    else if (ok && ds_) pinned_.push_back(tree_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && m_.cut().cards() == 2 && m_.device_of(0) != m_.device_of(1) && m_.sessions() > 1 &&
        cudaEventCreateWithFlags(&pipe_ev_, cudaEventDisableTiming) != cudaSuccess)
        ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    if (!sh_) {
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, m_.window_rows(), Shared::Role::Main, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    x_ = sh_.get();
    if (m_.tensor()) return tensor_init(err);
    return !m_.cut().split() || split_init(err);
}

std::unique_ptr<model::ModelSession> make_session(MuseGlimmerModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
