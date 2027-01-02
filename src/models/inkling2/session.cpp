// src/models/inkling2/session.cpp - one conversation of Inkling 2: the shared scratch's allocation and the session's setup and teardown.
#include "basalt/core/card_link.hpp"
#include "models/inkling2/session_internal.hpp"

namespace basalt::models::inkling2 {

Shared::~Shared() {
    ds_batch.reset();
    prompt.reset();
    cpu.reset();
    int dev = 0;
    cudaGetDevice(&dev);
    for (auto [d, p] : bufs) {
        cudaSetDevice(d);
        cudaFree(p);
    }
    cudaSetDevice(dev);
    if (hand) cudaFreeHost(hand);
}

bool Shared::init(InklingModel& m, cudaStream_t stream, int max_pulls, std::string& err) {
    max_rows = call_rows_of(m);
    if (!alloc_scratch(m, x, m.device(), true, err)) return false;
    if (m.cards() > 1) {
        cudaSetDevice(m.card_device(1));
        const bool ok = alloc_scratch(m, x1, m.card_device(1), false, err);
        cudaSetDevice(m.device());
        if (!ok) return false;
        const int d0 = m.card_device(0), d1 = m.card_device(1);
        same_dev = d0 == d1;
        peer = !same_dev && core::enable_peer_access_pair(d0, d1) && core::enable_peer_access_pair(d1, d0);
        if (!peer && !same_dev) {
            tap_slot0 = max_pulls;
            hand_slots = max_pulls + kDsTargets;
            if (cudaHostAlloc((void**) &hand, (size_t) hand_slots * max_rows * m.geo().n_embd * 4, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the layer split's hand-off rows";
                return false;
            }
        }
    }
    if (!(cpu = CpuExperts::make(m, err)) && !err.empty()) return false;
    if (m.sessions() > 1 && m.dspark()) {
        ds_batch = std::make_unique<DsparkBatch>();
        if (!ds_batch->init(m.dspark(), m.sessions(), max_rows, max_rows, tap, m.context(), err))
            return false;
    }
    prompt = make_prompt(m, stream, err);   // PROMPT HOOK
    return prompt != nullptr || err.empty();
}

// One card's scratch on the current device; the first card's also the drafter's tap.
bool Shared::alloc_scratch(InklingModel& m, Scratch& x, int dev, bool first, std::string& err) {
    const Geometry& g = m.geo();
    bool ok = true;
    const auto alloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs.emplace_back(dev, p);
        return p;
    };
    auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4); };
    const int64_t E = g.n_embd, R = max_rows;
    const int64_t ctx = m.context();
    // the row buffers of one call, by their roles in the walk
    for (float*& b : x.role_) b = f(R * E);
    x.emb_ = f(R * E);
    x.mix_ = f(3 * R * E);
    x.msg_ = f((int64_t) (g.loop_end - g.loop_start) * kStreams * R * E);
    x.ctrl_scr_ = f((int64_t) ctrl_scratch_floats(g.gate_rank));
    x.nrm_ = f(R * E);
    x.y_ = f(R * kProj);
    x.q_ = f(R * kHeads * kHeadDim); x.r_ = f(R * kHeads * kRel); x.sink_ = f(R * kHeads);
    x.o_ = f(R * E); x.resid_ = f(R * E); x.fin_ = f(R * E);
    x.att_scr_ = alloc(attention_decode_scratch(max_rows, std::max<int64_t>(ctx, g.window)));
    for (void*& q : x.xq_) q = alloc(bk::native_q8_1_bytes((int) E, max_rows));
    for (float*& d : x.deq_) d = f(R * E);
    x.xh_ = alloc((size_t) R * E * 2);
    x.xo_ = alloc(bk::native_q8_1_bytes(kOutRows, max_rows));
    x.rlog_ = f(R * g.n_expert); x.rw_ = f(R * g.n_used); x.ids_ = (int32_t*) alloc((size_t) R * g.n_used * 4);
    const int64_t pairs = R * g.n_used;
    x.ex_ptr_ = (unsigned long long*) alloc((size_t) pairs * 8);
    x.ex_start_ = (int32_t*) alloc((size_t) (pairs + 2) * 4);
    x.ex_ng_ = (int32_t*) alloc(16);
    x.ex_dst_ = (int32_t*) alloc((size_t) pairs * 4);
    x.ex_tok_ = (int32_t*) alloc((size_t) pairs * 4);
    x.ex_h_ = alloc(std::max(expert_h_bytes((int) pairs, g.n_ff_exp),
                             bk::native_expert_scratch_bytes(pairs, g.n_ff_exp)));
    x.ex_tk_ = (int32_t*) alloc(expert_tickets() * 4);
    if (ok && cudaMemset(x.ex_tk_, 0, expert_tickets() * 4) != cudaSuccess) ok = false;
    x.ex_rows_ = f(pairs * E);
    x.nrm1_ = f((int64_t) g.visits.size() * Scratch::kGuessRows * E);
    x.gs_ids_ = (int32_t*) alloc((size_t) g.visits.size() * Scratch::kGuessExperts * 4);
    x.gs_log_ = f((int64_t) Scratch::kGuessRows * g.n_expert);
    x.gs_w_ = f(Scratch::kGuessExperts);
    x.pf_sink_ = (uint32_t*) alloc(4);
    x.fl_sink_ = (uint32_t*) alloc(4);
    x.lp_ = f((int64_t) bk::row_logprobs_scratch_floats(max_rows, g.n_vocab) + R * (bk::kLogprobStride + 1));
    x.blog_ = f(R * (int64_t) g.n_vocab);
    x.io_d_ = (int32_t*) alloc((size_t) (2 * R + kSegWords) * 4);
    x.tok_d_ = x.io_d_;
    x.pos_d_ = x.io_d_ + R;
    x.at_d_ = reinterpret_cast<const bk::WindowSegs*>(x.io_d_ + 2 * R);
    if (first && m.dspark()) tap = (float*) alloc(dspark_tap_bytes(max_rows));   // DSPARK HOOK (prompt tap lives in Prompt::Bufs loan arena)
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' scratch";
        return false;
    }
    return true;
}

Session::~Session() {
    if (sh_) std::erase(sh_->heat_sessions, this);
    if (stream_) cudaStreamSynchronize(stream_);
    if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);
    if (!drain_fills()) {   // a fill that may still run keeps what it writes: the buffers and the shared scratch
        (void) new std::shared_ptr<Shared>(sh_);
        return;
    }
    if (!m_.wedged() && m_.has_spill() && ex_tally_) {   // how decode's lookups fell between the card and RAM
        tally_dirty_ = true;
        if (refresh_tally()) {
            uint64_t loan = 0;
            const CardShare sh = lookup_share(tally_h_, loan);
            const uint64_t all = sh.all, card = sh.card;
            if (m_.peer_device() >= 0)
                basalt::log::info("basalt inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu on GPU %d, %llu on the CPU",
                                  (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                  (unsigned long long) sh.peer, m_.peer_device(), (unsigned long long) (all - card - sh.peer));
            else
                basalt::log::info("basalt inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu on the CPU",
                                  (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                  (unsigned long long) (all - card));
            if (loan > 0)
                basalt::log::info("basalt inkling2", "experts: %llu of the card's decode lookups went to loaned copies",
                                  (unsigned long long) loan);
        }
    }
    for (auto [d, p] : bufs_) {
        cudaSetDevice(d);
        cudaFree(p);
    }
    for (void* p : pinned_) cudaFreeHost(p);
    if (Lane& k = lane_[1]; k.stream) {
        cudaSetDevice(k.device);
        for (cudaEvent_t e : {k.ra_ev, k.ra_join, k.gs_ev, k.pf_ev, k.pf_join, k.fl_ev, k.fl_join, k.hand, io_ev1_})
            if (e) cudaEventDestroy(e);
        for (cudaStream_t st : {k.ra_st, k.pf_st, k.fl_st, k.stream})
            if (st) cudaStreamDestroy(st);
    }
    cudaSetDevice(m_.device());
    for (cudaEvent_t e : {hand0_, io_ev0_})
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : stage_ev_)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : {ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, fl_ev_, fl_join_})
        if (e) cudaEventDestroy(e);
    if (ra_st_) cudaStreamDestroy(ra_st_);
    if (pf_st_) cudaStreamDestroy(pf_st_);
    if (fl_st_) cudaStreamDestroy(fl_st_);
    if (stream_) cudaStreamDestroy(stream_);
    if (d_hist_) {
        cudaFree(d_hist_);
        d_hist_ = nullptr;
    }
}

bool Session::init(std::string& err) {
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&ra_st_, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&pf_st_, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaStreamCreateWithPriority(&fl_st_, cudaStreamNonBlocking, hi) != cudaSuccess ||
        cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ra_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&gs_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pf_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&fl_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&fl_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (!walk(g_, walk_, err)) return false;
    {   // the runs of visits on each card (one run, the whole walk, on one card)
        std::vector<int> card_of((size_t) g_.n_layers);
        for (int l = 0; l < g_.n_layers; ++l) card_of[(size_t) l] = m_.card_of(l);
        segs_ = split_walk(g_, walk_, card_of);
    }
    if (m_.cards() > 1) {
        Lane& k = lane_[1];
        k.device = m_.card_device(1);
        k.guess_pf = guess_prefetch_fits(k.device);
        cudaSetDevice(k.device);
        bool sok = cudaStreamCreateWithFlags(&k.stream, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaStreamCreateWithFlags(&k.ra_st, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaStreamCreateWithFlags(&k.pf_st, cudaStreamNonBlocking) == cudaSuccess &&
                   cudaStreamCreateWithFlags(&k.fl_st, cudaStreamNonBlocking) == cudaSuccess;
        for (cudaEvent_t* e : {&k.ra_ev, &k.ra_join, &k.gs_ev, &k.pf_ev, &k.pf_join, &k.fl_ev, &k.fl_join, &k.hand, &io_ev1_})
            sok = sok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        cudaSetDevice(m_.device());
        for (cudaEvent_t* e : {&hand0_, &io_ev0_}) sok = sok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        if (!sok) {
            err = "cannot create the second card's streams";
            return false;
        }
    }
    bool ok = true;
    auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
    const int64_t E = g_.n_embd;
    const int call_rows = call_rows_of(m_);
    const int64_t ctx = m_.context();
    {
        auto align256 = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
        size_t need[2] = {0, 0};
        for (const Visit& v : g_.visits) {
            const int c = m_.card_of(v.layer);
            const bool ring = g_.swa[(size_t) v.layer];
            const int64_t cap = visit_cells(ring, (int64_t) g_.window, ctx);
            if (ring) need[c] += 2 * align256((size_t) kKvHeads * (size_t) cap * visit_row_bytes(ring));
            need[c] += 2 * align256((size_t) kConvRing * kKvHeads * kHeadDim * 4);
            need[c] += 2 * align256((size_t) kConvRing * (size_t) E * 4);
        }
        const size_t tally_b = align256((size_t) expert_pairs() * 4) +
                               align256(g_.visits.size() * kAheadExperts * 8) +
                               align256(g_.visits.size() * 4);
        need[0] += tally_b + align256(4 * 32);
        const size_t heat_b = m_.copies() ? align256((size_t) expert_pairs() * 4) +
                                                align256(g_.visits.size() * (size_t) call_rows * g_.n_used * 4) +
                                                align256(g_.visits.size() * 4)
                                          : 0;
        need[0] += heat_b;
        if (lane_[1].stream) need[1] += tally_b;
        // with the KV pool the window rings and convolution rings are a fixed region of the card's pool, mapped while the
        // session holds a conversation (an idle slot costs nothing); the counters stay allocated (cudaMalloc below)
        const size_t rings[2] = {need[0] - (tally_b + align256(4 * 32) + heat_b), need[1] - (lane_[1].stream ? tally_b : 0)};
        for (int c = 0; c < 2; ++c) {
            if (!need[c] || !rings[c]) continue;
            const int dev = c == 0 ? m_.device() : lane_[1].device;
            cudaSetDevice(dev);
            void* slab = pooled_[c].add_fixed(rings[c], err);
            if (!slab) { ok = false; break; }
            arena_rem_[c] = rings[c];
            arena_dev_[c] = dev;
            arena_ptr_[c] = static_cast<uint8_t*>(slab);
        }
        cudaSetDevice(m_.device());
    }
    int max_slot = 0;
    for (const Visit& v : g_.visits) max_slot = std::max(max_slot, v.slot);
    vc_.assign((size_t) max_slot + 1, VisitCache{});
    slot_card_.assign(vc_.size(), 0);
    for (const Visit& v : g_.visits) {
        VisitCache& c = vc_[(size_t) v.slot];
        slot_card_[(size_t) v.slot] = m_.card_of(v.layer);
        cudaSetDevice(m_.card_device(m_.card_of(v.layer)));   // a visit's caches on its layer's card
        c.ring = g_.swa[(size_t) v.layer];
        c.cap = visit_cells(c.ring, (int64_t) g_.window, ctx);
        const size_t bytes = (size_t) kKvHeads * (size_t) c.cap * visit_row_bytes(c.ring);
        if (!c.ring) {   // the range of the whole context reserved, backed from the card's KV pool as the conversation grows
            core::PooledKv& pk = pooled_[slot_card_[(size_t) v.slot]];
            for (int j = 0; j < 2 && ok; ++j)
                if (!((j ? c.v : c.k) = pk.add(bytes / (size_t) c.cap, c.cap, err))) ok = false;
        } else {
            c.k = alloc(bytes, ok);
            c.v = alloc(bytes, ok);
        }
        c.k_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
        c.v_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
        c.a_ring = f((int64_t) kConvRing * E);
        c.m_ring = f((int64_t) kConvRing * E);
    }
    arena_rem_[0] = arena_rem_[1] = 0;   // the counters below are allocated, not pooled
    if (Lane& k = lane_[1]; k.stream) {   // the second card's running counts
        cudaSetDevice(k.device);
        k.ex_tally = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
        k.rec_blobs = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
        k.rec_n = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
        if (ok) cudaMemset(k.ex_tally, 0, (size_t) expert_pairs() * 4);
        if (ok) cudaMemset(k.rec_n, 0, (size_t) g_.visits.size() * 4);
        cudaDeviceSynchronize();
    }
    cudaSetDevice(m_.device());
    ex_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
    if (m_.copies()) {   // the kept rows' lookups that rank the copies (decode_kept)
        heat_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
        win_ids_ = (int32_t*) alloc(g_.visits.size() * (size_t) call_rows * g_.n_used * 4, ok);
        visit_layer_ = (int32_t*) alloc(g_.visits.size() * 4, ok);
        std::vector<int32_t> layer;
        for (const Visit& v : g_.visits) layer.push_back(v.layer);
        if (ok && basalt::core::device_copy(visit_layer_, layer.data(), layer.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
    }
    rec_blobs_ = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
    rec_n_ = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
    pick_ = (int32_t*) alloc(4 * 32, ok);
    draws_.init((int) g_.n_vocab, [this](size_t bytes) {
        bool took = true;
        void* p = alloc(bytes, took);
        if (!took) cudaGetLastError();
        return p;
    });
    if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_h_);
    pick_all_ = (int32_t*) alloc((size_t) kMaxRows * 4, ok);
    if (ok && cudaMallocHost((void**) &pick_all_h_, (size_t) kMaxRows * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(pick_all_h_);
    if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * (2 * call_rows + kSegWords) * 4) != cudaSuccess) ok = false;
    else if (ok) pinned_.push_back(io_h_);
    for (cudaEvent_t& e : stage_ev_)
        if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
    arena_rem_[0] = arena_rem_[1] = 0;
    if (!ok) {
        err = "out of device memory for the session";
        return false;
    }
    // the scratch every session of the model shares: the first session makes it
    sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
    const bool first = !sh_;
    if (!sh_) {
        size_t pulls = 0;   // the most row buffers one crossing takes
        for (const Segment& sg : segs_) pulls = std::max(pulls, sg.pull.size());
        sh_ = std::make_shared<Shared>();
        if (!sh_->init(m_, stream_, (int) pulls, err)) return false;
        sh_->batch.set_slots(m_.sessions());
        m_.shared() = sh_;
    }
    static_cast<Scratch&>(*this) = sh_->x;
    lane_[0] = Lane{m_.device(), &sh_->x, stream_, ra_st_, pf_st_, ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, hand0_, ex_tally_,
                    rec_blobs_, rec_n_};
    lane_[0].win_ids = win_ids_;
    lane_[0].fl_st = fl_st_;
    lane_[0].fl_ev = fl_ev_;
    lane_[0].fl_join = fl_join_;
    for (int c = 0; c < m_.cards(); ++c) {
        lane_[c].fl_blocks = 2 * fill_sms(m_.card_device(c), proj_bytes());
        lane_[c].out_blocks = fill_sms(m_.card_device(c), out_bytes());
    }
    if (first)
        basalt::log::info("basalt inkling2", "projection fill: %d blocks, output projection fill: %d blocks", lane_[0].fl_blocks,
                          lane_[0].out_blocks);
    lane_[0].guess_pf = guess_prefetch_fits(lane_[0].device);
    lane_[1].x = &sh_->x1;
    // (the rings are a pooled region: its pages come zeroed when it is mapped)
    if (ok) cudaMemsetAsync(ex_tally_, 0, (size_t) expert_pairs() * 4, stream_);
    if (ok && heat_tally_) cudaMemsetAsync(heat_tally_, 0, (size_t) expert_pairs() * 4, stream_);
    if (ok) cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session stream failed during initialization";
        return false;
    }
    if (!dspark_.init(m_.dspark(), g_, m_.context(), call_rows, sh_->tap, m_.flags().diag_dump,   // DSPARK HOOKS
                      m_.drafter_int8(), err))
        return false;
    count_backed();
    if (heat_tally_) sh_->heat_sessions.push_back(this);
    return true;
}

// The server's own buffers are in place: the copies' count takes them in, once (InklingModel::settle_start).
model::Result Session::prepare() {
    if (model::Result r = m_.settle_start(); !r.ok()) return r;
    return m_.wedged() ? wedged() : model::Result{};
}

std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::inkling2
