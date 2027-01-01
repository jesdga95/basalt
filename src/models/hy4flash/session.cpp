// src/models/hy4flash/session.cpp - Session construction and card setup, the solo graphs, slot state release, and the card store, load and switch.
#include "models/hy4flash/session_internal.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"

namespace basalt::models::hy4flash {

Session::~Session() {
    const core::OnDevice on(m_.device());
    settle_early();
    ring_join();
    drain_prefetch();
    drain_next_engram();
    std::string e;
    join_moe(e);
    if (joiner_.joinable()) {   // its thread reads the pending layer's tier and streams: stopped before the swap
        {
            std::lock_guard<std::mutex> g(jm_);
            jstop_ = true;
        }
        jcv_.notify_one();
        joiner_.join();
    }
    close_stq_peers();   // the peer's worker thread and buffers end before the card's streams and events go
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // the card-bound products, each on its own card: the chunk buffers
        set_card(c);                              // and ring, the slot state and graphs, the streams and events
        if (copy_) cudaStreamSynchronize(copy_);
        if (stq_dq_stream_) cudaStreamSynchronize(stq_dq_stream_);
        if (ids_st_) cudaStreamSynchronize(ids_st_);
        if (stream_) cudaStreamSynchronize(stream_);
        if (ra_st_) cudaStreamSynchronize(ra_st_);
        ring_close();
        release_kv_stage();
        if (big_.rows) big_.release();
        if (tier_ && tier_->pool()) tier_->pool()->warm_stop();
        release_slot_state();
        for (Stage& b : stage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (Stage& b : stq_stage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventDestroy(h_done_[i]);
        if (ids_ev_) cudaEventDestroy(ids_ev_);
        if (ids_done_) cudaEventDestroy(ids_done_);
        if (eng_ev_) cudaEventDestroy(eng_ev_);
        if (ev_) cudaEventDestroy(ev_);
        if (ra_ev_) cudaEventDestroy(ra_ev_);
        if (copy_) cudaStreamDestroy(copy_);
        if (ids_st_) cudaStreamDestroy(ids_st_);
        if (ra_st_) cudaStreamDestroy(ra_st_);
        if (stq_lt_) cublasLtDestroy(stq_lt_);
        if (stream_) cudaStreamDestroy(stream_);
        sc_.reset();
    }
    set_card(0);
    file_close();
    platform::free_aligned(cpu_act_);
    cpu_act_ = nullptr;
    for (void* p : bufs_) cudaFree(p);
    if (d_hist_) cudaFree(d_hist_);   // the sampler's buffers: card 1's while split (the head card is current at use)
    if (split_ && cs_[1].d_hist) cudaFree(cs_[1].d_hist);
    for (void* p : pinned_) cudaFreeHost(p);
    if (hand_.h[0]) cudaFreeHost(hand_.h[0]);
    if (hand_.h[1]) cudaFreeHost(hand_.h[1]);
    if (rope_pin_) cudaFreeHost(rope_pin_);
    std::vector<void*>& owners = m_.solo_graph_owners();
    owners.erase(std::remove(owners.begin(), owners.end(), (void*) this), owners.end());
}

bool Session::init(std::string& err) {
    const core::OnDevice on(m_.device());
    if (g_.n_used > kMaxUsed) {
        err = "the pack routes " + std::to_string(g_.n_used) + " experts a token, more than the windows hold";
        return false;
    }
    if (g_.idx_dim * 2 % g_.idx_pool != 0) {
        err = "the indexer's pooled keys do not divide into positions";
        return false;
    }
    split_ = m_.cards() > 1;
    cut_ = m_.split_at();
    draws_.init((int) g_.n_vocab, [this](size_t bytes) -> void* {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        bufs_.push_back(v);
        return v;
    });
    // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second builds
    // card 1's, and the session is back on card 0 when they are done.
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        if (c) set_card(c);
        if (!init_card(c, err)) return false;
    }
    set_card(0);
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {   // the slots made once the tier is placed share it from the start
        if (!m_.shared_tier(c).tier) continue;
        ToCard tc(*this, c);
        if (!ensure_tier(err)) return false;
    }
    return true;
}

// One card's own state: its streams and events, the head card's window products, the rotary table, the forward
// scratch, the mapped staging, and the caches of the layers it runs.
bool Session::init_card(int card, std::string& err) {
    const int head = m_.head_card();
    tier_lo_c_ = m_.tier_lo(card);
    tier_n_c_ = m_.tier_layers(card);
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithFlags(&ra_st_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (card == 1) mmq1_ = std::make_unique<basalt::prefill::mmq::Context>();   // bound to the card that is current
    mmq_ = card == 1 ? mmq1_.get() : &mmq0_;
    const int64_t E = g_.n_embd, ctx = m_.context();
    (void) E;
    int max_heads = 0;
    for (int h : g_.heads) max_heads = std::max(max_heads, h);
    bool ok = true;
    auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
    auto pin = [&](size_t n) {
        void* p = nullptr;
        if (cudaMallocHost(&p, n * 4) != cudaSuccess) ok = false;
        else pinned_.push_back(p);
        return (float*) p;
    };
    if (card == head) fin_ = f(kMaxWindow * E);
    ra_mark_ = (uint32_t*) alloc(8, ok);
    if (ra_mark_) cudaMemset(ra_mark_, 0, 8);
    cells_stride_ = g_.idx_top_k + 2 * g_.idx_pool;
    max_heads_ = max_heads;
    if (card == head) {
        pick_ = (int32_t*) alloc(4 * 32, ok);
        pick_h_ = (int32_t*) pin(kMaxWindow);
    }
    stride_ = m_.expert_stride();
    for (Stage& b : stage_)
        if (cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) ok = false;
    int lo_prio = 0, hi_prio = 0;
    cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    if (cudaStreamCreateWithPriority(&ids_st_, cudaStreamNonBlocking, hi_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&ids_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ids_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&h_done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&h_done_[1], cudaEventDisableTiming) != cudaSuccess)
        ok = false;
    if (m_.has_stq_layers())
        for (Stage& b : stq_stage_)
            if (cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess) ok = false;
    if (ok && m_.has_stq_layers() && !m_.all_stq_pair1() && cublasLtCreate(&stq_lt_) != CUBLAS_STATUS_SUCCESS) {
        stq_lt_ = nullptr;
        err = "cannot create the cuBLASLt handle";
        return false;
    }
    // the forward scratch: the first session of a card allocates it, the rest share it
    if (ok) {
        std::shared_ptr<void>& slot = m_.forward_scratch(card);
        if (!slot) {
            auto sc = std::make_shared<Scratch>();
            sc->device = m_.card_device(card);
            if (!build_scratch(*sc, err)) return false;
            slot = sc;
        }
        sc_ = std::static_pointer_cast<Scratch>(slot);
        adopt(*sc_);
    }
    if (card == 0) {
        cache_.assign((size_t) g_.n_layers, nullptr);
        ival_.assign((size_t) g_.n_layers, nullptr);
        igate_.assign((size_t) g_.n_layers, nullptr);
        ipool_.assign((size_t) g_.n_layers, nullptr);
    }
    // the conversation's memory on this card, from its KV pool (continuous.md): each sparse layer's latent rows and pooled
    // keys over the whole context, backed as the conversation grows, and the slot's state (the window layers' rings, the
    // indexer's rows of the last positions, on the head card its logits) as one region backed with its first position
    core::PooledKv& pk = pk_[(size_t) card];
    for (int l = 0; ok && l < g_.n_layers; ++l) {
        if (m_.card_of(l) != card || g_.swa[(size_t) l]) continue;
        cache_[(size_t) l] = (uint8_t*) pk.add((uint64_t) sparse_row_bytes(), ctx, err, m_.kv_host_vmm());
        ipool_[(size_t) l] = (uint16_t*) pk.add(pool_cell(), ctx, err, false);
        if (!cache_[(size_t) l] || !ipool_[(size_t) l]) return false;
    }
    {
        const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
        const uint64_t logits_b = card == head ? aligned((uint64_t) kMaxWindow * g_.n_vocab * 4) : 0;
        uint8_t* at = (uint8_t*) pk.add_fixed(m_.slot_fixed_bytes(card), err);
        if (!at) return false;
        for (int l = 0; l < g_.n_layers; ++l) {
            if (m_.card_of(l) != card) continue;
            if (g_.swa[(size_t) l]) {
                cache_[(size_t) l] = at;
                at += aligned(ring_bytes());
            } else {
                ival_[(size_t) l] = (float*) at;
                igate_[(size_t) l] = (float*) (at + aligned(raw_bytes()));
                at += 2 * aligned(raw_bytes());
            }
        }
        if (card == head) {
            logits_ = (float*) at;
            lp_ = (float*) (at + logits_b);
        }
    }
    if (!ok) {
        err = "out of device memory for the session";
        return false;
    }
    use(sc_->dec);
    return true;
}

model::Result Session::prepare() {
    const core::OnDevice on(m_.device());
    std::string e;
    const int ncards = split_ ? 2 : 1;
    // Allocate small pinned staging (h_x, h_rows) for every card before any card's ExpertTier pins host RAM.
    for (int c = 0; c < ncards; ++c) {
        set_card(c);
        if (!ensure_tier_staging(e)) { set_card(0); return {model::Status::Error, "hy4flash: " + e}; }
    }
    if (ncards > 1) {
        std::vector<int> open_cards;
        std::vector<std::shared_ptr<core::ExpertTier>> built;
        std::vector<core::ExpertTier::SplitStage> stages;
        for (int c = 0; c < ncards; ++c) {
            if (m_.shared_tier(c).tier) continue;
            open_cards.push_back(c);
            built.push_back(std::make_shared<core::ExpertTier>(m_.tier_spec(c)));
            stages.push_back({built.back().get(), tier_reserve(), m_.shared_tier(c).h_rows, m_.card_device(c)});
        }
        if (!stages.empty()) {
            core::LoadPlan* reads = m_.planning();
            if (reads == nullptr) {
                set_card(0);
                return {model::Status::Error, "hy4flash: the expert tier opens only while the model starts"};
            }
            core::PeerExperts::set_capacity((int64_t) m_.batch_rows() * g_.n_used);
            if (!core::ExpertTier::open_split(stages, *reads, e)) {
                set_card(0);
                return {model::Status::Error, "hy4flash: " + e};
            }
            for (size_t i = 0; i < open_cards.size(); ++i) m_.shared_tier(open_cards[i]).tier = std::move(built[i]);
            if (auto* pool = m_.shared_tier(open_cards[0]).tier->pool(); pool && pool->groups() == 0)
                pool->split_by_groups(platform::cpu_l3_groups(/*respect_affinity=*/true));
        }
    }
    for (int c = 0; c < ncards; ++c) {
        set_card(c);
        if (!ensure_tier(e)) { set_card(0); return {model::Status::Error, "hy4flash: " + e}; }
    }
    set_card(0);
    // what a slot's drafter takes, for the pool's count: one made and given back
    if (m_.dfly() && m_.drafter_bytes() == 0) {
        if (m_.drafter_offloaded()) m_.take_drafter_offload_reserve();
        ToCard hc(*this, m_.head_card());
        size_t free0 = 0, free1 = 0, total = 0;
        cudaDeviceSynchronize();
        basalt::core::gpu_mem_info(&free0, &total);
        if (!drafter_init(e)) { set_card(0); return {model::Status::Error, "hy4flash: " + e}; }
        cudaDeviceSynchronize();
        basalt::core::gpu_mem_info(&free1, &total);
        m_.drafter_bytes() = free0 > free1 ? free0 - free1 : 0;
        dfly_.release();
        if (m_.drafter_offloaded())
            basalt::log::info("basalt hy4flash",
                              "a slot's drafter takes %.0f MiB of gather scratch on GPU %d; its runner scratch is reserved on GPU %d",
                              (double) m_.drafter_bytes() / 1048576.0, m_.card_device(m_.head_card()), m_.drafter_device());
        else
            basalt::log::info("basalt hy4flash", "a slot's drafter takes %.0f MiB, its rings %.0f MiB",
                              (double) m_.drafter_bytes() / 1048576.0, (double) running_bytes() / 1048576.0);
    }
    set_card(0);
    return {};
}

void Hy4Model::take_drafter_offload_reserve() {
    if (drafter_offload_reserve_.empty()) return;
    const int dev = drafter_device();
    const core::OnDevice on(dev >= 0 ? dev : device_);
    cudaFree(drafter_offload_reserve_.back());
    drafter_offload_reserve_.pop_back();
}

bool Session::drafter_init(std::string& e) {
    if (!dfly_.init(m_.dfly(), (int) (g_.idx_top_k + g_.idx_pool), m_.context(),
                    [this](int32_t t, float* o) { return m_.embedding_row(t, o); }, m_.diag_dump(), m_.cache_format(), e))
        return false;
    dfly_.on_row([this](int j, int32_t tok) { early_draft_row(j, tok); });
    return true;
}

// ---- the slot (continuous.md): its pooled memory backs with its first position and goes back with its last; the
// drafter's own buffers are made as it starts and given back with it (counted in the head card's pool meanwhile)
bool Session::ensure_slot_active(std::string& err) {
    if (active_state_) return true;
    if (!ensure_positions(std::max<int64_t>(backed_, 1), err)) return false;
    const int ncards = split_ ? 2 : 1;
    for (int c = 0; c < ncards; ++c) {
        ToCard tc(*this, c);
        if (!ensure_tier_staging(err)) return false;
    }
    for (int c = 0; c < ncards; ++c) {
        ToCard tc(*this, c);
        if (!ensure_tier(err)) return false;
    }
    if (m_.dfly()) {
        ToCard hc(*this, m_.head_card());   // the drafter runs where the head and the logits do, on its card
        if (m_.drafter_offloaded()) m_.take_drafter_offload_reserve();
        bool lent = false;
        for (int attempt = 0;; ++attempt) {
            std::string e;
            if (drafter_init(e)) break;
            dfly_.release();
            if (!tier_ || attempt == 2) {
                if (lent && tier_) { std::string r; tier_->reclaim(r); }
                err = e.empty() ? "out of device memory for the drafter" : e;
                return false;
            }
            core::window_sync::host_sync(stream_);   // inside a decode window the wait is the window's gpu_wait; elsewhere (prefill, restore, init) it is side time
            if (attempt == 0) tier_->shrink();
            else { tier_->lend_all(); lent = true; }
        }
        if (lent && tier_) {
            std::string r;
            if (!tier_->reclaim(r)) basalt::log::warn("basalt hy4flash", "a slot's drafter took expert slots: %s", r.c_str());
        }
    }
    active_state_ = true;
    return true;
}

// The slot's conversation left the card: its drafter and the graphs of its own windows go (they read its caches).
void Session::release_slot_state() {
    drop_solo_graphs();
    if (m_.dfly()) {
        ToCard hc(*this, m_.head_card());
        if (stream_) cudaStreamSynchronize(stream_);
        dfly_.release();
    }
    active_state_ = false;
}

void Session::drop_solo_graphs() {
    if (gx_.empty()) return;
    struct EndCall { Session& s; int was; ~EndCall() { s.set_card(was); } } end_call{*this, card_};
    for (int c = 0; c < (split_ ? 2 : 1); ++c) {
        set_card(c);
        if (stream_) cudaStreamSynchronize(stream_);
        // a graph belongs to the context of the card whose layer it replays: destroy each on its own card
        for (size_t i = 0; i < gx_.size(); ++i)
            if (gx_[i] && (!split_ || m_.card_of((int) ((i % ((size_t) g_.n_layers * 3)) / 3)) == c)) {
                cudaGraphExecDestroy(gx_[i]);
                gx_[i] = nullptr;
            }
    }
    gx_.clear();
    std::vector<void*>& owners = m_.solo_graph_owners();
    owners.erase(std::remove(owners.begin(), owners.end(), (void*) this), owners.end());
}

void Session::own_solo_graphs() {
    std::vector<void*>& owners = m_.solo_graph_owners();
    const auto it = std::find(owners.begin(), owners.end(), (void*) this);
    if (it != owners.end()) {
        owners.erase(it);
        owners.push_back(this);
        return;
    }
    while (owners.size() >= kSoloGraphOwners) static_cast<Session*>(owners.front())->drop_solo_graphs();
    owners.push_back(this);
}

void Session::store_card(CardState& a) {
    a.stream = stream_; a.copy = copy_; a.ids_st = ids_st_; a.ra_st = ra_st_;
    a.ev = ev_; a.eng_ev = eng_ev_; a.ra_ev = ra_ev_; a.ids_ev = ids_ev_; a.ids_done = ids_done_;
    a.h_done[0] = h_done_[0]; a.h_done[1] = h_done_[1];
    a.stq_lt = stq_lt_; a.stq_stage_seq = stq_stage_seq_; a.stq_dq_seq = stq_dq_seq_;
    a.ra_mark = ra_mark_; a.rope_dev = rope_dev_;
    a.fin = fin_; a.logits = logits_; a.lp = lp_; a.pick = pick_; a.pick_h = pick_h_;
    a.h_x = h_x_; a.h_rows = h_rows_; a.d_x = d_x_; a.d_rows = d_rows_;
    a.d_hist = d_hist_; a.d_hist_len = d_hist_len_;
    a.mmq = mmq_; a.lossy = lossy_; a.lent = lent_; a.tier_lo = tier_lo_c_; a.tier_n = tier_n_c_;
    std::swap(a.sc, sc_); std::swap(a.tier, tier_); std::swap(a.away, away_); std::swap(a.big, big_);
    for (int i = 0; i < 2; ++i) std::swap(a.stage[i], stage_[i]);
    for (int i = 0; i < 2; ++i) std::swap(a.stq_stage[i], stq_stage_[i]);
    for (int i = 0; i < 2; ++i) {
        std::swap(a.ring_pos[i], ring_pos_[i]);
        std::swap(a.ring_copied[i], ring_copied_[i]);
        std::swap(a.ring_done[i], ring_done_[i]);
        std::swap(a.ring_layer[i], ring_layer_[i]);
        std::swap(a.ring_ok[i], ring_ok_[i]);
    }
    std::swap(a.ring, ring_); std::swap(a.ring_cap, ring_cap_);
}

void Session::load_card(CardState& b) {
    stream_ = b.stream; copy_ = b.copy; ids_st_ = b.ids_st; ra_st_ = b.ra_st;
    ev_ = b.ev; eng_ev_ = b.eng_ev; ra_ev_ = b.ra_ev; ids_ev_ = b.ids_ev; ids_done_ = b.ids_done;
    h_done_[0] = b.h_done[0]; h_done_[1] = b.h_done[1];
    stq_lt_ = b.stq_lt; stq_stage_seq_ = b.stq_stage_seq; stq_dq_seq_ = b.stq_dq_seq;
    ra_mark_ = b.ra_mark; rope_dev_ = b.rope_dev;
    fin_ = b.fin; logits_ = b.logits; lp_ = b.lp; pick_ = b.pick; pick_h_ = b.pick_h;
    h_x_ = b.h_x; h_rows_ = b.h_rows; d_x_ = b.d_x; d_rows_ = b.d_rows;
    d_hist_ = b.d_hist; d_hist_len_ = b.d_hist_len;
    mmq_ = b.mmq; lossy_ = b.lossy; lent_ = b.lent; tier_lo_c_ = b.tier_lo; tier_n_c_ = b.tier_n;
    std::swap(b.sc, sc_); std::swap(b.tier, tier_); std::swap(b.away, away_); std::swap(b.big, big_);
    for (int i = 0; i < 2; ++i) std::swap(b.stage[i], stage_[i]);
    for (int i = 0; i < 2; ++i) std::swap(b.stq_stage[i], stq_stage_[i]);
    for (int i = 0; i < 2; ++i) {
        std::swap(b.ring_pos[i], ring_pos_[i]);
        std::swap(b.ring_copied[i], ring_copied_[i]);
        std::swap(b.ring_done[i], ring_done_[i]);
        std::swap(b.ring_layer[i], ring_layer_[i]);
        std::swap(b.ring_ok[i], ring_ok_[i]);
    }
    std::swap(b.ring, ring_); std::swap(b.ring_cap, ring_cap_);
    if (sc_) adopt(*sc_);
    if (big_bufs_ && big_.rows) use(big_);
    else if (sc_) use(wide_bufs_ && sc_->wide.rows ? sc_->wide : sc_->dec);
}

void Session::set_card(int to) {
    if (!split_) return;
    if (to == card_) { cudaSetDevice(m_.card_device(to)); return; }
    store_card(cs_[(size_t) card_]);
    load_card(cs_[(size_t) to]);
    card_ = to;
    cudaSetDevice(m_.card_device(to));
}

std::unique_ptr<model::ModelSession> make_session(Hy4Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

uint64_t Hy4Model::cache_row_bytes() const { return kv_row_bytes(cache_format()); }

uint64_t Hy4Model::ring_bytes() const { return (uint64_t) (pack_.geo.window + kSwaStep) * kRowWidth * (cache_f32() ? 4 : 2); }

uint64_t Hy4Model::raw_bytes() const { return (uint64_t) kRawRing * pack_.geo.idx_dim * 4; }

uint64_t Hy4Model::slot_buffer_bytes(int card) const {
    const auto take = [](uint64_t b) { return core::cuda_malloc_bytes(std::max<uint64_t>(b, 16)); };   // core::device_take
    const bool head = card == head_card();
    return take(8) + (head ? take((uint64_t) kMaxWindow * pack().geo.n_embd * 4) + take(4 * 32) : 0);   // ra_mark_; fin_, pick_
}

uint64_t Hy4Model::slot_fixed_bytes(int card) const {
    const Geometry& g = pack_.geo;
    const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
    uint64_t bytes = 0;
    for (int l = 0; l < g.n_layers; ++l)
        if (card_of(l) == card) bytes += g.swa[(size_t) l] ? aligned(ring_bytes()) : 2 * aligned(raw_bytes());
    if (card == head_card())
        bytes += aligned((uint64_t) kMaxWindow * g.n_vocab * 4) +
                 aligned(((uint64_t) bk::row_logprobs_scratch_floats(kMaxWindow, (int) g.n_vocab) + (uint64_t) kMaxWindow * (bk::kLogprobStride + 1)) * 4);
    return bytes;
}

core::KvFloorShape Hy4Model::kv_floor_shape(int card) const {
    const Geometry& g = pack_.geo;
    const uint64_t gran = core::vmm::supported() ? core::vmm::granularity() : 0;
    const uint64_t fixed = slot_fixed_bytes(card), row = cache_row_bytes(), key = pool_key_bytes();
    int sparse = 0;   // the card's sparse layers: each a latent cache and a pooled-key cache over the whole context
    for (int l = 0; l < g.n_layers; ++l) sparse += card_of(l) == card && !g.swa[(size_t) l];
    const int64_t ctx = context();
    core::KvFloorShape s;
    s.label = cards() > 1 ? "CUDA" + std::to_string(card_device(card)) : std::string();
    s.plan.slots = sessions();
    s.plan.context = ctx;
    const bool host_vmm = kv_host_vmm_;
    s.plan.conv = [=](int64_t p) {
        const uint64_t q = (uint64_t) std::min(p, ctx);
        const uint64_t latent = host_vmm ? 0 : core::kv_pages(q * row, gran);
        return core::kv_pages(fixed, gran) + (uint64_t) sparse * (latent + core::kv_pages(q * key, gran));
    };
    s.after = core::ExpertTier::least_free(tier_spec(card), expert_tier_reserve());   // the tier's staging is pinned host memory
    return s;
}

}  // namespace basalt::models::hy4flash
