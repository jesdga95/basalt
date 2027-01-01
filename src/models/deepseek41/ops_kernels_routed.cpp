// src/models/deepseek41/ops_kernels_routed.cpp - KernelOps routed and shared experts: window lookup, id waits and the shared-expert graphs.
#include "models/deepseek41/ops_kernels_internal.hpp"
#include "basalt/core/lab_clock.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::deepseek41 {

// The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
// over every row that routed to it, the CPU does the same for the rest.
bool KernelOps::routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                          std::string& err) {
    // (choices that an earlier layer left behind are found by a sync of the stream, which a planned window must not do: its own word is not up yet)
    if (plan_ids_ != nullptr && shared_out != nullptr && !sc_->ids_read && !m_.pack().experts[(size_t) il].has_per_expert()) return planned_window(il, T, w, out, shared_out, stream, err);
    const kernels::GroupedTokens tokens(T);
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (T > m_.batch_rows() || T * K > kLookupK) {
        err = "deepseek41: decode window exceeds expert lookup capacity";
        return false;
    }
    const int n = g_.n_embd;
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? (const void*) staged_x_ : ex_xq_;
    if (layer_is_exl3(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const bool ed_active = touched(il, At::ExpertDown);
    cudaStream_t st = (cudaStream_t) stream;
    settle();
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    const bool ahead = !peer && !ed_active;   // lab: nothing reads this layer's ids once they are looked up (an adapter's steps on the processor do): the next layer's head may write its own
    PeerArm armed;
    if (peer) {
        (void) cudaStreamQuery(st);
        if (!peer->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    if (peer && !ed_active) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
        armed.peer = peer;
    }
    auto& lab = lab::Clock::get();
    if (il == 0) lab.window(T);
    auto lap = lab::Clock::C::now();
    await_ids(st, T * K);
    if (tier_ && tier_->learning()) take_wants(T), lab_quiet(il);
    lab.lap(lab::kIds, lap);
    take_choices(T);
    // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
    int32_t uniq[core::ExpertTier::kMaxK];
    int nu = 0;
    int uidx[kLookupK];   // [t * K + k] -> index in uniq
    int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_[t * K + k];
            int u = 0;
            while (u < nu && uniq[u] != e) ++u;
            if (u == nu) uniq[nu++] = e;
            uidx[t * K + k] = u;
            if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
        }
    for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
    {
        int fill[core::ExpertTier::kMaxK];
        std::copy(start, start + nu, fill);
        for (int r = 0; r < T * K; ++r) {
            if (h_ids_[r] == -1) continue;
            const int j = fill[uidx[r]]++;
            tok[j] = r / K;
            row[j] = r;
        }
    }
    if (ahead) {   // the next layer's head may write its own from here on
        for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
        sc_->ids_read = false;
    }
    core::ExpertTier::Lookup lk;
    if (ghost_) gh_t0_ = std::chrono::steady_clock::now();
    if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
    const int n_fetched = tier_->fetch_rows(tl, lk, start);
    bool cpu = false, reading = false, on_peer = false;
    for (int i = 0; i < nu; ++i) {
        reading = reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    for (int i = 0; i < nu; ++i) {
        const bool now = !lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i];
        cpu = cpu || now;
        lab::Clock::get().now_ += now;
    }
    const bool p2p_direct = peer != nullptr && !ed_active && peer->p2p_output();
    const bool p2p_join = p2p_direct && peer->p2p_signal() && on_peer && !cpu && !reading;
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer && !ed_active) {
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(tl, h_ids_, kind, err, peer_seq)) return false;
    } else if (peer && ed_active && on_peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        peer->adapt({m_.adapters()->slots(place_of(il, At::ExpertDown), peer->device()),
                     m_.adapters()->stride(), h_ad_rows_});
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < T * K; ++r) kind[r] = lk.peer[uidx[r]] ? 2 : 0;
        if (!peer->launch_layout(tl, limited, h_x_, h_ids_, T, K, kind, err, h_rows_)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    kernels::cpu::ExpertPool::AfterDown cpu_adapt;
    if (ed_active && (cpu || reading)) {
        const int ed_place = place_of(il, At::ExpertDown);
        const adapter::Place& ed_desc = m_.adapters()->places().list[(size_t) ed_place];
        cpu_adapt = [&, ed_place](const kernels::cpu::ExpertJobMulti& job, int t, const float* h) {
            const int64_t r = (job.out[t] - h_rows_) / n;
            const int ad = h_ad_rows_[r / K];
            if (const adapter::Factors* f = m_.adapters()->host(ed_place, ad))
                adapter::add_expert(*f, ed_desc, h_ids_[r], h, job.out[t]);
        };
    }
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_, false, cpu_adapt ? &cpu_adapt : nullptr);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed.
    // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne)]. ptr starts at offset 0 (8-byte
    // aligned by dev_plan's 256-byte alignment).
    const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                 int ne) {
        constexpr size_t kMaxCompactWords = 3 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxCompactWords * 4 <= kPlanSlotBytes, "packed window plan fits plan slot");
        uint32_t words[kMaxCompactWords];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int total_words = off_tok + ne;
        std::memcpy(words, pl.ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, pl.start, (size_t) (ng + 1) * sizeof(int32_t));
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, pl.dst, (size_t) ne * sizeof(int32_t));
        std::memcpy(words + off_tok, pl.tok, (size_t) ne * sizeof(int32_t));
        put_words(words, dev_plan, total_words, stream);
        auto* dp = static_cast<uint32_t*>(dev_plan);
        kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il],
                                               reinterpret_cast<const unsigned long long*>(dp),
                                               reinterpret_cast<const int32_t*>(dp + off_start),
                                               reinterpret_cast<const int32_t*>(dp + off_ng),
                                               reinterpret_cast<const int32_t*>(dp + off_dst),
                                               reinterpret_cast<const int32_t*>(dp + off_tok), ng, ne, act_buf, ex_scr_,
                                               ex_rows_, stream);
        if (ed_active)
            adapt_routed_gpu(il, T, lay, false, reinterpret_cast<const unsigned long long*>(dp),
                             reinterpret_cast<const int32_t*>(dp + off_start),
                             reinterpret_cast<const int32_t*>(dp + off_ng),
                             reinterpret_cast<const int32_t*>(dp + off_dst), nullptr, ne, stream);
    };
    // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
    // `mask` (of the lookup's experts) narrows a dispatch to the file reads that just landed; null: all of them.
    const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base, const bool* mask = nullptr) -> bool {
        unsigned long long ptr[core::ExpertTier::kMaxK];
        int32_t gstart[core::ExpertTier::kMaxK + 1];
        int32_t dst[kLookupK], tok_i[kLookupK];
        uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
        int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
        size_t up_off_of[core::ExpertTier::kMaxK];
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched || (mask && !mask[i])) continue;
            const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
            const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
            dn_off[ng] = (uint32_t) lb.down_off;
            gu_t_of[ng] = gt;
            d_t_of[ng] = dt;
            up_off_of[ng] = lb.up_off;
            for (int j = start[i]; j < start[i + 1]; ++j) {
                dst[ne] = row[j];
                tok_i[ne] = tok[j];
                ++ne;
            }
            ++ng;
        }
        if (ng == 0) return true;
        gstart[ng] = ne;
        int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
        constexpr int kMaxRateBuckets = kernels::cpu::kExl3MaxRateBuckets;
        kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                    return false;
                }
                const int t = gu_t_of[g0];
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
            }
            if (!ddone[g0]) {
                if (n_d >= kMaxRateBuckets) {
                    err = "deepseek41: too many distinct STQ down rates in decode window";
                    return false;
                }
                const int t = d_t_of[g0];
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
        static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
        uint32_t words[kMaxV8Words];
        const int off_start = 2 * ng;
        const int off_ng = off_start + ng + 1;
        const int off_dst = off_ng + 1;
        const int off_tok = off_dst + ne;
        const int off_vec = off_tok + ne;
        const int off_dn = off_vec + ng;
        const int off_gui = off_dn + ng;
        const int off_di = off_gui + ng;
        const int total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        std::memcpy(words + off_dst, dst, (size_t) ne * 4);
        std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words(words, dev_plan_base, total_words, stream);
        auto* dp = (uint32_t*) dev_plan_base;
        kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                        ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
        if (ed_active)
            adapt_routed_gpu(il, T, L, true, (const unsigned long long*) dp,
                             (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                             (const int32_t*) (dp + off_dst), dp + off_vec, ne, stream);
        return true;
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base, const bool* mask = nullptr) -> bool {
        if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base, mask);
        bool done[core::ExpertTier::kMaxK] = {};
        int bucket = 0;
        for (int i0 = 0; i0 < nu; ++i0) {
            if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched || (mask && !mask[i0])) continue;
            const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
            WindowPlan pl{};
            int ng = 0, ne = 0;
            for (int i = i0; i < nu; ++i) {
                if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched || (mask && !mask[i])) continue;
                if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                done[i] = true;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
            gpu_share_L(lb, pl, slot_dev, ng, ne);
            ++bucket;
        }
        return true;
    };
    if (per_expert) {
        if (!dispatch_v8(false, ex_plan_)) {
            if (n_fetched) tier_->release_fetch(st);
            return false;
        }
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            const bool ok = dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
            if (!ok) return false;
        }
    } else {
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            if (!tier_->await_fetch(st, err)) return false;
            gpu_share_L(L, plan, ex_plan2_, ng, entries);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !ed_active && !peer->run_fetched(err)) return false;
    // Where landed file reads can still go to the card, its stream must not wait for the host before they are queued: the
    // sum then follows the last row instead.
    const bool stage_ssd = reading && !peer && !ed_active && tier_->can_stage_ssd_reads(tl);
    if (reading && ghost_ && ghost_->run && ahead && !stage_ssd && !per_expert && !n_fetched && T <= kMaxT) {   // lab: as in routed_run
        if (!ghost_buffers(err)) return false;
        WindowRowPtrs part{};
        for (int r = 0; r < T * K; ++r) {
            const int u = uidx[r];
            part.p[r] = lk.dev[u] ? ex_rows_ + (size_t) r * n : lk.dropped[u] || lk.reading[u] ? gh_zero_ : d_rows_ + (size_t) r * n;
        }
        if (cpu) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_window(part, w, T, K, n, out, stream, shared_out);
        ghost_keep(il, T, w, out, stream);
        std::copy(h_x_, h_x_ + (size_t) T * n, gh_x_.begin());
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            if (!fn(ctx)) return false;
        }
        lab.lap(lab::kLaunch, lap);
        if (cpu) join.now();
        jw.raise();
        lab.lap(lab::kCpu, lap);
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        if (!ghost_wait(il, T, lk, start, tok, row, err)) return false;
        lap = lab::Clock::C::now();
        ghost_back(il, T, stream);
        WindowRowPtrs rest{};
        for (int r = 0; r < T * K; ++r) rest.p[r] = lk.reading[uidx[r]] ? d_rows_ + (size_t) r * n : gh_zero_;
        weighted_sum_window(rest, gh_w_, T, K, n, out, stream, gh_sum_);
        keep_books(tl, T, lk, uniq, nu, true, 2 + T, st);
        lab.lap(lab::kRest, lap);
        return true;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    WindowRowPtrs rp{};
    for (int r = 0; r < T * K; ++r)
        rp.p[r] = (lk.dev[uidx[r]] || (p2p_direct && lk.peer[uidx[r]]))
                      ? ex_rows_ + (size_t) r * n
                      : lk.dropped[uidx[r]] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
    if (stage_ssd) {
        (void) cudaStreamQuery(st);   // the hits and the shared expert run while the reads land
    } else {
        if (p2p_join) {
            kernels::wait_word(d_peer_join_, peer_seq, stream);
        } else if (cpu || reading || on_peer) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
        if (!reading && ahead) next_head(tl, cpu, st);
    }
    // Run any deferred host overlap work while GPU, peer, and CPU experts are all executing concurrently.
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    if (sc_->h_early) ask_early(il, T);
    lab.lap(lab::kLaunch, lap);
    if (stage_ssd) {
        // the landed reads the card takes: a plan of their own each time, and their rows read from the card
        const auto dispatch_ssd_gpu = [&](const int* gidx, int ng_in, cudaEvent_t ready, std::string& derr) -> bool {
            if (const cudaError_t ce = cudaStreamWaitEvent(st, ready, 0); ce != cudaSuccess) {
                derr = std::string("deepseek41: waiting for landed file experts: ") + cudaGetErrorString(ce);
                return false;
            }
            bool mask[core::ExpertTier::kMaxK] = {};
            for (int g = 0; g < ng_in; ++g) {
                const int i = gidx[g];
                mask[i] = true;
                for (int j = start[i]; j < start[i + 1]; ++j) rp.p[row[j]] = ex_rows_ + (size_t) row[j] * n;
            }
            if (per_expert) return dispatch_v8(true, ex_plan2_, mask);
            WindowPlan pl;
            int ne = 0;
            for (int g = 0; g < ng_in; ++g) {
                const int i = gidx[g];
                pl.ptr[g] = (unsigned long long) lk.dev[i];
                pl.start[g] = ne;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    pl.dst[ne] = row[j];
                    pl.tok[ne] = tok[j];
                    ++ne;
                }
            }
            pl.start[ng_in] = ne;
            pl.ng[0] = ng_in;
            gpu_share_L(L, pl, ex_plan2_, ng_in, ne);
            return true;
        };
        if (!tier_->finish_reading_hybrid(tl, h_x_, lk, start, tok, row, h_rows_, st, dispatch_ssd_gpu, err)) return false;
        join.now();   // the share it started ended in there
        weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);   // every host row stands: no word to wait for
    } else {
        // the CPU's share ran while the GPU works; its rows land in their rows
        if (cpu) join.now();
        if (sc_->h_early) tier_->warm_start(card_ & 1);   // lab
        lab.lap(lab::kCpu, lap);
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        if (reading) {
            if (!tier_->run_reading_cpu(tl, h_x_, lk, start, tok, row, h_rows_, err, cpu_adapt ? &cpu_adapt : nullptr))
                return false;
        }
    }
    lap = lab::Clock::C::now();   // the reads count their own time
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while both cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer stream before reusing staging or slots.
    const bool defer_peer_finish =
        p2p_join && shared_out != nullptr && il + 1 < g_.n_layers && tier_->peer_for(tl + 1) == peer;
    if (!defer_peer_finish && peer && (!ed_active || on_peer) && !peer->finish(nullptr, err)) return false;
    jw.raise();
    keep_books(tl, T, lk, uniq, nu, cpu || reading, 2 + T, st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
    if (!ahead) {
        for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
        sc_->ids_read = false;
    }
    lab.lap(lab::kRest, lap);
    return overlap_ok;
}

// Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
// A launch that failed never writes them.
// `blocked` (lab): the stream stands behind a word this thread has yet to raise, so it must not be waited for: false when the ids do not come.
bool KernelOps::await_ids(cudaStream_t st, int n_ids, bool blocked) {
    if (sc_->ids_read) {   // a layer that failed left its ids behind
        if (blocked) return false;
        core::window_sync::host_sync(st);
        return true;
    }
    sc_->ids_read = true;
    (void) cudaStreamQuery(st);   // submit the publish before polling its host word
    constexpr int kSpins = 1 << 22;
    int rounds = 0;
    const volatile int32_t* ids = h_ids_;
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < kSpins; ++s) {
            bool all = true;
            for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
            if (all) {
                std::atomic_thread_fence(std::memory_order_acquire);
                return true;
            }
            platform::cpu_relax();
            if (blocked && s == kSpins - 1) {   // go on while the stream is well
                if (++rounds > 200 || cudaStreamQuery(st) != cudaErrorNotReady) return false;
                s = 0;
            }
        }
    }
    core::window_sync::host_sync(st);
    return true;
}

// With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
bool KernelOps::routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                std::string& err, const float* x) {
    const kernels::GroupedTokens tokens(1);
    const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const int K = g_.n_used;
    if (K > kMaxK) {
        err = "deepseek41: routed expert count exceeds single-token decode capacity";
        return false;
    }
    const bool per_expert = el.has_per_expert();
    const void* act_buf = layer_is_exl3(el) ? (const void*) (x ? x : staged_x_) : ex_xq_;
    if (layer_is_exl3(el) && !act_buf) {
        err = "deepseek41: routed experts called without staged activations";
        return false;
    }
    const kernels::NativeExpertLayout L =
        per_expert ? kernels::NativeExpertLayout{}
                   : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
    if (!per_expert && L.bytes != el.blob_bytes) {
        err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
        return false;
    }
    const bool ed_active = touched(il, At::ExpertDown);
    cudaStream_t st = (cudaStream_t) stream;
    settle();
    // Submit pending copies before arming the next share. Flush the primary stream first so a deferred peer wait
    // overlaps the already-queued head graph of this layer.
    core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
    const bool ahead = !peer && !ed_active;   // lab: as in the window
    PeerArm armed;
    if (peer) {
        (void) cudaStreamQuery(st);
        if (!peer->prepare_for_copy_pump(err)) return false;
    }
    tier_->pump(tl, 0);
    if (peer && !ed_active) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
        armed.peer = peer;
    }
    auto& lab = lab::Clock::get();
    if (il == 0) lab.window(1);
    auto lap = lab::Clock::C::now();
    if (shared_out) {
        await_ids(st, K);
        if (tier_ && tier_->learning()) take_wants(1), lab_quiet(il);
    } else {
        core::window_sync::host_sync(st);
    }
    lab.lap(lab::kIds, lap);
    take_choices(1);
    core::ExpertTier::Lookup lk;
    if (ghost_) gh_t0_ = std::chrono::steady_clock::now();
    if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
    if (ahead) {   // the next layer's head may write its own from here on (lk has these)
        for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
        sc_->ids_read = false;
    }
    const int n_fetched = tier_->fetch(tl, lk);
    bool cpu = false, reading = false, on_peer = false;
    for (int k = 0; k < K; ++k) {
        cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
        reading = reading || lk.reading[k];
        on_peer = on_peer || lk.peer[k];
    }
    const bool p2p_direct = peer != nullptr && !ed_active && peer->p2p_output();
    const bool p2p_join = p2p_direct && peer->p2p_signal() && on_peer && !cpu && !reading;
    uint32_t peer_seq = 0;
    if (p2p_join) {
        peer_seq = ++sc_->peer_join_seq;
        if (peer_seq == 0) peer_seq = ++sc_->peer_join_seq;
    }
    // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
    // experts it fetched over its own link are planned beside the ones it holds
    if (peer && !ed_active) {
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
        if (!peer->raise(tl, lk.experts, kind, err, peer_seq)) return false;
    } else if (peer && ed_active && on_peer) {
        kernels::NativeExpertLayout limited = L;
        limited.swiglu_limit = g_.clamp_exp[(size_t) il];
        peer->adapt({m_.adapters()->slots(place_of(il, At::ExpertDown), peer->device()),
                     m_.adapters()->stride(), h_ad_rows_});
        int32_t kind[kLookupK] = {};
        for (int k = 0; k < K; ++k) kind[k] = lk.peer[k] ? 2 : 0;
        if (!peer->launch_layout(tl, limited, h_x_, lk.experts, 1, K, kind, err, h_rows_)) return false;
    }
    // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
    // the experts still being read from the file follow it
    core::JoinWord jw;
    kernels::cpu::ExpertPool::AfterDown cpu_adapt;
    if (ed_active && (cpu || reading)) {
        const int ed_place = place_of(il, At::ExpertDown);
        const adapter::Place& ed_desc = m_.adapters()->places().list[(size_t) ed_place];
        cpu_adapt = [&, ed_place](const kernels::cpu::ExpertJobMulti& job, int t, const float* h) {
            const int64_t r = (job.out[t] - h_rows_) / g_.n_embd;
            if (const adapter::Factors* f = m_.adapters()->host(ed_place, h_ad_rows_[0]))
                adapter::add_expert(*f, ed_desc, h_ids_[r], h, job.out[t]);
        };
    }
    CpuJoin join;
    if (cpu) {
        tier_->start_cpu(tl, h_x_, lk, h_rows_, false, cpu_adapt ? &cpu_adapt : nullptr);
        join.tier = tier_.get();
    }

    // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
    // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
    // (`mask`, of the lookup's experts, narrows a dispatch to the file reads that just landed; null: all of them)
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base, const bool* mask = nullptr) {
        if (layer_is_exl3(el)) {
            unsigned long long ptr[kMaxK];
            int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
            uint32_t vec_off[kMaxK], dn_off[kMaxK];
            int gu_t_of[kMaxK], d_t_of[kMaxK];
            size_t up_off_of[kMaxK];
            const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
            int ng = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched || (mask && !mask[k])) continue;
                const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                ptr[ng] = (unsigned long long) lk.dev[k];
                gstart[ng] = ng;
                dst[ng] = k;
                tok_i[ng] = 0;
                vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                dn_off[ng] = (uint32_t) lb.down_off;
                gu_t_of[ng] = gt;
                d_t_of[ng] = dt;
                up_off_of[ng] = lb.up_off;
                ++ng;
            }
            if (ng == 0) return;
            gstart[ng] = ng;
            int32_t gu_idx[kMaxK], d_idx[kMaxK];
            kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[g0]) {
                    const int t = gu_t_of[g0], off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                    gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                }
                if (!ddone[g0]) {
                    const int t = d_t_of[g0], off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            uint32_t words[9 * kMaxK + 4];
            const int off_start = 2 * ng;
            const int off_ng = off_start + ng + 1;
            const int off_dst = off_ng + 1;
            const int off_tok = off_dst + ng;
            const int off_vec = off_tok + ng;
            const int off_dn = off_vec + ng;
            const int off_gui = off_dn + ng;
            const int off_di = off_gui + ng;
            const int total_words = off_di + ng;
            std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            std::memcpy(words + off_dst, dst, (size_t) ng * 4);
            std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
            std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
            std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
            std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
            std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
            put_words(words, dev_plan_base, total_words, stream);
            auto* dp = (uint32_t*) dev_plan_base;
            kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                            dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, ng, (const float*) act_buf,
                                            ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
            if (ed_active)
                adapt_routed_gpu(il, 1, L, true, (const unsigned long long*) dp,
                                 (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                 (const int32_t*) (dp + off_dst), dp + off_vec, ng, stream);
            return;
        }
        bool done[kMaxK] = {};
        int bucket = 0;
        for (int k0 = 0; k0 < K; ++k0) {
            if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched || (mask && !mask[k0])) continue;
            const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
            ExpertPlan pl{};
            int m = 0;
            for (int k = k0; k < K; ++k) {
                if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched || (mask && !mask[k])) continue;
                if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                done[k] = true;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
            put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) slot_dev;
            const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
            kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
            if (ed_active)
                adapt_routed_gpu(il, 1, lb, false, dp->ptr, dp->start, dp->ng, dp->dst, nullptr, m, stream);
            ++bucket;
        }
    };
    if (per_expert) {
        dispatch_v8(false, ex_plan_);
        if (n_fetched) {
            if (!tier_->await_fetch(st, err)) return false;
            dispatch_v8(true, ex_plan2_);
            tier_->release_fetch(st);
        }
    } else {
        const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
            int m = 0;
            for (int k = 0; k < K; ++k) {
                if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                pl.ptr[m] = (unsigned long long) lk.dev[k];
                pl.start[m] = m;
                pl.dst[m] = k;
                pl.tok[m] = 0;
                ++m;
            }
            pl.start[m] = m;
            pl.ng[0] = m;
            return m;
        };
        int nhits = 0;
        if (shared_out && !ed_active) {
            if (!launch_share(il, L, lk, act_buf, nhits, stream, err)) return false;
        } else if ((nhits = make_plan(*h_plan_, false)) > 0) {
            copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
            if (ed_active)
                adapt_routed_gpu(il, 1, L, false, dp->ptr, dp->start, dp->ng, dp->dst, nullptr, nhits, stream);
        }
        if (n_fetched) {
            ExpertPlan plan2;
            make_plan(plan2, true);
            if (!tier_->await_fetch(st, err)) return false;
            put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
            if (ed_active)
                adapt_routed_gpu(il, 1, L, false, dp->ptr, dp->start, dp->ng, dp->dst, nullptr, n_fetched, stream);
            tier_->release_fetch(st);
        }
    }
    // the second card's fetched experts run once their copies land, long after these launches
    if (peer && !ed_active && !peer->run_fetched(err)) return false;
    // as in the window: with landed file reads that can still go to the card, the sum follows the last row
    const bool stage_ssd = reading && !peer && !ed_active && tier_->can_stage_ssd_reads(tl);
    if (reading && ghost_ && ghost_->run && shared_out && ahead && !stage_ssd && !per_expert && !n_fetched) {
        // lab: the reads take milliseconds. The layer's sum without the missing experts goes out first; the cards go on from it, only to
        // learn what the next layers will ask for. Then the missing experts' part is added to that sum and the true pass goes on.
        if (!ghost_buffers(err)) return false;
        const int n = g_.n_embd;
        RowPtrs part{};
        for (int k = 0; k < K; ++k)
            part.p[k] = lk.dev[k] ? ex_rows_ + (size_t) k * n : lk.dropped[k] || lk.reading[k] ? gh_zero_ : d_rows_ + (size_t) k * n;
        if (cpu) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_row_ptrs(part, w, K, n, out, stream, shared_out);
        ghost_keep(il, 1, w, out, stream);
        std::copy(h_x_, h_x_ + n, gh_x_.begin());
        if (overlap_fn_) {
            auto fn = overlap_fn_;
            void* ctx = overlap_ctx_;
            overlap_fn_ = nullptr;
            overlap_ctx_ = nullptr;
            if (!fn(ctx)) return false;
        }
        lab.lap(lab::kLaunch, lap);
        if (cpu) join.now();
        jw.raise();
        lab.lap(lab::kCpu, lap);
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        if (!ghost_wait(il, 1, lk, nullptr, nullptr, nullptr, err)) return false;
        lap = lab::Clock::C::now();
        ghost_back(il, 1, stream);
        RowPtrs rest{};
        for (int k = 0; k < K; ++k) rest.p[k] = lk.reading[k] ? d_rows_ + (size_t) k * n : gh_zero_;
        weighted_sum_row_ptrs(rest, gh_w_, K, n, out, stream, gh_sum_);
        keep_books(tl, 1, lk, lk.experts, K, true, 3, st);
        lab.lap(lab::kRest, lap);
        return true;
    }
    // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
    // launch and the next layer's are off the path from the last rows to the sum
    RowPtrs rp{};
    for (int k = 0; k < K; ++k)
        rp.p[k] = (lk.dev[k] || (p2p_direct && lk.peer[k]))
                      ? ex_rows_ + (size_t) k * g_.n_embd
                      : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
    if (stage_ssd) {
        (void) cudaStreamQuery(st);   // the hits and the shared expert run while the reads land
    } else {
        if (p2p_join) {
            kernels::wait_word(d_peer_join_, peer_seq, stream);
        } else if (cpu || reading || on_peer) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);
        if (!reading && ahead) next_head(tl, cpu, st);
    }
    bool overlap_ok = true;
    if (overlap_fn_) {
        auto fn = overlap_fn_;
        void* ctx = overlap_ctx_;
        overlap_fn_ = nullptr;
        overlap_ctx_ = nullptr;
        overlap_ok = fn(ctx);
    }
    if (sc_->h_early) ask_early(il, 1);
    lab.lap(lab::kLaunch, lap);
    if (stage_ssd) {
        // the landed reads the card takes: a plan of their own each time, and their rows read from the card
        const auto dispatch_ssd_gpu = [&](const int* gidx, int ng_in, cudaEvent_t ready, std::string& derr) -> bool {
            if (const cudaError_t ce = cudaStreamWaitEvent(st, ready, 0); ce != cudaSuccess) {
                derr = std::string("deepseek41: waiting for landed file experts: ") + cudaGetErrorString(ce);
                return false;
            }
            bool mask[core::ExpertTier::kMaxK] = {};
            ExpertPlan pl{};
            for (int g = 0; g < ng_in; ++g) {
                const int k = gidx[g];
                mask[k] = true;
                rp.p[k] = ex_rows_ + (size_t) k * g_.n_embd;
                pl.ptr[g] = (unsigned long long) lk.dev[k];
                pl.start[g] = g;
                pl.dst[g] = k;
                pl.tok[g] = 0;
            }
            if (per_expert) {
                dispatch_v8(true, ex_plan2_, mask);
                return true;
            }
            pl.start[ng_in] = ng_in;
            pl.ng[0] = ng_in;
            put_words(&pl, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
            ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, ng_in, ng_in, act_buf, ex_scr_, ex_rows_, stream);
            return true;
        };
        if (!tier_->finish_reading_hybrid(tl, h_x_, lk, nullptr, nullptr, nullptr, h_rows_, st, dispatch_ssd_gpu, err))
            return false;
        join.now();   // the share it started ended in there
        weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);   // every host row stands
    } else {
        // the CPU's share ran while the GPU works; its rows land in the router index's row
        if (cpu) join.now();
        if (sc_->h_early) tier_->warm_start(card_ & 1);   // lab
        lab.lap(lab::kCpu, lap);
        if (lab.every) { int nr = 0; for (int i = 0; i < lk.k; ++i) nr += lk.reading[i]; lab.layer(nr, cpu); }
        if (reading) {
            if (!tier_->run_reading_cpu(tl, h_x_, lk, nullptr, nullptr, nullptr, h_rows_, err,
                                        cpu_adapt ? &cpu_adapt : nullptr))
                return false;
        }
    }
    lap = lab::Clock::C::now();   // the reads count their own time
    // When direct P2P signaling orders the primary weighted sum and gap event behind the peer scatter, return before
    // spinning on the peer stream so the host queues the next layer's head graph while both cards finish this layer;
    // the next layer's prepare_for_copy_pump (or end_window) drains the peer stream before reusing staging or slots.
    const bool defer_peer_finish =
        p2p_join && shared_out != nullptr && il + 1 < g_.n_layers && tier_->peer_for(tl + 1) == peer;
    if (!defer_peer_finish && peer && (!ed_active || on_peer) && !peer->finish(nullptr, err)) return false;
    jw.raise();
    keep_books(tl, 1, lk, lk.experts, K, cpu || reading, 3, st);
    if (!ahead) {
        for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
        sc_->ids_read = false;
    }
    lab.lap(lab::kRest, lap);
    return overlap_ok;
}

bool KernelOps::shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
    auto W = [&](const char* s) { return m_.tensor(il, s); };
    const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
    if (!gt || !up || !dn) {
        err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
        return false;
    }
    const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
    kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
    if (gt->type == 46 && up->type == 46) {
        kernels::native_mxfp8_mmvq_pair(gt->ptr, up->ptr, sh_q1_, sh_g_, sh_u_, kAttnEmbd, nf, T, stream);
    } else {
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
    }
    adapt(il, {{At::Gate, sh_g_}, {At::Up, sh_u_}}, x, T, 0, stream);
    kernels::swiglu_clamped_q8_1(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_q2_, (int64_t) nf * T, stream);
    kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
    if (touched(il, At::Down)) {
        kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, T, nf, nf, stream);
        adapt(il, {{At::Down, out}}, sh_h_, T, 0, stream);
    }
    adapt(il, {{At::DownAfter, out}}, out, T, 0, stream);
    return true;
}

// the card's decode indexer workspace, one for every session (DsModel::decode_iws)
bool KernelOps::shared_iws(size_t bytes) {
    std::shared_ptr<void>& w = m_.decode_iws(card_);
    if (!w) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        const int dev = dev_;
        w = std::shared_ptr<void>(v, [dev](void* q) {
            core::OnDevice here(dev);
            cudaFree(q);
        });
    }
    iws_hold_ = w;
    iws_ = w.get();
    return true;
}

bool KernelOps::alloc(void** p, size_t bytes) {
    void* v = nullptr;
    if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
    cudaMemset(v, 0, bytes);
    allocs_.push_back(v);
    *p = v;
    return true;
}

bool KernelOps::oom(std::string& err) {
    err = "out of device memory for the attention state";
    return false;
}

}  // namespace basalt::models::deepseek41
