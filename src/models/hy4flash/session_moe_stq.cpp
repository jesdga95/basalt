// src/models/hy4flash/session_moe_stq.cpp - Session STQ/EXL3 prompt MoE: Phase 1 grouped v8, Phase 2 staged fused/dequant, and parallel StqPeerPrefill.
#include "basalt/kernels/elementwise.hpp"
#include "models/hy4flash/session_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::hy4flash {

// The routed experts of a prompt chunk in an EXL3 / STQ-PAIR1 layer: the pairs are sorted by expert, the second card
// (when there is one and the chunk is 64 rows or more) takes its own resident experts plus a rate-priced share of the
// RAM ones. Small experts run fused over compressed blobs, grouped in place or in staging. Large experts dequantize
// to FP16 for the gate/up GEMM, the clamped SwiGLU and the down GEMM. Reads from the pack overlap slices of the
// other experts. The weighted sum takes a row's experts in router order through pair_map_, wherever their rows lie.
bool Session::moe_prompt_stq(int l, int tl, int R, std::string& err) {
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    cudaStream_t st = stream_;
    const size_t n_pairs = (size_t) R * K;
    const int buf = tl & 1;

    // the router's ids: the pinned copy arrives behind the ids event, else the stream is drained and they read back
    const double t0 = now_ms();
    if (hid_pin_) {
        cudaEventSynchronize(ids_done_);
    } else {
        hid_.resize(n_pairs);
        cudaStreamSynchronize(st);
        sc_->stage_at = 0;   // the stream has drained: what was staged is read
        basalt::core::device_copy(hid_.data(), ids_, n_pairs * 4, cudaMemcpyDeviceToHost);
    }
    const int32_t* const hids = hid_pin_ ? hid_pin_ : hid_.data();
    const double t1 = now_ms();
    t_pre_ms_ += t1 - t0;

    // the pairs by expert (a CSR over the expert ids), as the MMQ prompt path builds them
    by_off_.assign((size_t) NE + 1, 0);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = hids[p];
        if (e < 0 || e >= NE) {
            err = "the router returned expert " + std::to_string(e);
            return false;
        }
        ++by_off_[(size_t) e + 1];
    }
    for (int e = 0; e < NE; ++e) by_off_[(size_t) e + 1] += by_off_[(size_t) e];
    by_cur_ = by_off_;
    by_pairs_.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) by_pairs_[(size_t) by_cur_[(size_t) hids[p]]++] = (int32_t) p;

    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout Lb{};
        core::ExpertTier::Source src{};
        const uint8_t* file = nullptr;   // a pack-only expert's place in the pinned read buffers (read_batch)
    };
    // --gpu-mode peer: a chunk of 64 rows or more hands the second card its own resident experts plus a rate-balanced
    // share of the RAM ones; under that, the per-layer activation copy and the row returns cost more than they save
    const bool direct = (stq_out_ != nullptr);
    StqPeerPrefill* sp = R >= 64 ? stq_peer_for(tl) : nullptr;
    if (direct && sp && !sp->reduces_on_peer()) sp = nullptr;
    const bool peer_red = (sp && sp->reduces_on_peer());
    const auto is_pair1 = [&](const kernels::NativeExpertLayout& Lb) {
        return stq_pair1_scr_ != nullptr && stq_pair1_cap_rows_ > 0 && (L % 128 == 0) && (F % 128 == 0) &&
               kernels::cpu::stq_pair_supported(Lb.gu_type) && kernels::cpu::stq_pair_supported(Lb.d_type);
    };
    std::vector<ActiveExp> res_pair1, res_small, other, peer_list, ram_list;
    double main_bytes = 0.0;
    for (int e = 0; e < NE; ++e) {
        const int64_t ne = (int64_t) (by_off_[(size_t) e + 1] - by_off_[(size_t) e]);
        if (ne == 0) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = ne;
        ae.Lb = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), L, F);
        ae.ebytes = el.blob_size(e);
        if (ae.Lb.bytes != ae.ebytes) {
            err = "layer " + std::to_string(l) + " expert " + std::to_string(e) +
                  " blob size does not match the STQ layout";
            return false;
        }
        ae.src = tier_->locate(tl, e);
        if (sp) {
            if (ae.src.peer) {   // the second card's own experts
                peer_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {   // RAM-only: the second card may take a priced share
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the card's link reads them from the pack
        }
        if (ae.src.dev && is_pair1(ae.Lb))
            res_pair1.push_back(ae);
        else if (ae.src.dev && ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }

    bool peer_f16_ok = false;
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pure PAIR1 peer accepts half-size FP16 activations for all row counts (widens locally on peer); legacy EXL3
        // only uses FP16 x when no small fused experts remain on the peer.
        if (stq_x_f16_ != nullptr) {
            if (!stq_dq_stream_) {
                peer_f16_ok = true;
            } else {
                uint64_t fused_peer_bytes = 0;
                for (const ActiveExp& ae : peer_list)
                    if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
                const uint64_t x_f16_bytes = (uint64_t) R * (uint64_t) L * sizeof(uint16_t);
                if (fused_peer_bytes == 0) {
                    peer_f16_ok = true;
                } else if (fused_peer_bytes * 2 < x_f16_bytes) {
                    size_t w = 0;
                    for (size_t i = 0; i < peer_list.size(); ++i) {
                        if (peer_list[i].ne <= kStqFusedRows) {
                            main_bytes += (double) peer_list[i].ebytes;
                            other.push_back(peer_list[i]);
                        } else {
                            peer_list[w++] = peer_list[i];
                        }
                    }
                    peer_list.resize(w);
                    peer_f16_ok = true;
                }
            }
        }
        if (const prefill::ShareRates* rates = tier_->share_rates_for(tl)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                // Never stage tiny fused RAM experts (<= kStqFusedRows) to the peer: transferring a full ~3.6 MB blob
                // for a few rows plus serialized single-expert fused launch and return copy is slower than running on main.
                if (ae.ne <= kStqFusedRows) {
                    main_bytes += (double) ae.ebytes;
                    other.push_back(ae);
                } else {
                    ram_elig.push_back(ae);
                }
            }
            std::sort(peer_list.begin(), peer_list.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
            std::sort(ram_elig.begin(), ram_elig.end(),
                      [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });
            auto exp_work = [](int64_t ne) -> double {
                return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
            };
            double main_work = 0.0;
            for (const ActiveExp& ae : res_pair1) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
            for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);
            std::vector<StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes});
            const StqPeerSplit split = plan_stq_peer_split(rates->link0, rates->link1, rates->rows0, rates->rows1, R,
                                                           L, kStqFusedRows, peer_f16_ok, main_work, main_bytes,
                                                           p_items, r_items, sp->has_p2p(),
                                                           sp->peer_scale(), peer_red);
            if (split.pull_from_peer > 0) {
                other.insert(other.end(), peer_list.begin(),
                             peer_list.begin() + (std::ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (std::ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (std::ptrdiff_t) split.give_from_ram);
            other.insert(other.end(), ram_elig.begin() + (std::ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            other.insert(other.end(), ram_list.begin(), ram_list.end());
        }
    }
    const double t2 = now_ms();
    t_build_ms_ += t2 - t1;

    // The experts only the pack holds: batches of kStageExperts blobs, the first read from here on, beside all the other
    // experts' work. file_mu_ keeps the ring's thread off the reader and its buffers (in a pack of mixed layers it may be
    // copying the next one's experts); a return below first waits for the batch that is out, which writes the buffers.
    std::vector<ActiveExp> file_exps = split_file_experts(other);
    const bool batch_staged = stq_batch_blobs_[0] && (stq_pair1_scr_ != nullptr || stq_v8_max_rows_ >= kStqFusedRows);
    size_t other_small_n = 0;
    if (batch_staged) {
        // Fix the order before either the file reads or the row map take their positions.
        const auto is_staged_small = [](const ActiveExp& ae) { return stq_staged_small(ae, kStqFusedRows); };
        const auto split = std::stable_partition(other.begin(), other.end(), is_staged_small);
        other_small_n = (size_t) (split - other.begin());
        std::stable_partition(file_exps.begin(), file_exps.end(), is_staged_small);
    }
    if (stq_dq_stream_ && other.size() > other_small_n + 3) {
        // Interleave largest and smallest large Phase-2 experts after the small staged prefix so wide GEMMs hide
        // dequant ring latency without breaking up the partitioned small-expert groups.
        auto tail_begin = other.begin() + (std::ptrdiff_t) other_small_n;
        std::sort(tail_begin, other.end(), [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
        const size_t n_tail = other.size() - other_small_n;
        std::vector<ActiveExp> inter;
        inter.reserve(n_tail);
        size_t lo = 0, hi = n_tail - 1;
        while (lo <= hi) {
            inter.push_back(other[other_small_n + lo]);
            if (lo < hi) inter.push_back(other[other_small_n + hi]);
            ++lo;
            if (hi == 0) break;
            --hi;
        }
        std::copy(inter.begin(), inter.end(), tail_begin);
    }
    struct FileGuard {
        core::FileReads& reads;
        std::unique_lock<std::mutex> lk;
        ~FileGuard() {
            std::string ignore;
            if (lk.owns_lock()) reads.wait(ignore);
        }
    } fg{file_reads_, std::unique_lock<std::mutex>(file_mu_, std::defer_lock)};
    const int file_c = file_card();
    int file_h = 0;   // the buffer the batch that is out lands in
    auto read_batch = [&](size_t b0) -> bool {
        const double tf = now_ms();
        file_h = file_buffer(file_c, err);
        t_file_ms_ = t_file_ms_ + (now_ms() - tf);
        if (file_h < 0) return false;
        std::vector<core::FileReads::Blob> blobs;
        for (size_t i = b0; i < stq_batch_end(b0, file_exps.size(), (size_t) kStageExperts); ++i) {
            ActiveExp& ae = file_exps[i];
            if (ae.ebytes > stride_) {
                err = "layer " + std::to_string(l) + " expert " + std::to_string(ae.e) + " does not fit its read buffer";
                return false;
            }
            uint8_t* const dst = file_host_[file_h] + stride_ * (i - b0);
            blobs.push_back({m_.pack().experts_range.offset + el.blob_offset(ae.e), ae.ebytes, dst});
            ae.file = dst;
        }
        file_reads_.start(blobs);
        return true;
    };
    if (!file_exps.empty()) {
        fg.lk.lock();
        if (!file_open(err) || !read_batch(0)) return false;
    }

    // Wait for the parity layer's map, token and v8-plan staging to have been read, before overwriting it. An event
    // this parity never recorded returns at once.
    cudaEventSynchronize(h_done_[buf]);
    int32_t* const map_h = direct ? nullptr : (h_map_[buf] ? h_map_[buf] : (map_h_.resize(n_pairs), map_h_.data()));
    int32_t* const tok_h = stq_tok_h_[buf];
    int32_t* const pair_h = direct ? stq_pair_h_[buf] : nullptr;
    if (tok_h == nullptr || (direct && pair_h == nullptr)) {
        err = "the STQ prompt's token staging is not open";
        return false;
    }
    if (direct) cudaMemsetAsync(lat_out_, 0, (size_t) R * (size_t) L * sizeof(float), st);
    int64_t pos = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = pos;
            const int32_t i0 = by_off_[(size_t) ae.e], i1 = by_off_[(size_t) ae.e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                if (map_h) map_h[(size_t) p] = (int32_t) (pos + (idx - i0));
                tok_h[pos + (idx - i0)] = p / K;
                if (pair_h) pair_h[pos + (idx - i0)] = p;
            }
            pos += i1 - i0;
        }
    };
    assign_rows(res_pair1);
    assign_rows(res_small);
    assign_rows(other);
    assign_rows(file_exps);
    if (sp) assign_rows(peer_list);

    // Pin every STQ FP16 expert GEMM to a shared zero-workspace, split-K = 1 cuBLASLt algorithm selected on the main
    // card (and checked on the peer/split card), with matching sub-chunk slicing across cards.
    const int cur_dev = m_.card_device(card_);
    const int ref_dev = m_.card_device(0);
    const int peer_dev = sp ? sp->peer_device() : (split_ ? m_.card_device(1) : -1);
    const int64_t slice_cap = sp ? std::min<int64_t>(kStqChunkRows, sp->chunk_rows()) : kStqChunkRows;
    const float limit = g_.clamp_exp[(size_t) l];
    uint16_t* const x_f16 = (uint16_t*) xq1_;   // a launch's gathered rows, FP16
    uint16_t* const h_f16 = (uint16_t*) xq2_;   // the clamped SwiGLU's rows, FP16
    if (stq_x_f16_ && ((stq_dq_stream_ && (!other.empty() || !file_exps.empty())) || !peer_list.empty()))
        f32_to_f16(xlat_, stq_x_f16_, (int64_t) R * L, st);

    // The second card starts on its experts before the card's phases queue, so its copies and products run beside
    // them; the guard orders the stream behind its rows if a phase below returns early.
    struct PeerJoinGuard {
        StqPeerPrefill* sp = nullptr;
        cudaStream_t st = nullptr;
        bool armed = false;
        ~PeerJoinGuard() {
            if (sp && armed) {
                std::string ignore;
                sp->join(st, ignore);
            }
        }
    } pj;
    if (sp && !peer_list.empty()) {
        std::vector<StqPeerPrefill::Expert> peer_ex;
        peer_ex.reserve(peer_list.size());
        int64_t prows = 0;
        for (const ActiveExp& ae : peer_list) {
            StqPeerPrefill::Expert pe;
            pe.blob = ae.src.peer ? ae.src.peer : ae.src.pinned;
            pe.on_peer = ae.src.peer != nullptr;
            pe.L = ae.Lb;
            pe.ebytes = ae.ebytes;
            pe.tok = tok_h + ae.pos;
            pe.pair = pair_h ? (pair_h + ae.pos) : nullptr;
            pe.n = (int) ae.ne;
            pe.out_off = ae.pos;   // absolute: the rows land at their assigned place in pair_rows_
            peer_ex.push_back(pe);
            prows += ae.ne;
        }
        float* const peer_dst = peer_red ? stq_peer_acc_ : pair_rows_;
        if (!sp->run(xlat_, R, limit, peer_ex, peer_dst, st, err, peer_f16_ok ? stq_x_f16_ : nullptr,
                     peer_red ? rw_ : nullptr))
            return false;
        pj.sp = sp;
        pj.st = st;
        pj.armed = true;
        n_peer_rows_ += prows;
    }

    // Both phases share the pinned plans for this parity. The stream reuses ex_plan_ and gu_ in dispatch order.
    constexpr size_t kV8Groups = 256;
    static_assert(kStageExperts <= kV8Groups, "staged batches fit the grouped plan");
    const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(L, F);
    const size_t v8_host_cap = (size_t) stq_v8_host_words(NE);
    const int64_t v8_max_rows = std::min<int64_t>(stq_v8_max_rows_, kLaunchRows);
    size_t plan_off = 0;
    auto stage_ok = [&](cudaError_t status) {
        if (status == cudaSuccess) return true;
        err = "staging STQ experts for layer " + std::to_string(l) + " failed: " + cudaGetErrorString(status);
        return false;
    };
    auto v8_fits = [&](size_t ng) {
        const size_t total_words = 7 * ng + 2;
        return total_words <= (size_t) kMaxV8Words && plan_off + total_words <= v8_host_cap;
    };
    auto dispatch_v8_batch = [&](const std::vector<ActiveExp>& list, size_t b0, const StqLaunch& batch,
                                 const uint8_t* blobs, const int32_t* tok_dev, const int32_t* pair_dev) -> bool {
        const ActiveExp* const ex = list.data() + b0;
        const int ng = (int) (batch.end - b0);
        // [ptr(2*ng) | start(ng+1) | ng(1) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
        const int off_start = 2 * ng, off_ng = off_start + ng + 1;
        const int off_vec = off_ng + 1, off_dn = off_vec + ng, off_gui = off_dn + ng, off_di = off_gui + ng;
        const size_t total_words = (size_t) (off_di + ng);
        uint32_t* const hp = stq_v8_h_[buf] + plan_off;
        uint32_t row_cur = 0;
        for (int g = 0; g < ng; ++g) {
            const ActiveExp& ae = ex[g];
            const unsigned long long ptr = (unsigned long long) (blobs ? blobs + (size_t) g * stride_ : ae.src.dev);
            std::memcpy(hp + 2 * g, &ptr, sizeof(ptr));
            hp[off_start + g] = row_cur;
            row_cur += (uint32_t) ae.ne;
            hp[off_vec + g] = (uint32_t) (ae.Lb.bytes - vec_bytes);
            hp[off_dn + g] = (uint32_t) ae.Lb.down_off;
        }
        hp[off_start + ng] = row_cur;
        hp[off_ng] = (uint32_t) ng;
        kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
        bool gdone[kV8Groups] = {}, ddone[kV8Groups] = {};
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[g0]) {
                if (n_gu >= kStqMaxBuckets) {
                    err = "too many distinct STQ gate/up rates in a prompt batch";
                    return false;
                }
                const int t = ex[g0].Lb.gu_type, off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (ex[g].Lb.gu_type == t) {
                        gdone[g] = true;
                        hp[off_gui + gpos++] = (uint32_t) g;
                    }
                gu_b[n_gu++] = {t, off, gpos - off, ex[g0].Lb.up_off};
            }
            if (!ddone[g0]) {
                if (n_d >= kStqMaxBuckets) {
                    err = "too many distinct STQ down rates in a prompt batch";
                    return false;
                }
                const int t = ex[g0].Lb.d_type, off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (ex[g].Lb.d_type == t) {
                        ddone[g] = true;
                        hp[off_di + dpos++] = (uint32_t) g;
                    }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        if (!stage_ok(cudaMemcpyAsync(ex_plan_, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st)))
            return false;
        auto* const dp = (uint32_t*) ex_plan_;
        kernels::exl3_expert_grouped_v8(L, F, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        direct ? pair_ident_ : (pair_ident_ + ex[0].pos), tok_dev, dp + off_vec, dp + off_dn,
                                        (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, batch.rows, xlat_, gu_,
                                        direct ? stq_out_ : pair_rows_, st, limit);
        if (direct) {
            int64_t rcur = 0;
            for (int g = 0; g < ng; ++g) {
                const int64_t neg = ex[g].ne;
                kernels::accum_weighted_rows(lat_out_, stq_out_ + (size_t) rcur * (size_t) L,
                                             tok_dev + rcur, rw_, pair_dev + rcur, neg, L, st);
                rcur += neg;
            }
        }
        plan_off = (plan_off + total_words + 1) & ~(size_t) 1;
        return true;
    };

    // Phase 1a: VRAM-resident STQ-PAIR1 experts (all row counts) via fused on-the-fly FP16 block-MMA without
    // rate-bucket splitting or FP16 weight materialization.
    const int64_t pair1_cap = std::min<int64_t>(stq_pair1_cap_rows_, kLaunchRows);
    basalt::prefill::stq::RunArgs pair1_args;
    pair1_args.n_embd = L;
    pair1_args.n_ff = F;
    pair1_args.cap_rows = stq_pair1_cap_rows_;
    pair1_args.max_group = stq_pair1_max_group_;
    pair1_args.x = xlat_;
    pair1_args.scratch = stq_pair1_scr_;
    pair1_args.swiglu_limit = limit;
    if (!res_pair1.empty()) {
        n_stage_dev_ += (int64_t) res_pair1.size();
        basalt::prefill::stq::Batch b;
        int64_t batch_pos0 = 0, b_rows = 0;
        auto flush_res_pair1 = [&]() -> bool {
            if (b.n <= 0) return true;
            const int lslot = launch_++ & 1;
            Stage& BT = stage_[lslot];
            int32_t* const bt_pair = direct ? stq_pair_d_[lslot] : nullptr;
            if (!stage_ok(cudaMemcpyAsync(BT.tok, tok_h + batch_pos0, (size_t) b_rows * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, st)))
                return false;
            if (direct && !stage_ok(cudaMemcpyAsync(bt_pair, pair_h + batch_pos0, (size_t) b_rows * sizeof(int32_t),
                                                    cudaMemcpyHostToDevice, st)))
                return false;
            pair1_args.src_ids = BT.tok;
            pair1_args.dm = direct ? stq_out_ : pair_rows_ + (size_t) batch_pos0 * (size_t) L;
            basalt::prefill::stq::run(b, pair1_args, st);
            if (direct)
                kernels::accum_weighted_rows(lat_out_, stq_out_, BT.tok, rw_, bt_pair, b_rows, L, st);
            b.n = 0;
            b_rows = 0;
            return true;
        };
        for (const ActiveExp& ae : res_pair1) {
            const auto desc = basalt::prefill::stq::make_expert(ae.Lb.gu_type, ae.Lb.gu_type, ae.Lb.d_type, L, F,
                                                                (const uint8_t*) ae.src.dev);
            for (int64_t r0 = 0; r0 < ae.ne;) {
                if (b.n >= stq_pair1_max_group_ || b_rows >= pair1_cap) {
                    if (!flush_res_pair1()) return false;
                }
                if (b.n == 0) batch_pos0 = ae.pos + r0;
                const int64_t take = std::min<int64_t>(ae.ne - r0, pair1_cap - b_rows);
                b.ex[b.n] = desc;
                b.row0[b.n] = (int32_t) ((ae.pos + r0) - batch_pos0);
                b.n_rows[b.n] = (int32_t) take;
                ++b.n;
                b_rows += take;
                r0 += take;
            }
        }
        if (!flush_res_pair1()) return false;
    }

    // Phase 1b: resident legacy EXL3 small experts read their blobs in place.
    for (size_t b0 = 0; b0 < res_small.size();) {
        const size_t end = stq_batch_end(b0, res_small.size(), kV8Groups);
        const StqLaunch batch = next_stq_launch(res_small, b0, end, v8_max_rows);
        if (!v8_fits(batch.end - b0)) {
            err = "the STQ prompt's v8 plan staging is too small";
            return false;
        }
        const int lslot = launch_++ & 1;
        Stage& BT = stage_[lslot];
        int32_t* const bt_pair = direct ? stq_pair_d_[lslot] : nullptr;
        if (!stage_ok(cudaMemcpyAsync(BT.tok, tok_h + res_small[b0].pos, (size_t) batch.rows * sizeof(int32_t),
                                      cudaMemcpyHostToDevice, st))) return false;
        if (direct && !stage_ok(cudaMemcpyAsync(bt_pair, pair_h + res_small[b0].pos, (size_t) batch.rows * sizeof(int32_t),
                                                cudaMemcpyHostToDevice, st))) return false;
        if (!dispatch_v8_batch(res_small, b0, batch, nullptr, BT.tok, bt_pair)) return false;
        b0 = batch.end;
    }

    auto copy_blob = [&](const ActiveExp& ae, uint8_t* dst) -> bool {
        const size_t bsz = (size_t) ae.ebytes;
        if (ae.src.pinned) {
            if (!stage_ok(cudaMemcpyAsync(dst, ae.src.pinned, bsz, cudaMemcpyHostToDevice, copy_))) return false;
            ++n_stage_bus_;
        } else if (ae.src.peer) {
            core::PeerExperts* pe = tier_->peer_for(tl);
            if (!pe) {
                err = "missing the second card for STQ expert " + std::to_string(ae.e) + " of layer " +
                      std::to_string(l);
                return false;
            }
            if (!stage_ok(cudaMemcpyPeerAsync(dst, cur_dev, ae.src.peer, pe->device(), bsz, copy_))) return false;
            ++n_stage_peer_;
        } else {   // the read batch's fence holds the buffer until the copies land
            if (!stage_ok(cudaMemcpyAsync(dst, ae.file, bsz, cudaMemcpyHostToDevice, copy_))) return false;
            ++n_stage_file_;
        }
        return true;
    };

    // Phase 2: the rest, batched so each launch's staged token rows stay within kLaunchRows. A single hot expert
    // with more rows than that (a 32k chunk's) runs alone and uploads its tokens per kStqChunkRows slice. One call
    // queues the launch at `u0` of a list's experts up to `end`, and moves `u0` past it.
    auto launch = [&](const std::vector<ActiveExp>& list, size_t& u0, size_t end) -> bool {
        const int64_t batch_off = list[u0].pos;
        const StqLaunch ln = next_stq_launch(list, u0, end, kLaunchRows);
        const int lslot = launch_++ & 1;
        Stage& BT = stage_[lslot];
        int32_t* const bt_pair = direct ? stq_pair_d_[lslot] : nullptr;
        if (!ln.solo && !stage_ok(cudaMemcpyAsync(BT.tok, tok_h + batch_off, (size_t) ln.rows * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, st))) return false;
        if (direct && !ln.solo && !stage_ok(cudaMemcpyAsync(bt_pair, pair_h + batch_off, (size_t) ln.rows * sizeof(int32_t),
                                                            cudaMemcpyHostToDevice, st))) return false;
        for (size_t i = u0; i < ln.end;) {
            const ActiveExp& ae = list[i];
            const int e = ae.e;
            const int64_t epos = ae.pos;
            const int64_t local_off = epos - batch_off;
            const int64_t ne = ae.ne;
            const void* blob_dev = nullptr;
            Stage* staged = nullptr;
            if (is_pair1(ae.Lb)) {
                // Fused on-the-fly STQ-PAIR1 path: batch staged PAIR1 experts into stq_batch_blobs_ (up to
                // kStageExperts for small experts, up to 4 for larger experts to fill SMs while keeping H2D/compute
                // pipeline latency minimal).
                if (!ae.src.dev && stq_batch_blobs_[0] && !ln.solo && ne <= pair1_cap) {
                    const int large_g = sp ? 1 : 4;
                    const size_t max_g =
                        (size_t) std::min<int>(ne <= kStqFusedRows ? kStageExperts : large_g, stq_pair1_max_group_);
                    size_t b1 = i;
                    int64_t brows = 0;
                    while (b1 < ln.end && (b1 - i) < max_g && !list[b1].src.dev && is_pair1(list[b1].Lb) &&
                           brows + list[b1].ne <= pair1_cap) {
                        brows += list[b1].ne;
                        ++b1;
                    }
                    const size_t sslot = (size_t) (stq_stage_seq_++ & 1);
                    Stage& B = stq_stage_[sslot];
                    uint8_t* const blobs = (b1 > i + 1) ? stq_batch_blobs_[sslot] : B.blobs;
                    if (!stage_ok(cudaStreamWaitEvent(copy_, B.done, 0))) return false;
                    for (size_t j = i; j < b1; ++j)
                        if (!copy_blob(list[j], blobs + (j - i) * stride_)) return false;
                    if (!stage_ok(cudaEventRecord(B.copied, copy_))) return false;
                    if (!stage_ok(cudaStreamWaitEvent(st, B.copied, 0))) return false;
                    basalt::prefill::stq::Batch b;
                    b.n = (int) (b1 - i);
                    for (size_t j = i; j < b1; ++j) {
                        const ActiveExp& ej = list[j];
                        b.ex[j - i] = basalt::prefill::stq::make_expert(ej.Lb.gu_type, ej.Lb.gu_type, ej.Lb.d_type, L,
                                                                        F, blobs + (j - i) * stride_);
                        b.row0[j - i] = (int32_t) (ej.pos - epos);
                        b.n_rows[j - i] = (int32_t) ej.ne;
                    }
                    pair1_args.src_ids = BT.tok + local_off;
                    pair1_args.dm = direct ? stq_out_ : pair_rows_ + (size_t) epos * (size_t) L;
                    basalt::prefill::stq::run(b, pair1_args, st);
                    if (direct)
                        kernels::accum_weighted_rows(lat_out_, stq_out_, BT.tok + local_off, rw_,
                                                    bt_pair + local_off, brows, L, st);
                    if (!stage_ok(cudaEventRecord(B.done, st))) return false;
                    i = b1;
                    continue;
                }
                if (ae.src.dev) {
                    blob_dev = ae.src.dev;
                    ++n_stage_dev_;
                } else {
                    const size_t sslot = (size_t) (stq_stage_seq_++ & 1);
                    Stage& B = stq_stage_[sslot];
                    if (!stage_ok(cudaStreamWaitEvent(copy_, B.done, 0))) return false;
                    if (!copy_blob(ae, B.blobs)) return false;
                    if (!stage_ok(cudaEventRecord(B.copied, copy_))) return false;
                    if (!stage_ok(cudaStreamWaitEvent(st, B.copied, 0))) return false;
                    staged = &B;
                    blob_dev = B.blobs;
                }
                ++i;
                const auto desc = basalt::prefill::stq::make_expert(ae.Lb.gu_type, ae.Lb.gu_type, ae.Lb.d_type, L, F,
                                                                    (const uint8_t*) blob_dev);
                for (int64_t r0 = 0; r0 < ne; r0 += pair1_cap) {
                    const int nc = (int) std::min<int64_t>(pair1_cap, ne - r0);
                    const int32_t* chunk_tok = BT.tok + local_off + r0;
                    const int32_t* chunk_pair = bt_pair ? (bt_pair + local_off + r0) : nullptr;
                    if (ln.solo) {
                        if (!stage_ok(cudaMemcpyAsync(BT.tok, tok_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                                      cudaMemcpyHostToDevice, st)))
                            return false;
                        chunk_tok = BT.tok;
                        if (direct) {
                            if (!stage_ok(cudaMemcpyAsync(bt_pair, pair_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                                          cudaMemcpyHostToDevice, st)))
                                return false;
                            chunk_pair = bt_pair;
                        }
                    }
                    basalt::prefill::stq::Batch b;
                    b.n = 1;
                    b.ex[0] = desc;
                    b.row0[0] = 0;
                    b.n_rows[0] = nc;
                    pair1_args.src_ids = chunk_tok;
                    pair1_args.dm = direct ? stq_out_ : pair_rows_ + (size_t) (epos + r0) * (size_t) L;
                    basalt::prefill::stq::run(b, pair1_args, st);
                    if (direct)
                        kernels::accum_weighted_rows(lat_out_, stq_out_, chunk_tok, rw_, chunk_pair, nc, L, st);
                }
                if (staged && !stage_ok(cudaEventRecord(staged->done, st))) return false;
                continue;
            }
            if (ae.src.dev) {
                blob_dev = ae.src.dev;
                ++n_stage_dev_;
            } else {
                StqLaunch batch;
                if (batch_staged && !ln.solo)
                    batch = next_stq_staged_small(list, i, ln.end, kStageExperts, v8_max_rows, kStqFusedRows);
                const bool grouped = batch.end > i + 1 && v8_fits(batch.end - i);
                const size_t b1 = grouped ? batch.end : i + 1;
                const size_t sslot = (size_t) (stq_stage_seq_++ & 1);
                Stage& B = stq_stage_[sslot];
                uint8_t* const blobs = grouped ? stq_batch_blobs_[sslot] : B.blobs;
                if (!stage_ok(cudaStreamWaitEvent(copy_, B.done, 0))) return false;
                for (size_t j = i; j < b1; ++j)
                    if (!copy_blob(list[j], blobs + (j - i) * stride_)) return false;
                if (!stage_ok(cudaEventRecord(B.copied, copy_))) return false;
                if (grouped) {
                    // BT.tok holds the entire launch, including this batch's rows starting at local_off.
                    if (!stage_ok(cudaStreamWaitEvent(st, B.copied, 0))) return false;
                    if (!dispatch_v8_batch(list, i, batch, blobs, BT.tok + local_off,
                                           bt_pair ? (bt_pair + local_off) : nullptr)) return false;
                    if (!stage_ok(cudaEventRecord(B.done, st))) return false;
                    i = b1;
                    continue;
                }
                staged = &B;
                blob_dev = B.blobs;
            }
            ++i;
            if (ne <= kStqFusedRows) {   // fused over the compressed blob: no FP16 materialization for few rows
                if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
                const size_t pslot = (size_t) buf * (size_t) NE + (size_t) e;
                StqFusedPlan& hp = h_stq_fused_plan_[pslot];
                hp.ptr = (unsigned long long) blob_dev;
                hp.start[0] = 0;
                hp.start[1] = (int32_t) ne;
                hp.ng = 1;
                StqFusedPlan* dp = stq_fused_plan_ + pslot;
                cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
                kernels::exl3_expert_grouped(ae.Lb, &dp->ptr, dp->start, &dp->ng,
                                             direct ? pair_ident_ : (pair_ident_ + epos),
                                             BT.tok + local_off, 1, ne, xlat_, stq_fused_scr_,
                                             direct ? stq_out_ : pair_rows_, st, 1, limit);
                if (direct)
                    kernels::accum_weighted_rows(lat_out_, stq_out_, BT.tok + local_off, rw_,
                                                 bt_pair + local_off, ne, L, st);
                if (staged) cudaEventRecord(staged->done, st);
                continue;
            }
            // large: FP16 dequant in the ring on the dequant stream, the clamped-SwiGLU GEMMs on st
            const int d = (int) (stq_dq_seq_++ % (uint64_t) kStqDqSlots);
            if (staged) cudaStreamWaitEvent(stq_dq_stream_, staged->copied, 0);
            cudaStreamWaitEvent(stq_dq_stream_, stq_dq_free_[d], 0);
            kernels::exl3_dequant_expert_f16(ae.Lb, blob_dev, stq_dq_gu_[d], stq_dq_dn_[d], stq_dq_stream_);
            cudaEventRecord(stq_dq_done_[d], stq_dq_stream_);
            if (staged) cudaEventRecord(staged->done, stq_dq_stream_);
            cudaStreamWaitEvent(st, stq_dq_done_[d], 0);
            for (int64_t r0 = 0; r0 < ne;) {
                const int nc = stq_gemm_slice_rows(ne - r0, slice_cap);
                const int32_t* chunk_tok = BT.tok + local_off + r0;
                const int32_t* chunk_pair = bt_pair ? (bt_pair + local_off + r0) : nullptr;
                if (ln.solo) {
                    cudaMemcpyAsync(BT.tok, tok_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st);
                    chunk_tok = BT.tok;
                    if (direct) {
                        cudaMemcpyAsync(bt_pair, pair_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st);
                        chunk_pair = bt_pair;
                    }
                }
                if (stq_x_f16_) gather_f16_to_f16(stq_x_f16_, chunk_tok, x_f16, nc, L, st);
                else gather_f32_to_f16(xlat_, chunk_tok, x_f16, nc, L, st);
                if (!stq_lt_gemm_f16(stq_lt_, cur_dev, ref_dev, peer_dev, 2 * F, nc, L,
                                     (const uint16_t*) stq_dq_gu_[d], x_f16, (float*) stq_gu_, st)) {
                    err = "the gate/up GEMM failed in the STQ prompt";
                    return false;
                }
                swiglu_interleaved_clamped_f16((const float*) stq_gu_, h_f16, nc, F, limit, st);
                if (!stq_lt_gemm_f16(stq_lt_, cur_dev, ref_dev, peer_dev, L, nc, F,
                                     (const uint16_t*) stq_dq_dn_[d], h_f16,
                                     direct ? stq_out_ : (pair_rows_ + (size_t) (epos + r0) * (size_t) L), st)) {
                    err = "the down GEMM failed in the STQ prompt";
                    return false;
                }
                if (direct)
                    kernels::accum_weighted_rows(lat_out_, stq_out_, chunk_tok, rw_, chunk_pair, nc, L, st);
                r0 += nc;
            }
            cudaEventRecord(stq_dq_free_[d], st);
        }
        u0 = ln.end;
        return true;
    };
    // Queue a share of the other experts during each read. Start the next read before launching the landed batch.
    constexpr size_t cap = kStageExperts;
    const size_t n_batches = (file_exps.size() + cap - 1) / cap;
    size_t u0 = 0;
    for (size_t b0 = 0, batch_idx = 0; b0 < file_exps.size(); ++batch_idx) {
        const size_t cut = stq_interleave_other_end(u0, other.size(), other_small_n, batch_idx, n_batches, cap);
        const size_t slice_end = stq_finish_staged_group(other, u0, cut, other_small_n, cap, v8_max_rows, kStqFusedRows);
        while (u0 < slice_end)
            if (!launch(other, u0, slice_end)) return false;

        const size_t b1 = stq_batch_end(b0, file_exps.size(), cap);
        const int h = file_h;
        const double tf = now_ms();
        const bool landed = file_reads_.wait(err);
        t_file_ms_ = t_file_ms_ + (now_ms() - tf);
        if (!landed) {
            err = "reading experts of layer " + std::to_string(l) + " from the pack failed: " + err;
            return false;
        }
        if (b1 < file_exps.size() && !read_batch(b1)) return false;
        bool ok = true;
        while (ok && b0 < b1) ok = launch(file_exps, b0, b1);
        if (!file_fence(file_c, h, copy_, err) || !ok) return false;   // a launch that failed may have queued copies too
    }
    // With no reads this is the entire list. Otherwise the final slice already drained it.
    while (u0 < other.size())
        if (!launch(other, u0, other.size())) return false;
    if (fg.lk.owns_lock()) fg.lk.unlock();
    const double t3 = now_ms();
    t_issue_ms_ += t3 - t2;
    const double tw0 = now_ms();
    if (pj.armed) {   // the peer's rows must land before the weighted sum reads them
        if (!sp->join(st, err)) return false;
        pj.armed = false;
    }
    const double tw1 = now_ms();
    t_peer_wait_ms_ += tw1 - tw0;
    if (direct) {
        if (peer_red && !peer_list.empty())
            add_vectors(lat_out_, stq_peer_acc_, lat_out_, (int64_t) R * L, st);
        cudaEventRecord(h_done_[buf], st);   // fences this parity's staging for the next layer of it
    } else {
        if (h_map_[buf])
            cudaMemcpyAsync(pair_map_, map_h, n_pairs * 4, cudaMemcpyHostToDevice, st);
        else
            put_i32(pair_map_, map_h, n_pairs);
        cudaEventRecord(h_done_[buf], st);   // fences this parity's staging for the next layer of it
        weighted_sum_tokens(pair_rows_, pair_map_, rw_, R, K, L, lat_out_, st);
    }
    t_moe_ms_ += now_ms() - t1;
    return true;
}

}  // namespace basalt::models::hy4flash
