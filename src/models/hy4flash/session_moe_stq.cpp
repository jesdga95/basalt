// src/models/hy4flash/session_moe_stq.cpp - Session STQ/EXL3 prompt MoE: Phase 1 grouped v8, Phase 2 staged fused/dequant, and parallel StqPeerPrefill.
#include "models/hy4flash/session_internal.hpp"

namespace basalt::models::hy4flash {

// The routed experts of a prompt chunk in an EXL3 / STQ-PAIR1 layer: the pairs are sorted by expert, the second card
// (when there is one and the chunk is 64 rows or more) takes its own resident experts plus a rate-priced share of the
// RAM ones, the card's VRAM-resident small experts run in grouped v8 launches, and the rest are staged (a copy from
// their slot, the pinned RAM or the second card), fused over the compressed blob when small, or dequantized to FP16
// for the gate/up GEMM, the clamped SwiGLU and the down GEMM when large. The experts only the pack holds go last, read
// while the others run. An expert's place in pair_rows_ is free: the weighted sum takes a row's experts in its router's
// order through pair_map_, wherever their rows lie.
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
    StqPeerPrefill* const sp = R >= 64 ? stq_peer_for(tl) : nullptr;
    std::vector<ActiveExp> res_small, other, peer_list, ram_list;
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
        if (ae.src.dev && ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
            res_small.push_back(ae);
        else
            other.push_back(ae);
    }

    bool peer_f16_ok = false;
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list so the peer can take the chunk's activations
        // in FP16 (half the copy volume) -- only when the saved bytes outweigh the blobs copied back to the card.
        if (stq_x_f16_ != nullptr) {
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
                                                           sp->peer_scale());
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
    int32_t* const map_h = h_map_[buf] ? h_map_[buf] : (map_h_.resize(n_pairs), map_h_.data());
    int32_t* const tok_h = stq_tok_h_[buf];
    if (tok_h == nullptr) {
        err = "the STQ prompt's token staging is not open";
        return false;
    }
    int64_t pos = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = pos;
            const int32_t i0 = by_off_[(size_t) ae.e], i1 = by_off_[(size_t) ae.e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = by_pairs_[(size_t) idx];
                map_h[(size_t) p] = (int32_t) (pos + (idx - i0));
                tok_h[pos + (idx - i0)] = p / K;
            }
            pos += i1 - i0;
        }
    };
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
    if (stq_x_f16_ && (!other.empty() || !file_exps.empty() || !peer_list.empty()))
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
            pe.n = (int) ae.ne;
            pe.out_off = ae.pos;   // absolute: the rows land at their assigned place in pair_rows_
            peer_ex.push_back(pe);
            prows += ae.ne;
        }
        if (!sp->run(xlat_, R, limit, peer_ex, pair_rows_, st, err, peer_f16_ok ? stq_x_f16_ : nullptr)) return false;
        pj.sp = sp;
        pj.st = st;
        pj.armed = true;
        n_peer_rows_ += prows;
    }

    // Phase 1: the card's VRAM-resident small experts (ne <= kStqFusedRows) batch into grouped v8 launches -- one
    // exl3_in/mid/out pass across every rate per batch, its rows landing at their assigned places in pair_rows_,
    // with gu_ as the grouped kernel's scratch (its rows fit by stq_v8_max_rows_).
    if (!res_small.empty()) {
        const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(L, F);
        uint32_t* const hp_base = stq_v8_h_[buf];
        const size_t v8_host_cap = std::max<size_t>(kMaxV8Words, (size_t) 8 * (size_t) NE + 32);
        const int64_t p1_max_rows = std::min<int64_t>(stq_v8_max_rows_, kLaunchRows);
        size_t plan_off = 0;
        for (size_t b0 = 0; b0 < res_small.size();) {
            size_t b1 = b0;
            int64_t batch_rows = 0;
            while (b1 < res_small.size() && (b1 - b0) < 256 && batch_rows + res_small[b1].ne <= p1_max_rows) {
                batch_rows += res_small[b1].ne;
                ++b1;
            }
            const int ng = (int) (b1 - b0);
            const int64_t batch_pos = res_small[b0].pos;
            std::vector<unsigned long long> ptr((size_t) ng);
            std::vector<int32_t> gstart((size_t) ng + 1);
            std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
            std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
            std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
            int32_t row_cur = 0;
            for (int g = 0; g < ng; ++g) {
                const ActiveExp& ae = res_small[b0 + (size_t) g];
                ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                gstart[(size_t) g] = row_cur;
                row_cur += (int32_t) ae.ne;
                vec_off[(size_t) g] = (uint32_t) (ae.Lb.bytes - vec_bytes);
                dn_off[(size_t) g] = (uint32_t) ae.Lb.down_off;
            }
            gstart[(size_t) ng] = row_cur;
            kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[(size_t) g0]) {
                    if (n_gu >= kStqMaxBuckets) {
                        err = "too many distinct STQ gate/up rates in a prompt batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].Lb.gu_type;
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].Lb.gu_type == t) {
                            gdone[(size_t) g] = 1;
                            gu_idx[(size_t) gpos++] = g;
                        }
                    gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].Lb.up_off};
                }
                if (!ddone[(size_t) g0]) {
                    if (n_d >= kStqMaxBuckets) {
                        err = "too many distinct STQ down rates in a prompt batch";
                        return false;
                    }
                    const int t = res_small[b0 + (size_t) g0].Lb.d_type;
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].Lb.d_type == t) {
                            ddone[(size_t) g] = 1;
                            d_idx[(size_t) dpos++] = g;
                        }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // [ptr(2*ng) | gstart(ng+1) | ng(1) | vec(ng) | dn(ng) | gui(ng) | di(ng)] words: the entries' rows are
            // pair_rows_' identity rows behind batch_pos, their tokens in this batch's staged rows
            const size_t off_start = 2 * (size_t) ng;
            const size_t off_ng = off_start + (size_t) ng + 1;
            const size_t off_vec = off_ng + 1;
            const size_t off_dn = off_vec + (size_t) ng;
            const size_t off_gui = off_dn + (size_t) ng;
            const size_t off_di = off_gui + (size_t) ng;
            const size_t total_words = off_di + (size_t) ng;
            if (total_words > (size_t) kMaxV8Words || plan_off + total_words > v8_host_cap) {
                err = "the STQ prompt's v8 plan staging is too small";
                return false;
            }
            uint32_t* const hp = hp_base + plan_off;
            std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
            std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
            hp[off_ng] = (uint32_t) ng;
            std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
            std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
            std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
            Stage& BT = stage_[launch_++ & 1];
            cudaMemcpyAsync(BT.tok, tok_h + batch_pos, (size_t) batch_rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(ex_plan_, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            auto* const dp = (uint32_t*) ex_plan_;
            kernels::exl3_expert_grouped_v8(L, F, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            pair_ident_ + batch_pos, BT.tok, dp + off_vec, dp + off_dn,
                                            (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, xlat_, gu_,
                                            pair_rows_, st, limit);
            plan_off = (plan_off + total_words + 1) & ~(size_t) 1;
            b0 = b1;
        }
    }

    // Phase 2: the rest, batched so each launch's staged token rows stay within kLaunchRows. A single hot expert
    // with more rows than that (a 32k chunk's) runs alone and uploads its tokens per kStqChunkRows slice. One call
    // queues the launch at `u0` of a list's experts up to `end`, and moves `u0` past it.
    auto launch = [&](const std::vector<ActiveExp>& list, size_t& u0, size_t end) -> bool {
        const int64_t batch_off = list[u0].pos;
        const StqLaunch ln = next_stq_launch(list, u0, end, kLaunchRows);
        Stage& BT = stage_[launch_++ & 1];
        if (!ln.solo)
            cudaMemcpyAsync(BT.tok, tok_h + batch_off, (size_t) ln.rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
        for (size_t i = u0; i < ln.end; ++i) {
            const ActiveExp& ae = list[i];
            const int e = ae.e;
            const int64_t epos = ae.pos;
            const int64_t local_off = epos - batch_off;
            const int64_t ne = ae.ne;
            const void* blob_dev = nullptr;
            Stage* staged = nullptr;
            if (ae.src.dev) {
                blob_dev = ae.src.dev;
                ++n_stage_dev_;
            } else {
                const size_t sslot = (size_t) (stq_stage_seq_++ & 1);
                Stage& B = stq_stage_[sslot];
                staged = &B;
                cudaStreamWaitEvent(copy_, B.done, 0);
                const size_t bsz = (size_t) ae.ebytes;
                if (ae.src.pinned) {
                    cudaMemcpyAsync(B.blobs, ae.src.pinned, bsz, cudaMemcpyHostToDevice, copy_);
                    ++n_stage_bus_;
                } else if (ae.src.peer) {
                    core::PeerExperts* pe = tier_->peer_for(tl);
                    if (!pe) {
                        err = "missing the second card for STQ expert " + std::to_string(e) + " of layer " +
                              std::to_string(l);
                        return false;
                    }
                    cudaMemcpyPeerAsync(B.blobs, m_.device(), ae.src.peer, pe->device(), bsz, copy_);
                    ++n_stage_peer_;
                } else {   // its batch has landed, and the batch's fence keeps the buffer until this copy has
                    cudaMemcpyAsync(B.blobs, ae.file, bsz, cudaMemcpyHostToDevice, copy_);
                    ++n_stage_file_;
                }
                cudaEventRecord(B.copied, copy_);
                blob_dev = B.blobs;
            }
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
                kernels::exl3_expert_grouped(ae.Lb, &dp->ptr, dp->start, &dp->ng, pair_ident_ + epos,
                                             BT.tok + local_off, 1, ne, xlat_, stq_fused_scr_, pair_rows_, st, 1,
                                             limit);
                if (staged) cudaEventRecord(staged->done, st);
                continue;
            }
            // large: FP16 dequant in the double-buffered ring on the dequant stream, the clamped-SwiGLU GEMMs on st
            const int d = (int) (stq_dq_seq_++ & 1);
            if (staged) cudaStreamWaitEvent(stq_dq_stream_, staged->copied, 0);
            cudaStreamWaitEvent(stq_dq_stream_, stq_dq_free_[d], 0);
            kernels::exl3_dequant_gu_f16(ae.Lb, blob_dev, stq_dq_gu_[d], stq_dq_stream_);
            kernels::exl3_dequant_down_f16(ae.Lb, blob_dev, stq_dq_dn_[d], stq_dq_stream_);
            cudaEventRecord(stq_dq_done_[d], stq_dq_stream_);
            if (staged) cudaEventRecord(staged->done, stq_dq_stream_);
            cudaStreamWaitEvent(st, stq_dq_done_[d], 0);
            for (int64_t r0 = 0; r0 < ne;) {
                const int nc = stq_gemm_slice_rows(ne - r0, slice_cap);
                const int32_t* chunk_tok = BT.tok + local_off + r0;
                if (ln.solo) {
                    cudaMemcpyAsync(BT.tok, tok_h + epos + r0, (size_t) nc * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st);
                    chunk_tok = BT.tok;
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
                                     pair_rows_ + (size_t) (epos + r0) * (size_t) L, st)) {
                    err = "the down GEMM failed in the STQ prompt";
                    return false;
                }
                r0 += nc;
            }
            cudaEventRecord(stq_dq_free_[d], st);
        }
        u0 = ln.end;
        return true;
    };
    for (size_t u0 = 0; u0 < other.size();)
        if (!launch(other, u0, other.size())) return false;
    // The pack's experts: a batch lands, the next one's reads start into the other buffer (once the copies out of it have
    // landed), and only then does the batch launch, so the drive is never idle while the host queues.
    for (size_t b0 = 0; b0 < file_exps.size();) {
        const size_t b1 = stq_batch_end(b0, file_exps.size(), (size_t) kStageExperts);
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
    if (h_map_[buf])
        cudaMemcpyAsync(pair_map_, map_h, n_pairs * 4, cudaMemcpyHostToDevice, st);
    else
        put_i32(pair_map_, map_h, n_pairs);
    cudaEventRecord(h_done_[buf], st);   // fences this parity's staging for the next layer of it
    weighted_sum_tokens(pair_rows_, pair_map_, rw_, R, K, L, lat_out_, st);
    t_moe_ms_ += now_ms() - t1;
    return true;
}

}  // namespace basalt::models::hy4flash
