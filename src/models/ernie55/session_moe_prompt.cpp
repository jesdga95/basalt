// src/models/ernie55/session_moe_prompt.cpp - ERNIE-5.5-Flash session: the prompt MoE chunk loop.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

bool ErnieSession::moe_prompt_stq(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                                  std::string& err) {
    core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
    if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

    const double t0 = now_ms();
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const size_t n_pairs = (size_t) T * K;
    const int buf = l & 1;
    cudaStream_t st = stream_;

    if (!ck(cudaEventSynchronize(big_.ev_ids), "moe_prompt_stq ids sync", err)) return false;

    h_cnt_.assign((size_t) NE, 0);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = big_.h_ids[p];
        if (e < 0 || e >= NE) {
            err = "ernie55: router returned out-of-range expert " + std::to_string(e);
            return false;
        }
        ++h_cnt_[(size_t) e];
    }
    h_off_.resize((size_t) NE + 1);
    h_off_[0] = 0;
    for (int e = 0; e < NE; ++e) h_off_[(size_t) e + 1] = h_off_[(size_t) e] + h_cnt_[(size_t) e];
    h_cur_.assign(h_off_.begin(), h_off_.begin() + NE);
    if (h_pairs_.size() < n_pairs) h_pairs_.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = big_.h_ids[p];
        h_pairs_[(size_t) h_cur_[(size_t) e]++] = (int32_t) p;
    }

    struct ActiveExp {
        int e = 0;
        int64_t pos = 0;
        int64_t ne = 0;
        uint64_t ebytes = 0;
        kernels::NativeExpertLayout Lb{};
        core::ExpertTier::Source src{};
    };
    // --gpu-mode peer: chunks >= 64 tokens hand the peer card its own resident experts plus a rate-balanced RAM share;
    // under 64 tokens the per-layer activation copy and row returns cost more than parallel execution saves.
    StqPeerPrefill* const sp = T >= 64 ? stq_peer_for(moe_l) : nullptr;
    std::vector<ActiveExp> used, peer_list, ram_list;
    used.reserve((size_t) NE);
    double main_bytes = 0.0;
    for (int e = 0; e < NE; ++e) {
        if (h_cnt_[(size_t) e] == 0) continue;
        ActiveExp ae;
        ae.e = e;
        ae.ne = (int64_t) h_cnt_[(size_t) e];
        ae.Lb = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), L, F);
        ae.ebytes = el.blob_size(e);
        if (ae.Lb.bytes != ae.ebytes) {
            err = "ernie55: layer " + std::to_string(l) + " expert " + std::to_string(e) +
                  " blob size does not match STQ layout";
            return false;
        }
        ae.src = tier->locate(moe_l, e);
        if (sp) {
            if (ae.src.peer) {
                peer_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev && ae.src.pinned) {
                ram_list.push_back(ae);
                continue;
            }
            if (!ae.src.dev) main_bytes += (double) ae.ebytes;
        }
        used.push_back(ae);
    }

    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy
        // only when the FP16 x_copy byte savings strictly outweigh the extra peer blob copies.
        bool peer_f16_ok = false;
        if (big_.stq_x_f16 != nullptr) {
            uint64_t fused_peer_bytes = 0;
            for (const ActiveExp& ae : peer_list)
                if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
            const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) L * sizeof(uint16_t);
            if (fused_peer_bytes == 0) {
                peer_f16_ok = true;
            } else if (fused_peer_bytes * 2 < x_f16_bytes) {
                size_t w = 0;
                for (size_t i = 0; i < peer_list.size(); ++i) {
                    if (peer_list[i].ne <= kStqFusedRows) {
                        main_bytes += (double) peer_list[i].ebytes;
                        used.push_back(peer_list[i]);
                    } else {
                        peer_list[w++] = peer_list[i];
                    }
                }
                peer_list.resize(w);
                peer_f16_ok = true;
            }
        }
        if (const prefill::ShareRates* rates = tier->share_rates_for(moe_l)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                    main_bytes += (double) ae.ebytes;
                    used.push_back(ae);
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
            for (const ActiveExp& ae : used) main_work += exp_work(ae.ne);

            std::vector<StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes});

            const StqPeerSplit split = plan_stq_peer_split(rates->link0, rates->link1, rates->rows0, rates->rows1, T,
                                                           L, kStqFusedRows, peer_f16_ok, main_work, main_bytes,
                                                           p_items, r_items);
            if (split.pull_from_peer > 0) {
                used.insert(used.end(), peer_list.begin(), peer_list.begin() + (std::ptrdiff_t) split.pull_from_peer);
                peer_list.erase(peer_list.begin(), peer_list.begin() + (std::ptrdiff_t) split.pull_from_peer);
            }
            peer_list.insert(peer_list.end(), ram_elig.begin(),
                             ram_elig.begin() + (std::ptrdiff_t) split.give_from_ram);
            used.insert(used.end(), ram_elig.begin() + (std::ptrdiff_t) split.give_from_ram, ram_elig.end());
        } else {
            used.insert(used.end(), ram_list.begin(), ram_list.end());
        }
    }

    // Wait for prior layer's map/tok H2D and prior parity layer's fused plan H2D before overwriting host staging.
    if (!ck(cudaEventSynchronize(big_.ev_map), "moe_prompt_stq map sync", err)) return false;
    if (big_.stq_h_done[buf] && !ck(cudaEventSynchronize(big_.stq_h_done[buf]), "moe_prompt_stq h_done sync", err))
        return false;

    int32_t* const map_h = big_.h_pair_map;
    int32_t* const tok_h = big_.h_launch_tok;
    int64_t pos = 0;
    auto assign_rows = [&](std::vector<ActiveExp>& list) {
        for (ActiveExp& ae : list) {
            ae.pos = pos;
            const int32_t i0 = h_off_[(size_t) ae.e], i1 = h_off_[(size_t) ae.e + 1];
            for (int32_t idx = i0; idx < i1; ++idx) {
                const int32_t p = h_pairs_[(size_t) idx];
                map_h[(size_t) p] = (int32_t) (pos + (idx - i0));
                tok_h[pos + (idx - i0)] = p / K;
            }
            pos += i1 - i0;
        }
    };
    assign_rows(used);
    if (sp) assign_rows(peer_list);

    const float one = 1.0f, zero = 0.0f;
    uint16_t* const x_f16 = (uint16_t*) big_.xq1;
    uint16_t* const h_f16 = (uint16_t*) big_.xq2;
    if (cublasSetStream(cublas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "ernie55: cuBLAS stream failed in STQ prompt";
        return false;
    }
    if (big_.stq_x_f16 && (!used.empty() || !peer_list.empty()))
        cast_f32_to_f16(x_lat, big_.stq_x_f16, (int64_t) T * L, st);

    bool peer_launched = false;
    struct PeerJoinGuard {
        StqPeerPrefill* sp = nullptr;
        bool* launched = nullptr;
        cudaStream_t st = nullptr;
        ~PeerJoinGuard() {
            if (sp && launched && *launched) {
                std::string ignore;
                sp->join(st, ignore);
                *launched = false;
            }
        }
    } peer_guard{sp, &peer_launched, st};

    if (sp && !peer_list.empty()) {
        std::vector<StqPeerPrefill::Expert> pex;
        pex.reserve(peer_list.size());
        int64_t prows = 0;
        for (const ActiveExp& ae : peer_list) {
            StqPeerPrefill::Expert x1;
            x1.on_peer = ae.src.peer != nullptr;
            x1.blob = x1.on_peer ? (const uint8_t*) ae.src.peer : (const uint8_t*) ae.src.pinned;
            x1.L = ae.Lb;
            x1.ebytes = ae.ebytes;
            x1.tok = tok_h + ae.pos;
            x1.n = (int) ae.ne;
            x1.out_off = ae.pos;
            prows += ae.ne;
            pex.push_back(x1);
        }
        if (!sp->run(x_lat, T, g_.gate_softcap, g_.up_softcap, pex, big_.pair_rows, st, err, big_.stq_x_f16))
            return false;
        peer_launched = true;
        n_prompt_peer_ += (int64_t) pex.size();
        n_prompt_peer_rows_ += prows;
    }

    // Batch experts so each stage[slot].tok upload stays <= kLaunchRows.
    // Single hot experts with ne > kLaunchRows (e.g. pp8192/pp16384) run solo and upload tok per kStqChunkRows slice.
    for (size_t u0 = 0; u0 < used.size();) {
        const int64_t batch_off = used[u0].pos;
        const bool solo_large = used[u0].ne > (int64_t) kLaunchRows;
        size_t u1 = u0;
        int64_t batch_rows = 0;
        if (solo_large) {
            batch_rows = used[u0].ne;
            u1 = u0 + 1;
        } else {
            while (u1 < used.size()) {
                const int64_t ne_next = used[u1].ne;
                if (ne_next > (int64_t) kLaunchRows) break;
                if (u1 > u0 && batch_rows + ne_next > (int64_t) kLaunchRows) break;
                batch_rows += ne_next;
                ++u1;
            }
        }
        MmqStage& BT = big_.stage[big_.stq_launch_seq++ & 1];
        if (!solo_large) {
            cudaMemcpyAsync(BT.tok, tok_h + batch_off, (size_t) batch_rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
        }

        for (size_t i = u0; i < u1; ++i) {
            const ActiveExp& ae = used[i];
            const int e = ae.e;
            const int64_t epos = ae.pos;
            const int64_t local_off = epos - batch_off;
            const int64_t ne = ae.ne;
            const void* blob_dev = nullptr;
            MmqStage* staged = nullptr;
            if (ae.src.dev) {
                blob_dev = ae.src.dev;
                ++n_prompt_dev_;
            } else {
                const size_t sslot = (size_t) (big_.stq_stage_seq++ & 1);
                MmqStage& B = big_.stage[sslot];
                staged = &B;
                cudaStreamWaitEvent(copy_stream_, B.done, 0);
                const size_t bsz = (size_t) ae.ebytes;
                if (ae.src.pinned) {
                    cudaMemcpyAsync(B.blobs, ae.src.pinned, bsz, cudaMemcpyHostToDevice, copy_stream_);
                    ++n_prompt_bus_;
                } else if (ae.src.peer) {
                    core::PeerExperts* pe = tier->peer_for(moe_l);
                    if (!pe) {
                        err = "ernie55: missing peer tier for STQ expert " + std::to_string(e) + " of layer " +
                              std::to_string(l);
                        return false;
                    }
                    cudaMemcpyPeerAsync(B.blobs, dev_, ae.src.peer, pe->device(), bsz, copy_stream_);
                    ++n_prompt_bus_;
                } else {
                    // Host-fence prior H2D from stq_stage_host[sslot] before pread overwrites it.
                    if (!ck(cudaEventSynchronize(B.copied), "moe_prompt_stq stage sync", err)) return false;
                    const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                    if (!platform::pread_all(m_.fd(), big_.stq_stage_host[sslot], bsz, off)) {
                        err = "ernie55: failed to read STQ expert " + std::to_string(e) + " of layer " +
                              std::to_string(l);
                        return false;
                    }
                    cudaMemcpyAsync(B.blobs, big_.stq_stage_host[sslot], bsz, cudaMemcpyHostToDevice, copy_stream_);
                    ++n_prompt_file_;
                }
                cudaEventRecord(B.copied, copy_stream_);
                blob_dev = B.blobs;
            }
            if (ne <= kStqFusedRows) {
                if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
                const size_t pslot = (size_t) buf * (size_t) NE + (size_t) e;
                StqFusedPlan& hp = big_.h_stq_fused_plan[pslot];
                hp.ptr = (unsigned long long) blob_dev;
                hp.start[0] = 0;
                hp.start[1] = (int32_t) ne;
                hp.ng = 1;
                StqFusedPlan* dp = big_.stq_fused_plan + pslot;
                cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
                kernels::exl3_expert_grouped(ae.Lb, &dp->ptr, dp->start, &dp->ng, big_.pair_ident + epos,
                                             BT.tok + local_off, 1, ne, x_lat, big_.stq_fused_scr, big_.pair_rows, st,
                                             1, 0.f, g_.gate_softcap, g_.up_softcap);
                if (staged) cudaEventRecord(staged->done, st);
                continue;
            }
            const int d = (int) (big_.stq_dq_seq++ & 1);
            if (staged) cudaStreamWaitEvent(big_.stq_dq_stream, staged->copied, 0);
            cudaStreamWaitEvent(big_.stq_dq_stream, big_.stq_dq_free[d], 0);
            kernels::exl3_dequant_gu_f16(ae.Lb, blob_dev, big_.stq_dq_gu[d], big_.stq_dq_stream);
            kernels::exl3_dequant_down_f16(ae.Lb, blob_dev, big_.stq_dq_dn[d], big_.stq_dq_stream);
            cudaEventRecord(big_.stq_dq_done[d], big_.stq_dq_stream);
            if (staged) cudaEventRecord(staged->done, big_.stq_dq_stream);
            cudaStreamWaitEvent(st, big_.stq_dq_done[d], 0);
            for (int64_t r0 = 0; r0 < ne; r0 += kStqChunkRows) {
                const int nc = (int) std::min<int64_t>(kStqChunkRows, ne - r0);
                const int32_t* chunk_tok = BT.tok + local_off + r0;
                if (solo_large) {
                    cudaMemcpyAsync(BT.tok, tok_h + epos + r0, (size_t) nc * sizeof(int32_t), cudaMemcpyHostToDevice,
                                    st);
                    chunk_tok = BT.tok;
                }
                if (big_.stq_x_f16) gather_f16(big_.stq_x_f16, chunk_tok, x_f16, nc, L, st);
                else gather_f32_to_f16(x_lat, chunk_tok, x_f16, nc, L, st);
                if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * F, nc, L, &one, big_.stq_dq_gu[d], CUDA_R_16F,
                                 L, x_f16, CUDA_R_16F, L, &zero, big_.gu, CUDA_R_32F, 2 * F, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "ernie55: cuBLAS gate/up GEMM failed in STQ prompt";
                    return false;
                }
                situ_glu_interleaved_f16((const float*) big_.gu, h_f16, nc, F, g_.gate_softcap, g_.up_softcap, st);
                if (cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, L, nc, F, &one, big_.stq_dq_dn[d], CUDA_R_16F, F,
                                 h_f16, CUDA_R_16F, F, &zero, big_.pair_rows + (size_t) (epos + r0) * (size_t) L,
                                 CUDA_R_32F, L, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "ernie55: cuBLAS down GEMM failed in STQ prompt";
                    return false;
                }
            }
            cudaEventRecord(big_.stq_dq_free[d], st);
        }
        u0 = u1;
    }

    if (peer_launched) {
        const double tw = now_ms();
        peer_launched = false;
        if (!sp->join(st, err)) return false;
        t_prompt_peer_wait_ms_ += now_ms() - tw;
    }

    cudaMemcpyAsync(big_.pair_map, map_h, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaEventRecord(big_.ev_map, st);
    if (big_.stq_h_done[buf]) cudaEventRecord(big_.stq_h_done[buf], st);
    weighted_sum_mapped_f32(big_.pair_rows, big_.pair_map, exp_w, T, K, L, lat_sum, st);
    t_prompt_moe_ms_ += now_ms() - t0;
    return true;
}

bool ErnieSession::moe_prompt(int l, int moe_l, int T, const float* x_lat, const float* exp_w, float* lat_sum,
                std::string& err) {
    if (layer_is_exl3(m_.pack().experts[(size_t) l]))
        return moe_prompt_stq(l, moe_l, T, x_lat, exp_w, lat_sum, err);
    namespace mmq = prefill::mmq;
    core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
    if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

    const double t0 = now_ms();
    const int K = g_.n_used, L = g_.n_latent, F = g_.n_ff_exp, NE = g_.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, L, F);

    const size_t n_pairs = (size_t) T * K;
    if (!ck(cudaEventSynchronize(big_.ev_ids), "moe_prompt ids sync", err)) return false;

    // Flat CSR counting-sort bucketing (zero heap allocations per layer, identical ascending pair order)
    h_cnt_.assign((size_t) NE, 0);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = big_.h_ids[p];
        if (e < 0 || e >= NE) {
            err = "ernie55: router returned out-of-range expert " + std::to_string(e);
            return false;
        }
        ++h_cnt_[(size_t) e];
    }
    h_off_.resize((size_t) NE + 1);
    h_off_[0] = 0;
    for (int e = 0; e < NE; ++e) h_off_[(size_t) e + 1] = h_off_[(size_t) e] + h_cnt_[(size_t) e];
    h_cur_.assign(h_off_.begin(), h_off_.begin() + NE);
    if (h_pairs_.size() < n_pairs) h_pairs_.resize(n_pairs);
    for (size_t p = 0; p < n_pairs; ++p) {
        const int32_t e = big_.h_ids[p];
        h_pairs_[(size_t) h_cur_[(size_t) e]++] = (int32_t) p;
    }

    // Join this layer's prefill expert ring BEFORE the PeerShare split so experts already copied into GPU 0's
    // ring stay on GPU 0 (counted with 0 remaining bus bytes) instead of being reassigned and copied again to GPU 1.
    const bool ringed = ring_ && T >= kRingRows && ring_ready(moe_l);
    const std::vector<int32_t>* rpos_ptr = ringed ? &ring_pos_[moe_l & 1] : nullptr;

    // Plan GPU 1 (PeerShare) split: GPU 1 takes its own resident experts + balanced RAM share via peer_take.
    // Interleave heavy and light RAM experts so every prefix [0..k) has the same average row density as the
    // remaining suffix, letting peer_take balance BOTH compute rows and PCIe blob bytes 50/50 across both GPUs.
    prefill::PeerShare* share = active_share(moe_l, tier);
    const bool had_prepared = (share != nullptr && peer_prepared_ == moe_l);
    peer_prepared_ = -1;
    std::vector<uint8_t> away((size_t) NE, 0);
    if (share) {
        std::vector<int> ram_all;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = NE - 1; e >= 0; --e) {
            const int64_t nr = h_cnt_[(size_t) e];
            if (nr == 0) continue;
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            const bool in_ring = rpos_ptr && (size_t) e < rpos_ptr->size() && (*rpos_ptr)[(size_t) e] >= 0;
            if (src.peer) {
                away[(size_t) e] = 1;
                peer_rows += nr;
            } else if (src.pinned && !src.dev && !in_ring) {
                ram_all.push_back(e);
            } else {
                main_rows += nr;
                if (!src.dev && !in_ring) main_bytes += (double) el.blob_bytes;
            }
        }
        std::sort(ram_all.begin(), ram_all.end(),
                  [&](int a, int b) { return h_cnt_[(size_t) a] > h_cnt_[(size_t) b]; });
        std::vector<int> ram;
        std::vector<int64_t> ram_rows;
        ram.reserve(ram_all.size());
        ram_rows.reserve(ram_all.size());
        size_t lo = 0, hi = ram_all.size();
        while (lo < hi) {
            const int e_hi = ram_all[lo++];
            ram.push_back(e_hi);
            ram_rows.push_back((int64_t) h_cnt_[(size_t) e_hi]);
            if (lo < hi) {
                const int e_lo = ram_all[--hi];
                ram.push_back(e_lo);
                ram_rows.push_back((int64_t) h_cnt_[(size_t) e_lo]);
            }
        }
        const int take = share_peer_take(moe_l, tier, ram_rows, main_rows, main_bytes, peer_rows);
        for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
    }

    // Order peer experts with GPU-1 resident experts FIRST (ascending id) to match PeerShare::prepare() prefix,
    // followed by peer_take RAM experts.
    std::vector<int> used, peer;
    used.reserve((size_t) NE);
    peer.reserve((size_t) NE);
    if (share) {
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            if (src.peer && (h_cnt_[(size_t) e] > 0 || had_prepared)) peer.push_back(e);
        }
        for (int e = 0; e < NE; ++e) {
            if (h_cnt_[(size_t) e] == 0) continue;
            if (away[(size_t) e]) {
                if (!tier->locate(moe_l, e).peer) peer.push_back(e);
            } else {
                used.push_back(e);
            }
        }
    } else {
        for (int e = 0; e < NE; ++e)
            if (h_cnt_[(size_t) e] > 0) used.push_back(e);
    }

    // Optional CPU helper ONLY for short prompts (T <= 256): offload 1..4-row RAM experts in parallel
    struct CpuWork {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> pair, act_tok;
        int64_t at = 0;
        std::thread th;
        void join() { if (th.joinable()) th.join(); }
        ~CpuWork() { join(); }
    } cpu;

    if (T <= kCpuShortLimit && tier->pool()) {
        int bus = 0;
        for (int e : used) {
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            bus += (src.pinned && !src.dev);
        }
        if (bus > 2) {
            if (!cpu_rows_) {
                if (cudaMallocHost((void**) &cpu_rows_, (size_t) kCpuMaxRows * L * sizeof(float)) != cudaSuccess ||
                    cudaMallocHost((void**) &cpu_x_, (size_t) kCpuShortLimit * L * sizeof(float)) != cudaSuccess ||
                    !(cpu_act_ = (uint8_t*) platform::alloc_aligned((size_t) kCpuShortLimit * kernels::cpu::kNativeActBytes, 64))) {
                    err = "ernie55: out of host memory for short-prompt CPU share";
                    return false;
                }
            }
            std::vector<int> cand, cand_rows;
            int crow = 0;
            for (int c = 1; c <= kCpuMaxRowPerExp; ++c) {
                for (int e : used) {
                    const core::ExpertTier::Source src = tier->locate(moe_l, e);
                    if (!src.pinned || src.dev || h_cnt_[(size_t) e] != c || crow + c > kCpuMaxRows) continue;
                    cand.push_back(e);
                    cand_rows.push_back(c);
                    crow += c;
                }
            }
            int take = 0, rsum = 0;
            while (take < (int) cand.size() && rsum + cand_rows[(size_t) take] <= bus - take - 1)
                rsum += cand_rows[(size_t) take++];
            if (take > 0) {
                std::vector<uint8_t> taken((size_t) NE, 0);
                std::vector<int32_t> tok_slot((size_t) T, -1);
                int out_row = 0;
                for (int ci = 0; ci < take; ++ci) {
                    const int e = cand[(size_t) ci], c = cand_rows[(size_t) ci];
                    const core::ExpertTier::Source src = tier->locate(moe_l, e);
                    kernels::cpu::ExpertJobMulti j;
                    j.blob = src.pinned;
                    j.nt = c;
                    const int32_t* ep = h_pairs_.data() + h_off_[(size_t) e];
                    for (int i = 0; i < c; ++i) {
                        const int32_t p = ep[i], t = p / K;
                        if (tok_slot[(size_t) t] < 0) {
                            tok_slot[(size_t) t] = (int32_t) cpu.act_tok.size();
                            cpu.act_tok.push_back(t);
                        }
                        j.nact[i] = cpu_act_ + (size_t) tok_slot[(size_t) t] * kernels::cpu::kNativeActBytes;
                        j.out[i] = cpu_rows_ + (size_t) out_row * L;
                        cpu.pair.push_back(p);
                        ++out_row;
                    }
                    cpu.jobs.push_back(j);
                    taken[(size_t) e] = 1;
                }
                used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return taken[(size_t) e] != 0; }),
                           used.end());
                cudaStreamWaitEvent(copy_stream_, big_.ev_xlat, 0);
                cudaMemcpyAsync(cpu_x_, x_lat, (size_t) T * L * sizeof(float), cudaMemcpyDeviceToHost, copy_stream_);
                if (!ck(cudaStreamSynchronize(copy_stream_), "moe_prompt cpu_x sync", err)) return false;
                n_prompt_cpu_ += (int64_t) cpu.jobs.size();
                n_prompt_cpu_rows_ += (int64_t) cpu.pair.size();
                cpu.th = std::thread([this, tier, moe_l, &cpu, L] {
                    const kernels::cpu::NativeFmt& f = tier->fmt(moe_l);
                    for (size_t i = 0; i < cpu.act_tok.size(); ++i)
                        kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) cpu.act_tok[i] * L,
                                                       cpu_act_ + i * kernels::cpu::kNativeActBytes);
                    tier->pool()->run_split_multi_native(f, cpu.jobs.data(), (int) cpu.jobs.size());
                });
            }
        }
    }

    // Ensure previous layer's async H2D of h_pair_map / h_launch_tok / h_launch_bounds finished before overwriting
    if (!ck(cudaEventSynchronize(big_.ev_map), "moe_prompt map sync", err)) return false;

    // Compute row layout in big_.pair_rows: [GPU 0 used rows | GPU 1 peer rows | CPU rows]
    int64_t main_total = 0, peer_total = 0;
    for (int e : used) main_total += h_cnt_[(size_t) e];
    for (int e : peer) peer_total += h_cnt_[(size_t) e];
    int32_t* map_h = big_.h_pair_map;

    if (!cpu.jobs.empty()) {
        cpu.at = main_total + peer_total;
        for (size_t i = 0; i < cpu.pair.size(); ++i) map_h[(size_t) cpu.pair[i]] = (int32_t) (cpu.at + (int64_t) i);
    }

    // Launch GPU 1 PeerShare asynchronously while GPU 0 runs its double-buffered MMQ groups
    if (!peer.empty()) {
        peer_tok_flat_.clear();
        peer_tok_flat_.reserve((size_t) peer_total);
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(peer.size());
        int64_t end = main_total;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            const size_t tok_off = peer_tok_flat_.size();
            const int32_t cnt = h_cnt_[(size_t) e];
            const int32_t* ep = h_pairs_.data() + h_off_[(size_t) e];
            for (int32_t j = 0; j < cnt; ++j) {
                const int32_t p = ep[j];
                peer_tok_flat_.push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            x1.tok = cnt > 0 ? peer_tok_flat_.data() + tok_off : nullptr;
            x1.n = cnt;
            ex.push_back(x1);
        }
        if (!share->run(make_share_layer(moe_l), x_lat, T, ex, big_.pair_rows + (size_t) main_total * L, stream_, err))
            return false;
        n_prompt_peer_ += (int64_t) peer.size();
        n_prompt_peer_rows_ += peer_total;
    }

    // Quantize x_lat ONCE for all T rows on stream_, then gather per GPU-0 launch via mmq::gather_q8
    if (!used.empty()) mmq::quantize(x_lat, nullptr, big_.xq_lat, el.gu_type, L, L, T, stream_);

    // The pre-packed launch tables and the double-buffered stage alternate from counters the ring's direct
    // launches and the staged overflow experts share, so the two paths continue seamlessly into each other.
    int32_t tok_cur = 0, bnd_cur = 0;
    int64_t pos_cur = 0;
    int launch_idx = 0;

    // A prompt chunk of >= kRingRows rows routes to (almost) every expert: those whose blobs the ring already
    // packed on ring_stream_ (while earlier layers computed) launch their MMQ straight from the ring slot; the
    // overflow experts keep the copy_stream_ staging below. Bit-identical either way: the same blob bytes at the
    // same stride, the same tok/bounds row layout (a gap between packed slots runs as empty bounds entries), the
    // same row mapping and weighted sum.
    if (ringed && moe_l + 1 < m_.tier_n(card_) && ring_layer_[(moe_l + 1) & 1] != moe_l + 1)
        ring_start(moe_l + 1);   // the next layer's copies queue on ring_stream_ while this layer's MMQ runs
    if (ringed) {
        const int slot = moe_l & 1;
        cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
        const uint8_t* rbase = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        const std::vector<int32_t>& rpos = ring_pos_[slot];
        std::vector<int> in_ring, rest;
        in_ring.reserve(used.size());
        rest.reserve(used.size());
        for (int e : used) {
            if ((size_t) e < rpos.size() && rpos[(size_t) e] >= 0) in_ring.push_back(e);
            else rest.push_back(e);
        }
        used = std::move(rest);
        n_prompt_ring_ += (int64_t) in_ring.size();
        // ascending packed slot: every launch walks the ring from a low position to strictly higher ones
        std::sort(in_ring.begin(), in_ring.end(),
                  [&](int a, int b) { return rpos[(size_t) a] < rpos[(size_t) b]; });

        // Flatten the ringed experts into slices of <= kLaunchRows just like the staged path below
        struct RingSlice {
            int e;
            int32_t off;
            int32_t n;
        };
        std::vector<RingSlice> rslices;
        rslices.reserve(in_ring.size());
        for (int e : in_ring) {
            const int32_t total_c = h_cnt_[(size_t) e];
            for (int32_t off = 0; off < total_c; off += kLaunchRows)
                rslices.push_back({e, off, std::min<int32_t>(kLaunchRows, total_c - off)});
        }
        for (size_t rb0 = 0; rb0 < rslices.size();) {
            const int p0 = rpos[(size_t) rslices[rb0].e];
            size_t rb1 = rb0;
            int64_t rows = 0, max_rows = 0;
            while (rb1 < rslices.size() && rpos[(size_t) rslices[rb1].e] < p0 + kStageExperts) {
                if (rb1 > rb0 && rslices[rb1].e == rslices[rb1 - 1].e) break;
                const int64_t c = rslices[rb1].n;
                if (rb1 > rb0 && rows + c > kLaunchRows) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++rb1;
            }
            const int nb = rpos[(size_t) rslices[rb1 - 1].e] - p0 + 1;   // packed slots, gaps included
            const int32_t tok_off = tok_cur, bnd_off = bnd_cur;
            int32_t ntok = 0;
            if (!bounds_fit(big_, bnd_cur, nb, err)) return false;   // the launch writes 1 + nb entries here
            big_.h_launch_bounds[bnd_cur++] = 0;
            size_t cur = rb0;
            for (int q = 0; q < nb; ++q) {
                if (cur < rb1 && rpos[(size_t) rslices[cur].e] == p0 + q) {   // a gap expert keeps empty bounds
                    const RingSlice& sl = rslices[cur];
                    const int32_t* ep = h_pairs_.data() + h_off_[(size_t) sl.e] + sl.off;
                    for (int32_t j = 0; j < sl.n; ++j) {
                        const int32_t p = ep[j];
                        map_h[(size_t) p] = (int32_t) (pos_cur + ntok);
                        big_.h_launch_tok[tok_cur++] = p / K;
                        ++ntok;
                    }
                    ++cur;
                }
                big_.h_launch_bounds[bnd_cur++] = ntok;
            }

            // The tok/bounds tables ride stream_ (which owns them); the blobs are already on the card, so this
            // launch reads them straight from its ring slot instead of a stage_[2] blob buffer.
            MmqStage& B = big_.stage[launch_idx++ & 1];
            cudaMemcpyAsync(B.tok, big_.h_launch_tok + tok_off, (size_t) rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.bounds, big_.h_launch_bounds + bnd_off, (size_t) (nb + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream_);
            mmq::gather_q8(big_.xq_lat, T, B.tok, big_.xq1, rows, L, stream_);
            const uint8_t* w = rbase + (size_t) p0 * stride_;
            mmq::Product p;
            p.w = w;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) F;
            p.w_cols = L;
            p.expert_bytes = stride_;
            p.n = nb;
            p.xq = big_.xq1;
            p.bounds = B.bounds;
            p.ids = big_.pair_ident;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = big_.gu;
            p.ld_dst = p.w_rows;
            mmq_->run(p, stream_);

            mmq::swiglu(big_.gu, big_.h, rows, F, /*interleaved=*/false, stream_, nullptr, nullptr, 0,
                        mmq::SwigluForm{g_.gate_softcap, g_.up_softcap});

            mmq::quantize(big_.h, nullptr, big_.xq2, el.d_type, F, F, rows, stream_);
            mmq::Product d;
            d.w = w + lay.down_off;
            d.type = el.d_type;
            d.w_rows = L;
            d.w_cols = F;
            d.expert_bytes = stride_;
            d.n = nb;
            d.xq = big_.xq2;
            d.bounds = B.bounds;
            d.ids = big_.pair_ident + pos_cur;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = big_.pair_rows;
            d.ld_dst = L;
            mmq_->run(d, stream_);
            cudaEventRecord(B.done, stream_);   // the overflow staging may recycle B only once its MMQ is done
            pos_cur += rows;
            rb0 = rb1;
        }
        cudaEventRecord(ring_done_[slot], stream_);   // the slot's ring bytes are read: it may be refilled
    }

    // Flatten GPU-0 experts into slices of <= kLaunchRows so even a single super-hot expert at wide chunks never overruns
    struct UsedSlice {
        int e;
        int32_t off;
        int32_t n;
    };
    std::vector<UsedSlice> slices;
    slices.reserve(used.size());
    for (int e : used) {
        const int32_t total_c = h_cnt_[(size_t) e];
        for (int32_t off = 0; off < total_c; off += kLaunchRows) {
            slices.push_back({e, off, std::min<int32_t>(kLaunchRows, total_c - off)});
        }
    }

    // Pre-pack all GPU-0 launch tok/bounds into pinned host tables once so the staging loop needs ZERO host syncs
    struct LaunchPlan {
        size_t b0;
        int nb;
        int64_t rows, max_rows, pos;
        int32_t tok_off, bnd_off;
    };
    std::vector<LaunchPlan> plans;
    plans.reserve((slices.size() + kStageExperts - 1) / kStageExperts + 4);
    for (size_t b0 = 0; b0 < slices.size();) {
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < slices.size() && nb < kStageExperts) {
            const int64_t c = slices[b0 + (size_t) nb].n;
            if (nb > 0 && rows + c > kLaunchRows) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        const int32_t tok_off = tok_cur, bnd_off = bnd_cur;
        int32_t ntok = 0;
        if (!bounds_fit(big_, bnd_cur, nb, err)) return false;   // the launch writes 1 + nb entries here
        big_.h_launch_bounds[bnd_cur++] = 0;
        for (int q = 0; q < nb; ++q) {
            const UsedSlice& sl = slices[b0 + (size_t) q];
            const int32_t* ep = h_pairs_.data() + h_off_[(size_t) sl.e] + sl.off;
            for (int32_t j = 0; j < sl.n; ++j) {
                const int32_t p = ep[j];
                map_h[(size_t) p] = (int32_t) (pos_cur + ntok);
                big_.h_launch_tok[tok_cur++] = p / K;
                ++ntok;
            }
            big_.h_launch_bounds[bnd_cur++] = ntok;
        }
        plans.push_back({b0, nb, rows, max_rows, pos_cur, tok_off, bnd_off});
        pos_cur += rows;
        b0 += (size_t) nb;
    }

    // GPU 0 double-buffered staging on copy_stream_ overlapped with Blackwell Tensor-Core MMQ on stream_
    // (and 8-thread parallel file prefetch overlapped with PCIe H2D + GPU MMQ when spilled experts exist).
    const uint64_t layer_file_off = m_.pack().experts_range.offset + el.offset;
    bool bounce_busy[2] = {false, false};
    struct BounceDrain {
        PromptFileReader& reader;
        PromptBufs& bufs;
        bool (&busy)[2];
        ~BounceDrain() {
            std::string ign;
            (void) reader.wait(ign);
            for (int s = 0; s < 2; ++s) {
                if (busy[s] && bufs.stage[s].copied) (void) cudaEventSynchronize(bufs.stage[s].copied);
            }
        }
    } bounce_drain{file_reader_, big_, bounce_busy};
    auto collect_file_jobs = [&](const LaunchPlan& lp, PromptFileReader::Job out_jobs[kStageExperts]) -> int {
        int nf = 0;
        for (int q = 0; q < lp.nb; ++q) {
            const int e = slices[lp.b0 + (size_t) q].e;
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            if (!src.dev && !src.pinned && !src.peer) out_jobs[nf++] = {e, q};
        }
        return nf;
    };
    auto start_file_prefetch = [&](int slot, const LaunchPlan& lp) -> bool {
        PromptFileReader::Job fjobs[kStageExperts];
        const int nf = collect_file_jobs(lp, fjobs);
        if (nf == 0) return true;
        if (!ensure_file_bounce(err)) return false;
        if (bounce_busy[slot]) {
            if (!ck(cudaEventSynchronize(big_.stage[slot].copied), "file bounce wait", err)) return false;
            bounce_busy[slot] = false;
        }
        file_reader_.start(m_.fd(), layer_file_off, el.blob_bytes, stride_, file_bounce_[slot], fjobs, nf);
        return true;
    };

    if (!plans.empty() && !start_file_prefetch(launch_idx & 1, plans[0])) return false;

    for (size_t li = 0; li < plans.size(); ++li) {
        const LaunchPlan& lp = plans[li];
        const int cur = launch_idx++ & 1;
        const int nxt = cur ^ 1;
        MmqStage& B = big_.stage[cur];

        if (!file_reader_.wait(err)) return false;

        cudaStreamWaitEvent(copy_stream_, B.done, 0);
        bool used_bounce = false;
        for (int q = 0; q < lp.nb; ++q) {
            const int e = slices[lp.b0 + (size_t) q].e;
            uint8_t* dst = B.blobs + (size_t) q * stride_;
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_stream_);
                ++n_prompt_dev_;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_stream_);
                ++n_prompt_bus_;
            } else if (src.peer) {
                core::PeerExperts* pe = tier->peer_for(moe_l);
                cudaMemcpyPeerAsync(dst, dev_, src.peer, pe->device(), el.blob_bytes, copy_stream_);
            } else {
                uint8_t* b = file_bounce_[cur] + (size_t) q * stride_;
                cudaMemcpyAsync(dst, b, el.blob_bytes, cudaMemcpyHostToDevice, copy_stream_);
                ++n_prompt_file_;
                used_bounce = true;
            }
        }
        cudaEventRecord(B.copied, copy_stream_);
        if (used_bounce) bounce_busy[cur] = true;

        cudaStreamWaitEvent(stream_, B.copied, 0);
        cudaMemcpyAsync(B.tok, big_.h_launch_tok + lp.tok_off, (size_t) lp.rows * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(B.bounds, big_.h_launch_bounds + lp.bnd_off, (size_t) (lp.nb + 1) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream_);

        mmq::gather_q8(big_.xq_lat, T, B.tok, big_.xq1, lp.rows, L, stream_);
        mmq::Product p;
        p.w = B.blobs;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) F;
        p.w_cols = L;
        p.expert_bytes = stride_;
        p.n = lp.nb;
        p.xq = big_.xq1;
        p.bounds = B.bounds;
        p.ids = big_.pair_ident;
        p.total_rows = lp.rows;
        p.max_rows = lp.max_rows;
        p.dst = big_.gu;
        p.ld_dst = p.w_rows;
        mmq_->run(p, stream_);

        mmq::swiglu(big_.gu, big_.h, lp.rows, F, /*interleaved=*/false, stream_, nullptr, nullptr, 0,
                    mmq::SwigluForm{g_.gate_softcap, g_.up_softcap});

        mmq::quantize(big_.h, nullptr, big_.xq2, el.d_type, F, F, lp.rows, stream_);
        mmq::Product d;
        d.w = B.blobs + lay.down_off;
        d.type = el.d_type;
        d.w_rows = L;
        d.w_cols = F;
        d.expert_bytes = stride_;
        d.n = lp.nb;
        d.xq = big_.xq2;
        d.bounds = B.bounds;
        d.ids = big_.pair_ident + lp.pos;
        d.total_rows = lp.rows;
        d.max_rows = lp.max_rows;
        d.dst = big_.pair_rows;
        d.ld_dst = L;
        mmq_->run(d, stream_);
        cudaEventRecord(B.done, stream_);

        if (li + 1 < plans.size() && !start_file_prefetch(nxt, plans[li + 1])) return false;
    }
    for (int s = 0; s < 2; ++s) {
        if (bounce_busy[s]) {
            bounce_busy[s] = false;
            if (!ck(cudaEventSynchronize(big_.stage[s].copied), "file bounce drain", err)) return false;
        }
    }

    const double tw0 = now_ms();
    if (!peer.empty() && !share->join(stream_, err)) return false;
    t_prompt_peer_wait_ms_ += now_ms() - tw0;
    if (T >= kPeerPrepareRows && l + 1 < g_.n_layers) prepare_peer(moe_l + 1, tier);

    if (!cpu.jobs.empty()) {
        cpu.join();
        cudaMemcpyAsync(big_.pair_rows + (size_t) cpu.at * L, cpu_rows_,
                        cpu.pair.size() * (size_t) L * sizeof(float), cudaMemcpyHostToDevice, stream_);
    }

    cudaMemcpyAsync(big_.pair_map, map_h, n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(big_.ev_map, stream_);
    weighted_sum_mapped_f32(big_.pair_rows, big_.pair_map, exp_w, T, K, L, lat_sum, stream_);
    t_prompt_moe_ms_ += now_ms() - t0;
    return true;
}

}  // namespace basalt::models::ernie55
