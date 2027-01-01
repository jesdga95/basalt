// src/models/ernie55/session_moe_prompt_stq.cpp - ERNIE-5.5-Flash session: STQ/EXL3 prompt MoE chunk loop.
#include "models/ernie55/session_internal.hpp"

#include <limits>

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
        bool pair1 = false;
        kernels::NativeExpertLayout Lb{};
        core::ExpertTier::Source src{};
    };
    const bool pair1_ok = (big_.stq_pair1_scr != nullptr && (L % 128) == 0 && (F % 128) == 0);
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
        const int gu_t = el.gu_type_of(e), d_t = el.d_type_of(e);
        ae.pair1 = pair1_ok && kernels::cpu::stq_pair_supported(gu_t) && kernels::cpu::stq_pair_supported(d_t);
        ae.Lb = kernels::exl3_expert_layout(gu_t, d_t, L, F);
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

    const bool pure_pair1_peer = (big_.stq_dq_stream == nullptr);
    if (sp && (!ram_list.empty() || !peer_list.empty())) {
        // Pure PAIR1 peer runs fused FP16 block-MMA for all row counts and widens half-size FP16 x locally, so no
        // small experts need to be pulled off peer VRAM. Legacy EXL3 pulls tiny fused experts only when byte-positive.
        bool peer_f16_ok = false;
        if (big_.stq_x_f16 != nullptr) {
            if (pure_pair1_peer) {
                peer_f16_ok = true;
            } else {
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
        }
        if (const prefill::ShareRates* rates = tier->share_rates_for(moe_l)) {
            std::vector<ActiveExp> ram_elig;
            ram_elig.reserve(ram_list.size());
            for (const ActiveExp& ae : ram_list) {
                if (peer_f16_ok && !pure_pair1_peer && ae.ne <= kStqFusedRows) {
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

            const int fused_lim = pure_pair1_peer ? std::numeric_limits<int>::max() : kStqFusedRows;
            auto exp_work = [fused_lim](int64_t ne) -> double {
                return ne > fused_lim ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
            };
            double main_work = 0.0;
            for (const ActiveExp& ae : used) main_work += exp_work(ae.ne);

            std::vector<StqPeerItem> p_items, r_items;
            p_items.reserve(peer_list.size());
            r_items.reserve(ram_elig.size());
            for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes});
            for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes});

            const StqPeerSplit split = plan_stq_peer_split(rates->link0, rates->link1, rates->rows0, rates->rows1, T,
                                                           L, fused_lim, peer_f16_ok, main_work, main_bytes,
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

    // Partition VRAM-resident PAIR1 experts so they launch in large batched groups via fused FP16 block-MMA.
    std::vector<ActiveExp> res_pair1;
    if (pair1_ok && !used.empty()) {
        std::vector<ActiveExp> rest;
        rest.reserve(used.size());
        res_pair1.reserve(used.size());
        for (const ActiveExp& ae : used) {
            if (ae.pair1 && ae.src.dev != nullptr) res_pair1.push_back(ae);
            else rest.push_back(ae);
        }
        used = std::move(rest);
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
    assign_rows(res_pair1);
    assign_rows(used);
    if (sp) assign_rows(peer_list);

    const float one = 1.0f, zero = 0.0f;
    uint16_t* const x_f16 = (uint16_t*) big_.xq1;
    uint16_t* const h_f16 = (uint16_t*) big_.xq2;
    if (big_.stq_dq_stream && cublasSetStream(cublas_, st) != CUBLAS_STATUS_SUCCESS) {
        err = "ernie55: cuBLAS stream failed in STQ prompt";
        return false;
    }
    if (big_.stq_x_f16 && (big_.stq_dq_stream ? (!used.empty() || !peer_list.empty()) : !peer_list.empty()))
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

    auto run_pair1_batch = [&](const prefill::stq::Batch& batch, const int32_t* tok_dev, float* dm_dev) {
        prefill::stq::RunArgs a;
        a.n_embd = L;
        a.n_ff = F;
        a.cap_rows = big_.stq_pair1_cap_rows;
        a.max_group = big_.stq_pair1_max_group;
        a.x = x_lat;
        a.src_ids = tok_dev;
        a.dm = dm_dev;
        a.scratch = big_.stq_pair1_scr;
        a.gate_softcap = g_.gate_softcap;
        a.up_softcap = g_.up_softcap;
        prefill::stq::run(batch, a, st);
    };

    if (!res_pair1.empty()) {
        const int64_t cap_rows = big_.stq_pair1_cap_rows;
        const int max_grp = big_.stq_pair1_max_group;
        n_prompt_dev_ += (int64_t) res_pair1.size();
        for (size_t r0 = 0; r0 < res_pair1.size();) {
            if (res_pair1[r0].ne > cap_rows) {
                const ActiveExp& ae = res_pair1[r0++];
                const int up_t = ae.Lb.up_type >= 0 ? ae.Lb.up_type : ae.Lb.gu_type;
                const prefill::stq::Expert ex =
                    prefill::stq::make_expert(ae.Lb.gu_type, up_t, ae.Lb.d_type, L, F, (const uint8_t*) ae.src.dev);
                for (int64_t s0 = 0; s0 < ae.ne; s0 += cap_rows) {
                    const int nc = (int) std::min<int64_t>(cap_rows, ae.ne - s0);
                    MmqStage& BT = big_.stage[big_.stq_launch_seq++ & 1];
                    cudaMemcpyAsync(BT.tok, tok_h + ae.pos + s0, (size_t) nc * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st);
                    prefill::stq::Batch batch;
                    batch.n = 1;
                    batch.ex[0] = ex;
                    batch.row0[0] = 0;
                    batch.n_rows[0] = nc;
                    run_pair1_batch(batch, BT.tok, big_.pair_rows + (size_t) (ae.pos + s0) * (size_t) L);
                }
                continue;
            }
            const int64_t batch_off = res_pair1[r0].pos;
            int64_t batch_rows = 0;
            prefill::stq::Batch batch;
            while (r0 < res_pair1.size() && batch.n < max_grp) {
                const ActiveExp& ae = res_pair1[r0];
                if (ae.ne > cap_rows) break;
                if (batch.n > 0 && batch_rows + ae.ne > cap_rows) break;
                const int up_t = ae.Lb.up_type >= 0 ? ae.Lb.up_type : ae.Lb.gu_type;
                batch.ex[batch.n] =
                    prefill::stq::make_expert(ae.Lb.gu_type, up_t, ae.Lb.d_type, L, F, (const uint8_t*) ae.src.dev);
                batch.row0[batch.n] = (int32_t) (ae.pos - batch_off);
                batch.n_rows[batch.n] = (int32_t) ae.ne;
                ++batch.n;
                batch_rows += ae.ne;
                ++r0;
            }
            MmqStage& BT = big_.stage[big_.stq_launch_seq++ & 1];
            cudaMemcpyAsync(BT.tok, tok_h + batch_off, (size_t) batch_rows * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            run_pair1_batch(batch, BT.tok, big_.pair_rows + (size_t) batch_off * (size_t) L);
        }
    }

    // Batch experts so each stage[slot].tok upload stays <= kLaunchRows.
    // Single hot experts with ne > kLaunchRows (e.g. pp8192/pp16384) run solo and upload tok per slice.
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
            if (ae.pair1) {
                if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
                const int up_t = ae.Lb.up_type >= 0 ? ae.Lb.up_type : ae.Lb.gu_type;
                const prefill::stq::Expert ex =
                    prefill::stq::make_expert(ae.Lb.gu_type, up_t, ae.Lb.d_type, L, F, (const uint8_t*) blob_dev);
                const int64_t cap_rows = big_.stq_pair1_cap_rows;
                for (int64_t s0 = 0; s0 < ne; s0 += cap_rows) {
                    const int nc = (int) std::min<int64_t>(cap_rows, ne - s0);
                    const int32_t* chunk_tok = BT.tok + local_off + s0;
                    if (solo_large) {
                        cudaMemcpyAsync(BT.tok, tok_h + epos + s0, (size_t) nc * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, st);
                        chunk_tok = BT.tok;
                    }
                    prefill::stq::Batch batch;
                    batch.n = 1;
                    batch.ex[0] = ex;
                    batch.row0[0] = 0;
                    batch.n_rows[0] = nc;
                    run_pair1_batch(batch, chunk_tok, big_.pair_rows + (size_t) (epos + s0) * (size_t) L);
                }
                if (staged) cudaEventRecord(staged->done, st);
                continue;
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

}  // namespace basalt::models::ernie55
