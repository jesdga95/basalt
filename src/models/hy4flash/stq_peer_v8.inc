// src/models/hy4flash/stq_peer_v8.inc - grouped v8 batch for peer-resident small experts, part of StqPeerPrefill::Impl.
    // Batches a contiguous run [b0, b1) of peer-resident small experts (on_peer && n <= kFusedRows) into a single
    // exl3_expert_grouped_v8 launch + single contiguous return copy, matching main GPU Phase 1.
    bool queue_v8_batch(const Job& job, size_t b0, size_t b1, int64_t tok_off, int64_t batch_rows, size_t plan_ring,
                        size_t& v8_plan_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const int ng = (int) (b1 - b0);
        const size_t vec_bytes = basalt::kernels::cpu::exl3_vec_bytes(n, ff);

        std::vector<unsigned long long> ptr((size_t) ng);
        std::vector<int32_t> gstart((size_t) ng + 1);
        std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
        std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
        std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
        int32_t row_cur = 0;
        for (int g = 0; g < ng; ++g) {
            const StqPeerPrefill::Expert& e = job.experts[b0 + (size_t) g];
            ptr[(size_t) g] = (unsigned long long) e.blob;
            gstart[(size_t) g] = row_cur;
            row_cur += (int32_t) e.n;
            vec_off[(size_t) g] = (uint32_t) (e.L.bytes - vec_bytes);
            dn_off[(size_t) g] = (uint32_t) e.L.down_off;
        }
        gstart[(size_t) ng] = row_cur;

        basalt::kernels::Exl3RateBucket gu_b[kMaxV8Buckets], d_b[kMaxV8Buckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[(size_t) g0]) {
                if (n_gu >= kMaxV8Buckets) {
                    failc("too many distinct STQ gate/up rates in a peer v8 batch");
                    return false;
                }
                const int t = job.experts[b0 + (size_t) g0].L.gu_type;
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[(size_t) g] && job.experts[b0 + (size_t) g].L.gu_type == t) {
                        gdone[(size_t) g] = 1;
                        gu_idx[(size_t) gpos++] = g;
                    }
                gu_b[n_gu++] = {t, off, gpos - off, job.experts[b0 + (size_t) g0].L.up_off};
            }
            if (!ddone[(size_t) g0]) {
                if (n_d >= kMaxV8Buckets) {
                    failc("too many distinct STQ down rates in a peer v8 batch");
                    return false;
                }
                const int t = job.experts[b0 + (size_t) g0].L.d_type;
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[(size_t) g] && job.experts[b0 + (size_t) g].L.d_type == t) {
                        ddone[(size_t) g] = 1;
                        d_idx[(size_t) dpos++] = g;
                    }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }

        const size_t off_start = 2 * (size_t) ng;
        const size_t off_ng = off_start + (size_t) ng + 1;
        const size_t off_vec = off_ng + 1;
        const size_t off_dn = off_vec + (size_t) ng;
        const size_t off_gui = off_dn + (size_t) ng;
        const size_t off_di = off_gui + (size_t) ng;
        const size_t total_words = off_di + (size_t) ng;
        if (total_words > kMaxV8Words) {
            failc("peer v8 plan exceeds staging cap");
            return false;
        }
        if (v8_plan_off + total_words > kMaxV8Words) {
            if (!ck(cudaEventRecord(plan_safe_ev_[plan_ring], comp_st_), "record v8 plan_wrap")) return false;
            if (!ck(cudaEventSynchronize(plan_safe_ev_[plan_ring]), "wait v8 plan_wrap")) return false;
            v8_plan_off = 0;
        }
        uint32_t* const hp = h_v8_plan_[plan_ring] + v8_plan_off;
        std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
        std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
        hp[off_ng] = (uint32_t) ng;
        std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
        std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
        std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
        std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));

        uint32_t* const dp = d_v8_plan_ + plan_ring * kMaxV8Words + v8_plan_off;
        v8_plan_off = (v8_plan_off + total_words + 1) & ~(size_t) 1;
        if (!ck(cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, comp_st_),
                "upload peer v8 plan"))
            return false;

        const int ob = (int) (out_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        basalt::kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                d_ident_, d_tok_ + tok_off, dp + off_vec, dp + off_dn,
                                                (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                                (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, d_x_, d_gu_,
                                                d_out_[ob], comp_st_, job.swiglu_limit);
        if (reduce_on_peer_) {
            for (int g = 0; g < ng; ++g) {
                const int64_t r0g = gstart[(size_t) g];
                const int64_t ng_rows = gstart[(size_t) g + 1] - r0g;
                basalt::kernels::accum_weighted_rows(d_acc_, d_out_[ob] + (size_t) r0g * (size_t) n,
                                                     d_tok_ + tok_off + r0g, d_rw_, d_pair_ + tok_off + r0g,
                                                     ng_rows, n, comp_st_);
            }
            return ck(cudaEventRecord(out_free_ev_[ob], comp_st_), "record out_free");
        }
        return queue_out_copy(ob, job.experts[b0].out_off, (int) batch_rows, job);
    }
