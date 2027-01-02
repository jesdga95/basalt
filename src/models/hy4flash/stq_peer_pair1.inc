// src/models/hy4flash/stq_peer_pair1.inc - fused on-the-fly STQ-PAIR1 FP16 block-MMA peer helpers for StqPeerPrefill::Impl.
    bool open_pair1_bufs(int64_t n, int64_t ff, int64_t cr) {
        stq_cap_rows_ = std::min<int64_t>(cr, 1024);
        stq_max_group_ = 32;
        return dv(d_x_f16_, (size_t) d.max_tokens * (size_t) n * 2) &&
               dv(d_pair1_scr_, basalt::prefill::stq::scratch_bytes(stq_cap_rows_, stq_max_group_, n, ff));
    }

    void init_pair1_cap() {
        stq_cap_rows_ = 0;
        stq_max_group_ = 0;
        if ((d.n_embd % 128) != 0 || (d.n_ff % 128) != 0) return;
        const size_t d_gu_bytes = (size_t) chunk_rows_ * 2 * (size_t) d.n_ff * 4;
        static constexpr std::pair<int64_t, int> kPeerCands[] = {
            {512, 8}, {512, 4}, {256, 4}, {256, 1}, {128, 1}, {64, 1},
        };
        for (const auto& [cr, mg] : kPeerCands) {
            if (cr <= chunk_rows_ && basalt::prefill::stq::scratch_bytes(cr, mg, d.n_embd, d.n_ff) <= d_gu_bytes) {
                stq_cap_rows_ = cr;
                stq_max_group_ = mg;
                break;
            }
        }
    }

    // Batches a contiguous run [b0, b1) of peer-resident PAIR1 experts into one fused FP16 block-MMA launch + single
    // contiguous return copy using d_gu_ as zero-extra-VRAM scratch.
    bool queue_pair1_batch(const Job& job, size_t b0, size_t b1, int64_t tok_off, int64_t batch_rows) {
        const int n = d.n_embd, ff = d.n_ff;
        const int ob = (int) (out_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        basalt::prefill::stq::Batch b;
        b.n = (int) (b1 - b0);
        int32_t row_cur = 0;
        for (size_t k = b0; k < b1; ++k) {
            const StqPeerPrefill::Expert& e = job.experts[k];
            b.ex[k - b0] =
                basalt::prefill::stq::make_expert(e.L.gu_type, e.L.gu_type, e.L.d_type, n, ff, e.blob);
            b.row0[k - b0] = row_cur;
            b.n_rows[k - b0] = e.n;
            row_cur += e.n;
        }
        basalt::prefill::stq::RunArgs args;
        args.n_embd = n;
        args.n_ff = ff;
        args.cap_rows = stq_cap_rows_;
        args.max_group = stq_max_group_;
        args.x = d_x_;
        args.src_ids = d_tok_ + tok_off;
        args.dm = d_out_[ob];
        args.scratch = d_pair1_scr_ ? d_pair1_scr_ : (void*) d_gu_;
        args.swiglu_limit = job.swiglu_limit;
        basalt::prefill::stq::run(b, args, comp_st_);
        if (!reduce_on_peer_) return queue_out_copy(ob, job.experts[b0].out_off, (int) batch_rows, job);
        accum_pair1_batch(b, args, d_acc_, d_rw_, d_pair_ + tok_off, comp_st_);
        return ck(cudaEventRecord(out_free_ev_[ob], comp_st_), "record out_free");
    }

    // One PAIR1 expert (on_peer or staged from pinned RAM, any row count) via fused FP16 block-MMA using d_gu_.
    bool queue_pair1_one(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
            if (d.max_blob_bytes == 0 || e.ebytes > d.max_blob_bytes) {
                failc("expert blob exceeds the staged blob size");
                return false;
            }
            const int b = (int) (blob_seq_++ & 1);
            blob_slot = b;
            if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[b], 0), "wait blob_free")) return false;
            if (!ck(cudaMemcpyAsync(d_blob_[b], e.blob, (size_t) e.ebytes, cudaMemcpyHostToDevice, copy_st_),
                    "stage blob"))
                return false;
            if (!ck(cudaEventRecord(blob_ready_ev_[b], copy_st_), "record blob_ready")) return false;
            blob_dev = d_blob_[b];
        }
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(comp_st_, blob_ready_ev_[blob_slot], 0), "comp wait blob"))
            return false;
        const auto desc =
            basalt::prefill::stq::make_expert(e.L.gu_type, e.L.gu_type, e.L.d_type, n, ff, (const uint8_t*) blob_dev);
        basalt::prefill::stq::RunArgs args;
        args.n_embd = n;
        args.n_ff = ff;
        args.cap_rows = stq_cap_rows_;
        args.max_group = stq_max_group_;
        args.x = d_x_;
        args.scratch = d_pair1_scr_ ? d_pair1_scr_ : (void*) d_gu_;
        args.swiglu_limit = job.swiglu_limit;
        for (int64_t r0 = 0; r0 < e.n; r0 += stq_cap_rows_) {
            const int nc = (int) std::min<int64_t>(stq_cap_rows_, e.n - r0);
            const int ob = (int) (out_seq_++ & 1);
            if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
            args.src_ids = d_tok_ + tok_off + r0;
            args.dm = d_out_[ob];
            basalt::prefill::stq::Batch b;
            b.n = 1;
            b.ex[0] = desc;
            b.row0[0] = 0;
            b.n_rows[0] = nc;
            basalt::prefill::stq::run(b, args, comp_st_);
            if (!finish_out(ob, e.out_off + r0, tok_off + r0, nc, job)) return false;
        }
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], comp_st_), "record blob_free"))
            return false;
        return true;
    }

    // Dispatches a contiguous run of PAIR1 experts starting at idx (batched when peer-resident, else single/sliced).
    bool queue_pair1_step(const Job& job, size_t& idx, int64_t& tok_off) {
        const auto is_p1 = [&](const StqPeerPrefill::Expert& ex) {
            return (!job.use_f16_x || d_x_f16_ != nullptr) && stq_cap_rows_ > 0 &&
                   basalt::kernels::cpu::stq_pair_supported(ex.L.gu_type) &&
                   basalt::kernels::cpu::stq_pair_supported(ex.L.d_type);
        };
        const StqPeerPrefill::Expert& e = job.experts[idx];
        if (e.on_peer && e.n <= stq_cap_rows_) {
            size_t b1 = idx;
            int64_t batch_rows = 0;
            const int64_t base_out = e.out_off;
            while (b1 < job.experts.size() && (int) (b1 - idx) < stq_max_group_) {
                const StqPeerPrefill::Expert& nxt = job.experts[b1];
                if (!nxt.on_peer || !is_p1(nxt) || nxt.out_off != base_out + batch_rows ||
                    batch_rows + nxt.n > stq_cap_rows_)
                    break;
                batch_rows += nxt.n;
                ++b1;
            }
            if (!queue_pair1_batch(job, idx, b1, tok_off, batch_rows)) return false;
            tok_off += batch_rows;
            idx = b1;
            return true;
        }
        if (!queue_pair1_one(e, job, tok_off)) return false;
        tok_off += e.n;
        ++idx;
        return true;
    }
