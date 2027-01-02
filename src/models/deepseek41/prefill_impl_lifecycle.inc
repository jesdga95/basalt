// src/models/deepseek41/prefill_impl_lifecycle.inc - PrefillImpl lifecycle methods extracted from prefill.cpp.
#pragma once

    bool init(std::string& err, bool peer_windows = false) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            peer_ = core::can_access_peer(dev_[0], dev_[1]) && core::can_access_peer(dev_[1], dev_[0]);
            if (!peer_ && dev_[0] != dev_[1]) {
                if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                    cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                    err = "out of pinned memory for the split hand-off";
                    return false;
                }
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0, peer_windows);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err, cd.ffn->attention_loan());
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            // Both HC updates overwrite x. Engram, attention and routed output share scratch in stream order.
            const size_t scratch = prefillp::engram_scratch_rows(cap_);
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur holds only the first attention input, consumed before the shared FFN writes sh.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, scratch * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
            if (ok) {
                cd.attn = cd.kv_dev;
                cd.moe = cd.attn;
                cd.sh = cd.cur;
                cd.sum = cd.normed;
            }
            if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
                cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
                err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
                return false;
            }
            // the host slots and rows_all start out free
            cudaEventRecord(cd.stage_host[0], cd.stage_st);
            cudaEventRecord(cd.stage_host[1], cd.stage_st);
            cudaEventRecord(cd.stage_free, st_[c]);
            const EngramInfo& en0 = m_.pack().engram;
            if (!en0.layers.empty()) {
                cd.stage_raw_bytes = (size_t) cap_ * (size_t) en0.hash.n_cols() * en0.row_bytes;
                if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                    err = "out of device memory for the Engram rows";
                    return false;
                }
            }
            cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
            for (cudaEvent_t& e : cd.wait_ev)
                if (cudaEventCreate(&e) != cudaSuccess) {
                    err = "cannot create a CUDA event";
                    return false;
                }
        }
        ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
        for (int il = 0; il < g_.n_layers; ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                    err = "deepseek41: cannot create prefill timing events";
                    return false;
                }
        }
        {
            core::OnDevice here(dev_[0]);
            if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
        }
        if (nc_ > 1) {
            {
                core::OnDevice here(dev_[0]);
                if (cudaEventCreate(&ev_link_) != cudaSuccess) ev_link_ = nullptr;
            }
            {
                core::OnDevice here(dev_[1]);
                if (cudaEventCreate(&ev_in_) != cudaSuccess) ev_in_ = nullptr;
            }
            if (!ev_link_ || !ev_in_) {
                err = "cannot create a CUDA event";
                return false;
            }
        }
        if (!m_.pack().engram.layers.empty()) {
            if (!stage_.start(err)) return false;
            basalt::log::info("basalt deepseek41",
                              "Engram staging worker: next layer's rows dequantized and copied off the submission thread");
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const model::PrefillCallbacks& callbacks,
             const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, callbacks, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                        const model::PrefillCallbacks& callbacks) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err, callbacks);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
        ahead_seeded_ = false;
    }
    void adopt_ahead(prefill_detail::EngramReads&& r) override {
        ahead_seeded_ = !r.open.empty();
        ahead_ = std::move(r);
    }

    void open_split_shares(int total_tokens, bool allow_skip = true) override;
    void close_split_shares() override;
    bool try_enable_dual(uint64_t after_bytes, uint64_t min_free_bytes) override;

    int capacity() const override { return cap_; }

    void forget_rows() override {
        for (int c = 0; c < nc_; ++c)
            if (cd_[c].ffn) cd_[c].ffn->forget_rows();
    }

    bool drop_ahead() override {
        bool any = false;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].ffn && cd_[c].ffn->drop_ahead()) any = true;
        }
        return any;
    }

    void detach() override {
        stage_.drain();
        stage_.stop();
        sync_streams();
        close_split_shares();
        cancel_ahead();
        layer_tap = {};
        chunk_done = {};
        cut_ = 0;
        left_rows_ = false;
        dual_ready_ = false;
        err_.clear();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
            cd_[c].release_dual();
            if (cd_[c].ffn) {
                cd_[c].ffn->disable_dual();
                cd_[c].ffn->detach();
            }
            if (op_[c]) op_[c]->disable_batch_dual();
            if (cd_[c].batch_open && op_[c]) op_[c]->close_batch();
            cd_[c].batch_open = false;
            op_[c] = nullptr;
            st_[c] = nullptr;
        }
    }

    bool rebind(LayerOps* const ops[2], void* const stream[2], std::string& err) override {
        if (op_[0] == ops[0] && st_[0] == (cudaStream_t) stream[0] &&
            (nc_ < 2 || (op_[1] == ops[1] && st_[1] == (cudaStream_t) stream[1])) &&
            cd_[0].batch_open && (nc_ < 2 || cd_[1].batch_open)) return true;
        detach();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            if (cd_[c].ffn && !cd_[c].ffn->rebind(*op_[c], err)) {
                detach();
                return false;
            }
            cd_[c].batch_open = op_[c]->open_batch(cap_, err, cd_[c].ffn->attention_loan());
            if (!cd_[c].batch_open) {
                detach();
                return false;
            }
            if (cd_[c].stage_free) cudaEventRecord(cd_[c].stage_free, st_[c]);
        }
        if (!m_.pack().engram.layers.empty() && !stage_.start(err)) {
            detach();
            return false;
        }
        return true;
    }

