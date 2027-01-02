// src/models/ernie55/session_moe.cpp - ERNIE-5.5-Flash session: the expert matmuls, the decode MoE with its readers and joiner, and the row staging.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

// Q8_0 matmul y[T, n_out] = xq[T, n_in] @ W[n_out, n_in]^T using pre-quantized xq.
void ErnieSession::matmul_q8_prequant(const DevTensor* w, const void* xq, float* y, int n_in, int n_out, int T) {
    if (T <= kMaxDecodeWindow) {
        const Q8xMat m{w->ptr, xq, y, n_out};
        q8_run(&m, 1, n_in, T);
        return;
    }
    if (loaded_mmq_.insert({kTypeQ8_0, n_out}).second) prefill::mmq::load(kTypeQ8_0, n_out);
    set_mmq_bounds(T);
    prefill::mmq::Product p;
    p.w = w->ptr;
    p.type = kTypeQ8_0;
    p.w_rows = n_out;
    p.w_cols = n_in;
    p.expert_bytes = w->bytes;
    p.n = 1;
    p.xq = xq;
    p.bounds = d_mmq_bounds_;
    p.ids = (T <= kAttRows) ? d_mmq_iota_ : big_.pair_ident;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = n_out;
    mmq_->run(p, stream_);
}

// Q8_0 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T (MMVQ for T <= 8, full-T or sliced MMQ for T > 8).
void ErnieSession::matmul_q8(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T) {
    if (T <= kAttRows) {
        quantize_q8_input(x, d_xq_, n_in, T);
        matmul_q8_prequant(w, d_xq_, y, n_in, n_out, T);
        return;
    }
    if (big_.ready && T <= big_.rows && n_in <= std::max(g_.n_latent, g_.n_embd)) {
        prefill::mmq::quantize(x, nullptr, big_.xq1, kTypeQ8_0, n_in, n_in, T, stream_);
        matmul_q8_prequant(w, big_.xq1, y, n_in, n_out, T);
        return;
    }
    for (int t0 = 0; t0 < T; t0 += kAttRows) {
        const int tw = std::min(kAttRows, T - t0);
        quantize_q8_input(x + (size_t) t0 * n_in, d_xq_, n_in, tw);
        matmul_q8_prequant(w, d_xq_, y + (size_t) t0 * n_out, n_in, n_out, tw);
    }
}

// A window's products of one width from the quantized inputs `xq` (the matrices' own, `xq_step` bytes apart, or
// all the same): q8_mmvq (kernels/q8x.cu, the same bits). Called right after a kernel.
void ErnieSession::q8_products(std::initializer_list<std::pair<const DevTensor*, float*>> mats, const std::vector<int>& rows,
                 int n_in, int T, const void* xq, size_t xq_step) {
    Q8xMat m[kQ8xMats];
    int n = 0;
    for (const auto& [w, y] : mats) {
        m[n].w = w->ptr;
        m[n].x = (const uint8_t*) (xq ? xq : d_xq_) + (size_t) n * xq_step;
        m[n].y = y;
        m[n].n_out = rows[(size_t) n];
        ++n;
    }
    q8_run(m, n, n_in, T);
}

// BF16 matmul using pre-converted BF16 activations x_bf16[T, n_in] via cuBLAS Tensor Cores (FP32 accumulate).
void ErnieSession::matmul_bf16_preconv(const DevTensor* w, const uint16_t* x_bf16, float* y, int n_in, int n_out, int T) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmEx(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, w->ptr, CUDA_R_16BF, n_in,
                 x_bf16, CUDA_R_16BF, n_in, &beta, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

// BF16 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T (MMVF GEMV for T <= 8, cuBLAS BF16 GEMM for T > 8).
void ErnieSession::matmul_bf16(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T) {
    if (T <= kMaxDecodeWindow || n_in > g_.n_embd) {
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int take = std::min(8, T - t0);
            kernels::bf16_gemv_fp32_mmvf_cols(x + (size_t) t0 * n_in, (const uint16_t*) w->ptr,
                                              y + (size_t) t0 * n_out, n_in, n_out, take, stream_);
        }
        return;
    }
    for (int t0 = 0; t0 < T; t0 += kAttRows) {
        const int tw = std::min(kAttRows, T - t0);
        kernels::f32_to_bf16_bulk(x + (size_t) t0 * n_in, d_bf16_x_, (int64_t) tw * n_in, stream_);
        matmul_bf16_preconv(w, d_bf16_x_, y + (size_t) t0 * n_out, n_in, n_out, tw);
    }
}

// The router's logits (BF16 weights, model.cpp): a decode window's rows by the BF16 GEMV, a prompt chunk's by SGEMM
// over the weights widened (exactly) into the prompt's scratch.
void ErnieSession::router_logits(const DevTensor* rg, const float* x, float* y, int T) {
    const int H = g_.n_embd, n = 2 * g_.n_expert;
    if (rg->type != kTypeBF16) {
        matmul_f32((const float*) rg->ptr, x, y, H, n, T);
    } else if (T > kMaxDecodeWindow && big_.ready && big_.router_w) {
        bf16_widen_f32((const uint16_t*) rg->ptr, big_.router_w, (int64_t) H * n, stream_);
        matmul_f32(big_.router_w, x, y, H, n, T);
    } else {
        matmul_bf16(rg, x, y, H, n, T);
    }
}

// F32 matmul y[T, n_out] = x[T, n_in] @ W[n_out, n_in]^T via cuBLAS SGEMM.
void ErnieSession::matmul_f32(const float* w, const float* x, float* y, int n_in, int n_out, int T) {
    const float alpha = 1.0f, beta = 0.0f;
    cublasSgemm(cublas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, w, n_in, x, n_in, &beta, y, n_out);
}

// ---- Fast Prompt MoE (Basalt Tensor-Core MMQ + Copy-Stream Double-Buffering + Multi-GPU PeerShare) ----

// Pre-stage layer `moe_l`'s expert block on the peer card that owns it while the main card runs attention.
void ErnieSession::prepare_peer(int moe_l, core::ExpertTier* tier) {
    peer_prepared_ = -1;
    if (!tier || moe_l < 0 || moe_l >= m_.tier_n(card_)) return;
    prefill::PeerShare* share = tier->share_for(moe_l);
    if (!share) return;
    std::vector<prefill::PeerShare::Expert> ex;
    for (int e = 0; e < g_.n_expert; ++e) {
        const core::ExpertTier::Source src = tier->locate(moe_l, e);
        if (!src.peer) continue;
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer;
        x1.on_peer = true;
        ex.push_back(x1);
    }
    if (!ex.empty()) {
        share->prepare(make_share_layer(moe_l), ex);
        peer_prepared_ = moe_l;
    }
}

// Lazily allocates double-buffered portable pinned host staging for spilled prompt experts.
bool ErnieSession::ensure_file_bounce(std::string& err) {
    for (int i = 0; i < 2; ++i) {
        if (!file_bounce_[i] &&
            !ck(cudaHostAlloc((void**) &file_bounce_[i], (size_t) kStageExperts * stride_, cudaHostAllocPortable),
                "file bounce", err))
            return false;
    }
    return true;
}

// ---- Decode MoE (1..8 rows via core::ExpertTier LRU + PeerExperts + CPU pool) ----
bool ErnieSession::run_moe_experts_decode(int moe_l, int T, const float* x_lat, const int32_t* exp_ids, std::string& err) {
    auto& st = m_.shared_tier(card_);
    core::ExpertTier* tier = st.tier.get();
    if (!tier) { err = "ernie55: expert tier not prepared"; return false; }

    const int K = g_.n_used;
    const int Ldim = g_.n_latent;
    const int global_l = moe_l + m_.tier_lo(card_);
    const ExpertLayer& el = m_.pack().experts[(size_t) global_l];
    const bool exl3 = layer_is_exl3(el);
    const auto L = [&]() {
        auto lay = exl3 ? kernels::NativeExpertLayout{}
                        : kernels::native_expert_layout(kTypeMXFP4, kTypeMXFP4, Ldim, g_.n_ff_exp, 0.0f);
        if (exl3) {
            lay.gu_type = el.gu_type;
            lay.d_type = el.d_type;
            lay.n_embd = Ldim;
            lay.n_ff = g_.n_ff_exp;
        }
        lay.gate_softcap = g_.gate_softcap;
        lay.up_softcap = g_.up_softcap;
        return lay;
    }();

    for (int t0 = 0; t0 < T; t0 += kMaxDecodeWindow) {
        const int tw = std::min(kMaxDecodeWindow, T - t0);
        const int entries = tw * K;
        const float* x_lat_w = x_lat + (size_t) t0 * (size_t) Ldim;
        const int32_t* ids_w = exp_ids + (size_t) t0 * (size_t) K;
        float* exp_out_w = d_exp_out_ + (size_t) t0 * (size_t) K * (size_t) Ldim;

        cudaMemcpyAsync(h_ids_.data(), ids_w, (size_t) entries * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_);
        cudaMemcpyAsync(st.h_x, x_lat_w, (size_t) tw * (size_t) Ldim * sizeof(float), cudaMemcpyDeviceToHost,
                        stream_);
        if (!ck(core::window_sync::host_sync(stream_), "moe sync", err)) return false;

        tier->begin_token(tw);
        std::vector<int32_t> uniq;
        std::vector<core::ExpertTier::Use> uses;
        uniq.reserve((size_t) entries);
        uses.reserve((size_t) entries);
        for (int idx = 0; idx < entries; ++idx) {
            const int32_t eid = h_ids_[(size_t) idx];
            if (eid < 0) continue;   // dropped by --route-tail-skip (weight is 0.0)
            const int tok = idx / K;
            int found = -1;
            for (int u = 0; u < (int) uniq.size(); ++u) {
                if (uniq[(size_t) u] == eid) { found = u; break; }
            }
            if (found < 0) {
                found = (int) uniq.size();
                uniq.push_back(eid);
                uses.push_back(core::ExpertTier::Use{});
            }
            auto& u = uses[(size_t) found];
            u.tok[u.nt] = tok;
            u.row[u.nt] = idx;
            ++u.nt;
        }

        if (!exl3) kernels::native_quantize_q8_1(x_lat_w, d_xq_, Ldim, tw, stream_);

        std::vector<int> cpu_rows;
        cpu_rows.reserve((size_t) entries);

        int offset = 0;
        core::PeerExperts* peer = tier->peer_for(moe_l);
        while (offset < (int) uniq.size()) {
            const int batch = std::min((int) uniq.size() - offset, core::ExpertTier::kMaxK);
            if (peer && !peer->arm(L, st.h_x, tw, K, 8, err)) return false;
            core::ExpertTier::Lookup lk;
            if (!tier->lookup(moe_l, uniq.data() + offset, batch, lk, err)) return false;
            tier->fetch(moe_l, lk, uses.data() + offset);

            if (peer) {
                std::vector<int32_t> p_ids((size_t) entries, 0), p_kind((size_t) entries, 0);
                for (int i = 0; i < batch; ++i) {
                    if (!lk.peer[i]) continue;
                    const int kind_v = lk.fetched[i] ? 3 : 2;
                    const auto& u = uses[(size_t) (offset + i)];
                    for (int j = 0; j < u.nt; ++j) {
                        p_ids[(size_t) u.row[j]] = uniq[(size_t) (offset + i)];
                        p_kind[(size_t) u.row[j]] = kind_v;
                        cpu_rows.push_back(u.row[j]);
                    }
                }
                if (!peer->raise(moe_l, p_ids.data(), p_kind.data(), err)) return false;
            }

            bool any_cpu = false;
            for (int i = 0; i < batch; ++i) {
                if (!lk.dev[i] && !lk.peer[i] && !lk.dropped[i] && !lk.reading[i]) {
                    any_cpu = true;
                    const auto& u = uses[(size_t) (offset + i)];
                    for (int j = 0; j < u.nt; ++j) cpu_rows.push_back(u.row[j]);
                }
            }
            struct CpuJoin {
                core::ExpertTier* t = nullptr;
                void join() {
                    if (t) {
                        t->finish_cpu();
                        t = nullptr;
                    }
                }
                ~CpuJoin() { join(); }
            } cpu_join;
            if (any_cpu) {
                tier->start_cpu_window(moe_l, st.h_x, lk, uses.data() + offset, st.h_rows, false);
                cpu_join.t = tier;
            }

            int n_gpu_grp = 0, n_gpu_ent = 0;
            for (int i = 0; i < batch; ++i) {
                if (!lk.dev[i]) continue;
                h_grp_ptr_[(size_t) n_gpu_grp] = (unsigned long long) lk.dev[i];
                h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;
                const auto& u = uses[(size_t) (offset + i)];
                for (int j = 0; j < u.nt; ++j) {
                    h_ent_dst_[(size_t) n_gpu_ent] = u.row[j];
                    h_ent_tok_[(size_t) n_gpu_ent] = u.tok[j];
                    ++n_gpu_ent;
                }
                ++n_gpu_grp;
            }
            h_grp_start_[(size_t) n_gpu_grp] = n_gpu_ent;
            if (n_gpu_grp > 0) {
                if (!tier->await_fetch(stream_, err)) return false;
                if (exl3) {
                    uint32_t words[kMaxV8Words];
                    unsigned long long ptr[kLookupK];
                    int32_t gstart[kLookupK + 1];
                    uint32_t vec_off[kLookupK], dn_off[kLookupK];
                    int gu_t_of[kLookupK], d_t_of[kLookupK];
                    size_t up_off_of[kLookupK];
                    int ng = 0, ne = 0;
                    for (int i = 0; i < batch; ++i) {
                        if (!lk.dev[i]) continue;
                        const int e = uniq[(size_t) (offset + i)];
                        const int gut = el.gu_type_of(e), dt = el.d_type_of(e);
                        const kernels::NativeExpertLayout Lb =
                            kernels::exl3_expert_layout(gut, dt, Ldim, g_.n_ff_exp);
                        ptr[ng] = (unsigned long long) lk.dev[i];
                        gstart[ng] = ne;
                        vec_off[ng] = (uint32_t) (Lb.bytes - kernels::cpu::exl3_vec_bytes(Ldim, g_.n_ff_exp));
                        dn_off[ng] = (uint32_t) Lb.down_off;
                        gu_t_of[ng] = gut;
                        d_t_of[ng] = dt;
                        up_off_of[ng] = Lb.up_off;
                        ne += uses[(size_t) (offset + i)].nt;
                        ++ng;
                    }
                    gstart[ng] = ne;
                    int32_t gu_idx[kLookupK], d_idx[kLookupK];
                    kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
                    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                    bool gdone[kLookupK] = {}, ddone[kLookupK] = {};
                    for (int g0i = 0; g0i < ng; ++g0i) {
                        if (!gdone[g0i]) {
                            const int t = gu_t_of[g0i], off = gpos;
                            for (int g = g0i; g < ng; ++g)
                                if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0i]};
                        }
                        if (!ddone[g0i]) {
                            const int t = d_t_of[g0i], off = dpos;
                            for (int g = g0i; g < ng; ++g)
                                if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                            d_b[n_d++] = {t, off, dpos - off, 0};
                        }
                    }
                    const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1,
                              off_tok = off_dst + ne, off_vec = off_tok + ne, off_dn = off_vec + ng,
                              off_gui = off_dn + ng, off_di = off_gui + ng, total_words = off_di + ng;
                    std::memcpy(words, ptr, (size_t) ng * 8);
                    std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                    words[off_ng] = (uint32_t) ng;
                    std::memcpy(words + off_dst, h_ent_dst_.data(), (size_t) ne * 4);
                    std::memcpy(words + off_tok, h_ent_tok_.data(), (size_t) ne * 4);
                    std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                    std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                    std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                    std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                    put_words_chunked(words, d_v8_plan_, total_words, stream_);
                    auto* dp = (uint32_t*) d_v8_plan_;
                    kernels::exl3_expert_grouped_v8(Ldim, g_.n_ff_exp, (const unsigned long long*) dp,
                                                    (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                    (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                    dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                    n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ne, x_lat_w,
                                                    d_exp_scratch_, exp_out_w, stream_, 0.f, g_.gate_softcap,
                                                    g_.up_softcap);
                } else {
                    cudaMemcpyAsync(d_grp_ptr_, h_grp_ptr_.data(), (size_t) n_gpu_grp * sizeof(unsigned long long),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(d_grp_start_, h_grp_start_.data(), (size_t) (n_gpu_grp + 1) * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(d_n_groups_, &n_gpu_grp, sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(d_ent_dst_, h_ent_dst_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    cudaMemcpyAsync(d_ent_tok_, h_ent_tok_.data(), (size_t) n_gpu_ent * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, stream_);
                    kernels::native_expert_grouped(L, d_grp_ptr_, d_grp_start_, d_n_groups_, d_ent_dst_, d_ent_tok_,
                                                   n_gpu_grp, n_gpu_ent, d_xq_, d_exp_scratch_, exp_out_w, stream_);
                }
                tier->release_fetch(stream_);
            }
            if (peer && !peer->run_fetched(err)) return false;

            cpu_join.join();
            if (peer) {
                if (!peer->finish(st.h_rows, err)) return false;
                cudaSetDevice(dev_);
            }

            bool any_read = false;
            for (int i = 0; i < batch; ++i) {
                if (lk.reading[i]) {
                    any_read = true;
                    const auto& u = uses[(size_t) (offset + i)];
                    for (int j = 0; j < u.nt; ++j) cpu_rows.push_back(u.row[j]);
                }
            }
            if (any_read) {
                if (!tier->await_reads(err)) return false;
                tier->start_cpu_window(moe_l, st.h_x, lk, uses.data() + offset, st.h_rows, true);
                tier->finish_cpu();
            }

            tier->promote(moe_l, lk);

            for (int row : cpu_rows) {
                cudaMemcpyAsync(exp_out_w + (size_t) row * Ldim, st.h_rows + (size_t) row * Ldim,
                                (size_t) Ldim * sizeof(float), cudaMemcpyHostToDevice, stream_);
            }
            cpu_rows.clear();
            offset += batch;
        }
    }
    return true;
}

// ---- split decode windows: the graphs' doorbell, the host's placement, the joiner ---------------------------
//
// A decode layer of a card that has a tier runs as two CUDA graphs with the host's expert placement between them.
// Graph 0 is everything up to the shared expert: its last kernels copy the window's latent rows and the router's
// ids into mapped memory and bump word [0] (the doorbell), so the host has the ids while the card still works. The
// host then asks the tier for the experts, queues the card's own share and the fetched ones, sends the second card
// its share and starts the pool's, and writes every routed row's address - the card's own output rows, the mapped
// rows the pool and the second card fill, or the zero row of a dropped pair - into the plan beside the hits, so no
// row is copied about: the sum reads them where they stand. Graph 1 is routed_up and the FFN's update. A card
// without a tier, a prompt and graphs off run the very same launches one by one.

// The published ids have landed in the mapped staging (the stream goes on meanwhile); a launch that failed never
// writes them.
bool ErnieSession::await_ids(std::string& err) {
    std::atomic_ref<uint32_t> seq(*h_words_);
    if (seq.load(std::memory_order_acquire) == seq_want_) {
        return true;
    }
    (void) cudaStreamQuery(stream_);   // flush the driver queue before spinning
    {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
        core::window_sync::HostSpin spin;
        for (int s = 0; s < (1 << 22); ++s) {
            if (seq.load(std::memory_order_acquire) == seq_want_) {
                return true;
            }
            platform::cpu_relax();
        }
    }
    const cudaError_t ended = core::window_sync::host_sync(stream_);
    if (seq.load(std::memory_order_acquire) == seq_want_) return true;
    err = "ernie55: the router's ids did not arrive";
    if (ended != cudaSuccess) err += std::string(": ") + cudaGetErrorString(ended);
    seq_want_ = seq.load(std::memory_order_acquire);
    return false;
}

// While a layer's sum waits for the pool's and the second card's rows the card's memory idles once its own experts
// are queued: the next layer's widest products, or the output head where the layer is the card's last, are read
// into L2 meanwhile, so those products read L2 instead of memory. The requests start behind the card's experts and
// stop once the wait is over; they change no result. At most 7/12 of the card's L2, so their tail does not evict
// their own head.
void ErnieSession::read_ahead(int l, uint32_t word, cudaStream_t st) {
    if (ra_.empty()) {   // every layer's ranges, once
        int l2 = 0;
        uint64_t cap = kL2Prefetch;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev_) == cudaSuccess && l2 > 0)
            cap = std::min<uint64_t>(kL2Prefetch, ((uint64_t) l2 * 7 / 12) & ~15ull);
        ra_.resize((size_t) g_.n_layers);
        for (int k = 0; k < g_.n_layers; ++k) {
            L2Ranges& r = ra_[(size_t) k];
            uint64_t left = cap;
            int n = 0;
            const auto add = [&](const DevTensor* t) {
                if (t == nullptr || n == kL2Ranges || ((uintptr_t) t->ptr & 15) != 0) return;
                r.p[n] = t->ptr;
                r.n[n] = std::min<uint64_t>(t->bytes, left) & ~15ull;
                left -= r.n[n];
                n += r.n[n] > 0;
            };
            if (k + 1 < g_.n_layers && m_.card_of(k + 1) == m_.card_of(k)) {
                // the layer's two widest products, in the order its kernels read them
                const bool dsa = g_.is_dsa(k + 1);
                static constexpr const char* kHca[] = {"attn_q_b.weight", "attn_output_b.weight"};
                static constexpr const char* kDsa[] = {"attn_kv_b.weight", "attn_output.weight"};
                for (const char* name : dsa ? kDsa : kHca) add(m_.tensor(k + 1, name));
            } else if (k + 1 == g_.n_layers && m_.card_of(k) == m_.head_card()) {
                add(m_.tensor("output.weight"));
            }
        }
    }
    if (ra_[(size_t) l].n[0] == 0) return;
    cudaEventRecord(ra_ev_, st);
    cudaStreamWaitEvent(ra_stream_, ra_ev_, 0);
    l2_read_ahead(ra_[(size_t) l], ra_mark_, word, ra_stream_);
}

// The routed experts of one decode layer, the tier placing them: the second card's share goes out first (its
// kernels wait on the card for the plan), the pool starts on the RAM experts while the card's share launches, and
// the word that ends the sum's wait is written by join_moe - on the joiner thread, while this one queues the next
// layer's work, so the card goes on as soon as the rows are in. `lat_norm` is the latent's RMS weight: the sum,
// the norm and its quantization read every routed row through the plan's row pointers.
bool ErnieSession::moe_group(int l, int moe_l, int T, const float* lat_norm, std::string& err) {
    auto& st = m_.shared_tier(card_);
    core::ExpertTier* tier = st.tier.get();
    const int K = g_.n_used, L = g_.n_latent;
    const int entries = T * K;
    if (!join_moe(err)) return false;   // the layer before this one's rows land before its expert slots are reused
    pend_ = Pending{};
    pend_.on = true;
    pend_card_ = card_;
    pend_.tl = moe_l;
    pend_.tier = tier;
    pend_.stream = stream_;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool exl3 = layer_is_exl3(el);
    core::PeerExperts* peer = tier->peer_for(moe_l);
    if (peer) {
        if (!peer->prepare_for_copy_pump(err)) return false;
        tier->pump(moe_l, 2 + T);
        kernels::NativeExpertLayout arm_L = dec_layout_;
        if (exl3) {
            arm_L = kernels::NativeExpertLayout{};
            arm_L.gu_type = el.gu_type;
            arm_L.d_type = el.d_type;
            arm_L.n_embd = L;
            arm_L.n_ff = g_.n_ff_exp;
            arm_L.gate_softcap = g_.gate_softcap;
            arm_L.up_softcap = g_.up_softcap;
        }
        if (!peer->arm(arm_L, st.h_x, T, K, core::policy::peer_groups(T), err)) return false;
        pend_.peer = peer;
    } else {
        tier->pump(moe_l, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
    }
    if (!await_ids(err)) return false;
    int32_t uniq[kLookupK];
    int uidx[kLookupK];   // a pair's distinct expert, -1 for a pair the routing dropped
    int nu = 0;
    core::ExpertTier::Use* use = pend_.use;
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const int32_t e = h_ids_dec_[(size_t) t * K + k];
            const int r = t * K + k;
            int u = -1;
            if (e >= 0) {
                if (e >= g_.n_expert) {
                    err = "ernie55: the router picked expert " + std::to_string(e);
                    return false;
                }
                u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu++] = e;
                    use[u] = core::ExpertTier::Use{};
                }
                use[u].tok[use[u].nt] = t;
                use[u].row[use[u].nt] = r;
                ++use[u].nt;
            }   // id -1: --route-tail-skip dropped the pair (its weight is 0), so nothing computes it
            uidx[r] = u;
        }
    core::ExpertTier::Lookup& lk = pend_.lk;
    if (!tier->lookup(moe_l, uniq, nu, lk, err)) return false;
    const int n_fetched = tier->fetch(moe_l, lk, use);
    if (peer) {   // the second card's plan first: its rows are the last of the two cards' to land
        int32_t kind[kLookupK] = {};
        for (int r = 0; r < entries; ++r)
            kind[r] = uidx[r] < 0 || !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
        if (!peer->raise(moe_l, h_ids_dec_, kind, err)) return false;
        pend_.peer_raised = true;
    }
    bool on_peer = false;
    for (int i = 0; i < nu; ++i) {
        pend_.cpu = pend_.cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
        pend_.reading = pend_.reading || lk.reading[i];
        on_peer = on_peer || lk.peer[i];
    }
    if (pend_.cpu || pend_.reading || on_peer) {   // the sum waits for the rows the host brings
        pend_.word = ++join_seq_;
        pend_.word_at = h_words_ + 1;
    }
    // a promotion only queues its copies (a later pump sends them), so it is decided now and they start behind
    // this layer's sum; experts still being read from the file are decided once they landed
    if (pend_.cpu && !pend_.reading) tier->promote(moe_l, lk);
    if (pend_.cpu) tier->start_cpu_window(moe_l, st.h_x, lk, use, st.h_rows);   // it takes longest
    // the card's share: the experts its slots hold, then the fetched ones once their copies landed; the plans
    // travel in kernel parameters, in stream order, to buffers of their own
    const auto make_plan = [&](WindowPlan& p, bool fetched, int& ne) {
        int ng = 0;
        ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            p.ptr[ng] = (unsigned long long) lk.dev[i];
            p.start[ng] = ne;
            for (int j = 0; j < use[i].nt; ++j) {
                p.dst[ne] = use[i].row[j];
                p.tok[ne] = use[i].tok[j];
                ++ne;
            }
            ++ng;
        }
        p.start[ng] = ne;
        p.ng[0] = ng;
        return ng;
    };
    const auto launch = [&](void* dev, int ng, int ne) {
        const WindowPlan* dp = (const WindowPlan*) dev;
        kernels::native_expert_grouped(dec_layout_, dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne, d_xq_lat_,
                                       d_exp_scratch_, d_exp_out_, stream_);
    };
    const auto dispatch_v8 = [&](bool fetched, void* dev_plan) {
        uint32_t words[kMaxV8Words];
        unsigned long long ptr[kLookupK];
        int32_t gstart[kLookupK + 1];
        uint32_t vec_off[kLookupK], dn_off[kLookupK];
        int gu_t_of[kLookupK], d_t_of[kLookupK];
        size_t up_off_of[kLookupK];
        int ng = 0, ne = 0;
        for (int i = 0; i < nu; ++i) {
            if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
            const int e = uniq[i];
            const int gut = el.gu_type_of(e), dt = el.d_type_of(e);
            const kernels::NativeExpertLayout Lb = kernels::exl3_expert_layout(gut, dt, L, g_.n_ff_exp);
            ptr[ng] = (unsigned long long) lk.dev[i];
            gstart[ng] = ne;
            vec_off[ng] = (uint32_t) (Lb.bytes - kernels::cpu::exl3_vec_bytes(L, g_.n_ff_exp));
            dn_off[ng] = (uint32_t) Lb.down_off;
            gu_t_of[ng] = gut;
            d_t_of[ng] = dt;
            up_off_of[ng] = Lb.up_off;
            ne += use[i].nt;
            ++ng;
        }
        if (ng == 0) return;
        gstart[ng] = ne;
        int32_t gu_idx[kLookupK], d_idx[kLookupK];
        kernels::Exl3RateBucket gu_b[kStqMaxBuckets], d_b[kStqMaxBuckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        bool gdone[kLookupK] = {}, ddone[kLookupK] = {};
        for (int g0i = 0; g0i < ng; ++g0i) {
            if (!gdone[g0i]) {
                const int t = gu_t_of[g0i], off = gpos;
                for (int g = g0i; g < ng; ++g)
                    if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0i]};
            }
            if (!ddone[g0i]) {
                const int t = d_t_of[g0i], off = dpos;
                for (int g = g0i; g < ng; ++g)
                    if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }
        const int off_start = 2 * ng, off_ng = off_start + ng + 1, off_dst = off_ng + 1, off_tok = off_dst + ne,
                  off_vec = off_tok + ne, off_dn = off_vec + ng, off_gui = off_dn + ng, off_di = off_gui + ng,
                  total_words = off_di + ng;
        std::memcpy(words, ptr, (size_t) ng * 8);
        std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
        words[off_ng] = (uint32_t) ng;
        {
            auto* dst = (int32_t*) (words + off_dst);
            auto* tok_i = (int32_t*) (words + off_tok);
            int idx = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                for (int j = 0; j < use[i].nt; ++j) {
                    dst[idx] = use[i].row[j];
                    tok_i[idx] = use[i].tok[j];
                    ++idx;
                }
            }
        }
        std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
        std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
        std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
        std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
        put_words_chunked(words, dev_plan, total_words, stream_);
        auto* dp = (uint32_t*) dev_plan;
        kernels::exl3_expert_grouped_v8(L, g_.n_ff_exp, (const unsigned long long*) dp,
                                        (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                        (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                        dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                        (const int32_t*) (dp + off_di), d_b, n_d, ne, d_x_lat_, d_exp_scratch_,
                                        d_exp_out_, stream_, 0.f, g_.gate_softcap, g_.up_softcap);
    };
    WindowPut put;
    int ne = 0;
    for (int r = 0; r < entries; ++r)
        put.rows[r] = (unsigned long long) (uidx[r] < 0 || lk.dropped[uidx[r]]
                                                ? tier->zero_row()
                                                : lk.dev[uidx[r]] ? d_exp_out_ + (size_t) r * L
                                                                  : d_rows_ + (size_t) r * L);
    if (exl3) {
        put_words_chunked(put.rows, d_rowptr_, entries * 2, stream_);
        dispatch_v8(false, d_v8_plan_);
    } else {
        const int nhits = make_plan(put.plan, false, ne);
        put_words(&put, d_ex_plan_, (int) ((offsetof(WindowPut, rows) + (size_t) entries * 8) / 4), stream_);
        if (nhits) launch(d_ex_plan_, nhits, ne);
    }
    if (pend_.word) read_ahead(l, pend_.word, stream_);
    if (n_fetched) {
        if (exl3) {
            if (!tier->await_fetch(stream_, err)) return false;
            dispatch_v8(true, d_v8_plan2_);
            tier->release_fetch(stream_);
        } else {
            WindowPlan p2;
            const int ng = make_plan(p2, true, ne);
            if (ng > 0) {
                if (!tier->await_fetch(stream_, err)) return false;
                put_words(&p2, d_ex_plan2_, (int) (sizeof(WindowPlan) / 4), stream_);
                launch(d_ex_plan2_, ng, ne);
                tier->release_fetch(stream_);
            }
        }
    }
    if (peer && !peer->run_fetched(err)) return false;   // theirs run once their copies land, long after these
    if (pend_.word) wait_word_mark(d_words_ + 1, pend_.word, ra_mark_, stream_);
    after_join();   // the sum starts plainly: it follows a wait for another thread's writes
    const float* const* rows =
        exl3 ? (const float* const*) d_rowptr_
             : (const float* const*) ((uint8_t*) d_ex_plan_ + offsetof(WindowPut, rows));
    rms_norm_q8_ptrs(rows, lat_norm, T, L, g_.rms_eps, nullptr, d_xq_, stream_, d_exp_w_, K);
    if (!peer && !pend_.reading) {   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
        tier->mark_gap(stream_);
        tier->pump(-1, 2 + T);
    }
    // the rows land and the word is written on the joiner thread while this one queues the next layer's work; a
    // layer with experts still being read from the file is joined here, once the next layer's graphs are out
    if (use_joiner_ && pend_.word && !pend_.reading) {
        if (!joiner_.joinable()) joiner_ = std::thread([this] { joiner_loop(); });
        {
            std::lock_guard<std::mutex> g(jm_);
            jwork_ = true;
            jdone_.store(false, std::memory_order_relaxed);
        }
        pend_.jdispatched = true;
        jcv_.notify_one();
    }
    return true;
}

void ErnieSession::joiner_loop() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(jm_);
            jcv_.wait(lk, [this] { return jwork_ || jstop_; });
            if (jstop_ && !jwork_) return;
            jwork_ = false;
        }
        cudaSetDevice(m_.card_device(pend_card_));   // the pending layer's card (the split runs layers on both)
        std::string e;
        jok_ = join_body(e);
        jerr_ = e;
        jdone_.store(true, std::memory_order_release);
    }
}

// The pool's and the second card's share placed: the pool's rows land, the experts read from the file run, the
// second card's rows land, and the word the sum waits for is written. On every way out, so a stream never waits
// for good.
bool ErnieSession::join_body(std::string& err) {
    const core::OnDevice here(m_.card_device(pend_card_));   // restore caller's device when run synchronously
    Pending& pd = pend_;
    core::ExpertTier& tier = *pd.tier;   // the layer's tier and stream, as moe_group found them
    cudaStream_t st = pd.stream;
    float* h_rows = m_.shared_tier(pend_card_).h_rows;
    bool ok = true;
    if (pd.cpu) tier.finish_cpu();
    if (pd.reading) {
        if (tier.await_reads(err)) {
            tier.start_cpu_window(pd.tl, m_.shared_tier(pend_card_).h_x, pd.lk, pd.use, h_rows, /*reading=*/true);
            tier.finish_cpu();
        } else {
            ok = false;
        }
        tier.promote(pd.tl, pd.lk);
    }
    std::string pe;
    if (pd.peer && pd.peer_raised && !pd.peer->finish(nullptr, pe)) ok = false;
    if (pd.peer && !pd.peer_raised) pd.peer->raise(0, nullptr, nullptr, pe);   // the armed share goes out empty
    cudaSetDevice(m_.card_device(pend_card_));   // the peer's calls may have left its card current before mark_gap
    if (!pe.empty() && err.empty()) err = pe;
    if (pd.word) {
        std::atomic_thread_fence(std::memory_order_release);   // the rows before the word
        *pd.word_at = pd.word;
    }
    if (pd.reading) tier.mark_gap(st);
    return ok;
}

bool ErnieSession::join_moe(std::string& err) {
    if (!pend_.on) return true;
    if (pend_.jdispatched) {   // the joiner's result
        while (!jdone_.load(std::memory_order_acquire)) platform::cpu_relax();
        pend_.on = false;
        pend_.jdispatched = false;
        if (!jok_ && err.empty()) err = jerr_;
        return jok_;
    }
    const bool ok = join_body(err);
    pend_.on = false;
    return ok;
}

// A decode window's positions and embedding rows into the row buffers (pinned staging), outside its graph.
bool ErnieSession::stage_rows(const int32_t* tokens, int64_t pos0, int T, std::string& err) {
    const int H = g_.n_embd;
    if (!h_stage_pos_ && (!ck(cudaMallocHost(&h_stage_pos_, kMaxDecodeWindow * sizeof(int32_t)), "stage pos", err) ||
                          !ck(cudaMallocHost(&h_stage_emb_, (size_t) kMaxDecodeWindow * H * sizeof(float)), "stage emb", err)))
        return false;
    for (int t = 0; t < T; ++t) {
        h_stage_pos_[t] = (int32_t) (pos0 + t);
        if (!m_.embedding_row(tokens[t], h_stage_emb_ + (size_t) t * H)) {
            err = "ernie55: token id out of vocabulary range";
            return false;
        }
    }
    cudaMemcpyAsync(d_pos_, h_stage_pos_, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(d_x_in_, h_stage_emb_, (size_t) T * H * sizeof(float), cudaMemcpyHostToDevice, stream_);
    if (split_) {   // the head card's layers read the same positions; its rows cross on hand_off
        ToCard there{*this, 1};
        cudaMemcpyAsync(d_pos_, h_stage_pos_, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    }
    return true;
}

}  // namespace basalt::models::ernie55
