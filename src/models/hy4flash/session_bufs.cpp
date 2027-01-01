// src/models/hy4flash/session_bufs.cpp - Session scratch building and adoption, the row buffers and their use.
#include "models/hy4flash/session_internal.hpp"

#include "basalt/prefill/moe_mxfp8.hpp"

namespace basalt::models::hy4flash {

// The shared forward scratch, allocated once (alloc and pin put it in `sc`, which frees it with the last session).
bool Session::build_scratch(Scratch& sc, std::string& err) {
    const int64_t ctx = m_.context();
    namespace mmq = basalt::prefill::mmq;
    bool ok = true;
    alloc_to_ = &sc.dev;
    pin_to_ = &sc.pinned;
    auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
    const int64_t pools = ctx / g_.idx_pool + 1;
    sc.iscore = f(pools * kIdxRows);
    sc.iidx_meta = (int32_t*) alloc((size_t) kIdxRows * 3 * 4, ok);
    sc.pos_d = (int32_t*) alloc(16, ok);
    if (ok && cudaMallocHost((void**) &sc.pos_h, 16) == cudaSuccess) sc.pinned.push_back(sc.pos_h);
    else ok = false;
    size_t attw = 0;   // the chunked attention's workspace: the largest a layer needs; zero from the start
    for (int l = 0; l < g_.n_layers; ++l) attw = std::max(attw, mla_attend_work_bytes(g_.heads[(size_t) l], max_cells(l), kMaxWindow));
    sc.attw = alloc(attw, ok);
    if (ok) cudaMemset(sc.attw, 0, attw);
    sc.q8 = alloc(std::max<size_t>(bk::native_q8_1_bytes(16384, kMaxWindow), 1 << 16), ok);
    {
        // dense EXL3 (mul1) projections of a hybrid pack: the transformed activations and inner products of one row block
        int64_t exl3_in = 0, exl3_out = 0;
        size_t exl3_q8 = 0;
        for (const auto& [name, t] : m_.pack().tensors)
            if (t.type >= bk::kDenseExl3TypeBase && t.type <= bk::kDenseExl3TypeBase + 16 && t.shape.size() == 2) {
                exl3_in = std::max(exl3_in, (int64_t) t.shape[0]);
                exl3_out = std::max(exl3_out, (int64_t) t.shape[1]);
                exl3_q8 = std::max(exl3_q8, bk::dense_q8_scratch_bytes((int64_t) t.shape[1], (int64_t) t.shape[0]));
            }
        if (exl3_in > 0) {
            sc.exl3_bytes = bk::dense_mul1_scratch_bytes(bk::kDenseMul1Rows, exl3_in, exl3_out);
            sc.exl3 = alloc(sc.exl3_bytes, ok);
            sc.exl3_q8_bytes = exl3_q8;
            sc.exl3_q8 = alloc(exl3_q8, ok);
        }
    }
    const int rows = m_.batch_rows();
    sc.xq_n = alloc(bk::native_q8_1_bytes(g_.n_embd, rows), ok);
    sc.ex_xq = alloc(bk::native_q8_1_bytes(g_.n_latent, rows), ok);
    size_t scr = bk::native_expert_scratch_bytes(rows * kMaxUsed, g_.n_ff_exp);
    bool has_v8 = false;
    for (const ExpertLayer& el : m_.pack().experts) has_v8 = has_v8 || el.has_per_expert();
    if (m_.has_stq_layers()) {   // the grouped and fused kernels' scratch at the window's entries (exl3_kernels.hpp)
        scr = std::max(scr, bk::exl3_expert_scratch_bytes(rows * kMaxUsed, g_.n_latent, g_.n_ff_exp));
        scr = std::max(scr, bk::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_latent, g_.n_ff_exp));
    }
    sc.ex_scr = alloc(scr, ok);
    sc.ex_rows = f((int64_t) rows * kMaxUsed * g_.n_latent);
    // an EXL3/STQ pack's decode plan travels in one wide put_words launch (kMaxV8Words words, its rows are ex_rows')
    const size_t v8_plan = (has_v8 || m_.has_stq_layers()) ? (size_t) kMaxV8Words * 4 : 0;
    sc.ex_plan = alloc(std::max(sizeof(WidePut), v8_plan), ok);
    sc.ex_plan2 = alloc(std::max(sizeof(WidePlan), v8_plan), ok);
    // the doorbell: the router's ids reach the host through mapped memory behind a sequence word; the weighted sum waits
    // for a word the host writes once the CPU's and the second card's rows landed
    {
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (cudaHostAlloc((void**) &sc.h_ids, (size_t) kLookupK * 4, kMapped) != cudaSuccess) ok = false;
        else {
            sc.pinned.push_back(sc.h_ids);
            if (cudaHostGetDevicePointer((void**) &sc.d_ids, sc.h_ids, 0) != cudaSuccess) ok = false;
        }
        if (cudaHostAlloc((void**) &sc.h_words, 64, kMapped) != cudaSuccess) ok = false;
        else {
            sc.pinned.push_back(sc.h_words);
            sc.h_words[0] = sc.h_words[1] = 0;
            if (cudaHostGetDevicePointer((void**) &sc.d_words, sc.h_words, 0) != cudaSuccess) ok = false;
        }
        if (cudaHostAlloc((void**) &sc.stage_h, kStageInts * 4, kMapped) != cudaSuccess) ok = false;
        else {
            sc.pinned.push_back(sc.stage_h);
            if (cudaHostGetDevicePointer((void**) &sc.stage_d, sc.stage_h, 0) != cudaSuccess) ok = false;
        }
    }
    // the prompt path's experts: two staged launches (blobs, rows and bounds), the pairs' outputs, and the quantised rows.
    // All-STQ cards never enter MMQ prompt paths; skip unused MMQ staging and size xq1/xq2 to the FP16 slices.
    const bool all_stq = m_.all_stq_layers() || all_card_layers_exl3();
    const size_t stride = m_.expert_stride();
    const size_t stage_blob_b = scratch_stage_blob_bytes(all_stq, stride, kStageExperts, expert_past());
    for (Scratch::Staged& b : sc.stage) {
        if (stage_blob_b > 0) {
            b.blobs = (uint8_t*) alloc(stage_blob_b, ok);
            if (ok) cudaMemset(b.blobs + stride * kStageExperts, 0, expert_past());
        }
        b.tok = (int32_t*) alloc((size_t) kLaunchRows * 4, ok);
        if (!all_stq) {
            b.bounds = (int32_t*) alloc((kStageExperts + 1) * 4, ok);
            b.w_gu = (const void**) alloc((size_t) kStageExperts * sizeof(void*), ok);
            b.w_dn = (const void**) alloc((size_t) kStageExperts * sizeof(void*), ok);
        }
    }
    const bool has_pair1 = m_.has_stq_pair1();
    const bool need_exl3_dq = m_.has_stq_layers() && !m_.all_stq_pair1();
    const size_t stq_x_b = need_exl3_dq ? (size_t) kStqChunkRows * (size_t) g_.n_latent * 2 : 0;
    const size_t stq_h_b = need_exl3_dq ? (size_t) kStqChunkRows * (size_t) g_.n_ff_exp * 2 : 0;
    const size_t xq1_b = scratch_xq_bytes(all_stq, mmq::q8_bytes(kLaunchRows, g_.n_latent), stq_x_b);
    const size_t xq2_b = scratch_xq_bytes(all_stq, mmq::q8_bytes(kLaunchRows, g_.n_ff_exp), stq_h_b);
    if (xq1_b > 0) sc.xq1 = alloc(xq1_b, ok);
    if (xq2_b > 0) sc.xq2 = alloc(xq2_b, ok);
    sc.heads_ids = (int32_t*) alloc(((size_t) max_heads_ * kAttRows + kMmqTile) * 4, ok);
    sc.heads_bounds = (int32_t*) alloc((size_t) (max_heads_ + 1) * 4, ok);
    sc.rowptr_d = (const float**) alloc(kLookupK * sizeof(void*), ok);
    {
        void* q = nullptr;
        if (ok && cudaMallocHost(&q, kLookupK * 2 * 4) == cudaSuccess) { sc.pinned.push_back(q); sc.h_rowptr = (const float**) q; }
        else ok = false;
    }
    // MMQ's row bounds {0, n} of a product of n rows, for every n of an attention step
    sc.bounds_tab = (int32_t*) alloc((size_t) 2 * (kAttRows + 1) * 4, ok);
    if (ok) {
        std::vector<int32_t> tab((size_t) 2 * (kAttRows + 1));
        for (int n = 0; n <= kAttRows; ++n) tab[(size_t) 2 * n + 1] = n;
        basalt::core::device_copy(sc.bounds_tab, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    }
    if (cudaHostAlloc(&sc.h_plan, sizeof(WindowPlan), cudaHostAllocPortable) != cudaSuccess) ok = false;
    else sc.pinned.push_back(sc.h_plan);
    if (g_.adapter_rank > 0) {
        constexpr int64_t kAdChunkRows = 512;
        const int64_t ad_rows_cap = std::max<int64_t>((int64_t) rows * g_.hc_mult, kAdChunkRows * g_.hc_mult);
        sc.ad_rows = (int32_t*) alloc((size_t) rows * 4, ok);
        sc.ad_z = (float*) alloc(bk::adapter::scratch_floats(2, ad_rows_cap, g_.adapter_rank) * 4, ok);
    }
    // the STQ / EXL3 prompt path: fused on-the-fly PAIR1 scratch (zero FP16 weight dequant) plus legacy EXL3 FP16
    // dequant ring only when non-PAIR1 EXL3 experts are present.
    if (m_.has_stq_layers()) {
        const int64_t L = g_.n_latent, F = g_.n_ff_exp;
        for (uint8_t*& b : sc.stq_stage_dev) b = (uint8_t*) alloc(stride, ok);   // one expert's blob per slot
        if (has_pair1) {
            sc.stq_pair1_cap_rows = 1024;
            sc.stq_pair1_max_group = 32;
            sc.stq_pair1_scr = alloc(basalt::prefill::stq::scratch_bytes(sc.stq_pair1_cap_rows,
                                                                         sc.stq_pair1_max_group, L, F),
                                     ok);
        }
        if (need_exl3_dq) {
            for (int i = 0; i < kStqDqSlots; ++i) {
                sc.stq_dq_gu[i] = alloc((size_t) 2 * F * L * 2, ok);
                sc.stq_dq_dn[i] = alloc((size_t) L * F * 2, ok);
            }
            sc.stq_gu = alloc((size_t) kStqChunkRows * 2 * F * 4, ok);
            sc.stq_fused_scr = alloc(bk::exl3_expert_scratch_bytes(kStqFusedRows, L, F), ok);
            const size_t fpin = sizeof(StqFusedPlan) * (size_t) 2 * g_.n_expert;
            sc.stq_fused_plan = (StqFusedPlan*) alloc(fpin, ok);
            if (ok && cudaHostAlloc((void**) &sc.h_stq_fused_plan, fpin, cudaHostAllocPortable) == cudaSuccess)
                sc.pinned.push_back(sc.h_stq_fused_plan);
            else ok = false;
            if (ok && cudaStreamCreateWithFlags(&sc.stq_dq_stream, cudaStreamNonBlocking) != cudaSuccess) ok = false;
            for (int i = 0; ok && i < kStqDqSlots; ++i)
                ok = cudaEventCreateWithFlags(&sc.stq_dq_done[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&sc.stq_dq_free[i], cudaEventDisableTiming) == cudaSuccess;
        }
        // the EXL3 routed-expert MXFP8 prompt batch (--exl3-mxfp8-prompt): dequantized block_mxfp8 weights (kStqMxBatch
        // experts), the guard product rows [kStqMxRows][2F] fp32, the gate/up/down activation planes of those rows, and
        // the small device tables (blob pointers, batch-local bounds, 128-row block offsets) with their pinned host twins
        if (m_.exl3_mxfp8_prompt()) {
            const size_t eb = bk::exl3_mxfp8_expert_bytes(L, F);
            sc.stq_mx_w = alloc(eb ? (size_t) bk::kStqMxBatch * eb : 0, ok);
            sc.stq_mx_z = (float*) alloc((size_t) bk::kStqMxRows * 2 * (size_t) F * 4, ok);
            sc.stq_mx_gact = alloc(prefill::mxfp8::act_bytes(bk::kStqMxRows, L), ok);
            sc.stq_mx_uact = alloc(prefill::mxfp8::act_bytes(bk::kStqMxRows, L), ok);
            sc.stq_mx_hact = alloc(prefill::mxfp8::act_bytes(bk::kStqMxRows, F), ok);
            const size_t slots = (size_t) bk::kStqMxSlots;
            const size_t nblk = (size_t) prefill::mxfp8::max_blocks(bk::kStqMxRows, bk::kStqMxBatch) + 1;
            sc.stq_mx_blobs = alloc(slots * (size_t) bk::kStqMxBatch * sizeof(unsigned long long), ok);
            sc.stq_mx_bounds = alloc(slots * (size_t) (bk::kStqMxBatch + 1) * 4, ok);
            sc.stq_mx_blkoff = alloc(slots * nblk * 4, ok);
            if (ok && cudaMallocHost(&sc.h_stq_mx_blobs, slots * (size_t) bk::kStqMxBatch * sizeof(unsigned long long)) == cudaSuccess)
                sc.pinned.push_back(sc.h_stq_mx_blobs);
            else ok = false;
            if (ok && cudaMallocHost(&sc.h_stq_mx_bounds, slots * (size_t) (bk::kStqMxBatch + 1) * 4) == cudaSuccess)
                sc.pinned.push_back(sc.h_stq_mx_bounds);
            else ok = false;
            if (ok && cudaMallocHost(&sc.h_stq_mx_blkoff, slots * nblk * 4) == cudaSuccess) sc.pinned.push_back(sc.h_stq_mx_blkoff);
            else ok = false;
            for (size_t s = 0; ok && s < slots; ++s)
                ok = cudaEventCreateWithFlags(&sc.stq_mx_done[s], cudaEventDisableTiming) == cudaSuccess;
        }
    }
    alloc_to_ = &bufs_;
    pin_to_ = &pinned_;
    if (!ok) {
        err = "out of device memory for the forward scratch";
        return false;
    }
    return make_bufs(sc.dec, kMaxWindow, err);
}

// The session's pointers into the shared scratch.
void Session::adopt(Scratch& sc) {
    iscore_ = sc.iscore; iidx_meta_ = sc.iidx_meta; pos_d_ = sc.pos_d; pos_h_ = sc.pos_h; attw_ = sc.attw; q8_ = sc.q8;
    exl3_scratch_ = sc.exl3; exl3_scratch_bytes_ = sc.exl3_bytes;
    exl3_q8_ = sc.exl3_q8; exl3_q8_bytes_ = sc.exl3_q8_bytes;
    xq_n_ = sc.xq_n; ex_xq_ = sc.ex_xq; ex_scr_ = sc.ex_scr; ex_rows_ = sc.ex_rows; ex_plan_ = sc.ex_plan; ex_plan2_ = sc.ex_plan2;
    for (int i = 0; i < 2; ++i) {
        stage_[i].blobs = sc.stage[i].blobs;
        stage_[i].tok = sc.stage[i].tok;
        stage_[i].bounds = sc.stage[i].bounds;
        stage_[i].w_gu = sc.stage[i].w_gu;
        stage_[i].w_dn = sc.stage[i].w_dn;
    }
    xq1_ = sc.xq1; xq2_ = sc.xq2; heads_ids_ = sc.heads_ids; heads_bounds_ = sc.heads_bounds; rowptr_d_ = sc.rowptr_d;
    h_rowptr_ = sc.h_rowptr; bounds_tab_ = sc.bounds_tab; h_plan_ = (WindowPlan*) sc.h_plan;
    h_ids_ = sc.h_ids; d_ids_ = sc.d_ids; h_words_ = sc.h_words; d_words_ = sc.d_words; stage_h_ = sc.stage_h; stage_d_ = sc.stage_d;
    for (int i = 0; i < kStqDqSlots; ++i) {
        stq_dq_gu_[i] = (uint16_t*) sc.stq_dq_gu[i];
        stq_dq_dn_[i] = (uint16_t*) sc.stq_dq_dn[i];
        stq_dq_done_[i] = sc.stq_dq_done[i];
        stq_dq_free_[i] = sc.stq_dq_free[i];
    }
    stq_dq_stream_ = sc.stq_dq_stream;
    stq_gu_ = sc.stq_gu;
    stq_fused_scr_ = sc.stq_fused_scr;
    stq_pair1_scr_ = sc.stq_pair1_scr;
    stq_pair1_cap_rows_ = sc.stq_pair1_cap_rows;
    stq_pair1_max_group_ = sc.stq_pair1_max_group;
    stq_fused_plan_ = sc.stq_fused_plan;
    h_stq_fused_plan_ = sc.h_stq_fused_plan;
    for (int i = 0; i < 2; ++i) stq_stage_[i].blobs = sc.stq_stage_dev[i];
    stq_mx_w_ = sc.stq_mx_w;
    stq_mx_z_ = (float*) sc.stq_mx_z;
    stq_mx_gact_ = (uint8_t*) sc.stq_mx_gact;
    stq_mx_uact_ = (uint8_t*) sc.stq_mx_uact;
    stq_mx_hact_ = (uint8_t*) sc.stq_mx_hact;
    {
        const size_t slots = (size_t) kernels::kStqMxSlots;
        const size_t nblk = (size_t) prefill::mxfp8::max_blocks(kernels::kStqMxRows, kernels::kStqMxBatch) + 1;
        for (size_t s = 0; s < slots; ++s) {
            stq_mx_blobs_[s] = (const unsigned long long*) sc.stq_mx_blobs + s * kernels::kStqMxBatch;
            stq_mx_bounds_[s] = (const int32_t*) sc.stq_mx_bounds + s * (kernels::kStqMxBatch + 1);
            stq_mx_blkoff_[s] = (const int32_t*) sc.stq_mx_blkoff + s * nblk;
            h_stq_mx_blobs_[s] = (unsigned long long*) sc.h_stq_mx_blobs + s * kernels::kStqMxBatch;
            h_stq_mx_bounds_[s] = (int32_t*) sc.h_stq_mx_bounds + s * (kernels::kStqMxBatch + 1);
            h_stq_mx_blkoff_[s] = (int32_t*) sc.h_stq_mx_blkoff + s * nblk;
            stq_mx_done_[s] = sc.stq_mx_done[s];
        }
    }
}

// The buffers for `R` rows; false (with nothing left allocated) when the card has no room. With `count` it allocates nothing and
// adds up the device bytes they would take (each rounded up to the driver's 2 MiB pages, an upper bound).
bool Session::make_bufs(Bufs& b, int R, std::string& err, uint64_t* count) {
    const int64_t E = g_.n_embd;
    bool ok = true;
    static float counted[4];   // a stand-in address the count mode hands out (nothing reads it)
    auto f = [&](int64_t n) {
        void* p = nullptr;
        if (count) {
            *count += (std::max<uint64_t>((uint64_t) n * 4, 16) + (2ull << 20) - 1) / (2ull << 20) * (2ull << 20);
            return counted;
        }
        if (!ok || cudaMalloc(&p, std::max<size_t>((size_t) n * 4, 16)) != cudaSuccess) {
            ok = false;
            return (float*) nullptr;
        }
        b.dev.push_back(p);
        return (float*) p;
    };
    auto pin = [&](int64_t n) {
        void* p = nullptr;
        if (count) return counted;
        if (!ok || cudaMallocHost(&p, (size_t) n * 4) != cudaSuccess) {
            ok = false;
            return (float*) nullptr;
        }
        b.host.push_back(p);
        return (float*) p;
    };
    auto map_pin = [&](int64_t n, float*& dev_out) {
        void* p = nullptr;
        void* dp = nullptr;
        if (count) {
            dev_out = counted;
            return counted;
        }
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (!ok || cudaHostAlloc(&p, std::max<size_t>((size_t) n * 4, 16), kMapped) != cudaSuccess) {
            ok = false;
            dev_out = nullptr;
            return (float*) nullptr;
        }
        b.host.push_back(p);
        if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess) {
            ok = false;
            dev_out = nullptr;
            return (float*) nullptr;
        }
        dev_out = (float*) dp;
        return (float*) p;
    };
    const int A = std::min(R, kAttRows);
    b.rows = R;
    b.arows = A;
    b.X = f((int64_t) R * 4 * E); b.Xn = f((int64_t) R * 4 * E); b.coef = f((int64_t) R * bk::kHcCoef);
    b.hcws = f((int64_t) bk::hc_plain_workspace_floats(R));
    // Three [R, E] buffers cover all eight disjoint row-buffer lifetimes:
    //   cur  <- e (init only), cur (hc_pre scratch), sh (shared expert out, after hc_pre_rms_norm)
    //   xn   <- xn (normed attn/ffn in), moe_out (after xn is dead in moe_head), mlp2 (post-norm out)
    //   attn <- attn (attn out), mlp (ffn out, strictly after attn hc_post)
    b.cur = f((int64_t) R * E); b.xn = f((int64_t) R * E); b.attn = f((int64_t) R * E);
    b.e = b.cur; b.mlp = b.attn; b.mlp2 = b.xn;
    b.attn_raw = f((int64_t) A * E);
    // The prompt's Engram, attention and expert rows take turns in one allocation (ctxp::prompt_scratch). Every other set
    // keeps each of them apart: a batch window's graphs also run the olat rows past the window's, zeros since make_wide.
    // So does a prompt with a second card: a peer writes its share of pair_rows from its own streams.
    ctxp::PromptScratchDims sd;
    sd.rows = R; sd.step_rows = A; sd.heads = max_heads_;
    sd.qk_dim = g_.qk_dim; sd.v_dim = g_.v_dim; sd.rank = g_.kv_lora;
    sd.n_embd = E; sd.n_used = g_.n_used; sd.n_latent = g_.n_latent;
    const ctxp::PromptScratch ps = ctxp::prompt_scratch(sd);
    const bool share = (count || &b == &big_) && !split_ && (!tier_ || !tier_->peer());
    uint8_t* const shared = share ? (uint8_t*) f((int64_t) (ps.bytes / 4)) : nullptr;   // b.dev frees it, once
    const auto rows_at = [&](const ctxp::PromptSlice& s) -> float* {
        if (!share) return f((int64_t) (s.bytes / 4));
        return shared && !count ? (float*) (shared + s.at) : nullptr;
    };
    b.qa = f((int64_t) A * g_.q_lora); b.qan = f((int64_t) A * g_.q_lora); b.q = rows_at(ps.q);
    b.kvraw = f((int64_t) A * kRowWidth); b.qabs = rows_at(ps.qabs);
    b.qcur = rows_at(ps.qcur); b.olat = rows_at(ps.olat);
    b.vout = rows_at(ps.vout); b.gate = rows_at(ps.gate);
    b.ik = f((int64_t) A * g_.idx_dim); b.ikn = f((int64_t) A * g_.idx_dim); b.ivt = f((int64_t) A * g_.idx_dim);
    b.igt = f((int64_t) A * g_.idx_dim); b.iq = f((int64_t) A * g_.idx_heads * g_.idx_dim); b.iw = f((int64_t) A * g_.idx_heads);
    b.icells = (int32_t*) f((int64_t) A * cells_stride_);
    b.meta_d = (int32_t*) f(4 * (int64_t) A);
    // a layer's steps each have their own: the copy of step 0's spans is still queued when the host writes step 1's
    b.steps = (R + A - 1) / A;
    b.meta_h = (int32_t*) pin((int64_t) g_.n_layers * b.steps * 4 * A);
    // gate/up products of the dense layer (A rows of n_ff), of the shared expert (R rows of the expert width) and of a prompt
    // launch (up to kLaunchRows, never more than R * n_used pairs in this chunk); the SwiGLU outputs likewise.
    // All-STQ cards use stq_gu_/xq2_ for routed experts and never enter MMQ or NVFP4 prompt paths, saving ~214 MiB.
    const bool all_stq = m_.all_stq_layers() || all_card_layers_exl3();
    const int64_t launch_rows = all_stq ? 0 : std::min<int64_t>(kLaunchRows, (int64_t) R * g_.n_used);
    int64_t gu_n = std::max<int64_t>({2 * (int64_t) A * g_.n_ff, 2 * (int64_t) R * g_.n_ff_exp, 2 * launch_rows * g_.n_ff_exp});
    const int64_t h_n = std::max<int64_t>({(int64_t) A * g_.n_ff, (int64_t) R * g_.n_ff_exp, launch_rows * g_.n_ff_exp});
    const bool fp4_geom = !all_stq && R >= kFp4MinRows && g_.n_expert <= 512 &&
                          (g_.n_latent == 1536 || g_.n_latent == 2048 || g_.n_latent == 2304 || g_.n_latent == 2816) &&
                          (g_.n_ff_exp == 512 || g_.n_ff_exp == 1152 || g_.n_ff_exp == 1536) &&
                          (g_.n_latent % 256) == 0 && ((2 * g_.n_ff_exp) % 256) == 0;
    const size_t pair_rows_b = (size_t) R * g_.n_used * g_.n_latent * 4;
    if (fp4_geom) {
        const int64_t np = (int64_t) R * g_.n_used;
        const size_t out_b = ((size_t) np * std::max(g_.n_ff_exp, g_.n_latent) * 2 + 255) & ~(size_t) 255;
        const size_t a4h_b = (basalt::prefill::fp4::a4_bytes(np, 2 * g_.n_ff_exp, g_.n_expert) + 255) & ~(size_t) 255;
        if (out_b + a4h_b > pair_rows_b) gu_n = std::max<int64_t>(gu_n, (int64_t) ((a4h_b + 3) / 4));
    }
    b.gu = f(gu_n); b.h = f(h_n);
    b.gu_bytes = (size_t) gu_n * 4;
    b.h_bytes = (size_t) h_n * 4;
    b.pair_rows_bytes = pair_rows_b;
    if (fp4_geom) {
        const int64_t np = (int64_t) R * g_.n_used;
        b.fp4_bounds = (int32_t*) f(g_.n_expert + 1);
        b.fp4_tile_off = (int32_t*) f(g_.n_expert + 1);
        b.fp4_blk_off = (int32_t*) f(g_.n_expert + 1);
        b.fp4_tok = (int32_t*) f(np);
        b.fp4_dst = (int32_t*) f(np);
        b.fp4_exp = (int32_t*) f(np);
        b.fp4_gsx = f(R);
        b.fp4_gsh = f((int64_t) basalt::prefill::fp4::scale_count(np, g_.n_expert));
        b.fp4_sort_scr = f((int64_t) ((bk::moe_sort_scratch((int) np, g_.n_expert) + 3) / 4));
        for (int i = 0; i < 2; ++i) {
            b.fp4_blobs[i] = (unsigned long long*) f((int64_t) g_.n_expert * (int64_t) (sizeof(unsigned long long) / 4));
            b.h_fp4_blobs[i] = (unsigned long long*) pin((int64_t) g_.n_expert * (int64_t) (sizeof(unsigned long long) / 4));
        }
    }
    b.rlog = f((int64_t) R * g_.n_expert); b.rw = f((int64_t) R * 16); b.ids = (int32_t*) f((int64_t) R * 16);
    b.xlat = f((int64_t) R * g_.n_latent); b.lat_out = f((int64_t) R * g_.n_latent); b.moe_out = b.xn; b.sh = b.cur;
    const int64_t eraw_row = m_.pack().engram.present ? (int64_t) m_.pack().engram.n_cols() * m_.pack().engram.row_values : 0;
    b.erows = rows_at(ps.erows); b.ekv = rows_at(ps.ekv); b.evalid = f(A);
    b.eraw = eraw_row > 0 ? (uint8_t*) f(((int64_t) A * eraw_row + 3) / 4) : nullptr;
    b.pair_rows = rows_at(ps.pair_rows);
    b.pair_map = (int32_t*) f((int64_t) R * g_.n_used); // the identity maps are the ids of MMQ products: a tile reads the ids of its 128 columns, past the last row of the product
    b.pair_ident = (int32_t*) f((int64_t) R * g_.n_used + kMmqTile);
    b.mmq_ident = (int32_t*) f(A + kMmqTile);
    if (eraw_row > 0) {
        float* d_eraw_f = nullptr;
        b.h_eraw = (uint8_t*) map_pin(((int64_t) R * eraw_row + 3) / 4, d_eraw_f);
        b.d_eraw = (uint8_t*) d_eraw_f;
    }
    b.h_e = map_pin((int64_t) R * E, b.d_e);
    b.h_evalid = map_pin(R, b.d_evalid);
    // The pinned staging that reads the experts' VRAM pointers zero-copy only pays when every expert is on the main
    // card; with a RAM or peer tier the ring already stages them, and the pinned path stalls the layer behind its
    // router ids (measured: Hy4 16K prefill 4096 -> 2950 tok/s). A pack with STQ layers needs the same staging for
    // its dequant path's ids even where no MMQ product exists.
    const bool prompt_mmq =
        R > kMaxWindow && (basalt::prefill::mmq::built() || m_.has_stq_layers()) && tier_ && tier_->all_on_main();
    if (prompt_mmq) {
        const int64_t n_pairs = (int64_t) R * g_.n_used;
        const int64_t bnd_cap = (int64_t) 2 * g_.n_expert + 64;
        b.hid_pin = (int32_t*) pin(n_pairs);
        for (int i = 0; i < 2; ++i) {
            b.h_tok[i] = (int32_t*) pin(n_pairs);
            b.h_map[i] = (int32_t*) pin(n_pairs);
            b.h_bnd[i] = (int32_t*) pin(bnd_cap);
            b.h_w_gu[i] = (const void**) pin((int64_t) g_.n_expert * (int64_t) (sizeof(void*) / 4));
            b.h_w_dn[i] = (const void**) pin((int64_t) g_.n_expert * (int64_t) (sizeof(void*) / 4));
        }
    }
    // the STQ prompt path: the chunk's latent rows in FP16 (its GEMMs gather from them), the per-parity pinned
    // staging of the launches' token rows and of the v8 plans (the streams read them asynchronously), and the
    // largest grouped batch whose scratch fits gu
    const bool stq_prompt = m_.has_stq_layers() && R > kMaxWindow;
    const bool need_exl3_dq = stq_prompt && !m_.all_stq_pair1();
    const bool need_stq_x_f16 = need_exl3_dq || (stq_prompt && tier_ && tier_->peer() != nullptr);
    int64_t stq_v8_max = 0;
    if (stq_prompt) {
        if (need_exl3_dq) {
            int64_t lo = 0, hi = std::min<int64_t>((int64_t) R * g_.n_used, 65535);
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (bk::exl3_expert_scratch_bytes(mid, g_.n_latent, g_.n_ff_exp) <= b.gu_bytes) lo = mid;
                else hi = mid - 1;
            }
            stq_v8_max = lo;
        }
        // Only the prompt and its size probe need batch slots. The wide decode window also uses make_bufs.
        if ((count || &b == &big_) && (m_.has_stq_pair1() || stq_v8_max >= kStqFusedRows) &&
            (!tier_ || !tier_->all_on_main())) {
            const size_t stq_batch_b = (size_t) kStageExperts * m_.expert_stride();
            for (uint8_t*& blobs : b.stq_batch_blobs) blobs = (uint8_t*) f((int64_t) ((stq_batch_b + 3) / 4));
        }
    }
    const int64_t engram_in = m_.pack().engram.present
                                  ? (int64_t) m_.pack().engram.n_cols() * m_.pack().engram.row_values : 0;
    const int64_t max_q8_in = std::max<int64_t>(
        {E, (int64_t) max_heads_ * g_.v_dim, g_.n_ff, g_.n_ff_exp, g_.n_latent, g_.q_lora, engram_in, 16384});
    const size_t mmq_xq_b = std::max<size_t>({
        basalt::prefill::mmq::q8_bytes(A, 16384),
        basalt::prefill::mmq::q8_bytes((int64_t) A * max_heads_, std::max(g_.kv_lora, g_.qk_dim)),
        R > kMaxWindow ? basalt::prefill::q8::act_bytes(A, max_q8_in) : (size_t) 0});
    const size_t xq_xn_b = R > kMaxWindow
                               ? std::max(basalt::prefill::mmq::q8_bytes(A, E), basalt::prefill::q8::act_bytes(A, E))
                               : (size_t) 0;
    auto sc_al = [](int64_t rows_m, int64_t cols_m) -> size_t {
        return cols_m >= 64 && rows_m >= 2 ? ((basalt::prefill::q8::scale_plane_bytes(rows_m, cols_m) + 255u) & ~size_t(255)) : 0;
    };
    const size_t attn_sc_b = sc_al(g_.q_lora, E) + sc_al(kRowWidth, E) +
                             sc_al((int64_t) max_heads_ * g_.qk_dim, g_.q_lora) +
                             sc_al((int64_t) max_heads_ * g_.v_dim, E) +
                             sc_al(E, (int64_t) max_heads_ * g_.v_dim) +
                             sc_al(g_.idx_dim, E) + sc_al((int64_t) g_.idx_heads * g_.idx_dim, g_.q_lora);
    const size_t ffn_sc_b = sc_al(g_.n_latent, E) + 2 * sc_al(g_.n_ff_exp, E) +
                            sc_al(E, g_.n_ff_exp) + sc_al(E, g_.n_latent);
    const size_t dense_sc_b = 2 * sc_al(g_.n_ff, E) + sc_al(E, g_.n_ff);
    const size_t engram_sc_b = m_.pack().engram.present
                                   ? sc_al(5 * E, (int64_t) m_.pack().engram.n_cols() * m_.pack().engram.row_values) : 0;
    const size_t q8_sc_b = R > kMaxWindow ? std::max({attn_sc_b, ffn_sc_b, dense_sc_b, engram_sc_b}) : 0;
    if (count) {
        f((int64_t) ((mmq_xq_b + 3) / 4));
        if (xq_xn_b > 0) f((int64_t) ((xq_xn_b + 3) / 4));
        if (q8_sc_b > 0) f((int64_t) ((q8_sc_b + 3) / 4));
        if (prompt_mmq) f((int64_t) ((basalt::prefill::mmq::q8_bytes(R, g_.n_latent) + 3) / 4));
        if (need_stq_x_f16) f((int64_t) ((((size_t) R * g_.n_latent * 2) + 3) / 4));
        b = Bufs();
        return true;
    }
    if (ok) {
        void* q = nullptr;
        if (cudaMalloc(&q, mmq_xq_b) != cudaSuccess) ok = false;
        else {
            b.dev.push_back(q);
            b.mmq_xq = q;
            b.q8_act_bytes = mmq_xq_b;
        }
    }
    if (ok && xq_xn_b > 0) {
        void* qx = nullptr;
        if (cudaMalloc(&qx, xq_xn_b) != cudaSuccess) ok = false;
        else {
            b.dev.push_back(qx);
            b.xq_xn = qx;
        }
    }
    if (ok && q8_sc_b > 0) {
        void* qsc = nullptr;
        if (cudaMalloc(&qsc, q8_sc_b) != cudaSuccess) ok = false;
        else {
            b.dev.push_back(qsc);
            b.q8_sc_t = (uint16_t*) qsc;
            b.q8_sc_cap = q8_sc_b;
        }
    }
    if (ok && prompt_mmq) {
        void* ql = nullptr;
        if (cudaMalloc(&ql, basalt::prefill::mmq::q8_bytes(R, g_.n_latent)) != cudaSuccess) ok = false;
        else {
            b.dev.push_back(ql);
            b.xq_lat = ql;
        }
    }
    if (ok && stq_prompt) {
        if (need_stq_x_f16) {
            void* q = nullptr;
            if (cudaMalloc(&q, (size_t) R * (size_t) g_.n_latent * sizeof(uint16_t)) != cudaSuccess) ok = false;
            else {
                b.dev.push_back(q);
                b.stq_x_f16 = (uint16_t*) q;
            }
        }
        const int64_t n_pairs = (int64_t) R * g_.n_used;
        const int64_t v8_words = stq_v8_host_words(g_.n_expert);
        for (int i = 0; ok && i < 2; ++i) {
            b.stq_tok_h[i] = (int32_t*) pin(n_pairs);
            if (need_exl3_dq) b.stq_v8_h[i] = (uint32_t*) pin(v8_words);
        }
        b.stq_v8_max_rows = stq_v8_max;
    }
    if (!ok) {
        b.release();
        cudaGetLastError();   // a smaller try must not find this failed allocation as the last error of its first launch
        err = "out of device memory for " + std::to_string(R) + " rows";
        return false;
    }
    if (basalt::prefill::mmq::built() || m_.has_stq_layers()) {
        if (basalt::prefill::mmq::built()) basalt::prefill::mmq::iota(b.mmq_ident, A + kMmqTile, nullptr);
        basalt::prefill::mmq::iota(b.pair_ident, (int64_t) R * g_.n_used + kMmqTile, nullptr);
    }
    cudaDeviceSynchronize();
    return true;
}

// Whether the current card holds `need` more bytes (ctxp::chunk_fits): always, short of a paging driver. The prompt may take
// from --vram-reserve-mib, which covers its scratch, as an allocation does elsewhere, but not from the driver's stall floor.
bool Session::vram_fits(uint64_t need, bool last_resort) {
    const bool paging = basalt::platform::gpu_memory_pages();
    size_t avail = 0;
    if (paging && basalt::core::gpu_mem_info_after_reserve(basalt::core::kPagedRuntimeFloor, &avail, nullptr) != cudaSuccess) {
        cudaGetLastError();
        return true;   // no reading: the allocation decides
    }
    return ctxp::chunk_fits(paging, need, avail, last_resort);
}

// The session's row buffers are `b`'s from here on.
void Session::use(const Bufs& b) {
    big_bufs_ = &b == &big_;
    rows_ = b.rows;
    arows_ = b.arows;
    steps_ = b.steps;
    X_ = b.X; Xn_ = b.Xn; coef_ = b.coef; hcws_ = b.hcws; e_ = b.e; cur_ = b.cur; xn_ = b.xn; attn_ = b.attn; attn_raw_ = b.attn_raw;
    mlp_ = b.mlp; mlp2_ = b.mlp2; qa_ = b.qa; qan_ = b.qan; q_ = b.q; kvraw_ = b.kvraw; qabs_ = b.qabs; qcur_ = b.qcur;
    olat_ = b.olat; vout_ = b.vout; gate_ = b.gate; ik_ = b.ik; ikn_ = b.ikn; ivt_ = b.ivt; igt_ = b.igt; iq_ = b.iq; iw_ = b.iw;
    icells_ = b.icells; meta_d_ = b.meta_d; meta_h_ = b.meta_h; gu_ = b.gu; h_ = b.h; rlog_ = b.rlog; rw_ = b.rw; ids_ = b.ids;
    xlat_ = b.xlat; lat_out_ = b.lat_out; moe_out_ = b.moe_out; sh_ = b.sh; erows_ = b.erows; ekv_ = b.ekv; evalid_ = b.evalid; eraw_ = b.eraw;
    pair_rows_ = b.pair_rows; pair_map_ = b.pair_map; pair_ident_ = b.pair_ident; mmq_ident_ = b.mmq_ident; mmq_xq_ = b.mmq_xq;
    xq_lat_ = b.xq_lat; xq_xn_ = b.xq_xn; hid_pin_ = b.hid_pin;
    q8_sc_t_ = b.q8_sc_t; q8_sc_cap_ = b.q8_sc_cap; q8_act_bytes_ = b.q8_act_bytes;
    q8_sc_reset();
    prompt_pinned_ = b.h_tok[0] != nullptr;
    for (int i = 0; i < 2; ++i) {
        h_tok_[i] = b.h_tok[i]; h_bnd_[i] = b.h_bnd[i]; h_map_[i] = b.h_map[i];
        h_w_gu_[i] = b.h_w_gu[i]; h_w_dn_[i] = b.h_w_dn[i];
    }
    gu_bytes_ = b.gu_bytes; h_bytes_ = b.h_bytes; pair_rows_bytes_ = b.pair_rows_bytes;
    stq_x_f16_ = b.stq_x_f16; stq_v8_max_rows_ = b.stq_v8_max_rows;
    for (int i = 0; i < 2; ++i) {
        stq_batch_blobs_[i] = b.stq_batch_blobs[i];
        stq_tok_h_[i] = b.stq_tok_h[i];
        stq_v8_h_[i] = b.stq_v8_h[i];
    }
    fp4_bounds_ = b.fp4_bounds; fp4_tile_off_ = b.fp4_tile_off; fp4_blk_off_ = b.fp4_blk_off;
    fp4_tok_ = b.fp4_tok; fp4_dst_ = b.fp4_dst; fp4_exp_ = b.fp4_exp;
    fp4_sort_scr_ = b.fp4_sort_scr; fp4_gsx_ = b.fp4_gsx; fp4_gsh_ = b.fp4_gsh;
    for (int i = 0; i < 2; ++i) {
        fp4_blobs_[i] = b.fp4_blobs[i];
        h_fp4_blobs_[i] = b.h_fp4_blobs[i];
    }
    xq_n_type_ = -1;
    xq_n_q8p_ = false;
    h_eraw_ = b.h_eraw; h_e_ = b.h_e; h_evalid_ = b.h_evalid;
    d_eraw_ = b.d_eraw; d_e_ = b.d_e; d_evalid_ = b.d_evalid;
}

}  // namespace basalt::models::hy4flash
