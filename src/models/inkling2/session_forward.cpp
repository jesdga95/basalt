// src/models/inkling2/session_forward.cpp - a session's forward: scratch allocation, layer visits, the side lanes, the head and the batch's admit and complete.
#include "models/inkling2/session_internal.hpp"
#include "basalt/core/cuda_error.hpp"

namespace basalt::models::inkling2 {

// On the current device.
void* Session::alloc(size_t bytes, bool& ok) {
    if (!ok) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { ok = false; return nullptr; }
    const size_t aligned = (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
    for (int c = 0; c < 2; ++c) {
        if (arena_rem_[c] >= aligned && arena_dev_[c] == dev) {
            void* p = arena_ptr_[c];
            arena_ptr_[c] += aligned;
            arena_rem_[c] -= aligned;
            return p;
        }
    }
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
        ok = false;
        return nullptr;
    }
    bufs_.emplace_back(dev, p);
    return p;
}

// Every card's running counts of the experts' lookups, summed into tally_h_ on each lane's own stream.
bool Session::refresh_tally() const {
    const size_t n = (size_t) expert_pairs();
    if (!tally_dirty_ && tally_h_.size() == n) return true;
    tally_h_.assign(n, 0u);
    tally_tmp_.resize(n);
    for (const Lane& k : lane_) {
        if (!k.ex_tally) continue;
        const core::OnDevice on_lane(k.device);
        if (cudaMemcpyAsync(tally_tmp_.data(), k.ex_tally, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, k.stream) != cudaSuccess ||
            core::window_sync::host_sync(k.stream) != cudaSuccess) {
            tally_dirty_ = true;
            return false;
        }
        for (size_t i = 0; i < n; ++i) tally_h_[i] += tally_tmp_[i];
    }
    tally_dirty_ = false;
    return true;
}

// Layer `l` (visit `v`) over `rows` rows: `hid` its input, `blocks` the finished blocks before it, `msgs` (or null)
// the previous pass's messages [kStreams][rows][E]; `full_keys` bounds a full-attention visit's keys. Writes its
// output to `out` (not `hid`), and to `tap` too when set.
void Session::run_layer(const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs, int rows,
               int64_t full_keys, float* out, float* tap) {
    const int l = v.layer;
    const int card = m_.card_of(l);   // the layer split: the layer's card, its scratch and streams
    Lane& k = lane_[card];
    const Scratch& x = *k.x;
    const LayerWeights& w = m_.layer(l);
    const bool full = !g_.swa[(size_t) l];
    const int E = g_.n_embd;
    const size_t RE = (size_t) rows * E;
    VisitCache& c = vc_[(size_t) v.slot];
    const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
    const int n_in = full ? 3 : 1;   // the attention's distinct inputs before the controllers
    // the attention's inputs: the mixes (layer 0's input as it is), normed into q8_1; in the loop's later passes each
    // first takes its message through its controller
    MixNorm mn;
    for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
    mn.st.s[mn.st.n++] = hid;
    mn.queries = w.attn_query;
    mn.eps = g_.rms_eps;
    mn.kv_pos = view_ ? nullptr : x.pos_d_;   // the attention's older cells into L2 while this mix and the projections run
    mn.kv_k = view_ ? nullptr : c.k;          // (one conversation's window only)
    mn.kv_v = c.v;
    mn.kv_cap = c.cap;
    mn.kv_window = c.ring ? g_.window : 0;
    mn.kv_cell = (int) ((size_t) kKvHeads * visit_row_bytes(c.ring));
    mn.ring_k = c.k_ring;
    mn.ring_v = c.v_ring;
    mn.ring_a = c.a_ring;
    if (!msgs) {
        for (int j = 0; j < n_in; ++j) {
            mn.norm[j] = norms[j];
            mn.q8[j] = x.xq_[j];
        }
        mix_norm(mn, n_in, rows, k.stream);
    } else {
        mn.mix_out = x.mix_;
        mn.out_stride = (int64_t) RE;
        mix_norm(mn, n_in, rows, k.stream);
        CtrlArgs ca;
        for (int s = 0; s < 3; ++s) {
            ca.dest[s] = x.mix_ + (full ? s : 0) * RE;
            ca.msg[s] = msgs + s * RE;
            ca.down[s] = w.ctrl_down[s];
            ca.up[s] = w.ctrl_gf[s];
            ca.norm[s] = norms[s];
            ca.q8[s] = x.xq_[s];
        }
        ca.scratch = x.ctrl_scr_;
        ca.rank = g_.gate_rank;
        ca.eps = g_.rms_eps;
        controllers(ca, 3, rows, k.stream);
    }
    // the projections: one product over every row of the fused matrix when the three inputs are one
    AttnPrep ap;
    // A BF16 trunk: the rows are multiplied as they are, against the same q8_1 activations the Q8_0 paths multiply
    // (dequantized, so the only difference left is the weight's precision).
    const bool bf16_trunk = w.proj_bf16 != nullptr;
    const auto bf16_part = [&](int s, const uint16_t* wb, float* y, int n_out) {
        bk::dequant_q8_1_rows(x.xq_[s], x.deq_[s], (int64_t) rows * E, k.stream);
        if (rows <= 8) bk::bf16_gemv_fp32_mmvf_multi(x.deq_[s], E, wb, y, n_out, E, n_out, rows, k.stream);
        else bk::bf16_rows_dot(x.deq_[s], wb, y, rows, n_out, E, k.stream);
    };
    if (!full && !msgs) {
        if (bf16_trunk) bf16_part(0, w.proj_bf16, x.y_, kProj);
        else bk::native_q8_planes_mmvq(w.proj, x.xq_[0], x.y_, E, kProj, rows, k.stream);
        ap.yq = x.y_;
        ap.yk = x.y_ + kProjQ;
        ap.yv = x.y_ + kProjQ + kProjKV;
        ap.ldq = ap.ldk = ap.ldv = kProj;
    } else {
        float* yk = x.y_ + (size_t) rows * kProjQ;
        float* yv = yk + (size_t) rows * kProjKV;
        if (bf16_trunk) {
            bf16_part(0, w.proj_bf16, x.y_, kProjQ);
            bf16_part(1, w.proj_bf16 + (size_t) kRowK * E, yk, kProjKV);
            bf16_part(2, w.proj_bf16 + (size_t) kRowV * E, yv, kProjKV);
        } else {
            // the three products in one launch, each row range with its own input (the same bits as three calls)
            bk::Q80Segments sg;
            sg.n = 3;
            sg.row0[0] = 0, sg.row0[1] = kRowK, sg.row0[2] = kRowV;
            sg.n_out[0] = kProjQ, sg.n_out[1] = sg.n_out[2] = kProjKV;
            sg.x[0] = x.xq_[0], sg.x[1] = x.xq_[1], sg.x[2] = x.xq_[2];
            sg.y[0] = x.y_, sg.y[1] = yk, sg.y[2] = yv;
            bk::native_q8_planes_mmvq_segments(w.proj, kProj, sg, E, rows, k.stream);
        }
        ap.yq = x.y_;
        ap.yk = yk;
        ap.yv = yv;
        ap.ldq = kProjQ;
        ap.ldk = ap.ldv = kProjKV;
    }
    // a window of up to kGuessRows rows: the experts guessed for this visit beside the visit before's router (each row's
    // kGuessExperts / rows best) into L2 on the other side stream, while the attention and the glue before the experts
    // run (it starts once the projections are done)
    const int vi = (int) (&v - g_.visits.data());
    const bool guess = rows <= kGuessRows;
    const bool has_prev_guess = guess && k.guess_pf && vi > 0 && m_.card_of(g_.visits[(size_t) vi - 1].layer) == card;
    // On deep full-attention visits (>= 16K keys = 32..535 MB KV), prefetching before attention_window both contends
    // with attn_mma_kernel on SMs/DRAM and gets evicted from L2 by the KV sweep; deferring past attention_window lands
    // the guessed experts into L2 during o_proj + post_attn + router right before MoE reads them.
    const bool defer_guess = full && full_keys >= 16384;
    const auto launch_guess_prefetch = [&]() {
        const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
        cudaEventRecord(k.pf_ev, k.stream);
        cudaStreamWaitEvent(k.pf_st, k.pf_ev, 0);
        cudaStreamWaitEvent(k.pf_st, k.gs_ev, 0);
        expert_prefetch(x.gs_ids_ + (size_t) vi * kGuessExperts, kGuessExperts / rows * rows, w.blob_table,
                        (uint64_t) Lx.down_off & ~(uint64_t) 15, x.pf_sink_, k.pf_st);
        k.pf_on = true;
    };
    // the output projection into L2 while the attention runs, on the fill side stream; a deep full-attention visit's
    // keys and values would push it out before it is read, and a wide window's attention loses more to the fill's reads
    // than the projection gains
    if (k.out_blocks > 0 && rows <= Scratch::kOutFillRows && !defer_guess) {
        k.fl_on = k.fl_pending = true;   // before anything that can fail, so the join and the drain cover it
        if (cudaEventRecord(k.fl_ev, k.stream) != cudaSuccess || cudaStreamWaitEvent(k.fl_st, k.fl_ev, 0) != cudaSuccess)
            throw std::runtime_error("inkling2: the output projection fill's fork failed");
        l2_fill(w.out, out_bytes(), k.out_blocks, x.fl_sink_, k.fl_st);
    }
    if (has_prev_guess && !defer_guess) launch_guess_prefetch();
    // convolutions, clips, caches (the attention prepares them)
    ap.pos = x.pos_d_;
    ap.full = full;
    ap.k_conv = w.k_conv;
    ap.v_conv = w.v_conv;
    ap.q_scale = w.q_clip;
    ap.r_scale = w.r_clip;
    ap.qk_clip = g_.qk_clip;
    ap.rel_clip = g_.rel_clip;
    ap.eps = g_.rms_eps;
    ap.log_floor = g_.log_floor;
    ap.log_alpha = g_.log_alpha;
    ap.k_ring = c.k_ring;
    ap.v_ring = c.v_ring;
    ap.k_cache = c.k;
    ap.v_cache = c.v;
    ap.cap = c.cap;
    const bool use_fp8 = m_.cache_fp8() || (m_.cache_nvfp4() && c.ring);
    const bool use_nvfp4 = m_.cache_nvfp4() && !c.ring;
    ap.fp8 = use_fp8;
    ap.int8 = m_.cache_int8();
    ap.nvfp4 = use_nvfp4;
    ap.q = x.q_;
    ap.r = x.r_;
    ap.sink = x.sink_;
    // the attention, gated by its row's gate projection and rounded for the output projection
    AttnArgs aa;
    aa.q = x.q_;
    aa.r = x.r_;
    aa.sink = x.sink_;
    aa.rel_table = w.rel_table;
    aa.pos = x.pos_d_;
    aa.k_cache = c.k;
    aa.v_cache = c.v;
    aa.cap = c.cap;
    aa.fp8 = use_fp8;
    aa.int8 = m_.cache_int8();
    aa.nvfp4 = use_nvfp4;
    aa.window = c.ring ? g_.window : 0;
    aa.scale = 1.0f / std::sqrt((float) kHeadDim);
    aa.gate = ap.yq + kOffGate;
    aa.gate_ld = ap.ldq;
    aa.q8 = x.xo_;
    const Segments seg = segments(v.slot, card);   // a batch window's: each conversation's caches of this visit
    ap.seg = aa.seg = seg;
    // The previous graph bucket bounds the first consecutive row from below.
    if (seg.at.n == 0 && seg.at_d == nullptr && full_keys > 1024) {
        int64_t previous = full_keys / 2;
        if (rows == 1 && m_.cache_int8() && full_keys == 2 * kMmaDeepMinKeys)
            previous = kMmaDeepMinKeys - 1;
        aa.min_full_keys = previous + 2 - rows;
    }
    attention_window(ap, aa, rows, c.ring ? (int64_t) g_.window : full_keys, x.att_scr_, k.stream);
    if (has_prev_guess && defer_guess) launch_guess_prefetch();
    bk::native_q8_planes_mmvq(w.out, x.xo_, x.o_, kOutRows, E, rows, k.stream);
    // a wider window: the experts this visit took in the window before into L2 on the side stream, while the glue
    // before the experts runs (it starts once the output projection is done)
    if (!guess && rows <= kDecodeRows) {
        const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
        cudaEventRecord(k.ra_ev, k.stream);
        cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
        expert_read_ahead(k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi, (uint64_t) Lx.down_off & ~(uint64_t) 15, k.ra_st);
        k.ra_on = true;
    }
    // the attention's convolution and the residual (a block's first layer starts a new sum), then the MLP's input
    PostAttn pa;
    pa.o = x.o_;
    pa.pos = x.pos_d_;
    pa.taps = w.attn_post_conv;
    pa.ring = c.a_ring;
    pa.seg = seg;
    pa.hid = hid;
    pa.boundary = g_.boundary(l);
    pa.resid = x.resid_;
    for (int i = 0; i < n_blocks; ++i) pa.blocks[pa.n_blocks++] = blocks[i];
    pa.query = w.ffn_query;
    pa.norm = w.ffn_norm;
    pa.eps = g_.rms_eps;
    pa.xh = x.xh_;
    pa.xh_bf16 = expert_input_bf16(w.gu_type);
    float* nrm = guess ? x.nrm1_ + (size_t) vi * kGuessRows * E : x.nrm_;   // a visit's own rows: the next visit's guess reads them later
    pa.norm_out = nrm;
    if (msgs) pa.mix_out = x.mix_;
    post_attn(pa, rows, k.stream);
    if (msgs) {
        CtrlArgs ca;
        ca.dest[0] = x.mix_;
        ca.msg[0] = msgs + 3 * RE;
        ca.down[0] = w.ctrl_down[3];
        ca.up[0] = w.ctrl_gf[3];
        ca.norm[0] = w.ffn_norm;
        ca.xh = x.xh_;
        ca.xh_bf16 = expert_input_bf16(w.gu_type);
        ca.norm_out = nrm;
        ca.scratch = x.ctrl_scr_;
        ca.rank = g_.gate_rank;
        ca.eps = g_.rms_eps;
        controllers(ca, 1, rows, k.stream);
    }
    // the experts
    const bool on_cpu = cpu_ >> l & 1;   // the RAM experts' pairs on the CPU, beside the card's
    if (on_cpu) {   // open until finish is queued: a throw between leaves the fork or ring outside the call's sync
        fork_open_ = true;
        sh_->cpu->rows(l, rows, nrm, k.stream);   // quantized on the host while the router chooses
    }
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = E;
    ra.k = g_.n_used;
    ra.weight_scale = g_.expert_scale;
    ra.gate = bk::RouterGate::Sigmoid;
    const bool guess_next = guess && k.guess_pf && vi + 1 < (int) g_.visits.size() && m_.card_of(g_.visits[(size_t) vi + 1].layer) == card;
    if (guess_next) cudaEventRecord(k.ra_ev, k.stream);   // the MLP input is in
    // the routed ids: a visit's own slot when the session ranks its copies by kept rows (decode_kept), else the scratch
    int32_t* const ids = k.win_ids ? k.win_ids + (size_t) vi * sh_->max_rows * g_.n_used : x.ids_;
    if (g_.n_expert == 128 && rows <= kDecodeRows) {
        bk::router_logits(nrm, w.router, rows, ra, x.rlog_, k.stream);
    } else {
        bk::router(nrm, w.router, w.router_bias, rows, ra, x.rlog_, ids, x.rw_, k.stream);
    }
    if (guess_next) {   // the next visit's experts: its router on this visit's MLP input, beside this visit's router
        const LayerWeights& nw = m_.layer(g_.visits[(size_t) vi + 1].layer);
        bk::RouterArgs ga = ra;
        ga.k = kGuessExperts / rows;
        cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
        bk::router(nrm, nw.router, nw.router_bias, rows, ga, x.gs_log_, x.gs_ids_ + (size_t) (vi + 1) * kGuessExperts, x.gs_w_, k.ra_st);
        cudaEventRecord(k.gs_ev, k.ra_st);
        k.ra_on = true;
    }
    if (g_.n_expert == 128 && rows <= kDecodeRows) {
        router_select_plan(x.rlog_, w.router_bias, rows, g_.n_used, g_.n_expert, g_.expert_scale, ids, x.rw_,
                           w.blob_table, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, k.stream,
                           k.ex_tally + (size_t) l * g_.n_expert, k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi);
    } else {
        basalt::kernels::moe_plan(ids, rows, g_.n_used, g_.n_expert, w.blob_table, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, k.stream,
                 k.ex_tally + (size_t) l * g_.n_expert, k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi);
    }
    if (on_cpu) sh_->cpu->start(l, rows, ids, k.stream);
    ExpertCall ec;
    ec.L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
    ec.L.gate_softcap = g_.gate_softcap;
    ec.L.up_softcap = g_.up_softcap;
    ec.ptr = x.ex_ptr_;
    ec.start = x.ex_start_;
    ec.n_groups = x.ex_ng_;
    ec.dst = x.ex_dst_;
    ec.tok = x.ex_tok_;
    ec.pairs = rows * g_.n_used;
    ec.n_expert = g_.n_expert;
    ec.x = x.xh_;
    ec.h = x.ex_h_;
    ec.tickets = x.ex_tk_;
    MoeFinish mf;
    mf.rows = x.ex_rows_;
    mf.w = x.rw_;
    mf.k = g_.n_used;
    mf.pos = x.pos_d_;
    mf.taps = w.ffn_post_conv;
    mf.ring = c.m_ring;
    mf.seg = seg;
    mf.resid = x.resid_;
    mf.out = out;
    mf.tap = tap;
    // the next visit's input projection into L2 on its own side stream: through the merge's wait on the CPU pool, or
    // beside the down half when the card holds every expert; it only reads, and joins with the other side streams
    const auto fill_next = [&] {
        // a card without the guesses: a wide window's read-ahead of its experts would push the projection out
        if (!k.guess_pf && !guess) return;
        if (k.fl_blocks <= 0 || vi + 1 >= (int) g_.visits.size() || m_.card_of(g_.visits[(size_t) vi + 1].layer) != card)
            return;
        // a bf16 trunk's planes are not what decode reads, so there is nothing to fill for it
        if (m_.layer(g_.visits[(size_t) vi + 1].layer).proj_bf16 != nullptr) return;
        k.fl_on = k.fl_pending = true;   // before anything that can fail, so the join and the drain cover it
        if (cudaEventRecord(k.fl_ev, k.stream) != cudaSuccess || cudaStreamWaitEvent(k.fl_st, k.fl_ev, 0) != cudaSuccess)
            throw std::runtime_error("inkling2: the projection fill's fork failed");
        l2_fill(m_.layer(g_.visits[(size_t) vi + 1].layer).proj, proj_bytes(), k.fl_blocks, x.fl_sink_, k.fl_st);
    };
    const bool fast_experts = (w.gu_type == 40 || w.gu_type == 46) && w.d_type == w.gu_type;
    if (fast_experts) {
        experts_gate_up(ec, k.stream);
        if (on_cpu) {   // the card's rows, the RAM experts' rows beside them, then the finish
            experts_down_rows(ec, mf, rows, k.stream);
            fill_next();
            sh_->cpu->finish(l, rows, ids, x.ex_rows_, k.ex_tally + (size_t) l * g_.n_expert, k.stream);
            fork_open_ = false;
            experts_finish(ec, mf, rows, k.stream);
        } else {
            // On cards that already prefetch guessed experts, leave the down pass the full read bandwidth.
            if (!k.guess_pf) fill_next();
            experts_down(ec, mf, rows, k.stream);
        }
    } else {   // Q8_0 / other native expert formats (e.g. DQ8 packs' layers 20-23)
        bk::native_quantize_q8_1(nrm, x.xq_[0], (int) E, rows, k.stream);
        bk::native_expert_grouped(ec.L, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_,
                                  std::min(ec.pairs, g_.n_expert), ec.pairs, x.xq_[0], x.ex_h_, x.ex_rows_, k.stream);
        if (on_cpu) {
            fill_next();
            sh_->cpu->finish(l, rows, ids, x.ex_rows_, k.ex_tally + (size_t) l * g_.n_expert, k.stream);
            fork_open_ = false;
        }
        experts_finish(ec, mf, rows, k.stream);
    }
}

// The kernels' segment table of visit cache `slot` in the batch window in flight (none outside one).
Segments Session::segments(int slot, int card) const {
    Segments s;
    if (!view_) return s;
    s.at_d = lane_[card].x->at_d_;
    s.n_segs = view_->n;
    s.max_seg_rows = 1;
    for (int i = 0; i < view_->n; ++i) {
        s.max_seg_rows = std::max(s.max_seg_rows, view_->w.segs[(size_t) i].rows);
        const VisitCache& c = static_cast<const Session*>(view_->ss[i])->vc_[(size_t) slot];
        s.c[i] = {c.k, c.v, c.k_ring, c.v_ring, c.a_ring, c.m_ring};
    }
    return s;
}

// The forward of `rows` rows at positions pos0.. (tokens, or host embedding rows when `emb` is set, which must stay
// as they are until the window's sync); then the head over the last `head` rows (0: none).
// `graphed` false: the window runs direct, with no graph captured for its shape (a prompt's read, whose shapes the decode
// never takes, would fill the card's spare with graphs).
bool Session::forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, std::string& err, bool graphed) {
    if (sh_->cpu && sh_->cpu->stopped()) {
        err = "the CPU experts were stopped";
        return false;
    }
    cpu_ = cpu_layers();
    if (cpu_) sh_->cpu->wake();
    tally_dirty_ = true;
    if (!layers(rows, head, stage(tokens, emb, rows, pos0, nullptr), err, graphed) || !check(err)) return false;
    dspark_.note(pos0, rows);   // DSPARK HOOK: the host's record of the rows the drafter took
    return true;
}

// Separate the scalar and MMA singleton buckets at the INT8 cutoff.
int64_t Session::full_keys_of(int64_t last, int rows) const {
    int64_t full_keys = 1024;
    while (full_keys < last + 1) full_keys <<= 1;
    if (rows == 1 && m_.cache_int8() && full_keys == kMmaDeepMinKeys)
        return last + 1 < kMmaDeepMinKeys ? kMmaDeepMinKeys - 1 : 2 * kMmaDeepMinKeys;
    return full_keys;
}

// A call's inputs to the card: its tokens and positions (pos0.., or every row's own in `positions`), its first rows;
// returns the full visits' launch bound.
int64_t Session::stage(const int32_t* tokens, const float* emb, int rows, int64_t pos0, const int32_t* positions,
              const bk::WindowSegs* wsegs) {
    const int E = g_.n_embd;
    const size_t RE = (size_t) rows * E;
    const int mr = sh_->max_rows;
    const int stride = 2 * mr + kSegWords;
    // the tokens, positions, and segment table through a ring of pinned slots
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * stride;
    int64_t last = 0;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[mr + i] = positions ? positions[i] : (int32_t) (pos0 + i);
        last = std::max<int64_t>(last, io[mr + i]);
    }
    bk::WindowSegs empty_segs{};
    std::memcpy(io + 2 * mr, wsegs ? wsegs : &empty_segs, sizeof(bk::WindowSegs));
    cudaMemcpyAsync(io_d_, io, (size_t) stride * 4, cudaMemcpyHostToDevice, stream_);
    if (Lane& k = lane_[1]; k.stream) {   // the positions to the second card too, after its last window, before this one
        cudaEventRecord(io_ev0_, stream_);
        cudaSetDevice(k.device);
        cudaStreamWaitEvent(k.stream, io_ev0_, 0);
        cudaMemcpyAsync(k.x->io_d_, io, (size_t) stride * 4, cudaMemcpyHostToDevice, k.stream);
        cudaEventRecord(io_ev1_, k.stream);
        cudaSetDevice(m_.device());
        cudaStreamWaitEvent(stream_, io_ev1_, 0);
    }
    cudaEventRecord(stage_ev_[slot], stream_);
    float* x0 = buf(Buf::X0);
    if (emb) {
        cudaMemcpyAsync(x0, emb, RE * 4, cudaMemcpyHostToDevice, stream_);
    } else {
        bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, rows, E, emb_, stream_);
        bk::rms_norm_rows(emb_, m_.embed_norm(), rows, E, g_.rms_eps, x0, stream_);
    }
    return full_keys_of(last, rows);
}

// The layers and the head of a window of `rows` rows: replayed from its shape's graph, captured on the shape's second
// window (its first runs direct, outside a capture).
bool Session::layers(int rows, int head, int64_t full_keys, std::string& err, bool graphed) {
    if (!drop_stale_read_ahead(err)) return false;
    if (!graphed) {
        window_cold_ = true;
        body(rows, head, full_keys);
        return true;
    }
    const Shape key{cpu_, ((uint64_t) full_keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows};
    if (const core::CapturedGraph* g = graphs_.find(key)) {
        window_cold_ = false;
        return g->launch(stream_, err);
    }
    window_cold_ = true;
    if (direct_.insert(key).second || graphless_.count(key)) {
        body(rows, head, full_keys);
        return true;
    }
    // a captured window is timed less its capture, so a shape whose graph was evicted gives the draft policy the
    // same reading as a replayed one
    const auto start = std::chrono::steady_clock::now();
    graphs_.make_room();
    for (bool retried = false;; retried = true) {
        core::CapturedGraph g;
        if (!g.begin(stream_, err)) return false;
        try {
            body(rows, head, full_keys);
        } catch (...) {   // the stream leaves the capture before the call's cleanup syncs it
            cudaGraph_t dropped = nullptr;
            cudaStreamEndCapture(stream_, &dropped);
            if (dropped) cudaGraphDestroy(dropped);
            cudaGetLastError();
            throw;
        }
        if (g.end(stream_, err)) {
            capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            window_cold_ = false;
            return graphs_.insert(key, std::move(g)).launch(stream_, err);
        }
        // the graph's own device memory can be what the card is short of when the experts' copies fill it to its spare:
        // once, the least recently run graph goes and the capture is tried again; then the window runs direct and its
        // shape keeps running without a graph. No copy moves: which shape meets the shortage first depends on the
        // windows' widths, and the placement must not. Any other failure fails the window.
        if (g.status() != cudaErrorMemoryAllocation) return false;
        (void) cudaGetLastError();
        err.clear();
        if (!retried && graphs_.evict_oldest()) continue;
        if (graphless_.empty())
            basalt::log::warn("basalt inkling2", "a window's graph found no device memory: windows of its shape run without one");
        graphless_.insert(key);
        body(rows, head, full_keys);
        return true;
    }
}

// Launches only: the visits, then the head. Each kernel may start while the one before it finishes (it waits for it
// before reading what it wrote), so a product streams its first weights during the glue before it.
void Session::body(int rows, int head, int64_t full_keys) {
    for (Lane& k : lane_) k.ra_on = k.pf_on = k.fl_on = false;
    visits_and_head(rows, head, full_keys);
    join_sides(lane_[0]);
}

// Waits for each card's fill whose join was not queued (a window that failed between them), since it writes the
// model's shared sink. One that cannot be waited for (fill_drain.hpp) wedges the model: later requests are refused and
// the engine ends without the CUDA teardown. False: a fill's completion is unconfirmed.
bool Session::drain_fills() noexcept {
    bool out = true;
    for (Lane& k : lane_) {
        if (!k.fl_pending) continue;
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        const bool query_ok = cudaStreamIsCapturing(k.stream, &cs) == cudaSuccess;
        if (fill_drain(true, query_ok, cs != cudaStreamCaptureStatusNone) == FillDrain::Wait &&
            core::window_sync::host_sync(k.fl_st) == cudaSuccess) {
            k.fl_pending = false;
            continue;
        }
        out = false;
    }
    if (!out) {
        m_.wedge();
        basalt::log::error("basalt inkling2", "a projection fill's completion could not be confirmed; restart the engine");
    }
    return out;
}

// The multiprocessors of `device` when its L2 holds `bytes` of a projection beside the most a visit's guess requests (that
// many experts' gate and up parts, any layer; a card that leaves the guess out needs no room for it), else 0. A card
// without the guess still reads experts ahead for wide windows, and fill_next leaves those windows out. A size screen
// only: nothing keeps the filled lines in L2.
int Session::fill_sms(int device, size_t bytes) const {
    int sms = 0, l2 = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess)
        return 0;
    size_t guess = 0;
    if (guess_prefetch_fits(device))
        for (int l = 0; l < g_.n_layers; ++l) {
            const LayerWeights& w = m_.layer(l);
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, g_.n_embd, g_.n_ff_exp);
            guess = std::max(guess, (size_t) std::max(Scratch::kGuessExperts, kAheadExperts) * (size_t) Lx.down_off);
        }
    return bytes + guess <= (size_t) l2 ? sms : 0;
}

// A card's side streams join its window stream.
void Session::join_sides(Lane& k) {
    if (k.ra_on) {
        cudaEventRecord(k.ra_join, k.ra_st);
        cudaStreamWaitEvent(k.stream, k.ra_join, 0);
    }
    if (k.pf_on) {
        cudaEventRecord(k.pf_join, k.pf_st);
        cudaStreamWaitEvent(k.stream, k.pf_join, 0);
    }
    const bool fill = k.fl_on;
    k.ra_on = k.pf_on = k.fl_on = false;
    if (!fill) return;
    if (cudaEventRecord(k.fl_join, k.fl_st) != cudaSuccess || cudaStreamWaitEvent(k.stream, k.fl_join, 0) != cudaSuccess)
        throw std::runtime_error("inkling2: the projection fill's join failed");
    k.fl_pending = false;
}

// The layer split: the window crosses from card `from` to segment `sg`'s card, which waits for it and takes the row
// buffers it reads that were last written on `from` (and, coming back to the first card, the drafter taps the second
// card's visits wrote), through the page-locked slots.
void Session::cross(int from, const Segment& sg, int rows) {
    Lane& a = lane_[from];
    Lane& b = lane_[sg.card];
    const size_t n = (size_t) rows * g_.n_embd;
    join_sides(a);
    cudaSetDevice(a.device);
    if (sh_->peer || sh_->same_dev) {
        // UVA device-to-device copy uses direct peer DMA when peer access is enabled and stays capture-safe in graphs.
        for (Buf buf : sg.pull)
            cudaMemcpyAsync(b.x->role_[(int) buf], a.x->role_[(int) buf], n * 4, cudaMemcpyDeviceToDevice, a.stream);
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(b.device);
        cudaStreamWaitEvent(b.stream, a.hand, 0);
        return;
    }
    const size_t slot = (size_t) sh_->max_rows * g_.n_embd;
    for (size_t i = 0; i < sg.pull.size(); ++i)
        cudaMemcpyAsync(sh_->hand + i * slot, a.x->role_[(int) sg.pull[i]], n * 4, cudaMemcpyDeviceToHost, a.stream);
    cudaEventRecord(a.hand, a.stream);
    cudaSetDevice(b.device);
    cudaStreamWaitEvent(b.stream, a.hand, 0);
    for (size_t i = 0; i < sg.pull.size(); ++i)
        cudaMemcpyAsync(b.x->role_[(int) sg.pull[i]], sh_->hand + i * slot, n * 4, cudaMemcpyHostToDevice, b.stream);
}

// DSPARK HOOK: a second-card visit's input rows to the drafter's tap on the first card (direct peer copy when
// available, or through a page-locked slot beyond the crossings').
void Session::tap_across(int t, const float* rows_dev, int rows) {
    Lane& a = lane_[1];
    const size_t n = (size_t) rows * g_.n_embd;
    if (sh_->peer || sh_->same_dev) {
        cudaMemcpyAsync(dspark_.tap(t), rows_dev, n * 4, cudaMemcpyDeviceToDevice, a.stream);
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(m_.device());
        cudaStreamWaitEvent(stream_, a.hand, 0);
        cudaSetDevice(a.device);
        return;
    }
    float* slot = sh_->hand + (size_t) (sh_->tap_slot0 + t) * sh_->max_rows * g_.n_embd;
    cudaMemcpyAsync(slot, rows_dev, n * 4, cudaMemcpyDeviceToHost, a.stream);
    cudaEventRecord(a.hand, a.stream);
    cudaSetDevice(m_.device());
    cudaStreamWaitEvent(stream_, a.hand, 0);
    cudaMemcpyAsync(dspark_.tap(t), slot, n * 4, cudaMemcpyHostToDevice, stream_);
    cudaSetDevice(a.device);
}

void Session::visits_and_head(int rows, int head, int64_t full_keys) {
    bk::PdlScope pdl(true);
    const int E = g_.n_embd;
    const size_t RE = (size_t) rows * E;
    const float* blocks[kMaxMix];
    bool tapped_in = false;   // the visit's input rows were written to its drafter tap by the visit before
    for (size_t gi = 0; gi < segs_.size(); ++gi) {   // one segment on one card; the layer split's crossings between
        const Segment& sg = segs_[gi];
        if (gi > 0) cross(segs_[gi - 1].card, sg, rows);
        const Lane& k = lane_[sg.card];
        const Scratch& x = *k.x;
        auto kb = [&](Buf b) { return x.role_[(int) b]; };
        for (size_t si = sg.s0; si < sg.s1; ++si) {
            const Step& s = walk_.steps[si];
            const Visit& v = g_.visits[(size_t) s.visit];
            const float* msgs = nullptr;
            if (s.msgs) {
                const int core = g_.loop_end - g_.loop_start;
                if (sg.mix_msgs[si - sg.s0]) {   // a pass's messages, every core layer's four streams, from its bank
                    MixNorm mm;
                    mm.st.s[mm.st.n++] = kb(s.bank[0]);
                    mm.st.s[mm.st.n++] = kb(s.bank[1]);
                    mm.queries = m_.msg_queries(sg.card);
                    mm.mix_out = x.msg_;
                    mm.out_stride = (int64_t) RE;
                    mix_norm(mm, core * kStreams, rows, k.stream);
                }
                msgs = x.msg_ + (size_t) (v.layer - g_.loop_start) * kStreams * RE;
            }
            for (int i = 0; i < s.n_blocks; ++i) blocks[i] = kb(s.blocks[i]);
            if (int t = dspark_.slot_of_visit(s.visit); t >= 0 && !tapped_in) {   // DSPARK HOOK: the visit's input rows
                if (sg.card == 0) cudaMemcpyAsync(dspark_.tap(t), kb(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                else tap_across(t, kb(s.hid), rows);
            }
            // the next visit's tap, when its input is this visit's output on the first card, is written by this visit's
            // last kernel
            float* tap = nullptr;
            if (si + 1 < sg.s1 && sg.card == 0) {
                const Step& nx = walk_.steps[si + 1];
                if (int t = dspark_.slot_of_visit(nx.visit); t >= 0 && nx.hid == s.out) tap = dspark_.tap(t);
            }
            tapped_in = tap != nullptr;
            run_layer(v, kb(s.hid), blocks, s.n_blocks, msgs, rows, full_keys, kb(s.out), tap);
        }
    }
    const bool tapped = dspark_.on();   // DSPARK HOOK: the drafter reads every row's final normed state
    if (head <= 0 && !tapped) return;
    // the final normed state over the last `head` rows (every row for the drafter), then the head over the last `head`
    const int first = tapped ? 0 : rows - head, n_fin = rows - first;
    MixNorm hn;
    for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]) + (size_t) first * E;
    hn.st.s[hn.st.n++] = buf(walk_.final_hid) + (size_t) first * E;
    hn.queries = m_.output_query();
    hn.norm[0] = m_.output_norm();
    hn.q8[0] = xq_[0];
    hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
    hn.eps = g_.rms_eps;
    mix_norm(hn, 1, n_fin, stream_);
    if (tapped) {   // DSPARK HOOK: fork onto the side stream when the LM head also runs, overlapping both inside the graph
        cudaStream_t cst = stream_;
        if (head > 0) {
            Lane& k0 = lane_[0];
            join_sides(k0);
            cudaEventRecord(k0.ra_ev, stream_);
            cudaStreamWaitEvent(k0.ra_st, k0.ra_ev, 0);
            k0.ra_on = true;
            cst = k0.ra_st;
        }
        if (!view_) {
            dspark_.commit(pos_d_, rows, cst);
        } else if (view_->n > 1 && sh_->ds_batch && sh_->ds_batch->on()) {
            DsparkHook* hooks[bk::kWindowSegsMax] = {};
            for (int i = 0; i < view_->n; ++i) hooks[i] = &static_cast<Session*>(view_->ss[i])->dspark_;
            sh_->ds_batch->commit(hooks, view_->n, at_d_, pos_d_, rows, cst);
        } else {
            for (int i = 0; i < view_->n; ++i) {
                const model::BatchWindow::Seg& sg = view_->w.segs[(size_t) i];
                static_cast<Session*>(view_->ss[i])->dspark_.commit(pos_d_ + sg.row0, sg.rows, cst, sg.row0);
            }
        }
    }
    if (head <= 0) return;
    const size_t q8_row = (size_t) E / 32 * 36;   // the head's rows' q8_1 blocks follow the rows before them
    float* lg = blog_;                            // solo and batch both write into shared blog_
    bk::native_q8_planes_mmvq(m_.head(), (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row, lg, E, g_.n_vocab, head,
                         stream_, g_.logit_softcap);
}

// Admission to the CPU experts' windows (CpuExperts::enter): held from before a call's first window until the sync
// that ends them, so an abort waits for the calls in flight, and a call it interrupted discards its results.
// Admission also holds the placement (InklingModel::placement_mu) until complete().
bool Session::admit(std::string& err) {
    m_.placement_mu().lock();
    if (sh_->cpu && !sh_->cpu->enter()) {
        m_.placement_mu().unlock();
        err = "the CPU experts were stopped";
        return false;
    }
    admitted_ = true;
    return true;
}

// After the sync of the window stream that ends a call's windows (`synced`: its status): gives admission up. False:
// a sync failed or the abort came first, and the call's results are discarded.
bool Session::complete(cudaError_t synced) {
    const bool fills = drain_fills();   // an unconfirmed fill counts as an unjoined fork
    if (!admitted_) return synced == cudaSuccess && fills;
    admitted_ = false;
    struct Unlock {
        std::recursive_mutex& mu;
        ~Unlock() { mu.unlock(); }
    } unlock{m_.placement_mu()};
    if (!sh_->cpu) return synced == cudaSuccess && fills;
    if (synced == cudaSuccess && lane_[1].stream) synced = core::window_sync::host_sync(lane_[1].stream);
    const bool joined = !fork_open_ && fills;
    fork_open_ = false;
    return sh_->cpu->leave(synced, joined) && synced == cudaSuccess && joined;
}

// The end of a call that took admission: its closing sync, then the abort's verdict on its results.
model::Result Session::end_call(const char* failed) {
    const cudaError_t synced = core::window_sync::host_sync_yield(stream_);
    const bool kept = complete(synced);
    if (synced != cudaSuccess) return {model::Status::Error, core::cuda_error_message("inkling2", failed, synced)};
    if (!kept) return {model::Status::Error, "inkling2: the CPU experts were stopped"};
    return {};
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = "CUDA: " + core::cuda_error_text(e);
        return false;
    }
    return true;
}

}  // namespace basalt::models::inkling2
