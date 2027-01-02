// src/models/inkling2/prompt_layer.cpp - the prompt path's layer visit: attention, the experts of each quantization and the peer exchange.
#include "models/inkling2/prompt_internal.hpp"

namespace basalt::models::inkling2 {

// False when the experts' staging failed (nothing of the visit's experts is queued then).
bool Prompt::layer(const Step& s, int rows, int64_t pos0) {
    fail_why_.clear();   // one layer's failure reason: the chunk below reads it after this returns
    const Visit& v = g_.visits[(size_t) s.visit];
    const int l = v.layer;
    const LayerWeights& w = m_.layer(l);
    const bool full = !g_.swa[(size_t) l];
    const int E = g_.n_embd;
    const size_t RE = (size_t) rows * E;
    const VisitCache& c = (*vc_)[(size_t) v.slot];
    const float* hid = buf(s.hid);
    float* out = buf(s.out);
    const float* blocks[kMaxMix];
    for (int i = 0; i < s.n_blocks; ++i) blocks[i] = buf(s.blocks[i]);
    // the attention's inputs
    const float* in[3] = {hid, hid, hid};
    if (w.attn_query) {
        MixStates st;
        for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
        st.s[st.n++] = hid;
        attnres_mix(st, w.attn_query, full ? 3 : 1, rows, 1e-6f, b().mix, (int64_t) RE, strm());
        for (int j = 0; j < 3; ++j) in[j] = b().mix + (full ? j : 0) * RE;
    }
    if (s.msgs) {
        messages(s, w, rows);
        // controller j writes mix slot j; a sliding-window layer's one input feeds all three, so slot 0 goes last
        for (const int j : {1, 2, 0}) controller(w, j, in[j], b().msg + (size_t) j * RE, rows, b().mix + (size_t) j * RE);
        for (int j = 0; j < 3; ++j) in[j] = b().mix + (size_t) j * RE;
    }
    const bool one = !full && in[0] == in[1] && in[1] == in[2];
    // the projections: fused RMSNorm + Q8 planes quantization into b().xqd, then 2-CTA TMA prefill::q8 GEMM
    const int8_t* proj_c = reinterpret_cast<const int8_t*>(w.proj);
    if (one) {
        rms_norm_q8_planes_prompt(in[0], w.attn_norm, rows, g_.rms_eps, b().xqd, strm());
        const q8::Segment segs[3] = {
            {proj_c, kProjQ, w.proj_q_sc_t, b().yq, kProj},
            {proj_c + (size_t) kRowK * (size_t) E, kProjKV, w.proj_k_sc_t, b().yq + kProjQ, kProj},
            {proj_c + (size_t) kRowV * (size_t) E, kProjKV, w.proj_v_sc_t, b().yq + kProjQ + kProjKV, kProj},
        };
        q8::gemm_segmented(segs, 3, E, b().xqd, rows, q8::Epilogue::Store, strm());
    } else {
        const float* wn[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        rms_norm_q8_planes_prompt(in[0], wn[0], rows, g_.rms_eps, b().xqd, strm());
        q8::gemm(proj_c, w.proj_q_sc_t, kProjQ, E, b().xqd, rows, b().yq, kProjQ, q8::Epilogue::Store, strm());
        rms_norm_q8_planes_prompt(in[1], wn[1], rows, g_.rms_eps, b().xqd, strm());
        q8::gemm(proj_c + (size_t) kRowK * (size_t) E, w.proj_k_sc_t, kProjKV, E, b().xqd, rows, b().yk, kProjKV,
                 q8::Epilogue::Store, strm());
        rms_norm_q8_planes_prompt(in[2], wn[2], rows, g_.rms_eps, b().xqd, strm());
        q8::gemm(proj_c + (size_t) kRowV * (size_t) E, w.proj_v_sc_t, kProjKV, E, b().xqd, rows, b().yv, kProjKV,
                 q8::Epilogue::Store, strm());
    }
    // convolutions, clips and the keys: a sliding-window visit stages the chunk's own, a full visit writes its cells
    const bool fp8 = m_.cache_fp8() || (m_.cache_nvfp4() && c.ring);
    const bool int8 = m_.cache_int8();
    const bool nvfp4 = m_.cache_nvfp4() && !c.ring;
    AttnPrep ap;
    ap.yq = b().yq;
    ap.yk = one ? b().yq + kProjQ : b().yk;
    ap.yv = one ? b().yq + kProjQ + kProjKV : b().yv;
    if (one) ap.ldq = ap.ldk = ap.ldv = kProj;
    ap.pos = b().pos;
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
    ap.k_cache = c.ring ? b().k_stage : c.k;
    ap.v_cache = c.ring ? b().v_stage : c.v;
    ap.cap = c.ring ? chunk_ : c.cap;
    ap.fp8 = fp8;
    ap.int8 = int8;
    ap.nvfp4 = nvfp4;
    ap.q = b().q;
    ap.r = b().r;
    ap.sink = b().sink;
    attn_prepare(ap, rows, strm());
    AttnPromptArgs aa;
    aa.q = b().q;
    aa.r = b().r;
    aa.sink = b().sink;
    aa.rel_table = w.rel_table;
    aa.pos0 = pos0;
    aa.k_cache = c.k;
    aa.v_cache = c.v;
    aa.cap = c.cap;
    aa.k_chunk = ap.k_cache;
    aa.v_chunk = ap.v_cache;
    aa.chunk_cap = ap.cap;
    aa.fp8 = fp8;
    aa.int8 = int8;
    aa.nvfp4 = nvfp4;
    aa.window = c.ring ? g_.window : 0;
    aa.scale = 1.0f / std::sqrt((float) kHeadDim);
    attention_prompt(aa, rows, b().attn, strm());
    if (c.ring) stage_to_ring(b().k_stage, b().v_stage, chunk_, c.k, c.v, c.cap, pos0, rows,
                              (int) std::min<int64_t>(c.cap, chunk_), kv_cache_row_bytes(fp8, int8, nvfp4), strm());
    attn_gate_q8_planes_prompt(b().attn, b().yq, one ? kProj : kProjQ, rows, b().xqd, strm());
    q8::gemm(reinterpret_cast<const int8_t*>(w.out), w.out_sc_t, E, kOut, b().xqd, rows, b().o, E,
             q8::Epilogue::Store, strm());
    // the attention's convolution and the residual: a block's first layer starts a new sum
    const bool boundary = g_.boundary(l);
    post_conv(b().o, b().pos, w.attn_post_conv, c.a_ring, boundary ? nullptr : hid, rows, b().resid, strm());
    // the MLP's input
    MixStates st;
    for (int i = 0; i < s.n_blocks; ++i) st.s[st.n++] = blocks[i];
    if (boundary) st.s[st.n++] = hid;
    st.s[st.n++] = b().resid;
    attnres_mix(st, w.ffn_query, 1, rows, 1e-6f, b().mix, (int64_t) RE, strm());
    if (s.msgs) controller(w, 3, b().mix, b().msg + 3 * RE, rows, b().mix);
    bk::rms_norm_rows(b().mix, w.ffn_norm, rows, E, g_.rms_eps, b().nrm, strm());
    if (!experts(w, l, rows)) return false;
    post_conv(b().moe, b().pos, w.ffn_post_conv, c.m_ring, b().resid, rows, out, strm());
    return true;
}

// The routed experts of the chunk's normed MLP inputs (nrm) into moe: the router's scores as one product, the pairs
// sorted by expert, the gate/up and down products per expert in two MMQ launches over the experts in place.
bool Prompt::experts(const LayerWeights& w, int l, int rows) {
    const int E = g_.n_embd, k = g_.n_used, pairs = rows * k;
    bk::f32_rows_dot(b().nrm, w.router, b().rlog, rows, g_.n_expert, E, strm());
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert;
    ra.n_embd = E;
    ra.k = k;
    ra.weight_scale = g_.expert_scale;
    ra.gate = bk::RouterGate::Sigmoid;
    bk::router_select(b().rlog, w.router_bias, rows, ra, b().ids, b().rw, strm());
    const bool arena = m_.layer_arena(l);
    const bool peer = m_.peer_runs(l);
    const int n_held = m_.peer_n(l);
    int take = 0;
    std::vector<int32_t> main_table;
    PeerTable peer_table;
    if (arena) {
        if (!arena_take(w, l, pairs, take, main_table, peer_table)) return false;
    } else if (peer) {
        take = n_held;
        peer_table.n_blobs = n_held;   // peer_map numbers the held run: the count is the map's own
    }
    const bool peer_needs_arena = !peer_sm120_ && (w.gu_type == kTypeMxfp8 || w.d_type == kTypeMxfp8);
    if (take > 0) {   // the whole-model rule -- the lane exists when some layer keeps a non-zero take -- asked of this layer's own take
        if (run_from_arena_ || peer_needs_arena || !open_peer_lane()) {
            // the lane could not open (or the peer lacks MXFP8 prefill kernels): arena-filled layers run on the main card
            if (!arena) {   // fail the read cleanly, never compute garbage -- the request fails, the load never fails
                fail_why_ = peer_needs_arena
                                ? "the second card does not support MXFP8 prefill and this layer has no peer prefill arena"
                                : (lane_open_why_.empty() ? "the second card's lane could not be opened" : lane_open_why_);
                return false;
            }
            take = 0;   // the lane could not open: the peer prefill arena holds the whole run, so the full window runs
            const std::vector<int32_t>& slots = m_.spill().slot[(size_t) l];
            std::vector<uint8_t> peer_held_v((size_t) g_.n_expert, 0);
            for (int e = 0; e < g_.n_expert; ++e) peer_held_v[(size_t) e] = m_.peer_held(l, e) ? 1 : 0;
            main_table = main_slots(slots, peer_run_order(peer_held_v), 0);   // every slot kept: the mask covers the whole window
            peer_table = PeerTable{};   // nothing runs on the second card
        }
    }
    if (take == n_held) peer_table.table.clear();   // the load-time map serves the full run, the count it numbers survives
    // The main card's remap table: the whole window for no take, the second card's map for the whole run, the take-aware table for an interior take.
    const int32_t* remap_dev = take == 0 ? w.slot_full : (take == n_held ? w.slot_map : arena_main_dev_);
    if (take > 0 && take != n_held)   // an interior take: the take-aware table is uploaded once, before the plan and the remap
        if (cudaMemcpyAsync(arena_main_dev_, main_table.data(), (size_t) g_.n_expert * 4, cudaMemcpyHostToDevice, strm()) != cudaSuccess) {
            fail_why_ = "the take-aware main table could not be uploaded: " + std::string(cudaGetErrorString(cudaGetLastError()));
            return false;
        }
    const int on_peer = take > 0 ? peer_send(w, l, rows, remap_dev, peer_table) : 0;   // the second card's rows run beside the main card's
    if (w.slot_map) {   // a layer with experts in RAM (spill.hpp): its pairs by slot (the second card's left out), its RAM experts copied into the staging
        remap_ids(b().ids, pairs, remap_dev, strm());
        if (!ahead_) {   // else the copy stream stages it (stage_ahead) and the first product waits (staged_ready)
            const uint8_t* want = nullptr;
            if (rows <= kRoutedRows) {
                if (arena) {
                    // the take-aware mask over the pairs' real ids (the router's raw choice, not the remapped one)
                    std::vector<int32_t> raw(arena_ids_, arena_ids_ + pairs);
                    const std::vector<uint8_t> mask = want_slots(raw, main_table, g_.n_expert);
                    routed_.assign(mask.begin(), mask.end());
                    want = routed_.data();
                } else if (!(want = routed(pairs))) return false;
            }
            if (!m_.stage(l, want, strm(), stage_verdict(arena, peer), !beside_) ||
                !ok(cudaMemsetAsync(w.experts + (uint64_t) g_.n_expert * w.expert_stride, 0, kSlotGuard, strm())))
                return false;   // the guard after the last slot: spill.hpp
        }
    }
    if (!local_experts(w, g_.n_expert, rows)) return false;
    if (on_peer > 0) peer_join(on_peer);
    return true;
}

// The rows with a choice on the second card, their normed rows, choices and weights to it (the main card's kernel writes them
// to page-locked memory), which runs its experts' pairs over the same kernels into its own partial sums (the choices it has
// no expert for are left out) and sends them back (peer_join). The rows are counted first: the plan is one small launch and
// the host waits for it. Returns the rows sent.
int Prompt::peer_send(const LayerWeights& w, int l, int rows, const int32_t* plan_table, const PeerTable& peer_table) {
    const int k = g_.n_used;
    const Lane& m = lane_[0];
    peer_rows_plan(b().ids, rows, k, plan_table, row_ix_, px_cnt_, strm());
    cudaStreamSynchronize(strm());
    const int n = *static_cast<volatile int32_t*>(px_cnt_);
    if (n == 0) return 0;
    peer_rows_gather(b().nrm, b().ids, b().rw, k, row_ix_, n, px_nrm_, px_ids_, px_rw_, strm());
    cudaEventRecord(m.hand, strm());
    const size_t pairs = (size_t) n * k;
    cur_ = 1;
    cudaSetDevice(lane().device);
    cudaStreamWaitEvent(strm(), m.hand, 0);
    cudaMemcpyAsync(b().nrm, px_nrm_, (size_t) n * g_.n_embd * 4, cudaMemcpyHostToDevice, strm());
    cudaMemcpyAsync(b().ids, px_ids_, pairs * 4, cudaMemcpyHostToDevice, strm());
    cudaMemcpyAsync(b().rw, px_rw_, pairs * 4, cudaMemcpyHostToDevice, strm());
    LayerWeights pw = w;   // the layer's experts on this card: its own run of blobs, no staging
    pw.experts = m_.peer_base(l);
    pw.expert_stride = m_.peer_stride(l);
    pw.slot_map = nullptr;
    pw.n_spill = 0;
    const int32_t* remap;
    if (!peer_table.table.empty()) {   // an interior take: the take-aware peer table
        cudaMemcpyAsync(arena_peer_dev_, peer_table.table.data(), (size_t) g_.n_expert * 4, cudaMemcpyHostToDevice, strm());
        remap = arena_peer_dev_;
    } else {
        remap = m_.peer_map(l);
    }
    remap_ids(b().ids, pairs, remap, strm());
    local_experts(pw, peer_table.n_blobs, n);   // the peer is told the count its table numbered its blobs with: every id it sees is in range; slot_map null: always true
    cudaMemcpyAsync(px_out_, b().moe, (size_t) n * g_.n_embd * 4, cudaMemcpyDeviceToHost, strm());
    cudaEventRecord(lane().hand, strm());
    cur_ = 0;
    cudaSetDevice(lane().device);
    return n;
}

void Prompt::peer_join(int n) {
    cudaStreamWaitEvent(strm(), lane_[1].hand, 0);
    cudaMemcpyAsync(b().gu, px_out_, (size_t) n * g_.n_embd * 4, cudaMemcpyHostToDevice, strm());   // gu is spent
    peer_rows_add(b().gu, row_ix_, n, b().moe, strm());
}

// The pairs of b().ids (expert slots 0..n-1, or -1 for a pair another card computes) over the experts of `w`, combined into moe.
// False when the next spilled visit's staging failed (staging_read).
bool Prompt::local_experts(const LayerWeights& w, int n, int rows) {
    const int E = g_.n_embd, F = g_.n_ff_exp, k = g_.n_used, pairs = rows * k;
    bk::moe_sort(b().ids, rows, k, n, b().sort_scr, b().bounds, b().tok, b().dst, b().exp, strm());
    if (lane().cc_major >= 12 && w.gu_type == kTypeNvfp4 && w.d_type == kTypeNvfp4 && fp4_shape()) {
        return experts_fp4(w, n, rows);
    }
    if (lane().cc_major >= 12 && w.gu_type == kTypeMxfp8 && w.d_type == kTypeMxfp8 && mxfp8_shape()) {
        return experts_mxfp8(w, n, rows);
    }
    mmq::quantize(b().nrm, b().tok, b().xq, w.gu_type, E, E, pairs, strm());
    mmq::Product p;
    p.w = w.experts;
    p.type = w.gu_type;
    p.w_rows = 2 * F;
    p.w_cols = E;
    p.expert_bytes = w.expert_stride;
    p.n = n;
    p.xq = b().xq;
    p.bounds = b().bounds;
    p.ids = b().ident;
    p.total_rows = pairs;
    p.max_rows = rows;
    p.opt_rows = (pairs + n - 1) / n;
    p.dst = b().gu;
    p.ld_dst = 2 * F;
    if (!staged_ready(w)) return false;
    lane().mmq.run(p, strm());
    // an NVFP4 expert's {s_gate, s_up, s_down, 0} tail is read in its blob
    const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
    mmq::SwigluForm form;
    form.gate_softcap = g_.gate_softcap;
    form.up_softcap = g_.up_softcap;
    form.row_expert = b().exp;
    form.tail_stride = w.expert_stride;
    form.scale_gu = w.gu_type == kTypeNvfp4;
    form.scale_down = w.d_type == kTypeNvfp4;
    const bool nvfp4 = form.scale_gu || form.scale_down;
    mmq::swiglu(b().gu, b().h, pairs, F, false, strm(), nvfp4 ? (const float*) (w.experts + L.bytes - 16) : nullptr, nullptr, 0,
                form);
    mmq::quantize(b().h, nullptr, b().xq, w.d_type, F, F, pairs, strm());
    mmq::Product d = p;
    d.w = w.experts + L.down_off;
    d.type = w.d_type;
    d.w_rows = E;
    d.w_cols = F;
    d.ids = b().dst;
    d.dst = b().gu;
    d.ld_dst = E;
    lane().mmq.run(d, strm());
    if (w.slot_map && !staging_read()) return false;
    moe_combine(b().gu, b().rw, rows, k, b().moe, strm(), b().ids);
    return true;
}

// Step si's RAM experts into the staging on the copy stream, after the products queued so far on the compute stream:
// the copy stream waits for them, `staged` follows the copies and the guard after the layer's last slot (spill.hpp).
// False when any of it could not be queued; `staged` then publishes nothing and the chunk fails.
bool Prompt::stage_ahead(int si) {
    Lane& k = lane();
    const int l = g_.visits[(size_t) walk_.steps[(size_t) si].visit].layer;
    const LayerWeights& w = m_.layer(l);
    return ok(cudaEventRecord(k.freed, k.stream)) && ok(cudaStreamWaitEvent(k.copy, k.freed, 0)) && m_.stage(l, nullptr, k.copy, stage_verdict(m_.layer_arena(l), m_.peer_runs(l)), !beside_) &&
           ok(cudaMemsetAsync(w.experts + (uint64_t) g_.n_expert * w.expert_stride, 0, kSlotGuard, k.copy)) &&
           ok(cudaEventRecord(k.staged, k.copy));
}

// A spilled visit's products are queued over the staging: the chunk's next spilled visit's copies may start, or after the
// chunk's last one, the next chunk's first when that chunk stages ahead too.
bool Prompt::staging_read() {
    if (!ahead_) return true;
    if (const int next = next_spill_[(size_t) step_]; next >= 0) return stage_ahead(next);
    if (!next_long_) return true;
    prestaged_ = true;
    return stage_ahead(first_spill_);
}

std::string Prompt::staging_failed() {
    const cudaError_t e = fail_ != cudaSuccess ? fail_ : cudaGetLastError();
    return std::string("staging a layer's RAM experts failed") + (e != cudaSuccess ? std::string(": ") + cudaGetErrorString(e) : "");
}

// The slots a short chunk's pairs route to, for the staging: the host waits for the router, as a short chunk reads only a
// part of a layer's RAM experts. The pairs' ids are slot values by now (remap_ids ran on them), which is what the
// staging's want mask is indexed by, so they mark the mask as they are; a pair the remap left out (-1) marks nothing.
// Null when the readback failed.
const uint8_t* Prompt::routed(int pairs) {
    if (cudaMemcpyAsync(routed_ids_, b().ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, strm()) != cudaSuccess ||
        cudaStreamSynchronize(strm()) != cudaSuccess)
        return nullptr;
    routed_.assign((size_t) g_.n_expert, 0);
    for (int i = 0; i < pairs; ++i)
        if (routed_ids_[i] >= 0 && routed_ids_[i] < g_.n_expert) routed_[(size_t) routed_ids_[i]] = 1;
    return routed_.data();
}

bool Prompt::experts_mxfp8(const LayerWeights& w, int n, int rows) {
    const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
    const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
    mxfp8::plan_blocks(b().bounds, n, b().blk_off, strm());
    mxfp8::quantize_tokens(b().nrm, rows, E, E, b().xq, strm());
    mxfp8::Product gu{};
    gu.base = w.experts;
    gu.stride = w.expert_stride;
    gu.w_off = 0;
    gu.w_rows = 2 * F;
    gu.w_cols = E;
    gu.n = n;
    gu.act = b().xq;
    gu.act_rows = rows;
    gu.bounds = b().bounds;
    gu.blk_off = b().blk_off;
    gu.blocks = mxfp8::max_blocks(pairs, n);
    gu.ids = b().tok;
    auto* h16 = reinterpret_cast<uint16_t*>(b().h);
    gu.dst_f16 = h16;
    gu.ld_dst = F;
    gu.swiglu = true;
    gu.gate_softcap = g_.gate_softcap;
    gu.up_softcap = g_.up_softcap;
    if (!staged_ready(w)) return false;
    mxfp8::run(gu, strm());
    mxfp8::quantize_f16(h16, pairs, F, F, b().xq, strm());
    mxfp8::Product d = gu;
    d.swiglu = false;
    d.ids = nullptr;
    d.w_off = L.down_off;
    d.w_rows = E;
    d.w_cols = F;
    d.act = b().xq;
    d.act_rows = pairs;
    auto* gu16 = reinterpret_cast<uint16_t*>(b().gu);
    d.dst = nullptr;
    d.dst_f16 = gu16;
    d.dst_ids = b().dst;
    d.ld_dst = E;
    mxfp8::run(d, strm());
    if (w.slot_map && !staging_read()) return false;
    moe_combine_f16(gu16, b().rw, rows, g_.n_used, b().moe, strm(), b().ids);
    return true;
}

bool Prompt::experts_fp4(const LayerWeights& w, int n, int rows) {
    const int E = g_.n_embd, F = g_.n_ff_exp, pairs = rows * g_.n_used;
    const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, F);
    fp4::plan_blocks(b().bounds, n, b().tile_off, b().blk_off, strm());
    fp4::quantize_tokens(b().nrm, rows, E, E, b().a4x, b().gsx, strm(), true);
    fp4::Product gu;
    gu.base = w.experts;
    gu.stride = w.expert_stride;
    gu.blk_off = b().blk_off;
    gu.blocks = fp4::max_blocks(pairs, n);
    gu.n = n;
    gu.w_rows = 2 * F;
    gu.w_cols = E;
    gu.a4 = b().a4x;
    gu.gs = b().gsx;
    gu.bounds = b().bounds;
    gu.ids = b().tok;
    gu.tokens = rows;
    gu.swiglu = true;
    gu.tail_off = L.bytes - 16;
    gu.gate_softcap = g_.gate_softcap;
    gu.up_softcap = g_.up_softcap;
    auto* h16 = reinterpret_cast<uint16_t*>(b().h);
    gu.dst_f16 = h16;
    gu.ld_dst = F;
    gu.two = true;
    if (!staged_ready(w)) return false;
    fp4::run(gu, strm());
    fp4::quantize_f16(h16, b().bounds, b().tile_off, n, b().a4h, b().gsh, F, F, pairs, strm());
    fp4::Product d = gu;
    d.swiglu = false;
    d.ids = nullptr;
    d.w_off = L.down_off;
    d.w_rows = E;
    d.w_cols = F;
    d.a4 = b().a4h;
    d.gs = b().gsh;
    d.tile_off = b().tile_off;
    auto* gu16 = reinterpret_cast<uint16_t*>(b().gu);
    d.dst = nullptr;
    d.dst_f16 = gu16;
    d.dst_ids = b().dst;
    d.two = true;
    d.ld_dst = E;
    fp4::run(d, strm());
    if (w.slot_map && !staging_read()) return false;
    moe_combine_f16(gu16, b().rw, rows, g_.n_used, b().moe, strm(), b().ids);
    return true;
}

}  // namespace basalt::models::inkling2
