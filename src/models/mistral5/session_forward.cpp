// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/sampler_compact.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 3 * w.R;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    adapted_ = adapter_ >= 0;
    if (adapted_) std::fill_n(io + 2 * w.R, rows, adapter_);
    cudaMemcpyAsync(w.io, io, (size_t) (adapted_ ? 3 : 2) * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead) {
    batch_logits_ = nullptr;
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err) || !ex->launch_peers(rows, err)) return false;
    stage(w_, tokens, rows, pos0);
    window_cold_ = rows == kSoloRows;   // exclude the wide shape until its graph is cached
    const int64_t keys = keys_of(pos0 + rows - 1);
    bool ok = true;
    try {
        const bk::PdlScope pdl(true, true);   // the window's kernels launch in the shadow of the ones before them
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true, -1, vhead);
        } else {
            const uint64_t key = single_window_graph_key(keys, ex->all_on_card(), head, rows, vhead, adapted_);
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                window_cold_ = false;
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second || nocapture_.count(key) != 0) {   // a shape's first window runs direct, as does one whose graph found no device memory
                embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                body(w_, rows, head, keys, true, -1, vhead);
            } else {
                // Keep only the active keys bucket's captured graphs so dead past buckets never pin VRAM.
                bool stale_bucket = false;
                for (const auto& kv : graphs_)
                    if (single_window_graph_keys(kv.first) != keys) { stale_bucket = true; break; }
                if (stale_bucket && cudaStreamSynchronize(stream_) == cudaSuccess) evict_graphs(keys);
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    using Priority = core::CapturedGraph::Priority;
                    ok = gr.end(stream_, err, Priority::Captured) && gr.launch(stream_, err);
                }
                if (ok) {
                    graphs_.emplace(key, std::move(gr));
                } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran: run the window direct
                    (void) cudaGetLastError();
                    err.clear();
                    (void) cudaStreamSynchronize(stream_);
                    evict_graphs();
                    nocapture_.insert(key);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    body(w_, rows, head, keys, true, -1, vhead);
                    ok = true;
                }
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    // A failed launch can leave a group's event pointing at the preceding window.
    // Do not release promotions or publish a choice log against that stale event.
    if (!ok || !check(err) || ex->failed(err)) {
        ex->abort_window(err, stream_);
        (void) cudaStreamSynchronize(side_);
        (void) cudaStreamSynchronize(stream_);
        return false;
    }
    ex->issue_copies(head > 0);
    ex->end_window(rows, stream_);
    // A window without scores can go straight to the next placement refresh.
    // Finish the worker reads and the host choice log before reusing either table.
    if (!head && ex->off_card() && core::window_sync::host_sync(stream_) != cudaSuccess) {
        err = "the unscored window failed";
        return false;
    }
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return check(err) && !ex->failed(err);
}

bool Session::touched(const Work& w, At at) const {
    if (layer_ < 0) return false;
    const int place = place_of(layer_, at);
    return w.prompt ? adapter_ >= 0 && m_.adapters()->host(place, adapter_) != nullptr : adapted_ && m_.adapters()->touches(place);
}

void Session::adapt(const Work& w, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x, int rows, float* z,
                    adapter::Num x_num) {
    if (layer_ < 0) return;
    std::vector<adapter::Step> steps;
    for (const auto& [at, y] : to) steps.push_back({place_of(layer_, at), y, ld});
    const bool streams = to.begin()->first == At::Stream;   // each row's, one after another
    if (streams) rows *= kStreams;
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.device(), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.device(), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    // The concurrent routed experts own w.exq. Use the unoccupied tail of
    // w.xq on this stream. After glu has produced all the codes, the widest
    // down projection can reuse its now dead 32 x K float input instead.
    if (rows == 32 && m.K > 0 && m.K <= 12288 && m.rows > 0 && m.rows <= 262144) {
        const size_t n = (size_t) m.K * 36;
        void* spare = nullptr;
        if (2 * n <= w.xq_bytes) spare = static_cast<uint8_t*>(w.xq) + n;
        else if (!quantize && m.paired && x == w.ffh && y != w.ffh && n <= w.xq_bytes) spare = w.ffh;
        if (spare && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, spare, n, stream_))
            return;
    }
    if (m.paired) {
        if (rows > 32) throw std::runtime_error("mistral5 decode: paired MXFP8 weight exceeds 32 rows");
        bk::native_mxfp8_paired_mmvq(m.w, w.xq, y, (int) m.K, rows, stream_);
        return;
    }
    if (rows > kRows && w.xp) {   // a batch window of more than one tile of columns: one pass over the activations, then the product reads them packed
        bk::native_mxfp8_pack_act(w.xq, w.xp, (int) m.K, rows, stream_);
        bk::native_mxfp8_mmvq_packed(m.w, w.xp, y, (int) m.K, (int) m.rows, rows, stream_);
        return;
    }
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const Work& work, const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (work.prompt_rows(rows)) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. One row updates the kept state in place. Longer
// windows record their rows for settlement. A batch runs products over every row and recurrence per segment.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, SnapshotRows cuts, bool packed, float* parallel) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const float* gate = w.proj + cc;
    int64_t gate_ld = P;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    const bool batch = !segs_.empty();
    const bool wide = window && !batch && rows > kRows;
    const int record = wide ? kSoloRows : kRows;
    float* ab = window && !batch ? rec_ab_ + (size_t) b.state * record * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (packed) {
        prompt_->gdp_planes(b.gdp.in, w.xa, rows, w.proj, b.gdp.ab.w, abw, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, w.xa, rows, w.proj, !xq);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, packed ? adapter::Num::BF16 : adapter::Num::F32);
    float* st = gs_ + (size_t) b.state * sf;
    float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) b.state * (s.conv - 1) * cc, (int64_t) b.state * kRows * cc, (int64_t) b.state * kRows * abw,
                             (int64_t) b.state * (int64_t) sf};
            const int nseg = (int) segs_.size();
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, m_.batch().gseg, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, m_.batch().gseg, nseg, off, stream_);
        } else {
            float* in = rec_in_ + (size_t) b.state * record * cc;
            float* conv = wide ? w.conv : rec_conv_ + (size_t) b.state * kRows * cc;
            // A wide window retains the raw input and recomputes prepared rows only for a partial commit.
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : gs_win_ + (size_t) b.state * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else {
        const bool split = cuts.root || cuts.earlier || cuts.nearby || cuts.interior;
        const bool in_place = !split && rows < 2048 && rows >= s.conv - 1 &&
                              s.history_floats(rows) <= (int64_t) rows * cc;
        if (in_place) {
            gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        } else {
            gdp_prepare_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        }
        // Snapshot histories need the original projection. Store all of them before the
        // routed branch can reuse it. The scan still advances at exactly the same cuts.
        const size_t hist = (size_t) (s.conv - 1) * cc;
        struct Stop { int row; float* state; };
        Stop stops[4];
        int count = 0;
        const auto capture = [&](int end, float* h, float* dst) {
            gdp_conv_commit(w.proj, P, 0, h, 1, end, s, stream_);
            stops[count++] = {end, dst};
        };
        if (cuts.interior) {
            float* base = w_.scores + gs_floats_ + (size_t) g_.gdp_layers() * hist;
            float* h = base + gs_floats_ + (size_t) b.state * hist;
            capture(cuts.interior, h, base + (size_t) b.state * sf);
        }
        if (cuts.earlier) {
            float* h = rec_in_ + (size_t) (g_.gdp_layers() + b.state) * hist;
            capture(cuts.earlier, h, rec_conv_ + (size_t) b.state * sf);
        }
        if (cuts.nearby) {
            float* h = w_.scores + gs_floats_ + (size_t) b.state * hist;
            capture(cuts.nearby, h, w_.scores + (size_t) b.state * sf);
        }
        if (cuts.root) {
            float* h = rec_in_ + (size_t) b.state * hist;
            capture(cuts.root, h, gs_win_ + (size_t) b.state * sf);
        }
        if (parallel) {
            // The convolution history is committed. Only the gate is still read from proj.
            // xln (also the packed router input on joined passes) is now free until feed.
            gate_ld = s.out_cols();
            gate = w.xln;
            const size_t pitch = gate_ld * sizeof(float);
            if (cudaMemcpy2DAsync(w.xln, pitch, w.proj + cc, P * sizeof(float), pitch, rows,
                                  cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaEventRecord(fork_ev_, stream_) != cudaSuccess ||
                cudaStreamWaitEvent(side_, fork_ev_, 0) != cudaSuccess)
                throw std::runtime_error("mistral5: preparing the prompt scan");
        }
        // An interior checkpoint needs the FP32 state at each cut. Whole chunks can use the
        // tensor-core scan. While experts reuse proj, the prepared convolution stays in conv.
        void* scratch = !split && prompt_ ? prompt_->gdp_tc_scratch() : nullptr;
        const bool tc = scratch && gdp_scan_tc_prompt(in_place ? w.proj : w.conv, in_place ? P : cc,
                                                       ab, lab, st, st, rows, s, w.go, stream_, scratch, prompt_->gdp_tc_bytes());
        if (prompt_) prompt_->note_gdp_tc(tc);
        if (!tc && in_place) {
            gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
            gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
        } else if (!tc) {
            int done = 0;
            float* src = st;
            const auto advance = [&](int end, float* dst) {
                gdp_scan_prompt(w.conv + (size_t) done * cc, cc, ab + (size_t) done * lab, lab, src, dst,
                                end - done, s, w.go + (size_t) done * s.heads * kGdpV, stream_);
                src = dst;
                done = end;
            };
            for (int i = 0; i < count; ++i) advance(stops[i].row, stops[i].state);
            if (done < rows) advance(rows, st);
            else if (cudaMemcpyAsync(st, src, sf * sizeof(float), cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                throw std::runtime_error("mistral5: advancing the prefix state");
        }
        if (parallel) prompt_products(w, b.moe, rows, parallel, side_);
    }
    const bool chunk = w.prompt_rows(rows);
    gdp_gate_norm(w.go, gate, gate_ld, b.gdp.norm, g_.rms_eps, rows, s, touched(w, At::Out) ? w.go : nullptr,
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    mx8(w, b.gdp.out, nullptr, rows, w.upd, false);
    // The next shared projection reuses the experts' scratch.
    if (parallel && (cudaEventRecord(join_ev_, side_) != cudaSuccess || cudaStreamWaitEvent(stream_, join_ev_, 0) != cudaSuccess))
        throw std::runtime_error("mistral5: joining the prompt paths");
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->caches_[(size_t) state];
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state, bool history, bool fragments) {
    const int E = g_.n_embd;
    // A short ordinary attention window still consumes Q even when its index queries are omitted.
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, kv_rows = 2LL * g_.head_dim, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    const bool mx_slice = history && keys_only && !w.prompt_rows(rows) && !s.qkv.paired &&
                          s.qkv.K % 128 == 0 && qd % 16 == 0 && s.qkv.rows == qd + kv_rows && kv_rows % 16 == 0;
    const int64_t ld = mx_slice ? kv_rows : s.qkv.rows;
    const int64_t k_off = mx_slice ? 0 : qd;
    if (mx_slice) {
        Mx8 kv = s.qkv;
        kv.w += static_cast<size_t>(qd) * static_cast<size_t>(kv.K / 128) * 132u;
        kv.rows = kv_rows;
        mx8(w, kv, x, rows, w.proj, !xq);
        adapt(w, {{At::K, w.proj}, {At::V, w.proj + g_.head_dim}}, ld, x, rows, w.ad_z);
    } else {
        mx8(w, s.qkv, x, rows, w.proj, !xq);
        adapt(w, {{At::Q, w.proj}, {At::K, w.proj + qd}, {At::V, w.proj + qd + g_.head_dim}}, ld, x, rows, w.ad_z);
    }
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        const float* key = w.proj + (size_t) r0 * ld + k_off;
        kv_store(key, key + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_, fragments);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, int64_t prompt_end) {
    // Through top_k every key attends directly. Keep the index keys for later rows but omit the unused queries.
    const bool keys_only = segs_.empty() && keys <= g_.top_k;
    // A complete narrow query fits in one score pass and one original FP32 row.
    const bool fragments = !prompt_end && segs_.empty() && rows > 0 && rows <= 4 && !keys_only &&
                           g_.idx_heads == 4 && g_.idx_dim == kIdxDim && g_.top_k == 2048 &&
                           keys >= 4096 && keys <= 131072 && w.pass >= rows &&
                           (w.xln == w.scores || w.score_cap >= (int64_t) rows * keys) &&
                           !(((uintptr_t) c.idx | (uintptr_t) idx_stride(c) | (uintptr_t) w.qf) & 15);
    sdsa_keys(w, s, c, x, rows, pos, keys_only, xq, state, false, fragments);
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const int H = g_.idx_heads;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const bool use_q8 = !w.prompt_rows(rows);
    const size_t q8_row_bytes = (size_t) g_.n_head * (size_t) (g_.head_dim / 32) * 36;
    const bool rows_f32 = !use_q8 || touched(w, At::Out);   // an adapter's step reads the attention's rows, not their codes
    const auto window_attend = [&](int r0, int n, const SdsaCache& sc, int64_t kb, const uint8_t* const* row_kv) {
        const float* q = w.proj + (size_t) r0 * ld;
        if (rows_f32)
            sdsa_attend(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr, w.att + (size_t) r0 * qd, stream_, row_kv);
        else
            sdsa_attend_q8_1(q, ld, pos + r0, w.sel, n, g_.n_head, g_.top_k, scale, sc, kb, w.attn_scr,
                             static_cast<uint8_t*>(w.xq) + (size_t) r0 * q8_row_bytes, stream_, row_kv);
    };
    float* att = w.att;
    const auto attend = [&](const SdsaCache& sc, int row0, int nrows, int64_t kb) {
        // Spend the pooled capacity only in the largest bucket, filling one complete 32-row score tile.
        const bool full = prompt_end && kb == (1 << 20) && nrows % 32 == 0;
        const int64_t cap = !full && w.xln == w.scores ? (1 << 24) : w.score_cap;
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, cap / std::max<int64_t>(kb, 1)));
        const int pass = !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        // Each prompt chunk reuses the same index keys across score slices. Gather them into the unused
        // tail of the convolution buffer. Attention itself continues to read the original KV cells.
        SdsaCache index = sc;
        uint32_t* panels = nullptr;
        // idx_prepare has consumed the projected queries. Use that space
        // for their matrix operands, once for the complete prompt chunk.
        // The final partial score slice can still read the original cache.
        if (kb >= 32768 && kb <= 1048576 && !(kb & (kb - 1)) && prompt_end >= rows && prompt_end <= kb &&
            rows >= 2048 && pass % 32 == 0 && H == 4 && g_.idx_dim == kIdxDim && qd == 4096 &&
            row0 == 0 && nrows == rows && segs_.empty() && !use_q8 && w.att == w.conv && w.iq != w.qf &&
            g_.gdp.conv_cols() > qd && (size_t) rows * (g_.gdp.conv_cols() - qd) * sizeof(float) >=
                                           idx_panel_key_bytes((int) prompt_end)) {
            panels = reinterpret_cast<uint32_t*>(w.conv + (size_t) rows * qd);
            idx_panels(sc, (int) prompt_end, w.qf, rows / 32 * 32, panels, w.iq, stream_);
        } else if (prompt_end > 262144 && prompt_end <= kb && kb <= 1048576 && rows == 4096 && pass == 32 &&
            H == 4 && row0 == 0 && nrows == rows && segs_.empty() && !use_q8 && w.att == w.conv &&
            g_.gdp.conv_cols() > qd && (size_t) rows * (g_.gdp.conv_cols() - qd) * sizeof(float) >=
                                           (size_t) prompt_end * kIdxRowBytes) {
            index.idx = reinterpret_cast<uint8_t*>(w.conv + (size_t) rows * qd);
            index.idx_cs = kIdxRowBytes;
            idx_gather(sc, (int) prompt_end, index.idx, stream_);
        }
        const bool screen = panels && (kb == (1 << 20) || (kb == (1 << 19) && w.pass >= 128)) &&
                            prompt_end <= backed_ && prompt_end - nrows >= kb / 2 && nrows % 32 == 0 &&
                            g_.top_k == 2048 && m_.slots() == 1 && !m_.experts()->peer();
        SdsaCache att_sc = sc;
        if (!use_q8 && m_.kv_host_vmm() && kb > 0) {
            const int64_t stage_kb = prompt_->kv_chunk_end() > 0 ? std::min(kb, prompt_->kv_chunk_end()) : kb;
            const int64_t pass_kb = prompt_->kv_pass_end() > 0 ? std::max(stage_kb, prompt_->kv_pass_end()) : stage_kb;
            if (uint8_t* stg = prompt_->stage_kv_begin(state, sc.kv, stage_kb, pass_kb, kv_row_bytes(sc.fmt), stream_)) {
                att_sc.kv = stg;
                att_sc.cs = (int64_t) kv_row_bytes(sc.fmt);
            }
        }
        // A prompt chunk's passes pick into w.sel side by side (it holds w.pass rows) and one attention takes the group: a
        // launch of one pass's rows (few of them deep into a long prompt) leaves most of the card idle.
        // Reuse the unused half of the pooled score arena for the per-chunk lists. The gathered
        // keys are already disjoint from the queries, attention output and both halves of this arena.
        const int nr_panel = nrows / 32 * 32;
        const int64_t pos_end = prompt_end;
        const bool kc_eligible = panels && !screen && prompt_->began() && nr_panel >= 32 && pos_end > g_.top_k &&
                                 w.scores == w.xln && cap < w.score_cap;
        const int kc_g = kc_eligible ? idx_kchunk_rows(w.pass, stream_) : 0;
        const int64_t k_chunk = kc_g >= 32 ? (((cap / kc_g) / 1024) * 1024) : 0;
        const int kc_n = k_chunk >= g_.top_k && (k_chunk % 128 == 0) ? (int) ((pos_end + k_chunk - 1) / k_chunk) : 0;
        const int kc_grps = kc_n > kIdxTopkMergeFan ? (kc_n + kIdxTopkMergeFan - 1) / kIdxTopkMergeFan : 0;
        const size_t kc_item = (size_t) g_.top_k * sizeof(uint64_t) + sizeof(int);
        const size_t kc_list = (((size_t) kc_g * kc_n * kc_item) + 255) & ~(size_t) 255;
        const size_t kc_gbytes = kc_grps ? ((((size_t) kc_g * kc_grps * kc_item) + 255) & ~(size_t) 255) : 0;
        const size_t kc_score_b = (size_t) cap * sizeof(float);
        const size_t kc_arena_b = (size_t) w.score_cap * sizeof(float);
        const bool kc_fit = kc_eligible && kc_g >= 32 && pass < kc_g && kc_n >= 2 &&
                            kc_arena_b >= kc_score_b + kc_list + kc_gbytes;
        int start_row = row0;
        if (kc_fit) {
            // Flip the loop over key chunks so one L2-resident 64 MiB score buffer serves kc_g aligned rows at a time,
            // removing unaligned fallback launches, cutting k_panels re-reads, and halving merge waves.
            const int kgroup = std::max(kc_g, (w.pass / kc_g) * kc_g);
            void* const kc_scr = reinterpret_cast<uint8_t*>(w.scores) + kc_score_b;
            for (int g0 = 0; g0 < nr_panel; g0 += kgroup) {
                const int gn = std::min(kgroup, nr_panel - g0);
                for (int r0 = g0; r0 < g0 + gn; r0 += kc_g) {
                    const int n = std::min(kc_g, g0 + gn - r0);
                    for (int kc = 0; kc < kc_n; ++kc) {
                        const int k0 = (int) ((int64_t) kc * k_chunk);
                        const int kcnt = (int) std::min<int64_t>(k_chunk, pos_end - k0);
                        idx_panel_scores_kchunk(w.iq + (size_t) r0 * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0,
                                                n, g_.top_k, panels, k0, kcnt, w.scores, k_chunk, stream_, 0);
                        idx_topk_kchunk(w.scores, k_chunk, pos + r0, n, g_.top_k, (int) k_chunk, kc, kc_n, kc_scr,
                                        stream_);
                    }
                    idx_topk_kchunk_merge(pos + r0, n, g_.top_k, (int) k_chunk, kc_n,
                                          w.sel + (size_t) (r0 - g0) * g_.top_k, kc_scr, stream_);
                }
                prompt_->stage_kv_wait(stream_);
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, att_sc,
                                 att + (size_t) g0 * qd, stream_);
            }
            start_row = nr_panel;
        }
        const int group = use_q8 ? pass : std::max(pass, w.pass / pass * pass);
        for (int g0 = start_row; g0 < row0 + nrows; g0 += group) {
            const int gn = std::min(group, row0 + nrows - g0);
            for (int r0 = g0, n = 0; r0 < g0 + gn; r0 += n) {
                n = std::min(pass, g0 + gn - r0);
                const int64_t base = prompt_end - rows + r0;
                int32_t* selected = w.sel + (size_t) (r0 - g0) * g_.top_k;
                // The selector can share one score tile across four panels. A declined group
                // must fall back to a single pass so its scores still fit.
                const int take = g0 + gn - r0 >= 128 ? 128 : n;
                if (screen && idx_panel_select(w.iq + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H, pos + r0, panels,
                                               take, (int) (base + take), w.scores, (int) kb, selected, w.top_scr, stream_)) {
                    n = take;
                } else {
                    const int64_t live = base + n;
                    if (panels && n % 32 == 0)
                        idx_panel_scores(w.iq + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H, pos + r0, n, g_.top_k,
                                         panels, (int) live, w.scores, kb, stream_);
                    else if (n == 32 && H == 4 && prompt_end && kb >= 524288 && segs_.empty())
                        idx_scores_packed(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, g_.top_k,
                                          index, kb, w.scores, w.iq, stream_);
                    else
                        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc,
                                   kb, w.scores, kb, stream_, fragments);
                    // Balance full prompt selection slices only. Captured windows keep the bucket.
                    const bool balance = (kb == 262144 && n == 64 && live <= 229376) ||
                                         (kb == 524288 && n == 32) || (kb == 1048576 && (n == 16 || n == 32));
                    const int64_t bound = balance && live > kb / 2 && segs_.empty() ? live : kb;
                    idx_topk(w.scores, kb, pos + r0, n, g_.top_k, bound, selected, w.top_scr, stream_);
                }
                if (use_q8) window_attend(r0, n, sc, kb, nullptr);
            }
            if (!use_q8) {   // a prompt chunk: a block per row, no chunk scratch
                prompt_->stage_kv_wait(stream_);
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, att_sc,
                                 w.att + (size_t) g0 * qd, stream_);
            }
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // The graph key already includes the ordered sessions, widths and key buckets. Positions remain staged
        // device data, including each step of a batched MTP chain. Only the indexer tiles; attention stays whole.
        IdxSeg index[kBatchCap];
        int count = 0;
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            index[count++] = {&seg_cache(sg, state), sg.row0, sg.rows, sg.keys};
            most = std::max(most, sg.keys);
        }
        idx_select_segs(w.qf, w.qw, pos, index, count, H, g_.top_k, w.scores, w.score_cap, w.sel, w.top_scr, stream_);
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        window_attend(0, rows, c0, most, m_.batch().row_kv + (size_t) (state == kMtpState ? g_.sdsa_layers() : state) * kBatchCap);
    }
    mx8(w, s.out, att, rows, out, rows_f32);
    adapt(w, {{At::Out, out}}, g_.n_embd, att, rows, w.ad_z);
    adapt(w, {{At::OutAfter, out}}, g_.n_embd, out, rows, w.ad_z);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::prompt_products(Work& w, const MoeWeights& mw, int rows, float* dest, cudaStream_t st) {
    prompt_->experts(mw.layer, w.ids, rows, dest, st);
    if (w.combine_early) {
        prompt_->finish_experts(mw.layer, rows, dest, st);
        latent_combine(dest, w.rw, rows, g_.n_used, g_.n_latent, mw.lat_norm, g_.rms_eps, w.latn, st);
    }
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, bool defer) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores, every expert on the card or staged
        const auto* x_hi = reinterpret_cast<const uint16_t*>(x);
        prompt_->route(x_hi, x_hi + (size_t) rows * E, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw,
                       w.lat, stream_);
        adapt(w, {{At::LatDown, w.lat}}, g_.n_latent, x, rows, w.ad_zr, adapter::Num::BF16);
        prompt_->latent(w.lat, rows, stream_);
        if (!defer) prompt_products(w, mw, rows, w.ex_rows, stream_);
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring);
        decode_own(w, mw, rows, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (!w.prompt_rows(rows) && ring && m_.experts()->off_card()) {
        m_.experts()->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                            warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
        // When moe_merge is elided on all-resident single-card main layers, keep latent_combine plain across the join.
        if (mw.layer < g_.n_moe && m_.experts()->all_on_card() && !m_.experts()->peer() && bk::pdl_state().on)
            bk::pdl_state().plain = 1;
    } else if (!w.prompt_rows(rows) && m_.experts()->off_card() && m_.experts()->peer())
        m_.experts()->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    if (!w.combine_early) {
        if (w.prompt_rows(rows)) prompt_->finish_experts(mw.layer, rows, w.ex_rows, stream_);
        latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    }
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
    adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
    adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, bool defer_send) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts();
    int32_t* ids = ring && ex.off_card() ? ex.choices(mw.layer, rows) : w.ids;
    if (bk::router_select_latent_rows(rows) &&
        k == 10 && LT == 768 && E == 3072 && g_.n_expert == 512 &&
        !(reinterpret_cast<uintptr_t>(x) & 7u) && !(reinterpret_cast<uintptr_t>(mw.lat_down.w) & 3u)) {
        if (ring && rows <= 4 && m_.slots() == 1 && m_.batch_rows() == 0 &&
            !(reinterpret_cast<uintptr_t>(x) & 15u) && !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u))
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
        else bk::router_logits_bf16(x, mw.router.w, rows, ra, w.rlog, stream_);
        bk::router_select_latent(w.rlog, mw.bias, rows, ra.weight_scale, ids, w.rw, x, mw.lat_down.w, w.lat, stream_);
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    adapt(w, {{At::LatDown, w.lat}}, LT, x, rows, w.ad_zr);
    if (!defer_send) decode_send(w, mw, rows, ring, ids);
    return ids;
}

void Session::decode_send(Work& w, const MoeWeights& mw, int rows, bool ring, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts();
    if (rows >= 1 && rows <= kSoloRows && k == 10 && LT == 768 && g_.n_expert == 512) {
        moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = m_.tier() && m_.tier()->fmt(mw.layer).sparse_down;
    L.down_sectors = m_.tier() && m_.tier()->fmt(mw.layer).down_sectors;
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

void Session::feed_window(Work& w, const Mx8& up, const Mx8& down, const float* x, int rows, float* y, bool xq) {
    const bool apart = touched(w, At::Up) || touched(w, At::Down);   // the fused call shows no hidden row
    if (!xq) bk::native_quantize_q8_1(x, w.xq, (int) up.K, rows, stream_);
    // Use the separate activation scratch while the routed branch owns w.exq.
    if (!apart && !up.paired && rows <= 16 && up.K % 128 == 0 && up.rows % 32 == 0 &&
        y != w.ffh && w.xq != w.ffh && !(reinterpret_cast<uintptr_t>(up.w) & 7u) &&
        !(reinterpret_cast<uintptr_t>(w.ffh) & 7u) && !(reinterpret_cast<uintptr_t>(w.xq) & 3u)) {
        bk::native_mxfp8_mmvq_relu2_q8_1(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_);
        if (down.paired) bk::native_mxfp8_paired_mmvq(down.w, w.ffh, y, (int) down.K, rows, stream_);
        else bk::native_mxfp8_mmvq(down.w, w.ffh, y, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, x, rows, w.ffh, false);
    adapt(w, {{At::Up, w.ffh}}, up.rows, x, rows, w.ad_z);
    relu2_q8_1(w.ffh, apart ? w.ffh : nullptr, w.xq, (int64_t) rows * up.rows, g_.clamp, stream_);
    mx8(w, down, apart ? nullptr : w.ffh, rows, y, false);
    adapt(w, {{At::Down, y}}, down.rows, w.ffh, rows, w.ad_z);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out, bool xq) {
    if (w.prompt_rows(rows)) {
        prompt_->mlp(mw.sh_up, mw.sh_down, x, rows, out, stream_);
        return;
    }
    feed_window(w, mw.sh_up, mw.sh_down, x, rows, out, xq);
}

void Session::adapted_mlp(Work& w, const Mx8& up, const Mx8& down, int rows) {
    void* planes = prompt_->hidden_planes();
    for (int t0 = 0; t0 < rows; t0 += kAdaptedRows) {
        const int n = std::min(kAdaptedRows, rows - t0);
        const float* x = w.xf + (size_t) t0 * up.K;
        float* y = w.upd + (size_t) t0 * down.rows;
        prompt_->mx8(up, x, n, w.ffh, stream_, planes);
        adapt(w, {{At::Up, w.ffh}}, up.rows, x, n, w.ad_z);
        relu2(w.ffh, w.ffh, (int64_t) n * up.rows, g_.clamp, stream_);
        prompt_->mx8(down, w.ffh, n, y, stream_, planes);
        adapt(w, {{At::Down, y}}, down.rows, w.ffh, n, w.ad_z);
    }
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state goes directly to the tap for a single window, otherwise to w.hn. The head scores the last `head` rows. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, int vhead,
                   int64_t prompt_end, SnapshotRows cuts, const std::function<void(size_t)>& progress) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    void* xq = w.prompt_rows(rows) ? nullptr : w.xq;   // a window's, a batch window's too (w.xq holds its rows)
    const bool fork = !w.prompt_rows(rows);
    struct Write {
        const float *u = nullptr, *u2 = nullptr, *write = nullptr, *retain = nullptr;
    } pend;
    const auto step = [&](StreamRead a, StreamRead b, int n) {
        const StreamRead rd[2] = {a, b};
        stream_step(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, n, eps, rows, E, stream_);
        pend = {};
    };
    const auto feed = [&](const BlockWeights& b, const Mx8& up, const Mx8& down) {
        if (!fork && (touched(w, At::Up) || touched(w, At::Down))) {
            step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
            adapted_mlp(w, up, down, rows);
        } else if (!fork && rows >= 256 && rows <= PromptPath::kMaxChunk && E == 3072 && up.K == E) {
            // A full prompt block can feed the projection directly from the residual step.
            prompt_->feed(up, down, w.streams, pend.u, pend.u2, pend.write, pend.retain, b.ffn.read,
                          b.ffn_norm, rows, w.upd, stream_);
            pend = {};
        } else if (!fork) {
            step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
            prompt_->mlp(up, down, w.xf, rows, w.upd, stream_);
        } else {
            step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
            feed_window(w, up, down, w.xf, rows, w.upd, xq != nullptr);
        }
        adapt(w, {{At::DownAfter, w.upd}}, E, w.upd, rows, w.ad_z);
    };
    const auto& blocks = m_.blocks();
    // The residual after a layer whose adapters steer it: the pending write goes in first.
    const auto steer = [&](size_t bi) {
        if (!touched(w, At::Stream) || (bi + 1 < blocks.size() && blocks[bi + 1].b.kind == Kind::Mlp)) return;
        step({}, {}, 0);
        adapt(w, {{At::Stream, w.streams}}, E, w.streams, rows, w.ad_z);
    };
    struct Layer {
        int& at;
        ~Layer() { at = -1; }   // the drafter's block runs the same functions and takes no steps
    } in_layer{layer_};
    const size_t first = only_block < 0 ? 0 : (size_t) only_block;
    const size_t end = only_block < 0 ? blocks.size() : first + 1;
    for (size_t bi = first; bi < end; ++bi) {
        if (progress) progress(bi);
        const BlockWeights& b = blocks[bi];
        if (m_.adapters()) layer_ = b.b.mixer;
        if (b.b.kind == Kind::Mlp) {
            feed(b, b.up, b.down);
            pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
            steer(bi);
            continue;
        }
        const bool packed = !m_.adapters() && !fork && b.moe.layer >= 0 && E == 3072 && rows >= 256 &&
                            rows <= PromptPath::kMaxChunk && (b.b.kind != Kind::Gdp || b.gdp.in.K == E);
        StreamRead mix{b.attn.read, b.attn_norm, w.xa, xq};
        if (!fork && !packed && b.b.kind == Kind::Gdp) {
            // Keep the prompt's BF16 rows for the adapter and the MXFP8 planes for the projection.
            mix.out = nullptr;
            mix.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
            mix.out_mx = mix.out_bf16 + (size_t) rows * E;
        }
        float* parallel = nullptr;
        if (b.moe.layer >= 0) {
            StreamRead route{b.moe.read, b.moe.norm, w.xr, nullptr};
            if (packed) {
                const StreamRead rd[2] = {route, mix};
                stream_route(w.streams, pend.u, pend.u2, pend.write, pend.retain, g_.max_forget, rd, eps, rows,
                             b.b.kind == Kind::Gdp, stream_);
                pend = {};
            } else {
                if (!fork) {
                    route.out = nullptr;
                    route.out_bf16 = reinterpret_cast<uint16_t*>(w.xr);
                    route.out_bf16_lo = route.out_bf16 + (size_t) rows * E;
                }
                step(route, mix, 2);
            }
            if (fork) {
                // With every expert on the card, run the whole routed branch beside the mixer.
                // Otherwise route early. A solo CPU hand-off can still ring on the side stream.
                const bool route_first = !m_.experts()->all_on_card();
                const bool defer_send = route_first && m_.slots() == 1 && m_.experts()->off_card() && !m_.experts()->peer();
                const int32_t* ids = route_first ? moe_route(w, b.moe, w.xr, rows, true, defer_send) : nullptr;
                cudaEventRecord(fork_ev_, stream_);
                cudaStreamWaitEvent(side_, fork_ev_, 0);
                {
                    struct SwapStreams {
                        cudaStream_t &a, &b;
                        ~SwapStreams() { std::swap(a, b); }
                    } restore{stream_, side_};
                    std::swap(stream_, side_);
                    const bk::PdlScope pdl(true, true);
                    if (route_first) {
                        if (defer_send) decode_send(w, b.moe, rows, true, ids);
                        decode_own(w, b.moe, rows, ids);
                    } else {
                        moe_start(w, b.moe, w.xr, rows, true);
                    }
                    // Finish the routed branch on its own stream before joining the shared expert.
                    const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
                    const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
                    moe_finish(w, b.moe, rows, true, w.routed, warm);
                }
                cudaEventRecord(join_ev_, side_);
                if (defer_send) bk::pdl_state().plain = 1;
            } else {
                if (!window && packed && b.b.kind == Kind::Gdp &&
                    b.gdp.in.rows == g_.gdp.conv_cols() + g_.gdp.out_cols())
                    parallel = prompt_->scan_destination(rows);
                moe_start(w, b.moe, w.xr, rows, true, parallel != nullptr);
            }
        } else {
            step(mix, {}, 1);
        }
        if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr, cuts, !fork, parallel);
        else sdsa(w, b.sdsa, caches_[(size_t) b.state], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state, prompt_end);
        pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
        if (b.moe.layer < 0) {
            steer(bi);
            continue;
        }
        feed(b, b.moe.sh_up, b.moe.sh_down);
        if (fork) {
            cudaStreamWaitEvent(stream_, join_ev_, 0);
            // The next residual kernel must follow the join as an ordinary launch.
            bk::pdl_state().plain = 1;
        }
        const BlockWeights* nb = bi + 1 < blocks.size() ? &blocks[bi + 1] : nullptr;
        const Mx8* warm = !nb ? nullptr : nb->b.kind == Kind::Gdp ? &nb->gdp.in : nb->b.kind == Kind::Mlp ? &nb->up : &nb->sdsa.qkv;
        if (!fork) moe_finish(w, b.moe, rows, true, w.routed, warm);
        pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
        steer(bi);
    }
    if (only_block >= 0) {
        if (pend.write) step({}, {}, 0);   // commit the pending residual before another chunk reuses the scratch
        return;
    }
    float* hn = window && segs_.empty() ? tap_ : w.hn;
    step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
    if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
        for (const Seg& sg : segs_)
            cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
        return;
    }
    if (head == 0) return;
    const float* x = hn + (size_t) (rows - head) * E;
    if (!vhead) {
        mx8(w, m_.head(), x, head, logits_);
        return;
    }
    bk::native_quantize_q8_1(x, w.xq, E, head, stream_);
    bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, logits_, E, (int) m_.head().rows, head, m_.vhead_scratch(), stream_,
                 nullptr, 0, vhead > 1 ? kVheadDepth : 0.0f);
}

bool Session::ensure_exact_logits(std::string& err) {
    if (m_.tp2()) return ensure_full_logits_tp2(err);
    if (head_exact_ || head_rows_ <= 0) return true;
    if (win_rows_ < head_rows_) {
        err = "the window's states are gone";
        return false;
    }
    mx8(w_, m_.head(), tap_ + (size_t) (win_rows_ - head_rows_) * g_.n_embd, head_rows_, logits_);
    head_exact_ = check(err) && cudaStreamSynchronize(stream_) == cudaSuccess;
    if (!head_exact_ && err.empty()) err = "the head failed";
    return head_exact_;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, cudaStream_t st, std::string& err,
                             bool* compact) {
    if (batch_logits_stale()) {
        err = "batch logits were overwritten by a later batch round";
        return nullptr;
    }
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) w_.R * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    // After the output head, the solo window's attention input is dead.
    // The next forward overwrites it. Keep the logits intact for fallback,
    // logprobs and masked redraws. Only decode_window owns the retry.
    const auto* logits = active_logits();
    if (compact) {
        *compact = m_.slots() == 1 && m_.batch_rows() == 0 && !history_len_ &&
                   bk::try_sample_compact(logits, rows, g_.n_vocab, sp, pick_, w_.xa,
                                          (size_t) w_.R * g_.n_embd * sizeof(float), st);
    }
    if (!compact || !*compact)
        bk::sample_tokens(logits, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
