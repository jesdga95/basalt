// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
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
#include "models/mistral5/split_run.hpp"
#include "models/mistral5/split_prototype.hpp"

#include <cmath>
#include <algorithm>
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

// A split window: each card's blocks on that card's stream and state, the residual streams handed on through mapped
// pinned memory between adjacent cards and back to card 0, which runs the final norm, tap and head. With --diag-gpu-same
// every range runs in turn on card 0's stream and Work without the flags. Direct launches only: no graph capture.
bool Session::split_forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err,
                            int vhead) {
    return split_forward_impl(tokens, rows, pos0, head, embeds, err, false, vhead);
}

// Shared split decode window: one setup, staging, card-window loop and teardown for both
// the direct path and the per-card graph-capture prototype (`captured`). With `captured`,
// each card's embed + block range runs through capture_or_get_prototype_graph on that
// card's stream (a separate card-0 finish-head graph in the same SplitGraphSet); every
// cross-card hop -- destination waits, ready/consumed records and any P2P copy-out -- runs
// outside capture, between the per-card captures, so no graph ever spans cards. Direct
// runs the identical body lambda with plain launches. --diag-gpu-same (every range in
// turn on card 0) and embeds != nullptr keep the serial path: a captured graph would bake
// the embeds device pointer, which the key does not cover.
bool Session::split_forward_impl(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds,
                                 std::string& err, bool captured, int vhead) {
    SplitShared* sp = m_.split_shared();
    adapted_ = adapter_ >= 0;   // the rows staged below carry this session's adapter index
    if (!sp) {
        err = "mistral5: the split's shared state is missing";
        return false;
    }
    captured = captured && !m_.split_same() && !embeds;
    const int n = m_.cards();
    const int E = g_.n_embd;
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    if (!m_.vproxy() || !m_.vhead_scratch() || !bk::mx_vhead_supported(E, (int) g_.n_vocab, head)) vhead = 0;   // no proxy on card 0: the exact head
    const bool same = m_.split_same();
    bool all_on_card = true, off_card = false;
    if (captured)
        for (int c = 0; c < n; ++c)
            if (TierExperts* ex = m_.experts(c)) {
                all_on_card = all_on_card && ex->all_on_card();
                off_card = off_card || ex->off_card();
            }
    const auto stream_c = [&](int c) -> cudaStream_t {
        return same ? sp->card(0).stream : sp->card(c).stream;
    };
    const auto close_begun = [&](int begun) {   // the windows begun on cards [0, begun) close again
        for (int c = begun - 1; c >= 0; --c) {
            const core::OnDevice on(m_.card_device(c));
            if (TierExperts* ex = m_.experts(c)) {
                ex->abort_window(stream_c(c));
                (void) cudaGetLastError();   // best-effort close: keep its error out of the caller's own check
            }
        }
    };
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (ex && !ex->begin_window(stream_c(c), err)) {
            close_begun(c);
            return false;
        }
    }
    if (same) {
        if (!sp->stage(0, tokens, rows, pos0, err, adapter_)) {
            close_begun(n);
            return false;
        }
    } else {
        for (int c = 0; c < n; ++c)
            if (!sp->stage(c, tokens, rows, pos0, err, adapter_)) {
                close_begun(n);   // every card's window began before any staging ran
                return false;
            }
    }
    if (captured) ensure_prototype_caches(split_decode_graphs_, n);
    const auto run_body = [&](int c, Work& w, const cudaStream_t st, bool finish_head, int head_arg) {
        const bk::PdlScope pdl(true, true);
        if (c == 0 && !finish_head) {
            if (embeds) replicate_streams(embeds, rows, E, w.streams, st);
            else embed_streams(m_.embedding(), w.io, rows, E, w.streams, st);
        }
        body_range(w, rows, head_arg, keys, true, finish_head ? m_.block_end(0) : m_.block_begin(c),
                   finish_head ? m_.block_end(0) : m_.block_end(c), c, finish_head, finish_head ? vhead : 0);
    };
    const auto run_card = [&](int c, Work& w, const cudaStream_t st, bool finish_head, int head_arg) -> bool {
        if (!captured) {
            run_body(c, w, st, finish_head, head_arg);
            return true;
        }
        const SplitGraphKey key = split_decode_graph_key(c, keys, all_on_card, off_card, head, rows, c == 0 ? vhead : 0,
                                                         adapted_, sp->window_hop_transport(c));
        return capture_or_get_prototype_graph(*split_decode_graphs_[(size_t) c], key, st,
                                             [&] { run_body(c, w, st, finish_head, head_arg); }, finish_head, c,
                                             {keys}, err);
    };
    bool ok = true;
    try {
        if (same) {
            SplitShared::Card& cd0 = sp->card(0);
            Work& w = cd0.work;
            const cudaStream_t st0 = cd0.stream;
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                run_body(c, w, st0, false, 0);
            }
            {
                const core::OnDevice on(m_.card_device(0));
                run_body(0, w, st0, true, head);
            }
        } else {
            for (int c = 0; c < n; ++c) {
                const core::OnDevice on(m_.card_device(c));
                SplitShared::Card& cd = sp->card(c);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (c > 0 && !sp->recv_window_hop(c - 1, w.streams, rows, st, err))
                    throw std::runtime_error(err);
                if (!run_card(c, w, st, false, 0)) throw std::runtime_error(err);
                if (!sp->send_window_hop(c, w.streams, rows, st, err))
                    throw std::runtime_error(err);
            }
            {
                const core::OnDevice on(m_.card_device(0));
                SplitShared::Card& cd = sp->card(0);
                Work& w = cd.work;
                const cudaStream_t st = cd.stream;
                if (!sp->recv_window_hop(n - 1, w.streams, rows, st, err))
                    throw std::runtime_error(err);
                if (!run_card(0, w, st, true, head)) throw std::runtime_error(err);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    for (int c = 0; c < n; ++c) {
        const core::OnDevice on(m_.card_device(c));
        TierExperts* ex = m_.experts(c);
        if (!ex) continue;
        ex->issue_copies();
        ex->end_window(rows, stream_c(c));
    }
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    head_exact_ = head == 0 || !vhead;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    if (!ok) return false;
    if (!check(err)) return false;
    for (int c = 0; c < n; ++c)
        if (TierExperts* ex = m_.experts(c))
            if (ex->failed(err)) return false;
    return true;
}

void Session::ensure_prototype_caches(std::vector<std::unique_ptr<SplitGraphCache>>& caches, int n) {
    if ((int) caches.size() != n) {
        caches.resize((size_t) n);
        for (int c = 0; c < n; ++c)
            if (!caches[(size_t) c]) caches[(size_t) c] = std::make_unique<SplitGraphCache>();
    }
}

bool Session::capture_or_get_prototype_graph(SplitGraphCache& cache, const SplitGraphKey& key, cudaStream_t st,
                                            const std::function<void()>& run_body, bool finish_head, int card,
                                            const std::vector<int64_t>& keep_bucket, std::string& err) {
    SplitGraphSet* found = cache.find(key);
    if (!finish_head && found) return found->body.launch(st, err);
    if (finish_head && found && found->finish_head && found->finish_head->valid())
        return found->finish_head->launch(st, err);
    if (cache.nocapture(key) || (finish_head && !found)) {
        run_body();
        return true;
    }
    if (cache.size() > 0) {
        (void) cudaStreamSynchronize(st);
        cache.evict_bucket(keep_bucket);
    }
    core::CapturedGraph gr;
    split_prototype::graph_capture_observe_begin();
    bool cap_ok = gr.begin(st, err);
    if (cap_ok) {
        try {
            run_body();
        } catch (...) {
            cudaGraph_t junk = nullptr;
            (void) cudaStreamEndCapture(st, &junk);
            if (junk) (void) cudaGraphDestroy(junk);
            (void) cudaGetLastError();
            split_prototype::graph_capture_observe_end();
            throw;
        }
        const cudaError_t body_err = cudaGetLastError();
        if (body_err != cudaSuccess) {
            cudaGraph_t junk = nullptr;
            (void) cudaStreamEndCapture(st, &junk);
            if (junk) (void) cudaGraphDestroy(junk);
            split_prototype::graph_capture_observe_end();
            (void) cudaGetLastError();
            err = std::string("mistral5: split graph capture body failed: ") + cudaGetErrorString(body_err);
            return false;
        }
        cap_ok = gr.end(st, err, core::CapturedGraph::Priority::Captured);
    }
    split_prototype::graph_capture_observe_end();
    if (cap_ok && gr.launch(st, err)) {
        if (finish_head && found) {
            found->finish_head = std::move(gr);
        } else {
            SplitGraphSet set;
            set.body = std::move(gr);
            cache.insert(key, std::move(set));
        }
        return true;
    }
    if (gr.status() == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        err.clear();
        (void) cudaStreamSynchronize(st);
        const bool had_graphs = cache.size() > 0;
        cache.clear();
        if (had_graphs) {   // as evict_graphs(): release the device graph memory pool of this card
            const core::OnDevice on(m_.card_device(card));
            (void) cudaDeviceGraphMemTrim(m_.card_device(card));
        }
        cache.mark_nocapture(key);
        run_body();
        return true;
    }
    return false;
}

// Per-card graph-capture prototype for a split decode window (test-only, SplitShared::prototype_mode).
// Delegates to split_forward_impl(captured=true); --diag-gpu-same and embeds != nullptr
// fall back to the serial path inside the shared implementation.
bool Session::split_forward_prototype(const int32_t* tokens, int rows, int64_t pos0, int head,
                                      const float* embeds, std::string& err, int vhead) {
    return split_forward_impl(tokens, rows, pos0, head, embeds, err, true, vhead);
}

// A window of `rows` rows at pos0 (rows <= w_.R): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err, int vhead) {
    if (m_.tp2())
        return forward_tp2(tokens, rows, pos0, head, head > 0 ? 1 : 0, err, false, false);
    if (m_.split()) {
        if (SplitShared* sp = m_.split_shared(); sp && sp->prototype_mode() && !m_.split_same())
            return split_forward_prototype(tokens, rows, pos0, head, embeds, err, vhead);
        return split_forward(tokens, rows, pos0, head, embeds, err, vhead);
    }
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    if (!ex->launch_peers(rows, err)) {
        ex->abort_window(stream_);
        (void) cudaGetLastError();
        return false;
    }
    stage(w_, tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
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
    ex->issue_copies();
    ex->end_window(rows, stream_);
    head_exact_ = head == 0 || !vhead;
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    win_row0_ = 0;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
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
    if (w.prompt) adapter::chunk(*m_.adapters(), m_.card_device(adapt_card_), adapter_, steps, x, x_num, adapter::Num::F32, rows, z, stream_);
    else if (adapted_)
        adapter::window(*m_.adapters(), m_.card_device(adapt_card_), steps, x, x_num, adapter::Num::F32, rows, w.io + 2 * w.R, z, stream_, streams ? kStreams : 1);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y) {
    if (w.prompt_rows(rows)) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (x) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    if (rows == 32 && bk::native_mxfp8_full32(m.w, w.xq, y, (int) m.K, (int) m.rows, m.paired, w.scores,
                                              (size_t) w.score_cap * sizeof(float), stream_))
        return;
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

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go. A batch window's products run over every row, the recurrence over each
// segment's rows on its session's state and records.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, bool xq, int card) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    CardSession& cs = cards_[(size_t) card];
    const int local = gdp_state_index(card, b.state);
    const bool batch = !segs_.empty();
    const int stride = rows > kRows ? kSoloRows : kRows;
    float* ab = window && !batch ? cs.rec_ab_ + (size_t) local * stride * abw : w.ab;
    const int64_t lab = window ? abw : abw + (int64_t) s.heads * s.rec_n();   // a prompt slice's rows keep their inner products after the decays
    if (w.prompt_rows(rows)) {
        prompt_->gdp_input(b.gdp, reinterpret_cast<const uint16_t*>(w.xa), rows, w.proj, ab, lab, stream_);
    } else {
        mx8(w, b.gdp.in, xq ? nullptr : w.xa, rows, w.proj);
        bf16(w, b.gdp.ab.w, abw, E, w.xa, rows, ab, lab);
    }
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + s.q_cols()}, {At::V, w.proj + s.q_cols() + s.k_cols()}, {At::Gate, w.proj + cc}}, P, w.xa, rows,
          w.ad_z, w.prompt_rows(rows) ? adapter::Num::BF16 : adapter::Num::F32);
    float* st = cs.gs_ + (size_t) local * sf;
    float* cst = cs.gconv_ + (size_t) local * (s.conv - 1) * cc;
    if (window) {
        if (batch) {   // every segment in one launch each, on its own session's history, records and states
            const GdpOff off{(int64_t) local * (s.conv - 1) * cc, (int64_t) local * kRows * cc, (int64_t) local * kRows * abw,
                             (int64_t) local * (int64_t) sf};
            const int nseg = (int) segs_.size();
            GdpSeg* segs = batch_piece(card).gseg;
            gdp_conv_prep_segs(w.proj, P, b.gdp.conv, rows, s, w.ab, abw, b.gdp.a_log, b.gdp.dt_bias, segs, nseg, off,
                               stream_);
            gdp_scan_segs(abw, s, w.go, segs, nseg, off, stream_);
        } else {
            float* in = cs.rec_in_ + (size_t) local * stride * cc;
            float* conv = cs.rec_conv_ + (size_t) local * stride * cc;
            // the records keep the inputs and the prepared rows
            gdp_conv_prep(w.proj, P, b.gdp.conv, cst, rows, s, conv, in, ab, abw, b.gdp.a_log, b.gdp.dt_bias, stream_);
            gdp_scan(conv, ab, abw, st, rows == 1 ? st : cs.gs_win_ + (size_t) local * sf, rows, s, w.go, stream_);   // one row: in place
        }
    } else {
        gdp_conv_prompt(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, ab, lab, b.gdp.a_log, b.gdp.dt_bias, stream_);
        gdp_gram(w.proj, P, ab, lab, rows, s, stream_);
        gdp_scan_prompt(w.proj, P, ab, lab, st, st, rows, s, w.go, stream_);
    }
    const bool chunk = w.prompt_rows(rows);
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, touched(w, At::Out) ? w.go : nullptr,
                  chunk ? prompt_->input_planes() : w.xq, chunk ? GdpCodes::MXFP8 : GdpCodes::Q8_1, stream_);
    mx8(w, b.gdp.out, nullptr, rows, w.upd);
    adapt(w, {{At::Out, w.upd}}, E, w.go, rows, w.ad_z);
    adapt(w, {{At::OutAfter, w.upd}}, E, w.upd, rows, w.ad_z);
}

const SdsaCache& Session::seg_cache(const Seg& sg, int state) const {
    return state == kMtpState ? sg.s->mtp_cache_ : sg.s->sdsa_cache(state);
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`. In a batch window (`state` the layer's cache index) each segment's rows go
// to its session's cache; the products run over every row.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only, bool xq, int state) {
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = keys_only ? 0 : g_.idx_heads;
    mx8(w, s.qkv, xq ? nullptr : x, rows, w.proj);
    adapt(w, {{At::Q, w.proj}, {At::K, w.proj + qd}, {At::V, w.proj + qd + g_.head_dim}}, ld, x, rows, w.ad_z);
    bf16(w, s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    const auto keys_of_rows = [&](const SdsaCache& sc, int r0, int n) {
        kv_store(w.proj + (size_t) r0 * ld + qd, w.proj + (size_t) r0 * ld + qd + g_.head_dim, ld, pos + r0, n, sc, stream_);
        idx_prepare(w.iq + (size_t) r0 * g_.idx_heads * g_.idx_dim, w.kw + (size_t) r0 * kwr, kwr, s.k_norm, s.k_norm_b,
                    g_.idx_eps, pos + r0, n, H, head_scale, sc, w.qf + (size_t) r0 * g_.idx_heads * g_.idx_dim,
                    w.qw + (size_t) r0 * g_.idx_heads, stream_);
    };
    if (segs_.empty() || state == -1) keys_of_rows(c, 0, rows);
    else
        for (const Seg& sg : segs_) keys_of_rows(seg_cache(sg, state), sg.row0, sg.rows);
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`. In a batch window each
// segment's rows read its session's cache (layer `state`) up to its own keys' bound.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out, bool xq, int state, int card, int64_t prompt_end) {
    sdsa_keys(w, s, c, x, rows, pos, false, xq, state);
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
        uint32_t* k_panels = nullptr;
        float* q_panels = nullptr;
        const int64_t pos_end = std::min(kb, backed_);
        float* scores = w.scores;
        bool screen = false;
        if (!use_q8 && prompt_ && row0 == 0 && segs_.empty() && &w == &prompt_->work()) {
            // Only QKV remains live in the projection after idx_prepare. Lay out attention just past
            // QKV, followed by a whole score panel for retries, then the packed keys and queries.
            const int64_t width = g_.gdp.conv_cols() + g_.gdp.out_cols();
            const int64_t spare = (int64_t) w.R * (width - ld - qd) - 32 * kb;
            screen = (kb == (1 << 20) || (kb == (1 << 19) && w.pass >= 128)) &&
                     prompt_end <= pos_end && prompt_end - nrows >= kb / 2 &&
                     nrows >= 2048 && nrows % 32 == 0 && w.pass >= 32 && H == 4 && g_.idx_dim == kIdxDim &&
                     g_.top_k == 2048 && m_.slots() == 1 && !(m_.experts(card) && m_.experts(card)->peer()) && spare > 0 &&
                     (size_t) spare * sizeof(float) >= idx_panel_key_bytes((int) prompt_end) + idx_panel_query_bytes(nrows);
            if (screen) {
                att = w.proj + w.R * ld;
                scores = att + w.R * qd;
                k_panels = reinterpret_cast<uint32_t*>(scores + 32 * kb);
                q_panels = reinterpret_cast<float*>(k_panels + idx_panel_key_bytes((int) prompt_end) / sizeof(*k_panels));
                idx_panels(sc, (int) prompt_end, w.qf, nrows, k_panels, q_panels, stream_);
            } else {
                prompt_->prepare_idx_panels(sc, pos_end, w.qf, nrows, H, k_panels, q_panels, stream_);
            }
        }
        const int nr_panel = (nrows / 32) * 32;
        const int limit = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(kb, 1)));
        const int pass = screen ? 32 : !use_q8 && nrows > limit ? sdsa_pass_rows(limit, stream_) : limit;
        // A prompt chunk's passes pick into w.sel side by side (it holds w.pass rows) and one attention takes the group: a
        // launch of one pass's rows (few of them deep into a long prompt) leaves most of the card idle.
        const int group = use_q8 ? pass : std::max(pass, w.pass / pass * pass);
        for (int g0 = row0; g0 < row0 + nrows; g0 += group) {
            const int gn = std::min(group, row0 + nrows - g0);
            for (int r0 = g0, n = 0; r0 < g0 + gn; r0 += n) {
                n = std::min(pass, g0 + gn - r0);
                int32_t* selected = w.sel + (size_t) (r0 - g0) * g_.top_k;
                if (screen) {
                    // Group complete panels inside one attention launch. A declined group
                    // falls back to one ordinary pass, which always fits the score buffer.
                    const int take = g0 + gn - r0 >= 128 ? 128 : n;
                    if (idx_panel_select(q_panels + (size_t) r0 * kIdxDim, w.qw + (size_t) r0 * H,
                                         pos + r0, k_panels, take, (int) (prompt_end - nrows + r0 + take),
                                         scores, (int) kb, selected, w.top_scr, stream_)) {
                        n = take;
                        continue;
                    }
                }
                const int lead = (k_panels && q_panels) ? std::min(n, (32 - (r0 & 31)) & 31) : n;
                const int p_off = r0 + lead;
                const int n_panel = (k_panels && q_panels && p_off < nr_panel)
                                        ? (std::min(n - lead, nr_panel - p_off) / 32) * 32
                                        : 0;
                if (n_panel > 0) {
                    if (lead > 0)
                        idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, lead, H, g_.top_k,
                                   sc, kb, scores, kb, stream_);
                    idx_panel_scores(q_panels + (size_t) p_off * g_.idx_dim, w.qw + (size_t) p_off * H, pos + p_off,
                                     n_panel, g_.top_k, k_panels, (int) pos_end, scores + (size_t) lead * kb, kb, stream_);
                    const int done = lead + n_panel;
                    if (done < n)
                        idx_scores(w.qf + (size_t) (r0 + done) * H * g_.idx_dim, w.qw + (size_t) (r0 + done) * H,
                                   pos + r0 + done, n - done, H, g_.top_k, sc, kb, scores + (size_t) done * kb, kb,
                                   stream_);
                } else {
                    idx_scores(w.qf + (size_t) r0 * H * g_.idx_dim, w.qw + (size_t) r0 * H, pos + r0, n, H, g_.top_k, sc,
                               kb, scores, kb, stream_);
                }
                idx_topk(scores, kb, pos + r0, n, g_.top_k, kb, selected, w.top_scr, stream_);
                if (use_q8) window_attend(r0, n, sc, kb, nullptr);
            }
            if (!use_q8)   // a prompt chunk: a block per row, no chunk scratch
                sdsa_attend_rows(w.proj + (size_t) g0 * ld, ld, pos + g0, w.sel, gn, g_.n_head, g_.top_k, scale, sc,
                                 att + (size_t) g0 * qd, stream_);
        }
    };
    if (segs_.empty() || state == -1) {
        attend(c, 0, rows, keys);
    } else {
        // each segment's indexer picks into its rows of w.sel, then one attention over every row, each on its own
        // session's cache (the batch's row table): a row's chunks and merge are what its own window's are
        int64_t most = 1;
        for (const Seg& sg : segs_) {
            const SdsaCache& sc = seg_cache(sg, state);
            idx_scores(w.qf + (size_t) sg.row0 * H * g_.idx_dim, w.qw + (size_t) sg.row0 * H, pos + sg.row0, sg.rows, H, g_.top_k,
                       sc, sg.keys, w.scores, sg.keys, stream_);
            idx_topk(w.scores, sg.keys, pos + sg.row0, sg.rows, g_.top_k, sg.keys, w.sel + (size_t) sg.row0 * g_.top_k, w.top_scr,
                     stream_);
            most = std::max(most, sg.keys);
        }
        const SdsaCache& c0 = seg_cache(segs_[0], state);
        const BatchCard& bc = batch_piece(card);
        const int row_slot = state == kMtpState ? bc.row_kv_layers - 1 : sdsa_state_index(card, state);
        window_attend(0, rows, c0, most, bc.row_kv + (size_t) row_slot * kBatchCap);
    }
    mx8(w, s.out, rows_f32 ? att : nullptr, rows, out);
    adapt(w, {{At::Out, out}}, g_.n_embd, att, rows, w.ad_z);
    adapt(w, {{At::OutAfter, out}}, g_.n_embd, out, rows, w.ad_z);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out, int card) {
    moe_start(w, mw, x, rows, ring, card);
    moe_finish(w, mw, rows, ring, out, nullptr, card);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card) {
    const int E = g_.n_embd, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    if (w.prompt_rows(rows)) {   // a prompt chunk: the products on the tensor cores on the card or staged
        prompt_->route(x, rows, mw.router.w, mw.bias, ra, mw.lat_down.w, w.rlog, w.ids, w.rw, w.lat, stream_);
        adapt(w, {{At::LatDown, w.lat}}, g_.n_latent, x, rows, w.ad_zr);
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        const int32_t* ids = moe_route(w, mw, x, rows, ring, card);
        decode_own(w, mw, rows, card, ids);
    }
}

// `warm`: the next block's first matrix, pulled into L2 while the merge waits on the host.
// R6a gate: may `moe_finish` run on the side stream beside a GDP block's mixer
// and shared MLP? `moe_finish` (all-on-card, non-prompt) reads/writes only
// w.ex_rows, w.rw, w.latn, w.routed and w.ad_zr, plus the lat_up/lat_norm
// weights. A GDP block on the main stream reads/writes w.xa, w.xq, w.proj,
// w.ab, w.go, w.upd, w.ad_z and its own weights, and the shared MLP reads/
// writes w.xf, w.xq, w.ffh, w.upd and w.ad_z. The two sides are safe exactly
// when those byte ranges are disjoint. `moe_start`/`decode_own` already run on
// the side stream before `moe_finish`, sequentially, so their buffers need no
// check; CardSession state (gs_/gconv_/rec_*) and BatchCard::gseg are separate
// allocations, never Work aliases. The prompt layout's `lay_work` overlays
// (share) are excluded by the `w.prompt` guard, as are off-card merges.
static bool ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t a0 = (uintptr_t) a, a1 = a0 + a_bytes, b0 = (uintptr_t) b, b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

bool& Session::gdp_moe_overlap_disabled_for_test() {
    static bool disabled = false;
    return disabled;
}

bool Session::moe_finish_overlap_ok(const BlockWeights& b, const Work& w, int rows, const TierExperts* ex) const {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (rows <= 0 || rows > kRows || w.prompt) return false;
    if (b.b.kind != Kind::Gdp || b.moe.layer < 0) return false;
    if (!ex || !ex->all_on_card()) return false;
    if (E <= 0 || LT <= 0 || k <= 0 || w.R <= 0) return false;
    if (!w.ex_rows || !w.rw || !w.latn || !w.routed || !w.xa || !w.xq || !w.proj || !w.ab || !w.go || !w.upd ||
        !w.xf || !w.ffh)
        return false;
    if (!b.gdp.in.w || !b.gdp.out.w || !b.gdp.ab.w || !b.gdp.conv || !b.gdp.a_log || !b.gdp.dt_bias || !b.gdp.norm ||
        !b.moe.lat_up.w || !b.moe.lat_norm || b.gdp.in.rows <= 0 || b.gdp.in.K <= 0 || b.gdp.out.rows <= 0 ||
        b.gdp.out.K <= 0 || b.moe.sh_down.K <= 0)
        return false;
    const bool adapted_scratch = g_.adapter_rank > 0;
    if (adapted_scratch && (!w.ad_z || !w.ad_zr)) return false;
    const int64_t max_k = std::max<int64_t>({b.gdp.in.K, b.moe.sh_up.K, b.moe.sh_down.K, (int64_t) g_.gdp.out_cols()});
    if (max_k <= 0) return false;
    struct Range { const void* p; size_t bytes; };
    // Fixed-size stack arrays: this gate runs on every GDP+MoE block of every
    // non-captured decode step, so no heap allocation here. `finish` holds at
    // most 5 entries and `other` at most 18.
    Range finish[5];
    size_t finish_n = 0;
    finish[finish_n++] = {w.ex_rows, (size_t) rows * (size_t) k * (size_t) LT * 4};
    finish[finish_n++] = {w.rw, (size_t) rows * (size_t) k * 4};
    finish[finish_n++] = {w.latn, (size_t) rows * (size_t) LT * 4};
    finish[finish_n++] = {w.routed, (size_t) rows * (size_t) E * 4};
    if (adapted_scratch)
        finish[finish_n++] = {w.ad_zr, bk::adapter::scratch_floats(1, w.R, g_.adapter_rank) * 4};
    Range other[18];
    size_t other_n = 0;
    other[other_n++] = {w.xa, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.xq, (size_t) rows * (size_t) (max_k / 32) * 36};
    other[other_n++] = {w.proj, (size_t) rows * (size_t) std::max<int64_t>(b.gdp.in.rows, (int64_t) g_.gdp.conv_cols()) * 4};
    other[other_n++] = {w.ab, (size_t) rows * (size_t) (g_.gdp.heads * (1 + g_.gdp.n)) * 4};
    other[other_n++] = {w.go, (size_t) rows * (size_t) g_.gdp.out_cols() * 4};
    other[other_n++] = {w.upd, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.xf, (size_t) rows * (size_t) E * 4};
    other[other_n++] = {w.ffh, (size_t) rows * (size_t) (b.moe.sh_up.rows > 0 ? b.moe.sh_up.rows : g_.n_ff_exp) * 4};
    if (adapted_scratch)
        other[other_n++] = {w.ad_z, bk::adapter::scratch_floats(bk::adapter::kMaxDests, w.R, g_.adapter_rank) * 4};
    // `b.gdp.in`/`b.gdp.out` are Mx8 (type 46): rows * (K / 128) * 132 bytes,
    // not rows * K.
    other[other_n++] = {b.gdp.in.w, (size_t) b.gdp.in.rows * (size_t) (b.gdp.in.K / 128) * 132};
    other[other_n++] = {b.gdp.out.w, (size_t) b.gdp.out.rows * (size_t) (b.gdp.out.K / 128) * 132};
    other[other_n++] = {b.gdp.ab.w, (size_t) b.gdp.ab.rows * (size_t) b.gdp.ab.K * 2};
    other[other_n++] = {b.gdp.conv, (size_t) g_.gdp.conv_cols() * (size_t) g_.gdp.conv * 4};
    other[other_n++] = {b.gdp.a_log, (size_t) g_.gdp.heads * 4};
    other[other_n++] = {b.gdp.dt_bias, (size_t) g_.gdp.heads * 4};
    other[other_n++] = {b.gdp.norm, (size_t) g_.gdp.out_cols() * 4};
    other[other_n++] = {b.moe.lat_up.w, (size_t) b.moe.lat_up.rows * (size_t) b.moe.lat_up.K * 2};
    other[other_n++] = {b.moe.lat_norm, (size_t) LT * 4};
    for (size_t i = 0; i < finish_n; ++i)
        for (size_t j = 0; j < other_n; ++j)
            if (ranges_overlap(finish[i].p, finish[i].bytes, other[j].p, other[j].bytes)) return false;
    return true;
}

void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out, const Mx8* warm, int card) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    TierExperts* ex = m_.experts(card);
    if (!w.prompt_rows(rows) && ring && ex && ex->off_card())
        ex->merge(mw.layer, rows, w.ex_rows, stream_, warm ? warm->w : nullptr,
                  warm ? (size_t) warm->rows * (size_t) (warm->K / 128) * 132 : 0);
    else if (!w.prompt_rows(rows) && ex && ex->off_card() && ex->peer())
        ex->merge_peer(mw.layer, rows, w.ids, w.ex_rows, stream_);
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(w, mw.lat_up.w, E, LT, w.latn, rows, out, E);
    adapt(w, {{At::LatUp, out}}, E, w.latn, rows, w.ad_zr);
    adapt(w, {{At::LatUpAfter, out}}, E, out, rows, w.ad_zr);
}

// A window's routed experts: the router, the latent projection and what leaves the card (the doorbell), then the card's own
// experts from the tier's table. Those off the card are rung through the doorbell (merged by moe_finish); without `ring` (the
// drafter's: a draft only has to be likely, and the window verifies it) those in RAM add nothing and a second card's still come
// (its doorbell visit costs no CPU pool).
const int32_t* Session::moe_route(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, int card) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    TierExperts& ex = *m_.experts(card);
    const bool off = ex.off_card() && ring;
    int32_t* ids = off ? ex.choices(mw.layer, rows) : w.ids;
    if (!w.prompt_rows(rows) && bk::router_select_latent_rows(rows) && k == 10 && LT == 768 && E == 3072 &&
        g_.n_expert == 512 && !(reinterpret_cast<uintptr_t>(x) & 7u) && !(reinterpret_cast<uintptr_t>(mw.lat_down.w) & 3u)) {
        if (ring && rows <= 4 && m_.slots() == 1 && m_.batch_rows() == 0 && !(reinterpret_cast<uintptr_t>(x) & 15u) &&
            !(reinterpret_cast<uintptr_t>(mw.router.w) & 7u))
            bk::router_logits_3072(x, mw.router.w, rows, w.rlog, stream_);
        else
            bk::router_logits_bf16(x, mw.router.w, rows, ra, w.rlog, stream_);
        bk::router_select_latent(w.rlog, mw.bias, rows, ra.weight_scale, ids, w.rw, x, mw.lat_down.w, w.lat, stream_);
    } else {
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, ids, w.rw, stream_);
        bf16(w, mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    adapt(w, {{At::LatDown, w.lat}}, LT, x, rows, w.ad_zr);
    if (ring) ex.peer_send(mw.layer, rows, w.lat, ids, stream_);   // the second card starts before the card's own experts
    if (off) ex.ring(mw.layer, rows, w.lat, stream_);
    else if (ex.off_card()) {   // the cards' alone: a second card's pairs through the doorbell, the RAM tier's left out
        cudaMemsetAsync(w.ex_rows, 0, (size_t) rows * k * LT * 4, stream_);
        if (ex.peer()) ex.ring_peer(mw.layer, rows, w.lat, ids, stream_);
    }
    return ids;
}

void Session::decode_own(Work& w, const MoeWeights& mw, int rows, int card, const int32_t* ids) {
    const int LT = g_.n_latent, k = g_.n_used;
    TierExperts& ex = *m_.experts(card);
    if (rows <= kSoloRows && k == 10 && g_.n_expert == 512 && LT == 768) {
        moe_plan_q8(ids, rows, ex.tab(mw.layer), w.lat, w.exq, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    } else {
        bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);   // the card's own: after the doorbell, which the CPU waits on
        bk::moe_plan(ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    L.colmajor_down = m_.tier(card) && m_.tier(card)->sparse_down();   // each card's tier decides its own layout
    L.down_sectors = m_.tier(card) && m_.tier(card)->fmt(mw.layer).down_sectors;
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

// A window's squared ReLU in place, its q8_1 codes in w.xq for the product after it.
void Session::glu(Work& w, float* h, int64_t n) {
    relu2_q8_1(h, h, w.xq, n, g_.clamp, stream_);
}

void Session::window_mlp(Work& w, const Mx8& up, const Mx8& down, int rows, bool xq) {
    const bool apart = touched(w, At::Up) || touched(w, At::Down);   // the fused call shows no hidden row
    if (!apart && !up.paired && rows <= 16 && up.K % 128 == 0 && up.rows % 16 == 0) {
        if (!xq) bk::native_quantize_q8_1(w.xf, w.xq, (int) up.K, rows, stream_);
        bk::native_mxfp8_mmvq_relu2_q8_1(up.w, w.xq, w.ffh, (int) up.K, (int) up.rows, rows, g_.clamp, stream_);
        if (down.paired) bk::native_mxfp8_paired_mmvq(down.w, w.ffh, w.upd, (int) down.K, rows, stream_);
        else bk::native_mxfp8_mmvq(down.w, w.ffh, w.upd, (int) down.K, (int) down.rows, rows, stream_);
        return;
    }
    mx8(w, up, xq ? nullptr : w.xf, rows, w.ffh);
    adapt(w, {{At::Up, w.ffh}}, up.rows, w.xf, rows, w.ad_z);
    glu(w, w.ffh, (int64_t) rows * up.rows);
    mx8(w, down, nullptr, rows, w.upd);
    adapt(w, {{At::Down, w.upd}}, down.rows, w.ffh, rows, w.ad_z);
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
// state into the session's tap for a window or w.hn for a prompt, the head over the last `head` rows into the logits. A
// sublayer's write into the streams waits for the next reads, and goes with them in one stream_step; a window's reads
// for a product also leave their q8_1 codes in w.xq.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, int only_block, int vhead,
                   int64_t prompt_end, const std::function<void(size_t)>& progress) {
    if (only_block >= 0) {
        body_range(w, rows, head, keys, window, only_block, only_block + 1, card_of_block((size_t) only_block), false, vhead,
                   prompt_end, progress);
        return;
    }
    body_range(w, rows, head, keys, window, 0, (int) m_.blocks().size(), 0, true, vhead, prompt_end, progress);
}

// Blocks [first_block, end_block) on card `card`: its weights, caches, state arrays, expert tier, stream and MoE fork
// events (swapped into the session for the launches, restored on every path). With `finish_head` card 0 commits the
// pending residual into the final norm, tap and head; without it the pending residual is committed to the streams and the
// range ends for the next card.
void Session::body_range(Work& w, int rows, int head, int64_t keys, bool window, int first_block, int end_block,
                         int card, bool finish_head, int vhead, int64_t prompt_end,
                         const std::function<void(size_t)>& progress) {
    adapt_card_ = card;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const bool split = m_.split();
    const cudaStream_t saved_stream = stream_, saved_side = side_;
    const cudaEvent_t saved_fork = fork_ev_, saved_join = join_ev_;
    if (split) {
        if (const SplitShared* sp = m_.split_shared()) {
            const SplitShared::Card& cd = sp->card(card);
            stream_ = m_.split_same() ? sp->card(0).stream : cd.stream;
            if (cd.side) side_ = cd.side;
            if (cd.fork_ev) fork_ev_ = cd.fork_ev;
            if (cd.join_ev) join_ev_ = cd.join_ev;
        }
    }
    const core::OnDevice on(m_.card_device(card));
    const auto restore = [&]() {
        stream_ = saved_stream;
        side_ = saved_side;
        fork_ev_ = saved_fork;
        join_ev_ = saved_join;
    };
    try {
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
        // Both dense and shared MLPs consume the read in its product's activation format.
        const auto ffn = [&](const BlockWeights& b, const Mx8& up, const Mx8& down) {
            if (xq) {
                step({b.ffn.read, b.ffn_norm, w.xf, xq}, {}, 1);
                window_mlp(w, up, down, rows, true);
            } else if (touched(w, At::Up) || touched(w, At::Down)) {
                step({b.ffn.read, b.ffn_norm, w.xf}, {}, 1);
                adapted_mlp(w, up, down, rows);
            } else {
                step({b.ffn.read, b.ffn_norm, nullptr, nullptr, prompt_->input_planes()}, {}, 1);
                prompt_->mlp(up, down, rows, w.upd, stream_);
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
        const size_t first = (size_t) first_block;
        const size_t end = (size_t) end_block;
        TierExperts* ex = m_.experts(card);
        for (size_t bi = first; bi < end; ++bi) {
            if (progress) progress(bi);
            const BlockWeights& b = blocks[bi];
            if (m_.adapters()) layer_ = b.b.mixer;
            if (b.b.kind == Kind::Mlp) {
                ffn(b, b.up, b.down);
                pend = {w.upd, nullptr, b.ffn.write, b.ffn.retain};
                steer(bi);
                continue;
            }
            // After sparse attention the card's experts can finish before the shared MLP. Collect
            // and project the routed rows on their own stream while the mixer writes its update.
            const bool gdp_moe_overlap = fork && !gdp_moe_overlap_disabled_for_test() && b.moe.layer >= 0 &&
                moe_finish_overlap_ok(b, w, rows, ex);
            const bool overlap = fork && b.moe.layer >= 0 && (b.b.kind == Kind::Sdsa || gdp_moe_overlap);
            const auto finish = [&] {
                Mx8 warm;
                if (bi + 1 < blocks.size() && m_.card_of_block(bi + 1) == card) {   // not across a card boundary: the
                    const BlockWeights& next = blocks[bi + 1];                       // next card's weights land in its L2
                    warm = next.b.kind == Kind::Gdp ? next.gdp.in : next.b.kind == Kind::Mlp ? next.up : next.sdsa.qkv;
                    if (overlap) warm.rows /= 4;   // leave bandwidth for the shared MLP
                }
                moe_finish(w, b.moe, rows, true, w.routed, &warm, card);
            };
            StreamRead attn{b.attn.read, b.attn_norm, w.xa, xq};
            if (!fork && b.b.kind == Kind::Gdp) {
                // Both projections read after the routed branch has used the prompt's own input planes.
                // The BF16 rows and the MXFP8 planes (33 bytes per 32 values) fit in the FP32 rows.
                attn.out = nullptr;
                attn.out_bf16 = reinterpret_cast<uint16_t*>(w.xa);
                attn.out_mx = attn.out_bf16 + (size_t) rows * E;
            }
            if (b.moe.layer >= 0) {
                step({b.moe.read, b.moe.norm, w.xr, nullptr}, attn, 2);
                if (fork) {   // the card's own experts beside the mixer
                    const bool route_first = !(ex && ex->all_on_card());
                    // When any expert is off the card, the router, the latent projection and what leaves the card go first,
                    // on this stream: the mixer's first product fills every SM for a while, and a kernel forked behind it
                    // waits for that. The route ends with the doorbell when experts are off the card, otherwise with the
                    // latent projection, a kernel that calls pdl_wait before it reads or writes anything; the product's own
                    // pdl_wait therefore still covers everything before it. When every expert is on the card there is no
                    // hand-off to start early, so the whole routed branch runs beside the mixer instead of delaying it.
                    const int32_t* ids = route_first ? moe_route(w, b.moe, w.xr, rows, true, card) : nullptr;
                    cudaEventRecord(fork_ev_, stream_);
                    cudaStreamWaitEvent(side_, fork_ev_, 0);
                    std::swap(stream_, side_);
                    {
                        const bk::PdlScope pdl(true, true);
                        if (route_first) decode_own(w, b.moe, rows, card, ids);
                        else moe_start(w, b.moe, w.xr, rows, true, card);
                        if (overlap) finish();
                    }
                    std::swap(stream_, side_);
                    cudaEventRecord(join_ev_, side_);
                } else {
                    moe(w, b.moe, w.xr, rows, true, w.routed, card);   // release the expert rows for the mixer
                }
            } else {
                step(attn, {}, 1);
            }
            if (b.b.kind == Kind::Gdp) gdp(w, b, rows, window, xq != nullptr, card);
            else {
                const int local = sdsa_state_index(card, b.state);
                sdsa(w, b.sdsa, card_state(card).caches_[(size_t) local], w.xa, rows, pos, keys, w.upd, xq != nullptr, b.state,
                      card, prompt_end);
            }
            pend = {w.upd, nullptr, b.attn.write, b.attn.retain};
            if (b.moe.layer < 0) {
                steer(bi);
                continue;
            }
            ffn(b, b.moe.sh_up, b.moe.sh_down);
            if (fork) {
                cudaStreamWaitEvent(stream_, join_ev_, 0);
                if (overlap) bk::pdl_state().plain = 1;   // the next residual reads both streams
                else finish();
            }
            pend = {w.upd, w.routed, b.ffn.write, b.ffn.retain};
            steer(bi);
        }
        if (!finish_head) {
            step({}, {}, 0);   // commit the pending residual before another card or chunk reads the streams
        } else {
            float* hn = window && segs_.empty() ? tap_ : w.hn;
            step({m_.readout(), m_.output_norm(), hn, nullptr}, {}, 1);
            if (!segs_.empty()) {   // a batch window: each segment's taps to its session, every row's logits to the shared rows
                for (const Seg& sg : segs_)
                    cudaMemcpyAsync(sg.s->tap_, w.hn + (size_t) sg.row0 * E, (size_t) sg.rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (head > 0) mx8(w, m_.head(), w.hn, rows, m_.batch().logits);
            } else if (head > 0) {
                const float* x = hn + (size_t) (rows - head) * E;
                if (!vhead) {
                    mx8(w, m_.head(), x, head, logits_);
                } else {
                    bk::native_quantize_q8_1(x, w.xq, E, head, stream_);
                    bk::mx_vhead(m_.vproxy(), m_.head().w, w.xq, logits_, E, (int) m_.head().rows, head, m_.vhead_scratch(),
                                 stream_, nullptr, 0, vhead > 1 ? kVheadDepth : 0.0f);
                }
            }
        }
    } catch (...) {
        restore();
        throw;
    }
    restore();
}

bool Session::ensure_exact_logits_split(Work& w, const float* hn, int rows, int head_rows, cudaStream_t stream,
                                        std::string& err) {
    if (head_rows <= 0) return true;
    if (rows < head_rows) {
        err = "the window's states are gone";
        return false;
    }
    const core::OnDevice on(m_.card_device(0));   // card 0's device for the whole recompute
    const cudaStream_t saved = stream_;
    stream_ = stream;   // mx8 launches on the session's stream member: point it at card 0's stream for the scope
    bool ok = false;
    try {
        mx8(w, m_.head(), hn + (size_t) (rows - head_rows) * g_.n_embd, head_rows, logits_);
        ok = check(err);
    } catch (const std::exception& e) {
        err = e.what();
    }
    stream_ = saved;
    if (ok) ok = cudaStreamSynchronize(stream) == cudaSuccess;   // the same stream mx8 ran on
    if (!ok && err.empty()) err = "the head failed";
    return ok;
}

bool Session::ensure_exact_logits(std::string& err) {
    if (m_.tp2()) return ensure_full_logits_tp2(err);
    if (head_exact_ || head_rows_ <= 0) return true;
    if (m_.split()) {
        SplitShared* sp = m_.split_shared();
        if (!sp || sp->cards.empty()) {
            err = "mistral5: the split's shared state is missing";
            return false;
        }
        if (win_rows_ < head_rows_) {
            err = "the window's states are gone";
            return false;
        }
        // Card 0's actual Work (its xq scratch) and tap_: the hidden states the finish-head
        // normed, on card 0's stream -- not the session's single-card Work/stream.
        const bool ok = ensure_exact_logits_split(sp->card(0).work, tap_, win_rows_, head_rows_, sp->card(0).stream, err);
        head_exact_ = ok;
        return ok;
    }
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
    if (compact) {
        *compact = m_.slots() == 1 && m_.batch_rows() == 0 && !history_len_ &&
                   bk::try_sample_compact(logits_, rows, g_.n_vocab, sp, pick_, w_.xa,
                                          (size_t) w_.R * g_.n_embd * sizeof(float), st);
    }
    if (!compact || !*compact)
        bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5
