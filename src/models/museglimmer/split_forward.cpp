// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs, a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer {

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (Card& c : cards) {
        const core::OnDevice on(c.dev);
        c.sh.reset();
        if (c.done) cudaEventDestroy(c.done);
        if (c.stream) cudaStreamDestroy(c.stream);
    }
    for (void* p : host) cudaFreeHost(p);
}

bool SplitShared::sync() const {
    bool ok = true;
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    cards.resize((size_t) n);
    for (int c = 0; c < n; ++c) {
        Card& cd = cards[(size_t) c];
        cd.dev = m.device_of(c);
        const core::OnDevice on(cd.dev);
        if (cudaEventCreateWithFlags(&cd.done, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(cd.dev);
            return false;
        }
        if (c == 0) continue;
        if (cudaStreamCreateWithFlags(&cd.stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(cd.dev);
            return false;
        }
        cd.sh = std::make_unique<Shared>();
        if (!cd.sh->init(m, rows, Shared::Role::Later, err) || !cd.sh->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: each later card's input (x fp32, act bf16), then the rows back
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t bytes = (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for the split's hand-off";
        return false;
    }
    host.push_back(p);
    std::memset(p, 0, bytes);
    void* d = nullptr;
    if (cudaHostGetDevicePointer(&d, p, 0) != cudaSuccess) {
        cudaGetLastError();
        err = "the split's hand-off is not mapped";
        return false;
    }
    uint8_t* at = static_cast<uint8_t*>(d);
    into.assign((size_t) n, Hand{});
    for (int c = 1; c < n; ++c) {
        Hand& h = into[(size_t) c];
        h.x = reinterpret_cast<float*>(at);
        h.act = reinterpret_cast<float*>(at + x);
        at += x + act;
    }
    ret = reinterpret_cast<float*>(at);
    at += x;
    tap.assign(kTaps, nullptr);
    for (int j = 0; j < kTaps; ++j)
        if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
            tap[(size_t) j] = reinterpret_cast<float*>(at);
            at += x;
        }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, sh_->R, err)) return false;
    sh_->split = std::move(sp);
    return true;
}

bool Session::split_sync() const {
    return !sh_ || !sh_->split || sh_->split->sync();
}

// The main card sends its layers' rows to the next card.
void Session::split_main_body(int rows, bool tree, int64_t dma_prefix, SplitGraph* share) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    {
        bk::PdlScope pdl(true, true);
        embed_tokens(m_, x.io, rows, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, 0, m_.cut().end(0), rows, stream_, tree, dma_prefix, share);
    }
    const SplitShared::Hand& h = sp.into[1];
    bk::copy_from_mapped(h.x, x.x, n, stream_);
    bk::copy_from_mapped(h.act, static_cast<const float*>(x.act), n / 2, stream_);
}

void Session::split_head_body(int rows, int head, float* logits) {
    Shared& x = *x_;
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    for (int j = 0; j < kTaps; ++j)   // the later cards' taps, in j order after the main card's
        if (sp.tap[(size_t) j]) {
            bk::copy_from_mapped(x.mlp, sp.tap[(size_t) j], n, stream_);
            drafter_tap(j, x.mlp, rows);
        }
    if (head <= 0) return;
    bk::copy_from_mapped(x.xn + (size_t) (rows - head) * E, sp.ret + (size_t) (rows - head) * E, (int64_t) head * E, stream_);
    bk::PdlScope pdl(true, true);
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const int64_t hr = m_.head_rows();
    if (m_.stq_head().blob)
        stq_dense_gemm(dense_of(m_.stq_head()), x.act, true, x.hraw, hr, head, x.stq, stream_);
    else
        product(x, m_.head(), x.hraw, hr, head, x.act, stream_);
    softcap_rows(x.hraw, hr, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// A later card: the rows of the card before it, its layers, the rows on to the next card or (the last) back to the main one.
void Session::split_card_body(int card, int rows, bool tree, int64_t dma_prefix, SplitGraph* share) {
    SplitShared& sp = *sh_->split;
    SplitShared::Card& cd = sp.cards[(size_t) card];
    Shared& x = *cd.sh;
    const cudaStream_t st = cd.stream;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) rows * E;
    const SplitShared::Hand& in = sp.into[(size_t) card];
    bk::copy_from_mapped(x.x, in.x, n, st);
    bk::copy_from_mapped(static_cast<float*>(x.act), in.act, n / 2, st);
    {
        bk::PdlScope pdl(true, true);
        layers(x, m_.cut().begin(card), m_.cut().end(card), rows, st, tree, dma_prefix, share);
    }
    if (card + 1 < m_.cut().cards()) {
        const SplitShared::Hand& out = sp.into[(size_t) card + 1];
        bk::copy_from_mapped(out.x, x.x, n, st);
        bk::copy_from_mapped(out.act, static_cast<const float*>(x.act), n / 2, st);
    } else {
        bk::copy_from_mapped(sp.ret, x.xn, n, st);
    }
}

// Capture the entire window before submitting its first graph. A failed submission leaves
// only a finite prefix of the chain in flight, with no waits on unsubmitted work. `tree`: a tree window (tree_window):
// every card's layers read their own copy of the key tables, and `shape` holds the tree's bit, so its graphs are its own.
bool Session::split_window(int rows, int head, float* logits, uint64_t shape, std::string& err, bool tree,
                           int64_t dma_prefix, bool share) {
    if (share) shape |= 1ull << 61;
    SplitShared& sp = *sh_->split;
    const int n = m_.cut().cards();
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !sp.sync()) {
        err = "a card's stream failed";
        return false;
    }
    for (int c = 1; c < n; ++c) {   // the rows' tokens and positions, as the main card staged them
        SplitShared::Card& cd = sp.cards[(size_t) c];
        const core::OnDevice on(cd.dev);
        const auto e = cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
        if (e != cudaSuccess) {
            err = std::string("split input copy: ") + cudaGetErrorString(e);
            return false;
        }
        if (!tree) continue;
        // a tree window: each later card's layers read their own copy of the key tables and depths
        const auto t = cudaMemcpyAsync(cd.sh->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, cd.stream);
        if (t != cudaSuccess) {
            err = std::string("split tree copy: ") + cudaGetErrorString(t);
            return false;
        }
    }
    std::vector<SplitGraph>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) rows};
        for (int i = 0; i < view_->n; ++i) {
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows, (uint64_t) view_->head[i]});
            if (m_.kv_host_vmm()) {
                key.push_back((uint64_t) host_dma_prefix(view_->reqs[i].pos));
                key.push_back((uint64_t) host_stage_bucket(view_->reqs[i].pos + view_->reqs[i].n_tokens, m_.context()));
            }
        }
        gs = sp.batch.find(key);
    } else if (auto it = split_graphs_.find(shape); it != split_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        std::vector<SplitGraph> fresh((size_t) n + 1);
        for (int c = 0; c < n; ++c) {
            const core::OnDevice on(m_.device_of(c));
            const cudaStream_t st = c > 0 ? sp.cards[(size_t) c].stream : stream_;
            SplitGraph& graph = fresh[(size_t) c];
            if (!graph.tail.begin(st, err)) return false;
            try {
                if (c > 0) split_card_body(c, rows, tree, dma_prefix, share ? &graph : nullptr);
                else split_main_body(rows, tree, dma_prefix, share ? &graph : nullptr);
            } catch (...) {
                abandon_capture(st);
                throw;
            }
            if (!graph.tail.end(st, err)) return false;
        }
        if (head > 0 || std::any_of(sp.tap.begin(), sp.tap.end(), [](const float* p) { return p != nullptr; })) {
            if (!fresh.back().tail.begin(stream_, err)) return false;
            split_head_body(rows, head, logits);
            if (!fresh.back().tail.end(stream_, err)) return false;
        }
        gs = view_ ? &sp.batch.insert(std::move(key), std::move(fresh)) : &(split_graphs_[shape] = std::move(fresh));
    }
    auto stream = [&](int c) { return c == 0 ? stream_ : sp.cards[(size_t) c].stream; };
    auto launch = [&](int c) {
        if (c == n) return !gs->back().tail.valid() || gs->back().tail.launch(stream_, err);
        const core::OnDevice on(m_.device_of(c));
        const SplitGraph& graph = (*gs)[(size_t) c];
        if (!graph.groups.empty() && !run_heads(graph, c, err)) return false;
        if (!graph.tail.launch(stream(c), err)) return false;
        const auto e = cudaEventRecord(sp.cards[(size_t) c].done, stream(c));
        if (e == cudaSuccess) return true;
        err = std::string("split event record: ") + cudaGetErrorString(e);
        return false;
    };
    auto wait = [&](int from, int to) {
        const core::OnDevice on(m_.device_of(to));
        const auto e = cudaStreamWaitEvent(stream(to), sp.cards[(size_t) from].done, 0);
        if (e == cudaSuccess) return true;
        err = std::string("split stream wait: ") + cudaGetErrorString(e);
        return false;
    };
    return launch_split(n, launch, wait);
}

// ---- a prompt chunk or a picture's rows: each card's prompt path in turn, the residual and the next layer's input
// copied to the next card (no rounding at the cut); the main card's stream waits for the last card. `taps`: the drafter's
// taps of the rows are taken, a later card's on the main card; `next_taps`: those of the `next` rows started here.
// `kv_only`: PromptPath::forward's, for the card of the model's last layer; no card takes that layer's rows back.
void Session::split_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, bool taps, bool kv_only, bool staged,
                           int next, bool next_taps) {
    SplitShared& sp = *sh_->split;
    const int E = g_.n_embd;
    if (!staged) {
        if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0), -1, taps);
        else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0));
    }
    const PromptPath* prev = &sh_->prompt;
    cudaStream_t prev_st = stream_;
    for (int c = 1; c < m_.cut().cards(); ++c) {
        const SplitShared::Card& before = sp.cards[(size_t) c - 1];
        SplitShared::Card& cd = sp.cards[(size_t) c];
        {
            const core::OnDevice on(before.dev);
            split_check(cudaEventRecord(before.done, prev_st), "cudaEventRecord");
        }
        const core::OnDevice on(cd.dev);
        PromptPath& p = cd.sh->prompt;
        p.taps_to(&sh_->prompt, stream_, next > 0);
        split_check(cudaStreamWaitEvent(cd.stream, before.done, 0), "cudaStreamWaitEvent");
        const int32_t* pos = p.positions(n, pos0, cd.stream);
        split_check(cudaMemcpyPeerAsync(p.x_rows(), cd.dev, prev->x_rows(), before.dev, (size_t) n * E * 4, cd.stream), "cudaMemcpyPeerAsync");
        if (m_.pack().mx8 || m_.layer(m_.cut().begin(c)).stq_qgkv.blob) {   // the next layer's input as fp32 normed rows
            split_check(cudaMemcpyPeerAsync(p.xn_rows(), cd.dev, prev->xn_rows(), before.dev, (size_t) n * E * 4, cd.stream), "cudaMemcpyPeerAsync");
        } else {
            split_check(cudaMemcpyPeerAsync(p.a4_rows(), cd.dev, prev->a4_rows(), before.dev, basalt::prefill::fp4_dense::act_bytes(n, E), cd.stream), "cudaMemcpyPeerAsync");
            split_check(cudaMemcpyPeerAsync(p.gs_rows(), cd.dev, prev->gs_rows(), before.dev, (size_t) n * 4, cd.stream), "cudaMemcpyPeerAsync");
        }
        if (next) {
            // The main card can reuse its rows once the second has read them, before it runs its layers.
            split_check(cudaEventRecord(cd.done, cd.stream), "cudaEventRecord");
            const core::OnDevice primary(before.dev);
            split_check(cudaStreamWaitEvent(stream_, cd.done, 0), "cudaStreamWaitEvent");
        }
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false, -1, taps, kv_only);
        prev = &p;
        prev_st = cd.stream;
    }
    const SplitShared::Card& last = sp.cards.back();
    {
        const core::OnDevice on(last.dev);
        split_check(cudaEventRecord(last.done, prev_st), "cudaEventRecord");
    }
    if (next) {
        if (taps && m_.has_drafter()) sh_->prompt.rotate_taps();
        sh_->prompt.chunk(tokens + n, next, pos0 + n, caches_, stream_, false, m_.cut().end(0), -1, next_taps);
    }
    split_check(cudaStreamWaitEvent(stream_, last.done, 0), "cudaStreamWaitEvent");
    if (next && taps && m_.has_drafter()) sh_->prompt.finish_taps(last.sh->prompt, last.dev, n, stream_);
}

}  // namespace basalt::models::museglimmer
