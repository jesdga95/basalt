// src/models/museglimmer/split_forward.cpp - a split's run over the cards (split_run.hpp): the later cards' scratch and the
// hand-off, a window's graphs, a prompt chunk's or a picture's rows card by card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {

template <class A>
void lay_pipe_card0(SplitShared& sp, const Geometry& g, int64_t R, bool drafter, bool mx8, bool has_stq_drafter, A&& a) {
    const int64_t E = g.n_embd;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    auto i = [&](int64_t n) { return (int32_t*) a((size_t) n * 4); };
    // Chain 0 aliases main_sh.blog and main_sh.draft.dacc; chain 1 owns isolated copies.
    sp.pipe[1].blog = f(R * g.n_vocab);
    sp.pipe[0].io0 = i(2 * R);
    sp.pipe[1].io0 = i(2 * R);
    sp.head_xn = f(R * E);
    sp.head_act = a(std::max<size_t>(wg::act_bytes(E), (size_t) R * E * 2));
    if (mx8) {
        sp.head_mx_in = f(R * E);
        sp.head_mx_q = a(bk::native_q8_1_bytes((int) E, (int) R));
    }
    sp.head_hraw = f(R * g.vocab_rows());
    if (drafter && g.draft.layers > 0) {
        const int64_t kd = (int64_t) g.draft.n_kv * g.draft.hd;
        sp.pipe[1].dacc = f(R * E);
        sp.pipe[0].cpos = i(R * 3);
        sp.pipe[1].cpos = i(R * 3);
        sp.head_dk = f(R * kd);
        sp.head_dv = f(R * kd);
        if (has_stq_drafter) {
            const int64_t max_out = std::max<int64_t>(E, kd);
            void* p = a(stq_decode_scratch_bytes((int) R, E, max_out));
            stq_decode_scratch_init(sp.head_stq, p, (int) R, E, max_out);
        }
    }
    window_workspace(g, sp.head_ws.partial_floats, sp.head_ws.tickets_n, mx8);
    const int64_t groups = (R + wg::kRows - 1) / wg::kRows;
    sp.head_ws.partial_floats *= (size_t) groups;
    sp.head_ws.tickets_n *= (size_t) groups;
    if (sp.head_ws.tickets_n) {
        sp.head_ws.partial = f((int64_t) sp.head_ws.partial_floats);
        sp.head_ws.tickets = i((int64_t) sp.head_ws.tickets_n);
    }
}

}  // namespace

uint64_t split_pipe_bytes(const Geometry& g, int sessions, bool drafter, bool mx8, bool has_stq_drafter) {
    if (sessions <= 1) return 0;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 256));
        return mark;
    };
    SplitShared sp;
    lay_pipe_card0(sp, g, window_rows(sessions), drafter, mx8, has_stq_drafter, count);
    return sum;
}

SplitShared::~SplitShared() {
    sync();
    batch.clear();
    for (int ch = 0; ch < 2; ++ch) {
        if (!cards.empty()) {
            const core::OnDevice on(cards[0].dev);
            if (pipe[ch].stage0_done) cudaEventDestroy(pipe[ch].stage0_done);
            if (pipe[ch].chain_free) cudaEventDestroy(pipe[ch].chain_free);
        }
        if (cards.size() > 1) {
            const core::OnDevice on(cards[1].dev);
            if (pipe[ch].card1_done) cudaEventDestroy(pipe[ch].card1_done);
        }
    }
    if (!cards.empty()) {
        const core::OnDevice on(cards[0].dev);
        if (stage0_idle) cudaEventDestroy(stage0_idle);
        if (stage0_stream) cudaStreamDestroy(stage0_stream);
        if (head_stream) cudaStreamDestroy(head_stream);
        for (void* p : pipe_bufs) cudaFree(p);
    }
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
    if (!cards.empty()) {
        const core::OnDevice on(cards[0].dev);
        if (stage0_stream) ok &= cudaStreamSynchronize(stage0_stream) == cudaSuccess;
        if (head_stream) ok &= cudaStreamSynchronize(head_stream) == cudaSuccess;
    }
    for (const Card& c : cards)
        if (c.stream) {
            const core::OnDevice on(c.dev);
            ok &= cudaStreamSynchronize(c.stream) == cudaSuccess;
        }
    return ok;
}

bool SplitShared::init(const MuseGlimmerModel& m, Shared& main_sh, int rows, std::string& err) {
    const int n = m.cut().cards();
    const size_t E = (size_t) m.geo().n_embd;
    pipe_on = (n == 2 && m.sessions() > 1 && m.device_of(0) != m.device_of(1));
    const int chains = pipe_on ? 2 : 1;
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
        if (!cd.sh->init(m, rows, Shared::Role::Later, err, c) || !cd.sh->prompt.init(m, err, c)) {
            err = "CUDA" + std::to_string(cd.dev) + ": " + err;
            return false;
        }
    }
    // the hand-off: each later card's input (x fp32, act bf16), then the rows back, then later-card drafter taps
    const size_t x = (size_t) rows * E * 4, act = (size_t) rows * E * 2;
    int taps = 0;
    for (int j = 0; j < kTaps; ++j) taps += m.has_drafter() && m.card_of(kTapLayers[j]) > 0;
    const size_t per_chain = (size_t) (n - 1) * (x + act) + x + (size_t) taps * x;
    const size_t bytes = (size_t) chains * per_chain;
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
    tap.assign(kTaps, nullptr);
    for (int ch = 0; ch < chains; ++ch) {
        for (int c = 1; c < n; ++c) {
            Hand h{reinterpret_cast<float*>(at), reinterpret_cast<float*>(at + x)};
            at += x + act;
            if (ch == 0) into[(size_t) c] = h;
            if (c == 1) pipe[ch].into = h;
        }
        float* r = reinterpret_cast<float*>(at);
        at += x;
        if (ch == 0) ret = r;
        pipe[ch].ret = r;
        for (int j = 0; j < kTaps; ++j) {
            if (m.has_drafter() && m.card_of(kTapLayers[j]) > 0) {
                float* tp = reinterpret_cast<float*>(at);
                at += x;
                if (ch == 0) tap[(size_t) j] = tp;
                pipe[ch].tap[(size_t) j] = tp;
            }
        }
    }
    if (!pipe_on) return true;
    const core::OnDevice on0(cards[0].dev);
    if (cudaStreamCreateWithFlags(&stage0_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&head_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&stage0_idle, cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create split pipeline streams on CUDA" + std::to_string(cards[0].dev);
        return false;
    }
    pipe[0].blog = main_sh.blog;
    pipe[0].dacc = main_sh.draft.dacc;
    bool ok = true;
    auto alloc0 = [&](size_t sz) -> void* {
        void* q = nullptr;
        if (!ok || cudaMalloc(&q, std::max<size_t>(sz, 256)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        pipe_bufs.push_back(q);
        return q;
    };
    lay_pipe_card0(*this, m.geo(), rows, m.has_drafter(), m.pack().mx8, m.pack().stq_drafter(), alloc0);
    if (ok && head_ws.tickets_n && cudaMemset(head_ws.tickets, 0, head_ws.tickets_n * 4) != cudaSuccess) ok = false;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the split pipeline scratch";
        return false;
    }
    for (int ch = 0; ch < 2; ++ch) {
        if (cudaMallocHost((void**) &pipe[ch].io_h, (size_t) 2 * rows * 4) != cudaSuccess) ok = false;
        else host.push_back(pipe[ch].io_h);
        if (ok && m.has_drafter()) {
            if (cudaMallocHost((void**) &pipe[ch].cpos_h, (size_t) rows * 3 * 4) != cudaSuccess) ok = false;
            else host.push_back(pipe[ch].cpos_h);
        }
        if (ok && (cudaEventCreateWithFlags(&pipe[ch].stage0_done, cudaEventDisableTiming) != cudaSuccess ||
                   cudaEventCreateWithFlags(&pipe[ch].chain_free, cudaEventDisableTiming) != cudaSuccess))
            ok = false;
        if (ok) {
            const core::OnDevice on1(cards[1].dev);
            if (cudaEventCreateWithFlags(&pipe[ch].card1_done, cudaEventDisableTiming) != cudaSuccess) ok = false;
        }
    }
    if (!ok) {
        cudaGetLastError();
        err = "cannot initialize split pipeline staging or events";
        return false;
    }
    return true;
}

bool Session::split_init(std::string& err) {
    if (sh_->split) return true;
    auto sp = std::make_unique<SplitShared>();
    if (!sp->init(m_, *sh_, sh_->R, err)) return false;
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
        if (adapted_ && m_.adapters()->touches(embed_place(g_))) {   // the step comes before the rows' norm
            const adapter::Bank& bank = *m_.adapters();
            embed_tokens(m_, x.io, rows, x.tmp, stream_, false);
            bk::adapter::embed_window(x.io, g_.n_vocab, {bank.slots(embed_place(g_), m_.device_of(0)), x.tmp, E, E}, rows,
                                      {x.io + 2 * x.R, 1, bank.stride()}, stream_);
            bk::rms_norm_rows(x.tmp, m_.ones(), x.x, rows, E, g_.rms_eps, stream_);
        } else {
            embed_tokens(m_, x.io, rows, x.x, stream_);
        }
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        layers(x, m_.device_of(0), 0, m_.cut().end(0), rows, stream_, tree, dma_prefix, share);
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
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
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
        layers(x, m_.device_of(card), m_.cut().begin(card), m_.cut().end(card), rows, st, tree, dma_prefix, share);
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
        const auto e = cudaMemcpyAsync(cd.sh->io, staged_h_, (size_t) (adapted_ ? 3 : 2) * x_->R * 4, cudaMemcpyHostToDevice, cd.stream);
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
        key = {(uint64_t) rows, (uint64_t) adapted_};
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

bool Session::batch_forward_stage0(const model::BatchView& v, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int ch = pipe_chain_;
    SplitShared::PipeChain& pc = sp.pipe[ch];
    const core::OnDevice on0(m_.device_of(0));
    const cudaStream_t st0 = sp.stage0_stream;
    if (sh_->draft_done && cudaStreamWaitEvent(st0, sh_->draft_done, 0) != cudaSuccess) {
        err = "split stage 0 wait on drafter failed";
        return false;
    }
    view_ = &v;
    const int E = g_.n_embd;
    const int64_t n = (int64_t) pc.rows * E;
    Shared& x = *sh_;
    {
        bk::PdlScope pdl(true, true);
        embed_tokens(m_, pc.io0, pc.rows, x.x, st0);
        wg::norm_pack(x.x, m_.layer(0).attn_norm, g_.rms_eps, E, pc.rows, x.act, nullptr, st0);
        layers(x, m_.device_of(0), 0, m_.cut().end(0), pc.rows, st0, false, 0, nullptr, pc.io0 + x.R, pc.dacc, pc.tap.data(), pc.commit);
    }
    bk::copy_from_mapped(pc.into.x, x.x, n, st0);
    bk::copy_from_mapped(pc.into.act, static_cast<const float*>(x.act), n / 2, st0);
    view_ = nullptr;
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        err = std::string("split stage 0 launch: ") + cudaGetErrorString(e);
        return false;
    }
    if (cudaEventRecord(pc.stage0_done, st0) != cudaSuccess || cudaEventRecord(sp.stage0_idle, st0) != cudaSuccess) {
        err = "split stage 0 event record failed";
        return false;
    }
    return true;
}

bool Session::batch_forward_stage1(const model::BatchView& v, std::string& err) {
    SplitShared& sp = *sh_->split;
    const int ch = pipe_chain_;
    SplitShared::PipeChain& pc = sp.pipe[ch];
    SplitShared::Card& cd1 = sp.cards[1];
    const int E = g_.n_embd;
    const int64_t n = (int64_t) pc.rows * E;
    active_blog_ = pc.blog;
    pipe_active_ = true;

    // Card 1: copy staged token/position IDs, wait for card 0's hand-off, run layers [cut, n_layers).
    {
        const core::OnDevice on1(cd1.dev);
        const cudaStream_t st1 = cd1.stream;
        if (cudaMemcpyAsync(cd1.sh->io, pc.io_h, (size_t) 2 * sh_->R * 4, cudaMemcpyHostToDevice, st1) != cudaSuccess ||
            cudaStreamWaitEvent(st1, pc.stage0_done, 0) != cudaSuccess) {
            err = "split card 1 staging failed";
            return false;
        }
        view_ = &v;
        Shared& x = *cd1.sh;
        bk::copy_from_mapped(x.x, pc.into.x, n, st1);
        bk::copy_from_mapped(static_cast<float*>(x.act), pc.into.act, n / 2, st1);
        {
            bk::PdlScope pdl(true, true);
            layers(x, cd1.dev, m_.cut().begin(1), m_.cut().end(1), pc.rows, st1, false, 0, nullptr, nullptr, nullptr, pc.tap.data(),
                   pc.commit);
        }
        bk::copy_from_mapped(pc.ret, x.xn, n, st1);
        view_ = nullptr;
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            err = std::string("split card 1 launch: ") + cudaGetErrorString(e);
            return false;
        }
        if (cudaEventRecord(pc.card1_done, st1) != cudaSuccess) {
            err = "split card 1 event record failed";
            return false;
        }
    }

    // Card 0 stage 1 on dedicated head_stream with isolated scratch so stage 0 of the next microbatch can overlap.
    {
        const core::OnDevice on0(m_.device_of(0));
        const cudaStream_t hst = sp.head_stream;
        if (pc.commit && cudaMemcpyAsync(pc.cpos, pc.cpos_h, (size_t) pc.rows * 3 * 4, cudaMemcpyHostToDevice, hst) != cudaSuccess) {
            err = "split stage 1 drafter position copy failed";
            return false;
        }
        if (cudaStreamWaitEvent(hst, pc.card1_done, 0) != cudaSuccess) {
            err = "split stage 1 wait on card 1 failed";
            return false;
        }
        const bool any_tap = pc.commit && std::any_of(pc.tap.begin(), pc.tap.end(), [](const float* p) { return p != nullptr; });
        if (!pc.any_head && !pc.commit) return true;
        view_ = &v;
        if (any_tap) {
            for (int j = 0; j < kTaps; ++j)
                if (pc.tap[(size_t) j]) {
                    bk::copy_from_mapped(sp.head_xn, pc.tap[(size_t) j], n, hst);
                    bk::PdlScope pdl(m_.drafter().has_stq, true);
                    drafter_tap_into(j, sp.head_xn, pc.rows, sp.head_act, pc.dacc, sp.head_hraw, sp.head_ws, hst, &sp.head_stq);
                }
        }
        if (pc.head > 0) {
            bk::copy_from_mapped(sp.head_xn, pc.ret, (int64_t) pc.head * E, hst);
            bk::PdlScope pdl(true, true);
            wg::pack(sp.head_xn, E, E, pc.head, sp.head_act, hst);
            const Mat& hm = m_.head();
            Shared proxy;
            proxy.mx_in = sp.head_mx_in;
            proxy.mx_q = sp.head_mx_q;
            proxy.ws = sp.head_ws;
            product(proxy, hm, sp.head_hraw, hm.rows, pc.head, sp.head_act, hst);
            softcap_rows(sp.head_hraw, hm.rows, pc.head, g_.n_vocab, g_.out_mult, g_.softcap, pc.blog, hst);
        }
        if (pc.commit)
            batch_commit(v, pc.dacc, sp.head_act, sp.head_dk, sp.head_dv, pc.cpos, pc.io0, &sp.head_ws, &sp.head_stq);
        view_ = nullptr;
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
            err = std::string("split stage 1 launch: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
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
        if (tokens) sh_->prompt.chunk(tokens, n, pos0, caches_, stream_, false, m_.cut().end(0), adapter_, taps);
        else sh_->prompt.picture(pic, n, pos0, caches_, stream_, m_.cut().end(0), adapter_);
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
        p.forward(m_.cut().begin(c), m_.cut().end(c), n, pos0, pos, caches_, cd.stream, false, adapter_, taps, kv_only);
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
        sh_->prompt.chunk(tokens + n, next, pos0 + n, caches_, stream_, false, m_.cut().end(0), adapter_, next_taps);
    }
    split_check(cudaStreamWaitEvent(stream_, last.done, 0), "cudaStreamWaitEvent");
    if (next && taps && m_.has_drafter()) sh_->prompt.finish_taps(last.sh->prompt, last.dev, n, stream_);
}

}  // namespace basalt::models::museglimmer