// src/models/museglimmer/tensor_forward.cpp - two-card tensor-parallel execution (tensor.hpp): shared mapped-memory slab,
// decode and batch windows launched on both cards in step, and concurrent sharded prompt chunks.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/tp_rows10.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr size_t align128(size_t n) { return (n + 127) & ~(size_t) 127; }

/// Whether the driver queues launches and copies before a card gets them (WDDM): it is the driver that also pages.
bool driver_queues() {
    static const bool queues = platform::gpu_memory_pages();
    return queues;
}

/// One card's inbox: the flags it waits on, then the partial sums and the embedded rows the other card sends it.
struct InboxLayout {
    size_t flags = 0, sums = 0;
    size_t bcast_x = 0, bcast_act = 0;
    size_t total = 0;
};

InboxLayout inbox_layout(int tile_rows, int E) {
    InboxLayout L;
    size_t at = 0;
    const auto take = [&at](size_t bytes) {
        const size_t p = at;
        at += align128(bytes);
        return p;
    };
    const size_t rows = 2 * (size_t) tile_rows * (size_t) E;   // two generations of every row slot
    L.flags = take(2 * (size_t) tile_rows * sizeof(TpFlag));
    L.sums = take(rows * sizeof(float));
    L.bcast_x = take(rows * sizeof(float));
    L.bcast_act = take(rows * sizeof(uint16_t));
    L.total = at;
    return L;
}

}  // namespace

TensorShared::~TensorShared() {
    sync();
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        ahead[r].reset();
        for (PromptLane& a : lanes) {
            for (cudaEvent_t e : {a.packed[r], r == 0 ? a.committed : nullptr})
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : a.read[r]) cudaEventDestroy(e);
            for (cudaEvent_t e : a.sent[p2p ? r : 1 - r])
                if (e) cudaEventDestroy(e);
            for (auto& part : a.left[r])
                for (cudaEvent_t e : part)
                    if (e) cudaEventDestroy(e);
            for (cudaStream_t s : {a.copy[r], a.recv[r]})
                if (s) cudaStreamDestroy(s);
            if (a.stage[r]) cudaFreeHost(a.stage[r]);
        }
        if (ahead_stream[r]) cudaStreamDestroy(ahead_stream[r]);
        for (cudaEvent_t e : r == 0 ? std::array{head.packed, head.left, head.merged} : std::array{head.taken, head.done, cudaEvent_t{}})
            if (e) cudaEventDestroy(e);
        for (float* p : r == 0 ? std::array{head.parts, (float*) nullptr} : std::array{head.logits1, head.parts1})
            if (p) cudaFree(p);
        if (r == 0 && head.out) cudaStreamDestroy(head.out);
    }
    if (head.rows_h) cudaFreeHost(head.rows_h);
    if (head.parts_h) cudaFreeHost(head.parts_h);
    {
        const core::OnDevice on(devs[0]);
        if (gen_dev[0]) cudaFree(gen_dev[0]);
        if (inbox[0]) cudaFree(inbox[0]);
    }
    {
        const core::OnDevice on(devs[1]);
        sh1.reset();
        if (stream1) cudaStreamDestroy(stream1);
        if (gen_dev[1]) cudaFree(gen_dev[1]);
        if (inbox[1]) cudaFree(inbox[1]);
    }
    if (host_slab) cudaFreeHost(host_slab);
}

bool TensorShared::sync() const {
    if (!stream1) return true;
    bool ok = true;
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        if (ahead_stream[r]) ok &= cudaStreamSynchronize(ahead_stream[r]) == cudaSuccess;
        if (r == 1) ok &= cudaStreamSynchronize(stream1) == cudaSuccess;
        if (r == 0 && head.out) ok &= cudaStreamSynchronize(head.out) == cudaSuccess;
    }
    return ok;
}

bool TensorShared::init_lanes(const MuseGlimmerModel& m, std::string& err) {
    bool ok = true;
    const auto event = [&](cudaEvent_t& e) { ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    for (int r = 0; r < kTensorCards && ok; ++r) {
        const core::OnDevice on(devs[r]);
        ahead[r] = std::make_unique<PromptPath>();
        if (!ahead[r]->init(m, err)) {
            err = "CUDA" + std::to_string(devs[r]) + ": " + err;
            return false;
        }
        ok = ok && cudaStreamCreateWithFlags(&ahead_stream[r], cudaStreamNonBlocking) == cudaSuccess;
        for (PromptLane& a : lanes) {
            ok = ok && cudaStreamCreateWithFlags(&a.copy[r], cudaStreamNonBlocking) == cudaSuccess;
            event(a.packed[r]);
            for (cudaEvent_t& e : a.sent[p2p ? r : 1 - r]) event(e);   // on the card whose copy brings them in
            if (!p2p) {   // the main card also sends the embedded rows
                const size_t row = r == 0 ? (size_t) m.geo().n_embd * sizeof(float) : bk::tp_row10_bytes(m.geo().n_embd);
                ok = ok && cudaStreamCreateWithFlags(&a.recv[r], cudaStreamNonBlocking) == cudaSuccess &&
                     cudaHostAlloc(&a.stage[r], (size_t) m.geo().chunk * row, cudaHostAllocPortable) == cudaSuccess;
                for (auto& part : a.left[r])
                    for (cudaEvent_t& e : part) event(e);
            }
            a.read[r].assign((size_t) m.geo().n_layers, nullptr);
            for (cudaEvent_t& e : a.read[r]) event(e);
            if (r == 0) event(a.committed);
        }
        lanes[1].path[r] = ahead[r].get();
        lanes[1].stream[r] = ahead_stream[r];
    }
    if (!ok) {
        cudaGetLastError();
        err = "cannot create the prompt lanes' streams, events and page-locked memory";
        return false;
    }
    lanes[0].path[1] = &sh1->prompt;
    lanes[0].stream[1] = stream1;   // (the main card's: the reading session's)
    return true;
}

bool TensorShared::init_head(const MuseGlimmerModel& m, int rows, std::string& err) {
    const Geometry& g = m.geo();
    const int64_t r1 = m.draft_head1().rows;
    if (!m.has_drafter() || r1 == 0) return true;
    const int nc = bk::row_logprobs_chunks(g.n_vocab), c1 = nc - (int) ((m.head().rows - r1) / bk::kLogprobChunk);
    const size_t R = (size_t) std::max(rows, kBatchRows), part = (size_t) bk::logprob_part_floats(g.draft.top_k) * 4;
    bool ok = true;
    const auto event = [&](cudaEvent_t& e) { ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    const auto dev = [&](float*& p, size_t bytes) { ok = ok && cudaMalloc((void**) &p, bytes) == cudaSuccess; };
    {
        const core::OnDevice on(devs[1]);
        event(head.taken), event(head.done);
        dev(head.logits1, R * (size_t) r1 * 4), dev(head.parts1, R * (size_t) c1 * part);
    }
    const core::OnDevice on(devs[0]);
    event(head.packed), event(head.left), event(head.merged);
    dev(head.parts, R * (size_t) nc * part);
    ok = ok && cudaStreamCreateWithFlags(&head.out, cudaStreamNonBlocking) == cudaSuccess &&
         cudaHostAlloc((void**) &head.rows_h, R * (size_t) g.n_embd * 2, cudaHostAllocPortable) == cudaSuccess &&
         cudaHostAlloc((void**) &head.parts_h, R * (size_t) c1 * part, cudaHostAllocPortable) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        err = "out of memory for the drafts' head on two cards";
    }
    return ok;
}

// The slower link's speed, for the pace of the rows that cross beside a running product (TpEarly): both cards copy out and in at
// once, as an exchange does. A few ms.
bool TensorShared::time_links(std::string& err) {
    constexpr size_t kBytes = 8u << 20;
    bool ok = true;
    for (int r = 0; r < kTensorCards && ok; ++r) {
        const core::OnDevice on(devs[r]);
        void *dev = nullptr, *host = nullptr;
        cudaStream_t st[2] = {};
        ok = cudaMalloc(&dev, 2 * kBytes) == cudaSuccess && cudaMallocHost(&host, 2 * kBytes) == cudaSuccess;
        for (cudaStream_t& s : st) ok = ok && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
        double best = 1e9;
        for (int i = 0; i < 4 && ok; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            ok = cudaMemcpyAsync(host, dev, kBytes, cudaMemcpyDeviceToHost, st[0]) == cudaSuccess &&
                 cudaMemcpyAsync((char*) dev + kBytes, (char*) host + kBytes, kBytes, cudaMemcpyHostToDevice, st[1]) == cudaSuccess &&
                 cudaStreamSynchronize(st[0]) == cudaSuccess && cudaStreamSynchronize(st[1]) == cudaSuccess;
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        int khz = 0;
        ok = ok && cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, devs[r]) == cudaSuccess;
        if (ok) link_clocks = std::max(link_clocks, best * khz * 1e3 / (double) kBytes);
        for (cudaStream_t s : st)
            if (s) cudaStreamDestroy(s);
        if (host) cudaFreeHost(host);
        if (dev) cudaFree(dev);
    }
    if (!ok) {
        cudaGetLastError();
        err = "cannot time the cards' links";
    }
    return ok;
}

bool TensorShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    devs[0] = m.device_of(0);
    devs[1] = m.device_of(1);
    const int E = m.geo().n_embd;
    const int tile = std::max(rows, kBatchRows);

    {
        const core::OnDevice on(devs[1]);
        if (cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(devs[1]);
            return false;
        }
        sh1 = std::make_unique<Shared>();
        if (!sh1->init(m, rows, Shared::Role::Later, err) || !sh1->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(devs[1]) + ": " + err;
            return false;
        }
    }

    const InboxLayout L = inbox_layout(tile, E);
    p2p = core::can_access_peer(devs[0], devs[1]) && core::can_access_peer(devs[1], devs[0]);
    constexpr size_t kErrBytes = 128;
    if (cudaHostAlloc(&host_slab, kErrBytes + (p2p ? 0 : 2 * L.total), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        err = "out of page-locked memory for tensor-parallel exchange";
        return false;
    }
    std::memset(host_slab, 0, kErrBytes + (p2p ? 0 : 2 * L.total));
    err_host = static_cast<uint32_t*>(host_slab);
    if (p2p) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(devs[r]);
            if (cudaMalloc(&inbox[r], L.total) != cudaSuccess || cudaMemset(inbox[r], 0, L.total) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                cudaGetLastError();
                err = "out of device memory for tensor-parallel exchange on CUDA" + std::to_string(devs[r]);
                return false;
            }
        }
    }

    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        void* d_base_v = nullptr;
        if (cudaHostGetDevicePointer(&d_base_v, host_slab, 0) != cudaSuccess) {
            cudaGetLastError();
            err = "tensor-parallel slab is not mapped on CUDA" + std::to_string(devs[r]);
            return false;
        }
        const size_t counters = (size_t) tile * sizeof(uint64_t) + (size_t) (E + 127) / 128 * sizeof(uint32_t);
        if (cudaMalloc(&gen_dev[r], counters) != cudaSuccess || cudaMemset(gen_dev[r], 0, counters) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for tensor-parallel counters on CUDA" + std::to_string(devs[r]);
            return false;
        }
        uint8_t* db = static_cast<uint8_t*>(d_base_v);
        const auto inbox_of = [&](int c) { return p2p ? static_cast<uint8_t*>(inbox[c]) : db + kErrBytes + (size_t) c * L.total; };
        uint8_t* const mine = inbox_of(r);
        uint8_t* const peer = inbox_of(1 - r);
        TpLink& dl = decode_link[r];
        dl.tx = reinterpret_cast<float*>(peer + L.sums);
        dl.rx = reinterpret_cast<const float*>(mine + L.sums);
        dl.bcast_x = reinterpret_cast<float*>(inbox_of(1) + L.bcast_x);
        dl.bcast_act = reinterpret_cast<uint16_t*>(inbox_of(1) + L.bcast_act);
        dl.my_flags = reinterpret_cast<TpFlag*>(peer + L.flags);
        dl.peer_flags = reinterpret_cast<const TpFlag*>(mine + L.flags);
        dl.gen = gen_dev[r];
        ready[r] = reinterpret_cast<uint32_t*>(gen_dev[r] + tile);
        dl.err_flag = reinterpret_cast<uint32_t*>(db);
        dl.tile_rows = tile;
    }
    if (!p2p && !time_links(err)) return false;
    basalt::log::info("basalt museglimmer", "gpu-mode tensor: CUDA%d and CUDA%d link over %s", devs[0], devs[1],
                      p2p ? "P2P" : "host memory");
    return init_head(m, tile, err) && init_lanes(m, err);
}

void TensorShared::send(PromptLane& a, int r, int part, void* dst, const void* src, size_t at, size_t bytes) const {
    const auto ck = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("the cards' exchange: ") + cudaGetErrorString(e));
    };
    const core::OnDevice on(devs[r]);
    if (p2p) {
        for (cudaEvent_t e : a.packed) ck(cudaStreamWaitEvent(a.copy[r], e, 0));
        ck(cudaMemcpyPeerAsync(dst, devs[1 - r], src, devs[r], bytes, a.copy[r]));
        ck(cudaEventRecord(a.sent[r][part], a.copy[r]));
        return;
    }
    // with small pieces the way in starts earlier but there are more copies: they pay only where the driver queues launches
    const size_t least = driver_queues() ? PromptLane::kQueuedPieceBytes : PromptLane::kPieceBytes;
    const size_t piece = std::max(least, align128((bytes + PromptLane::kPieces - 1) / PromptLane::kPieces));
    ck(cudaStreamWaitEvent(a.copy[r], a.sent[r][part], 0));   // the part before has been read out of the page-locked memory
    ck(cudaStreamWaitEvent(a.copy[r], a.packed[r], 0));
    const core::OnDevice other(devs[1 - r]);
    ck(cudaStreamWaitEvent(a.recv[1 - r], a.packed[1 - r], 0));
    uint8_t* const host = static_cast<uint8_t*>(a.stage[r]) + at;
    for (size_t b = 0, i = 0; b < bytes; b += piece, ++i) {
        const size_t n = std::min(piece, bytes - b);
        const cudaEvent_t left = a.left[r][part][b + n < bytes ? i : PromptLane::kPieces - 1];   // the last piece's: wait_left's
        {
            const core::OnDevice out(devs[r]);
            ck(cudaMemcpyAsync(host + b, static_cast<const uint8_t*>(src) + b, n, cudaMemcpyDeviceToHost, a.copy[r]));
            ck(cudaEventRecord(left, a.copy[r]));
        }
        ck(cudaStreamWaitEvent(a.recv[1 - r], left, 0));
        ck(cudaMemcpyAsync(static_cast<uint8_t*>(dst) + b, host + b, n, cudaMemcpyHostToDevice, a.recv[1 - r]));
    }
    ck(cudaEventRecord(a.sent[r][part], a.recv[1 - r]));
}

void TensorShared::wait_left(PromptLane& a, int r, int part) const {
    cudaStreamWaitEvent(a.stream[r], p2p ? a.sent[r][part] : a.left[r][part][PromptLane::kPieces - 1], 0);
}

void TensorShared::arrive(PromptLane& a, int part) const {
    for (int r = 0; r < kTensorCards; ++r) {
        const core::OnDevice on(devs[r]);
        wait_left(a, r, part);
        cudaStreamWaitEvent(a.stream[r], a.sent[1 - r][part], 0);
    }
}

bool Session::tensor_init(std::string& err) {
    if (sh_->tensor) return true;
    auto ts = std::make_unique<TensorShared>();
    if (!ts->init(m_, sh_->R, err)) return false;
    sh_->tensor = std::move(ts);
    return true;
}

bool Session::tensor_sync() const { return !sh_ || !sh_->tensor || sh_->tensor->sync(); }

bool Session::cards_met() const {
    if (!sh_ || !sh_->tensor || *sh_->tensor->err_host == 0) return true;
    basalt::log::error("basalt museglimmer", "tensor: a card waited in vain for the other one's half: the window's rows are dropped");
    return false;
}

bool Session::settled() { return core::window_sync::host_sync(stream_) == cudaSuccess && cards_met(); }

KvSegs Session::kv_segs_rank(int l, int rank) const {
    if (rank == 0) return kv_segs(l);
    KvSegs s;
    if (!view_) {
        s.c[0] = tensor_caches_[(size_t) l];
        return s;
    }
    s.at = view_->w.device_segs();
    for (int i = 0; i < view_->n; ++i) s.c[i] = static_cast<const Session*>(view_->ss[i])->tensor_caches_[(size_t) l];
    return s;
}

void Session::tensor_begin(int rank, int rows) {
    TensorShared& ts = *sh_->tensor;
    const int E = g_.n_embd;
    if (rank != 0) return tp_broadcast_recv(ts.sh1->x, ts.sh1->act, rows, E, ts.decode_link[1], ts.stream1);
    Shared& x = *x_;
    const Mat& em = m_.embedding();
    embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
    wg::norm_pack(x.x, m_.layer(0, 0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
    tp_broadcast_send(x.x, x.act, rows, E, ts.decode_link[0], stream_);
}

void Session::tensor_layer(int l, int rank, int rows, bool tree) {
    TensorShared& ts = *sh_->tensor;
    Shared& x = rank == 0 ? *x_ : *ts.sh1;
    const cudaStream_t st = rank == 0 ? stream_ : ts.stream1;
    const TpLink& link = ts.decode_link[rank];
    const int E = g_.n_embd;
    const int64_t qd = (int64_t) (g_.n_head / 2) * g_.hd;
    const int64_t kd = (int64_t) (g_.n_kv / 2) * g_.hd;
    const int64_t QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    constexpr int64_t kWarmKeys = 8192;

    // a product of this card's half of a matrix, in whole rounds: half a matrix has few tiles for the card's blocks
    const auto half = [&](const Mat& m, float* y, int64_t ld_y) {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4, c.rounds = true;
        c.K = m.K;
        c.m[0] = {m.w, m.rows, m.scale, y, ld_y};
        return c;
    };
    // a sublayer's last product, whose partial sums start to cross while it runs
    const auto last = [&](const Mat& m, float* y, const void* act) {
        wg::Call c = half(m, y, E);
        c.ready = ts.ready[rank], c.ready_seq = ++ts.ready_seq[rank];
        wg::gemm(c, act, rows, x.ws, st);
        const int values = (int) (wg::early_rows(c) / 256 * 256);
        return TpEarly{c.ready, c.ready_seq, values, (int) (ts.link_clocks * (double) bk::tp_row10_bytes(values))};
    };

    const LayerWeights& w = m_.layer(l, rank);
    const LayerShape& s = w.sh;
    wg::gemm(half(w.qgkv, x.qg, QG), x.act, rows, x.ws, st);
    Prep p;
    p.q = x.qg, p.k = x.qg + 2 * qd, p.v = x.qg + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG;
    p.pos = pos;
    p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
    p.sh = s;
    p.kv_type = m_.layer_kv_type(l);
    p.q_out = x.qp;
    p.kv = kv_segs_rank(l, rank);
    p.tree = tree ? x.tree : nullptr;
    p.warm_keys = kWarmKeys;
    attn_prep(p, rows, st);

    Attn a;
    a.q = x.qp, a.pos = pos, a.gate = x.qg + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m_.layer_kv_type(l);
    a.kv = p.kv;
    a.max_keys = s.window > 0 ? s.window : std::max<int64_t>(1024, m_.context());
    a.scratch = x.attn_scr;
    a.act = x.act;
    a.tree = p.tree;
    attn_rows(a, qd, rows, st);

    const TpEarly o = last(w.o, x.tmp, x.act);
    tp_allreduce_add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, link, st, o);

    {
        wg::Call c;
        c.fmt = wg::Format::Nvfp4, c.rounds = true;
        c.K = E;
        c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, w.gate.rows};
        c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, w.up.rows};
        c.n = 2;
        c.epi = wg::Epilogue::SwiGLU;
        c.act_out = x.act_h;
        wg::gemm(c, x.act, rows, x.ws, st);
    }
    const TpEarly down = last(w.down, x.mlp, x.act_h);

    FfnEnd fe;
    fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
    if (l + 1 < g_.n_layers) {
        fe.next_w = m_.layer(l + 1, rank).attn_norm;
        fe.act = x.act;
    } else if (rank == 0) {
        fe.next_w = m_.output_norm();
        fe.xn = x.xn;
    }
    tp_allreduce_ffn_end(fe, rows, E, link, st, down);

    for (int j = 0; rank == 0 && j < kTaps; ++j)
        if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);
}

void Session::tensor_head(int rows, int head, float* logits) {
    if (head <= 0) return;
    Shared& x = *x_;
    const int E = g_.n_embd;
    wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
    const Mat& hm = m_.head();
    product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
}

// The drafts' head over `rows` packed bf16 rows on both cards, into ts.head.parts: each card's product and its rows' chunks,
// card 1's crossing through page-locked memory while card 0 runs its own. The rows' logits are read nowhere else.
void Session::tensor_draft_head(const void* packed, int rows, float* logits, cudaStream_t s) {
    TensorShared& ts = *sh_->tensor;
    DraftHead& h = ts.head;
    const Mat &hm = m_.head(), &h1 = m_.draft_head1();
    const int V = g_.n_vocab, top = m_.drafter().g.top_k, nc = bk::row_logprobs_chunks(V), pf = bk::logprob_part_floats(top);
    const int64_t r0 = hm.rows - h1.rows;
    const int c0 = (int) (r0 / bk::kLogprobChunk), c1 = nc - c0;
    const size_t in = (size_t) rows * g_.n_embd * 2, back = (size_t) c1 * pf * 4;
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = g_.n_embd;
    cudaEventRecord(h.packed, s);
    cudaStreamWaitEvent(h.out, h.packed, 0);
    cudaStreamWaitEvent(h.out, h.taken, 0);   // (a pass before this one has read the page-locked rows)
    cudaMemcpyAsync(h.rows_h, packed, in, cudaMemcpyDeviceToHost, h.out);
    cudaEventRecord(h.left, h.out);
    {
        const core::OnDevice on(ts.devs[1]);
        const cudaStream_t s1 = ts.stream1;
        cudaStreamWaitEvent(s1, h.left, 0);
        cudaMemcpyAsync(ts.sh1->act, h.rows_h, in, cudaMemcpyHostToDevice, s1);
        cudaEventRecord(h.taken, s1);
        c.m[0] = {h1.w, h1.rows, h1.scale, h.logits1, h1.rows};
        {
            const bk::PdlScope pdl(true, true);
            wg::gemm(c, ts.sh1->act, rows, ts.sh1->ws, s1);
        }
        bk::row_logprob_parts(h.logits1, rows, V, c0, c1, top, h.parts1, c1, s1, h1.rows);
        cudaStreamWaitEvent(s1, h.merged, 0);
        cudaMemcpyAsync(h.parts_h, h.parts1, (size_t) rows * back, cudaMemcpyDeviceToHost, s1);
        cudaEventRecord(h.done, s1);
    }
    c.m[0] = {hm.w, r0, hm.scale, logits, r0, hm.w + bk::nvfp4p::scale_offset(hm.rows, hm.K)};
    wg::gemm(c, packed, rows, sh_->ws, s);
    bk::row_logprob_parts(logits, rows, V, 0, c0, top, h.parts, nc, s, r0);
    cudaStreamWaitEvent(s, h.done, 0);
    cudaMemcpy2DAsync(h.parts + (size_t) c0 * pf, (size_t) nc * pf * 4, h.parts_h, back, back, (size_t) rows, cudaMemcpyHostToDevice, s);
    cudaEventRecord(h.merged, s);
}

// A window on both cards, launched a layer on each at a time: the cards start while the rest goes out, where a graph holds a
// window up for its launch (1.4 ms here) and a batch's new composition for its capture (6 ms). A kernel's first launch may
// wait for its card, and the card for the other one's kernel, which is not out yet: the first window of a set of kernels is
// captured once and the graph dropped, which loads them with both cards idle. `shape` names a solo window's kernels, a batch
// window's follow from its rows.
// Where the driver queues launches (WDDM), one costs more than a graph holds the window up: there a solo window keeps its
// graphs, one a card, and is replayed.
// `tree`: a tree window (tree_window), whose key tables forward staged in tree_h_ and on the main card; the other card gets
// its own copy.
bool Session::tensor_window(int rows, int head, float* logits, uint64_t shape, std::string& err, bool tree) {
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) {
        err = "tensor-parallel peer synchronization timed out";
        return false;
    }
    {
        const core::OnDevice on(ts.devs[1]);
        cudaMemcpyAsync(ts.sh1->io, staged_h_, (size_t) 2 * x_->R * 4, cudaMemcpyHostToDevice, ts.stream1);
        if (tree)
            cudaMemcpyAsync(ts.sh1->tree, tree_h_, (size_t) kRows * (kTreeSlots + 1) * 4, cudaMemcpyHostToDevice, ts.stream1);
    }
    const auto run = [&](int r, bool first, auto&& f) {
        const core::OnDevice on(ts.devs[r]);
        const bk::PdlScope pdl(true, first);
        f(r);
    };
    const bool replay = driver_queues() && !view_;
    auto kept = tensor_graphs_.find(shape);
    if (replay ? kept == tensor_graphs_.end()
               : ts.loaded.insert(view_ ? 1ull << 63 | (uint64_t) rows : shape).second) {   // kernels no window has run
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync()) {
            err = "a card's stream failed before a window of new kernels";
            return false;
        }
        std::vector<core::CapturedGraph> graphs(kTensorCards);
        for (int r = kTensorCards - 1; r >= 0; --r) {
            const core::OnDevice on(ts.devs[r]);
            const cudaStream_t st = r == 0 ? stream_ : ts.stream1;
            core::CapturedGraph& load = graphs[(size_t) r];
            if (!load.begin(st, err)) return false;
            if (replay) {   // a replay has the marks it was captured with: they count from 1 again, over cleared ones
                ts.ready_seq[r] = 0;
                cudaMemsetAsync(ts.ready[r], 0, (size_t) (g_.n_embd + 127) / 128 * sizeof(uint32_t), st);
            }
            run(r, true, [&](int) { tensor_begin(r, rows); });
            run(r, false, [&](int) {
                for (int l = 0; l < g_.n_layers; ++l) tensor_layer(l, r, rows, tree);
                if (r == 0) tensor_head(rows, head, logits);
            });
            if (!load.end(st, err)) return false;
        }
        if (replay) kept = tensor_graphs_.emplace(shape, std::move(graphs)).first;
    }
    if (replay) {
        for (int r = kTensorCards - 1; r >= 0; --r) {
            const core::OnDevice on(ts.devs[r]);
            if (!kept->second[(size_t) r].launch(r == 0 ? stream_ : ts.stream1, err)) return false;
        }
        return check(err);
    }
    for (int r = kTensorCards - 1; r >= 0; --r) run(r, true, [&](int) { tensor_begin(r, rows); });
    for (int l = 0; l < g_.n_layers; ++l)
        for (int r = kTensorCards - 1; r >= 0; --r) run(r, false, [&](int) { tensor_layer(l, r, rows, tree); });
    run(0, false, [&](int) { tensor_head(rows, head, logits); });
    return check(err);
}

// One chunk on lane `k`, queued: both cards run every sublayer on their half. The attention's output crosses as the NVFP4 rows
// its last product reads, a sixth of a partial sum's bytes, and both cards run that product over all the heads; the MLP's
// partial sums cross packed. The chunk before it on the other lane has written and read a layer's cells before this one writes
// them (PromptLane::read), so two chunks can be in flight.
void Session::tensor_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0, int k, bool drafted, bool kv_only) {
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) throw std::runtime_error("tensor-parallel peer synchronization timed out");
    PromptLane& a = ts.lanes[k];
    const PromptLane& before = ts.lanes[1 - k];
    if (k == 0) a.path[0] = &sh_->prompt, a.stream[0] = stream_;
    const int E = g_.n_embd;
    const int32_t* pos[kTensorCards] = {};
    {
        const core::OnDevice on(ts.devs[0]);
        pos[0] = tokens ? a.path[0]->tensor_embed(tokens, n, pos0, a.stream[0]) : a.path[0]->tensor_picture(pic, n, pos0, a.stream[0]);
        cudaEventRecord(a.packed[0], a.stream[0]);
        a.path[0]->tensor_attn_input(0, 0, n, a.stream[0]);
    }
    {
        const core::OnDevice on(ts.devs[1]);
        pos[1] = a.path[1]->positions(n, pos0, a.stream[1]);
        cudaEventRecord(a.packed[1], a.stream[1]);
    }
    ts.send(a, 0, 0, a.path[1]->x_rows(), a.path[0]->x_rows(), 0, (size_t) n * E * 4);
    {
        const core::OnDevice on(ts.devs[1]);
        cudaStreamWaitEvent(a.stream[1], a.sent[0][0], 0);
        a.path[1]->tensor_attn_input(0, 1, n, a.stream[1]);
    }
    ts.wait_left(a, 0, 0);   // the main card's rows change from the first sum on
    const auto each = [&](auto&& f) {
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(ts.devs[r]);
            f(r, *a.path[r], a.stream[r]);
        }
    };
    // A part of both cards' rows for each other, `at` bytes into their outboxes, once both have computed it.
    const auto cross = [&](bool attn, int part, size_t at, size_t bytes) {
        each([&](int r, PromptPath&, cudaStream_t st) { cudaEventRecord(a.packed[r], st); });
        for (int r = 0; r < kTensorCards; ++r)
            ts.send(a, r, part, a.path[1 - r]->inbox(attn) + at, a.path[r]->outbox(attn) + at, at, bytes);
    };
    constexpr int kTile = 256;   // tokens of a product's tile
    const int part = (n + PromptLane::kParts * kTile - 1) / (PromptLane::kParts * kTile) * kTile;
    const size_t row = bk::tp_row10_bytes(E);
    drafted = drafted && ds_;   // a picture's rows are the drafter's context too
    for (int l = 0; l < g_.n_layers; ++l) {
        const bool ends = kv_only && l + 1 == g_.n_layers && !(drafted && tap_after(l));   // the layer's rows have no reader
        for (int r = 0; r < kTensorCards; ++r) {
            const core::OnDevice on(ts.devs[r]);
            a.path[r]->tensor_attn(l, r, n, pos0, pos[r], (r == 0 ? caches_ : tensor_caches_)[(size_t) l], before.read[r][(size_t) l],
                                   a.read[r][(size_t) l], ends, a.stream[r]);
        }
        if (ends) break;
        cross(true, 0, 0, a.path[0]->outbox_bytes(true, n));
        ts.arrive(a, 0);
        each([&](int r, PromptPath& p, cudaStream_t st) { p.tensor_attn_sum(l, r, n, st); });
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {   // a part crosses while the next one computes
            const int m = std::min(part, n - r0);
            each([&](int r, PromptPath& p, cudaStream_t st) { p.tensor_mlp(l, r, r0, m, st); });
            cross(false, i, (size_t) r0 * row, (size_t) m * row);
        }
        for (int r0 = 0, i = 0; r0 < n; r0 += part, ++i) {
            ts.arrive(a, i);
            each([&](int r, PromptPath& p, cudaStream_t st) { p.tensor_mlp_sum(l, r, r0, std::min(part, n - r0), st); });
        }
        if (l + 1 < g_.n_layers) each([&](int r, PromptPath& p, cudaStream_t st) { p.tensor_attn_input(l + 1, r, n, st); });
        const core::OnDevice on(ts.devs[0]);
        for (int j = 0; drafted && j < kTaps; ++j)
            if (kTapLayers[j] == l) a.path[0]->drafter_tap(j, a.path[0]->x_rows(), n, a.stream[0]);
    }
    if (!drafted) return;
    const core::OnDevice on(ts.devs[0]);
    cudaStreamWaitEvent(a.stream[0], before.committed, 0);
    a.path[0]->draft_commit(*ds_, n, pos0, a.stream[0]);
    cudaEventRecord(a.committed, a.stream[0]);
}

// The prompt-path pieces of a read from row t0 on, two in flight unless decode windows run beside or between them. Returns the
// rows read: fewer after a stop, which starts no further chunk. After an exception the caller drains both cards.
int Session::tensor_read(const model::PrefillRequest& r, int t0) {
    TensorShared& ts = *sh_->tensor;
    const auto finish = [&](int k, int& rows, int& done) {   // lane k's chunk is in
        if (rows == 0) return;
        for (int c = 0; c < kTensorCards; ++c) {
            const core::OnDevice on(ts.devs[c]);
            if (cudaStreamSynchronize(ts.lanes[k].stream[c]) != cudaSuccess) throw std::runtime_error("a card's stream failed");
        }
        hist_.insert(hist_.end(), r.tokens + done, r.tokens + done + rows);
        done += rows;
        rows = 0;
        if (r.progress) r.progress(done);
    };
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync()) throw std::runtime_error("a card's stream failed before the prompt");
    const bool two = !r.beside && !r.between;
    const int64_t end = r.pos + r.n_tokens + std::max<int64_t>(r.rows_after, 0);
    const int grid = prompt_grid(m_.pack(), m_.cut(), m_.flags().prompt_cache_every);
    int rows[2] = {}, done = t0, k = 0;
    for (int t = t0; t < r.n_tokens;) {
        const int64_t at = r.pos + t;
        const int n = (int) std::min<int64_t>(r.n_tokens - t, (at / grid + 1) * grid - at);
        if ((at + n - 1) % grid < kRows) break;   // decode windows read it
        finish(k, rows[k], done);
        if (t > t0 && r.stop && r.stop()) break;
        const bool drafted = ds_ && draft_reaches(*ds_, at, n, end);
        tensor_prompt(r.tokens + t, nullptr, n, at, k, drafted, at + n < end);
        if (ds_ && !drafted) note_skip(*ds_, at, n);
        rows[k] = n;
        t += n;
        if (two) k ^= 1;
        else finish(k, rows[k], done);
    }
    finish(k, rows[k], done);   // the older one first
    finish(k ^ 1, rows[k ^ 1], done);
    return done - t0;
}

}  // namespace basalt::models::museglimmer
