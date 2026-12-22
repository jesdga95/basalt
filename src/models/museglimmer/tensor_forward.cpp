// src/models/museglimmer/tensor_forward.cpp - two-card tensor-parallel execution (tensor.hpp): shared mapped-memory slab,
// per-card CUDA graphs for decode and batch windows, and concurrent sharded prompt chunks.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr size_t align128(size_t n) { return (n + 127) & ~(size_t) 127; }

/// One card's inbox: the flags it waits on, then the partial sums and the embedded rows the other card sends it.
struct InboxLayout {
    size_t dec_flags = 0, prm_flags = 0;
    size_t dec_buf = 0, prm_buf = 0;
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
    L.dec_flags = take((size_t) tile_rows * sizeof(TpFlag));
    L.prm_flags = take((size_t) tile_rows * sizeof(TpFlag));
    L.dec_buf = take(rows * sizeof(float));
    L.prm_buf = take(rows * sizeof(uint16_t));
    L.bcast_x = take(rows * sizeof(float));
    L.bcast_act = take(rows * sizeof(uint16_t));
    L.total = at;
    return L;
}

}  // namespace

TensorShared::~TensorShared() {
    sync();
    batch.clear();
    {
        const core::OnDevice on(devs[0]);
        if (ev0) cudaEventDestroy(ev0);
        if (gen_dev[0]) cudaFree(gen_dev[0]);
        if (pgen_dev[0]) cudaFree(pgen_dev[0]);
        if (inbox[0]) cudaFree(inbox[0]);
    }
    {
        const core::OnDevice on(devs[1]);
        sh1.reset();
        if (ev1) cudaEventDestroy(ev1);
        if (stream1) cudaStreamDestroy(stream1);
        if (gen_dev[1]) cudaFree(gen_dev[1]);
        if (pgen_dev[1]) cudaFree(pgen_dev[1]);
        if (inbox[1]) cudaFree(inbox[1]);
    }
    if (host_slab) cudaFreeHost(host_slab);
}

bool TensorShared::sync() const {
    if (!stream1) return true;
    const core::OnDevice on(devs[1]);
    return cudaStreamSynchronize(stream1) == cudaSuccess;
}

bool TensorShared::init(const MuseGlimmerModel& m, int rows, std::string& err) {
    devs[0] = m.device_of(0);
    devs[1] = m.device_of(1);
    const int E = m.geo().n_embd;
    const int tile = std::max(rows, kBatchRows);

    {
        const core::OnDevice on(devs[0]);
        if (cudaEventCreateWithFlags(&ev0, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create an event on CUDA" + std::to_string(devs[0]);
            return false;
        }
    }
    {
        const core::OnDevice on(devs[1]);
        if (cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev1, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            err = "cannot create a stream on CUDA" + std::to_string(devs[1]);
            return false;
        }
        sh1 = std::make_unique<Shared>();
        if (!sh1->init(m, rows, false, err, false) || !sh1->prompt.init(m, err)) {
            err = "CUDA" + std::to_string(devs[1]) + ": " + err;
            return false;
        }
    }

    const InboxLayout L = inbox_layout(tile, E);
    int fwd = 0, back = 0;   // (tensor_open enabled the pair)
    const bool p2p = cudaDeviceCanAccessPeer(&fwd, devs[0], devs[1]) == cudaSuccess &&
                     cudaDeviceCanAccessPeer(&back, devs[1], devs[0]) == cudaSuccess && fwd && back;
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
        if (cudaMalloc(&gen_dev[r], (size_t) tile * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&pgen_dev[r], (size_t) tile * sizeof(uint64_t)) != cudaSuccess ||
            cudaMemset(gen_dev[r], 0, (size_t) tile * sizeof(uint64_t)) != cudaSuccess ||
            cudaMemset(pgen_dev[r], 0, (size_t) tile * sizeof(uint64_t)) != cudaSuccess) {
            cudaGetLastError();
            err = "out of device memory for tensor-parallel counters on CUDA" + std::to_string(devs[r]);
            return false;
        }
        uint8_t* db = static_cast<uint8_t*>(d_base_v);
        const auto inbox_of = [&](int c) { return p2p ? static_cast<uint8_t*>(inbox[c]) : db + kErrBytes + (size_t) c * L.total; };
        uint8_t* const mine = inbox_of(r);
        uint8_t* const peer = inbox_of(1 - r);
        TpLink& dl = decode_link[r];
        dl.tx = reinterpret_cast<float*>(peer + L.dec_buf);
        dl.rx = reinterpret_cast<const float*>(mine + L.dec_buf);
        dl.bcast_x = reinterpret_cast<float*>(inbox_of(1) + L.bcast_x);
        dl.bcast_act = reinterpret_cast<uint16_t*>(inbox_of(1) + L.bcast_act);
        dl.my_flags = reinterpret_cast<TpFlag*>(peer + L.dec_flags);
        dl.peer_flags = reinterpret_cast<const TpFlag*>(mine + L.dec_flags);
        dl.gen = gen_dev[r];
        dl.err_flag = reinterpret_cast<uint32_t*>(db);
        dl.tile_rows = tile;

        TpLink& pl = prompt_link[r];
        pl.tx = reinterpret_cast<float*>(peer + L.prm_buf);
        pl.rx = reinterpret_cast<const float*>(mine + L.prm_buf);
        pl.bcast_x = nullptr;
        pl.bcast_act = nullptr;
        pl.my_flags = reinterpret_cast<TpFlag*>(peer + L.prm_flags);
        pl.peer_flags = reinterpret_cast<const TpFlag*>(mine + L.prm_flags);
        pl.gen = pgen_dev[r];
        pl.err_flag = reinterpret_cast<uint32_t*>(db);
        pl.tile_rows = tile;
        pl.bf16_exchange = true;
    }
    basalt::log::info("basalt museglimmer", "gpu-mode tensor: CUDA%d and CUDA%d link over %s", devs[0], devs[1],
                      p2p ? "P2P" : "host memory");
    return true;
}

bool Session::tensor_init(std::string& err) {
    if (sh_->tensor) return true;
    auto ts = std::make_unique<TensorShared>();
    if (!ts->init(m_, sh_->R, err)) return false;
    sh_->tensor = std::move(ts);
    return true;
}

bool Session::tensor_sync() const { return !sh_ || !sh_->tensor || sh_->tensor->sync(); }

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

void Session::tensor_layers(Shared& x, int rank, int rows, int64_t full_keys, cudaStream_t st, bool tree) {
    const int E = g_.n_embd;
    const int n_head = g_.n_head / 2;
    const int n_kv = g_.n_kv / 2;
    const int64_t qd = (int64_t) n_head * g_.hd;
    const int64_t kd = (int64_t) n_kv * g_.hd;
    const int64_t QG = 2 * qd + 2 * kd;
    const int32_t* pos = x.io + x.R;
    const TpLink& link = sh_->tensor->decode_link[rank];
    constexpr int64_t kWarmKeys = 8192;

    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l, rank);
        const LayerShape& s = w.sh;
        product(x, w.qgkv, x.qg, QG, rows, x.act, st);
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
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;
        a.tree = p.tree;
        attn_rows(a, qd, rows, st);

        product(x, w.o, x.tmp, E, rows, x.act, st);
        tp_allreduce_add_norm_pack(x.x, x.tmp, w.post_attn, g_.post_eps, w.ffn_norm, g_.rms_eps, x.act, rows, E, link, st);

        {
            wg::Call c;
            c.fmt = wg::Format::Nvfp4;
            c.K = E;
            c.m[0] = {w.gate.w, w.gate.rows, w.gate.scale, nullptr, w.gate.rows};
            c.m[1] = {w.up.w, w.up.rows, w.up.scale, nullptr, w.up.rows};
            c.n = 2;
            c.epi = wg::Epilogue::SwiGLU;
            c.act_out = x.act_h;
            wg::gemm(c, x.act, rows, x.ws, st);
        }
        product(x, w.down, x.mlp, E, rows, x.act_h, st);

        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        if (l + 1 < g_.n_layers) {
            fe.next_w = m_.layer(l + 1, rank).attn_norm;
            fe.act = x.act;
        } else if (rank == 0) {
            fe.next_w = m_.output_norm();
            fe.xn = x.xn;
        }
        tp_allreduce_ffn_end(fe, rows, E, link, st);

        if (rank == 0) {
            for (int j = 0; j < kTaps; ++j)
                if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);
        }
    }
}

void Session::tensor_rank_body(int rank, int rows, int head, int64_t full_keys, float* logits, bool tree) {
    TensorShared& ts = *sh_->tensor;
    const int E = g_.n_embd;
    bk::PdlScope pdl(true, true);
    if (rank == 0) {
        Shared& x = *x_;
        const Mat& em = m_.embedding();
        embed_rows(em.w, em.scale, em.rows, x.io, rows, E, g_.rms_eps, x.x, stream_);
        wg::norm_pack(x.x, m_.layer(0, 0).attn_norm, g_.rms_eps, E, rows, x.act, nullptr, stream_);
        tp_broadcast_send(x.x, x.act, rows, E, ts.decode_link[0], stream_);
        tensor_layers(x, 0, rows, full_keys, stream_, tree);
        if (head <= 0) return;
        wg::pack(x.xn + (size_t) (rows - head) * E, E, E, head, x.act, stream_);
        const Mat& hm = m_.head();
        product(x, hm, x.hraw, hm.rows, head, x.act, stream_);
        softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, stream_);
    } else {
        Shared& x = *ts.sh1;
        tp_broadcast_recv(x.x, x.act, rows, E, ts.decode_link[1], ts.stream1);
        tensor_layers(x, 1, rows, full_keys, ts.stream1, tree);
    }
}

// A window on both cards, one graph a card. `tree`: a tree window (tree_window), whose key tables forward staged in tree_h_
// and on the main card; the other card gets its own copy (`shape` holds the tree's bit, so its graphs are its own).
bool Session::tensor_window(int rows, int head, int64_t full_keys, float* logits, uint64_t shape, std::string& err, bool tree) {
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
    std::array<core::CapturedGraph, kTensorCards>* gs = nullptr;
    std::vector<uint64_t> key;
    if (view_) {
        key = {(uint64_t) full_keys, (uint64_t) rows};
        for (int i = 0; i < view_->n; ++i)
            key.insert(key.end(), {(uint64_t) (uintptr_t) view_->ss[i], (uint64_t) view_->w.segs[(size_t) i].rows,
                                   (uint64_t) view_->head[i]});
        gs = ts.batch.find(key);
    } else if (auto it = tensor_graphs_.find(shape); it != tensor_graphs_.end()) {
        gs = &it->second;
    }
    if (!gs) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync()) {
            err = "a card's stream failed before graph capture";
            return false;
        }
        std::array<core::CapturedGraph, kTensorCards> fresh;
        for (int r = kTensorCards - 1; r >= 0; --r) {
            const core::OnDevice on(ts.devs[r]);
            const cudaStream_t st = r == 0 ? stream_ : ts.stream1;
            if (!fresh[(size_t) r].begin(st, err)) return false;
            tensor_rank_body(r, rows, head, full_keys, logits, tree);
            if (!fresh[(size_t) r].end(st, err)) return false;
        }
        gs = view_ ? &ts.batch.insert(std::move(key), std::move(fresh)) : &(tensor_graphs_[shape] = std::move(fresh));
    }
    {
        const core::OnDevice on(ts.devs[1]);
        if (!(*gs)[1].launch(ts.stream1, err)) return false;
    }
    return (*gs)[0].launch(stream_, err);
}

void Session::tensor_prompt(const int32_t* tokens, const float* pic, int n, int64_t pos0) {
    namespace fp4d = basalt::prefill::fp4_dense;
    TensorShared& ts = *sh_->tensor;
    if (*ts.err_host != 0) throw std::runtime_error("tensor-parallel peer synchronization timed out");
    if (cudaStreamSynchronize(stream_) != cudaSuccess || !ts.sync())
        throw std::runtime_error("a card's stream failed before prompt chunk");

    PromptPath& p0 = sh_->prompt;
    PromptPath& p1 = ts.sh1->prompt;
    const int E = g_.n_embd;
    const int32_t* pos0_d = nullptr;
    const int32_t* pos1_d = nullptr;

    // Stage embeddings/picture on rank 0, copy residual to rank 1, prepare layer 0 attention input on both.
    {
        const core::OnDevice on(ts.devs[0]);
        if (tokens) pos0_d = p0.tensor_embed(tokens, n, pos0, stream_);
        else pos0_d = p0.tensor_picture(pic, n, pos0, stream_);
        cudaEventRecord(ts.ev0, stream_);
    }
    {
        const core::OnDevice on(ts.devs[1]);
        pos1_d = p1.positions(n, pos0, ts.stream1);
        cudaStreamWaitEvent(ts.stream1, ts.ev0, 0);
        cudaMemcpyPeerAsync(p1.x_rows(), ts.devs[1], p0.x_rows(), ts.devs[0], (size_t) n * E * 4, ts.stream1);
        p1.tensor_attn_input(0, 1, n, ts.stream1);
    }
    {
        const core::OnDevice on(ts.devs[0]);
        p0.tensor_attn_input(0, 0, n, stream_);
    }

    // Interleave sublayer launches between rank 1 and rank 0 so neither card spins waiting for host launch.
    for (int l = 0; l < g_.n_layers; ++l) {
        {
            const core::OnDevice on(ts.devs[1]);
            p1.tensor_attn_sublayer(l, 1, n, pos0, pos1_d, tensor_caches_[(size_t) l], ts.prompt_link[1], ts.stream1);
        }
        {
            const core::OnDevice on(ts.devs[0]);
            p0.tensor_attn_sublayer(l, 0, n, pos0, pos0_d, caches_[(size_t) l], ts.prompt_link[0], stream_);
        }
        {
            const core::OnDevice on(ts.devs[1]);
            p1.tensor_mlp_sublayer(l, 1, n, ts.prompt_link[1], ts.stream1);
        }
        {
            const core::OnDevice on(ts.devs[0]);
            p0.tensor_mlp_sublayer(l, 0, n, ts.prompt_link[0], stream_);
            for (int j = 0; j < kTaps; ++j)
                if (kTapLayers[j] == l) p0.drafter_tap(j, p0.x_rows(), n, stream_);
        }
    }
    {
        const core::OnDevice on(ts.devs[1]);
        cudaEventRecord(ts.ev1, ts.stream1);
    }
    {
        const core::OnDevice on(ts.devs[0]);
        cudaStreamWaitEvent(stream_, ts.ev1, 0);
    }
}

}  // namespace basalt::models::museglimmer
