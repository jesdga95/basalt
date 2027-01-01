// src/models/museglimmer/split_heads.cpp - at long context the card between its layer runs can take
// one of a global layer's two attention groups. Only that head's history needs a second home.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/core/gpu_mem_info.hpp"

#include <algorithm>

namespace basalt::models::museglimmer {
namespace {
constexpr size_t kCell = kv_cell_bytes(KvType::I8, 1, kHeadDim);
constexpr int kTransfer = 8192;
constexpr size_t kWords = kTransfer * kPeerCellWords;
static_assert(kCell == 144 && kv_cell_bytes(KvType::I8, 2, kHeadDim) == 272);
static_assert(kRows * (kPeerPacketWords + kPeerWidth / 2) <= 2 * kWords);

bool allocated(cudaError_t e) {
    if (e == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    split_check(e, "split attention allocation");
    return true;
}

void capture(bool ok, const std::string& err) {
    if (!ok) throw std::runtime_error(err);
}
}  // namespace

PeerHeads::Side::~Side() {
    if (device < 0) return;
    const core::OnDevice on(device);
    if (data) cudaFree(data);
    for (auto e : done) if (e) cudaEventDestroy(e);
}

PeerHeads::~PeerHeads() {
    if (host) cudaFreeHost(host);
}

bool PeerHeads::init(const MuseGlimmerModel& m) {
    if (!peer_heads_eligible(m.pack(), m.cut(), m.sessions(), m.kv_host_vmm(), m.kv_type())) return false;
    const int layers = m.geo().n_layers;
    int groups[2] = {};
    for (int l = 0; l < layers; ++l) {
        const auto& s = m.layer(l).sh;
        if (s.window) continue;
        if (s.n_head != 2 * kPeerHeads || s.hd != kHeadDim || s.n_kv != 2 || m.layer_kv_type(l) != KvType::I8) return false;
        ++groups[1 - m.card_of(l)];
    }
    if (attn_scratch_floats(kRows, m.geo().n_head, m.geo().hd) < kWords) return false;
    mirror.resize((size_t) layers);
    const size_t per = 2 * kCell * m.context();
    for (int c = 0; c < 2; ++c) {
        Side& dst = side[c];
        dst.device = m.device_of(c);
        const core::OnDevice on(dst.device);
        size_t free = 0, total = 0;
        core::gpu_mem_info(&free, &total);
        // Do not borrow the pool's unbacked cells, the model's reserve or room for the extra graphs.
        const uint64_t keep = m.pool_spare(c) + m.kv_pool(c).pool.free() + 2 * kSessionGraphs;
        while (groups[c] && free < keep + per * groups[c]) --groups[c];
        if (!groups[c]) continue;
        if (!allocated(cudaMalloc(&dst.data, per * groups[c]))) return false;
        int i = 0;
        for (int l = 0; l < layers && i < groups[c]; ++l) {
            if (m.layer(l).sh.window || m.card_of(l) == c) continue;
            auto& x = mirror[(size_t) l];
            x.k = static_cast<uint8_t*>(dst.data) + 2 * kCell * i++;
            x.v = static_cast<uint8_t*>(x.k) + kCell;
            x.cs = x.vcs = (int64_t) (2 * kCell * groups[c]);
            x.cap = m.context();
        }
    }
    if (!groups[0] && !groups[1]) return false;
    if (!allocated(cudaHostAlloc(&host, 2 * kWords * sizeof(unsigned), cudaHostAllocMapped | cudaHostAllocPortable))) return false;
    for (Side& s : side) {
        const core::OnDevice on(s.device);
        void* mapped = nullptr;
        if (!allocated(cudaHostGetDevicePointer(&mapped, host, 0))) return false;
        s.packet = static_cast<unsigned*>(mapped);
        for (auto& e : s.done) if (!allocated(cudaEventCreateWithFlags(&e, cudaEventDisableTiming))) return false;
    }
    basalt::log::info("basalt museglimmer", "sharing %d global layers across the split (%.0f and %.0f MiB of INT8 KV)",
                      groups[0] + groups[1], (double) (per * groups[0]) / 1048576., (double) (per * groups[1]) / 1048576.);
    return true;
}

// Pack only the missing prefix. Alternate two host buffers so the next download can overlap the
// previous upload. A buffer may be reused once its reader has recorded completion.
bool Session::prepare_heads(int64_t pos) {
    if (!tried_heads_) {
        auto h = std::make_unique<PeerHeads>();
        if (h->init(m_)) heads_ = std::move(h);
        tried_heads_ = true;
    }
    if (!heads_ || mirrored_ == pos) return heads_ != nullptr;
    auto& sp = *sh_->split;
    cudaStream_t stream[] = {stream_, sp.cards[1].stream};
    auto& h = *heads_;
    unsigned* scratch[] = {reinterpret_cast<unsigned*>(sh_->attn_scr), reinterpret_cast<unsigned*>(sp.cards[1].sh->attn_scr)};
    int chunk = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& dst = h.mirror[(size_t) l];
        if (!dst.k) continue;
        const int c = m_.card_of(l), r = 1 - c;
        const SegKv& src = caches_[(size_t) l];
        for (int64_t at = mirrored_; at < pos; at += kTransfer) {
            const int n = (int) std::min<int64_t>(kTransfer, pos - at);
            const size_t bytes = (size_t) n * kPeerCellWords * sizeof(unsigned);
            const int slot = chunk++ % 2;
            auto* packet = static_cast<unsigned*>(h.host) + slot * kWords;
            {
                const core::OnDevice on(h.side[c].device);
                seed_peer_heads(true, src, at, n, scratch[c], stream[c]);
                split_check(cudaStreamWaitEvent(stream[c], h.side[r].done[slot], 0), "KV staging buffer");
                split_check(cudaMemcpyAsync(packet, scratch[c], bytes, cudaMemcpyDeviceToHost, stream[c]), "download KV");
                split_check(cudaEventRecord(h.side[c].done[slot], stream[c]), "KV download event");
            }
            {
                const core::OnDevice on(h.side[r].device);
                split_check(cudaStreamWaitEvent(stream[r], h.side[c].done[slot], 0), "wait for KV");
                split_check(cudaMemcpyAsync(scratch[r], packet, bytes, cudaMemcpyHostToDevice, stream[r]), "upload KV");
                split_check(cudaEventRecord(h.side[r].done[slot], stream[r]), "KV upload event");
                seed_peer_heads(false, dst, at, n, scratch[r], stream[r]);
            }
        }
    }
    // split_window joins both streams before using their attention scratch and the host buffer.
    mirrored_ = pos;
    return true;
}

// The idle card's query, gate, attention scratch and BF16 input can all be reused. Its input
// from the split is still in the hand-off, and the main card's head packs a new input.
void Session::capture_heads(SplitGraph& graph, const Attn& a, int layer, int rows, cudaStream_t stream) {
    auto& h = *heads_;
    const int c = m_.card_of(layer), r = 1 - c;
    const auto& sp = *sh_->split;
    auto& piece = graph.groups.emplace_back();
    const size_t bytes = kPeerWidth * sizeof(uint16_t);
    auto* result = static_cast<unsigned*>(h.host) + kRows * kPeerPacketWords;
    std::string err;
    hand_off_heads(a, rows, h.side[c].packet, stream);
    capture(piece.send.end(stream, err), err);
    capture(piece.local.begin(stream, err), err);
    Attn local = a;
    local.first_group = true;
    {
        bk::PdlScope pdl(true, true);
        attn_decode(local, rows, stream);
    }
    capture(piece.local.end(stream, err), err);
    {
        const core::OnDevice on(h.side[r].device);
        const auto peer = r ? sp.cards[1].stream : stream_;
        Shared& x = r ? *sp.cards[1].sh : *sh_;
        const auto* pos = x.io + x.R;
        const auto& dst = h.mirror[(size_t) layer];
        capture(piece.remote.begin(peer, err), err);
        try {
            take_heads(dst, rows, pos, x.qp, x.qg, h.side[r].packet, peer);
            Attn remote;
            remote.sh = a.sh;
            remote.sh.n_head = kPeerHeads;
            remote.sh.n_kv = 1;
            remote.q = x.qp, remote.gate = x.qg, remote.ld_gate = kPeerWidth, remote.pos = pos;
            remote.act = x.act, remote.scratch = x.attn_scr, remote.max_keys = a.max_keys;
            remote.max_chunks = a.max_chunks;   // the whole layer's, so both halves split a row's keys alike
            remote.kv_type = KvType::I8, remote.kv.c[0] = dst;
            bk::PdlScope pdl(true, true);
            attn_decode(remote, rows, peer);
            split_check(cudaMemcpyAsync(result, x.act, rows * bytes, cudaMemcpyDeviceToHost, peer), "return attention");
        } catch (...) {
            abandon_capture(peer);
            throw;
        }
        capture(piece.remote.end(peer, err), err);
    }
    capture(graph.tail.begin(stream, err), err);
    split_check(cudaMemcpy2DAsync(static_cast<uint16_t*>(a.act) + kPeerWidth, 2 * bytes, result, bytes, bytes, rows,
                                  cudaMemcpyHostToDevice, stream), "join attention");
    bk::pdl_state().plain = 1;   // the following product starts a new dependency chain
}

// The sender can start its own half as soon as the packet is ready. Only wait on work already submitted.
bool Session::run_heads(const SplitGraph& graph, int card, std::string& err) {
    const int r = 1 - card;
    const auto& sp = *sh_->split;
    const auto here = card ? sp.cards[1].stream : stream_, there = r ? sp.cards[1].stream : stream_;
    const auto& side = heads_->side;
    for (const auto& p : graph.groups) {
        if (!p.send.launch(here, err)) return false;
        split_check(cudaEventRecord(side[card].done[0], here), "attention hand-off event");
        if (!p.local.launch(here, err)) return false;
        {
            const core::OnDevice on(side[r].device);
            split_check(cudaStreamWaitEvent(there, side[card].done[0], 0), "wait for attention inputs");
            if (!p.remote.launch(there, err)) return false;
            split_check(cudaEventRecord(side[r].done[0], there), "attention return event");
        }
        split_check(cudaStreamWaitEvent(here, side[r].done[0], 0), "wait for attention outputs");
    }
    return true;
}

}  // namespace basalt::models::museglimmer
