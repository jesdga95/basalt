// src/models/mistral5/prompt_tp2_peer.hpp - Symmetrical dual-rank multi-peer MoE prefill offload for TP=2 + peers.
// Even peer cards pair with Rank 0 (GPU 0), odd peer cards pair with Rank 1 (GPU 1), doubling PCIe/P2P bandwidth.
#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "models/mistral5/prompt_tp2_helpers.hpp"
#include "models/mistral5/tp_peer_prompt_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5::tp_pf {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

class TpPeerPrompt {
public:
    ~TpPeerPrompt() { destroy(); }

    bool init(Mistral5Model& m, std::string& err) {
        m_ = &m;
        const TpExpertStore* ex = m.tp_experts();
        if (!ex || ex->peer_devs().empty()) return true;
        cards_.resize(ex->peer_devs().size());
        for (size_t ci = 0; ci < cards_.size(); ++ci) {
            Card& c = cards_[ci];
            c.device = ex->peer_devs()[ci];
            c.owner_rank = (int) (ci & 1u);
            c.owner_dev = m.device(c.owner_rank);
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, c.owner_dev, c.device);
            cudaDeviceCanAccessPeer(&can10, c.device, c.owner_dev);
            c.p2p = (can01 != 0 && can10 != 0);
            cudaSetDevice(c.owner_dev);
            if (cudaEventCreateWithFlags(&c.in_ready, cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                err = "cannot create tp2 peer prompt input event";
                return false;
            }
            cudaSetDevice(c.device);
            if (cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) != cudaSuccess) {
                cudaSetDevice(m.device(0));
                destroy();
                err = "cannot create tp2 peer prompt stream/event";
                return false;
            }
        }
        cudaSetDevice(m.device(0));
        return true;
    }

    void destroy() {
        if (m_) { end(); free_peer_bufs(); }
        for (Card& c : cards_) {
            if (c.in_ready && c.owner_dev >= 0) {
                cudaSetDevice(c.owner_dev);
                cudaEventDestroy(c.in_ready);
            }
            if (c.device >= 0) {
                cudaSetDevice(c.device);
                if (c.st) cudaStreamDestroy(c.st);
                if (c.done) cudaEventDestroy(c.done);
            }
        }
        cards_.clear();
        if (m_) cudaSetDevice(m_->device(0));
    }

    bool active() const { return active_; }

    bool begin(int rows) {
        if (cards_.empty() || !m_ || !m_->tp_experts()) return false;
        const TpExpertStore* ex = m_->tp_experts();
        const Geometry& g = m_->geo();
        const int NL = g.n_moe, NE = g.n_expert, k = g.n_used, LT = g.n_latent;

        bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);

        std::vector<std::vector<const void*>> up(cards_.size()), dn(cards_.size());
        std::vector<std::vector<uint8_t>> is_peer(cards_.size());
        int total_ex = 0;
        for (size_t ci = 0; ci < cards_.size(); ++ci) {
            up[ci].assign((size_t) NL * NE, nullptr);
            dn[ci].assign((size_t) NL * NE, nullptr);
            is_peer[ci].assign((size_t) NL * NE, 0);
            cards_[ci].has_layer.assign((size_t) NL, 0);
            for (int l = 0; l < NL; ++l) {
                for (int e = 0; e < NE; ++e) {
                    const uint8_t* dev = ex->peer_resident_dev((int) ci, l, e);
                    if (!dev) continue;
                    const size_t idx = (size_t) l * NE + e;
                    up[ci][idx] = dev;
                    dn[ci][idx] = dev + L.down_off;
                    if (!tp_peer_prompt_owns(ex->resident_dev(0, l, e) != nullptr, ex->resident_dev(1, l, e) != nullptr,
                                             dev != nullptr))
                        continue;
                    is_peer[ci][idx] = 1;
                    cards_[ci].has_layer[(size_t) l] = 1;
                    ++total_ex;
                }
            }
        }
        if (total_ex == 0) return false;

        rows_ = rows;
        int min_sub = kMaxSubRows;
        int p2p_cards = 0;
        const size_t xq_b = mx::act_bytes(rows, LT);
        const size_t id_b = (size_t) rows * k * sizeof(int32_t);
        const size_t out_b = (size_t) rows * LT * sizeof(float);
        const size_t wire_b = (size_t) rows * LT * sizeof(uint16_t);

        const bool reuse_peer = cap_.cap_rows >= rows;
        if (!reuse_peer && cap_.cap_rows > 0) free_peer_bufs();
        for (size_t ci = 0; ci < cards_.size(); ++ci) {
            Card& c = cards_[ci];
            if (c.p2p) ++p2p_cards;
            if (reuse_peer) { min_sub = std::min(min_sub, c.sub_rows); continue; }
            cudaSetDevice(c.device);
            size_t free_b = 0, tot_b = 0;
            if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) { free_all(); return false; }
            int sr = std::min(rows, kMaxSubRows);
            while (sr >= kMinSubRows && peer_bytes(g, rows, sr) + kPeerMargin > free_b) sr /= 2;
            if (sr < kMinSubRows) { free_all(); return false; }
            c.sub_rows = sr;
            min_sub = std::min(min_sub, sr);

            bool ok = true;
            auto take = [&](size_t b) { return core::device_take(c.bufs, b, ok); };
            c.up_ptrs = (const unsigned long long*) take((size_t) NL * NE * sizeof(void*));
            c.dn_ptrs = (const unsigned long long*) take((size_t) NL * NE * sizeof(void*));
            c.xq_lat = take(xq_b);
            c.xq_slice = (rows > sr) ? take(mx::act_bytes(sr, LT)) : nullptr;
            c.ids = (int32_t*) take(id_b);
            c.rw = (float*) take(id_b);
            const int64_t P = (int64_t) sr * k;
            c.eb.sort_scr = take(bk::moe_sort_scratch((int) P, NE));
            c.eb.bounds = (int32_t*) take((size_t) (NE + 1) * 4);
            c.eb.tok = (int32_t*) take((size_t) P * 4);
            c.eb.dst = (int32_t*) take((size_t) P * 4);
            c.eb.blk = (int32_t*) take((size_t) (NE + 1) * 4);
            c.eb.xq_h = take(ExpertBufs::hidden_bytes(g, sr));
            c.partial = (float*) take(out_b);
            c.partial_bf16 = (uint16_t*) take(wire_b);
            if (!ok ||
                cudaMemcpyAsync((void*) c.up_ptrs, up[ci].data(), up[ci].size() * sizeof(void*), cudaMemcpyHostToDevice, c.st) != cudaSuccess ||
                cudaMemcpyAsync((void*) c.dn_ptrs, dn[ci].data(), dn[ci].size() * sizeof(void*), cudaMemcpyHostToDevice, c.st) != cudaSuccess ||
                cudaStreamSynchronize(c.st) != cudaSuccess) {
                cudaGetLastError();
                free_all();
                return false;
            }
            if (!c.p2p) {
                const size_t bounce_b = xq_b + 2 * id_b + 64 + wire_b;
                if (cudaHostAlloc(&c.host_bounce, bounce_b, cudaHostAllocPortable) != cudaSuccess) {
                    c.host_bounce = nullptr;
                    cudaGetLastError();
                    free_all();
                    return false;
                }
            }
        }

        // Allocate per-rank owner buffers in parallel on Rank 0 and Rank 1.
        auto alloc_rank = [&](int r) -> bool {
            bool has_r = false;
            for (const Card& c : cards_) if (c.owner_rank == r) has_r = true;
            if (!has_r) return true;
            cudaSetDevice(m_->device(r));
            bool ok = true;
            ids_dummy_[r] = (int32_t*) core::device_take(rank_bufs_[r], id_b, ok);
            for (size_t ci = 0; ci < cards_.size(); ++ci) {
                Card& c = cards_[ci];
                if (c.owner_rank != r) continue;
                c.is_peer_dev = (uint8_t*) core::device_take(rank_bufs_[r], (size_t) NL * NE, ok);
                c.ids_peer = (int32_t*) core::device_take(rank_bufs_[r], id_b, ok);
                c.partial_main = (float*) core::device_take(rank_bufs_[r], out_b, ok);
                c.partial_main_bf16 = (uint16_t*) core::device_take(rank_bufs_[r], wire_b, ok);
                if (!ok || cudaMemcpyAsync(c.is_peer_dev, is_peer[ci].data(), is_peer[ci].size(),
                                           cudaMemcpyHostToDevice, m_->stream(r)) != cudaSuccess) {
                    cudaGetLastError();
                    return false;
                }
            }
            if (cudaStreamSynchronize(m_->stream(r)) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return ok;
        };
        bool ok0 = false, ok1 = false;
        m_->tp_worker().run_pair([&] { ok0 = alloc_rank(0); }, [&] { ok1 = alloc_rank(1); });
        cudaSetDevice(m_->device(0));
        if (!ok0 || !ok1) { free_all(); return false; }

        cap_.begin(rows, peer_bytes(g, rows, min_sub) / (uint64_t) std::max(1, rows));
        active_ = true;
        last_layer_[0] = last_layer_[1] = -1;
        if (!reuse_peer)
            basalt::log::info("basalt mistral5",
                              "tp2 peer prompt offload active (%zu peer cards, %d experts, dual-rank paired, bf16-ret, sub_rows=%d, p2p=%d/%zu)",
                              cards_.size(), total_ex, min_sub, p2p_cards, cards_.size());
        return true;
    }

    void end() {
        if (!active_) return;
        m_->tp_worker().run_pair([&] { cudaStreamSynchronize(m_->stream(0)); },
                                 [&] { cudaStreamSynchronize(m_->stream(1)); });
        free_rank_bufs();
        cap_.end();
    }

    void launch(int rank, int l, const void* xq_lat, const int32_t* ids, const float* rw, int rows, cudaStream_t st) {
        if (!active_ || l < 0) { last_layer_[rank] = -1; return; }
        const Geometry& g = m_->geo();
        const int NE = g.n_expert, k = g.n_used, LT = g.n_latent;
        const int owner_dev = m_->device(rank);
        const bool colmajor_dn = m_->tp_experts() && m_->tp_experts()->sparse_down();
        const size_t xq_b = mx::act_bytes(rows, LT);
        const size_t id_b = (size_t) rows * k * sizeof(int32_t);
        const size_t wire_b = (size_t) rows * LT * sizeof(uint16_t);
        const size_t out_off = mx::act_bytes(rows_, LT) + 2 * (size_t) rows_ * k * sizeof(int32_t) + 64;
        const int sc_stride = LT >> 5;

        bool any = false;
        for (Card& c : cards_) {
            if (c.owner_rank != rank) continue;
            c.launched = false;
            if ((size_t) l >= c.has_layer.size() || !c.has_layer[(size_t) l]) continue;
            split_peer_ids(ids, c.is_peer_dev + (size_t) l * NE, ids_dummy_[rank], c.ids_peer, rows * k, st);
            if (!c.p2p) {
                uint8_t* h_xq = c.host_bounce;
                uint8_t* h_id = h_xq + xq_b;
                uint8_t* h_rw = h_id + id_b;
                cudaMemcpyAsync(h_xq, xq_lat, xq_b, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_id, c.ids_peer, id_b, cudaMemcpyDeviceToHost, st);
                cudaMemcpyAsync(h_rw, rw, id_b, cudaMemcpyDeviceToHost, st);
            }
            cudaEventRecord(c.in_ready, st);
            c.launched = true;
            any = true;
        }
        if (!any) { last_layer_[rank] = -1; return; }

        for (Card& c : cards_) {
            if (c.owner_rank != rank || !c.launched) continue;
            cudaSetDevice(c.device);
            cudaStreamWaitEvent(c.st, c.in_ready, 0);
            if (c.p2p) {
                cudaMemcpyPeerAsync(c.xq_lat, c.device, xq_lat, owner_dev, xq_b, c.st);
                cudaMemcpyPeerAsync(c.ids, c.device, c.ids_peer, owner_dev, id_b, c.st);
                cudaMemcpyPeerAsync(c.rw, c.device, rw, owner_dev, id_b, c.st);
            } else {
                uint8_t* h_xq = c.host_bounce;
                uint8_t* h_id = h_xq + xq_b;
                uint8_t* h_rw = h_id + id_b;
                cudaMemcpyAsync(c.xq_lat, h_xq, xq_b, cudaMemcpyHostToDevice, c.st);
                cudaMemcpyAsync(c.ids, h_id, id_b, cudaMemcpyHostToDevice, c.st);
                cudaMemcpyAsync(c.rw, h_rw, id_b, cudaMemcpyHostToDevice, c.st);
            }
            for (int r0 = 0; r0 < rows; r0 += c.sub_rows) {
                const int n = std::min(c.sub_rows, rows - r0);
                const void* xq_in = c.xq_lat;
                if (n < rows) {
                    const uint8_t* src_base = (const uint8_t*) c.xq_lat;
                    uint8_t* dst_base = (uint8_t*) c.xq_slice;
                    cudaMemcpyAsync(dst_base, src_base + (size_t) r0 * LT, (size_t) n * LT, cudaMemcpyDeviceToDevice, c.st);
                    cudaMemcpyAsync(dst_base + (size_t) n * LT, src_base + (size_t) rows * LT + (size_t) r0 * sc_stride,
                                    (size_t) n * sc_stride, cudaMemcpyDeviceToDevice, c.st);
                    xq_in = c.xq_slice;
                }
                expert_products(g, c.eb, c.up_ptrs + (size_t) l * NE, c.dn_ptrs + (size_t) l * NE, xq_in, n,
                                c.ids + (size_t) r0 * k, n, (int64_t) n * k, c.partial + (size_t) r0 * LT, c.st,
                                colmajor_dn, false, c.rw + (size_t) r0 * k);
            }
            bk::f32_to_bf16_bulk(c.partial, c.partial_bf16, (int64_t) rows * LT, c.st);
            if (c.p2p) {
                cudaMemcpyPeerAsync(c.partial_main_bf16, owner_dev, c.partial_bf16, c.device, wire_b, c.st);
            } else {
                cudaMemcpyAsync(c.host_bounce + out_off, c.partial_bf16, wire_b, cudaMemcpyDeviceToHost, c.st);
            }
            cudaEventRecord(c.done, c.st);
        }
        cudaSetDevice(owner_dev);
        last_layer_[rank] = l;
    }

    bool wait_and_fetch(int rank, int l, int rows, cudaStream_t st) {
        if (!active_ || last_layer_[rank] != l) return false;
        const Geometry& g = m_->geo();
        const int LT = g.n_latent, k = g.n_used;
        const size_t out_off = mx::act_bytes(rows_, LT) + 2 * (size_t) rows_ * k * sizeof(int32_t) + 64;
        const size_t wire_b = (size_t) rows * LT * sizeof(uint16_t);
        bool any = false;
        for (Card& c : cards_) {
            if (c.owner_rank != rank || !c.launched) continue;
            cudaStreamWaitEvent(st, c.done, 0);
            if (!c.p2p)
                cudaMemcpyAsync(c.partial_main_bf16, c.host_bounce + out_off, wire_b, cudaMemcpyHostToDevice, st);
            bf16_to_f32_bulk(c.partial_main_bf16, c.partial_main, (int64_t) rows * LT, st);
            any = true;
        }
        last_layer_[rank] = -1;
        return any;
    }

    void add_slice_into(int rank, float* lat_slice, int r0, int sn, cudaStream_t st) {
        const int LT = m_->geo().n_latent;
        for (Card& c : cards_) {
            if (c.owner_rank != rank || !c.launched) continue;
            add(lat_slice, c.partial_main + (size_t) r0 * LT, lat_slice, (int64_t) sn * LT, st);
        }
    }

    void combine_into(int rank, int l, float* lat, int rows, cudaStream_t st) {
        if (wait_and_fetch(rank, l, rows, st)) add_slice_into(rank, lat, 0, rows, st);
    }

private:
    static constexpr int kMaxSubRows = 16384;
    static constexpr int kMinSubRows = 512;
    static constexpr size_t kPeerMargin = 128ull << 20;

    struct Card {
        int device = -1;
        int owner_rank = 0;
        int owner_dev = 0;
        bool p2p = false;
        bool launched = false;
        int sub_rows = 0;
        cudaStream_t st = nullptr;
        cudaEvent_t in_ready = nullptr;
        cudaEvent_t done = nullptr;
        std::vector<uint8_t> has_layer;
        std::vector<void*> bufs;
        const unsigned long long* up_ptrs = nullptr;
        const unsigned long long* dn_ptrs = nullptr;
        void* xq_lat = nullptr;
        void* xq_slice = nullptr;
        int32_t* ids = nullptr;
        float* rw = nullptr;
        ExpertBufs eb;
        float* partial = nullptr;
        uint16_t* partial_bf16 = nullptr;
        uint8_t* is_peer_dev = nullptr;
        int32_t* ids_peer = nullptr;
        float* partial_main = nullptr;
        uint16_t* partial_main_bf16 = nullptr;
        uint8_t* host_bounce = nullptr;
    };

    static uint64_t peer_bytes(const Geometry& g, int rows, int sub_rows) {
        const int64_t R = rows, SR = sub_rows, P = SR * g.n_used, LT = g.n_latent;
        uint64_t sum = 2ull * g.n_moe * g.n_expert * sizeof(void*);
        sum += mx::act_bytes(R, LT);
        if (R > SR) sum += mx::act_bytes(SR, LT);
        sum += 2ull * R * g.n_used * sizeof(int32_t);
        sum += bk::moe_sort_scratch((int) P, g.n_expert) + 2ull * (g.n_expert + 1) * 4 + 2ull * P * 4;
        sum += ExpertBufs::hidden_bytes(g, sub_rows);
        sum += (uint64_t) R * LT * 6;
        return sum;
    }

    void free_peer_bufs() {
        for (Card& c : cards_) {
            if (c.device >= 0) {
                cudaSetDevice(c.device);
                if (c.st) cudaStreamSynchronize(c.st);
                for (void* b : c.bufs) cudaFree(b);
                c.bufs.clear();
            }
            if (c.host_bounce) { cudaFreeHost(c.host_bounce); c.host_bounce = nullptr; }
            c.up_ptrs = c.dn_ptrs = nullptr;
            c.xq_lat = c.xq_slice = nullptr;
            c.ids = nullptr; c.rw = nullptr;
            c.eb = {}; c.partial = nullptr; c.partial_bf16 = nullptr;
            c.launched = false;
        }
        cap_.release_all();
        if (m_) cudaSetDevice(m_->device(0));
    }

    void free_rank_bufs() {
        for (Card& c : cards_) {
            c.is_peer_dev = nullptr; c.ids_peer = nullptr; c.partial_main = nullptr; c.partial_main_bf16 = nullptr;
            c.launched = false;
        }
        if (m_) {
            m_->tp_worker().run_pair(
                [&] { for (void* b : rank_bufs_[0]) cudaFree(b); rank_bufs_[0].clear(); },
                [&] { for (void* b : rank_bufs_[1]) cudaFree(b); rank_bufs_[1].clear(); });
            cudaSetDevice(m_->device(0));
        }
        ids_dummy_[0] = ids_dummy_[1] = nullptr;
        active_ = false;
        last_layer_[0] = last_layer_[1] = -1;
    }

    void free_all() {
        free_peer_bufs();
        free_rank_bufs();
        cap_.end();
    }

    Mistral5Model* m_ = nullptr;
    std::vector<Card> cards_;
    std::vector<void*> rank_bufs_[2];
    int32_t* ids_dummy_[2] = {nullptr, nullptr};
    int rows_ = 0;
    TpPeerCapState cap_;
    int last_layer_[2] = {-1, -1};
    bool active_ = false;
};

}  // namespace basalt::models::mistral5::tp_pf
