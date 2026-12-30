// src/models/mistral5/peer_prompt.cpp - peer-side routed-expert MoE prefill for Mistral 5.
#include "models/mistral5/peer_prompt.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

PeerPrompt::PeerPrompt(Mistral5Model& m) : m_(m) {}

PeerPrompt::~PeerPrompt() {
    free_read_bufs();
    const int main_dev = m_.device();
    for (Card& c : cards_) {
        if (c.device < 0) continue;
        cudaSetDevice(c.device);
        if (c.st) {
            cudaStreamSynchronize(c.st);
            cudaStreamDestroy(c.st);
        }
        if (c.done) cudaEventDestroy(c.done);
    }
    cudaSetDevice(main_dev);
    if (inputs_ready_) cudaEventDestroy(inputs_ready_);
}

bool PeerPrompt::init(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;

    const int main_dev = m_.device();
    cudaDeviceGetAttribute(&main_sms_, cudaDevAttrMultiProcessorCount, main_dev);
    if (cudaEventCreateWithFlags(&inputs_ready_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create peer prompt sync event";
        return false;
    }

    const auto& peers = tier->peers();
    cards_.resize(peers.size());
    bool ok = true;
    bool any_supported = false;
    for (size_t i = 0; i < peers.size() && ok; ++i) {
        Card& c = cards_[i];
        c.device = peers[i]->device();
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, c.device);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, c.device);
        if (major < 12) {
            basalt::log::info("basalt mistral5",
                              "peer prompt: skipping GPU %d (sm_%d%d < sm_120); keeping host staging for its layers",
                              c.device, major, minor);
            continue;
        }
        cudaDeviceGetAttribute(&c.sm_count, cudaDevAttrMultiProcessorCount, c.device);
        int a01 = 0, a10 = 0;
        if (cudaDeviceCanAccessPeer(&a01, main_dev, c.device) != cudaSuccess) (void) cudaGetLastError();
        if (cudaDeviceCanAccessPeer(&a10, c.device, main_dev) != cudaSuccess) (void) cudaGetLastError();
        c.p2p = (a01 != 0 && a10 != 0);
        if (!c.p2p) all_p2p_ = false;
        c.supported = true;
        any_supported = true;
        cudaSetDevice(c.device);
        ok = cudaStreamCreateWithFlags(&c.st, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) == cudaSuccess;
    }
    cudaSetDevice(main_dev);
    if (!ok) {
        err = "cannot create peer prompt streams/events";
        return false;
    }
    eligible_ = any_supported;
    return true;
}

uint64_t PeerPrompt::peer_bytes(int rows, int sub_rows) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, SR = sub_rows, P = SR * g.n_used, LT = g.n_latent;
    uint64_t sum = 2ull * g.n_moe * g.n_expert * sizeof(void*);
    sum += mx::act_bytes(R, LT);
    if (R > SR) sum += mx::act_bytes(SR, LT);
    sum += R * g.n_used * sizeof(int32_t);
    sum += bk::moe_sort_scratch((int) P, g.n_expert) + 2ull * (g.n_expert + 1) * 4 + 2ull * P * 4;
    sum += mx::act_bytes(P, g.n_ff_exp);
    sum += (uint64_t) P * LT * sizeof(float);
    return sum + (16ull << 20);
}

void PeerPrompt::free_read_bufs() {
    const int main_dev = m_.device();
    for (Card& c : cards_) {
        if (c.device < 0) continue;
        cudaSetDevice(c.device);
        if (c.st) cudaStreamSynchronize(c.st);
        for (void* p : c.bufs) cudaFree(p);
        c.bufs.clear();
        c.up_ptrs = nullptr;
        c.dn_ptrs = nullptr;
        c.xq_lat = nullptr;
        c.xq_slice = nullptr;
        c.ids = nullptr;
        c.eb = ExpertBufs{};
        c.ex_rows = nullptr;
        c.sub_rows = 0;
    }
    cudaSetDevice(main_dev);
    for (void* p : main_bufs_) cudaFree(p);
    main_bufs_.clear();
    is_peer_dev_ = nullptr;
    ids_local_ = nullptr;
    ids_peer_ = nullptr;
    peer_rows_ = nullptr;
    local_sum_ = nullptr;
    held_ex_ = nullptr;
    held_rw_ = nullptr;
    if (host_bounce_) {
        cudaFreeHost(host_bounce_);
        host_bounce_ = nullptr;
    }
    is_peer_host_.clear();
    layer_has_peer_.clear();
    active_ = false;
    rows_ = 0;
    last_layer_ = -1;
    last_card_ = -1;
}

bool PeerPrompt::owns(int l, int e) const {
    if (!active_) return false;
    return is_peer_host_[(size_t) l * m_.geo().n_expert + e] != 0;
}

bool PeerPrompt::begin(int rows, int total_rows, cudaStream_t main_st) {
    if (!eligible_) return false;
    const bool no_p2p_long = !all_p2p_ && total_rows > kNoP2pMaxPromptTokens;
    if (active_ && !no_p2p_long && rows_ >= rows) return true;
    free_read_bufs();

    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NL = g.n_moe, NE = g.n_expert, k = g.n_used, LT = g.n_latent;
    const int main_dev = m_.device();

    is_peer_host_.assign((size_t) NL * NE, 0);
    layer_has_peer_.assign((size_t) NL, 0);
    std::vector<std::vector<const void*>> up_tables(cards_.size(), std::vector<const void*>((size_t) NL * NE, nullptr));
    std::vector<std::vector<const void*>> dn_tables(cards_.size(), std::vector<const void*>((size_t) NL * NE, nullptr));

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, LT, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);

    auto card_ok = [&](size_t ci) {
        const Card& c = cards_[ci];
        if (!c.supported) return false;
        if (c.sm_count > 0 && main_sms_ > 2 * c.sm_count && rows > kAsymMaxRows) return false;
        if (!c.p2p && total_rows > kNoP2pMaxPromptTokens) return false;
        return true;
    };
    for (const Card& c : cards_) {
        if (!c.supported) continue;
        if (c.sm_count > 0 && main_sms_ > 2 * c.sm_count && rows > kAsymMaxRows) {
            basalt::log::info("basalt mistral5",
                              "peer prompt: skipping GPU %d (%d SMs vs main %d SMs, rows=%d > %d); keeping host staging",
                              c.device, c.sm_count, main_sms_, rows, kAsymMaxRows);
        } else if (!c.p2p && total_rows > kNoP2pMaxPromptTokens) {
            basalt::log::info("basalt mistral5",
                              "peer prompt: skipping GPU %d (no P2P, prompt %d > %d tokens); keeping host staging",
                              c.device, total_rows, kNoP2pMaxPromptTokens);
        }
    }

    int total_peer_experts = 0;
    int max_layer_peer = 0;
    for (int l = 0; l < NL; ++l) {
        const int ci = tier->peer_card_index(l);
        if (ci < 0 || (size_t) ci >= cards_.size() || !card_ok((size_t) ci)) continue;
        int layer_cnt = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            if (!src.dev && src.peer) {
                cudaPointerAttributes attr{};
                if (cudaPointerGetAttributes(&attr, src.peer) != cudaSuccess ||
                    attr.type != cudaMemoryTypeDevice || attr.device != cards_[(size_t) ci].device) {
                    cudaGetLastError();
                    basalt::log::info("basalt mistral5",
                                      "peer prompt: layer %d expert %d is on GPU %d (layer peer GPU %d); keeping host staging",
                                      l, e, attr.device, cards_[(size_t) ci].device);
                    free_read_bufs();
                    return false;
                }
                is_peer_host_[(size_t) l * NE + e] = 1;
                layer_has_peer_[(size_t) l] = 1;
                up_tables[(size_t) ci][(size_t) l * NE + e] = src.peer;
                dn_tables[(size_t) ci][(size_t) l * NE + e] = src.peer + L.down_off;
                ++total_peer_experts;
                ++layer_cnt;
            }
        }
        max_layer_peer = std::max(max_layer_peer, layer_cnt);
    }
    if (total_peer_experts == 0) {
        free_read_bufs();
        return false;
    }

    const size_t out_bytes = (size_t) rows * k * LT * sizeof(float);

    int min_sub = kMaxSubRows;
    int active_cards = 0;
    for (size_t ci = 0; ci < cards_.size(); ++ci) {
        Card& c = cards_[ci];
        if (!card_ok(ci)) continue;
        ++active_cards;
        cudaSetDevice(c.device);
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            free_read_bufs();
            return false;
        }
        int sr = std::min(rows, kMaxSubRows);
        while (sr > kMinSubRows && peer_bytes(rows, sr) + kPeerMargin > free_b) sr /= 2;
        if (peer_bytes(rows, sr) + kPeerMargin > free_b) {
            basalt::log::warn("basalt mistral5", "peer prompt: GPU %d short on VRAM (%llu MiB free), falling back to host staging",
                              c.device, (unsigned long long) (free_b >> 20));
            free_read_bufs();
            return false;
        }
        c.sub_rows = sr;
        min_sub = std::min(min_sub, sr);

        bool ok = true;
        const auto a = [&](size_t b) { return core::device_take(c.bufs, b, ok); };
        const int64_t P = (int64_t) sr * k;
        c.up_ptrs = (const unsigned long long*) a((size_t) NL * NE * sizeof(void*));
        c.dn_ptrs = (const unsigned long long*) a((size_t) NL * NE * sizeof(void*));
        c.xq_lat = a(mx::act_bytes(rows, LT));
        if (rows > sr) c.xq_slice = a(mx::act_bytes(sr, LT));
        c.ids = (int32_t*) a((size_t) rows * k * sizeof(int32_t));
        c.eb.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
        c.eb.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        c.eb.tok = (int32_t*) a((size_t) P * 4);
        c.eb.dst = (int32_t*) a((size_t) P * 4);
        c.eb.blk = (int32_t*) a((size_t) (NE + 1) * 4);
        c.eb.xq_h = a(mx::act_bytes(P, g.n_ff_exp));
        c.ex_rows = (float*) a((size_t) P * LT * sizeof(float));
        if (!ok ||
            cudaMemcpyAsync((void*) c.up_ptrs, up_tables[ci].data(), up_tables[ci].size() * sizeof(void*),
                            cudaMemcpyHostToDevice, c.st) != cudaSuccess ||
            cudaMemcpyAsync((void*) c.dn_ptrs, dn_tables[ci].data(), dn_tables[ci].size() * sizeof(void*),
                            cudaMemcpyHostToDevice, c.st) != cudaSuccess ||
            cudaStreamSynchronize(c.st) != cudaSuccess) {
            cudaGetLastError();
            free_read_bufs();
            return false;
        }
    }

    cudaSetDevice(main_dev);
    bool ok = true;
    const auto am = [&](size_t b) { return core::device_take(main_bufs_, b, ok); };
    is_peer_dev_ = (uint8_t*) am(is_peer_host_.size());
    ids_local_ = (int32_t*) am((size_t) rows * k * sizeof(int32_t));
    ids_peer_ = (int32_t*) am((size_t) rows * k * sizeof(int32_t));
    peer_rows_ = (float*) am(out_bytes);
    if (!ok || cudaMemcpyAsync(is_peer_dev_, is_peer_host_.data(), is_peer_host_.size(), cudaMemcpyHostToDevice, main_st) !=
                   cudaSuccess) {
        cudaGetLastError();
        free_read_bufs();
        return false;
    }

    // Without room for the held expert rows, the peer's rows merge before the mixer, not after the shared MLP.
    if (rows <= kAsymMaxRows) {
        bool room = true;
        local_sum_ = (float*) core::device_take(main_bufs_, (size_t) rows * LT * sizeof(float), room);
        held_ex_ = room ? (float*) core::device_take(main_bufs_, (size_t) rows * k * LT * sizeof(float), room) : nullptr;
        held_rw_ = room ? (float*) core::device_take(main_bufs_, (size_t) rows * k * sizeof(float), room) : nullptr;
        if (!room) {
            cudaGetLastError();
            local_sum_ = nullptr;
            held_ex_ = nullptr;
            held_rw_ = nullptr;
        }
    }

    // Separate pinned host regions for input (xq_lat + ids) and output slab so transfers never alias.
    const size_t in_b = mx::act_bytes(rows, LT) + (size_t) rows * k * sizeof(int32_t);
    if (cudaHostAlloc((void**) &host_bounce_, in_b + out_bytes + 64, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        free_read_bufs();
        return false;
    }

    rows_ = rows;
    active_ = true;
    basalt::log::info("basalt mistral5", "peer prompt offload active (%d/%zu peer cards, %d experts, sub_rows=%d, max per layer=%d)",
                      active_cards, cards_.size(), total_peer_experts, min_sub, max_layer_peer);
    return true;
}

void PeerPrompt::end(cudaStream_t main_st) {
    if (!active_) return;
    cudaStreamSynchronize(main_st);
    free_read_bufs();
}

const int32_t* PeerPrompt::launch(int l, const void* xq_lat, const int32_t* ids, int rows,
                                  cudaStream_t main_st) {
    if (!active_ || !layer_has_peer_[(size_t) l]) {
        last_layer_ = -1;
        last_card_ = -1;
        return ids;
    }

    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent;
    const int main_dev = m_.device();
    const int ci = m_.tier()->peer_card_index(l);
    Card& c = cards_[(size_t) ci];

    const size_t xq_b = mx::act_bytes(rows, LT);
    const size_t id_b = (size_t) rows * k * sizeof(int32_t);
    const size_t out_off = mx::act_bytes(rows_, LT) + (size_t) rows_ * k * sizeof(int32_t) + 64;

    uint8_t* h_xq = host_bounce_;
    uint8_t* h_id = h_xq + xq_b;
    uint8_t* h_out = host_bounce_ + out_off;

    auto ck = [&](cudaError_t ce, const char* what) {
        if (ce == cudaSuccess) return;
        (void) cudaSetDevice(main_dev);
        last_layer_ = -1;
        last_card_ = -1;
        throw std::runtime_error(std::string("mistral5 peer prompt ") + what + ": " + cudaGetErrorString(ce));
    };

    // 1. Main GPU: split ids and DMA compact inputs (xq_lat + ids_peer) to pinned host.
    split_peer_ids(ids, is_peer_dev_ + (size_t) l * NE, ids_local_, ids_peer_, rows * k, main_st);
    ck(cudaMemcpyAsync(h_xq, xq_lat, xq_b, cudaMemcpyDeviceToHost, main_st), "D2H xq_lat");
    ck(cudaMemcpyAsync(h_id, ids_peer_, id_b, cudaMemcpyDeviceToHost, main_st), "D2H ids");
    ck(cudaEventRecord(inputs_ready_, main_st), "record inputs_ready");

    // 2. Peer GPU: DMA inputs in, compute peer experts directly from peer VRAM, return the expert rows in slot order.
    ck(cudaSetDevice(c.device), "set peer device");
    ck(cudaStreamWaitEvent(c.st, inputs_ready_, 0), "wait inputs_ready");
    ck(cudaMemcpyAsync(c.xq_lat, h_xq, xq_b, cudaMemcpyHostToDevice, c.st), "H2D xq_lat");
    ck(cudaMemcpyAsync(c.ids, h_id, id_b, cudaMemcpyHostToDevice, c.st), "H2D ids");
    const int sc_stride = LT >> 5;
    for (int r0 = 0; r0 < rows; r0 += c.sub_rows) {
        const int n = std::min(c.sub_rows, rows - r0);
        const void* xq_in = c.xq_lat;
        if (n < rows) {
            const uint8_t* src_base = (const uint8_t*) c.xq_lat;
            uint8_t* dst_base = (uint8_t*) c.xq_slice;
            ck(cudaMemcpyAsync(dst_base, src_base + (size_t) r0 * LT, (size_t) n * LT, cudaMemcpyDeviceToDevice, c.st),
               "D2D xq_slice codes");
            ck(cudaMemcpyAsync(dst_base + (size_t) n * LT, src_base + (size_t) rows * LT + (size_t) r0 * sc_stride,
                               (size_t) n * sc_stride, cudaMemcpyDeviceToDevice, c.st),
               "D2D xq_slice scales");
            xq_in = c.xq_slice;
        }
        const bool colmajor_dn = m_.tier() && m_.tier()->sparse_down();
        const bool down_sectors = m_.tier() && m_.tier()->fmt(l).down_sectors;
        expert_products(g, c.eb, c.up_ptrs + (size_t) l * NE, c.dn_ptrs + (size_t) l * NE, xq_in, n,
                        c.ids + (size_t) r0 * k, n, (int64_t) n * k, c.ex_rows, c.st, colmajor_dn, down_sectors);
        // Preserve the routed slot index even when every slot in a row goes to this peer.
        const size_t stride = (size_t) k * LT * sizeof(float);
        ck(cudaMemcpyAsync(h_out + r0 * stride, c.ex_rows, n * stride, cudaMemcpyDeviceToHost, c.st), "D2H peer rows");
    }
    ck(cudaEventRecord(c.done, c.st), "record peer done");
    ck(cudaSetDevice(main_dev), "restore main device");

    last_layer_ = l;
    last_card_ = ci;
    return ids_local_;
}

void PeerPrompt::combine(int l, float* ex_rows, const float* rw, int rows, const float* norm, float eps,
                         float* latn, cudaStream_t main_st) {
    const Geometry& g = m_.geo();
    if (active_ && last_layer_ == l) {
        const int card = last_card_;
        last_layer_ = last_card_ = -1;
        const int pairs = rows * g.n_used;
        const size_t offset = mx::act_bytes(rows_, g.n_latent) + (size_t) rows_ * g.n_used * sizeof(int32_t) + 64;
        cudaError_t ce = cudaStreamWaitEvent(main_st, cards_[(size_t) card].done, 0);
        if (ce == cudaSuccess)
            ce = cudaMemcpyAsync(peer_rows_, host_bounce_ + offset, (size_t) pairs * g.n_latent * sizeof(float),
                                 cudaMemcpyHostToDevice, main_st);
        if (ce != cudaSuccess) throw std::runtime_error(std::string("mistral5 peer prompt merge: ") + cudaGetErrorString(ce));
        peer_scatter_active(peer_rows_, ids_peer_, pairs, g.n_latent, ex_rows, main_st);
    }
    latent_combine(ex_rows, rw, rows, g.n_used, g.n_latent, norm, eps, latn, main_st);
}

bool PeerPrompt::hold_main(int l, const float* ex_rows, const float* rw, int rows, cudaStream_t main_st) {
    if (!active_ || last_layer_ != l || !held_ex_ || !held_rw_ || !local_sum_) return false;
    const Geometry& g = m_.geo();
    if (cudaMemcpyAsync(held_ex_, ex_rows, (size_t) rows * g.n_used * g.n_latent * sizeof(float), cudaMemcpyDeviceToDevice,
                        main_st) != cudaSuccess ||
        cudaMemcpyAsync(held_rw_, rw, (size_t) rows * g.n_used * sizeof(float), cudaMemcpyDeviceToDevice, main_st) !=
            cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

const float* PeerPrompt::merge_held(int rows, const float* norm, float eps, cudaStream_t main_st) {
    // The scatter consumes peer_rows_ before latent_combine writes the smaller normalized result there.
    combine(last_layer_, held_ex_, held_rw_, rows, norm, eps, peer_rows_, main_st);
    return peer_rows_;
}

bool PromptPath::hold(int l, const float* ex_rows, const float* rw, int rows, cudaStream_t st) {
    return peer_ && peer_->hold_main(l, ex_rows, rw, rows, st);
}

void PromptPath::finish_held(const uint16_t* lat_up, int rows, const float* norm, float eps, float* out, cudaStream_t st) {
    const int E = m_.geo().n_embd, LT = m_.geo().n_latent;
    const float* x = peer_->merge_held(rows, norm, eps, st);
    bk::f32_to_bf16_bulk(x, peer_->late_scratch(), (int64_t) rows * LT, st);
    gemm_xb(lat_up, E, LT, peer_->late_scratch(), rows, out, E, false, st);
}

void PromptPath::combine(int l, float* ex_rows, const float* rw, int rows, const float* norm, float eps,
                         float* latn, cudaStream_t st) {
    if (peer_) peer_->combine(l, ex_rows, rw, rows, norm, eps, latn, st);
    else latent_combine(ex_rows, rw, rows, m_.geo().n_used, m_.geo().n_latent, norm, eps, latn, st);
}

}  // namespace basalt::models::mistral5
