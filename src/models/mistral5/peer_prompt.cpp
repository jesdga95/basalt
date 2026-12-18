// src/models/mistral5/peer_prompt.cpp - peer-side routed-expert MoE prefill for Mistral 5.
#include "models/mistral5/peer_prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::mistral5 {

namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;
constexpr int kTypeMxfp4 = 39;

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
    if (const char* v = std::getenv("BASALT_MISTRAL5_PEER_PREFILL"); v && v[0] == '0' && v[1] == '\0') return true;
    core::ExpertTier* tier = m_.tier();
    if (!tier || tier->peers().empty() || tier->peer_homes() <= 0) return true;

    const int main_dev = m_.device();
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
    sum += 2ull * R * g.n_used * sizeof(int32_t);
    sum += bk::moe_sort_scratch((int) P, g.n_expert) + 2ull * (g.n_expert + 1) * 4 + 3ull * P * 4;
    sum += mx::act_bytes(P, g.n_ff_exp);
    sum += (uint64_t) P * LT * sizeof(float);
    sum += (uint64_t) R * LT * sizeof(float);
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
        c.rw = nullptr;
        c.eb = ExpertBufs{};
        c.ex_rows = nullptr;
        c.partial = nullptr;
        c.sub_rows = 0;
    }
    cudaSetDevice(main_dev);
    for (void* p : main_bufs_) cudaFree(p);
    main_bufs_.clear();
    is_peer_dev_ = nullptr;
    ids_local_ = nullptr;
    ids_peer_ = nullptr;
    partial_main_ = nullptr;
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

bool PeerPrompt::begin(int rows, cudaStream_t main_st) {
    if (!eligible_) return false;
    if (active_ && rows_ >= rows) return true;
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

    int total_peer_experts = 0;
    for (int l = 0; l < NL; ++l) {
        const int ci = tier->peer_card_index(l);
        if (ci < 0 || (size_t) ci >= cards_.size() || !cards_[(size_t) ci].supported) continue;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            if (!src.dev && src.peer) {
                is_peer_host_[(size_t) l * NE + e] = 1;
                layer_has_peer_[(size_t) l] = 1;
                up_tables[(size_t) ci][(size_t) l * NE + e] = src.peer;
                dn_tables[(size_t) ci][(size_t) l * NE + e] = src.peer + L.down_off;
                ++total_peer_experts;
            }
        }
    }
    if (total_peer_experts == 0) {
        free_read_bufs();
        return false;
    }

    int min_sub = kMaxSubRows;
    int active_cards = 0;
    for (size_t ci = 0; ci < cards_.size(); ++ci) {
        Card& c = cards_[ci];
        if (!c.supported) continue;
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
        c.rw = (float*) a((size_t) rows * k * sizeof(float));
        c.eb.sort_scr = a(bk::moe_sort_scratch((int) P, NE));
        c.eb.bounds = (int32_t*) a((size_t) (NE + 1) * 4);
        c.eb.tok = (int32_t*) a((size_t) P * 4);
        c.eb.dst = (int32_t*) a((size_t) P * 4);
        c.eb.exp = (int32_t*) a((size_t) P * 4);
        c.eb.blk = (int32_t*) a((size_t) (NE + 1) * 4);
        c.eb.xq_h = a(mx::act_bytes(P, g.n_ff_exp));
        c.ex_rows = (float*) a((size_t) P * LT * sizeof(float));
        c.partial = (float*) a((size_t) rows * LT * sizeof(float));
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
    partial_main_ = (float*) am((size_t) rows * LT * sizeof(float));
    if (!ok || cudaMemcpyAsync(is_peer_dev_, is_peer_host_.data(), is_peer_host_.size(), cudaMemcpyHostToDevice, main_st) !=
                   cudaSuccess) {
        cudaGetLastError();
        free_read_bufs();
        return false;
    }

    // Separate pinned host regions for input (xq_lat + ids + rw) and output (partial) so transfers never alias.
    const size_t in_b = mx::act_bytes(rows, LT) + 2 * (size_t) rows * k * sizeof(int32_t);
    const size_t out_b = (size_t) rows * LT * sizeof(float);
    if (cudaHostAlloc((void**) &host_bounce_, in_b + out_b + 64, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        free_read_bufs();
        return false;
    }

    rows_ = rows;
    active_ = true;
    basalt::log::info("basalt mistral5", "peer prompt offload active (%d/%zu peer cards, %d experts, sub_rows=%d)",
                      active_cards, cards_.size(), total_peer_experts, min_sub);
    return true;
}

void PeerPrompt::end(cudaStream_t main_st) {
    if (!active_) return;
    cudaStreamSynchronize(main_st);
    free_read_bufs();
}

const int32_t* PeerPrompt::launch(int l, const void* xq_lat, const int32_t* ids, const float* rw, int rows,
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
    const size_t out_b = (size_t) rows * LT * sizeof(float);
    const size_t out_off = mx::act_bytes(rows_, LT) + 2 * (size_t) rows_ * k * sizeof(int32_t) + 64;

    uint8_t* h_xq = host_bounce_;
    uint8_t* h_id = h_xq + xq_b;
    uint8_t* h_rw = h_id + id_b;
    uint8_t* h_out = host_bounce_ + out_off;

    // 1. Main GPU: split ids and DMA compact inputs (xq_lat + ids_peer + rw) to pinned host.
    split_expert_ids(ids, is_peer_dev_ + (size_t) l * NE, rows * k, ids_local_, ids_peer_, main_st);
    cudaMemcpyAsync(h_xq, xq_lat, xq_b, cudaMemcpyDeviceToHost, main_st);
    cudaMemcpyAsync(h_id, ids_peer_, id_b, cudaMemcpyDeviceToHost, main_st);
    cudaMemcpyAsync(h_rw, rw, id_b, cudaMemcpyDeviceToHost, main_st);
    cudaEventRecord(inputs_ready_, main_st);

    // 2. Peer GPU: DMA inputs in, compute peer experts directly from peer VRAM, reduce to [rows][LT], DMA out.
    cudaSetDevice(c.device);
    cudaStreamWaitEvent(c.st, inputs_ready_, 0);
    cudaMemcpyAsync(c.xq_lat, h_xq, xq_b, cudaMemcpyHostToDevice, c.st);
    cudaMemcpyAsync(c.ids, h_id, id_b, cudaMemcpyHostToDevice, c.st);
    cudaMemcpyAsync(c.rw, h_rw, id_b, cudaMemcpyHostToDevice, c.st);

    const int sc_stride = LT >> 5;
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
                        c.ids + (size_t) r0 * k, n, (int64_t) n * k, c.ex_rows, c.st);
        latent_partial_sum(c.ex_rows, c.ids + (size_t) r0 * k, c.rw + (size_t) r0 * k, n, k, LT,
                           c.partial + (size_t) r0 * LT, c.st);
    }

    cudaMemcpyAsync(h_out, c.partial, out_b, cudaMemcpyDeviceToHost, c.st);
    cudaEventRecord(c.done, c.st);
    cudaSetDevice(main_dev);

    last_layer_ = l;
    last_card_ = ci;
    return ids_local_;
}

void PeerPrompt::combine(int l, const float* ex_rows, const float* rw, int rows, const float* norm, float eps,
                         float* latn, cudaStream_t main_st) {
    const Geometry& g = m_.geo();
    if (active_ && last_layer_ == l) {
        const int LT = g.n_latent, k = g.n_used;
        const size_t out_off = mx::act_bytes(rows_, LT) + 2 * (size_t) rows_ * k * sizeof(int32_t) + 64;
        const size_t out_b = (size_t) rows * LT * sizeof(float);
        cudaStreamWaitEvent(main_st, cards_[(size_t) last_card_].done, 0);
        cudaMemcpyAsync(partial_main_, host_bounce_ + out_off, out_b, cudaMemcpyHostToDevice, main_st);
        latent_combine_add(ex_rows, ids_local_, rw, partial_main_, rows, k, LT, norm, eps, latn, main_st);
        last_layer_ = -1;
        last_card_ = -1;
    } else {
        latent_combine(ex_rows, rw, rows, g.n_used, g.n_latent, norm, eps, latn, main_st);
    }
}

}  // namespace basalt::models::mistral5
