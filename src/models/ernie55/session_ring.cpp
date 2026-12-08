// src/models/ernie55/session_ring.cpp - ERNIE-5.5-Flash session: the prompt expert ring and the split share layers.
#include "models/ernie55/session_internal.hpp"

namespace basalt::models::ernie55 {

// ---- Packed adaptive prefill expert ring (ring_stream_, long chunks only) ----

// A prompt chunk of kRingRows rows or more routes to (almost) every expert of every layer, so the next layer's
// experts do not wait for its router: a layer's local experts are packed into one of two ring slots on the ring
// stream while the layer before it computes. ring_stream_ is its own non-blocking stream: hundreds of H2D copies
// queue there without ever holding the copy_stream_ (the ev_ids D2H and the stage_[2] overflow staging share it)
// or letting the routing readback wait behind them.

// The bytes the prompt MMQ products read past the last expert of a blob buffer: the last row of a matrix whose
// rows are not a multiple of 256 values is read on to the next multiple (zeros there, a stray scale could be NaN).
size_t ErnieSession::expert_past() const {
    namespace mmq = prefill::mmq;
    size_t past = 16;
    for (const ExpertLayer& el : m_.pack().experts) {
        if (el.blob_bytes == 0) continue;
        if (mmq::supported(el.gu_type)) past = std::max(past, mmq::read_past_bytes(el.gu_type, g_.n_latent));
        if (mmq::supported(el.d_type)) past = std::max(past, mmq::read_past_bytes(el.d_type, g_.n_ff_exp));
    }
    return past;
}

// How many of one layer's experts this card needs in the prefill ring: on single-GPU, only the RAM-resident experts
// (plus slack for slots that `lend_bytes` will evict from VRAM), so high-VRAM cards do not evict warm resident
// experts just to hold redundant D2D copies in the ring; on PeerShare, at most half of the non-peer RAM experts
// so this card never starves its peer.
int ErnieSession::ring_target_cap(uint64_t lend_bytes) const {
    core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
    if (!tier) return g_.n_expert;
    if (!tier->share_for(0)) {
        int ram_only = 0;
        for (int e = 0; e < g_.n_expert; ++e) {
            const core::ExpertTier::Source src = tier->locate(0, e);
            if (!src.dev && src.pinned) ++ram_only;
        }
        const int n_moe = std::max(1, g_.n_layers - g_.n_dense);
        const int extra =
            (lend_bytes > 0 && stride_ > 0)
                ? (int) ((lend_bytes + (uint64_t) n_moe * stride_ - 1) / ((uint64_t) n_moe * stride_))
                : 0;
        const int want = ram_only + extra;
        if (want == 0) return 0;
        const int rounded = ((want + kStageExperts - 1) / kStageExperts + 1) * kStageExperts;
        return std::clamp(rounded, kRingMinExperts, g_.n_expert);
    }
    int peer_res = 0;
    for (int e = 0; e < g_.n_expert; ++e)
        if (tier->locate(0, e).peer) ++peer_res;
    const int half_ram = std::max(0, (g_.n_expert - peer_res) / 2);
    return std::clamp(half_ram / kStageExperts * kStageExperts, kRingMinExperts, g_.n_expert);
}

// Shrinks the ring to whatever fits above the MMQ headroom, in whole kStageExperts steps, never below
// kRingMinExperts; false (and nothing allocated) when even that does not fit.
bool ErnieSession::ring_open(int want_cap, bool allow_shrink) {
    const size_t past = expert_past();
    // the budget's remaining when budgeted, this card's free VRAM (host truth) otherwise; an unreadable reading
    // opens no ring, as the failed host-truth read did
    bool known = false;
    const uint64_t free_b = [&] {
        const uint64_t room = basalt::core::vram_room(&known);
        return known ? room : 0;
    }();
    if (!known) return false;
    const uint64_t floor = kMmqHeadroom + (64ull << 20);
    if (stride_ == 0 || free_b <= floor + past) return false;
    int cap = std::clamp(want_cap > 0 ? want_cap : g_.n_expert, kRingMinExperts, g_.n_expert);
    int fit = (int) ((free_b - floor - past) / (2 * stride_));
    fit = std::min(fit, cap) / kStageExperts * kStageExperts;   // whole staging groups, rounded down
    if (cap > fit) {
        if (!allow_shrink) return false;
        cap = fit;
    }
    while (cap >= kRingMinExperts) {
        if (cudaMalloc((void**) &ring_, expert_ring_bytes(cap)) == cudaSuccess) {
            // the budget's remaining when budgeted, this card's free VRAM (host truth) otherwise; an unreadable
            // reading keeps the ring out, as the failed host-truth read did
            bool after_known = false;
            const uint64_t after_free = [&] {
                const uint64_t room = basalt::core::vram_room(&after_known);
                return after_known ? room : 0;
            }();
            if (after_known && after_free >= kMmqHeadroom) break;
            cudaFree(ring_);   // MMQ still needs its own room beside the ring
            ring_ = nullptr;
        } else {
            cudaGetLastError();
        }
        cap -= kStageExperts;
    }
    if (!ring_) return false;
    // the whole ring starts zeroed, the read-past bytes above the last slot of slot 1 included
    if (cudaMemset(ring_, 0, expert_ring_bytes(cap)) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(ring_);
        ring_ = nullptr;
        return false;
    }
    ring_cap_ = cap;
    for (int i = 0; i < 2; ++i) {
        if (cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventRecord(ring_done_[i], stream_) != cudaSuccess) {
            cudaGetLastError();
            ring_close();
            return false;
        }
    }
    ring_layer_[0] = ring_layer_[1] = -1;
    basalt::log::info("basalt ernie55", "prompt expert ring: %d of %d experts per layer (%.2f GiB)", ring_cap_,
                      g_.n_expert, (double) expert_ring_bytes(ring_cap_) / 1073741824.0);
    return true;
}

void ErnieSession::ring_join() {
    for (std::thread& t : ring_thr_)
        if (t.joinable()) t.join();
}

void ErnieSession::ring_close() {
    ring_join();
    if (!ring_) return;
    cudaStreamSynchronize(ring_stream_);
    cudaStreamSynchronize(stream_);
    cudaFree(ring_);
    ring_ = nullptr;
    ring_cap_ = 0;
    ring_pos_[0].clear();
    ring_pos_[1].clear();
    for (int i = 0; i < 2; ++i) {
        if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
        if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
        ring_copied_[i] = ring_done_[i] = nullptr;
    }
}

// Tier layer `moe_l`'s experts this card computes itself, packed into its slot on ring_stream_ once the layer
// that last used the slot is done. Peer experts are PeerShare's business, file-only experts stage_[2]'s. When the
// ring shrunk below the layer's local experts the RAM ones go FIRST: their slow PCIe copies then overlap the
// attention, and the card-resident ones (a fast D2D) may fall back to staging.
bool ErnieSession::ring_copy(int moe_l) {
    const int slot = moe_l & 1;
    const int l = moe_l + m_.tier_lo(card_);
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    core::ExpertTier* tier = m_.shared_tier(card_).tier.get();
    uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
    std::vector<int32_t>& pos = ring_pos_[slot];
    pos.assign((size_t) g_.n_expert, -1);
    cudaStreamWaitEvent(ring_stream_, ring_done_[slot], 0);

    int local = 0;
    for (int e = 0; e < g_.n_expert; ++e) {
        const core::ExpertTier::Source src = tier->locate(moe_l, e);
        local += (!src.peer && (src.dev || src.pinned)) ? 1 : 0;
    }
    const bool ram_first = local > ring_cap_;
    int p = 0;
    for (int pass = 0; pass < (ram_first ? 2 : 1) && p < ring_cap_; ++pass) {
        for (int e = 0; e < g_.n_expert && p < ring_cap_; ++e) {
            if (pos[(size_t) e] >= 0) continue;   // a RAM expert already packed in the first pass
            const core::ExpertTier::Source src = tier->locate(moe_l, e);
            if (src.peer || (!src.dev && !src.pinned)) continue;
            if (ram_first && pass == 0 && !(src.pinned && !src.dev)) continue;
            uint8_t* dst = base + stride_ * (size_t) p;
            if (src.pinned && !src.dev && stride_ == el.blob_bytes) {
                // a run of experts at consecutive addresses in one RAM arena goes in a single copy
                int n = 1;
                while (e + n < g_.n_expert && p + n < ring_cap_) {
                    const core::ExpertTier::Source nx = tier->locate(moe_l, e + n);
                    if (pos[(size_t) (e + n)] >= 0) break;
                    if (nx.peer || !nx.pinned || nx.dev) break;
                    if ((const uint8_t*) nx.pinned - (const uint8_t*) src.pinned !=
                        (ptrdiff_t) n * (ptrdiff_t) el.blob_bytes)
                        break;
                    ++n;
                }
                cudaMemcpyAsync(dst, src.pinned, (size_t) n * el.blob_bytes, cudaMemcpyHostToDevice, ring_stream_);
                for (int j = 0; j < n; ++j) pos[(size_t) (e + j)] = p + j;
                e += n - 1;
                p += n;
                continue;
            }
            if (src.dev)
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, ring_stream_);
            else
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, ring_stream_);
            pos[(size_t) e] = p;
            ++p;
        }
    }
    // The MMQ reads a few bytes past the last expert it launches (a matrix whose last row is not a multiple of 256
    // values is read on to the next multiple, and a stray scale there would be NaN): zero what follows this layer's
    // packed experts, so a layer that packed fewer of them than the one before never reads that one's bytes.
    if (p < ring_cap_) {
        const size_t zero_n = std::min(expert_past(), (size_t) (ring_cap_ - p) * stride_);
        cudaMemsetAsync(base + (size_t) p * stride_, 0, zero_n, ring_stream_);
    }
    cudaEventRecord(ring_copied_[slot], ring_stream_);
    return true;
}

// The copies issue from a thread of their own: hundreds of H2D calls can hold the host thread until the bus has
// taken most of them, and the attention this chunk runs in parallel needs that thread to keep launching.
// Joining both slots before launching ensures only one host thread queues onto ring_stream_ at a time, preserving
// strict FIFO order between layer moe_l-1's ring_copied_ event and layer moe_l's copies.
void ErnieSession::ring_start(int moe_l) {
    if (moe_l < 0 || moe_l >= m_.tier_n(card_)) return;   // one card's ring holds only that card's tier layers
    const int slot = moe_l & 1;
    ring_join();
    ring_layer_[slot] = moe_l;
    ring_ok_[slot] = false;
    const int dev = dev_;
    ring_thr_[slot] = std::thread([this, moe_l, slot, dev] {
        cudaSetDevice(dev);
        const double t0 = now_ms();
        ring_ok_[slot] = ring_copy(moe_l);
        t_ring_ms_ += now_ms() - t0;
    });
}

// Layer `moe_l`'s experts are in their slot (waits for the thread that issued the copy); false when they are not.
bool ErnieSession::ring_ready(int moe_l) {
    const int slot = moe_l & 1;
    if (ring_layer_[slot] != moe_l) ring_start(moe_l);
    if (ring_thr_[slot].joinable()) ring_thr_[slot].join();
    return ring_ok_[slot];
}

// At the start of a part's first layer, kick its tier's MoE layer 0 onto ring_stream_: on card 0 it loads through
// the dense layer 0 and layer 1's attention, on the head card through its first layer's attention (its cut layer
// is a MoE layer, so the lead is shorter); later layers are kicked from moe_prompt() right after ring_ready.
void ErnieSession::ring_ahead(int T) {
    if (!ring_ || T < kRingRows) return;
    if (ring_layer_[0] != 0) ring_start(0);
}

prefill::PeerShare::Layer ErnieSession::make_share_layer(int moe_l) const {
    const ExpertLayer& el = m_.pack().experts[(size_t) (moe_l + m_.tier_lo(card_))];
    const kernels::NativeExpertLayout lay = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_latent, g_.n_ff_exp);
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = sl.gu_stride = sl.d_stride = stride_;
    sl.down_off = lay.down_off;
    const int F = g_.n_ff_exp;
    const float cg = g_.gate_softcap, cu = g_.up_softcap;
    sl.act = [F, cg, cu](const float* gu, float* h, const prefill::PeerShare::Launch& x, void* stream) {
        prefill::mmq::swiglu(gu, h, x.rows, F, /*interleaved=*/false, stream, nullptr, nullptr, 0,
                             prefill::mmq::SwigluForm{cg, cu});
    };
    return sl;
}

void ErnieSession::ensure_oa_plan(int A) {
    if (big_.oa_cached_A == A) return;
    const int G = g_.hca_o_groups;
    std::vector<int32_t> hb((size_t) G + 1), hi((size_t) G * A);
    for (int grp = 0; grp <= G; ++grp) hb[(size_t) grp] = grp * A;
    for (int grp = 0; grp < G; ++grp) {
        for (int t = 0; t < A; ++t) hi[(size_t) grp * A + t] = t * G + grp;
    }
    cudaMemcpyAsync(big_.oa_bounds, hb.data(), hb.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(big_.oa_ids, hi.data(), hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    big_.oa_cached_A = A;
}

void ErnieSession::set_mmq_bounds(int tw) {
    if (last_mmq_bounds_t_ != tw) {
        const int32_t bounds[2] = {0, tw};
        cudaMemcpyAsync(d_mmq_bounds_, bounds, sizeof(bounds), cudaMemcpyHostToDevice, stream_);
        last_mmq_bounds_t_ = tw;
    }
}

// Quantize FP32 activations [T, n_in] into Q8_1 scratch (MMVQ layout for T <= 8, MMQ layout for T > 8).
void ErnieSession::quantize_q8_input(const float* x, void* xq, int n_in, int T) {
    if (T <= kMaxDecodeWindow) {
        kernels::native_quantize_q8_1(x, xq, n_in, T, stream_);
    } else {
        prefill::mmq::quantize(x, nullptr, xq, kTypeQ8_0, n_in, n_in, T, stream_);
    }
}

}  // namespace basalt::models::ernie55
