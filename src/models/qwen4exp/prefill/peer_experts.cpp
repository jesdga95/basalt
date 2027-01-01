#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8_peer.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::peer_experts() {
    const bool peer_mx8 = mx8_l && ppc && ppc->mx8;
    peer_now = (use_mmq || peer_mx8) && !order_peer.empty();
    if (!peer_now) return true;
    PeerPrefill& P = *ppc;
    const auto& f = lay.fmt[(size_t) l];
    std::vector<PeerShare::Expert> ex;
    PeerShare::Layer L;
    const size_t n = order_peer.size();
    // groups of up to MMQ_GROUP experts and at most G rows, each one launch
    size_t g0 = 0;
    int64_t gr = 0;
    for (size_t j = 0; j < n; ++j) {
        const int32_t e = order_peer[j];
        const int64_t c = m.cnt[(size_t) e];
        PeerShare::Expert x;
        x.blob = P.peer->slot_ptr(l, e);
        x.on_peer = true;
        x.tok = src_h + m.off[(size_t) e];
        if (peer_reduce) x.pair = m.ids_host.data() + m.off[(size_t) e];
        x.n = (int) c;
        x.group = j == 0 || j - g0 == (size_t) MMQ_GROUP || gr + c > P.G;
        if (x.group) {
            g0 = j;
            gr = 0;
        }
        gr += c;
        ex.push_back(x);
    }
    if (peer_mx8) {
        const basalt::kernels::NativeExpertLayout Lnat =
            basalt::kernels::native_expert_layout(GGML_TYPE_MXFP8, GGML_TYPE_MXFP8, N, FF);
        L.zero_copy = true;
        L.up_at = f.up_off;
        L.down_off = f.down_off;
        L.tail_off = 0;
        L.tail_at = 0;
        const int64_t n_embd = N;
        L.prep_act = [n_embd](const float* x, int rows, void* dst, void* stream) {
            mxfp8_peer::pack_xh_bf16(x, rows, n_embd, reinterpret_cast<uint16_t*>(dst), stream);
        };
        L.custom_products = [Lnat](const PeerShare::Launch& lv, void* stream) -> bool {
            return mxfp8_peer::products(Lnat, lv.n, reinterpret_cast<const unsigned long long*>(lv.w_ptrs),
                                        lv.bounds, lv.ident + lv.n, lv.ident, lv.tok, (int) lv.rows, (int) lv.max_rows,
                                        reinterpret_cast<const uint16_t*>(lv.act),
                                        reinterpret_cast<uint16_t*>(lv.scratch), lv.out, stream);
        };
    } else {
        L.gu_type = mmq_gt;
        L.d_type = mmq_dt;
        L.up_type = mmq_ut;
        L.up_at = mmq_gb;
        // Native layers whose MMQ kernels never read past a matrix's last row read peer blobs in place via point_group,
        // copying only the 16-byte scale tails into the stage buffer. Other layers gather into the group buffer as before.
        const size_t gub = mmq_gub, gb = mmq_gb, ub = mmq_ub, db = mmq_db, down_at = peer_down_at(mmq_plan());
        const bool native = lay.native;
        const size_t up_off = f.up_off, down_off = f.down_off, tail = f.tail, bytes = f.bytes;
        const bool peer_in_place = native && MMQ_GROUP <= mmq::kGatherGroupMax &&
                                   mmq::read_past_bytes(mmq_gt, N) == 0 &&
                                   mmq::read_past_bytes(mmq_ut, N) == 0 &&
                                   mmq::read_past_bytes(mmq_dt, FF) == 0;
        if (peer_in_place) {
            L.zero_copy = true;
            L.up_at = up_off;
            L.down_off = down_off;
            L.tail_off = tail ? bytes - tail : 0;
            L.tail_at = 0;
        } else {
            L.gu_stride = gub;
            L.down_off = down_at;
            L.d_stride = db;
            L.stage = [=](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
                uint8_t* grp_d = grp + down_at;
                for (size_t q = 0; q < blobs.size(); ++q) {
                    const uint8_t* bd = blobs[q].first;
                    if (native)
                        mmq::gather_native(bd, bd + up_off, gb, bd + down_off, db, grp + q * gub, grp_d + q * db, stream,
                                           tail ? bd + bytes - tail : nullptr, grp_scales(grp_d) + 4 * q, ub);
                    else
                        mmq::gather_q2(bd, grp + q * gub, grp_d + q * db, stream);
                }
                cudaMemsetAsync(grp + blobs.size() * gub, 0, MMQ_TAIL, (cudaStream_t) stream);
                cudaMemsetAsync(grp_d + blobs.size() * db, 0, MMQ_TAIL, (cudaStream_t) stream);
            };
        }
        L.act = [native, tail, down_at, peer_in_place, form = experts.scale_form()](
                    const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
            const float* sc = !native || !tail ? nullptr
                              : peer_in_place  ? reinterpret_cast<const float*>(lv.stage) + 4 * lv.q0
                                               : grp_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0;
            mmq::swiglu(gu, h, lv.rows, FF, !native, stream, sc, lv.bounds, lv.n, form);
        };
    }
    float* const peer_dst = m.Dm + (size_t) rows_local * N;
    PeerShare::Reduce red;
    red.w_main = m.w;
    red.w_count = T * K;
    red.acc_dst = peer_dst;
    if (!P.share->run(L, m.mixed32(T, m.cs), (int) T, ex, peer_dst, m.cs, err, peer_reduce ? &red : nullptr))
        return false;
    if (red.active) {
        peer_acc = peer_dst;
        peer_lo = (int32_t) rows_local;
        peer_hi = (int32_t) (rows_local + rows_peer);
    }
    return true;
}

}  // namespace basalt::prefill
