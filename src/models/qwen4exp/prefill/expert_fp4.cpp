#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::fp4_fused() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt experts on the fused flat NVFP4 kernels (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const Fp4FusedPtrs fp = fp4_fused_ptrs(m.Xq, m.Hq, m.GU, m.T, E);
    fp4::quantize_batch_tokens(m.mixed32_ok ? m.mixed : nullptr, m.mixed_h, T, (int) N, (int) FF, fp.a4x, fp.gsx, m.cs);
    fused::group(m.ids, T * K, (int) K, E, fp.grp, m.slot_dev, m.src_dev, m.cs);
    // Tables layout in moe_fused.cu: cnt[E] at offset 0, off[E + 1] immediately after at offset E.
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(fp.grp) + E;
    fp4::plan_blocks(off_dev, E, fp.tile_off, fp.blk_off, m.cs, fp.blk_gate, fp.map);
    // the TMA down product leaves BF16 slot rows in Dm's region
    const bool tma = fp4::tma_fits((int) N, (int) FF);
    const auto& f = lay.fmt[(size_t) l];
    const size_t per = (size_t) std::min<int>(fp4::kMaxBatch, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) cur_step];
    const size_t kend = seq_start[(size_t) cur_step + 1];
    // TP=2: the layer's batches run together (run_batches_tp), their down input scaled by both ranks' amax; every
    // expert is resident under TP
    const bool tp = m.tp_sync != nullptr;
    std::vector<fp4::Batch> tp_batches;
    for (int32_t e = 0; e < E;) {
        fp4::Batch b;
        const int32_t e0 = e;
        const size_t k0 = k;
        for (; e < E && e - e0 < fp4::kMaxBatch; ++e) {
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                b.blob[e - e0] = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    if (m.tp_sync != nullptr && m.cache != nullptr) {
                        b.blob[e - e0] = m.cache->device_slot(0);   // masked out (cnt[e] == 0, never read)
                    } else {
                        err = "prefill: an expert is neither resident nor streamed";
                        return false;
                    }
                } else {
                    b.blob[e - e0] = m.cache->device_slot(rs);
                    if (b.blob[e - e0] == nullptr) {
                        err = "prefill: a resident expert's slot is past the expert cache's live end";
                        return false;
                    }
                    ++owner.stats_.experts_resident;
                }
            }
        }
        b.n = e - e0;
        b.bounds = off_dev + e0;
        b.tile_off = fp.tile_off + e0;
        b.blk_off = fp.blk_off + e0;
        b.blk_gate = fp.blk_gate + e0;
        b.map = fp.map;
        b.first = e0;
        b.ids = m.src_dev;
        b.a4x = fp.a4x;
        b.gsx = fp.gsx;
        b.tokens = T;
        b.total_rows = T * K;
        b.down_off = f.down_off;
        b.tail_off = f.bytes - f.tail;
        b.h_bf16 = reinterpret_cast<uint16_t*>(m.H);
        b.a4h = fp.a4h;
        b.gsh = fp.gsh;
        b.dm = m.Dm;
        b.n_embd = (int) N; b.ff = (int) FF;
        if (tma) b.dm16 = reinterpret_cast<uint16_t*>(m.Dm);
        if (k > k0) {
            if (!wait_issued(k - 1) || !chunk.wait_copy((int) ((k - 1) % (size_t) m.ring))) return false;
        }
        core::progress_beat();
        if (tp && k == k0) { tp_batches.push_back(b); continue; }
        if (tp) { err = "prefill: a streamed expert under gpu-mode tensor"; return false; }
        fp4::run_batch(b, m.cs);
        if (chunk.expert_steps) {
            int32_t of[fp4::kMaxBatch];
            const float* scale[fp4::kMaxBatch];
            for (int i = 0; i < b.n; ++i) {
                of[i] = e0 + i;
                scale[i] = reinterpret_cast<const float*>(b.blob[i] + b.tail_off) + 2;   // s_down
            }
            chunk.adapt_experts(l, of, b.n, T * K * b.n / E, b.bounds, b.h_bf16, basalt::adapter::Num::BF16, 0, m.Dm,
                                tma ? basalt::adapter::Num::BF16 : basalt::adapter::Num::F32, scale);
        }
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            if (!chunk.record_used(rel, m.cs)) return false;
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    if (tp) {   // E > 0: never empty, so both ranks reach the exchange
        fp4::TpAmax h;
        h.buf = m.tp_amax;
        h.rank = m.tp_sync->rank;
        h.user = (void*) m.tp_sync;
        h.slot = m.slot_dev;
        h.exchange = tp_amax_exchange;
        fp4::run_batches_tp(tp_batches.data(), (int) tp_batches.size(), h, m.cs);
    }
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::fp4_flush() {
    if (fp4_n == 0) return true;
    if (gg_nslots > 0 && !experts.chunk.wait_copy(gg_slots[gg_nslots - 1])) return false;
    const Fp4Ptrs fp = fp4_ptrs(m.Xq, m.Hq, m.T, m.g->n_expert);
    // runs of consecutive experts of at most the rows H holds: H indexes a run's own rows, the
    // layer's Dm and row -> token table the absolute ones
    fp4::Group fg;
    fg.n = fp4_n;
    for (int i = 0; i < fp4_n; ++i) fg.blob[i] = fp4_blob[i];
    fg.bounds_host = m.bounds_host.data() + fp4_j0;
    fg.bounds_dev = m.bounds_dev + fp4_j0;
    fg.ids = m.src_dev; fg.a4x = fp.a4x; fg.gsx = fp.gsx; fg.tokens = T;
    fg.down_off = lay.fmt[(size_t) l].down_off;
    fg.tail_off = lay.fmt[(size_t) l].bytes - lay.fmt[(size_t) l].tail;
    fg.h = m.H; fg.dm = m.Dm;
    fg.n_embd = (int) N; fg.ff = (int) FF;
    fg.a4h = fp.a4h; fg.gsh = fp.gsh; fg.toh = fp.toh; fg.rel = fp.rel;
    if (!chunk.expert_steps) fp4::run_group(fg, (int64_t) group_rows_cap((size_t) m.T), m.cs);
    else
        for (int i0 = 0; i0 < fg.n;) {   // the same runs: H holds one at a time
            const int n = fp4::run_length(fg, i0, (int64_t) group_rows_cap((size_t) m.T));
            fp4::run_experts(fg, i0, n, m.cs);
            const float* scale[MMQ_GROUP];
            for (int i = 0; i < n; ++i) scale[i] = reinterpret_cast<const float*>(fg.blob[i0 + i] + fg.tail_off) + 2;   // s_down
            chunk.adapt_experts(l, order.data() + fp4_j0 + (size_t) i0, n, fg.bounds_host[i0 + n] - fg.bounds_host[i0], fg.bounds_dev + i0, m.H,
                                fp4::group_h_f16() ? basalt::adapter::Num::F16 : basalt::adapter::Num::F32, fg.bounds_host[i0], m.Dm, basalt::adapter::Num::F32, scale);
            i0 += n;
        }
    if (gg_nslots > 0) {   // the blobs are read: give the ring slots back
        const int rel_slot = gg_slots[gg_nslots - 1];
        if (!experts.chunk.record_used(rel_slot, m.cs)) return false;
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_fp4(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    // groups of MMQ_GROUP experts: the streamed walk's, and the staged walk's, whose ring
    // holds two groups (each copy is waited for before its expert joins the group)
    if ((group_gather || !stream_all) && j % MMQ_GROUP != MMQ_GROUP - 1 && j + 1 < order.size())
        return true;
    return fp4_flush();

}

}  // namespace basalt::prefill
