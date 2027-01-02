// The prompt path's STQ-Trellis (PAIR1) experts on the fused on-the-fly FP16->FP16 block-MMA kernels
// (prefill/moe_stq.hpp): weights stay compressed in each expert's blob across all 36 PAIR1 formats (including untied
// gate/up rates), with no intermediate dequantized weight buffer and no second weight rounding. Every chunk size takes
// it: streamed layers grouped on the GPU (stq_flat), the others in the host-planned groups of Group::compute_stq.
#include "experts.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_stq.hpp"

#include <algorithm>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

struct StqItem {
    int32_t expert;
    const uint8_t* blob;
    int32_t row0;
    int32_t n_rows;
};

// Packs arbitrary expert slices into bounded stq::Batch launches (<= stq::kMaxGroup experts and <= p.cap_rows rows
// each), slicing any single expert whose row count exceeds p.cap_rows so scratch can never overflow under router skew.
void run_stq_items(const StqPtrs& p, const basalt::kernels::cpu::ExpertLayout& lay, int64_t l,
                   const StqItem* items, int n_items, const float* x, const int32_t* src_ids, float* dm,
                   bool need_hf, cudaStream_t cs) {
    stq::RunArgs args;
    args.n_embd = N;
    args.n_ff = FF;
    args.cap_rows = p.cap_rows;
    args.max_group = stq::kMaxGroup;
    args.x = x;
    args.src_ids = src_ids;
    args.dm = dm;
    args.h_out = need_hf ? p.hf : nullptr;
    args.scratch = p.scratch;
    args.swiglu_limit = lay.fmt[(size_t) l].swiglu_limit;

    stq::Batch batch;
    int64_t batch_rows = 0;
    auto flush_batch = [&]() {
        if (batch.n == 0) return;
        stq::run(batch, args, cs);
        batch.n = 0;
        batch_rows = 0;
    };

    for (int i = 0; i < n_items; ++i) {
        const StqItem& it = items[i];
        if (it.n_rows <= 0) continue;
        const int gt = lay.gu_type(l, it.expert);
        const int ut = lay.up_type(l, it.expert);
        const int dt = lay.d_type(l, it.expert);
        const stq::Expert ex = stq::make_expert(gt, ut, dt, N, FF, it.blob);
        int32_t rem = it.n_rows;
        int32_t r0 = it.row0;
        while (rem > 0) {
            if (batch.n >= stq::kMaxGroup || (batch.n > 0 && batch_rows + rem > p.cap_rows)) {
                flush_batch();
            }
            const int32_t take = (int32_t) std::min<int64_t>(rem, p.cap_rows - batch_rows);
            const int slot = batch.n++;
            batch.ex[slot] = ex;
            batch.row0[slot] = r0;
            batch.n_rows[slot] = take;
            batch_rows += take;
            r0 += take;
            rem -= take;
            if (batch.n >= stq::kMaxGroup || batch_rows >= p.cap_rows) flush_batch();
        }
    }
    flush_batch();
}

}  // namespace

bool Prefill::Run::Chunk::Experts::stq_flat() {
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt STQ experts on fused FP16 block-MMA (GPU-grouped)");
    }
    const int E = (int) m.g->n_expert;
    const StqPtrs p = stq_ptrs(m.Xq, m.H, m.GU, m.T);
    const float* x = m.mixed32(T, m.cs);
    fused::group(m.ids, T * K, (int) K, E, p.grp, m.slot_dev, m.src_dev, m.cs);
    // moe_fused.hpp's tables: cnt[E], then off[E + 1] (each expert's first row, absolute)
    const int32_t* off_dev = reinterpret_cast<const int32_t*>(p.grp) + E;
    if (m.off.size() < (size_t) E + 1) m.off.resize((size_t) E + 1);
    int32_t* off_host = (m.grp_host && m.grp_n >= 3 * m.grp_tk + (size_t) E + 1) ? (m.grp_host + 3 * m.grp_tk)
                                                                                 : m.off.data();
    if (cudaMemcpyAsync(off_host, off_dev, (size_t) (E + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, m.cs) !=
        cudaSuccess) {
        err = "prefill: copy STQ expert offsets";
        return false;
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = "prefill: sync STQ expert offsets";
        return false;
    }

    const size_t per = (size_t) std::min<int>(stq::kMaxGroup, std::max(1, m.ring / 3));
    size_t k = seq_start[(size_t) l];
    const size_t kend = seq_start[(size_t) l + 1];
    StqItem items[stq::kMaxGroup];

    for (int32_t e = 0; e < E;) {
        const int32_t e0 = e;
        const size_t k0 = k;
        int n_items = 0;
        for (; e < E && e - e0 < stq::kMaxGroup; ++e) {
            const uint8_t* blob = nullptr;
            if (k < kend && seq[k].e == e) {
                if (k - k0 == per) break;
                blob = m.stage_dev[k % (size_t) m.ring];
                ++k;
            } else {
                const int32_t rs = m.host_res && m.cache ? m.host_res[(size_t) l * (size_t) E + (size_t) e] : -1;
                if (rs < 0) {
                    err = "prefill: an expert is neither resident nor streamed";
                    return false;
                }
                blob = m.cache->device_slot(rs);
                if (blob == nullptr) {
                    err = "prefill: a resident expert's slot is past the expert cache's live end";
                    return false;
                }
                ++owner.stats_.experts_resident;
            }
            const int32_t r0 = off_host[e];
            const int32_t cnt = off_host[e + 1] - r0;
            if (cnt > 0) items[n_items++] = StqItem{e, blob, r0, cnt};
        }
        const int n_ex = e - e0;
        if (k > k0) {   // one copy stream, in order: the batch's last blob covers the others
            if (!wait_issued(k - 1) || !chunk.wait_copy((int) ((k - 1) % (size_t) m.ring))) return false;
        }
        core::progress_beat();
        if (n_items > 0) {
            run_stq_items(p, lay, l, items, n_items, x, m.src_dev, m.Dm, chunk.expert_steps, m.cs);
            if (chunk.expert_steps) {
                const int64_t batch_rows = (int64_t) off_host[e0 + n_ex] - (int64_t) off_host[e0];
                std::vector<int32_t> of((size_t) n_ex);
                for (int i = 0; i < n_ex; ++i) of[(size_t) i] = e0 + i;
                chunk.adapt_experts(l, of.data(), n_ex, batch_rows, off_dev + e0, p.hf, basalt::adapter::Num::F32, 0,
                                    m.Dm, basalt::adapter::Num::F32);
            }
        }
        if (k > k0) {
            const int rel = (int) ((k - 1) % (size_t) m.ring);
            if (!chunk.record_used(rel, m.cs)) return false;
            for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
            consumed = k;
            give_back(consumed);
        }
    }
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::stq_flush() {
    if (fp4_n == 0) return true;
    if (static bool said = false; !said) {
        said = true;
        basalt::log::info("basalt", "prompt STQ experts on fused FP16 block-MMA");
    }
    // Wait on every streamed slot individually: an ahead_slot may have been copied in an earlier layer.
    for (int i = 0; i < gg_nslots; ++i)
        if (!experts.chunk.wait_copy(gg_slots[i])) return false;
    const StqPtrs p = stq_ptrs(m.Xq, m.H, m.GU, m.T);
    const float* x = m.mixed32(T, m.cs);
    StqItem items[MMQ_GROUP];
    for (int i = 0; i < fp4_n; ++i) {
        const int32_t ex = order[fp4_j0 + (size_t) i];
        const int32_t r0 = m.bounds_host[fp4_j0 + (size_t) i];
        const int32_t cnt = m.bounds_host[fp4_j0 + (size_t) i + 1] - r0;
        items[i] = StqItem{ex, fp4_blob[i], r0, cnt};
    }
    run_stq_items(p, lay, l, items, fp4_n, x, m.src_dev, m.Dm, chunk.expert_steps, m.cs);
    if (chunk.expert_steps) {
        const int64_t rows = m.bounds_host[fp4_j0 + (size_t) fp4_n] - m.bounds_host[fp4_j0];
        chunk.adapt_experts(l, order.data() + fp4_j0, fp4_n, rows, m.bounds_dev + fp4_j0, p.hf,
                            basalt::adapter::Num::F32, 0, m.Dm, basalt::adapter::Num::F32);
    }
    if (gg_nslots > 0) {
        const int rel_slot = gg_slots[gg_nslots - 1];
        if (!experts.chunk.record_used(rel_slot, m.cs)) return false;
        for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel_slot;
        gg_nslots = 0;
    }
    fp4_n = 0;
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::compute_stq(size_t j, const uint8_t* blob_dev, int slot) {
    if (fp4_n == 0) fp4_j0 = j;
    fp4_blob[fp4_n++] = blob_dev;
    if (slot >= 0) gg_slots[gg_nslots++] = slot;
    if (!stream_all && j % MMQ_GROUP != MMQ_GROUP - 1 && j + 1 < order.size()) return true;
    return stq_flush();
}

}  // namespace basalt::prefill
