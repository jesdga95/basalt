// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/mx_vhead.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <exception>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>({(int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim,
                              2 * (int64_t) g.n_embd});   // the MTP block's concatenated input too
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
// `batch`: every row on the window kernels. `reuse` packs the allocated layout, not the tier's placement budget.
// `cap_scores` bounds decode score scratch to 16 MiB (at least one full-context row); callers pass/loop when rows*keys > score_cap.
// Otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp).
constexpr int64_t kDecodeScoreCapFloats = 4ll << 20;

template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false, bool reuse = false,
              bool cap_scores = false) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    // Prompt chunks finish the routed branch before the mixer and the shared MLP. Window branches can overlap.
    const bool chunk = R > kRows && !batch;
    w.prompt = chunk;
    // Changing the tier's budget would change which experts decode on the CPU after the prompt.
    const bool share = chunk && reuse;
    const int64_t hidden = R * E;
    const size_t proj = (size_t) R * proj_width(g) * sizeof(float);
    const size_t planes = chunk ? ExpertBufs::hidden_bytes(g, R) : 0;
    // A block uses either DeltaProduct or sparse attention.
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    const int64_t out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    // The expert outputs, sparse attention outputs and final rows are live at different times.
    // Only the convolution needs the whole projection at once.
    const int64_t conv = (int64_t) R * g.gdp.conv_cols(), pairs = P * g.n_latent;
    const int64_t prefix = std::max(att + (int64_t) 2 * R * g.head_dim, 2 * hidden);
    const int64_t front = std::max((int64_t) ((planes + 255) / 256 * 64), prefix);
    const int64_t tail = std::max({att, pairs, hidden});
    const bool split = share && front % 64 == 0 && front + tail <= (int64_t) (proj / sizeof(float));
    // The router and MLP finish reading their inputs before their products write the hidden planes.
    // Keep xr beyond QKV and the MTP concat, before the final rows. The two indexer buffers then share xa.
    const bool pack = split && prefix % 64 == 0 && prefix + hidden <= front && out % 64 == 0 && 2 * out <= hidden;
    // Once the experts have been combined their rows can hold the update. Keep it past both
    // the sparse attention output and the final rows, which can be live with the update.
    const int64_t offset = std::max(att, hidden), history = g.gdp.history_floats(R);
    const int64_t records = (int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n());
    const bool overlay = split && offset % 64 == 0 && offset + hidden <= tail && (hidden - records) % 64 == 0 &&
                         std::max({history, out, hidden / 2}) + records <= hidden;
    w.xa = f(hidden), w.xr = pack ? nullptr : f(hidden);
    if (!share) w.xf = f(hidden);
    w.upd = overlay ? nullptr : f(hidden), w.routed = f(hidden);
    auto temp = [&](int64_t n, float* reuse_row) { return share && n <= hidden ? reuse_row : f(n); };
    if (!share) w.hn = f(hidden);
    w.proj = (float*) a(std::max(proj, planes));
    if (pack && w.proj) w.xr = w.proj + prefix;
    if (share) w.xf = w.xr;
    // The last read of xa is the decay projection. The convolution history dies before the scan writes go.
    if (split) w.conv = temp(history, w.xa);
    else w.conv = f(share ? std::max(history, tail) : std::max(conv, chunk ? att : 0));
    float* scratch = split && w.proj ? w.proj + front : w.conv;
    if (share) w.hn = scratch;
    if (overlay && scratch) w.upd = scratch + offset;
    // Keep the decay records past the BF16 input in the first half of xa, the history and the scan output.
    // The MXFP8 input in the second half is dead by the time the decay product writes its records.
    w.ab = overlay && w.xa ? w.xa + (hidden - records) : temp(records, w.upd);
    w.go = temp(out, w.xa);
    w.xln = share ? w.xr : f(hidden);
    w.iq = chunk ? w.go : f(idx), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = chunk ? (pack && w.xa ? w.xa + out : temp(out, w.xr)) : f(idx);
    w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = chunk ? scratch : f(att);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t RW = batch ? R : std::min(R, kRows);   // a window's rows
    w.ffh = f((chunk && g.adapter_rank > 0 ? std::min(R, kAdaptedRows) : RW) * wide);
    w.xq = a(q8_bytes(RW, wide));
    w.xp = batch && R > kRows ? a(bk::native_mxfp8_packed_bytes((int) ((wide + 127) / 128 * 128), R)) : nullptr;
    // The router and latent projection finish before the expert rows arrive. If those rows
    // cover the update, combine into the spent router input instead.
    const int64_t logits = (int64_t) R * g.n_expert, latent = (int64_t) R * g.n_latent;
    const bool fit = share && logits + latent <= hidden && logits % 64 == 0;
    w.rlog = fit ? w.upd : f(logits), w.rw = f(P);
    w.lat = fit ? (w.upd ? w.upd + logits : nullptr) : f(latent);
    w.latn = overlay && fit ? w.xr : share ? w.lat : f(latent);
    w.ids = (int32_t*) a((size_t) P * 4);
    w.exq = a(q8_bytes(R, g.n_latent));
    w.ex_ptr = (unsigned long long*) a((size_t) P * 8);
    w.ex_start = (int32_t*) a((size_t) (P + 2) * 4);
    w.ex_ng = (int32_t*) a(4);
    w.ex_dst = (int32_t*) a((size_t) P * 4);
    w.ex_tok = (int32_t*) a((size_t) P * 4);
    {
        bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
        bk::native_expert_gateless(L, g.clamp);
        w.ex_scr = a(bk::native_expert_scratch_bytes(L, RW * g.n_used));   // a window's
    }
    w.ex_rows = share ? scratch : f(pairs);
    // a window's passes are its rows; a prompt slice's as many rows as 64 MiB of scores hold (up to 1,024)
    const int64_t raw_scores = (int64_t) std::min(R, kRows) * context;
    w.score_cap = chunk ? std::max<int64_t>(raw_scores, (int64_t) 1 << 24)
                : cap_scores ? std::max<int64_t>(context, std::min<int64_t>(raw_scores, kDecodeScoreCapFloats))
                             : raw_scores;
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    // Batched selection leaves only sel live. The attention kernels wait on that same stream before writing
    // their partials, so they can overwrite the scores, even when the indexer took several tiles.
    const size_t attention = attn_scratch_bytes(batch ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context);
    const bool share_scores = batch && reuse;
    w.scores = share_scores ? static_cast<float*>(a(std::max(attention, (size_t) w.score_cap * sizeof(float))))
                            : temp(w.score_cap, w.upd);
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = share_scores ? w.scores : a(attention);
    const int top_rows = batch ? R : w.pass;
    w.top_scr = a(idx_local_cand_bytes(top_rows, g.top_k) +
                  std::max<size_t>(idx_topk_scratch_bytes(top_rows, g.top_k, context), 256));
    w.io = (int32_t*) a((size_t) (g.adapter_rank > 0 ? 3 : 2) * R * 4);
    if (g.adapter_rank > 0) {
        w.ad_z = f((int64_t) bk::adapter::scratch_floats(bk::adapter::kMaxDests, R, g.adapter_rank));
        w.ad_zr = f((int64_t) bk::adapter::scratch_floats(1, R, g.adapter_rank));
    }
}

// A session's per-position cells, side by side in one range of its KV pool (core::PooledKv::add_cells): each sparse
// attention layer's key/value row and indexer key, then the MTP block's.
std::vector<uint64_t> cell_sizes(const Geometry& g, KvFmt kv, bool mtp) {
    std::vector<uint64_t> per;
    for (int i = 0; i < g.sdsa_layers(); ++i) per.insert(per.end(), {(uint64_t) kv_row_bytes(kv), (uint64_t) kIdxRowBytes});
    if (mtp) per.insert(per.end(), {(uint64_t) kv_row_bytes(KvFmt::Bf16), (uint64_t) kIdxRowBytes});
    return per;
}

// A session's own state, one fixed region of its KV pool (core::PooledKv::add_fixed), backed with its first position: the
// DeltaProduct states and records, its window's logits and final states, its picks, its drafter's own rows.
struct Own {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

template <class A>
void lay_own(Own& o, const Geometry& g, int rows, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * rows * cc), o.rec_conv = f((int64_t) ng * rows * cc), o.rec_ab = f((int64_t) ng * rows * ab);
    o.logits = f((int64_t) rows * g.n_vocab);
    o.h_last = f((rows + 1) * E);   // the previous state followed by the window, contiguous for MTP history
    o.pick = (int32_t*) a(4 * 2 * rows);
}

// A bump allocator over a region (null: counting only), 256-byte aligned pieces.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[16];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// The MTP chain's non-Work scratch (one row), shared by the sessions. Work aliases the shared work arena.
// Without `need_logits` no head logits or their log probabilities' scratch, without `need_screen` no head screen scratch.
template <class A>
void lay_draft_shared(Drafts& d, const Geometry& g, A&& a, bool need_screen = true, bool need_logits = true) {
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E);
    d.logits = need_logits ? f(g.n_vocab) : nullptr;
    d.lp_scr = need_logits ? f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab)) : nullptr;
    d.screen = need_screen ? a(bk::mx_screen_scratch_bytes(g.n_vocab)) : nullptr;
}
// ... and each session's own: its chain's positions and tokens, its picks' log probabilities.
template <class A>
void lay_draft_own(Drafts& d, A&& a) {
    d.lp = (float*) a((size_t) kMaxDrafts * bk::kLogprobStride * 4);
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}
// The bytes of a session's fixed region.
uint64_t fixed_bytes(const Geometry& g, bool mtp, int rows) {
    Bump b;
    Own o;
    lay_own(o, g, rows, b);
    if (mtp) {
        Drafts d;
        lay_draft_own(d, b);
    }
    return b.at;
}

size_t lp_floats(const Geometry& g, int rows) {
    return bk::row_logprobs_scratch_floats(rows, g.n_vocab) + (size_t) rows * bk::kLogprobStride;
}

}  // namespace

uint64_t prompt_work_bytes(const Geometry& g, int R, int64_t context, bool share) {
    Work w;
    uint64_t sum = 0;
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
        return nullptr;
    }, false, share);
    return sum;
}

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers& bufs) {
    bool ok = true;
    lay_work(w, g, R, context, [&](size_t b) { return bufs.take(b, ok); }, false, true);
    // PromptPath::alloc_all distinguishes a recoverable allocation failure from other CUDA errors.
    return ok;
}

uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    for (const uint64_t b : cell_sizes(g, kv, mtp)) sum += (b + 15) / 16 * 16;
    return sum;
}

uint64_t slot_bytes(const Geometry& g, bool mtp, int rows) {
    return fixed_bytes(g, mtp, rows) + (64ull << 20);   // and its windows' graphs
}

// The batched drafter's rows (BatchScratch::dr), `rows` at most.
template <class A>
void lay_batch_drafts(BatchScratch& b, const Geometry& g, int rows, A&& a) {
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    b.dr.io = (int32_t*) a((size_t) (2 * kMaxDrafts + 1) * rows * 4);
    b.dr.hin = f(rows * E), b.dr.cat = f(rows * 2 * E), b.dr.x = f(rows * E), b.dr.res = f(rows * E);
    b.dr.lp = f((int64_t) kMaxDrafts * rows * bk::kLogprobStride);
    b.dr.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(rows, g.n_vocab));
}

// The batch's row tables: each sparse attention layer's (and the MTP block's) cache of every row.
template <class A>
void lay_row_kv(BatchScratch& b, const Geometry& g, A&& a) {
    const size_t ptrs = (size_t) (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*);
    b.row_kv = (const uint8_t**) a(ptrs);
    b.row_tail_data = (const uint8_t**) a(ptrs);
    b.row_tail_tags = (int32_t**) a(ptrs);
    b.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    b.seg_of = (uint8_t*) a((size_t) kBatchCap);
    b.tap_row = (float**) a((size_t) kBatchCap * sizeof(float*));
    b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
    b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
}

// Shared layout sizing for batch_bytes() and batch_init(): all Work instances (b.w, b.solo, b.draft.w) alias one
// bump-allocated arena because every window/batch/draft/settle call executes serially on the model stream pair.
// Non-Work draft state (hin/cat/x/res/logits/lp_scr/screen) and batch tables stay disjoint in one aux arena.
void measure_batch_arenas(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp, bool need_lp,
                        bool need_draft_screen, bool need_draft_logits, bool need_logits,
                        uint64_t& work_bytes, uint64_t& aux_bytes) {
    Bump wb;
    Work w;
    if (rows > 0) {
        lay_work(w, g, rows, context, wb, true, true, true);
        if (verify_rows > rows) {
            Bump sb;
            lay_work(w, g, verify_rows, context, sb, true, true, true);
            wb.at = std::max(wb.at, sb.at);
        }
    } else {
        lay_work(w, g, verify_rows, context, wb, true, true, true);
    }
    if (mtp) {
        Bump db;
        lay_work(w, g, 1, context, db, false, false, true);
        wb.at = std::max(wb.at, db.at);
    }
    Bump ab;
    if (mtp) {
        Drafts d;
        lay_draft_shared(d, g, ab, need_draft_screen, need_draft_logits);
    }
    if (need_lp) ab(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        if (need_logits) ab((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        if (mtp) lay_batch_drafts(b, g, rows, ab);
        lay_row_kv(b, g, ab);
    }
    work_bytes = wb.at;
    aux_bytes = ab.at;
}

uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp, bool need_draft_screen,
                     bool need_draft_logits, bool need_logits, bool need_graph_reserve) {
    uint64_t work_b = 0, aux_b = 0;
    measure_batch_arenas(g, rows, verify_rows, context, true, need_lp, need_draft_screen, need_draft_logits, need_logits,
                         work_b, aux_b);
    const uint64_t total = core::cuda_malloc_bytes(work_b) + (aux_b > 0 ? core::cuda_malloc_bytes(aux_b) : 0);
    return total + PromptPath::bytes(g, context) + (rows > 0 && need_graph_reserve ? 256ull << 20 : 0);
}

uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp) {
    uint64_t work_b = 0, aux_b = 0;
    measure_batch_arenas(g, rows, verify_rows, context, mtp, true, true, true, true, work_b, aux_b);
    return core::cuda_malloc_bytes(work_b) + (aux_b > 0 ? core::cuda_malloc_bytes(aux_b) : 0);
}

BatchScratch::~BatchScratch() {
    for (cudaEvent_t& e : stage_ev)
        if (e) cudaEventDestroy(e);
    shared.graphs.clear();
    tp_batch_graphs.clear();
    tp_draft_graphs.clear();
    for (void* p : bufs) cudaFree(p);
    if (io_h) cudaFreeHost(io_h);
    if (dr.io_h) cudaFreeHost(dr.io_h);
    if (row_kv_h) cudaFreeHost(row_kv_h);
    if (row_idx_h) cudaFreeHost(row_idx_h);
    if (row_tail_data_h) cudaFreeHost(row_tail_data_h);
    if (row_tail_tags_h) cudaFreeHost(row_tail_tags_h);
    if (sseg_h) cudaFreeHost(sseg_h);
    if (gseg_h) cudaFreeHost(gseg_h);
    if (seg_of_h) cudaFreeHost(seg_of_h);
    if (tap_row_h) cudaFreeHost(tap_row_h);
    if (tp_head_idx_h) cudaFreeHost(tp_head_idx_h);
    if (tp_div_h) cudaFreeHost(tp_div_h);
    if (picks_h) cudaFreeHost(picks_h);
    if (r1_logits_host) cudaFreeHost(r1_logits_host);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp, std::string& err,
                bool need_lp, bool need_draft_screen, bool need_draft_logits, bool need_logits) {
    b.shared.set_slots(slots);
    uint64_t work_b = 0, aux_b = 0;
    measure_batch_arenas(g, rows, verify_rows, context, mtp, need_lp, need_draft_screen, need_draft_logits, need_logits,
                         work_b, aux_b);
    bool ok = true;
    auto* work_base = static_cast<uint8_t*>(core::device_take(b.bufs, work_b, ok));
    auto* aux_base = aux_b > 0 ? static_cast<uint8_t*>(core::device_take(b.bufs, aux_b, ok)) : nullptr;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
    }
    Bump wb{work_base, 0};
    if (rows > 0) {
        lay_work(b.w, g, rows, context, wb, true, true, true);
        if (verify_rows <= rows) {
            b.solo = b.w;
            b.solo.R = verify_rows;
        } else {
            Bump sb{work_base, 0};
            lay_work(b.solo, g, verify_rows, context, sb, true, true, true);
        }
    } else {
        lay_work(b.solo, g, verify_rows, context, wb, true, true, true);
    }
    if (mtp) {
        Bump db{work_base, 0};
        lay_work(b.draft.w, g, 1, context, db, false, false, true);
    }
    Bump ab{aux_base, 0};
    if (mtp) lay_draft_shared(b.draft, g, ab, need_draft_screen, need_draft_logits);
    if (need_lp) b.lp = (float*) ab(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        if (need_logits) b.logits = (float*) ab((size_t) rows * g.n_vocab * 4);
        if (mtp) lay_batch_drafts(b, g, rows, ab);
        lay_row_kv(b, g, ab);
    }
    if (rows <= 0) return true;
    for (cudaEvent_t& e : b.stage_ev)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (cudaHostAlloc((void**) &b.io_h, batch_io_slot_offset(kStage, rows) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        b.io_h = nullptr;
        err = "cannot pin the batch window's staging";
        return false;
    }
    if (cudaHostAlloc((void**) &b.gseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg), cudaHostAllocDefault) != cudaSuccess) {
        b.gseg_h = nullptr;
        err = "cannot pin the batch's segment tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.seg_of_h, (size_t) kStage * kBatchCap, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &b.tap_row_h, (size_t) kStage * kBatchCap * sizeof(float*), cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the batch's row destinations";
        return false;
    }
    const size_t row_tab_bytes = (size_t) kStage * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*);
    if (cudaHostAlloc((void**) &b.row_kv_h, row_tab_bytes, cudaHostAllocDefault) != cudaSuccess) {
        b.row_kv_h = nullptr;
        err = "cannot pin the batch's row tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.row_tail_data_h, row_tab_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &b.row_tail_tags_h, row_tab_bytes, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the batch's row cache tables";
        return false;
    }
    if (cudaHostAlloc((void**) &b.picks_h, (size_t) kBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        b.picks_h = nullptr;
        err = "cannot pin the batch's picks";
        return false;
    }
    if (mtp && cudaHostAlloc((void**) &b.dr.io_h, (size_t) (2 * kMaxDrafts + 1) * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
        b.dr.io_h = nullptr;
        err = "cannot pin the batched drafter's staging";
        return false;
    }
    return true;
}

template <class A>
static void lay_tp_batch_aux(BatchScratch& b, const Geometry& g, int rank, int batch_rows, int verify_rows, int slots,
                             int64_t draft_head_rows, bool mtp, bool vhead, A&& a) {
    const int head_cap = std::max(batch_rows, verify_rows);
    // Keep rank 0 P2P-writable logits at offset 0 of the single bump arena.
    if (rank == 0) b.logits = (float*) a((size_t) head_cap * (size_t) g.n_vocab * sizeof(float));
    const int64_t hrows = rank == 0 ? (g.n_vocab / 2) : (g.n_vocab - g.n_vocab / 2);
    if (rank == 1 || bk::tp_head_striped(g.n_vocab))
        b.r0_logits = (float*) a((size_t) head_cap * (size_t) hrows * sizeof(float));
    const size_t ptrs = (size_t) (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*);
    b.row_idx = (const uint8_t**) a(ptrs);
    b.sseg = (SdsaSeg*) a((size_t) (g.sdsa_layers() + 1) * bk::kWindowSegsMax * sizeof(SdsaSeg));
    b.tp_head_idx = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
    b.keep0_d = (int32_t*) a(sizeof(int32_t));
    b.tp_keep_d = (int32_t*) a(sizeof(int32_t));
    b.tp_div_d = (int32_t*) a((size_t) 3 * kTpMaxSlots * sizeof(int32_t));
    if (vhead) b.tp_vhead_scr = a(bk::mx_vhead_scratch_bytes());
    if (mtp && draft_head_rows > 0) {
        const int ds_cols = std::min(slots, kTpMaxSlots);
        const size_t scr_b = (bk::mx_screen_scratch_bytes_batch(draft_head_rows, ds_cols) + 255) & ~(size_t) 255;
        b.dr.screen = a(scr_b + (size_t) ds_cols * sizeof(bk::MxScreenPartial));
    }
}

uint64_t tp_batch_aux_bytes(const Geometry& g, int rank, int batch_rows, int verify_rows, int slots, int64_t draft_head_rows,
                            bool mtp, bool vhead) {
    if (batch_rows <= 0) return 0;
    Bump bump;
    BatchScratch b;
    lay_tp_batch_aux(b, g, rank, batch_rows, verify_rows, slots, draft_head_rows, mtp, vhead, bump);
    return core::cuda_malloc_bytes(bump.at);
}

bool tp_batch_aux_init(BatchScratch& b, const Geometry& g, int rank, int batch_rows, int verify_rows, int slots,
                       int64_t draft_head_rows, bool mtp, bool vhead, std::string& err) {
    if (batch_rows <= 0) return true;
    Bump count;
    BatchScratch tmp;
    lay_tp_batch_aux(tmp, g, rank, batch_rows, verify_rows, slots, draft_head_rows, mtp, vhead, count);
    bool ok = true;
    auto* base = static_cast<uint8_t*>(core::device_take(b.bufs, count.at, ok));
    if (ok) {
        Bump bump{base, 0};
        lay_tp_batch_aux(b, g, rank, batch_rows, verify_rows, slots, draft_head_rows, mtp, vhead, bump);
    }
    if (ok) ok = cudaMemset(b.keep0_d, 0, sizeof(int32_t)) == cudaSuccess;
    if (ok && b.tp_vhead_scr) ok = cudaMemset(b.tp_vhead_scr, 0, bk::mx_vhead_scratch_bytes()) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for tensor-mode shared batch buffers";
        return false;
    }
    const size_t row_tab_bytes = (size_t) kStage * (g.sdsa_layers() + 1) * kBatchCap * sizeof(void*);
    const size_t sseg_bytes = (size_t) kStage * (g.sdsa_layers() + 1) * bk::kWindowSegsMax * sizeof(SdsaSeg);
    if (cudaHostAlloc((void**) &b.row_idx_h, row_tab_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &b.sseg_h, sseg_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &b.tp_head_idx_h, (size_t) kStage * kBatchCap * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        (rank == 0 && cudaHostAlloc((void**) &b.tp_div_h, (size_t) 3 * kTpMaxSlots * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot pin tensor-mode batch auxiliary tables";
        return false;
    }
    return true;
}

// The sessions' one stream, the prompt path and the batch window's scratch.
bool Mistral5Model::shared_init(std::string& err) {
    if (tp2_) return shared_init_tp2(err);
    int prio_least = 0, prio_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
    // Let the mixer's short kernels run between waves of the routed products.
    if (cudaStreamCreateWithPriority(&stream_[0], cudaStreamNonBlocking, prio_greatest) != cudaSuccess ||
        cudaStreamCreateWithPriority(&side_[0], cudaStreamNonBlocking, 0) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    if (cudaEventCreateWithFlags(&fork_ev_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&join_ev_[0], cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create an event";
        return false;
    }
    prompt_ = std::make_unique<PromptPath>(*this);
    if (!prompt_->init(err)) return false;
    batch_[0] = std::make_unique<BatchScratch>();
    return batch_init(*batch_[0], geo(), batch_rows_, verify_rows_, ctx_, slots_, mtp_, err);
}

Session::~Session() {
    if (m_.tp2()) {
        destroy_tp2();
        return;
    }
    if (stream_) cudaStreamSynchronize(stream_);
    m_.unregister_session(this);
    if (backed_ > 0 || pk_.backed() > 0) pk_.trim(0, m_.kv_pool());
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

bool Session::init(std::string& err) {
    if (m_.tp2()) return init_tp2(err);
    stream_ = m_.stream();   // every session's: a slot's work never runs beside another's on the shared buffers
    side_ = m_.side(), fork_ev_ = m_.fork_ev(), join_ev_ = m_.join_ev();
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    w_ = m_.batch().solo;
    // the cells: when kv_host_vmm is on, split the small indexer keys (full-context linear scan) into fast VRAM and keep
    // each layer's K/V rows in its own contiguous host NUMA VMM array so prompt prefill can DMA a layer's whole K/V
    // slice sequentially into VRAM instead of issuing tens of millions of scattered PCIe reads.
    const bool mtp = m_.mtp() != nullptr;
    if (m_.kv_host_vmm()) {
        const int n_kv = g_.sdsa_layers() + (mtp ? 1 : 0);
        std::vector<uint64_t> idx_per((size_t) n_kv, (uint64_t) kIdxRowBytes);
        kv_layers_.clear();
        kv_layer_cs_.clear();
        kv_layers_.reserve((size_t) n_kv);
        kv_layer_cs_.reserve((size_t) n_kv);
        for (int i = 0; i < n_kv; ++i) {
            const KvFmt fmt = (mtp && i == g_.sdsa_layers()) ? KvFmt::Bf16 : m_.kv_fmt();
            const uint64_t row_b = (uint64_t) kv_row_bytes(fmt);
            uint8_t* p = (uint8_t*) pk_.add(row_b, m_.context(), err, /*host_vmm=*/true);
            if (!p) return false;
            kv_layers_.push_back(p);
            kv_layer_cs_.push_back((int64_t) row_b);
        }
        std::vector<void*> idx_at;
        idx_cs_ = pk_.add_cells(idx_per, m_.context(), idx_at, err, /*host_vmm=*/false);
        if (idx_cs_ == 0) return false;
        cs_ = kv_layer_cs_[0];
        cells_ = kv_layers_[0];
        idx_cells_ = (uint8_t*) *std::min_element(idx_at.begin(), idx_at.end());
        // Pack all layers' host-VMM VRAM cache rows then tag arrays into one allocation and init all tags to 0xff.
        const size_t tag_bytes = kv_tail_tag_bytes();
        size_t data_bytes = 0;
        for (int i = 0; i < n_kv; ++i) {
            const KvFmt fmt = (mtp && i == g_.sdsa_layers()) ? KvFmt::Bf16 : m_.kv_fmt();
            data_bytes += kv_tail_data_bytes(fmt);
        }
        const size_t all_tag_bytes = (size_t) n_kv * tag_bytes;
        const size_t total_tail = data_bytes + all_tag_bytes;
        uint8_t* tail_base = nullptr;
        if (total_tail > 0) {
            bool ok = true;
            tail_base = (uint8_t*) alloc(total_tail, ok);
            if (!ok || cudaMemsetAsync(tail_base + data_bytes, 0xff, all_tag_bytes, stream_) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "cannot allocate the host-VMM KV VRAM cache";
                return false;
            }
        }
        size_t data_off = 0;
        caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
        for (size_t i = 0; i < caches_.size(); ++i) {
            uint8_t* td = tail_base ? tail_base + data_off : nullptr;
            int32_t* tt = tail_base ? reinterpret_cast<int32_t*>(tail_base + data_bytes + i * tag_bytes) : nullptr;
            data_off += kv_tail_data_bytes(m_.kv_fmt());
            caches_[i] = SdsaCache{kv_layers_[i], (uint8_t*) idx_at[i], m_.kv_fmt(), kv_layer_cs_[i], idx_cs_, td, tt};
        }
        if (mtp) {
            uint8_t* td = tail_base ? tail_base + data_off : nullptr;
            int32_t* tt = tail_base ? reinterpret_cast<int32_t*>(tail_base + data_bytes + caches_.size() * tag_bytes) : nullptr;
            mtp_cache_ = SdsaCache{kv_layers_[caches_.size()], (uint8_t*) idx_at[caches_.size()],
                                   KvFmt::Bf16, kv_layer_cs_[caches_.size()], idx_cs_, td, tt};
        }
    } else {
        std::vector<void*> at;
        cs_ = pk_.add_cells(cell_sizes(g_, m_.kv_fmt(), mtp), m_.context(), at, err, false);
        if (cs_ == 0) return false;
        cells_ = (uint8_t*) *std::min_element(at.begin(), at.end());
        idx_cs_ = 0;
        idx_cells_ = nullptr;
        caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
        for (size_t i = 0; i < caches_.size(); ++i)
            caches_[i] = SdsaCache{(uint8_t*) at[2 * i], (uint8_t*) at[2 * i + 1], m_.kv_fmt(), cs_, 0};
        if (mtp) mtp_cache_ = SdsaCache{(uint8_t*) at[2 * caches_.size()], (uint8_t*) at[2 * caches_.size() + 1], KvFmt::Bf16, cs_, 0};
    }
    // the state: one fixed region, backed with the first position (its pages zeroed; settle(0) clears the states)
    uint8_t* fixed = (uint8_t*) pk_.add_fixed(fixed_bytes(g_, mtp, w_.R), err);
    if (!fixed) return false;
    Bump b{fixed, 0};
    Own o;
    lay_own(o, g_, w_.R, b);
    if (mtp) {
        const Drafts& d = m_.batch().draft;
        ds_.w = d.w, ds_.hin = d.hin, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.logits = d.logits, ds_.lp_scr = d.lp_scr, ds_.screen = d.screen;
        lay_draft_own(ds_, b);
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, lp_ = m_.batch().lp, h_last_ = o.h_last, tap_ = h_last_ + g_.n_embd, pick_ = o.pick;
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 3 * w_.R * 4 + 32 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 3 * w_.R;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, 64 * 4 + (size_t) kMaxDrafts * bk::kLogprobStride * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) h + 64;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return alloc(bytes, k);
    });
    prompt_ = &m_.prompt();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    m_.register_session(this);
    return true;
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    if (m_.tp2()) return settle_tp2(pos, err);
    if (pos == 0) {   // a new conversation
        batch_logits_ = nullptr;
        win_rows_ = 0;
        mtp_next_ = 0;
        cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
        cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    m_.experts()->settle_rows(win_row0_, n);
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols();
    const int stride = win_rows_ > kRows ? kSoloRows : kRows;
    const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
    // For solo partial-acceptance windows, GDP state/conv commit uses disjoint buffers from mtp_history(w_, ...),
    // so overlap GDP commit on side_ beside mtp_history on stream_.
    const bool fork = !win_inplace_ && n < win_rows_ && win_rows_ <= kRows && m_.mtp() && from < to &&
                      m_.slots() == 1 && m_.batch_rows() == 0 && segs_.empty() &&
                      !m_.experts()->peer() && side_ && fork_ev_ && join_ev_;
    const cudaStream_t gst = fork ? side_ : stream_;
    struct DrainSide {
        cudaStream_t st;
        ~DrainSide() { if (st) (void) cudaStreamSynchronize(st); }
    } drain{nullptr};
    const auto ok = [&](cudaError_t ce, const char* op) {
        if (ce == cudaSuccess) return true;
        err = std::string("settle ") + op + ": " + cudaGetErrorString(ce);
        stale_ = true;
        return false;
    };
    if (fork) {
        if (!ok(cudaEventRecord(fork_ev_, stream_), "fork record") ||
            !ok(cudaStreamWaitEvent(side_, fork_ev_, 0), "fork wait")) return false;
        drain.st = side_;
    }
    try {
        if (n < win_rows_ && stride > kRows) {
            // The multi-layer replay uses the batch stride. Replay a wider partial record one layer at a time.
            const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
            for (int l = 0; l < g_.gdp_layers(); ++l) {
                const size_t first = (size_t) l * stride;
                gdp_commit(rec_conv_ + first * cc, rec_ab_ + first * gs.heads * (1 + gs.n), gs_ + l * sf, 1, n, gs, gst);
            }
        } else if (n < win_rows_) {
            gdp_commit(rec_conv_, rec_ab_, gs_, g_.gdp_layers(), n, gs, gst);
        } else if (win_inplace_) {
            // The one-row window updated gs_ in place; gs_win_ was not written.
        } else if (graphs_.empty()) {
            // Batch windows read both addresses from the segment table staged each time.
            // Once a solo graph captures them the two buffers must stay in their roles.
            std::swap(gs_, gs_win_);
        } else {
            if (!ok(cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, gst), "state copy"))
                return false;
        }
        if (!win_conv_inplace_) gdp_conv_commit(rec_in_, cc, (int64_t) stride * cc, gconv_, g_.gdp_layers(), n, gs, gst);
        if (fork && !ok(cudaEventRecord(join_ev_, side_), "join record")) return false;
        if (m_.mtp()) {
            // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
            if (from < to) {
                // State i predicts token i+1. The previous state sits immediately before the window's taps.
                const size_t first = (size_t) (from + 1 - win_pos_);
                const float* h = h_last_ + first * g_.n_embd;
                if (!history_queue(from, (int) (to - from), win_tok_.data() + first, h) &&
                    !mtp_history(w_, from, (int) (to - from), win_tok_.data() + first, h, err)) {
                    stale_ = true;
                    return false;
                }
            }
            if (!ok(cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4,
                                    cudaMemcpyDeviceToDevice, stream_), "last state"))
                return false;
            if (fork) {
                if (!ok(cudaStreamWaitEvent(stream_, join_ev_, 0), "join wait")) return false;
                drain.st = nullptr;
            }
            mtp_next_ = to;
        }
    } catch (const std::exception& e) {
        err = e.what();
        stale_ = true;
        return false;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    win_inplace_ = false;
    win_conv_inplace_ = false;
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::mistral5
