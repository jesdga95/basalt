// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"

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
// Otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp).
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false, bool reuse = false) {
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
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, chunk ? (int64_t) 1 << 24 : 0);
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    // Batched selection leaves only sel live. The attention kernels wait on that same stream before writing
    // their partials, so they can overwrite the scores, even when the indexer took several tiles.
    const size_t attention = attn_scratch_bytes(batch ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context);
    const bool share_scores = batch && reuse;
    w.scores = share_scores ? static_cast<float*>(a(std::max(attention, (size_t) w.score_cap * sizeof(float))))
                            : temp(w.score_cap, w.upd);
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = share_scores ? w.scores : a(attention);
    w.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(batch ? R : w.pass, g.top_k, context), 256));
    w.io = (int32_t*) a((size_t) (g.adapter_rank > 0 ? 3 : 2) * R * 4);
    if (g.adapter_rank > 0) {
        w.ad_z = f((int64_t) bk::adapter::scratch_floats(bk::adapter::kMaxDests, R, g.adapter_rank));
        w.ad_zr = f((int64_t) bk::adapter::scratch_floats(1, R, g.adapter_rank));
    }
}


// A session's own state, one fixed region of its KV pool (core::PooledKv::add_fixed), backed with its first position: the
// card's DeltaProduct states and records and, on card 0, its window's logits and final states, its pick, and its drafter's
// own rows.
struct Own {
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

template <class A>
void lay_own(Own& o, const Geometry& g, bool card0, int gdp_layers, int rows, A&& a) {
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int64_t ng = std::max(gdp_layers, 0);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f(ng * std::max(g.gdp.conv - 1, 0) * cc);
    o.rec_in = f(ng * rows * cc), o.rec_conv = f(ng * rows * cc), o.rec_ab = f(ng * rows * ab);
    if (!card0) return;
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

// The MTP chain's scratch (one row), shared by the sessions.
// Without `need_logits` no head logits or their log probabilities' scratch, without `need_screen` no head screen scratch.
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a, bool need_screen = true, bool need_logits = true) {
    lay_work(d.w, g, 1, context, a);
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
// The bytes of a card's fixed region.
uint64_t fixed_bytes(const Geometry& g, bool mtp, bool card0, int gdp_layers, int rows) {
    Bump b;
    Own o;
    lay_own(o, g, card0, gdp_layers, rows, b);
    if (mtp && card0) {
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
bool work_layout_for_card(Work& w, const Geometry& g, int card, int R, int64_t context, std::vector<void*>* bufs,
                          uint64_t* bytes) {
    (void) card;
    bool ok = true;
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (bytes) *bytes += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
        if (!bufs) return nullptr;
        return core::device_take(*bufs, b, ok);
    }, true);
    return ok;
}
uint64_t cell_bytes(const Geometry& g, KvFmt kv, bool mtp) {
    return cell_bytes_for_card(g, kv, mtp, 0, (int) g.blocks.size());
}

uint64_t slot_bytes(const Geometry& g, bool mtp, int rows) {
    return fixed_bytes(g, mtp, true, g.gdp_layers(), rows) + (64ull << 20);   // and its windows' graphs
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

// One card's row tables: its local sparse-attention caches (and card 0's MTP block slot) and its DeltaProduct segments.
template <class A>
void lay_card_tables(BatchCard& c, int caches, A&& a) {
    c.row_kv = (const uint8_t**) a((size_t) std::max(caches, 0) * kBatchCap * sizeof(void*));
    c.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    c.seg_of = (uint8_t*) a((size_t) kBatchCap);
    c.tap_row = (float**) a((size_t) kBatchCap * sizeof(float*));
}

uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp, bool need_draft_screen,
                     bool need_draft_logits) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);   // a session window's
    Drafts d;
    lay_drafts(d, g, context, count, need_draft_screen, need_draft_logits);
    if (need_lp) count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        lay_batch_drafts(b, g, rows, count);
        BatchCard c;
        lay_card_tables(c, g.sdsa_layers() + 1, count);
        count((size_t) 2 * kBatchCap * sizeof(uint64_t));
        count((size_t) kBatchCap * sizeof(int32_t));
    }
    return sum + PromptPath::bytes(g, context) + (rows > 0 ? 256ull << 20 : 0);   // and the batch windows' graphs
}

uint64_t scratch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, true);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true, true);
        count((size_t) rows * g.n_vocab * 4);
        if (mtp) {
            BatchScratch b;
            lay_batch_drafts(b, g, rows, count);
        }
        BatchCard c;
        lay_card_tables(c, g.sdsa_layers() + 1, count);
        count((size_t) 2 * kBatchCap * sizeof(uint64_t));
        count((size_t) kBatchCap * sizeof(int32_t));
    }
    return sum;
}

uint64_t card_window_bytes(const Geometry& g, int card, int rows, int64_t context) {
    uint64_t sum = 0;
    Work w;
    work_layout_for_card(w, g, card, rows, context, nullptr, &sum);
    return sum;
}

uint64_t batch_card_bytes(const Geometry& g, int rows, int64_t context, int caches) {
    if (rows <= 0) return 0;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, rows, context, count, true);
    BatchCard c;
    lay_card_tables(c, caches, count);
    return sum;
}

uint64_t batch_card_table_bytes(const Geometry& g, int caches) {
    (void) g;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    BatchCard c;
    lay_card_tables(c, caches, count);
    return sum;
}

uint64_t batch_main_bytes(const Geometry& g, int rows, int64_t context, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, kRows, context, count, true);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    count(lp_floats(g, kRows) * 4);
    if (rows > 0) {
        count((size_t) rows * g.n_vocab * 4);
        if (mtp) {
            BatchScratch b;
            lay_batch_drafts(b, g, rows, count);
        }
        count((size_t) 2 * kBatchCap * sizeof(uint64_t));
        count((size_t) kBatchCap * sizeof(int32_t));
    }
    return sum;
}

BatchScratch::~BatchScratch() {
    if (!cards.empty()) {
        const core::OnDevice on(cards[0].device);
        shared.graphs.clear();
        for (void* p : bufs) cudaFree(p);
        if (dr.io_h) cudaFreeHost(dr.io_h);
        if (picks_h) cudaFreeHost(picks_h);
    }
    for (BatchCard& c : cards) {
        const core::OnDevice on(c.device);
        for (cudaEvent_t& e : c.stage_ev)
            if (e) cudaEventDestroy(e);
        for (void* p : c.bufs)
            if (p) cudaFree(p);
        if (c.io_h) cudaFreeHost(c.io_h);
        if (c.row_kv_h) cudaFreeHost(c.row_kv_h);
        if (c.gseg_h) cudaFreeHost(c.gseg_h);
        if (c.seg_of_h) cudaFreeHost(c.seg_of_h);
        if (c.tap_row_h) cudaFreeHost(c.tap_row_h);
    }
}

namespace {
template <class DevOf, class SdsaOf>
bool batch_init_impl(BatchScratch& b, const Geometry& g, int ncards, DevOf&& dev_of, bool split, bool same,
                     SdsaOf&& sdsa_n_of, int rows, int verify_rows, int64_t context, int slots, bool mtp, bool need_lp,
                     bool need_draft_screen, bool need_draft_logits, std::string& err) {
    b.shared.set_slots(slots);
    b.cards.clear();
    b.cards.resize((size_t) ncards);
    for (int c = 0; c < ncards; ++c) b.cards[(size_t) c].device = dev_of(c);
    bool ok = true;
    {
        const core::OnDevice on(b.cards[0].device);
        const auto a = [&](size_t n) { return core::device_take(b.bufs, n, ok); };
        lay_work(b.solo, g, verify_rows, context, a, true);
        if (mtp) lay_drafts(b.draft, g, context, a, need_draft_screen, need_draft_logits);
        if (need_lp) b.lp = (float*) a(lp_floats(g, verify_rows) * 4);
        if (ok && rows > 0) {
            b.logits = (float*) a((size_t) rows * g.n_vocab * 4);
            if (mtp) lay_batch_drafts(b, g, rows, a);
            b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
            b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
        }
    }
    for (int c = 0; c < ncards && ok; ++c) {
        BatchCard& bc = b.cards[(size_t) c];
        const core::OnDevice on(bc.device);
        const auto a = [&](size_t n) { return core::device_take(bc.bufs, n, ok); };
        if (rows <= 0) continue;
        const int caches = split ? sdsa_n_of(c) + ((c == 0 && mtp) ? 1 : 0) : g.sdsa_layers() + 1;
        bc.row_kv_layers = std::max(caches, 0);
        if (!(same && c > 0)) lay_work(bc.w, g, rows, context, a, true);
        lay_card_tables(bc, bc.row_kv_layers, a);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
    }
    if (rows <= 0) return true;
    for (int c = 0; c < ncards; ++c) {
        BatchCard& bc = b.cards[(size_t) c];
        const core::OnDevice on(bc.device);
        for (cudaEvent_t& e : bc.stage_ev)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create an event";
                return false;
            }
        if (!(same && c > 0) &&
            cudaHostAlloc((void**) &bc.io_h, (size_t) kStage * 3 * rows * 4, cudaHostAllocDefault) != cudaSuccess) {
            bc.io_h = nullptr;
            err = "cannot pin the batch window's staging";
            return false;
        }
        if (cudaHostAlloc((void**) &bc.gseg_h, (size_t) kStage * bk::kWindowSegsMax * sizeof(GdpSeg), cudaHostAllocDefault) !=
            cudaSuccess) {
            bc.gseg_h = nullptr;
            err = "cannot pin the batch's segment tables";
            return false;
        }
        if (bc.row_kv_layers > 0 &&
            cudaHostAlloc((void**) &bc.row_kv_h, (size_t) kStage * (size_t) bc.row_kv_layers * kBatchCap * sizeof(void*),
                          cudaHostAllocDefault) != cudaSuccess) {
            bc.row_kv_h = nullptr;
            err = "cannot pin the batch's row tables";
            return false;
        }
        if (cudaHostAlloc((void**) &bc.seg_of_h, (size_t) kStage * kBatchCap, cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &bc.tap_row_h, (size_t) kStage * kBatchCap * sizeof(float*), cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the batch's row destinations";
            return false;
        }
    }
    {
        const core::OnDevice on(b.cards[0].device);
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
    }
    return true;
}
}  // namespace

bool batch_init(BatchScratch& b, const Mistral5Model& m, int rows, int verify_rows, int64_t context, int slots, bool mtp,
                std::string& err) {
    return batch_init_impl(b, m.geo(), m.cards(), [&](int c) { return m.card_device(c); }, m.split(),
                           m.split() && m.split_same(), [&](int c) { return m.sdsa_n(c); }, rows, verify_rows, context, slots,
                           mtp, true, true, true, err);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp,
                std::string& err, bool need_lp, bool need_draft_screen, bool need_draft_logits) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
    return batch_init_impl(b, g, 1, [dev](int) { return dev; }, false, false, [&](int) { return g.sdsa_layers(); }, rows,
                           verify_rows, context, slots, mtp, need_lp, need_draft_screen, need_draft_logits, err);
}

// The sessions' one stream, the prompt path and the batch window's scratch.
bool Mistral5Model::shared_init(std::string& err) {
    if (tp2_) return shared_init_tp2(err);
    {
        const core::OnDevice on(card_device(0));
        int prio_least = 0, prio_greatest = 0;
        cudaDeviceGetStreamPriorityRange(&prio_least, &prio_greatest);
        // On one card let the mixer's short kernels run between waves of the routed products.
        // A split keeps the side stream at high priority for its handoffs; otherwise the mixer stays high.
        const bool side_high = split();
        if (cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, side_high ? 0 : prio_greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&side_, cudaStreamNonBlocking, side_high ? prio_greatest : 0) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        if (cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    }
    const int ncards = split() ? cards() : 1;
    prompts_.resize((size_t) ncards);
    for (int c = 0; c < ncards; ++c) {
        const core::OnDevice on(card_device(c));
        prompts_[(size_t) c] = std::make_unique<PromptPath>(*this, c);
        if (!prompts_[(size_t) c]->init(err)) return false;
    }
    {
        const core::OnDevice on(card_device(0));
        batch_ = std::make_unique<BatchScratch>();
        if (!batch_init(*batch_, *this, batch_rows_, verify_rows_, ctx_, slots_, mtp_, err)) return false;
    }
    if (split()) {
        split_shared_ = std::make_unique<SplitShared>();
        if (!split_shared_->init(*this, stream_, err)) {
            split_shared_.reset();
            return false;
        }
    }
    if (split() && !split_optional_ready_ && !split_required_free_.empty() && !split_cards_.empty()) {
        // The required serial allocations above are unconditional.  Recompute the required plan from
        // placement-time free bytes, then sample post-allocation VRAM.  The planner subtracts required
        // need from this input, so add it back to measure only the memory left for optional state.
        const Geometry& g = geo();
        const SplitPlan required = split_spec_required_of(pack_, g, flags(), kv_, ctx_, slots_, batch_rows_, mtp_, split_required_free_, split_cards_, split_same(), reserve_mib_, adapter_dense_bytes_);
        std::vector<uint64_t> budget;
        budget.reserve((size_t) cards());
        for (int c = 0; c < cards(); ++c) {
            const core::OnDevice on(card_device(c));
            size_t free_b = 0, total_b = 0;
            const uint64_t now = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0;
            budget.push_back(c < (int) required.cut.need.size() ? now + required.cut.need[(size_t) c] : now);
        }
        SplitOptionalPlanInput in;
        in.enabled = true;
        in.window_rows = window_rows();
        std::vector<int> planned_prompt_rows;
        planned_prompt_rows.reserve((size_t) cards());
        for (int c = 0; c < cards(); ++c)
            planned_prompt_rows.push_back(prompts_[(size_t) c]->planned_chunk_rows());
        in.prompt_rows = split_prompt_chunk_rows(PromptPath::kMaxChunk, planned_prompt_rows);
        // Each adjacent hop (including the return hop) selects its own transport; no all-pairs P2P gate.
        in.hop_transport.assign((size_t) cards(), SplitHopTransport::kLegacyMapped);
        for (int c = 0; c < cards(); ++c) {
            const int dst = (c + 1) % cards();
            const bool src_peer = !split_same() && core::can_access_peer(card_device(c), card_device(dst));
            const bool dst_peer = !split_same() && core::can_access_peer(card_device(dst), card_device(c));
            in.hop_transport[(size_t) c] = split_hop_transport(card_device(c), card_device(dst), split_same(), src_peer, dst_peer);
        }
        in.vram_resident.assign((size_t) cards(), false);
        in.sector_resident.assign((size_t) cards(), false);
        in.fixed_tier = flags().diag_tier_frozen;
        in.shared_pool = true;    // model_tier.cpp joins every split tier to split_pool_
        in.shared_cluster = true; // profile_layers makes each split tier an ExpertTier split stage
        // Split tiers share a pool and cluster, so sector packing stays disabled
        // rather than advertising a fast path the tier rejects.
        in.sector_capable = false;
        for (int c = 0; c < cards(); ++c) {
            core::ExpertTier* t = tier(c);
            if (!t) continue;
            in.vram_resident[(size_t) c] = t->all_on_main();
            bool sector = true;
            for (int l = 0; l < tier_layers(c) && sector; ++l)
                for (int e = 0; e < g.n_expert; ++e) {
                    const core::ExpertTier::Source s = t->locate(l, e);
                    if (s.peer != nullptr || (s.dev != nullptr) == (s.pinned != nullptr)) sector = false;
                }
            in.sector_resident[(size_t) c] = sector;
        }
        split_optional_ = split_optional_plan_of(required, pack_, g, flags(), kv_, ctx_, slots_, batch_rows_, mtp_, budget, split_cards_, split_same(), reserve_mib_, adapter_dense_bytes_, &in);
        split_optional_ready_ = true;
    }
    if (split() && split_shared_ && !split_shared_->init_optional_hops(*this, err)) {
        split_shared_.reset();
        return false;
    }
    if (split() && !init_split_vhead(err)) return false;   // card 0's mx_vhead, only when the optional plan admitted it
    return true;
}

Session::~Session() {
    if (m_.tp2()) {
        destroy_tp2();
        return;
    }
    const core::OnDevice on(m_.card_device(0));
    if (SplitShared* sp = m_.split() ? m_.split_shared() : nullptr) sp->sync();
    if (stream_) cudaStreamSynchronize(stream_);
    m_.unregister_session(this);
    if (backed_ > 0 || (!m_.split() && !cards_.empty() && card_state(0).pk_.backed() > 0)) {
        if (m_.split()) {
            for (int c = 0; c < (int) cards_.size(); ++c) {
                const core::OnDevice on(m_.card_device(c));
                cards_[(size_t) c].pk_.trim(0, m_.kv_pool(c));
            }
        } else if (!cards_.empty()) {
            const core::OnDevice on(m_.card_device(0));
            card_state(0).pk_.trim(0, m_.kv_pool(0));
        }
    }
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

cudaStream_t Session::stream_of(int card) const {
    if (card == 0) return stream_;
    if (m_.split()) {
        if (m_.split_same()) return stream_;
        if (const SplitShared* sp = m_.split_shared())
            if (card >= 0 && card < (int) sp->cards.size()) return sp->card(card).stream;
    }
    return nullptr;
}

int Session::gdp_card_of_state(int global) const {
    if (m_.cards() <= 1) return 0;
    for (int c = 0; c < m_.cards(); ++c)
        if (state_local_index(m_.gdp_lo(c), m_.gdp_n(c), global) >= 0) return c;
    return 0;
}

int Session::sdsa_card_of_state(int global) const {
    if (m_.cards() <= 1) return 0;
    for (int c = 0; c < m_.cards(); ++c)
        if (state_local_index(m_.sdsa_lo(c), m_.sdsa_n(c), global) >= 0) return c;
    return 0;
}

const SdsaCache& Session::sdsa_cache(int global) const {
    const int card = sdsa_card_of_state(global);
    return cards_[(size_t) card].caches_[(size_t) sdsa_state_index(card, global)];
}

bool Session::init(std::string& err) {
    if (m_.tp2()) return init_tp2(err);
    const core::OnDevice on0(m_.card_device(0));
    stream_ = m_.stream();   // every session's: a slot's work never runs beside another's on the shared buffers
    side_ = m_.side(), fork_ev_ = m_.fork_ev(), join_ev_ = m_.join_ev();
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    w_ = m_.batch().solo;
    const bool mtp = m_.mtp() != nullptr;
    cs_ = 0;
    mtp_cache_ = SdsaCache{};
    kv_layers_.clear();
    kv_layer_cs_.clear();
    idx_cells_ = nullptr;
    idx_cs_ = 0;
    cards_.clear();
    cards_.resize((size_t) m_.cards());
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        CardSession& cs = cards_[(size_t) c];
        const bool card0 = c == 0;
        const bool card_mtp = mtp && card0;
        cs.card = c;
        cs.device = m_.card_device(c);
        cs.gdp_lo_ = m_.gdp_lo(c);
        cs.gdp_n_ = m_.gdp_n(c);
        cs.sdsa_lo_ = m_.sdsa_lo(c);
        cs.sdsa_n_ = m_.sdsa_n(c);
        if (card0 && !m_.split() && m_.kv_host_vmm()) {
            // Non-split host-VMM: each layer's K/V rows in its own contiguous host NUMA VMM array, the small indexer
            // keys in fast VRAM, so a prompt prefill can DMA a layer's whole K/V slice sequentially into VRAM.
            const int n_kv = g_.sdsa_layers() + (mtp ? 1 : 0);
            std::vector<uint64_t> idx_per((size_t) n_kv, (uint64_t) kIdxRowBytes);
            kv_layers_.reserve((size_t) n_kv);
            kv_layer_cs_.reserve((size_t) n_kv);
            for (int i = 0; i < n_kv; ++i) {
                const KvFmt fmt = (mtp && i == g_.sdsa_layers()) ? KvFmt::Bf16 : m_.kv_fmt();
                const uint64_t row_b = (uint64_t) kv_row_bytes(fmt);
                uint8_t* p = (uint8_t*) cs.pk_.add(row_b, m_.context(), err, /*host_vmm=*/true);
                if (!p) return false;
                kv_layers_.push_back(p);
                kv_layer_cs_.push_back((int64_t) row_b);
            }
            std::vector<void*> idx_at;
            idx_cs_ = cs.pk_.add_cells(idx_per, m_.context(), idx_at, err, /*host_vmm=*/false);
            if (idx_cs_ == 0) return false;
            idx_cells_ = idx_at.empty() ? nullptr : (uint8_t*) *std::min_element(idx_at.begin(), idx_at.end());
            cs.cs_card_ = kv_layer_cs_.empty() ? 0 : kv_layer_cs_[0];
            cs.cells_ = kv_layers_.empty() ? nullptr : kv_layers_[0];
            cs.caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
            for (size_t i = 0; i < cs.caches_.size(); ++i)
                cs.caches_[i] = SdsaCache{kv_layers_[i], (uint8_t*) idx_at[i], m_.kv_fmt(), kv_layer_cs_[i], idx_cs_};
            if (card_mtp)
                mtp_cache_ = SdsaCache{kv_layers_[cs.caches_.size()], (uint8_t*) idx_at[cs.caches_.size()], KvFmt::Bf16,
                                       kv_layer_cs_[cs.caches_.size()], idx_cs_};
        } else {
            // this card's cells in its pool: its sparse-attention layers, then the MTP block's on card 0
            const int begin = m_.block_begin(c), end = m_.block_end(c);
            const std::vector<uint64_t> per = cell_sizes_for_card(g_, m_.kv_fmt(), card_mtp, begin, end);
            std::vector<void*> at;
            cs.cs_card_ = per.empty() ? 0 : cs.pk_.add_cells(per, m_.context(), at, err);
            if (!per.empty() && cs.cs_card_ == 0) return false;
            cs.cells_ = at.empty() ? nullptr : (uint8_t*) *std::min_element(at.begin(), at.end());
            cs.caches_.assign((size_t) cs.sdsa_n_, SdsaCache{});
            size_t cache_at = 0;
            for (int bi = begin; bi < end; ++bi) {
                const BlockWeights& b = m_.blocks()[(size_t) bi];
                if (b.b.kind != Kind::Sdsa) continue;
                const int local = sdsa_state_index(c, b.state);
                if (local < 0 || local >= cs.sdsa_n_ || 2 * cache_at + 1 >= at.size()) {
                    err = "mistral5: a sparse-attention cache is not on its card";
                    return false;
                }
                cs.caches_[(size_t) local] = SdsaCache{(uint8_t*) at[2 * cache_at], (uint8_t*) at[2 * cache_at + 1], m_.kv_fmt(), cs.cs_card_};
                ++cache_at;
            }
            if (card_mtp) {
                if (2 * cache_at + 1 >= at.size()) {
                    err = "mistral5: the MTP cache is not on its card";
                    return false;
                }
                mtp_cache_ = SdsaCache{(uint8_t*) at[2 * cache_at], (uint8_t*) at[2 * cache_at + 1], KvFmt::Bf16, cs.cs_card_};
            }
        }
        // the state: one fixed region per card, backed with the first position (its pages zeroed; settle(0) clears it)
        const uint64_t own_bytes = fixed_bytes(g_, mtp, card0, cs.gdp_n_, w_.R);
        uint8_t* fixed = (uint8_t*) cs.pk_.add_fixed(own_bytes, err);
        if (!fixed) return false;
        Bump b{fixed, 0};
        Own o;
        lay_own(o, g_, card0, cs.gdp_n_, w_.R, b);
        cs.gs_ = o.gs, cs.gs_win_ = o.gs_win, cs.gconv_ = o.gconv, cs.rec_in_ = o.rec_in, cs.rec_conv_ = o.rec_conv, cs.rec_ab_ = o.rec_ab;
        cs.gs_floats_ = (size_t) cs.gdp_n_ * g_.gdp.heads * kGdpV * kGdpK;
        if (card0) {
            if (mtp) {
                const Drafts& d = m_.batch().draft;
                ds_.w = d.w, ds_.hin = d.hin, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.logits = d.logits, ds_.lp_scr = d.lp_scr, ds_.screen = d.screen;
                lay_draft_own(ds_, b);
            }
            logits_ = o.logits, lp_ = m_.batch().lp, h_last_ = o.h_last, tap_ = h_last_ + g_.n_embd, pick_ = o.pick;
        }
        cs_ += cs.cs_card_;
    }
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
        for (int c = 0; c < m_.cards(); ++c) {
            CardSession& cs = cards_[(size_t) c];
            const core::OnDevice on(m_.card_device(c));
            const cudaStream_t st = stream_of(c);
            if (cs.gs_floats_ > 0) cudaMemsetAsync(cs.gs_, 0, cs.gs_floats_ * 4, st);
            if (cs.gdp_n_ > 0 && g_.gdp.conv > 1)
                cudaMemsetAsync(cs.gconv_, 0, (size_t) cs.gdp_n_ * (size_t) (g_.gdp.conv - 1) * (size_t) g_.gdp.conv_cols() * 4, st);
        }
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
    for (int c = 0; c < m_.cards(); ++c)
        if (TierExperts* e = m_.experts(c)) e->settle_rows(win_row0_, n);
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    const int stride = win_rows_ > kRows ? kSoloRows : kRows;
    if (n < win_rows_) {
        // Replay the kept rows into each layer's own state one layer at a time, so the record stride may differ
        // from kRows (a wider verification window).
        const std::vector<BlockWeights>& blocks = m_.blocks();
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const BlockWeights& b = blocks[bi];
            if (b.b.kind != Kind::Gdp) continue;
            const int card = card_of_block(bi);
            CardSession& cs = cards_[(size_t) card];
            const int local = gdp_state_index(card, b.state);
            const core::OnDevice on(m_.card_device(card));
            gdp_commit(cs.rec_conv_ + (size_t) local * stride * cc, cs.rec_ab_ + (size_t) local * stride * abw,
                       cs.gs_ + (size_t) local * sf, 1, n, gs, stream_of(card));
        }
    } else if (win_inplace_) {
        // The one-row window updated gs_ in place; gs_win_ was not written.
    } else if (graphs_.empty()) {
        // Batch windows read both addresses from the segment table staged each time.
        // Once a solo graph captures them the two buffers must stay in their roles.
        for (int c = 0; c < m_.cards(); ++c) std::swap(cards_[(size_t) c].gs_, cards_[(size_t) c].gs_win_);
    } else {
        for (int c = 0; c < m_.cards(); ++c) {
            CardSession& cs = cards_[(size_t) c];
            if (cs.gs_floats_ == 0) continue;
            const core::OnDevice on(m_.card_device(c));
            cudaMemcpyAsync(cs.gs_, cs.gs_win_, cs.gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_of(c));
        }
    }
    if (!win_conv_inplace_)
        for (int c = 0; c < m_.cards(); ++c) {
            CardSession& cs = cards_[(size_t) c];
            if (cs.gdp_n_ <= 0) continue;
            const core::OnDevice on(m_.card_device(c));
            gdp_conv_commit(cs.rec_in_, cc, (int64_t) stride * cc, cs.gconv_, cs.gdp_n_, n, gs, stream_of(c));
        }
    if (m_.mtp()) {
        const core::OnDevice on(m_.card_device(0));
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            // State i predicts token i+1. The previous state sits immediately before the window's taps.
            const size_t first = (size_t) (from + 1 - win_pos_);
            const float* h = h_last_ + first * g_.n_embd;
            if (!history_queue(from, (int) (to - from), win_tok_.data() + first, h) &&
                !mtp_history(w_, from, (int) (to - from), win_tok_.data() + first, h, err))
                return false;
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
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
