// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/mx_screen.hpp"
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
// `batch`: every row on the window kernels. `share_scores` packs the allocated layout, not the tier's placement budget.
// Otherwise more rows than kRows are a prompt chunk's, whose products have their own planes (prompt.hpp).
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a, bool batch = false, bool full_window = false,
              bool joined = false, bool share_scores = false) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    // Only the prompt runs the router, index projection, scoring and FFN in order on the same stream.
    // Pool their disjoint lifetimes to fit a full 32-row score tile without adding bytes.
    const bool pool_scores = !batch && R > kRows && R % 512 == 0 && context == (1 << 20) && 3 * R * E >= (1 << 24);
    // Beyond the reserved prompt widths, one arena sized for the largest
    // consumer can also keep an entire prompt from splitting into halves.
    // Leave the 4K / 8K reservation and automatic expert count unchanged.
    // A joined prompt is a staged text pass, never a decode graph.
    // Its layout can shrink without changing the startup reservation.
    const int64_t records = (int64_t) R * g.gdp.heads * (1 + g.gdp.n + g.gdp.rec_n());
    const bool early = joined && !full_window && pool_scores && R > PromptPath::kStagedRows &&
        E == 3072 && g.n_expert == 512 && g.n_used == 10 && g.n_latent == 768 && g.n_moe == 28 &&
        g.gdp.conv_cols() >= g.n_used * g.n_latent && g.gdp.out_cols() <= E && records <= R * E &&
        (int64_t) g.idx_heads * g.idx_dim <= E;
    w.combine_early = early;
    const bool compact = early || (pool_scores && R > PromptPath::kHomeChunk);
    const bool pool_router = compact || (pool_scores && R * E < (1 << 24));
    const bool pool_ffn = compact || (pool_scores && 2 * R * E < (1 << 24));
    w.xa = f(R * E), w.xr = pool_router ? nullptr : f(R * E), w.xf = pool_ffn ? nullptr : f(R * E);
    w.upd = f(R * E);
    const bool chunk = R > kRows && !batch && !full_window;
    w.prompt = chunk;
    const int64_t att = (int64_t) R * g.n_head * g.head_dim, idx = (int64_t) R * g.idx_heads * g.idx_dim;
    // A prompt pass reads out hn only after all the blocks. A routed
    // residual is produced after the mixer and read before the next one.
    // The GDP convolution is dead when the normalized gate is written.
    const int64_t conv = std::max((int64_t) R * g.gdp.conv_cols(), chunk ? att : 0);
    const int64_t out = std::max((int64_t) R * g.gdp.out_cols(), chunk ? idx : 0);
    const bool reuse = compact && conv >= std::max(out, R * E) && P * g.n_latent >= R * E;
    w.routed = reuse ? nullptr : f(R * E), w.hn = reuse ? nullptr : f(R * E);
    // A prompt scan splits off its gate and joins the routed products before the shared MLP.
    // The mixer and shared MLP can run between two disjoint sets of routed products.
    const size_t proj = (size_t) R * proj_width(g) * sizeof(float);
    w.proj = (float*) a(chunk ? std::max(proj, ExpertBufs::hidden_bytes(g, R)) : proj);
    w.conv = f(conv);
    // The residual step consumes upd before routing. The router, GDP
    // records or index queries finish before the output projection.
    // The mixer consumes xa before its scan output or index projection.
    w.ab = early ? w.upd : f(records);
    w.go = early ? w.xa : f(out), w.gn = reuse ? w.conv : f(out);
    if (reuse) w.routed = w.conv;
    w.xln = f(compact ? std::max<int64_t>(R * E, 1 << 25) :
              (1 + pool_router + pool_ffn) * R * E + (pool_scores ? (1 << 24) : 0));
    if (pool_router) w.xr = w.xln;
    if (pool_ffn) w.xf = w.xln;
    w.iq = chunk ? w.go : f(idx), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = early ? w.upd : (chunk && !reuse ? w.gn : f(idx)), w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = chunk ? w.conv : f(att);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    const int64_t RW = batch || full_window ? R : std::min(R, kRows);   // a window's rows
    w.ffh = f((chunk && g.adapter_rank > 0 ? std::min(R, kAdaptedRows) : RW) * wide);
    w.xq_bytes = q8_bytes(RW, wide);
    w.xq = a(w.xq_bytes);
    w.xp = batch && R > kRows ? a(bk::native_mxfp8_packed_bytes((int) ((wide + 127) / 128 * 128), R)) : nullptr;
    w.rlog = early ? w.upd : f((int64_t) R * g.n_expert), w.rw = f(P), w.lat = f((int64_t) R * g.n_latent), w.latn = f((int64_t) R * g.n_latent);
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
    // The weighted latent vector survives the mixer, the ten inputs do not.
    // After all blocks, readout and MTP history use the same space.
    w.ex_rows = early ? w.conv : f(P * g.n_latent);
    if (reuse) w.hn = w.ex_rows;
    // In a single session the head writes its logits only after the last
    // index scan. They remain readable until the next target window.
    // Settlement builds MTP keys only and the draft chain has its own Work.
    // Retain one complete 16-row scan even at the largest key bucket.
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, chunk ? (int64_t) 1 << 24 : 0);
    w.pass = batch ? kRows : (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    if (full_window)
        w.score_cap = std::max<int64_t>((int64_t) R * g.n_vocab, std::min<int64_t>((int64_t) R * context, 1 << 24));
    // Batched selection leaves only sel live when attention starts on the same stream.
    const size_t attention = attn_scratch_bytes(batch || full_window ? R : std::min(w.pass, kRows), g.n_head, g.top_k, context);
    w.scores = pool_scores ? w.xln : share_scores ? static_cast<float*>(a(std::max(attention, (size_t) w.score_cap * sizeof(float))))
                                                   : f(w.score_cap);
    if (pool_scores) w.score_cap = (int64_t) 1 << 25;
    w.sel = (int32_t*) a((size_t) (batch ? R : w.pass) * g.top_k * 4);   // a batch window's rows' picks side by side
    w.attn_scr = share_scores ? w.scores : a(attention);
    w.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(batch ? R : w.pass, g.top_k, context), 256));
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
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_ab = nullptr;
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
    // Preserve both short records as one allocation. At full width only
    // the raw projection survives and a partial commit prepares it again.
    o.rec_in = f((int64_t) ng * kSoloRows * cc);
    o.rec_ab = f((int64_t) ng * rows * ab);
    if (rows != kSoloRows) o.logits = f((int64_t) rows * g.n_vocab);   // multiple sessions retain independent logits
    // Place the previous row immediately before this window for a single MTP history pass.
    o.h_last = f((rows + 1) * E);
    o.pick = (int32_t*) a(sizeof(int32_t) * 2 * rows);
}

// A bump allocator over a region (null: counting only), 256-byte aligned pieces.
struct Bump {
    uint8_t* base = nullptr;
    uint64_t at = 0;
    void* operator()(size_t bytes) {
        alignas(16) static uint8_t mark[Drafts::kBytes];
        void* p = base ? (void*) (base + at) : (void*) mark;
        at += (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        return p;
    }
};

// The MTP chain's scratch (one row), shared by the sessions.
// The two ranks keep a copy of their accepted state for the next draft.
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a, bool tensor = false) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = tensor ? f(E) : nullptr;
    d.cat = f(2 * E), d.x = f(E), d.res = f(E);
    d.screen = a(bk::mx_screen_scratch_bytes(g.n_vocab));
}
// ... and each session's own: its chain's positions and tokens, its picks' log probabilities.
template <class A>
void lay_draft_own(Drafts& d, A&& a) {
    d.io = (int32_t*) a(Drafts::kBytes);
    d.lp = (float*) (d.io + Drafts::kScores);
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

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, PromptBuffers* bufs, uint64_t* bytes,
                 bool joined) {
    bool ok = true;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (!bufs) {
            sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
            return mark;
        }
        return bufs->take(b, ok);
    }, false, false, joined);
    if (bytes) *bytes = sum;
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
    b.row_kv = (uint8_t**) a((size_t) (2 * g.sdsa_layers() + 1) * kBatchCap * sizeof(void*));
    b.gseg = (GdpSeg*) a((size_t) bk::kWindowSegsMax * sizeof(GdpSeg));
    b.seg_of = (uint8_t*) a((size_t) kBatchCap);
    b.tap_row = (float**) a((size_t) kBatchCap * sizeof(float*));
    b.draw_ids = (uint64_t*) a((size_t) 2 * kBatchCap * sizeof(uint64_t));
    b.picks = (int32_t*) a((size_t) kBatchCap * sizeof(int32_t));
}

uint64_t batch_bytes(const Geometry& g, int rows, int verify_rows, int64_t context, bool need_lp, bool tensor) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, verify_rows, context, count, tensor, !tensor && verify_rows > kRows);   // a session window's
    Drafts d;
    lay_drafts(d, g, context, count, tensor);
    if (need_lp) count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true);
        count((size_t) rows * g.n_vocab * 4);
        BatchScratch b;
        lay_batch_drafts(b, g, rows, count);
        lay_row_kv(b, g, count);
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
    lay_work(w, g, verify_rows, context, count, false, verify_rows > kRows);
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    count(lp_floats(g, verify_rows) * 4);
    if (rows > 0) {
        lay_work(w, g, rows, context, count, true, false, false, /*share_scores=*/true);
        count((size_t) rows * g.n_vocab * 4);
        if (mtp) {
            BatchScratch b;
            lay_batch_drafts(b, g, rows, count);
        }
        BatchScratch b;
        lay_row_kv(b, g, count);
    }
    return sum;
}

BatchScratch::~BatchScratch() {
    for (cudaEvent_t& e : stage_ev)
        if (e) cudaEventDestroy(e);
    shared.graphs.clear();
    for (void* p : bufs) cudaFree(p);
    if (io_h) cudaFreeHost(io_h);
    if (dr.io_h) cudaFreeHost(dr.io_h);
    if (row_kv_h) cudaFreeHost(row_kv_h);
    if (gseg_h) cudaFreeHost(gseg_h);
    if (seg_of_h) cudaFreeHost(seg_of_h);
    if (tap_row_h) cudaFreeHost(tap_row_h);
    if (picks_h) cudaFreeHost(picks_h);
}

bool batch_init(BatchScratch& b, const Geometry& g, int rows, int verify_rows, int64_t context, int slots, bool mtp, std::string& err,
                bool need_lp, bool tensor) {
    b.shared.set_slots(slots);
    bool ok = true;
    const auto a = [&](size_t n) { return core::device_take(b.bufs, n, ok); };
    lay_work(b.solo, g, verify_rows, context, a, tensor, !tensor && verify_rows > kRows);
    if (mtp) lay_drafts(b.draft, g, context, a, tensor);
    if (need_lp) b.lp = (float*) a(lp_floats(g, verify_rows) * 4);
    if (ok && rows > 0) {
        lay_work(b.w, g, rows, context, a, true, false, false, /*share_scores=*/true);
        b.logits = (float*) a((size_t) rows * g.n_vocab * 4);
        if (mtp) lay_batch_drafts(b, g, rows, a);
        lay_row_kv(b, g, a);
    }
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the sessions' shared scratch";
        return false;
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
    if (cudaHostAlloc((void**) &b.row_kv_h, (size_t) kStage * (2 * g.sdsa_layers() + 1) * kBatchCap * sizeof(void*), cudaHostAllocDefault) !=
        cudaSuccess) {
        b.row_kv_h = nullptr;
        err = "cannot pin the batch's row tables";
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
        caches_.assign((size_t) g_.sdsa_layers(), SdsaCache{});
        for (size_t i = 0; i < caches_.size(); ++i)
            caches_[i] = SdsaCache{kv_layers_[i], (uint8_t*) idx_at[i], m_.kv_fmt(), kv_layer_cs_[i], idx_cs_};
        if (mtp)
            mtp_cache_ = SdsaCache{kv_layers_[caches_.size()], (uint8_t*) idx_at[caches_.size()],
                                   KvFmt::Bf16, kv_layer_cs_[caches_.size()], idx_cs_};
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
        ds_.w = d.w, ds_.cat = d.cat, ds_.x = d.x, ds_.res = d.res, ds_.screen = d.screen;
        lay_draft_own(ds_, b);
    }
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_ab_ = o.rec_ab;
    rec_conv_ = rec_in_ + (size_t) g_.gdp_layers() * kRows * g_.gdp.conv_cols();
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = w_.R == kSoloRows ? w_.scores : o.logits;
    lp_ = m_.batch().lp, tap_ = o.h_last + g_.n_embd, h_last_ = o.h_last, pick_ = o.pick;
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 3 * w_.R * 4 + kSoloRows * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 3 * w_.R;
    if (m_.mtp()) {
        if (cudaHostAlloc(&h, Drafts::kBytes, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        pinned_.push_back(h);
        ds_.io_h = (int32_t*) h;
        ds_.lp_h = (float*) (ds_.io_h + Drafts::kScores);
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
    ds_.cached_anchor.clear();
    // This gate precedes the prompt, decode, batch and draft writes.
    // Finishing a pending window can write its predecessor in the MTP cache.
    if (shared_end_ > 0) {
        const int64_t start = win_rows_ ? std::min(pos, win_pos_) : pos;
        if (start <= shared_end_ && !release_cells(start > 0 ? start - 1 : 0)) {
            err = "saving cells before a branch change failed";
            return false;
        }
    }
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
            // A wide partial window needs only the accepted prefix. Recreate the
            // prepared columns before replacing any layer's convolution history.
            // Its decay and beta values have already been computed by the window.
            const int64_t ab = (int64_t) gs.heads * (1 + gs.n);
            const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
            for (const BlockWeights& b : m_.blocks()) {
                if (b.b.kind != Kind::Gdp) continue;
                const size_t li = b.state;
                gdp_conv_prep(rec_in_ + li * kSoloRows * cc, cc, b.gdp.conv,
                              gconv_ + li * (gs.conv - 1) * cc, n, gs, w_.conv, nullptr,
                              nullptr, 0, nullptr, nullptr, gst);
                gdp_commit(w_.conv, rec_ab_ + li * kSoloRows * ab, gs_ + li * sf, 1, n, gs, gst);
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
                const int32_t* next = win_tok_.data() + first;
                if (!history_queue(from, (int) (to - from), next, h)) {
                    // The 3072-wide window kernels use identical per-row reductions through four rows.
                    const bool split = from == win_pos_ - 1 && (to - from > 4 || g_.n_embd != 3072);
                    const int skip = split ? 1 : 0;
                    if ((split && !mtp_history(w_, from, 1, next, h, err)) ||
                        (to - from > skip && !mtp_history(w_, from + skip, (int) (to - from) - skip,
                                                        next + skip, h + skip * g_.n_embd, err))) {
                        stale_ = true;
                        return false;
                    }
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
