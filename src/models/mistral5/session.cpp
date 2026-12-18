// src/models/mistral5/session.cpp - a Mistral 5 session's buffers, the settling of a window's kept rows, make_session and
// session_bytes.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {

size_t q8_bytes(int64_t rows, int64_t K) { return (size_t) rows * (size_t) (K / 32) * 36; }

int64_t proj_width(const Geometry& g) {
    return std::max<int64_t>((int64_t) g.gdp.conv_cols() + g.gdp.out_cols(), (int64_t) g.n_head * g.head_dim + 2 * g.head_dim);
}

// The forward's scratch of `R` rows through `a` (bytes -> pointer). `context`: the keys an attention row reads at most.
template <class A>
void lay_work(Work& w, const Geometry& g, int R, int64_t context, A&& a) {
    const int64_t E = g.n_embd, P = (int64_t) R * g.n_used;
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    w.R = R;
    w.streams = f((int64_t) R * kStreams * E);
    w.xa = f(R * E), w.xr = f(R * E), w.xf = f(R * E), w.upd = f(R * E), w.routed = f(R * E), w.hn = f(R * E);
    w.proj = f(R * proj_width(g));
    w.conv = f((int64_t) R * g.gdp.conv_cols());
    w.ab = f((int64_t) R * g.gdp.heads * (1 + g.gdp.n));
    w.go = f((int64_t) R * g.gdp.out_cols()), w.gn = f((int64_t) R * g.gdp.out_cols());
    w.xln = f(R * E), w.iq = f((int64_t) R * g.idx_heads * g.idx_dim), w.kw = f((int64_t) R * 16 * ((g.idx_dim + g.idx_heads + 15) / 16));
    w.qf = f((int64_t) R * g.idx_heads * g.idx_dim), w.qw = f((int64_t) R * kIdxMaxHeads);
    w.att = f((int64_t) R * g.n_head * g.head_dim);
    const int64_t wide = std::max<int64_t>({g.n_ff, g.n_ff_exp, (int64_t) g.n_head * g.head_dim, 2 * E});
    w.ffh = f(R * wide);
    w.xq = a(q8_bytes(R, wide));
    w.rlog = f((int64_t) R * g.n_expert), w.rw = f(P), w.lat = f((int64_t) R * g.n_latent), w.latn = f((int64_t) R * g.n_latent);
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
        w.ex_scr = a(bk::native_expert_scratch_bytes(L, (int64_t) std::min(R, kRows) * g.n_used));   // windows only
    }
    w.ex_rows = f(P * g.n_latent);
    // a window's passes are its rows; a prompt slice's as many rows as 64 MiB of scores hold (up to 1,024)
    w.score_cap = std::max<int64_t>((int64_t) std::min(R, kRows) * context, R > kRows ? (int64_t) 1 << 24 : 0);
    w.pass = (int) std::min<int64_t>(R, std::max<int64_t>(kRows, std::min<int64_t>(1024, w.score_cap / g.top_k)));
    w.scores = f(w.score_cap);
    w.sel = (int32_t*) a((size_t) w.pass * g.top_k * 4);
    w.attn_scr = a(attn_scratch_bytes(w.pass, g.n_head, g.top_k, context));
    w.io = (int32_t*) a((size_t) 2 * R * 4);
}

// A session's own buffers beside its window scratch: the caches, the DeltaProduct states and records, the logits.
struct Own {
    std::vector<SdsaCache> caches;
    SdsaCache mtp;
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_in = nullptr, *rec_conv = nullptr, *rec_ab = nullptr;
    float *logits = nullptr, *lp = nullptr, *tap = nullptr, *h_last = nullptr;
    int32_t* pick = nullptr;
};

// `cache` (bytes a position -> the cache's rows over the context) takes the attention caches.
template <class A, class C>
void lay_own(Own& o, const Geometry& g, int64_t context, KvFmt kv, bool mtp, A&& a, C&& cache) {
    (void) context;
    const int64_t E = g.n_embd, cc = g.gdp.conv_cols(), ab = (int64_t) g.gdp.heads * (1 + g.gdp.n);
    const int ng = g.gdp_layers(), ns = g.sdsa_layers();
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    o.caches.assign((size_t) ns, SdsaCache{});
    for (SdsaCache& c : o.caches) {
        c.fmt = kv;
        c.kv = (uint8_t*) cache(kv_row_bytes(kv));
        c.idx = (uint8_t*) cache(kIdxRowBytes);
    }
    if (mtp) {
        o.mtp.fmt = KvFmt::Bf16;
        o.mtp.kv = (uint8_t*) cache(kv_row_bytes(KvFmt::Bf16));
        o.mtp.idx = (uint8_t*) cache(kIdxRowBytes);
    }
    const int64_t sf = (int64_t) g.gdp.heads * kGdpV * kGdpK;
    o.gs = f(ng * sf), o.gs_win = f(ng * sf), o.gconv = f((int64_t) ng * (g.gdp.conv - 1) * cc);
    o.rec_in = f((int64_t) ng * kRows * cc), o.rec_conv = f((int64_t) ng * kRows * cc), o.rec_ab = f((int64_t) ng * kRows * ab);
    o.logits = f((int64_t) kRows * g.n_vocab);
    o.lp = f((int64_t) bk::row_logprobs_scratch_floats(kRows, g.n_vocab) + (int64_t) kRows * bk::kLogprobStride);
    o.tap = f(kRows * E), o.h_last = f(E);
    o.pick = (int32_t*) a(4 * 32);
}

// The MTP chain's own scratch (one row).
template <class A>
void lay_drafts(Drafts& d, const Geometry& g, int64_t context, A&& a) {
    lay_work(d.w, g, 1, context, a);
    auto f = [&](int64_t n) { return (float*) a((size_t) n * 4); };
    const int64_t E = g.n_embd;
    d.hin = f(E), d.cat = f(2 * E), d.x = f(E), d.res = f(E), d.logits = f(g.n_vocab);
    d.lp = f((int64_t) kMaxDrafts * bk::kLogprobStride), d.lp_scr = f((int64_t) bk::row_logprobs_scratch_floats(1, g.n_vocab));
    d.io = (int32_t*) a((2 * kMaxDrafts + 1) * 4);   // positions [kMaxDrafts], the anchor, the drafts [kMaxDrafts]
}

}  // namespace

bool work_layout(Work& w, const Geometry& g, int R, int64_t context, std::vector<void*>* bufs, uint64_t* bytes) {
    bool ok = true;
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    lay_work(w, g, R, context, [&](size_t b) -> void* {
        if (!bufs) {
            sum += core::cuda_malloc_bytes(std::max<size_t>(b, 16));
            return mark;
        }
        return core::device_take(*bufs, b, ok);
    });
    if (bytes) *bytes = sum;
    if (!ok) cudaGetLastError();
    return ok;
}

uint64_t session_bytes(const Geometry& g, int64_t context, KvFmt kv, bool mtp) {
    uint64_t sum = 0;
    alignas(16) static uint8_t mark[16];
    const auto count = [&](size_t bytes) -> void* {
        sum += core::cuda_malloc_bytes(std::max<size_t>(bytes, 16));
        return mark;
    };
    Work w;
    lay_work(w, g, kRows, context, count);
    Own o;
    const int64_t start = kv_start_positions(context);
    lay_own(o, g, context, kv, mtp, count, [&](size_t row) { return count((size_t) start * row); });
    if (mtp) {
        Drafts d;
        lay_drafts(d, g, context, count);
    }
    return sum + PromptPath::bytes(g, context) + (128ull << 20);   // and the graphs
}

Session::~Session() {
    if (stream_) cudaStreamSynchronize(stream_);
    delete prompt_;
    m_.set_prompt(nullptr);
    for (cudaEvent_t& e : stage_ev_)
        if (e) cudaEventDestroy(e);
    graphs_.clear();
    ds_.graphs.clear();
    for (void* p : bufs_) cudaFree(p);
    for (void* p : pinned_) cudaFreeHost(p);
    if (stream_) cudaStreamDestroy(stream_);
}

void* Session::alloc(size_t bytes, bool& ok) { return core::device_take(bufs_, bytes, ok); }

bool Session::work_init(Work& w, int R, std::string& err) {
    bool ok = true;
    lay_work(w, g_, R, m_.context(), [&](size_t b) { return alloc(b, ok); });
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the forward's scratch";
    }
    return ok;
}

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create a stream";
        return false;
    }
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    if (!work_init(w_, kRows, err)) return false;
    bool ok = true;
    const auto a = [&](size_t b) { return alloc(b, ok); };
    Own o;
    elastic_ = elastic_kv(m_.context());
    std::string kv_err;
    lay_own(o, g_, m_.context(), m_.kv_fmt(), m_.mtp() != nullptr, a, [&](size_t row) -> void* {
        if (!elastic_) return a((size_t) m_.context() * row);
        auto ea = std::make_unique<core::ElasticArray>();
        if (!ea->open((uint64_t) m_.context() * row, kv_err, /*step_granules=*/1)) {
            ok = false;
            return nullptr;
        }
        void* p = ea->data();
        kv_ea_.push_back(std::move(ea));
        kv_row_.push_back(row);
        return p;
    });
    if (!kv_err.empty()) {
        err = "mistral5: elastic KV: " + kv_err;
        return false;
    }
    if (m_.mtp()) lay_drafts(ds_, g_, m_.context(), a);
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session's caches";
        return false;
    }
    caches_ = o.caches;
    mtp_cache_ = o.mtp;
    gs_ = o.gs, gs_win_ = o.gs_win, gconv_ = o.gconv, rec_in_ = o.rec_in, rec_conv_ = o.rec_conv, rec_ab_ = o.rec_ab;
    gs_floats_ = (size_t) g_.gdp_layers() * g_.gdp.heads * kGdpV * kGdpK;
    logits_ = o.logits, lp_ = o.lp, tap_ = o.tap, h_last_ = o.h_last, pick_ = o.pick;
    // every cache zeroed once: a key the indexer scores is always written before it is read, the zeros keep a stray read
    // finite
    // (elastic: each position's cells are zeroed as they are backed)
    if (elastic_) {
        if (!ensure_positions(kv_start_positions(m_.context()), err)) return false;
    } else {
        for (const SdsaCache& c : caches_) {
            cudaMemsetAsync(c.kv, 0, (size_t) m_.context() * kv_row_bytes(c.fmt), stream_);
            cudaMemsetAsync(c.idx, 0, (size_t) m_.context() * kIdxRowBytes, stream_);
        }
        if (mtp_cache_.kv) {
            cudaMemsetAsync(mtp_cache_.kv, 0, (size_t) m_.context() * kv_row_bytes(KvFmt::Bf16), stream_);
            cudaMemsetAsync(mtp_cache_.idx, 0, (size_t) m_.context() * kIdxRowBytes, stream_);
        }
    }
    cudaMemsetAsync(gs_, 0, gs_floats_ * 4, stream_);
    cudaMemsetAsync(gconv_, 0, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4, stream_);
    void* h = nullptr;
    if (cudaHostAlloc(&h, (size_t) kStage * 2 * kRows * 4 + 32 * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    pinned_.push_back(h);
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * 2 * kRows;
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
    prompt_ = new PromptPath(m_, *this);
    if (!prompt_->init(err)) return false;
    m_.set_prompt(prompt_);
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

bool elastic_kv(int64_t context) {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_ELASTIC_KV");
        return !v || !v[0] || std::atoi(v) != 0;
    }();
    return on && context > kKvBase;
}

int64_t kv_start_positions(int64_t context) { return elastic_kv(context) ? kKvBase : context; }

bool Session::ensure_positions(int64_t positions, std::string& err) {
    if (!elastic_ || positions <= backed_) return true;
    int64_t target = kKvBase;
    while (target < positions && target < m_.context()) target <<= 1;
    target = std::min<int64_t>(target, m_.context());
    core::ExpertTier* tier = m_.tier();
    const uint64_t keep = tier ? tier->free_floor() : (256ull << 20);
    std::string e;
    const auto map = [&] {
        for (size_t i = 0; i < kv_ea_.size(); ++i)
            if (!kv_ea_[i]->ensure((uint64_t) target * kv_row_[i], keep, e, stream_)) return false;
        return true;
    };
    uint64_t need = 0;
    for (size_t i = 0; i < kv_ea_.size(); ++i) need += kv_ea_[i]->growth((uint64_t) target * kv_row_[i]);
    bool ok = map();
    if (!ok && tier && m_.experts()) {
        // the window's experts drained and the tables written, the tier lends what the cells need, then takes back what
        // fits
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return false;
        tier->settle();
        if (!(tier->partial_lend() && tier->lend(need + (64ull << 20)))) tier->lend_all();
        tier->settle();
        e.clear();
        ok = map();
        if (!ok) {
            tier->lend_all();
            tier->settle();
            e.clear();
            ok = map();
        }
        std::string r;
        if (!tier->reclaim(r, true))
            basalt::log::warn("basalt mistral5", "elastic KV: the tier takes back its copies: %s", r.c_str());
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    if (!ok) {
        err = "elastic KV cannot back " + std::to_string((long long) target) + " positions: " + e;
        return false;
    }
    if (backed_ > 0)
        basalt::log::info("basalt mistral5", "elastic KV: %lld -> %lld positions backed (%.0f MiB more)",
                          (long long) backed_, (long long) target, (double) need / (1024.0 * 1024.0));
    backed_ = target;
    return true;
}

void Session::trim_positions(int64_t positions) {
    if (!elastic_) return;
    int64_t target = kKvBase;
    while (target < positions && target < m_.context()) target <<= 1;
    target = std::min<int64_t>(target, m_.context());
    if (backed_ <= target) return;
    cudaStreamSynchronize(stream_);
    for (size_t i = 0; i < kv_ea_.size(); ++i) kv_ea_[i]->trim((uint64_t) target * kv_row_[i]);
    basalt::log::info("basalt mistral5", "elastic KV: %lld -> %lld positions backed", (long long) backed_,
                      (long long) target);
    backed_ = target;
    core::ExpertTier* tier = m_.tier();
    if (!tier || !m_.experts()) return;
    std::string e;
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess) return;
    tier->settle();
    if (!tier->reclaim(e, true))
        basalt::log::warn("basalt mistral5", "elastic KV trim: the tier takes back its copies: %s", e.c_str());
    tier->grow();
    m_.experts()->prompt_begin(stream_, e);
    cudaStreamSynchronize(stream_);
}

int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// The last window's first `kept` rows (its position says how many) into the kept DeltaProduct states, and the MTP
// block's caches of the positions whose next token is now known.
bool Session::settle(int64_t pos, std::string& err) {
    if (pos == 0) {   // a new conversation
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
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    if (n == win_rows_) {
        cudaMemcpyAsync(gs_, gs_win_, gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
    } else {
        for (const BlockWeights& b : m_.blocks())
            if (b.b.kind == Kind::Gdp)
                gdp_scan(rec_conv_ + (size_t) b.state * kRows * cc, rec_ab_ + (size_t) b.state * kRows * abw, abw,
                         gs_ + (size_t) b.state * sf, gs_ + (size_t) b.state * sf, n, gs, nullptr, stream_);
    }
    gdp_conv_commit(rec_in_, cc, (int64_t) kRows * cc, gconv_, g_.gdp_layers(), n, gs, stream_);
    if (m_.mtp()) {
        // the rows whose next token is known: the row before the window (h_last_) and the kept rows but the last
        const int64_t from = std::max(mtp_next_, win_pos_ - 1), to = win_pos_ + n - 1;   // [from, to)
        if (from < to) {
            std::vector<int32_t> next;
            for (int64_t i = from; i < to; ++i) next.push_back(win_tok_[(size_t) (i + 1 - win_pos_)]);
            const float* h = tap_ + (size_t) (from - win_pos_) * g_.n_embd;
            if (from == win_pos_ - 1) {   // the row before the window first: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, from, 1, next.data(), ds_.w.hn, err)) return false;
                if (to - from > 1 && !mtp_history(w_, from + 1, (int) (to - from - 1), next.data() + 1, tap_, err)) return false;
            } else if (!mtp_history(w_, from, (int) (to - from), next.data(), h, err)) {
                return false;
            }
        }
        cudaMemcpyAsync(h_last_, tap_ + (size_t) (n - 1) * g_.n_embd, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
        mtp_next_ = to;
    }
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

std::unique_ptr<model::ModelSession> make_session(Mistral5Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::mistral5
