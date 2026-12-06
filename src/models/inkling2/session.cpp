// src/models/inkling2/session.cpp - one conversation of Inkling 2: its caches (a window ring per sliding-window visit, a
// position per cell for the full-attention visits, the short convolutions' rings) and the forward of a decode window,
// replayed from a CUDA graph per window shape.
//
// A token visits 48 layer applications: the prelude (layers 0..5), the loop's core (6..17) three times, the coda
// (18..23). Each visit has its own caches. A layer's inputs are block-attention mixes of the finished blocks and the
// partial sum; in the loop's later passes they also take a message read from the previous pass through gated controllers.
// A row's result does not depend on the other rows of its call: the products take 8 rows at most per launch with the
// single-row reduction order, the attention and the glue run a block per row (or row and head), the experts per (row,
// slot) entry. The positions and tokens are read on the card, and the attention's launch bound (a power of two of keys)
// only sizes its grid. With a spill, the experts in RAM run on the CPU beside the card's (cpu_experts.hpp): the layers that
// have any are part of a window's shape, and the window's captured graph queues their CPU work too.
//
// The layer split (model.hpp card_of): the second card runs its layers' visits on its own scratch and streams, and a window
// crosses between the cards where walk.hpp's split_walk says, the row buffers the next card reads going through page-locked
// RAM (consumer cards have no peer access). The whole window, both cards' launches and the crossings, is one graph.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/cpu_experts.hpp"
#include "models/inkling2/dspark.hpp"   // DSPARK HOOK
#include "models/inkling2/expert_map.hpp"
#include "models/inkling2/fill_drain.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/walk.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::inkling2 {
namespace {

namespace bk = basalt::kernels;

// A card with less L2 than this loses more to the guessed experts' prefetch (it evicts the core layers' attention and
// projection working set from L2) than the prefetch saves; such a card leaves the guess out.
constexpr int kGuessPrefetchMinL2 = 64 << 20;

bool guess_prefetch_fits(int device) {
    int l2 = 0;
    return cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) == cudaSuccess && l2 >= kGuessPrefetchMinL2;
}

constexpr int kWindowRows = kDecodeRows; // rows of one conversation's window (also its ring margin and logits buffer)
constexpr int kMaxRows = kBatchRows;     // widest batched forward call across conversations
constexpr int kChunkRead = 16;           // a longer read runs on the prompt path, a shorter one as decode windows
// with experts in RAM, a read of up to this many tokens runs as decode windows: the prompt path's fixed cost (staging the
// spilled layers' experts on the card) is more than eight of them
constexpr int kSpillWindowRead = 64;
constexpr int kTypeBF16 = 30;
constexpr int kOutRows = 3072;           // the attention output's width (heads x head width)
constexpr int kStage = 64;               // windows whose tokens and positions are in flight from the pinned ring at once
constexpr int kSegWords = (sizeof(bk::WindowSegs) + 15) / 4;   // device WindowSegs words staged alongside tokens & positions

int call_rows_of(const InklingModel& m) {
    return m.sessions() > 1 ? std::min(kMaxRows, m.sessions() * kWindowRows) : kWindowRows;
}

// The forward scratch: the rows of one call through the layers and the head. Every session of the model runs on the same
// buffers (Shared below), one call at a time: each call syncs its stream before it returns, and a batch window syncs every
// session's stream before it starts.
struct Scratch {
    float* role_[kBufs] = {};
    float* emb_ = nullptr;
    float *mix_ = nullptr, *msg_ = nullptr, *ctrl_scr_ = nullptr, *nrm_ = nullptr, *y_ = nullptr;
    float *q_ = nullptr, *r_ = nullptr, *sink_ = nullptr, *o_ = nullptr, *resid_ = nullptr, *fin_ = nullptr;
    void* att_scr_ = nullptr;
    void* xq_[3] = {};                       // the products' q8_1 inputs of the hidden width
    float* deq_[3] = {};                     // the same inputs dequantized to fp32, for a BF16 trunk's projections
    void* xh_ = nullptr;                     // the MLP input as the experts' activation rows
    void* xo_ = nullptr;                     // the output projection's
    float *rlog_ = nullptr, *rw_ = nullptr;
    int32_t* ids_ = nullptr;
    unsigned long long* ex_ptr_ = nullptr;
    int32_t *ex_start_ = nullptr, *ex_ng_ = nullptr, *ex_dst_ = nullptr, *ex_tok_ = nullptr;
    void* ex_h_ = nullptr;                   // the down's input rows
    int32_t* ex_tk_ = nullptr;               // the experts' finish tickets
    float* ex_rows_ = nullptr;
    float* nrm1_ = nullptr;                     // [visit][kGuessRows][E] a guessed window's MLP inputs, a visit each
    int32_t* gs_ids_ = nullptr;                 // [visit][kGuessExperts] the guessed experts
    float *gs_log_ = nullptr, *gs_w_ = nullptr; // the guess's router scratch
    uint32_t* pf_sink_ = nullptr;               // the prefetch's keep-alive word
    uint32_t* fl_sink_ = nullptr;               // the projection fill's keep-alive word
    float* lp_ = nullptr;                       // the log probabilities' scratch
    float* blog_ = nullptr;                     // a batch window's logits, every row, before each session takes its own
    int32_t *io_d_ = nullptr, *tok_d_ = nullptr, *pos_d_ = nullptr;   // a call's tokens, positions, and segment table
    const bk::WindowSegs* at_d_ = nullptr;
    static constexpr int kGuessExperts = 8;     // the experts a window's guess requests a visit (rows x kGuessExperts / rows)
    static constexpr int kGuessRows = 2;        // the widest window guessed (wider ones keep the read-ahead)
};

// What the sessions of one model share: the forward scratch (with the layer split, the second card's too), the prompt path,
// the drafter's tap, the CPU experts and the batch windows' graphs. Made by the first session; the model keeps a weak
// reference (InklingModel::shared()).
class Session;

struct Shared {
    Scratch x, x1;                          // the first card's scratch, the second card's (the layer split)
    int max_rows = kWindowRows;
    uint64_t logits_gen = 0;             // widest forward call this model's sessions run
    float* hand = nullptr;                  // the layer split: page-locked slots of a call's rows crossing between the cards,
    int hand_slots = 0, tap_slot0 = 0;      // the crossings' first, then one per drafter tap
    std::unique_ptr<PromptRunner> prompt;   // PROMPT HOOK
    std::unique_ptr<CpuExperts> cpu;        // with a spill: the RAM experts' rows
    std::unique_ptr<DsparkBatch> ds_batch;  // DSPARK HOOK: multi-session batched commit & draft
    float* tap = nullptr;                   // DSPARK HOOK: the drafter's features of a call's rows (dspark_tap_bytes)
    model::BatchShared batch;
    std::vector<Session*> heat_sessions;    // with copies: the sessions whose kept rows rank them (a batch counts on its leader)
    int64_t kept_since_rebalance = 0;       // rows the slots' windows kept since the copies were last rebalanced (decode_kept)
    std::vector<std::pair<int, void*>> bufs;   // (device, allocation)
    ~Shared() {
        ds_batch.reset();
        prompt.reset();
        cpu.reset();
        int dev = 0;
        cudaGetDevice(&dev);
        for (auto [d, p] : bufs) {
            cudaSetDevice(d);
            cudaFree(p);
        }
        cudaSetDevice(dev);
        if (hand) cudaFreeHost(hand);
    }
    bool init(InklingModel& m, cudaStream_t stream, int max_pulls, std::string& err) {
        max_rows = call_rows_of(m);
        if (!alloc_scratch(m, x, m.device(), true, err)) return false;
        if (m.cards() > 1) {
            cudaSetDevice(m.card_device(1));
            const bool ok = alloc_scratch(m, x1, m.card_device(1), false, err);
            cudaSetDevice(m.device());
            if (!ok) return false;
            tap_slot0 = max_pulls;
            hand_slots = max_pulls + kDsTargets;
            if (cudaHostAlloc((void**) &hand, (size_t) hand_slots * max_rows * m.geo().n_embd * 4, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError();
                err = "cannot pin the layer split's hand-off rows";
                return false;
            }
        }
        if (!(cpu = CpuExperts::make(m, err)) && !err.empty()) return false;
        if (m.sessions() > 1 && m.dspark()) {
            ds_batch = std::make_unique<DsparkBatch>();
            if (!ds_batch->init(m.dspark(), m.sessions(), max_rows, max_rows, tap, m.context(), err))
                return false;
        }
        prompt = make_prompt(m, stream, err);   // PROMPT HOOK
        return prompt != nullptr || err.empty();
    }
    // One card's scratch on the current device; the first card's also the drafter's tap.
    bool alloc_scratch(InklingModel& m, Scratch& x, int dev, bool first, std::string& err) {
        const Geometry& g = m.geo();
        bool ok = true;
        const auto alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (!ok || cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
                ok = false;
                return nullptr;
            }
            bufs.emplace_back(dev, p);
            return p;
        };
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4); };
        const int64_t E = g.n_embd, R = max_rows;
        const int64_t ctx = m.context();
        // the row buffers of one call, by their roles in the walk
        for (float*& b : x.role_) b = f(R * E);
        x.emb_ = f(R * E);
        x.mix_ = f(3 * R * E);
        x.msg_ = f((int64_t) (g.loop_end - g.loop_start) * kStreams * R * E);
        x.ctrl_scr_ = f((int64_t) ctrl_scratch_floats(g.gate_rank));
        x.nrm_ = f(R * E);
        x.y_ = f(R * kProj);
        x.q_ = f(R * kHeads * kHeadDim); x.r_ = f(R * kHeads * kRel); x.sink_ = f(R * kHeads);
        x.o_ = f(R * E); x.resid_ = f(R * E); x.fin_ = f(R * E);
        x.att_scr_ = alloc(attention_decode_scratch(max_rows, std::max<int64_t>(ctx, g.window)));
        for (void*& q : x.xq_) q = alloc(bk::native_q8_1_bytes((int) E, max_rows));
        for (float*& d : x.deq_) d = f(R * E);
        x.xh_ = alloc((size_t) R * E * 2);
        x.xo_ = alloc(bk::native_q8_1_bytes(kOutRows, max_rows));
        x.rlog_ = f(R * g.n_expert); x.rw_ = f(R * g.n_used); x.ids_ = (int32_t*) alloc((size_t) R * g.n_used * 4);
        const int64_t pairs = R * g.n_used;
        x.ex_ptr_ = (unsigned long long*) alloc((size_t) pairs * 8);
        x.ex_start_ = (int32_t*) alloc((size_t) (pairs + 2) * 4);
        x.ex_ng_ = (int32_t*) alloc(16);
        x.ex_dst_ = (int32_t*) alloc((size_t) pairs * 4);
        x.ex_tok_ = (int32_t*) alloc((size_t) pairs * 4);
        x.ex_h_ = alloc(std::max(expert_h_bytes((int) pairs, g.n_ff_exp),
                                 bk::native_expert_scratch_bytes(pairs, g.n_ff_exp)));
        x.ex_tk_ = (int32_t*) alloc(expert_tickets() * 4);
        if (ok && cudaMemset(x.ex_tk_, 0, expert_tickets() * 4) != cudaSuccess) ok = false;
        x.ex_rows_ = f(pairs * E);
        x.nrm1_ = f((int64_t) g.visits.size() * Scratch::kGuessRows * E);
        x.gs_ids_ = (int32_t*) alloc((size_t) g.visits.size() * Scratch::kGuessExperts * 4);
        x.gs_log_ = f((int64_t) Scratch::kGuessRows * g.n_expert);
        x.gs_w_ = f(Scratch::kGuessExperts);
        x.pf_sink_ = (uint32_t*) alloc(4);
        x.fl_sink_ = (uint32_t*) alloc(4);
        x.lp_ = f((int64_t) bk::row_logprobs_scratch_floats(max_rows, g.n_vocab) + R * (bk::kLogprobStride + 1));
        x.blog_ = f(R * (int64_t) g.n_vocab);
        x.io_d_ = (int32_t*) alloc((size_t) (2 * R + kSegWords) * 4);
        x.tok_d_ = x.io_d_;
        x.pos_d_ = x.io_d_ + R;
        x.at_d_ = reinterpret_cast<const bk::WindowSegs*>(x.io_d_ + 2 * R);
        if (first && m.dspark()) tap = (float*) alloc(dspark_tap_bytes(max_rows));   // DSPARK HOOK (prompt tap lives in Prompt::Bufs loan arena)
        if (!ok) {
            cudaGetLastError();
            err = "out of device memory for the sessions' scratch";
            return false;
        }
        return true;
    }
};

// One card's side of a session's forward: its streams and events and its running counts of the experts' lookups. The first
// card's are the session's own members (stream_, ...); the layer split's second card has its own.
struct Lane {
    int device = 0;
    const Scratch* x = nullptr;
    cudaStream_t stream = nullptr, ra_st = nullptr, pf_st = nullptr;
    cudaEvent_t ra_ev = nullptr, ra_join = nullptr, gs_ev = nullptr, pf_ev = nullptr, pf_join = nullptr;
    cudaEvent_t hand = nullptr;                 // behind the card's half of a crossing
    uint32_t* ex_tally = nullptr;               // [layer][expert] lookups of the card's layers
    unsigned long long* rec_blobs = nullptr;    // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n = nullptr;                   // [visit] how many
    bool ra_on = false, pf_on = false;
    bool guess_pf = false;                      // the card guesses the next visit's experts into L2 (guess_prefetch_fits)
    int32_t* win_ids = nullptr;                 // [visit][kMaxRows][n_used] the last window's routed ids (with copies)
    // the next visit's input projection into L2 while a visit's merge waits on the CPU pool: its stream, fork and join
    // events, and its grid (0: the card's L2 is too small for it beside the guessed experts)
    cudaStream_t fl_st = nullptr;
    cudaEvent_t fl_ev = nullptr, fl_join = nullptr;
    bool fl_on = false;
    bool fl_pending = false;   // a fill forked and its join not queued: a call's end waits for it (drain_fills)
    int fl_blocks = 0;
};

class Session final : public model::BatchSession, private Scratch {
public:
    explicit Session(InklingModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        if (sh_) std::erase(sh_->heat_sessions, this);
        if (stream_) cudaStreamSynchronize(stream_);
        if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);
        if (!drain_fills()) {   // a fill that may still run keeps what it writes: the buffers and the shared scratch
            (void) new std::shared_ptr<Shared>(sh_);
            return;
        }
        if (!m_.wedged() && m_.has_spill() && ex_tally_) {   // how decode's lookups fell between the card and RAM
            tally_dirty_ = true;
            if (refresh_tally()) {
                uint64_t loan = 0;
                const CardShare sh = lookup_share(tally_h_, loan);
                const uint64_t all = sh.all, card = sh.card;
                if (m_.peer_device() >= 0)
                    basalt::log::info("basalt inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu on GPU %d, %llu on the CPU",
                                      (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                      (unsigned long long) sh.peer, m_.peer_device(), (unsigned long long) (all - card - sh.peer));
                else
                    basalt::log::info("basalt inkling2", "experts: %llu decode lookups, %.2f%% on the card, %llu on the CPU",
                                      (unsigned long long) all, all ? 100.0 * (double) card / (double) all : 100.0,
                                      (unsigned long long) (all - card));
                if (loan > 0)
                    basalt::log::info("basalt inkling2", "experts: %llu of the card's decode lookups went to loaned copies",
                                      (unsigned long long) loan);
            }
        }
        for (auto [d, p] : bufs_) {
            cudaSetDevice(d);
            cudaFree(p);
        }
        for (void* p : pinned_) cudaFreeHost(p);
        if (Lane& k = lane_[1]; k.stream) {
            cudaSetDevice(k.device);
            for (cudaEvent_t e : {k.ra_ev, k.ra_join, k.gs_ev, k.pf_ev, k.pf_join, k.fl_ev, k.fl_join, k.hand, io_ev1_})
                if (e) cudaEventDestroy(e);
            for (cudaStream_t st : {k.ra_st, k.pf_st, k.fl_st, k.stream})
                if (st) cudaStreamDestroy(st);
        }
        cudaSetDevice(m_.device());
        for (cudaEvent_t e : {hand0_, io_ev0_})
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : stage_ev_)
            if (e) cudaEventDestroy(e);
        for (cudaEvent_t e : {ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, fl_ev_, fl_join_})
            if (e) cudaEventDestroy(e);
        if (ra_st_) cudaStreamDestroy(ra_st_);
        if (pf_st_) cudaStreamDestroy(pf_st_);
        if (fl_st_) cudaStreamDestroy(fl_st_);
        if (stream_) cudaStreamDestroy(stream_);
        if (d_hist_) {
            cudaFree(d_hist_);
            d_hist_ = nullptr;
        }
    }

    bool init(std::string& err) {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ra_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&pf_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&fl_st_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ra_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&gs_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&pf_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&fl_ev_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&fl_join_, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create a stream";
            return false;
        }
        if (!walk(g_, walk_, err)) return false;
        {   // the runs of visits on each card (one run, the whole walk, on one card)
            std::vector<int> card_of((size_t) g_.n_layers);
            for (int l = 0; l < g_.n_layers; ++l) card_of[(size_t) l] = m_.card_of(l);
            segs_ = split_walk(g_, walk_, card_of);
        }
        if (m_.cards() > 1) {
            Lane& k = lane_[1];
            k.device = m_.card_device(1);
            k.guess_pf = guess_prefetch_fits(k.device);
            cudaSetDevice(k.device);
            bool sok = cudaStreamCreateWithFlags(&k.stream, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaStreamCreateWithFlags(&k.ra_st, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaStreamCreateWithFlags(&k.pf_st, cudaStreamNonBlocking) == cudaSuccess &&
                       cudaStreamCreateWithFlags(&k.fl_st, cudaStreamNonBlocking) == cudaSuccess;
            for (cudaEvent_t* e : {&k.ra_ev, &k.ra_join, &k.gs_ev, &k.pf_ev, &k.pf_join, &k.fl_ev, &k.fl_join, &k.hand, &io_ev1_})
                sok = sok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
            cudaSetDevice(m_.device());
            for (cudaEvent_t* e : {&hand0_, &io_ev0_}) sok = sok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
            if (!sok) {
                err = "cannot create the second card's streams";
                return false;
            }
        }
        bool ok = true;
        auto f = [&](int64_t n) { return (float*) alloc((size_t) n * 4, ok); };
        const int64_t E = g_.n_embd;
        const int call_rows = call_rows_of(m_);
        const int64_t ctx = m_.context();
        {
            auto align256 = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
            size_t need[2] = {0, 0};
            for (const Visit& v : g_.visits) {
                const int c = m_.card_of(v.layer);
                const bool ring = g_.swa[(size_t) v.layer];
                const int64_t cap = visit_cells(ring, (int64_t) g_.window, ctx);
                if (ring) need[c] += 2 * align256((size_t) kKvHeads * (size_t) cap * visit_row_bytes(ring));
                need[c] += 2 * align256((size_t) kConvRing * kKvHeads * kHeadDim * 4);
                need[c] += 2 * align256((size_t) kConvRing * (size_t) E * 4);
            }
            const size_t tally_b = align256((size_t) expert_pairs() * 4) +
                                   align256(g_.visits.size() * kAheadExperts * 8) +
                                   align256(g_.visits.size() * 4);
            need[0] += tally_b + align256(4 * 32);
            const size_t heat_b = m_.copies() ? align256((size_t) expert_pairs() * 4) +
                                                    align256(g_.visits.size() * (size_t) call_rows * g_.n_used * 4) +
                                                    align256(g_.visits.size() * 4)
                                              : 0;
            need[0] += heat_b;
            if (lane_[1].stream) need[1] += tally_b;
            // with the KV pool the window rings and convolution rings are a fixed region of the card's pool, mapped while the
            // session holds a conversation (an idle slot costs nothing); the counters stay allocated (cudaMalloc below)
            const size_t rings[2] = {need[0] - (pooled_rings() ? tally_b + align256(4 * 32) + heat_b : 0),
                                     need[1] - (pooled_rings() && lane_[1].stream ? tally_b : 0)};
            for (int c = 0; c < 2; ++c) {
                if (!need[c] || (pooled_rings() && !rings[c])) continue;
                const int dev = c == 0 ? m_.device() : lane_[1].device;
                cudaSetDevice(dev);
                void* slab = nullptr;
                if (pooled_rings()) {
                    if (!(slab = pooled_[c].add_fixed(rings[c], err))) { ok = false; break; }
                    arena_rem_[c] = rings[c];
                } else {
                    if (cudaMalloc(&slab, need[c]) != cudaSuccess) { ok = false; break; }
                    bufs_.emplace_back(dev, slab);
                    arena_rem_[c] = need[c];
                }
                arena_dev_[c] = dev;
                arena_ptr_[c] = static_cast<uint8_t*>(slab);
            }
            cudaSetDevice(m_.device());
        }
        int max_slot = 0;
        for (const Visit& v : g_.visits) max_slot = std::max(max_slot, v.slot);
        vc_.assign((size_t) max_slot + 1, VisitCache{});
        slot_card_.assign(vc_.size(), 0);
        for (const Visit& v : g_.visits) {
            VisitCache& c = vc_[(size_t) v.slot];
            slot_card_[(size_t) v.slot] = m_.card_of(v.layer);
            cudaSetDevice(m_.card_device(m_.card_of(v.layer)));   // a visit's caches on its layer's card
            c.ring = g_.swa[(size_t) v.layer];
            c.cap = visit_cells(c.ring, (int64_t) g_.window, ctx);
            const size_t bytes = (size_t) kKvHeads * (size_t) c.cap * visit_row_bytes(c.ring);
            if (!c.ring) {   // the range of the whole context reserved, backed from the card's KV pool as the conversation grows
                core::PooledKv& pk = pooled_[slot_card_[(size_t) v.slot]];
                for (int j = 0; j < 2 && ok; ++j)
                    if (!((j ? c.v : c.k) = pk.add(bytes / (size_t) c.cap, c.cap, err))) ok = false;
            } else {
                c.k = alloc(bytes, ok);
                c.v = alloc(bytes, ok);
            }
            c.k_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
            c.v_ring = f((int64_t) kConvRing * kKvHeads * kHeadDim);
            c.a_ring = f((int64_t) kConvRing * E);
            c.m_ring = f((int64_t) kConvRing * E);
        }
        if (pooled_rings()) arena_rem_[0] = arena_rem_[1] = 0;   // the counters below are allocated, not pooled
        if (Lane& k = lane_[1]; k.stream) {   // the second card's running counts
            cudaSetDevice(k.device);
            k.ex_tally = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
            k.rec_blobs = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
            k.rec_n = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
            if (ok) cudaMemset(k.ex_tally, 0, (size_t) expert_pairs() * 4);
            if (ok) cudaMemset(k.rec_n, 0, (size_t) g_.visits.size() * 4);
            for (const VisitCache& c : vc_)
                if (ok && !pooled_rings() && slot_card_[(size_t) (&c - vc_.data())] == 1) {
                    cudaMemset(c.k_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4);
                    cudaMemset(c.v_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4);
                    cudaMemset(c.a_ring, 0, (size_t) kConvRing * E * 4);
                    cudaMemset(c.m_ring, 0, (size_t) kConvRing * E * 4);
                }
            cudaDeviceSynchronize();
        }
        cudaSetDevice(m_.device());
        ex_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
        if (m_.copies()) {   // the kept rows' lookups that rank the copies (decode_kept)
            heat_tally_ = (uint32_t*) alloc((size_t) expert_pairs() * 4, ok);
            win_ids_ = (int32_t*) alloc(g_.visits.size() * (size_t) call_rows * g_.n_used * 4, ok);
            visit_layer_ = (int32_t*) alloc(g_.visits.size() * 4, ok);
            std::vector<int32_t> layer;
            for (const Visit& v : g_.visits) layer.push_back(v.layer);
            if (ok && basalt::core::device_copy(visit_layer_, layer.data(), layer.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) ok = false;
        }
        rec_blobs_ = (unsigned long long*) alloc((size_t) g_.visits.size() * kAheadExperts * 8, ok);
        rec_n_ = (int32_t*) alloc((size_t) g_.visits.size() * 4, ok);
        pick_ = (int32_t*) alloc(4 * 32, ok);
        if (ok && cudaMallocHost((void**) &pick_h_, 4 * 32) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(pick_h_);
        pick_all_ = (int32_t*) alloc((size_t) kMaxRows * 4, ok);
        if (ok && cudaMallocHost((void**) &pick_all_h_, (size_t) kMaxRows * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(pick_all_h_);
        if (ok && cudaMallocHost((void**) &io_h_, (size_t) kStage * (2 * call_rows + kSegWords) * 4) != cudaSuccess) ok = false;
        else if (ok) pinned_.push_back(io_h_);
        for (cudaEvent_t& e : stage_ev_)
            if (ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) ok = false;
        arena_rem_[0] = arena_rem_[1] = 0;
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        // the scratch every session of the model shares: the first session makes it
        sh_ = std::static_pointer_cast<Shared>(m_.shared().lock());
        const bool first = !sh_;
        if (!sh_) {
            size_t pulls = 0;   // the most row buffers one crossing takes
            for (const Segment& sg : segs_) pulls = std::max(pulls, sg.pull.size());
            sh_ = std::make_shared<Shared>();
            if (!sh_->init(m_, stream_, (int) pulls, err)) return false;
            m_.shared() = sh_;
        }
        static_cast<Scratch&>(*this) = sh_->x;
        lane_[0] = Lane{m_.device(), &sh_->x, stream_, ra_st_, pf_st_, ra_ev_, ra_join_, gs_ev_, pf_ev_, pf_join_, hand0_, ex_tally_,
                        rec_blobs_, rec_n_};
        lane_[0].win_ids = win_ids_;
        lane_[0].fl_st = fl_st_;
        lane_[0].fl_ev = fl_ev_;
        lane_[0].fl_join = fl_join_;
        for (int c = 0; c < m_.cards(); ++c) lane_[c].fl_blocks = fill_blocks(m_.card_device(c));
        if (first) basalt::log::info("basalt inkling2", "projection fill: %d blocks", lane_[0].fl_blocks);
        lane_[0].guess_pf = guess_prefetch_fits(lane_[0].device);
        lane_[1].x = &sh_->x1;
        for (const VisitCache& c : vc_) {   // (a pooled region's pages come zeroed when it is mapped)
            if (pooled_rings() || slot_card_[(size_t) (&c - vc_.data())] != 0) continue;
            cudaMemsetAsync(c.k_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4, stream_);
            cudaMemsetAsync(c.v_ring, 0, (size_t) kConvRing * kKvHeads * kHeadDim * 4, stream_);
            cudaMemsetAsync(c.a_ring, 0, (size_t) kConvRing * E * 4, stream_);
            cudaMemsetAsync(c.m_ring, 0, (size_t) kConvRing * E * 4, stream_);
        }
        if (ok) cudaMemsetAsync(ex_tally_, 0, (size_t) expert_pairs() * 4, stream_);
        if (ok && heat_tally_) cudaMemsetAsync(heat_tally_, 0, (size_t) expert_pairs() * 4, stream_);
        if (ok) cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_);
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = "the session stream failed during initialization";
            return false;
        }
        if (!dspark_.init(m_.dspark(), g_, m_.context(), call_rows, sh_->tap, m_.flags().diag_dump,   // DSPARK HOOKS
                          m_.cache_int8(), err))
            return false;
        count_backed();
        // without the pool the caches back the whole context at start, held; with it nothing until a conversation comes
        if (!m_.flags().kv_pool && !ensure_positions(m_.context(), err)) return false;
        if (heat_tally_) sh_->heat_sessions.push_back(this);
        return true;
    }

    // The server's own buffers are in place: the copies' count takes them in, once (InklingModel::settle_start).
    model::Result prepare() override {
        if (model::Result r = m_.settle_start(); !r.ok()) return r;
        return m_.wedged() ? wedged() : model::Result{};
    }

    model::Result decode_window(const model::DecodeRequest& r) override {
        if (r.n_tokens < 1) return {model::Status::Error, "inkling2: an empty window"};
        if (stale_ && r.pos > 0) return stale();
        if (m_.wedged()) return wedged();
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the window runs past the context"};
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        std::string err;
        const int64_t loaned_before = m_.loaned();
        if (heat_tally_) settle_window(r.pos);
        if (r.pos == 0 && !restart_positions(r.n_tokens, 0)) return wedged();
        if (!ensure_positions(r.pos + r.n_tokens, err)) return grow_failed(err);
        if (heat_tally_) {   // the placement changes due at this position, before any row at or past it runs
            // a request whose part was read in windows (a short one) never went through prefill_chunk, so its start is
            // here: no rebalance scheduled yet, or one past a rewind
            if (rebalances() && (next_rebalance_ < 0 || next_rebalance_ > r.pos + kRebalanceRows)) rebalance_copies(r.pos, true);
            else if (rebalances() && r.pos >= next_rebalance_) rebalance_copies(r.pos, false);
            if (m_.loan_pending() && r.pos >= m_.loan_publish_at() && !publish_loan(r.pos)) return wedged();
            if (m_.wedged()) return wedged();
        }
        if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
        const Admitted held{*this};
        hist_.resize((size_t) r.pos);
        if (r.pos == 0) stale_ = true;
        capture_ms_ = 0.0;
        for (int t0 = 0; t0 < r.n_tokens; t0 += kWindowRows) {
            const int n = std::min(kWindowRows, r.n_tokens - t0);
            const bool last = t0 + n == r.n_tokens;
            const bool want = r.row_tokens || (last && (r.next_token || r.logits));
            const int head = !want ? 0 : r.row_tokens ? n : 1;
            if (t0 > 0) fold_rows(win_rows_);   // a window wider than one call: the rows before its last call are prompt rows
            if (!forward(r.tokens + t0, nullptr, n, r.pos + t0, head, err)) {
                if (!m_.wedged() && m_.loaned() != loaned_before) {
                    m_.wedge();
                    basalt::log::error("basalt inkling2", "a window failed after publishing prompt loan copies; restart the engine");
                }
                return {model::Status::Error, "inkling2: " + err};
            }
            if (heat_tally_) {
                win_pos_ = r.pos;
                win_off_ = t0;
                win_rows_ = n;
            }
            lookups_ += (int64_t) n * g_.n_used * (int64_t) g_.visits.size();
            for (int i = 0; i < n; ++i) hist_.push_back(r.tokens[t0 + i]);
            head_rows_ = head;
            logits_ = head > 0 ? blog_ : nullptr;
            if (head > 0) logits_gen_ = ++sh_->logits_gen;
            if (!want) continue;
            if (!pick(r, r.row_tokens ? t0 : 0, head, err)) return {model::Status::Error, "inkling2: " + err};
            if (r.row_tokens)
                for (int i = 0; i < n; ++i) r.row_tokens[t0 + i] = picks_[(size_t) i];
            if (last && r.next_token) *r.next_token = picks_[(size_t) head - 1];
            if (last && r.logits)
                cudaMemcpyAsync(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost, stream_);
        }
        if (const model::Result done = end_call("the window failed"); !done.ok()) return done;
        stale_ = false;
        if (heat_tally_ && !m_.submit_loan(r.pos + kLoanLagRows)) return wedged();
        return {};
    }

    // The rows the last window keeps rank the copies; rejected drafts never count, so the ranking follows the token stream.
    model::Result decode_kept(model::ModelSession* const* sessions, const int* kept, int n) override {
        for (int i = 0; i < n; ++i) {
            Session& s = *static_cast<Session*>(sessions[i]);
            if (s.win_rows_ > 0) s.fold_rows(std::clamp(kept[i] - s.win_off_, 0, s.win_rows_));
            for (const BatchSeg& b : batch_segs_)   // a batch's: on this session, its leader
                if (b.s == &s) fold_rows(std::clamp(kept[i], 0, b.rows), nullptr, b.row0);
        }
        batch_segs_.clear();
        // Several sessions (one alone rebalances in its windows): the copies follow the slots' lookups too, between windows,
        // after each kRebalanceRows a slot of kept rows. A request's first grows rank by the rows before it, which may be
        // another conversation's; what that ranking sent back returns once the slots' own rows route to it.
        if (heat_tally_ && !rebalances() && m_.copies() && !m_.lent() && m_.promoted() > 0 && m_.promoted() < m_.spill().spilled) {
            for (int i = 0; i < n; ++i) sh_->kept_since_rebalance += std::max(0, kept[i]);
            if (sh_->kept_since_rebalance >= kRebalanceRows * n) {
                sh_->kept_since_rebalance = 0;
                const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
                if (!feed_heat()) return wedged();
                const int64_t held = m_.card_copies();
                if (const int swaps = m_.rebalance(kRebalanceSwaps); swaps > 0 || m_.wedged())
                    m_.log_copy_change(("rebalance between windows (" + std::to_string(swaps) + " swaps)").c_str(), held, 0, true);
                if (m_.wedged()) return wedged();
            }
        }
        return {};
    }

    // A window never crosses a position where the placement changes (a rebalance, the loan's publication, a cache grow that
    // can send copies back), so every row runs under the placement its position fixes, whatever the windows' widths.
    int window_limit(int64_t pos) const override {
        if (!heat_tally_ || sh_.use_count() > 1) return 0;
        int64_t room = INT64_MAX;
        const auto bound = [&](int64_t at) {
            if (at > pos) room = std::min(room, at - pos);
        };
        if (rebalances() && next_rebalance_ >= 0) bound(next_rebalance_after(pos));
        if (m_.loan_pending()) bound(m_.loan_publish_at());
        if (m_.promoted() > 0 && backed_ < m_.context())
            bound(backed_ > pos ? backed_ : (pos / kv_step() + 1) * kv_step());
        return room == INT64_MAX ? 0 : (int) std::min<int64_t>(room, kWindowRows);
    }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches and rings (the kernels take them per segment), its
    // drafter's context, its logits and its draws; a row gives the bits it gives in its own window.
    int batch_rows() const override { return sh_->max_rows; }

protected:
    // the hooks of the shared driver (model/batch_driver.hpp)
    const char* batch_name() const override { return "inkling2"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return sh_->batch; }
    cudaStream_t batch_stream() const override { return stream_; }
    bool batch_ready() const override { return !m_.wedged(); }
    bool batch_key_per_seg() const override { return false; }
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override {
        if (stale_) {
            err = stale().message;
            return false;
        }
        return ensure_positions(r.pos + r.n_tokens, err);
    }
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) override {
        if (!admit(err)) return false;
        Admitted held{*this};   // passed to the driver (batch_end) once the stage succeeds
        if (!drop_stale_read_ahead(err)) return false;
        const bk::WindowSegs wsegs = v.w.device_segs();
        int max_seg_rows = 1;
        for (int i = 0; i < wsegs.n; ++i) max_seg_rows = std::max(max_seg_rows, wsegs.row0[i + 1] - wsegs.row0[i]);
        key.push_back((uint64_t) stage(v.w.tokens.data(), nullptr, v.w.rows, 0, v.w.positions.data(), &wsegs));
        const int m_rows = max_seg_rows * (kHeads / kKvHeads);
        key.push_back((uint64_t) (m_rows > 16 ? (m_rows + 31) / 32 : 0));
        key.push_back(cpu_ = cpu_layers());
        if (cpu_) sh_->cpu->wake();
        if (!check(err)) return false;
        ++sh_->logits_gen;
        tally_dirty_ = true;
        held.passed = true;
        return true;
    }
    bool batch_end(std::optional<cudaError_t> synced) override {
        if (synced) return complete(*synced);
        release();
        return false;
    }
    bool batch_forward(const model::BatchView& v, std::string&) override {
        view_ = &v;
        body(v.w.rows, v.w.rows, full_keys_of(v.w.max_pos, v.w.rows));
        view_ = nullptr;
        return true;
    }
    void batch_take(const model::BatchView& v, int i) override {
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const int h = v.head[i];
        const int64_t V = g_.n_vocab;
        hist_.resize((size_t) r.pos);
        hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
        dspark_.note(r.pos, r.n_tokens);   // DSPARK HOOK
        lookups_ += (int64_t) r.n_tokens * g_.n_used * (int64_t) g_.visits.size();
        if (heat_tally_) {   // this session's rows of the batch, in its leader's routed ids, wait for decode_kept
            Session& lead = *static_cast<Session*>(v.ss[0]);
            if (i == 0) lead.batch_segs_.clear();
            lead.batch_segs_.push_back({this, sg.row0, sg.rows});
        }
        head_rows_ = h;
        if (h == 0) { logits_ = nullptr; return; }
        logits_ = blog_ + (size_t) (sg.row0 + sg.rows - h) * V;
        logits_gen_ = sh_->logits_gen;
        if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, (size_t) V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
    // A batch window whose every request draws greedily with no logit bias and no penalty: the leader draws every row of
    // the window in one launch (a row's pick reads its own logits only, so each segment's picks are its own draw's) and
    // each session takes its head rows' picks; else each session draws its own.
    static bool greedy_window(const model::BatchView& v) {
        for (int i = 0; i < v.n; ++i) {
            const model::DecodeRequest& r = v.reqs[i];
            if (static_cast<const Session*>(v.ss[i])->bias_on_) return false;
            if (!r.sampling) continue;
            if (!r.sampling->greedy && r.sampling->temperature > 0.f) return false;
            if (r.sampling->penalty_last_n > 0 && r.history != nullptr && r.history_len > 0) return false;
        }
        return true;
    }
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        if (!greedy_window(v)) return draw(v.reqs[i], 0, v.head[i], err, v.stream);
        if (!draw_setup(v.reqs[i], 0, v.head[i], err, v.stream)) return nullptr;
        Session& lead = *static_cast<Session*>(v.ss[0]);
        if (i == 0) {
            bk::SamplerParams gp;
            gp.greedy = true;
            gp.temperature = 0.f;
            bk::sample_tokens(blog_, v.w.rows, g_.n_vocab, nullptr, 0, gp, pick_all_, v.stream);
            if (cudaMemcpyAsync(pick_all_h_, pick_all_, (size_t) v.w.rows * 4, cudaMemcpyDeviceToHost, v.stream) != cudaSuccess) {
                err = "the pick failed";
                return nullptr;
            }
        }
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        return lead.pick_all_h_ + (sg.row0 + sg.rows - v.head[i]);
    }

public:
    // With several slots a prompt reads in pieces of the canonical grid (each ends at the next multiple of kPromptChunk of
    // the absolute position, in one call or one call a piece): a piece of more rows than window_read() runs the prompt path
    // in one chunk, a shorter one decode windows, so a prompt's rows take the same arithmetic alone or beside other
    // requests; no read widens its chunk. A prompt-path piece reads beside the windows (r.beside, on a worker thread): it
    // holds the placement only while it settles its caches, and stages the RAM experts from RAM, never from the card's
    // copies, which a window's grow may move meanwhile. A shorter piece (the windows' scratch) reads between rounds, and
    // under gpu-mode peer every piece does (its rows cross to the second card beside the windows' own). One session reads
    // a prompt as one call's chunks, widened when the copies make room.
    int prefill_window_rows() const override { return sh_->prompt && m_.cards() == 1 && m_.sessions() > 1 ? kPromptChunk : 0; }
    int prefill_beside_rows() const override { return m_.peer_device() < 0 ? window_read() + 1 : INT_MAX; }
    bool prefill_yieldable() const override { return sh_->prompt && m_.cards() == 1 && m_.peer_device() < 0; }
    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        std::optional<core::OnDevice> on;
        if (r.beside) on.emplace(m_.device());
        std::unique_lock<std::recursive_mutex> place(m_.placement_mu());
        if (stale_ && r.pos > 0) return stale();
        if (m_.wedged()) return wedged();
        if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "inkling2: the prompt runs past the context"};
        const int grid = prefill_window_rows();
        // the piece ending at `at` + up to `left` rows: the grid's, or the whole read
        const auto piece = [&](int64_t at, int64_t left) { return (int) (grid > 0 ? std::min<int64_t>(left, (at / grid + 1) * grid - at) : left); };
        const bool staged = sh_->prompt && r.n_tokens > window_read();
        if (r.beside && (piece(r.pos, r.n_tokens) != r.n_tokens || !staged))
            return {model::Status::Error, "inkling2: a read beside the windows is one prompt-path piece of the grid"};
        if (heat_tally_) settle_window(r.pos);
        if (!restart_positions(r.pos + std::max(r.n_tokens, r.total_tokens), r.pos)) return wedged();
        if (std::string e; !ensure_positions(r.pos + r.n_tokens, e)) return grow_failed(e);
        // a request's start: the copies follow the lookups so far (a staged read takes the loan's memory back first)
        if (heat_tally_ && !staged) rebalance_copies(r.pos + r.n_tokens, true);
        if (m_.wedged()) return wedged();
        hist_.resize((size_t) r.pos);
        stale_ = true;   // until the rows are in (an error or an exception leaves it set)
        tally_dirty_ = true;
        int done = 0;
        while (done < r.n_tokens) {
            if (done > 0 && r.stop && r.stop()) break;
            const int64_t at = r.pos + done;
            const int n = piece(at, r.n_tokens - done);
            if (done > 0 && r.yield && r.yield->requested && r.yield->requested(done, n)) {   // a grid boundary gives way
                r.yield->tokens = done;
                r.yield->chunk_rows = 0;
                break;
            }
            model::Result res;
            if (sh_->prompt && n > window_read()) {   // PROMPT HOOK; a failed read's rows are no prefix to go on from
                model::PrefillRequest q = r;
                q.tokens = r.tokens + done;
                q.n_tokens = n;
                q.pos = at;
                q.total_tokens = r.total_tokens - done;
                if (grid > 0) {   // one chunk: the call reports and gives way between pieces
                    q.yield = nullptr;
                    q.chunk_rows = 0;
                    q.progress = nullptr;
                }
                PromptRunner::Prepare prepare;
                if (heat_tally_)
                    prepare = [&] {
                        const std::lock_guard<std::recursive_mutex> held(m_.placement_mu());
                        if (!recall_loan(at)) return false;
                        rebalance_copies(at + n, true);
                        return !m_.wedged();
                    };
                if (r.beside) {   // the piece runs while the windows do: the placement is theirs meanwhile
                    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "inkling2: the session stream failed"};
                    place.unlock();
                }
                res = sh_->prompt->read(q, hist_, vc_, dspark_, stream_, prepare);
                if (grid == 0) {   // the call's own yield and progress
                    stale_ = !res.ok();
                    if (!res.ok()) hist_.resize((size_t) r.pos);
                    return res;
                }
            } else {
                res = read_windows(r, done, n);
            }
            if (!res.ok()) {
                hist_.resize((size_t) r.pos);
                return res;
            }
            done += n;
            if (grid > 0 && r.progress) r.progress(done);
        }
        stale_ = false;
        return {};
    }
    // Rows [t0, t0 + n) of a read as decode windows on the session's scratch.
    model::Result read_windows(const model::PrefillRequest& r, int t0, int n) {
        std::string err;
        if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
        const Admitted held{*this};
        for (int t = t0; t < t0 + n; t += kWindowRows) {
            if (r.stop && r.stop()) break;
            const int k = std::min(kWindowRows, t0 + n - t);
            if (!forward(r.tokens + t, nullptr, k, r.pos + t, 0, err, false)) return {model::Status::Error, "inkling2: " + err};
            if (heat_tally_) fold_rows(k);
            for (int i = 0; i < k; ++i) hist_.push_back(r.tokens[t + i]);
            if (r.progress && (((t - t0) / kWindowRows) % 64 == 63 || t + k == t0 + n)) {
                cudaStreamSynchronize(stream_);
                r.progress(t + k);
            }
        }
        return end_call("the prompt failed");
    }

    // ---- [vision] images (vision.hpp, vision_encoder.hpp): a picture's rows stand in for its pad tokens' embeddings, taken
    // as they are (no embedding norm); the history holds the pad token at their positions.
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid) override {
        if (m_.wedged()) return wedged();
        ImageEncoder& enc = m_.encoder();
        if (!enc.staged()) return {model::Status::NotImplemented, "inkling2: started without --vision"};
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        std::string err;
        if (!feed_heat()) return wedged();   // the encoder's room sends the lowest-ranked copies back
        if (!enc.encode(data, bytes, rows, n_rows, grid, err)) return {model::Status::Error, "inkling2: " + err};
        if (n_rows <= 0 || rows.size() != (size_t) n_rows * (size_t) g_.n_embd)
            return {model::Status::Error, "inkling2: the projector's rows are not the model's width"};
        return {};
    }
    void images_done() override {
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        for (Session* o : sh_->heat_sessions) o->settle_hits();   // the refill places copies again
        m_.encoder().release();
    }
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override {
        if (stale_ && pos > 0) return stale();
        if (m_.wedged()) return wedged();
        if (pos + n_rows > m_.context()) return {model::Status::Refused, "inkling2: the picture runs past the context"};
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        if (heat_tally_) settle_window(pos);
        if (std::string e; !ensure_positions(pos + n_rows, e)) return grow_failed(e);
        hist_.resize((size_t) pos);
        stale_ = true;
        if (sh_->prompt && n_rows > kChunkRead) {
            PromptRunner::Prepare prepare;
            if (heat_tally_) prepare = [&] { return recall_loan(pos); };
            const model::Result res = sh_->prompt->read_rows(rows, n_rows, pos, g_.image_token, hist_, vc_, dspark_, stream_, prepare);
            stale_ = !res.ok();
            if (!res.ok()) hist_.resize((size_t) pos);
            return res;
        }
        std::string err;
        if (!admit(err)) return {model::Status::Error, "inkling2: " + err};
        const Admitted held{*this};
        for (int at = 0; at < n_rows; at += kWindowRows) {
            const int n = std::min(kWindowRows, n_rows - at);
            if (!forward(nullptr, rows + (size_t) at * g_.n_embd, n, pos + at, 0, err)) return {model::Status::Error, "inkling2: " + err};
            if (heat_tally_) fold_rows(n);
            for (int i = 0; i < n; ++i) hist_.push_back(g_.image_token);
        }
        const model::Result res = end_call("the image rows failed");
        if (res.ok()) stale_ = false;
        return res;
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, "inkling2: " + e};
        return {};
    }

    // a draw of one row again, with the tokens the mask bans
    model::Result resample_row(int row, const uint32_t* allow_mask, int32_t& token) override {
        std::string e;
        if (!logits_ || logits_gen_ != sh_->logits_gen || row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: the row is not in the last window"};
        if (!device_mask(d_mask_, allow_mask, e)) return {model::Status::Error, "inkling2: " + e};
        bk::SamplerParams sp = sampling_;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        sp.allow_mask = d_mask_;
        sp.counter += (uint64_t) row;
        bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab,
                          history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr, history_len_, sp, pick_ + 24, stream_);
        int32_t t = 0;
        if (cudaMemcpyAsync(&t, pick_ + 24, 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the masked draw failed"};
        token = t;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (!logits_ || logits_gen_ != sh_->logits_gen || row0 < 0 || n < 1 || row0 + n > head_rows_) return {model::Status::Error, "inkling2: the session keeps the last window's logits only"};
        float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
        int32_t* d_pick = pick_ + 16;
        cudaMemcpyAsync(d_pick, picks, (size_t) n * 4, cudaMemcpyHostToDevice, stream_);
        bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, d_pick, top, d_out, lp_, stream_);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the log probabilities failed"};
        return {};
    }

    // SLEEP / WAKE: the card's copies of the RAM experts go back to RAM (decode reads them there) and return at the wake; the
    // driver moves the rest. A model that kept every expert on the card has nothing to lend: ok, no slots, SLEEP goes on.
    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        if (m_.wedged()) return wedged();
        if (!m_.copies()) return {};
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        if (cudaStreamSynchronize(stream_) != cudaSuccess || !feed_heat()) return wedged();
        if (low && !recall_loan(-1)) return wedged();
        if (!m_.lend(low))
            return {model::Status::Error, low ? "inkling2: the expert copies could not go back to RAM"
                                              : "inkling2: the expert copies could not come back to the card"};
        expert_slots = expert_pairs() - m_.spill().spilled + m_.promoted();
        return {};
    }

    // VRAM: the copies resize to leave `mib` free (< 0: the start's --vram-reserve-mib). A card that holds every expert has
    // no copies to resize: refused unless it already leaves that much.
    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        if (m_.wedged()) return wedged();
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        if (cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "inkling2: the session stream failed before resizing VRAM"};
        if (!feed_heat()) return wedged();
        const bool fits = m_.resize_reserve((uint64_t) (mib < 0 ? std::max(m_.flags().vram_reserve_mib, 0) : mib) << 20);
        expert_slots = m_.copies() ? expert_pairs() - m_.spill().spilled + m_.promoted() : -1;
        if (!fits) return {model::Status::Error, "inkling2: the card cannot leave " + std::to_string(mib) + " MiB free: the experts it holds are not copies, or the copies could not go back"};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        if (!logits_ || logits_gen_ != sh_->logits_gen || row < 0 || row >= head_rows_) return {model::Status::Error, "inkling2: no logits for that row"};
        if (basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "inkling2: copying the logits failed"};
        return {};
    }

    model::Result set_history(const int32_t* tokens, int64_t n) override {
        hist_.assign(tokens, tokens + n);
        return {};
    }

    // DSPARK HOOK: the drafter's windows (the anchor and up to seven drafts) and blocks
    int max_window() const override { return dspark_.on() ? std::clamp(m_.flags().spec, 1, kWindowRows) : 1; }
    bool window_cold() const override { return window_cold_; }
    double window_capture_ms() const override { return capture_ms_; }
    int prompt_fold_window() const override { return kWindowRows; }
    bool copy_drafts() const override { return max_window() > 1; }   // prompt lookup: any window's rows verify alike
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (m_.wedged()) return wedged();
        DsDrawMeta dm{};
        const bool narrow = has_sampling_ &&
                            bk::sampler_list_len(sampling_.top_k, g_.n_vocab) <= bk::kSamplerNarrowMax;
        if (narrow && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts) {
            dm.anchor = anchor;
            dm.pos = (int32_t) pos;
            dm.top_k = sampling_.top_k;
            dm.min_keep = sampling_.min_keep;
            dm.temperature = sampling_.temperature;
            dm.top_p = sampling_.top_p;
            dm.min_p = sampling_.min_p;
            dm.seed = sampling_.seed;
        }
        return dspark_.draft_begin(anchor, pos, n, stream_, dm.temperature > 0.0f ? &dm : nullptr);
    }
    model::Result draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n,
                              int count) override {
        if (m_.wedged()) return wedged();
        if (!sh_->ds_batch || !sh_->ds_batch->on() || count <= 1)
            return ModelSession::draft_batch(peers, anchors, pos, n, count);
        if (count > bk::kWindowSegsMax) {
            for (int i = 0; i < count; ++i) {
                Session* s = dynamic_cast<Session*>(peers[i]);
                if (!s || s->sh_ != sh_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
            }
            for (int i = 0; i < count; ++i) {
                Session* s = static_cast<Session*>(peers[i]);
                if (model::Result r = s->dspark_.draft_begin(anchors[i], pos[i], n[i], stream_); !r.ok()) return r;
            }
            return {};
        }
        DsparkHook* hooks[bk::kWindowSegsMax] = {};
        for (int i = 0; i < count; ++i) {
            Session* s = dynamic_cast<Session*>(peers[i]);
            if (!s || s->sh_ != sh_) return ModelSession::draft_batch(peers, anchors, pos, n, count);
            hooks[i] = &s->dspark_;
        }
        return sh_->ds_batch->draft(hooks, anchors, pos, n, count, stream_);
    }
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        if (m_.wedged()) return wedged();
        return dspark_.draft_end(ids, conf, max_n, n, need, stream_);
    }

    // ---- conversations: the full-attention visits' cells by position (save_cells / restore_cells), the window rings and
    // the convolutions' rings by checkpoint (running_state). A window ring holds its window (or the context) and
    // kWindowRows positions past it, and a convolution ring kConvRing, so a checkpoint at `pos` is intact while the
    // session has not run more than kWindowRows rows past it.
    size_t visit_row_bytes(bool ring) const {
        return (size_t) kv_cache_row_bytes(m_.cache_fp8() || (m_.cache_nvfp4() && ring), m_.cache_int8(),
                                           m_.cache_nvfp4() && !ring);
    }
    size_t row_bytes() const { return visit_row_bytes(false); }
    static model::Result stale() {
        return {model::Status::Error, "inkling2: a failed read left the conversation's state unknown: start it over or restore a checkpoint"};
    }
    uint64_t cell_bytes() const { return (uint64_t) kKvHeads * row_bytes(); }

    static model::Result wedged() { return {model::Status::Error, "inkling2: the model is wedged; restart the engine"}; }

    // False once a cache's backing could not be confirmed (a clear or a release): the model stops then.
    bool caches_usable() {
        bool ok = dspark_.usable();   // DSPARK HOOK
        for (const core::PooledKv& p : pooled_) ok = ok && p.usable();
        if (!ok && !m_.wedged()) {
            m_.wedge();
            basalt::log::error("basalt inkling2", "a cache's device memory could not be confirmed: every later request is refused");
        }
        return ok;
    }

    // The positions every full-attention cache backs: the visits' and the drafter's full layers'.
    void count_backed() {
        backed_ = m_.context();
        for (const core::PooledKv& p : pooled_)   // the positions the mapped granules hold
            if (!p.empty()) backed_ = std::min(backed_, (int64_t) (p.cell_backing() / p.position_bytes()));
        if (dspark_.on()) backed_ = std::min(backed_, std::max<int64_t>(0, dspark_.backed_cells() - kDsBlock));
    }

    // The copies' placement changes at positions the token stream fixes (window_limit): a rebalance every kRebalanceRows
    // positions of a turn, the prompt loan kLoanLagRows positions after the turn's first window (its uploads overlap the
    // windows before).
    static constexpr int kRebalanceSwaps = 64;
    static constexpr int64_t kRebalanceRows = 256;
    static constexpr int64_t kLoanLagRows = 32;

    // The decode read-ahead's saved expert addresses (rec_blobs_, written by the window before) are dropped once a copy has
    // moved or gone since: their memory may hold another expert or be unmapped. The epoch counts as seen once the drop is
    // queued.
    bool drop_stale_read_ahead(std::string& err) {
        const uint64_t epoch = m_.placement_epoch();
        if (seen_epoch_ == epoch) return true;
        if (cudaMemsetAsync(rec_n_, 0, (size_t) g_.visits.size() * 4, stream_) != cudaSuccess) {
            err = "inkling2: the read-ahead records could not be dropped";
            return false;
        }
        seen_epoch_ = epoch;
        return true;
    }
    // A refused grow: request-local while the model goes on (no room even with every copy back), the end of the engine when
    // it stopped (a shortage of counted memory, an unconfirmed step).
    model::Result grow_failed(const std::string& err) const {
        return {m_.wedged() ? model::Status::Error : model::Status::Refused, "inkling2: " + err};
    }
    // The KV pool: before a run reaches `positions`, the full visits' caches and the drafter's full layers back them from
    // their card's pool (in steps of an allocation granule of the visits' caches), and when the card has no room the RAM
    // experts' card copies go back to RAM first, the lowest ranked first, until the grow leaves the effective reserve
    // (held_free) free by the counted room, as far as copies remain: best effort. False when the pool is short (nothing
    // changes then), or when even without any copy the card has no room.
    bool ensure_positions(int64_t positions, std::string& err) {
        if (positions <= backed_) return true;
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
        // without --vram-reserve-mib a slot that takes a conversation beside another one counts its window graphs at their
        // cap (InklingModel::slots_holding): the keep counts one slot's
        const bool takes = !holding_ && m_.flags().kv_pool;
        const uint64_t graph_room = takes && !m_.spare_given() && m_.slots_holding() > 0
                                        ? (uint64_t) kWindowGraphs * kWindowGraphMiB * kPlanMiB : 0;
        uint64_t grow = grow_bytes(target, positions) + graph_room;
        const uint64_t keep_free = m_.held_free(m_.elastic_keep());
        const int64_t at = backed_;
        // the pool first: a short pool changes nothing
        for (int c = 0; c < m_.cards(); ++c)
            if (const uint64_t need = grow_on(c, target, positions); need > m_.kv_pool(c).pool.free()) {
                err = "the KV pool has no room for " + std::to_string(target) + " positions in this slot (" +
                      std::to_string(m_.kv_pool(c).pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
                return false;
            }
        // the copies go back until the grow leaves the reserve free by the counted room (the caches take the reserve itself
        // only once no copy is left: the reserve is the copies' target, not a floor the caches stop at)
        const int64_t before = m_.card_copies();
        const auto make_room = [&] {   // false: a demote failed (the model is wedged then)
            if (give_back(grow + keep_free, [&] { return m_.room(); }, [&] { return m_.promoted(); },
                          [&](uint64_t b, uint64_t& freed) { return feed_heat() && m_.demote(b, freed); }))
                return true;
            err = "the caches cannot grow: the expert copies could not go back to RAM";
            return false;
        };
        const auto log_grow = [&](bool ok) {
            if (m_.card_copies() != before || m_.wedged())
                m_.log_copy_change(((ok ? "cache grow to " : "cache grow failed for ") + std::to_string(target) + " positions at " +
                                    std::to_string(at)).c_str(), before, grow);
        };
        if (!make_room()) {
            log_grow(false);
            return false;
        }
        uint64_t backing0 = backing_bytes();
        bool out_of_memory = false;   // the failure was the device lacking the memory, nothing left half done
        const auto map = [&] {
            for (int c = 0; c < m_.cards(); ++c) {
                if (pooled_[c].empty()) continue;
                const core::OnDevice on(m_.card_device(c));
                bool refused = false;
                if (!pooled_[c].back(target, m_.kv_pool(c), nullptr, refused, err)) {
                    out_of_memory = pooled_[c].out_of_memory();
                    return false;
                }
            }
            // DSPARK HOOK: the drafter's full layers, counted in the main card's pool
            core::SharedKvPool& p0 = m_.kv_pool(0);
            const uint64_t want = dspark_.grow_bytes(target, positions), d0 = dspark_.backing_bytes();
            {
                const std::lock_guard<std::mutex> lk(p0.mu);
                if (!p0.pool.take(want)) {
                    err = "the KV pool has no room for the drafter's cells";
                    return false;
                }
            }
            const bool ok = dspark_.ensure(target, positions, err);
            if (const uint64_t got = dspark_.backing_bytes() - d0; got < want) {
                const std::lock_guard<std::mutex> lk(p0.mu);
                p0.pool.give(want - got);
            }
            if (ok) return true;
            out_of_memory = dspark_.out_of_memory();
            return false;
        };
        bool mapped = map();
        if (mapped) m_.grow_mapped();
        if (!mapped && out_of_memory && caches_usable()) {
            // The card has less free memory than placement counted (another program, or graphs and modules past the spare
            // took it). As without the count: read the card again, send copies back for the grow and try once more. From
            // here placement depends on that reading, which the line says once for each episode of refusals.
            if (m_.grow_short())
                basalt::log::warn("basalt inkling2", "elastic spill: placement changed by a memory shortage at position %lld (%s)",
                                  (long long) at, err.c_str());
            m_.sync_room();
            backing0 = backing_bytes();   // the reading includes what the first try mapped
            grow = grow_bytes(target, positions) + graph_room;    // and the retry needs only what it left
            if (make_room()) {
                err.clear();
                mapped = map();
            }
        }
        m_.account((int64_t) backing_bytes() - (int64_t) backing0);
        log_grow(mapped);
        count_backed();
        if (!mapped) {   // no room even with every copy back: this request is refused, as when the context does not fit
            caches_usable();
            err = "the caches cannot grow to " + std::to_string(target) + " positions: " + err;
            return false;
        }
        if (positions > backed_) {
            err = "the caches do not back the requested positions";
            return false;
        }
        if (takes) {
            holding_ = true;
            graph_room_ = graph_room;
            ++m_.slots_holding();
            m_.account((int64_t) graph_room);
        }
        return true;
    }
    // The most rows a prompt read takes as decode windows (a longer one runs the prompt path).
    int window_read() const { return m_.has_spill() ? kSpillWindowRead : kChunkRead; }
    // The positions a grow maps at once: an allocation granule of a full visit's cache.
    int64_t kv_step() const { return std::max<int64_t>(1, (int64_t) (core::vmm::granularity() / cell_bytes())); }
    // The positions the caches stay backed for from start to end: one grow step (the pool counts one a slot).
    int64_t kv_floor() const { return std::min<int64_t>(kv_step(), m_.context()); }
    // The device bytes the pooled caches (the visits' and the drafter's) back now, on card `card` or on every card.
    uint64_t backing_on(int card) const {
        return (card == 0 ? dspark_.backing_bytes() : 0) + pooled_[card].backing();   // DSPARK HOOK
    }
    uint64_t backing_bytes() const { return backing_on(0) + (m_.cards() > 1 ? backing_on(1) : 0); }
    // The device bytes the caches map to back `positions` positions (ensure_positions), the allocation rounding included.
    // (the visits' caches for `positions`, the drafter's for `dpos`: its rings back the positions themselves)
    uint64_t grow_on(int card, int64_t positions, int64_t dpos) const {
        return (card == 0 ? dspark_.grow_bytes(positions, dpos) : 0) + pooled_[card].growth(positions);   // DSPARK HOOK
    }
    uint64_t grow_bytes(int64_t positions, int64_t dpos) const {
        return grow_on(0, positions, dpos) + (m_.cards() > 1 ? grow_on(1, positions, dpos) : 0);
    }
    // The caches give their pools back what lies past `keep` positions.
    bool trim_to(int64_t keep) {
        if (!m_.flags().kv_pool) return caches_usable();   // --kv-pool off: a slot keeps its whole context
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());
        const uint64_t base = backing_bytes(), d0 = dspark_.backing_bytes();
        const int64_t backed_keep = keep <= 0 ? 0 : std::max(keep, kv_floor());   // 0: the conversation left, the rings too
        for (int c = 0; c < m_.cards(); ++c)
            if (!pooled_[c].empty()) {
                const core::OnDevice on(m_.card_device(c));
                pooled_[c].trim(backed_keep, m_.kv_pool(c));
            }
        dspark_.trim(keep);
        if (const uint64_t d1 = dspark_.backing_bytes(); d1 < d0) {   // DSPARK HOOK
            const std::lock_guard<std::mutex> lk(m_.kv_pool(0).mu);
            m_.kv_pool(0).pool.give(d0 - d1);
        }
        m_.account((int64_t) backing_bytes() - (int64_t) base);
        if (backed_keep == 0 && holding_) {   // the conversation left: its window graphs with it, and their count
            cudaStreamSynchronize(stream_);
            graphs_.clear();
            m_.account(-(int64_t) graph_room_);
            graph_room_ = 0;
            holding_ = false;
            --m_.slots_holding();
        }
        count_backed();
        if ((int64_t) hist_.size() > keep) hist_.resize((size_t) keep);
        return caches_usable();
    }

    // ---- the copies' ranking: the lookups of the rows the windows keep (decode_kept), and of prompt rows read through the
    // decode path, a per-visit kernel each (heat_fold), summed over the sessions at each placement change.
    void fold_rows(int rows, cudaStream_t st = nullptr, int row0 = 0) {
        win_rows_ = 0;
        if (rows <= 0) return;
        heat_fold(win_ids_ + (size_t) row0 * g_.n_used, visit_layer_, (int) g_.visits.size(), sh_->max_rows, rows, g_.n_used,
                  g_.n_expert, heat_tally_, st ? st : stream_);
        heat_rows_ += rows;
    }
    // A window no decode_kept settled: its rows before `next`, the position the session goes on from, were kept.
    void settle_window(int64_t next) {
        if (win_rows_ > 0) fold_rows((int) std::clamp<int64_t>(next - (win_pos_ + win_off_), 0, win_rows_));
    }
    bool feed_heat() {
        if (m_.wedged()) return false;
        if (!heat_tally_) return true;
        const auto& owners = sh_->heat_sessions;
        for (Session* o : owners)
            if (!o->settle_hits()) return false;
        std::vector<std::vector<uint32_t>> samples(owners.size());
        for (size_t i = 0; i < owners.size(); ++i) {
            Session& o = *owners[i];
            samples[i].resize((size_t) expert_pairs());
            if (core::window_sync::host_sync(o.stream_) != cudaSuccess ||
                basalt::core::device_copy(samples[i].data(), o.heat_tally_, samples[i].size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                m_.wedge();   // no ranking from a partial sample
                basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
                return false;
            }
        }
        std::vector<uint32_t> delta((size_t) expert_pairs(), 0u);
        int64_t rows = 0;
        for (size_t i = 0; i < owners.size(); ++i) {
            Session& o = *owners[i];
            o.heat_last_.resize(delta.size(), 0u);
            for (size_t pair = 0; pair < delta.size(); ++pair) delta[pair] += samples[i][pair] - o.heat_last_[pair];   // wraps
            o.heat_last_ = std::move(samples[i]);
            rows += o.heat_rows_;
            o.heat_rows_ = 0;
        }
        if (rows > 0) m_.learn(delta, rows);
        return true;
    }
    // One session alone with its copies: they follow its lookups between windows too.
    bool rebalances() const { return m_.copies() && !m_.lent() && m_.promoted() > 0 && sh_.use_count() == 1; }
    int64_t next_rebalance_after(int64_t pos) const {
        int64_t at = next_rebalance_;
        if (at <= pos) at += ((pos - at) / kRebalanceRows + 1) * kRebalanceRows;
        return at;
    }
    // Swaps copies for hotter RAM experts at position `at`: a request's start (the next one kRebalanceRows later), or a decode
    // window at a scheduled position.
    void rebalance_copies(int64_t at, bool request) {
        if (m_.wedged()) return;
        next_rebalance_ = request ? at + kRebalanceRows : next_rebalance_after(at);
        if (!rebalances() || !feed_heat()) return;
        const int64_t before = m_.card_copies();
        const int n = m_.rebalance(kRebalanceSwaps);   // paid copies only; the loan stays
        if (n > 0 || m_.wedged()) m_.log_copy_change(("rebalance at " + std::to_string(at) + " (" + std::to_string(n) + " swaps)").c_str(), before, 0, true);
    }
    bool publish_loan(int64_t at) { return settle_hits() && m_.publish_loan(stream_, at); }
    // `at`: the prompt's position (-1: a sleep)
    bool recall_loan(int64_t at) {
        if (m_.wedged()) return false;
        if (m_.loaned() > 0 && !settle_hits()) return false;
        return m_.recall_loan(stream_, at < 0 ? std::string("prompt loan recall at sleep") : "prompt loan recall at " + std::to_string(at));
    }
    Served served(int l, int e) const {
        if (m_.on_card(l, e)) return Served::Card;
        if (m_.on_loan(l, e)) return Served::Loan;
        return m_.peer_held(l, e) ? Served::Peer : Served::Ram;
    }
    // Banks the lookups so far where their experts were: runs before every placement change, so a lookup counts where it
    // was served, not where its expert is later.
    bool settle_hits() {
        if (!m_.has_spill() || !ex_tally_) return true;
        tally_dirty_ = true;
        if (!refresh_tally()) {
            m_.wedge();
            basalt::log::error("basalt inkling2", "expert lookup counters could not be read; restart the engine");
            return false;
        }
        hits_.settle(tally_h_, g_.n_expert, [&](int l, int e) { return served(l, e); });
        return true;
    }
    // How the lookups fell between the card and RAM; `loan`: the card's that went to loaned copies.
    CardShare lookup_share(const std::vector<uint32_t>& t, uint64_t& loan) const {
        return hits_.read(t, g_.n_expert, [&](int l, int e) { return served(l, e); }, loan);
    }
    // A conversation starts over (a prompt at position 0, `at`), or resumes at `at` needing at most half the positions its
    // caches back (resume_trims): the caches give back the cells past what the prompt needs (never below the base), and the
    // RAM experts come back to the card while it has room. Any other resume leaves both as they are.
    bool restart_positions(int64_t positions, int64_t at) {
        const int64_t keep = kept_positions(positions, kv_step(), kv_step(), m_.context());
        if (at > 0 && !resume_trims(keep, backed_)) return true;
        if (!feed_heat()) return false;
        if (keep < backed_ && !trim_to(keep)) return false;
        if (m_.promoted() < m_.spill().spilled && !m_.lent()) {
            const int64_t before = m_.card_copies();
            const uint64_t grow = grow_bytes(keep, keep);
            m_.promote(m_.held_free(m_.elastic_keep()) + grow);
            m_.note_shortage("position " + std::to_string(at));
            m_.log_copy_change(at == 0 ? "new conversation" : ("resume at " + std::to_string(at)).c_str(), before, grow);
        }
        return !m_.wedged();
    }
    size_t kv_bytes_of(const VisitCache& c) const { return (size_t) kKvHeads * (size_t) c.cap * visit_row_bytes(c.ring); }
    size_t conv_ring_bytes() const { return (size_t) kConvRing * (2 * kKvHeads * kHeadDim + 2 * (size_t) g_.n_embd) * 4; }

    size_t running_bytes() const override {
        size_t n = 0;
        for (const VisitCache& c : vc_) n += (c.ring ? 2 * kv_bytes_of(c) : 0) + conv_ring_bytes();
        return n + dspark_.running_bytes();   // DSPARK HOOK
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& st) override {
        if (save && stale_) return stale();
        if (save && (int64_t) hist_.size() - pos > kWindowRows)
            return {model::Status::Error, "inkling2: the rings have moved on more than " + std::to_string(kWindowRows) + " positions past the checkpoint"};
        if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "inkling2: a checkpoint past the session's position"};
        st.head.clear();
        st.regions.clear();
        st.peer_regions.clear();
        const size_t kv_ring = (size_t) kConvRing * kKvHeads * kHeadDim * 4, e_ring = (size_t) kConvRing * g_.n_embd * 4;
        for (size_t i = 0; i < vc_.size(); ++i) {   // the second card's visits go with its stream
            const VisitCache& c = vc_[i];
            std::vector<core::DeviceRegion>& to = slot_card_[i] ? st.peer_regions : st.regions;
            if (c.ring) {   // the cells the positions up to pos + kWindowRows sit in: the ring's first ones until it wraps
                const size_t cells = (size_t) std::min<int64_t>(c.cap, pos + kWindowRows);
                const size_t rb = visit_row_bytes(true);
                to.push_back({c.k, (size_t) kKvHeads * cells * rb});
                to.push_back({c.v, (size_t) kKvHeads * cells * rb});
            }
            to.push_back({c.k_ring, kv_ring});
            to.push_back({c.v_ring, kv_ring});
            to.push_back({c.a_ring, e_ring});
            to.push_back({c.m_ring, e_ring});
        }
        dspark_.running_state(pos, save, st);   // DSPARK HOOK
        st.stream = stream_;
        if (lane_[1].stream) {
            st.peer_stream = lane_[1].stream;
            st.peer_device = lane_[1].device;
        }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t* head) override {
        if (!dspark_.running_restored(pos, head))
            return {model::Status::Error, "inkling2: restoring the drafter's state failed"};
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        stale_ = false;   // the rings are the checkpoint's again
        return {};
    }

    int cell_format() const { return m_.cache_nvfp4() ? 5 : m_.cache_int8() ? 4 : m_.cache_fp8() ? 1 : 3; }   // 3: fp16, 1: E4M3, 4: scaled INT8, 5: NVFP4

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        for (const VisitCache& c : vc_)
            if (!c.ring) n += 2 * (size_t) positions * cell_bytes();
        return n + dspark_.cells_bytes(positions);   // DSPARK HOOK
    }

    // A full-attention visit's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (stale_) return stale();
        if (m_.wedged()) return wedged();
        if (positions < 0 || positions > backed_) return {model::Status::Error, "inkling2: positions past the backed caches"};
        const core::OnDevice on_main(m_.device());
        cudaStreamSynchronize(stream_);
        if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
        kv.clear();
        const size_t run = (size_t) positions * cell_bytes();
        for (const VisitCache& c : vc_) {
            if (c.ring) continue;
            const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
            core::ConversationKv k;
            k.format = cell_format();
            k.page_size = 1;
            k.cells = positions;
            k.heads = kKvHeads;
            k.head_dim = kHeadDim;
            k.k.resize_for_overwrite(run);
            k.v.resize_for_overwrite(run);
            const auto down = [](const void* dev, core::ConversationBuffer& to) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy(p, (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            };
            if (!down(c.k, k.k) || !down(c.v, k.v)) return {model::Status::Error, "inkling2: reading a cache back failed"};
            kv.push_back(std::move(k));
        }
        if (!dspark_.save_cells(kv, positions, stream_)) return {model::Status::Error, "inkling2: reading the drafter's cache back failed"};   // DSPARK HOOK
        return {};
    }

    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (m_.wedged()) return wedged();
        if (positions < 0 || positions > m_.context()) return {model::Status::Error, "inkling2: positions past the context"};
        if (std::string e; !ensure_positions(positions, e)) return grow_failed(e);
        const core::OnDevice on_main(m_.device());
        cudaStreamSynchronize(stream_);
        if (lane_[1].stream) cudaStreamSynchronize(lane_[1].stream);   // the second card's caches stand on its stream
        const size_t run = (size_t) positions * cell_bytes();
        size_t i = 0;
        for (const VisitCache& c : vc_) {
            if (c.ring) continue;
            const core::OnDevice here(m_.card_device(slot_card_[(size_t) (&c - vc_.data())]));   // the visit's caches stand on its own card
            if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != kKvHeads ||
                kv[i].k.size() < run || kv[i].v.size() < run)
                return {model::Status::Error, "inkling2: a parked conversation has other caches"};
            const auto up = [&](void* dev, const core::ConversationBuffer& from) {
                return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy((uint8_t*) dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            };
            if (!up(c.k, kv[i].k) || !up(c.v, kv[i].v)) return {model::Status::Error, "inkling2: writing a cache back failed"};
            ++i;
        }
        if (dspark_.on() && !dspark_.restore_cells(kv, i, positions, stream_))   // DSPARK HOOK
            return {model::Status::Error, "inkling2: a parked conversation has no drafter cells"};
        if (i != kv.size()) return {model::Status::Error, "inkling2: a parked conversation has other caches"};
        return {};
    }

    int64_t kv_bytes() const override {
        int64_t n = (int64_t) backing_bytes();   // with the pool the rings are in it
        if (!pooled_rings())
            for (const VisitCache& c : vc_)
                if (c.ring) n += 2 * (int64_t) kv_bytes_of(c);
        return n;
    }

    // ---- the KV pool (model/adapter.hpp)
    model::Result kv_back(int64_t positions) override {
        if (m_.wedged()) return wedged();
        if (positions > m_.context()) return {model::Status::Refused, "inkling2: positions past the context"};
        if (std::string e; !ensure_positions(positions, e)) return grow_failed(e);
        return {};
    }
    void kv_trim(int64_t positions) override {
        if (positions < backed_) trim_to(kept_positions(positions, kv_step(), 0, m_.context()));
    }
    std::string kv_pool_line() const override {
        char line[200];
        const core::KvPool& p = m_.kv_pool(0).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) p.free() / 1048576.0, (double) p.budget() / 1048576.0, (long long) backed_,
                      (double) backing_bytes() / 1048576.0);
        return line;
    }

    // The RAM experts want the card back (InklingModel::copy_room_wanted), this slot's caches grown to `positions` first.
    uint64_t kv_room_wanted(int64_t positions) override {
        if (!m_.flags().kv_pool) return 0;   // the caches are held whole: an idle one frees nothing
        const int64_t target = std::min<int64_t>(m_.context(), (positions + kv_step() - 1) / kv_step() * kv_step());
        return m_.copy_room_wanted(m_.held_free(m_.elastic_keep()) + (target > backed_ ? grow_bytes(target, positions) : 0));
    }
    // Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the copies come back while
    // the card has room.
    void kv_room_take() override {
        const std::lock_guard<std::recursive_mutex> place(m_.placement_mu());   // between windows
        const uint64_t keep = m_.held_free(m_.elastic_keep());
        if (m_.wedged() || m_.room() <= keep || m_.copy_room_wanted(keep) == 0 || !feed_heat()) return;
        const int64_t before = m_.card_copies();
        m_.promote(keep);
        m_.note_shortage("caches gave room back");
        m_.log_copy_change("caches gave room back", before);
    }

    // ---- the console's experts: a lookup is a hit when its expert is on a GPU (the main card or the peer). With every expert
    // resident that is each window's rows times the experts a row takes at each of its visits; with a spill the card's running
    // counts say which experts the lookups went to, and those whose experts are in RAM are no hits
    ExpertCounts expert_counts() const override {
        if (!m_.has_spill() || !ex_tally_) return {lookups_, lookups_, 0, 0};
        if (!refresh_tally()) return {lookups_, lookups_, 0, 0};
        uint64_t loan = 0;
        const CardShare sh = lookup_share(tally_h_, loan);
        return {(int64_t) (sh.card + sh.peer), (int64_t) sh.all, 0, 0};
    }
    std::vector<CardExperts> experts_by_card() const override {
        std::vector<CardExperts> out;   // each card its layers' (the layer split spills none)
        for (int c = 0; c < m_.cards(); ++c) {
            CardExperts ce{m_.card_device(c), 0, 0};
            for (int l = 0; l < g_.n_layers; ++l)
                if (m_.card_of(l) == c) {
                    ce.slots += g_.n_expert - m_.layer(l).n_spill;
                    ce.bytes += (uint64_t) (g_.n_expert - m_.layer(l).n_spill) * m_.layer(l).expert_stride;
                }
            out.push_back(ce);
        }
        return out;
    }
    double off_card_expert_share() const override {
        if (!m_.has_spill() || expert_pairs() <= 0) return 0.0;
        int64_t off = m_.spill().spilled - m_.card_copies();
        for (int l = 0; l < g_.n_layers; ++l) off -= m_.peer_n(l);
        return std::clamp((double) off / (double) expert_pairs(), 0.0, 1.0);
    }
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        if (!refresh_tally()) return false;
        map_.take(tally_h_, total, homes, routed);
        return true;
    }
    std::string info_words() const override {
        const std::string n = std::to_string(expert_pairs() - m_.spill().spilled);
        uint64_t ram = 0;
        for (int l = 0; l < g_.n_layers; ++l) ram += (uint64_t) m_.layer(l).n_spill * m_.layer(l).expert_stride;
        return "expert_slots=" + n + " expert_slots_primary=" + n + " ram_experts_mib=" + std::to_string(ram >> 20) + (m_.cache_nvfp4() ? " kv=nvfp4 " : m_.cache_int8() ? " kv=int8 " : m_.cache_fp8() ? " kv=fp8 " : " kv=fp16 ") +
               program::spill_words({0, expert_pairs(), 0});
    }

private:
    int64_t expert_pairs() const { return (int64_t) g_.n_layers * g_.n_expert; }
    // The rings are a fixed region of the KV pool (with --kv-pool), not the session's own allocation.
    bool pooled_rings() const { return m_.flags().kv_pool; }

    // On the current device.
    void* alloc(size_t bytes, bool& ok) {
        if (!ok) return nullptr;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { ok = false; return nullptr; }
        const size_t aligned = (std::max<size_t>(bytes, 16) + 255) & ~(size_t) 255;
        for (int c = 0; c < 2; ++c) {
            if (arena_rem_[c] >= aligned && arena_dev_[c] == dev) {
                void* p = arena_ptr_[c];
                arena_ptr_[c] += aligned;
                arena_rem_[c] -= aligned;
                return p;
            }
        }
        void* p = nullptr;
        if (cudaMalloc(&p, std::max<size_t>(bytes, 16)) != cudaSuccess) {
            ok = false;
            return nullptr;
        }
        bufs_.emplace_back(dev, p);
        return p;
    }

    // Every card's running counts of the experts' lookups, summed into tally_h_ on each lane's own stream.
    bool refresh_tally() const {
        const size_t n = (size_t) expert_pairs();
        if (!tally_dirty_ && tally_h_.size() == n) return true;
        tally_h_.assign(n, 0u);
        tally_tmp_.resize(n);
        for (const Lane& k : lane_) {
            if (!k.ex_tally) continue;
            const core::OnDevice on_lane(k.device);
            if (cudaMemcpyAsync(tally_tmp_.data(), k.ex_tally, n * sizeof(uint32_t), cudaMemcpyDeviceToHost, k.stream) != cudaSuccess ||
                core::window_sync::host_sync(k.stream) != cudaSuccess) {
                tally_dirty_ = true;
                return false;
            }
            for (size_t i = 0; i < n; ++i) tally_h_[i] += tally_tmp_[i];
        }
        tally_dirty_ = false;
        return true;
    }

    // Layer `l` (visit `v`) over `rows` rows: `hid` its input, `blocks` the finished blocks before it, `msgs` (or null)
    // the previous pass's messages [kStreams][rows][E]; `full_keys` bounds a full-attention visit's keys. Writes its
    // output to `out` (not `hid`), and to `tap` too when set.
    void run_layer(const Visit& v, const float* hid, const float* const* blocks, int n_blocks, const float* msgs, int rows,
                   int64_t full_keys, float* out, float* tap) {
        const int l = v.layer;
        const int card = m_.card_of(l);   // the layer split: the layer's card, its scratch and streams
        Lane& k = lane_[card];
        const Scratch& x = *k.x;
        const LayerWeights& w = m_.layer(l);
        const bool full = !g_.swa[(size_t) l];
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        VisitCache& c = vc_[(size_t) v.slot];
        const float* norms[3] = {full ? w.q_norm : w.attn_norm, full ? w.k_norm : w.attn_norm, full ? w.v_norm : w.attn_norm};
        const int n_in = full ? 3 : 1;   // the attention's distinct inputs before the controllers
        // the attention's inputs: the mixes (layer 0's input as it is), normed into q8_1; in the loop's later passes each
        // first takes its message through its controller
        MixNorm mn;
        for (int i = 0; i < n_blocks; ++i) mn.st.s[mn.st.n++] = blocks[i];
        mn.st.s[mn.st.n++] = hid;
        mn.queries = w.attn_query;
        mn.eps = g_.rms_eps;
        mn.kv_pos = view_ ? nullptr : x.pos_d_;   // the attention's older cells into L2 while this mix and the projections run
        mn.kv_k = view_ ? nullptr : c.k;          // (one conversation's window only)
        mn.kv_v = c.v;
        mn.kv_cap = c.cap;
        mn.kv_window = c.ring ? g_.window : 0;
        mn.kv_cell = (int) ((size_t) kKvHeads * visit_row_bytes(c.ring));
        mn.ring_k = c.k_ring;
        mn.ring_v = c.v_ring;
        mn.ring_a = c.a_ring;
        if (!msgs) {
            for (int j = 0; j < n_in; ++j) {
                mn.norm[j] = norms[j];
                mn.q8[j] = x.xq_[j];
            }
            mix_norm(mn, n_in, rows, k.stream);
        } else {
            mn.mix_out = x.mix_;
            mn.out_stride = (int64_t) RE;
            mix_norm(mn, n_in, rows, k.stream);
            CtrlArgs ca;
            for (int s = 0; s < 3; ++s) {
                ca.dest[s] = x.mix_ + (full ? s : 0) * RE;
                ca.msg[s] = msgs + s * RE;
                ca.down[s] = w.ctrl_down[s];
                ca.up[s] = w.ctrl_gf[s];
                ca.norm[s] = norms[s];
                ca.q8[s] = x.xq_[s];
            }
            ca.scratch = x.ctrl_scr_;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            controllers(ca, 3, rows, k.stream);
        }
        // the projections: one product over every row of the fused matrix when the three inputs are one
        AttnPrep ap;
        // A BF16 trunk: the rows are multiplied as they are, against the same q8_1 activations the Q8_0 paths multiply
        // (dequantized, so the only difference left is the weight's precision).
        const bool bf16_trunk = w.proj_bf16 != nullptr;
        const auto bf16_part = [&](int s, const uint16_t* wb, float* y, int n_out) {
            bk::dequant_q8_1_rows(x.xq_[s], x.deq_[s], (int64_t) rows * E, k.stream);
            if (rows <= 8) bk::bf16_gemv_fp32_mmvf_multi(x.deq_[s], E, wb, y, n_out, E, n_out, rows, k.stream);
            else bk::bf16_rows_dot(x.deq_[s], wb, y, rows, n_out, E, k.stream);
        };
        if (!full && !msgs) {
            if (bf16_trunk) bf16_part(0, w.proj_bf16, x.y_, kProj);
            else bk::native_q8_planes_mmvq(w.proj, x.xq_[0], x.y_, E, kProj, rows, k.stream);
            ap.yq = x.y_;
            ap.yk = x.y_ + kProjQ;
            ap.yv = x.y_ + kProjQ + kProjKV;
            ap.ldq = ap.ldk = ap.ldv = kProj;
        } else {
            float* yk = x.y_ + (size_t) rows * kProjQ;
            float* yv = yk + (size_t) rows * kProjKV;
            if (bf16_trunk) {
                bf16_part(0, w.proj_bf16, x.y_, kProjQ);
                bf16_part(1, w.proj_bf16 + (size_t) kRowK * E, yk, kProjKV);
                bf16_part(2, w.proj_bf16 + (size_t) kRowV * E, yv, kProjKV);
            } else {
                // the three products in one launch, each row range with its own input (the same bits as three calls)
                bk::Q80Segments sg;
                sg.n = 3;
                sg.row0[0] = 0, sg.row0[1] = kRowK, sg.row0[2] = kRowV;
                sg.n_out[0] = kProjQ, sg.n_out[1] = sg.n_out[2] = kProjKV;
                sg.x[0] = x.xq_[0], sg.x[1] = x.xq_[1], sg.x[2] = x.xq_[2];
                sg.y[0] = x.y_, sg.y[1] = yk, sg.y[2] = yv;
                bk::native_q8_planes_mmvq_segments(w.proj, kProj, sg, E, rows, k.stream);
            }
            ap.yq = x.y_;
            ap.yk = yk;
            ap.yv = yv;
            ap.ldq = kProjQ;
            ap.ldk = ap.ldv = kProjKV;
        }
        // a window of up to kGuessRows rows: the experts guessed for this visit beside the visit before's router (each row's
        // kGuessExperts / rows best) into L2 on the other side stream, while the attention and the glue before the experts
        // run (it starts once the projections are done)
        const int vi = (int) (&v - g_.visits.data());
        const bool guess = rows <= kGuessRows;
        const bool has_prev_guess = guess && k.guess_pf && vi > 0 && m_.card_of(g_.visits[(size_t) vi - 1].layer) == card;
        // On deep full-attention visits (>= 16K keys = 32..535 MB KV), prefetching before attention_window both contends
        // with attn_mma_kernel on SMs/DRAM and gets evicted from L2 by the KV sweep; deferring past attention_window lands
        // the guessed experts into L2 during o_proj + post_attn + router right before MoE reads them.
        const bool defer_guess = full && full_keys >= 16384;
        const auto launch_guess_prefetch = [&]() {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(k.pf_ev, k.stream);
            cudaStreamWaitEvent(k.pf_st, k.pf_ev, 0);
            cudaStreamWaitEvent(k.pf_st, k.gs_ev, 0);
            expert_prefetch(x.gs_ids_ + (size_t) vi * kGuessExperts, kGuessExperts / rows * rows, w.blob_table,
                            (uint64_t) Lx.down_off & ~(uint64_t) 15, x.pf_sink_, k.pf_st);
            k.pf_on = true;
        };
        if (has_prev_guess && !defer_guess) launch_guess_prefetch();
        // convolutions, clips, caches (the attention prepares them)
        ap.pos = x.pos_d_;
        ap.full = full;
        ap.k_conv = w.k_conv;
        ap.v_conv = w.v_conv;
        ap.q_scale = w.q_clip;
        ap.r_scale = w.r_clip;
        ap.qk_clip = g_.qk_clip;
        ap.rel_clip = g_.rel_clip;
        ap.eps = g_.rms_eps;
        ap.log_floor = g_.log_floor;
        ap.log_alpha = g_.log_alpha;
        ap.k_ring = c.k_ring;
        ap.v_ring = c.v_ring;
        ap.k_cache = c.k;
        ap.v_cache = c.v;
        ap.cap = c.cap;
        const bool use_fp8 = m_.cache_fp8() || (m_.cache_nvfp4() && c.ring);
        const bool use_nvfp4 = m_.cache_nvfp4() && !c.ring;
        ap.fp8 = use_fp8;
        ap.int8 = m_.cache_int8();
        ap.nvfp4 = use_nvfp4;
        ap.q = x.q_;
        ap.r = x.r_;
        ap.sink = x.sink_;
        // the attention, gated by its row's gate projection and rounded for the output projection
        AttnArgs aa;
        aa.q = x.q_;
        aa.r = x.r_;
        aa.sink = x.sink_;
        aa.rel_table = w.rel_table;
        aa.pos = x.pos_d_;
        aa.k_cache = c.k;
        aa.v_cache = c.v;
        aa.cap = c.cap;
        aa.fp8 = use_fp8;
        aa.int8 = m_.cache_int8();
        aa.nvfp4 = use_nvfp4;
        aa.window = c.ring ? g_.window : 0;
        aa.scale = 1.0f / std::sqrt((float) kHeadDim);
        aa.gate = ap.yq + kOffGate;
        aa.gate_ld = ap.ldq;
        aa.q8 = x.xo_;
        const Segments seg = segments(v.slot, card);   // a batch window's: each conversation's caches of this visit
        ap.seg = aa.seg = seg;
        // The previous graph bucket bounds the first consecutive row from below.
        if (seg.at.n == 0 && seg.at_d == nullptr && full_keys > 1024) {
            int64_t previous = full_keys / 2;
            if (rows == 1 && m_.cache_int8() && full_keys == 2 * kMmaDeepMinKeys)
                previous = kMmaDeepMinKeys - 1;
            aa.min_full_keys = previous + 2 - rows;
        }
        attention_window(ap, aa, rows, c.ring ? (int64_t) g_.window : full_keys, x.att_scr_, k.stream);
        if (has_prev_guess && defer_guess) launch_guess_prefetch();
        bk::native_q8_planes_mmvq(w.out, x.xo_, x.o_, kOutRows, E, rows, k.stream);
        // a wider window: the experts this visit took in the window before into L2 on the side stream, while the glue
        // before the experts runs (it starts once the output projection is done)
        if (!guess && rows <= kDecodeRows) {
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
            cudaEventRecord(k.ra_ev, k.stream);
            cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
            expert_read_ahead(k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi, (uint64_t) Lx.down_off & ~(uint64_t) 15, k.ra_st);
            k.ra_on = true;
        }
        // the attention's convolution and the residual (a block's first layer starts a new sum), then the MLP's input
        PostAttn pa;
        pa.o = x.o_;
        pa.pos = x.pos_d_;
        pa.taps = w.attn_post_conv;
        pa.ring = c.a_ring;
        pa.seg = seg;
        pa.hid = hid;
        pa.boundary = g_.boundary(l);
        pa.resid = x.resid_;
        for (int i = 0; i < n_blocks; ++i) pa.blocks[pa.n_blocks++] = blocks[i];
        pa.query = w.ffn_query;
        pa.norm = w.ffn_norm;
        pa.eps = g_.rms_eps;
        pa.xh = x.xh_;
        pa.xh_bf16 = expert_input_bf16(w.gu_type);
        float* nrm = guess ? x.nrm1_ + (size_t) vi * kGuessRows * E : x.nrm_;   // a visit's own rows: the next visit's guess reads them later
        pa.norm_out = nrm;
        if (msgs) pa.mix_out = x.mix_;
        post_attn(pa, rows, k.stream);
        if (msgs) {
            CtrlArgs ca;
            ca.dest[0] = x.mix_;
            ca.msg[0] = msgs + 3 * RE;
            ca.down[0] = w.ctrl_down[3];
            ca.up[0] = w.ctrl_gf[3];
            ca.norm[0] = w.ffn_norm;
            ca.xh = x.xh_;
            ca.xh_bf16 = expert_input_bf16(w.gu_type);
            ca.norm_out = nrm;
            ca.scratch = x.ctrl_scr_;
            ca.rank = g_.gate_rank;
            ca.eps = g_.rms_eps;
            controllers(ca, 1, rows, k.stream);
        }
        // the experts
        const bool on_cpu = cpu_ >> l & 1;   // the RAM experts' pairs on the CPU, beside the card's
        if (on_cpu) {   // open until finish is queued: a throw between leaves the fork or ring outside the call's sync
            fork_open_ = true;
            sh_->cpu->rows(l, rows, nrm, k.stream);   // quantized on the host while the router chooses
        }
        bk::RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = E;
        ra.k = g_.n_used;
        ra.weight_scale = g_.expert_scale;
        ra.gate = bk::RouterGate::Sigmoid;
        const bool guess_next = guess && k.guess_pf && vi + 1 < (int) g_.visits.size() && m_.card_of(g_.visits[(size_t) vi + 1].layer) == card;
        if (guess_next) cudaEventRecord(k.ra_ev, k.stream);   // the MLP input is in
        // the routed ids: a visit's own slot when the session ranks its copies by kept rows (decode_kept), else the scratch
        int32_t* const ids = k.win_ids ? k.win_ids + (size_t) vi * sh_->max_rows * g_.n_used : x.ids_;
        if (g_.n_expert == 128 && rows <= kDecodeRows) {
            bk::router_logits(nrm, w.router, rows, ra, x.rlog_, k.stream);
        } else {
            bk::router(nrm, w.router, w.router_bias, rows, ra, x.rlog_, ids, x.rw_, k.stream);
        }
        if (guess_next) {   // the next visit's experts: its router on this visit's MLP input, beside this visit's router
            const LayerWeights& nw = m_.layer(g_.visits[(size_t) vi + 1].layer);
            bk::RouterArgs ga = ra;
            ga.k = kGuessExperts / rows;
            cudaStreamWaitEvent(k.ra_st, k.ra_ev, 0);
            bk::router(nrm, nw.router, nw.router_bias, rows, ga, x.gs_log_, x.gs_ids_ + (size_t) (vi + 1) * kGuessExperts, x.gs_w_, k.ra_st);
            cudaEventRecord(k.gs_ev, k.ra_st);
            k.ra_on = true;
        }
        if (g_.n_expert == 128 && rows <= kDecodeRows) {
            router_select_plan(x.rlog_, w.router_bias, rows, g_.n_used, g_.n_expert, g_.expert_scale, ids, x.rw_,
                               w.blob_table, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, k.stream,
                               k.ex_tally + (size_t) l * g_.n_expert, k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi);
        } else {
            basalt::kernels::moe_plan(ids, rows, g_.n_used, g_.n_expert, w.blob_table, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_, k.stream,
                     k.ex_tally + (size_t) l * g_.n_expert, k.rec_blobs + (size_t) vi * kAheadExperts, k.rec_n + vi);
        }
        if (on_cpu) sh_->cpu->start(l, rows, ids, k.stream);
        ExpertCall ec;
        ec.L = bk::native_expert_layout(w.gu_type, w.d_type, E, g_.n_ff_exp);
        ec.L.gate_softcap = g_.gate_softcap;
        ec.L.up_softcap = g_.up_softcap;
        ec.ptr = x.ex_ptr_;
        ec.start = x.ex_start_;
        ec.n_groups = x.ex_ng_;
        ec.dst = x.ex_dst_;
        ec.tok = x.ex_tok_;
        ec.pairs = rows * g_.n_used;
        ec.n_expert = g_.n_expert;
        ec.x = x.xh_;
        ec.h = x.ex_h_;
        ec.tickets = x.ex_tk_;
        MoeFinish mf;
        mf.rows = x.ex_rows_;
        mf.w = x.rw_;
        mf.k = g_.n_used;
        mf.pos = x.pos_d_;
        mf.taps = w.ffn_post_conv;
        mf.ring = c.m_ring;
        mf.seg = seg;
        mf.resid = x.resid_;
        mf.out = out;
        mf.tap = tap;
        // the next visit's input projection into L2 on its own side stream, from when the card's experts are done
        // through the merge's wait on the CPU pool; it only reads, and joins with the other side streams
        const auto fill_next = [&] {
            if (k.fl_blocks <= 0 || vi + 1 >= (int) g_.visits.size() || m_.card_of(g_.visits[(size_t) vi + 1].layer) != card)
                return;
            k.fl_on = k.fl_pending = true;   // before anything that can fail, so the join and the drain cover it
            if (cudaEventRecord(k.fl_ev, k.stream) != cudaSuccess || cudaStreamWaitEvent(k.fl_st, k.fl_ev, 0) != cudaSuccess)
                throw std::runtime_error("inkling2: the projection fill's fork failed");
            l2_fill(m_.layer(g_.visits[(size_t) vi + 1].layer).proj, proj_bytes(), k.fl_blocks, x.fl_sink_, k.fl_st);
        };
        const bool fast_experts = (w.gu_type == 40 || w.gu_type == 46) && w.d_type == w.gu_type;
        if (fast_experts) {
            experts_gate_up(ec, k.stream);
            if (on_cpu) {   // the card's rows, the RAM experts' rows beside them, then the finish
                experts_down_rows(ec, mf, rows, k.stream);
                fill_next();
                sh_->cpu->finish(l, rows, ids, x.ex_rows_, k.ex_tally + (size_t) l * g_.n_expert, k.stream);
                fork_open_ = false;
                experts_finish(ec, mf, rows, k.stream);
            } else {
                experts_down(ec, mf, rows, k.stream);
            }
        } else {   // Q8_0 / other native expert formats (e.g. DQ8 packs' layers 20-23)
            bk::native_quantize_q8_1(nrm, x.xq_[0], (int) E, rows, k.stream);
            bk::native_expert_grouped(ec.L, x.ex_ptr_, x.ex_start_, x.ex_ng_, x.ex_dst_, x.ex_tok_,
                                      std::min(ec.pairs, g_.n_expert), ec.pairs, x.xq_[0], x.ex_h_, x.ex_rows_, k.stream);
            if (on_cpu) {
                fill_next();
                sh_->cpu->finish(l, rows, ids, x.ex_rows_, k.ex_tally + (size_t) l * g_.n_expert, k.stream);
                fork_open_ = false;
            }
            experts_finish(ec, mf, rows, k.stream);
        }
    }

    float* buf(Buf b) const { return role_[(int) b]; }

    // The kernels' segment table of visit cache `slot` in the batch window in flight (none outside one).
    Segments segments(int slot, int card) const {
        Segments s;
        if (!view_) return s;
        s.at_d = lane_[card].x->at_d_;
        s.n_segs = view_->n;
        s.max_seg_rows = 1;
        for (int i = 0; i < view_->n; ++i) {
            s.max_seg_rows = std::max(s.max_seg_rows, view_->w.segs[(size_t) i].rows);
            const VisitCache& c = static_cast<const Session*>(view_->ss[i])->vc_[(size_t) slot];
            s.c[i] = {c.k, c.v, c.k_ring, c.v_ring, c.a_ring, c.m_ring};
        }
        return s;
    }

    // The forward of `rows` rows at positions pos0.. (tokens, or host embedding rows when `emb` is set, which must stay
    // as they are until the window's sync); then the head over the last `head` rows (0: none).
    // `graphed` false: the window runs direct, with no graph captured for its shape (a prompt's read, whose shapes the decode
    // never takes, would fill the card's spare with graphs).
    bool forward(const int32_t* tokens, const float* emb, int rows, int64_t pos0, int head, std::string& err, bool graphed = true) {
        if (sh_->cpu && sh_->cpu->stopped()) {
            err = "the CPU experts were stopped";
            return false;
        }
        cpu_ = cpu_layers();
        if (cpu_) sh_->cpu->wake();
        tally_dirty_ = true;
        if (!layers(rows, head, stage(tokens, emb, rows, pos0, nullptr), err, graphed) || !check(err)) return false;
        dspark_.note(pos0, rows);   // DSPARK HOOK: the host's record of the rows the drafter took
        return true;
    }

    // Separate the scalar and MMA singleton buckets at the INT8 cutoff.
    int64_t full_keys_of(int64_t last, int rows) const {
        int64_t full_keys = 1024;
        while (full_keys < last + 1) full_keys <<= 1;
        if (rows == 1 && m_.cache_int8() && full_keys == kMmaDeepMinKeys)
            return last + 1 < kMmaDeepMinKeys ? kMmaDeepMinKeys - 1 : 2 * kMmaDeepMinKeys;
        return full_keys;
    }

    // A call's inputs to the card: its tokens and positions (pos0.., or every row's own in `positions`), its first rows;
    // returns the full visits' launch bound.
    int64_t stage(const int32_t* tokens, const float* emb, int rows, int64_t pos0, const int32_t* positions,
                  const bk::WindowSegs* wsegs = nullptr) {
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const int mr = sh_->max_rows;
        const int stride = 2 * mr + kSegWords;
        // the tokens, positions, and segment table through a ring of pinned slots
        const int slot = (int) (stage_n_++ % kStage);
        core::window_sync::host_sync(stage_ev_[slot]);
        int32_t* io = io_h_ + (size_t) slot * stride;
        int64_t last = 0;
        for (int i = 0; i < rows; ++i) {
            io[i] = tokens ? tokens[i] : 0;
            io[mr + i] = positions ? positions[i] : (int32_t) (pos0 + i);
            last = std::max<int64_t>(last, io[mr + i]);
        }
        bk::WindowSegs empty_segs{};
        std::memcpy(io + 2 * mr, wsegs ? wsegs : &empty_segs, sizeof(bk::WindowSegs));
        cudaMemcpyAsync(io_d_, io, (size_t) stride * 4, cudaMemcpyHostToDevice, stream_);
        if (Lane& k = lane_[1]; k.stream) {   // the positions to the second card too, after its last window, before this one
            cudaEventRecord(io_ev0_, stream_);
            cudaSetDevice(k.device);
            cudaStreamWaitEvent(k.stream, io_ev0_, 0);
            cudaMemcpyAsync(k.x->io_d_, io, (size_t) stride * 4, cudaMemcpyHostToDevice, k.stream);
            cudaEventRecord(io_ev1_, k.stream);
            cudaSetDevice(m_.device());
            cudaStreamWaitEvent(stream_, io_ev1_, 0);
        }
        cudaEventRecord(stage_ev_[slot], stream_);
        float* x0 = buf(Buf::X0);
        if (emb) {
            cudaMemcpyAsync(x0, emb, RE * 4, cudaMemcpyHostToDevice, stream_);
        } else {
            bk::iq_embed_rows(kTypeBF16, m_.embedding(), (size_t) E * 2, tok_d_, rows, E, emb_, stream_);
            bk::rms_norm_rows(emb_, m_.embed_norm(), rows, E, g_.rms_eps, x0, stream_);
        }
        return full_keys_of(last, rows);
    }

    // The layers with experts on the CPU (bit l: layer l) for the next window: part of its shape.
    uint64_t cpu_layers() const { return sh_->cpu ? m_.cpu_layers() : 0; }

    // The layers and the head of a window of `rows` rows: replayed from its shape's graph, captured on the shape's second
    // window (its first runs direct, outside a capture).
    bool layers(int rows, int head, int64_t full_keys, std::string& err, bool graphed = true) {
        if (!drop_stale_read_ahead(err)) return false;
        if (!graphed) {
            window_cold_ = true;
            body(rows, head, full_keys);
            return true;
        }
        const Shape key{cpu_, ((uint64_t) full_keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows};
        if (const core::CapturedGraph* g = graphs_.find(key)) {
            window_cold_ = false;
            return g->launch(stream_, err);
        }
        window_cold_ = true;
        if (direct_.insert(key).second || graphless_.count(key)) {
            body(rows, head, full_keys);
            return true;
        }
        // a captured window is timed less its capture, so a shape whose graph was evicted gives the draft policy the
        // same reading as a replayed one
        const auto start = std::chrono::steady_clock::now();
        graphs_.make_room();
        for (bool retried = false;; retried = true) {
            core::CapturedGraph g;
            if (!g.begin(stream_, err)) return false;
            try {
                body(rows, head, full_keys);
            } catch (...) {   // the stream leaves the capture before the call's cleanup syncs it
                cudaGraph_t dropped = nullptr;
                cudaStreamEndCapture(stream_, &dropped);
                if (dropped) cudaGraphDestroy(dropped);
                cudaGetLastError();
                throw;
            }
            if (g.end(stream_, err)) {
                capture_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                window_cold_ = false;
                return graphs_.insert(key, std::move(g)).launch(stream_, err);
            }
            // the graph's own device memory can be what the card is short of when the experts' copies fill it to its spare:
            // once, the least recently run graph goes and the capture is tried again; then the window runs direct and its
            // shape keeps running without a graph. No copy moves: which shape meets the shortage first depends on the
            // windows' widths, and the placement must not. Any other failure fails the window.
            if (g.status() != cudaErrorMemoryAllocation) return false;
            (void) cudaGetLastError();
            err.clear();
            if (!retried && graphs_.evict_oldest()) continue;
            if (graphless_.empty())
                basalt::log::warn("basalt inkling2", "a window's graph found no device memory: windows of its shape run without one");
            graphless_.insert(key);
            body(rows, head, full_keys);
            return true;
        }
    }

    // Launches only: the visits, then the head. Each kernel may start while the one before it finishes (it waits for it
    // before reading what it wrote), so a product streams its first weights during the glue before it.
    void body(int rows, int head, int64_t full_keys) {
        for (Lane& k : lane_) k.ra_on = k.pf_on = k.fl_on = false;
        visits_and_head(rows, head, full_keys);
        join_sides(lane_[0]);
    }

    // The bytes of a layer's input projection planes (codes, then scales).
    size_t proj_bytes() const { return (size_t) kProj * (size_t) (g_.n_embd / 32 * 34); }

    // Waits for each card's fill whose join was not queued (a window that failed between them), since it writes the
    // model's shared sink. One that cannot be waited for (fill_drain.hpp) wedges the model: later requests are refused and
    // the engine ends without the CUDA teardown. False: a fill's completion is unconfirmed.
    bool drain_fills() noexcept {
        bool out = true;
        for (Lane& k : lane_) {
            if (!k.fl_pending) continue;
            cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
            const bool query_ok = cudaStreamIsCapturing(k.stream, &cs) == cudaSuccess;
            if (fill_drain(true, query_ok, cs != cudaStreamCaptureStatusNone) == FillDrain::Wait &&
                core::window_sync::host_sync(k.fl_st) == cudaSuccess) {
                k.fl_pending = false;
                continue;
            }
            out = false;
        }
        if (!out) {
            m_.wedge();
            basalt::log::error("basalt inkling2", "a projection fill's completion could not be confirmed; restart the engine");
        }
        return out;
    }

    // The projection fill's grid on `device`: two blocks a multiprocessor, or 0 when its L2 is smaller than a projection and
    // the most a visit's guess or read-ahead requests together (that many experts' gate and up parts, any layer). A size
    // screen only: nothing keeps the filled lines in L2.
    int fill_blocks(int device) const {
        int sms = 0, l2 = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device) != cudaSuccess)
            return 0;
        size_t guess = 0;
        for (int l = 0; l < g_.n_layers; ++l) {
            const LayerWeights& w = m_.layer(l);
            const bk::NativeExpertLayout Lx = bk::native_expert_layout(w.gu_type, w.d_type, g_.n_embd, g_.n_ff_exp);
            guess = std::max(guess, (size_t) std::max(Scratch::kGuessExperts, kAheadExperts) * (size_t) Lx.down_off);
        }
        return proj_bytes() + guess <= (size_t) l2 ? 2 * sms : 0;
    }

    // A card's side streams join its window stream.
    static void join_sides(Lane& k) {
        if (k.ra_on) {
            cudaEventRecord(k.ra_join, k.ra_st);
            cudaStreamWaitEvent(k.stream, k.ra_join, 0);
        }
        if (k.pf_on) {
            cudaEventRecord(k.pf_join, k.pf_st);
            cudaStreamWaitEvent(k.stream, k.pf_join, 0);
        }
        const bool fill = k.fl_on;
        k.ra_on = k.pf_on = k.fl_on = false;
        if (!fill) return;
        if (cudaEventRecord(k.fl_join, k.fl_st) != cudaSuccess || cudaStreamWaitEvent(k.stream, k.fl_join, 0) != cudaSuccess)
            throw std::runtime_error("inkling2: the projection fill's join failed");
        k.fl_pending = false;
    }

    // The layer split: the window crosses from card `from` to segment `sg`'s card, which waits for it and takes the row
    // buffers it reads that were last written on `from` (and, coming back to the first card, the drafter taps the second
    // card's visits wrote), through the page-locked slots.
    void cross(int from, const Segment& sg, int rows) {
        Lane& a = lane_[from];
        Lane& b = lane_[sg.card];
        const size_t n = (size_t) rows * g_.n_embd, slot = (size_t) sh_->max_rows * g_.n_embd;
        join_sides(a);
        cudaSetDevice(a.device);
        for (size_t i = 0; i < sg.pull.size(); ++i)
            cudaMemcpyAsync(sh_->hand + i * slot, a.x->role_[(int) sg.pull[i]], n * 4, cudaMemcpyDeviceToHost, a.stream);
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(b.device);
        cudaStreamWaitEvent(b.stream, a.hand, 0);
        for (size_t i = 0; i < sg.pull.size(); ++i)
            cudaMemcpyAsync(b.x->role_[(int) sg.pull[i]], sh_->hand + i * slot, n * 4, cudaMemcpyHostToDevice, b.stream);
    }

    // DSPARK HOOK: a second-card visit's input rows to the drafter's tap on the first card (through a page-locked slot of
    // its own beyond the crossings').
    void tap_across(int t, const float* rows_dev, int rows) {
        Lane& a = lane_[1];
        const size_t n = (size_t) rows * g_.n_embd;
        float* slot = sh_->hand + (size_t) (sh_->tap_slot0 + t) * sh_->max_rows * g_.n_embd;
        cudaMemcpyAsync(slot, rows_dev, n * 4, cudaMemcpyDeviceToHost, a.stream);
        cudaEventRecord(a.hand, a.stream);
        cudaSetDevice(m_.device());
        cudaStreamWaitEvent(stream_, a.hand, 0);
        cudaMemcpyAsync(dspark_.tap(t), slot, n * 4, cudaMemcpyHostToDevice, stream_);
        cudaSetDevice(a.device);
    }

    void visits_and_head(int rows, int head, int64_t full_keys) {
        bk::PdlScope pdl(true);
        const int E = g_.n_embd;
        const size_t RE = (size_t) rows * E;
        const float* blocks[kMaxMix];
        bool tapped_in = false;   // the visit's input rows were written to its drafter tap by the visit before
        for (size_t gi = 0; gi < segs_.size(); ++gi) {   // one segment on one card; the layer split's crossings between
            const Segment& sg = segs_[gi];
            if (gi > 0) cross(segs_[gi - 1].card, sg, rows);
            const Lane& k = lane_[sg.card];
            const Scratch& x = *k.x;
            auto kb = [&](Buf b) { return x.role_[(int) b]; };
            for (size_t si = sg.s0; si < sg.s1; ++si) {
                const Step& s = walk_.steps[si];
                const Visit& v = g_.visits[(size_t) s.visit];
                const float* msgs = nullptr;
                if (s.msgs) {
                    const int core = g_.loop_end - g_.loop_start;
                    if (sg.mix_msgs[si - sg.s0]) {   // a pass's messages, every core layer's four streams, from its bank
                        MixNorm mm;
                        mm.st.s[mm.st.n++] = kb(s.bank[0]);
                        mm.st.s[mm.st.n++] = kb(s.bank[1]);
                        mm.queries = m_.msg_queries(sg.card);
                        mm.mix_out = x.msg_;
                        mm.out_stride = (int64_t) RE;
                        mix_norm(mm, core * kStreams, rows, k.stream);
                    }
                    msgs = x.msg_ + (size_t) (v.layer - g_.loop_start) * kStreams * RE;
                }
                for (int i = 0; i < s.n_blocks; ++i) blocks[i] = kb(s.blocks[i]);
                if (int t = dspark_.slot_of_visit(s.visit); t >= 0 && !tapped_in) {   // DSPARK HOOK: the visit's input rows
                    if (sg.card == 0) cudaMemcpyAsync(dspark_.tap(t), kb(s.hid), RE * 4, cudaMemcpyDeviceToDevice, stream_);
                    else tap_across(t, kb(s.hid), rows);
                }
                // the next visit's tap, when its input is this visit's output on the first card, is written by this visit's
                // last kernel
                float* tap = nullptr;
                if (si + 1 < sg.s1 && sg.card == 0) {
                    const Step& nx = walk_.steps[si + 1];
                    if (int t = dspark_.slot_of_visit(nx.visit); t >= 0 && nx.hid == s.out) tap = dspark_.tap(t);
                }
                tapped_in = tap != nullptr;
                run_layer(v, kb(s.hid), blocks, s.n_blocks, msgs, rows, full_keys, kb(s.out), tap);
            }
        }
        const bool tapped = dspark_.on();   // DSPARK HOOK: the drafter reads every row's final normed state
        if (head <= 0 && !tapped) return;
        // the final normed state over the last `head` rows (every row for the drafter), then the head over the last `head`
        const int first = tapped ? 0 : rows - head, n_fin = rows - first;
        MixNorm hn;
        for (int i = 0; i < walk_.n_blocks; ++i) hn.st.s[hn.st.n++] = buf(walk_.blocks[i]) + (size_t) first * E;
        hn.st.s[hn.st.n++] = buf(walk_.final_hid) + (size_t) first * E;
        hn.queries = m_.output_query();
        hn.norm[0] = m_.output_norm();
        hn.q8[0] = xq_[0];
        hn.norm_out = tapped ? dspark_.tap(kDsTargets - 1) : fin_;
        hn.eps = g_.rms_eps;
        mix_norm(hn, 1, n_fin, stream_);
        if (tapped) {   // DSPARK HOOK: fork onto the side stream when the LM head also runs, overlapping both inside the graph
            cudaStream_t cst = stream_;
            if (head > 0) {
                Lane& k0 = lane_[0];
                join_sides(k0);
                cudaEventRecord(k0.ra_ev, stream_);
                cudaStreamWaitEvent(k0.ra_st, k0.ra_ev, 0);
                k0.ra_on = true;
                cst = k0.ra_st;
            }
            if (!view_) {
                dspark_.commit(pos_d_, rows, cst);
            } else if (view_->n > 1 && sh_->ds_batch && sh_->ds_batch->on()) {
                DsparkHook* hooks[bk::kWindowSegsMax] = {};
                for (int i = 0; i < view_->n; ++i) hooks[i] = &static_cast<Session*>(view_->ss[i])->dspark_;
                sh_->ds_batch->commit(hooks, view_->n, at_d_, pos_d_, rows, cst);
            } else {
                for (int i = 0; i < view_->n; ++i) {
                    const model::BatchWindow::Seg& sg = view_->w.segs[(size_t) i];
                    static_cast<Session*>(view_->ss[i])->dspark_.commit(pos_d_ + sg.row0, sg.rows, cst, sg.row0);
                }
            }
        }
        if (head <= 0) return;
        const size_t q8_row = (size_t) E / 32 * 36;   // the head's rows' q8_1 blocks follow the rows before them
        float* lg = blog_;                            // solo and batch both write into shared blog_
        bk::native_q8_planes_mmvq(m_.head(), (const uint8_t*) xq_[0] + (size_t) (rows - head - first) * q8_row, lg, E, g_.n_vocab, head,
                             stream_, g_.logit_softcap);
    }

    // Admission to the CPU experts' windows (CpuExperts::enter): held from before a call's first window until the sync
    // that ends them, so an abort waits for the calls in flight, and a call it interrupted discards its results.
    // Admission also holds the placement (InklingModel::placement_mu) until complete().
    bool admit(std::string& err) {
        m_.placement_mu().lock();
        if (sh_->cpu && !sh_->cpu->enter()) {
            m_.placement_mu().unlock();
            err = "the CPU experts were stopped";
            return false;
        }
        admitted_ = true;
        return true;
    }
    // After the sync of the window stream that ends a call's windows (`synced`: its status): gives admission up. False:
    // a sync failed or the abort came first, and the call's results are discarded.
    bool complete(cudaError_t synced) {
        const bool fills = drain_fills();   // an unconfirmed fill counts as an unjoined fork
        if (!admitted_) return synced == cudaSuccess && fills;
        admitted_ = false;
        struct Unlock {
            std::recursive_mutex& mu;
            ~Unlock() { mu.unlock(); }
        } unlock{m_.placement_mu()};
        if (!sh_->cpu) return synced == cudaSuccess && fills;
        if (synced == cudaSuccess && lane_[1].stream) synced = core::window_sync::host_sync(lane_[1].stream);
        const bool joined = !fork_open_ && fills;
        fork_open_ = false;
        return sh_->cpu->leave(synced, joined) && synced == cudaSuccess && joined;
    }
    // An exit before that sync: the window stream is synchronized first.
    void release() {
        if (admitted_) complete(core::window_sync::host_sync(stream_));
    }
    // The end of a call that took admission: its closing sync, then the abort's verdict on its results.
    model::Result end_call(const char* failed) {
        const cudaError_t synced = core::window_sync::host_sync(stream_);
        const bool kept = complete(synced);
        if (synced != cudaSuccess) return {model::Status::Error, std::string("inkling2: ") + failed};
        if (!kept) return {model::Status::Error, "inkling2: the CPU experts were stopped"};
        return {};
    }
    // Gives admission up on every return of a call that took it, unless passed on.
    struct Admitted {
        Session& s;
        bool passed = false;
        ~Admitted() {
            if (!passed) s.release();
        }
    };

    bool check(std::string& err) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            err = std::string("CUDA: ") + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            bool ok = true;
            dev = (float*) alloc(bytes, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for a logit bias";
                return false;
            }
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the logit bias upload failed";
            return false;
        }
        return true;
    }

    bool device_mask(uint32_t*& dev, const uint32_t* host, std::string& err) {
        const size_t bytes = (((size_t) g_.n_vocab + 31u) / 32u) * sizeof(uint32_t);
        if (dev == nullptr) {
            bool ok = true;
            dev = (uint32_t*) alloc(bytes, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for a grammar mask";
                return false;
            }
        }
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "the grammar mask upload failed";
            return false;
        }
        return true;
    }

    // The draws of the `rows` rows of logits_, synced, into picks_.
    bool pick(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
        const int32_t* p = draw(r, t0, rows, err, stream_);
        if (p == nullptr) return false;
        if (core::window_sync::host_sync(stream_) != cudaSuccess) {
            err = "the pick failed";
            return false;
        }
        picks_.assign(p, p + rows);
        return true;
    }

    // The draws of the `rows` rows of logits_, queued on `st`; the host array they land in, read once `st` has run.
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
        if (!draw_setup(r, t0, rows, err, st)) return nullptr;
        bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, pick_, st);
        if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            err = "the pick failed";
            return nullptr;
        }
        return pick_h_;
    }
    // The sampler's parameters and the penalties' history of the `rows` rows from row t0 of the request's window (the
    // history queued on `st`), as the session's later draws of those rows read them.
    bool draw_setup(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else sp.greedy = true;
        if (!r.sampling) sp.temperature = 0.f;
        sp.counter += (uint64_t) t0;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        const int hist_len = r.history != nullptr ? r.history_len : 0;
        history_len_ = 0;
        if (hist_len > 0) {   // the penalties' history of each row of the window
            const size_t n = (size_t) std::max(kWindowRows, rows) * (size_t) hist_len;
            if (d_hist_len_ < n) {
                const core::OnDevice on_main(m_.device());
                int32_t* fresh = nullptr;
                if (cudaMalloc(&fresh, n * sizeof(int32_t)) != cudaSuccess) {
                    cudaGetLastError();
                    err = "out of device memory for the sampling history";
                    return false;
                }
                if (d_hist_) {
                    (void) core::window_sync::host_sync(st);
                    cudaFree(d_hist_);
                }
                d_hist_ = fresh;
                d_hist_len_ = n;
            }
            if (cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * hist_len, (size_t) rows * hist_len * 4,
                                cudaMemcpyHostToDevice, st) != cudaSuccess) {
                err = "the sampling history upload failed";
                return false;
            }
            history_len_ = hist_len;
        }
        sampling_ = sp;
        has_sampling_ = true;
        // Drawn drafts verify exactly on the sampler's narrow lists; the wide path only takes them for a list of 64 or fewer
        const bool narrow = bk::sampler_list_len(sp.top_k, g_.n_vocab) <= bk::kSamplerNarrowMax;
        const int drawn_n = (narrow && r.drawn_drafts && t0 == 0 && rows > 1 && !sp.greedy && sp.temperature > 0.0f && sp.draw_drafts)
                                ? dspark_.drawn_prefix(r.tokens + 1, rows - 1)
                                : 0;
        if (drawn_n > 0) {
            sampling_.drafts = dspark_.ids_dev();
            sampling_.q_ids = dspark_.q_ids_dev();
            sampling_.q_p = dspark_.q_p_dev();
            sampling_.q_n = kDsQMax;
            sampling_.n_drawn = drawn_n;
        }
        return true;
    }

    InklingModel& m_;
    const Geometry& g_;
    cudaStream_t stream_ = nullptr;
    std::vector<std::pair<int, void*>> bufs_;   // (device, allocation)
    std::vector<void*> pinned_;
    Lane lane_[2];                           // each card's side of the forward (the first card's: the members above)
    std::vector<Segment> segs_;              // the walk's runs of visits on each card (walk.hpp split_walk)
    std::vector<int> slot_card_;             // [cache slot] the card of its visits
    cudaEvent_t hand0_ = nullptr, io_ev0_ = nullptr, io_ev1_ = nullptr;   // the first card's crossing; the second card's positions
    std::vector<VisitCache> vc_;
    std::shared_ptr<Shared> sh_;             // the scratch, the prompt path and the batch graphs every session shares
    DsparkHook dspark_;                      // DSPARK HOOK
    Walk walk_;
    // a window's shape: the layers with experts on the CPU; rows, head rows and the full visits' launch bound
    using Shape = std::pair<uint64_t, uint64_t>;
    model::GraphLru<core::CapturedGraph, Shape> graphs_{kWindowGraphs};   // by window shape, the least recently run going first
    std::set<Shape> direct_;                           // the shapes whose first window has run
    std::set<Shape> graphless_;                        // the shapes whose graph found no device memory: always direct
    uint64_t cpu_ = 0;                                 // the window in flight's layers with experts on the CPU
    bool admitted_ = false;                            // holds admission to the CPU experts' windows (admit)
    bool window_cold_ = false;                         // the last window ran direct (window_cold)
    double capture_ms_ = 0.0;                          // host ms the last decode_window spent capturing graphs (window_capture_ms)
    bool fork_open_ = false;                           // a start whose finish has not queued its join
    const model::BatchView* view_ = nullptr;           // the batch window in flight, while batch_forward runs it
    float* logits_ = nullptr;                // slice in blog_ of the last window's head rows
    uint64_t logits_gen_ = 0;
    int arena_dev_[2] = {-1, -1};
    uint8_t* arena_ptr_[2] = {nullptr, nullptr};
    size_t arena_rem_[2] = {0, 0};
    uint32_t* ex_tally_ = nullptr;           // [layer][expert] the card's running count of each expert's lookups
    unsigned long long* rec_blobs_ = nullptr;   // [visit][kAheadExperts] the experts each visit took in the last window
    int32_t* rec_n_ = nullptr;                  // [visit] how many
    uint64_t seen_epoch_ = 0;                   // the model's placement epoch rec_blobs_ was written in
    cudaStream_t ra_st_ = nullptr;              // the side stream (the read-ahead, the guesses), its fork and join events
    cudaEvent_t ra_ev_ = nullptr, ra_join_ = nullptr, gs_ev_ = nullptr;   // gs_ev_: a guess is in
    cudaStream_t pf_st_ = nullptr;              // the guesses' prefetch stream, its fork and join events
    cudaEvent_t pf_ev_ = nullptr, pf_join_ = nullptr;
    cudaStream_t fl_st_ = nullptr;              // the projection fill's stream, its fork and join events
    cudaEvent_t fl_ev_ = nullptr, fl_join_ = nullptr;
    mutable std::vector<uint32_t> tally_h_;
    mutable std::vector<uint32_t> tally_tmp_;
    mutable bool tally_dirty_ = true;
    // the copies' ranking (with copies): the kept rows' lookups, the last window's routed ids by visit and its rows not
    // folded yet (from window position win_pos_ + win_off_), the counts and rows the model has not learned yet
    uint32_t* heat_tally_ = nullptr;
    int32_t* win_ids_ = nullptr;
    int32_t* visit_layer_ = nullptr;
    int64_t win_pos_ = 0;
    int win_off_ = 0, win_rows_ = 0;
    std::vector<uint32_t> heat_last_;
    int64_t heat_rows_ = 0;
    struct BatchSeg {
        Session* s;
        int row0, rows;
    };
    std::vector<BatchSeg> batch_segs_;          // a batch window's sessions and their rows, as its leader, until decode_kept
    int64_t next_rebalance_ = -1;               // the position of the next rebalance between windows (-1: before a request)
    SettledShare hits_;                         // the lookups by where they were served (settle_hits)
    ResidentExpertMap map_;
    int64_t lookups_ = 0;                    // decode's routed lookups so far
    // the full visits' caches on each card, backed for their first backed_ cells from the card's KV pool
    core::PooledKv pooled_[2];
    int64_t backed_ = 0;
    bool holding_ = false;        // the slot holds a conversation, counted in InklingModel::slots_holding
    uint64_t graph_room_ = 0;     // its window graphs' bytes counted in the room while it does (the slots past the first)
    int32_t *pick_ = nullptr, *pick_h_ = nullptr, *io_h_ = nullptr;
    int32_t *pick_all_ = nullptr, *pick_all_h_ = nullptr;   // a greedy batch window's picks of every row (the leader's)
    cudaEvent_t stage_ev_[kStage] = {};
    uint64_t stage_n_ = 0;
    std::vector<int32_t> picks_;
    std::vector<int32_t> hist_;
    bool stale_ = false;   // a read failed past its start: only a new conversation (position 0) or a restored checkpoint goes on
    float* d_bias_ = nullptr;
    uint32_t* d_mask_ = nullptr;
    bool bias_on_ = false;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
    bool has_sampling_ = false;
    int head_rows_ = 0;
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session(InklingModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::inkling2
