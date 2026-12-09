// src/models/deepseek41/ops_kernels.cpp - the layer ops built from the kernel groups' entry points: attention
// (window ring, compressor, indexer, query path, sparse MQA, grouped output) with per-layer state owned here. With
// gpu-mode split one instance runs one card: it allocates only its own layers' state, on that card's device.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/ops.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

constexpr uint64_t kModuleRoom = 7ull << 27;    // kernel modules still to load when the tier opens
constexpr uint64_t kStqModuleRoom = 4ull << 27; // smaller module reserve for STQ/EXL3 packs (no MMQ instances)
constexpr uint64_t kVisionRoom = 3ull << 29;    // what the homes leave beside them when the pack carries a projector, whether or not vision is on: it sets the homes-or-copies plan, so the plan is the same in both; the encoder borrows the copies per picture and holds no memory of its own at rest
// One layer's GPU plan for the grouped expert kernel, uploaded with a single copy.
struct ExpertPlan {
    unsigned long long ptr[8];
    int32_t start[16];
    int32_t ng[4];
    int32_t dst[8];
    int32_t tok[8];
};

// Entries of a window's lookup: a batch window's rows, at most kMaxK routed experts each.
constexpr int kLookupK = kMaxRows * 8;
static_assert(kLookupK <= kWindowRowPtrs, "a window's entries fit its row pointers");
static_assert(kAttnMaxRows == kMaxRows, "the projections take a batch window's rows");
/// A mapped id not written yet (-1 is an entry --route-tail-skip dropped).
constexpr int32_t kIdPending = INT32_MIN;

// Joins a started CPU share on every way out of a layer's experts.
struct CpuJoin {
    core::ExpertTier* tier = nullptr;
    ~CpuJoin() { now(); }
    void now() {
        if (tier) tier->finish_cpu();
        tier = nullptr;
    }
};

// The word a layer's weighted sum waits for is core::JoinWord: the host raises it once the CPU's and the second
// card's rows landed, or on any way out, so the stream never waits for good.

// Raises an armed second-card share on every way out before its plan, so the card never waits for good (the share
// then has nothing to do).
struct PeerArm {
    core::PeerExperts* peer = nullptr;
    ~PeerArm() {
        std::string e;
        if (peer) peer->raise(0, nullptr, nullptr, e);
    }
};

// A window's plan: the distinct experts of its rows, each with the rows it computes.
struct WindowPlan {
    unsigned long long ptr[core::ExpertTier::kMaxK];
    int32_t start[core::ExpertTier::kMaxK + 2];
    int32_t ng[4];
    int32_t dst[kLookupK];
    int32_t tok[kLookupK];
};
static_assert(sizeof(ExpertPlan) <= 4 * kPutWords, "a token's plan fits one put_words launch");
constexpr int kMaxPlanBuckets = 8;   // distinct (gu_type, d_type) buckets per v8 layer launch without aliasing
constexpr size_t kPlanSlotBytes = (std::max(sizeof(ExpertPlan), sizeof(WindowPlan)) + 255) & ~(size_t) 255;

inline bool is_exl3_type(int t) {
    return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
}
inline bool layer_is_exl3(const ExpertLayer& el) {
    if (is_exl3_type(el.gu_type)) return true;
    for (int t : el.expert_gu_type)
        if (is_exl3_type(t)) return true;
    return false;
}

// Layer roles: the kv source whose compressed rows a layer reads (derived from ctxp::kSplitCuts so split cuts and
// kv_source cannot drift), and the latest index source at or below it.
int kv_source(int il) {
    int s = -1;
    for (int b : ctxp::kSplitCuts)
        if (b <= il) s = b;
    return s;
}
int index_source(int il) {
    int s = -1;
    for (int c : {2, 8, 14, 20, 24, 28, 32, 36})
        if (c <= il) s = c;
    return s;
}
IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

// What every session's ops share on one card (DsModel::ops_scratch): a window's attention rows, the experts' staging and
// the shared expert's graphs. Windows run one at a time, each to its end, so one set serves every session; it is sized
// for a batch window of DsModel::batch_rows() rows.
struct CardScratch {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    void *xq = nullptr, *xq2 = nullptr, *cws = nullptr;
    float *kvraw = nullptr, *qr = nullptr, *q = nullptr, *attn = nullptr, *oa = nullptr, *mws = nullptr;
    int32_t *ids = nullptr, *idn = nullptr, *cand = nullptr, *cand_n = nullptr, *wpos = nullptr;
    float *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr;
    void *sh_q1 = nullptr, *sh_q2 = nullptr;
    // the experts' staging, made with the card's tier
    bool experts = false;
    bool has_exl3 = false, has_gguf = false, has_v8 = false;
    void *ex_plan = nullptr, *ex_plan2 = nullptr, *ex_xq = nullptr, *ex_xf32 = nullptr, *ex_scr = nullptr, *d_plan_host = nullptr;
    float* ex_rows = nullptr;
    ExpertPlan* h_plan = nullptr;
    int32_t *h_ids = nullptr, *d_ids_host = nullptr;
    uint32_t *h_join = nullptr, *d_join = nullptr;   // the word a layer's weighted sum waits for (mapped)
    uint32_t join_seq = 0;                           // the value it was last armed with
    bool ids_read = false;                           // a layer took the mapped ids and has not cleared them yet
    std::vector<cudaGraphExec_t> share_g;            // [layer * (kMaxK + 1) + experts on the card]
    ~CardScratch() {
        core::OnDevice here(dev);
        for (cudaGraphExec_t e : share_g)
            if (e) cudaGraphExecDestroy(e);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        dev_allocs.push_back(v);
        *p = v;
        return true;
    }
    bool host(void** p, size_t bytes, unsigned flags) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        host_allocs.push_back(v);
        *p = v;
        return true;
    }
};

class KernelOps final : public LayerOps {
public:
    KernelOps(const DsModel& m, int card)
        : m_(m), card_(card), dev_(m.card_device(card)), tier_lo_(m.tier_lo(card)), g_(m.geo()), ctx_((int) m.context()),
          fmt_(m.cache_format()), lat_b_(ctxp::latent_row_bytes(fmt_)), idx_b_(ctxp::index_row_bytes(fmt_)) {}
    ~KernelOps() override {
        core::OnDevice here(dev_);
        batch_.reset();
        for (cudaEvent_t e : br_ev_)
            if (e) cudaEventDestroy(e);
        for (cudaStream_t s : br_)
            if (s) cudaStreamDestroy(s);
        for (void* p : allocs_) cudaFree(p);
    }

    bool init(uint64_t extra_fixed, std::string& err) {
        core::OnDevice here(dev_);
        const int nl = g_.n_layers;
        int least = 0, greatest = 0;   // the branches can hold the chain up (the compressor, the selection): the top priority
        cudaDeviceGetStreamPriorityRange(&least, &greatest);
        for (cudaStream_t& s : br_)
            if (cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, greatest) != cudaSuccess) {
                err = "deepseek41: cannot create the attention's streams";
                return false;
            }
        for (cudaEvent_t& e : br_ev_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "deepseek41: cannot create the attention's events";
                return false;
            }
        // the conversation's region: every own layer's ring, the kv-source layers' compressor state, the positions and the
        // session's own bytes, carved from one fixed region of the pool (a region maps whole allocation granules)
        const auto aligned = [](uint64_t b) { return (b + 255) & ~(uint64_t) 255; };
        uint64_t fixed_b = aligned((uint64_t) nl * kPosStride * 4) + aligned(extra_fixed);
        for (int il = 0; il < nl; ++il) {
            if (m_.card_of(il) != card_) continue;
            fixed_b += aligned((uint64_t) kWindowSlots * win_row_bytes(fmt_));
            if (g_.compress_ratio[(size_t) il] && kv_source(il) == il)
                fixed_b += 2 * aligned((uint64_t) g_.compress_ratio[(size_t) il] * kLatent * 4) + aligned(compress_workspace_bytes());
        }
        uint8_t* fixed = static_cast<uint8_t*>(fixed_.add_fixed(fixed_b, err));
        if (!fixed) return false;
        const auto carve = [&](uint64_t b) {
            uint8_t* p = fixed;
            fixed += aligned(b);
            return p;
        };
        dpos_ = (int32_t*) carve((uint64_t) nl * kPosStride * 4);
        extra_ = extra_fixed ? carve(extra_fixed) : nullptr;
        ring_.assign((size_t) nl, nullptr);
        comp_kv_.assign((size_t) nl, nullptr);
        comp_ik_.assign((size_t) nl, nullptr);
        host_from_.assign((size_t) nl, UINT64_MAX);
        pk_.resize((size_t) nl);
        st_kv_.assign((size_t) nl, nullptr);
        st_sc_.assign((size_t) nl, nullptr);
        cws_l_.assign((size_t) nl, nullptr);
        for (int il = 0; il < nl; ++il) {
            if (m_.card_of(il) != card_) continue;   // a card allocates only the layers it runs (and its streams above)
            // the ring and the compressor's state live with the conversation (fixed regions of the pool)
            ring_[il] = carve((uint64_t) kWindowSlots * win_row_bytes(fmt_));
            if (g_.compress_ratio[(size_t) il] && kv_source(il) == il) {
                const int ratio = g_.compress_ratio[(size_t) il];
                // the caches reserve the address range of the whole context and are backed from the model's KV pool as
                // positions arrive, a row at a time (a layer's PooledKv counts its rows)
                const int64_t cap = (int64_t) ctx_ / ratio + 1;
                // --kv-resident: the latents past the first positions' rows are pinned host memory in the same range
                const uint64_t all = (uint64_t) cap * lat_b_;
                const uint64_t on_card = ctxp::device_latent_bytes(ctx_, ratio, fmt_, m_.tiers().kv_resident,
                                                                   core::ElasticArray::host_granule());
                comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err, on_card < all ? on_card : UINT64_MAX));
                comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
                if (!comp_ik_[il]) {
                    if (on_card < all && !comp_kv_[il]) err = "deepseek41: --kv-resident: " + err;
                    return false;
                }
                if (on_card < all) {
                    host_from_[il] = on_card;
                    stage_bytes_ = std::max(stage_bytes_, all);
                }
                st_kv_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
                st_sc_[il] = (float*) carve((uint64_t) ratio * kLatent * 4);
                cws_l_[il] = carve(compress_workspace_bytes());
            }
        }
        float tab[kRopePairs];
        rope_freq_table(RopeParams{}, tab);
        if (!alloc((void**) &freq_[0], sizeof(tab))) return oom(err);
        basalt::core::device_copy(freq_[0], tab, sizeof(tab), cudaMemcpyHostToDevice);
        rope_freq_table(RopeParams{g_.comp_rope_base, 1.f / g_.yarn_factor, 1.f, g_.yarn_beta_fast, g_.yarn_beta_slow,
                                   g_.yarn_orig_ctx}, tab);
        if (!alloc((void**) &freq_[1], sizeof(tab))) return oom(err);
        basalt::core::device_copy(freq_[1], tab, sizeof(tab), cudaMemcpyHostToDevice);
        rope_[0] = rope_table_window();
        rope_[1] = rope_table_compressed(g_.comp_rope_base, g_.yarn_factor, g_.yarn_beta_fast, g_.yarn_beta_slow, g_.yarn_orig_ctx);

        const size_t max_rows = (size_t) ctx_ + 1;
        if (!shared_scratch() || !shared_iws(indexer_workspace_bytes((int) max_rows))) return oom(err);
        if (cudaHostAlloc((void**) &h_pos_, (size_t) nl * kPosStride * 4, cudaHostAllocPortable) != cudaSuccess) return oom(err);
        return true;
    }

    // The card's shared scratch (CardScratch), made by the first session's ops on the card.
    bool shared_scratch() {
        std::shared_ptr<void>& w = m_.ops_scratch(card_);
        if (!w) {
            auto c = std::make_shared<CardScratch>();
            c->dev = dev_;
            const int R = m_.batch_rows();
            const size_t xq = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, R), attn_out_scratch_bytes(R), 1 << 16});
            const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
            if (!c->alloc(&c->xq, xq) || !c->alloc(&c->xq2, std::max<size_t>(q_path_scratch_bytes(R), 1 << 16)) ||
                !c->alloc((void**) &c->kvraw, (size_t) R * kLatent * 4) || !c->alloc((void**) &c->qr, (size_t) R * kAttnQRank * 4) ||
                !c->alloc((void**) &c->q, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
                !c->alloc((void**) &c->attn, (size_t) R * kAttnHeads * kAttnHeadDim * 4) ||
                !c->alloc((void**) &c->oa, attn_out_scratch_floats(R) * 4) ||
                !c->alloc((void**) &c->mws, (sparse_mqa_workspace_floats(kMaxT, kTopK) + 64) * 4) ||
                !c->alloc(&c->cws, compress_workspace_bytes()) || !c->alloc((void**) &c->ids, (size_t) R * kTopK * 4) ||
                !c->alloc((void**) &c->idn, (size_t) R * 4) || !c->alloc((void**) &c->cand, (size_t) kMaxT * kMaxCandBlocks * 4) ||
                !c->alloc((void**) &c->cand_n, (size_t) kMaxT * 4) || !c->alloc((void**) &c->wpos, (size_t) R * 4) ||
                !c->alloc((void**) &c->sh_g, (size_t) nf * R * 4) || !c->alloc((void**) &c->sh_u, (size_t) nf * R * 4) ||
                !c->alloc((void**) &c->sh_h, (size_t) nf * R * 4) || !c->alloc(&c->sh_q1, kernels::native_q8_1_bytes(kAttnEmbd, R)) ||
                !c->alloc(&c->sh_q2, kernels::native_q8_1_bytes(nf, R)))
                return false;
            cudaMemset(c->ids, 0xff, (size_t) R * kTopK * 4);
            w = c;
        }
        sc_ = std::static_pointer_cast<CardScratch>(w);
        xq_ = sc_->xq;
        xq2_ = sc_->xq2;
        cws_ = sc_->cws;
        kvraw_ = sc_->kvraw;
        qr_ = sc_->qr;
        q_ = sc_->q;
        attn_ = sc_->attn;
        oa_ = sc_->oa;
        mws_ = sc_->mws;
        ids_ = sc_->ids;
        idn_ = sc_->idn;
        cand_ = sc_->cand;
        cand_n_ = sc_->cand_n;
        sh_g_ = sc_->sh_g;
        sh_u_ = sc_->sh_u;
        sh_h_ = sc_->sh_h;
        sh_q1_ = sc_->sh_q1;
        sh_q2_ = sc_->sh_q2;
        return true;
    }

    // each kv-source layer's latents and index keys, in layer order
    template <class Fn>
    void each_cache(int64_t positions, Fn fn) const {
        for (int il = 0; il < g_.n_layers; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            const uint64_t rows = (uint64_t) positions / (uint64_t) g_.compress_ratio[(size_t) il] + 1;
            fn(comp_kv_[(size_t) il], rows * lat_b_);
            fn(comp_ik_[(size_t) il], rows * idx_b_);
        }
    }

    size_t cache_bytes(int64_t positions) const override {
        size_t total = 0;
        each_cache(positions, [&](uint8_t*, uint64_t bytes) { total += bytes; });
        return total;
    }

    // The bytes of a cache's [at, at + n) before `edge`, where its pinned RAM starts: a copy between host memory and the
    // cache takes the part on the card and the part in RAM one at a time (one copy over both is refused by the driver).
    static size_t card_part(size_t at, size_t n, uint64_t edge) {
        return at >= edge ? 0 : (size_t) std::min<uint64_t>(n, edge - at);
    }

    // Each kv-source layer as a K/V entry: its latents and index keys by row, a row being `ratio` cells, tagged with
    // the rows' format.
    bool save_cache(void* stream, int64_t positions, std::vector<core::ConversationKv>& kv, std::string& err) override {
        core::OnDevice here(dev_);
        cudaStreamSynchronize((cudaStream_t) stream);
        kv.clear();
        for (int il = 0; il < g_.n_layers; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            const int64_t ratio = g_.compress_ratio[(size_t) il];
            if (lat_b_ % (uint64_t) ratio || idx_b_ % (uint64_t) ratio) {
                err = "deepseek41: compress ratio " + std::to_string(ratio) + " does not divide a cache row";
                return false;
            }
            const uint64_t rows = ctxp::cache_rows(positions, (int) ratio);
            core::ConversationKv k;
            k.format = ctxp::cell_format(fmt_);
            k.page_size = ratio;
            k.cells = (int64_t) rows * ratio;
            k.k.resize_for_overwrite(rows * lat_b_);
            k.v.resize_for_overwrite(rows * idx_b_);
            const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to, uint64_t edge) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    const size_t on_card = card_part(at, n, edge);
                    return basalt::core::device_copy(p, dev + at, on_card, cudaMemcpyDeviceToHost) == cudaSuccess &&
                           basalt::core::device_copy(p + on_card, dev + at + on_card, n - on_card, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            };
            if (!down(comp_kv_[(size_t) il], k.k, host_from_[(size_t) il]) || !down(comp_ik_[(size_t) il], k.v, UINT64_MAX)) {
                err = "deepseek41: reading a cache back failed";
                return false;
            }
            kv.push_back(std::move(k));
        }
        return true;
    }

    bool restore_cache(void* stream, const std::vector<core::ConversationKv>& kv, std::string& err) override {
        core::OnDevice here(dev_);
        cudaStreamSynchronize((cudaStream_t) stream);
        size_t i = 0;
        for (int il = 0; il < g_.n_layers; ++il) {
            if (pk_[(size_t) il].empty()) continue;
            if (i >= kv.size() || kv[i].page_size != g_.compress_ratio[(size_t) il] || kv[i].format != ctxp::cell_format(fmt_)) {
                err = "deepseek41: a parked conversation has other caches";
                return false;
            }
            const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from, uint64_t edge) {
                return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    const size_t on_card = card_part(at, n, edge);
                    return basalt::core::device_copy(dev + at, p, on_card, cudaMemcpyHostToDevice) == cudaSuccess &&
                           basalt::core::device_copy(dev + at + on_card, p + on_card, n - on_card, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            };
            if (!up(comp_kv_[(size_t) il], kv[i].k, host_from_[(size_t) il]) || !up(comp_ik_[(size_t) il], kv[i].v, UINT64_MAX)) {
                err = "deepseek41: writing a cache back failed";
                return false;
            }
            ++i;
        }
        return true;
    }

    size_t turn_bytes() const override {
        const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
        size_t total = 0;
        for (size_t il = 0; il < ring_.size(); ++il) {
            if (ring_[il]) total += ring_b;
            if (st_kv_[il]) total += 2 * (size_t) g_.compress_ratio[il] * kLatent * 4;
        }
        return total;
    }

    void turn_regions(std::vector<core::DeviceRegion>& out) const override {
        const size_t ring_b = (size_t) kWindowSlots * win_row_bytes(fmt_);
        for (size_t il = 0; il < ring_.size(); ++il) {
            if (ring_[il]) out.push_back({ring_[il], ring_b});
            if (st_kv_[il]) {
                const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
                out.push_back({st_kv_[il], n});
                out.push_back({st_sc_[il], n});
            }
        }
    }

    void turn_restored() override { win_n_ = 0; }

    void reset() override {
        win_n_ = 0;
        if (fixed_.backed() < 1) return;   // unmapped: its first position maps it zeroed
        core::OnDevice here(dev_);   // the memsets name no device: they stand where the card's state lives
        for (size_t il = 0; il < st_kv_.size(); ++il) {
            if (!st_kv_[il]) continue;
            const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
            cudaMemset(st_kv_[il], 0, n);
            cudaMemset(st_sc_[il], 0, n);
        }
    }

    void begin_token(int64_t, int n_tokens) override {
        if (tier_) tier_->begin_token(n_tokens);
    }
    void end_window() override {
        if (tier_) tier_->pump(-1, core::ExpertTier::kAllPieces);
    }

    bool attention_batch(int il, int64_t pos0, int n_tokens, const int32_t*, const float* x, float* out, int,
                         void* stream, std::string& err) override {
        if (!ensure_positions(pos0 + n_tokens, err) || !batch_open(err)) return false;
        return batch_->run(il, pos0, n_tokens, x, out, stream, err);
    }

    bool open_batch(int max_tokens, std::string& err) override {
        core::OnDevice here(dev_);   // the batch attention's workspaces live on this card
        batch_.reset();
        AttnCaches c;
        c.ring = &ring_;
        c.comp_kv = &comp_kv_;
        c.comp_ik = &comp_ik_;
        c.host_from = &host_from_;
        c.stage_bytes = stage_bytes_;
        c.stage_keep_free = tier_ ? tier_->free_floor() : 0;
        c.st_kv = &st_kv_;
        c.st_sc = &st_sc_;
        c.format = fmt_;
        c.freq[0] = freq_[0];
        c.freq[1] = freq_[1];
        c.rope = rope_;
        batch_ = make_attn_batch(m_, c, max_tokens, ctx_, err);
        return batch_ != nullptr;
    }
    void close_batch() override {
        core::OnDevice here(dev_);
        batch_.reset();
    }
    bool batch_open(std::string& err) const {
        if (!batch_) err = "deepseek41: the batched attention runs only inside a prompt read";
        return batch_ != nullptr;
    }

    bool compress_batch(int il, int64_t pos0, int n_tokens, const float* x, void* stream, std::string& err) override {
        return ensure_positions(pos0 + n_tokens, err) && batch_open(err) && batch_->compress_only(il, pos0, n_tokens, x, stream, err);
    }

    bool stage_token(int64_t pos, int T, void* stream, std::string& err) override {
        core::OnDevice here(dev_);   // the sync and the tier's reclaim below stand on this card
        if (pos + T > ctx_) {
            err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
            return false;
        }
        if (!ensure_positions(pos + T, err)) return false;
        if (lent_here_) {
            // the caches took the tier's slots: what is left above the reserve goes back to it now, as no prompt path
            // closes after a short read
            lent_here_ = false;
            std::string e;
            cudaDeviceSynchronize();
            if (!tier_->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            tier_->grow();
        }
        if (!ensure_tier(err)) return false;
        commit_window(pos, stream);
        if (T > 1) {
            win_pos0_ = pos;
            win_n_ = T;
        }
        return stage_positions(pos, T, stream);
    }

    void commit_window(int64_t next_pos, void* stream) override {
        if (!win_n_) return;
        const int q = (int) std::clamp<int64_t>(next_pos - win_pos0_, 0, win_n_);
        win_n_ = 0;
        for (int il = 0; il < g_.n_layers; ++il)
            if (m_.card_of(il) == card_ && g_.compress_ratio[(size_t) il] && kv_source(il) == il)
                compress_window_commit(compress_args(il), dpos_ + il * kPosStride, q, cws_l_[il], stream);
    }

    bool attention_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        if (T > staged_T_) {
            err = "deepseek41: window attention called for a window that was not staged";
            return false;
        }
        return attn_impl(il, T, x, out, stream, err);
    }

    bool shared_expert_window(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, T, x, out, stream, err);
    }
    bool graph_capable() const override { return true; }

    // Backs the compressed caches up to `positions` from the model's KV pool: refused, with nothing changed, when the pool
    // is short (kv_pool_short). When the card is full the expert tier gives back its loan of spare slots and the mapping is
    // tried again; when that is not enough (a step maps a granule on every layer at once) it lends all its slots, as a long
    // prompt read does, and stage_token takes back what is left.
    bool ensure_positions(int64_t positions, std::string& err) override {
        pool_short_ = false;
        if (positions <= backed_positions_) return true;
        if (positions > ctx_) {
            err = "deepseek41: the position exceeds the context (" + std::to_string(ctx_) + " tokens)";
            return false;
        }
        core::OnDevice here(dev_);   // the mappings and the tier's slots are the card's own
        core::SharedKvPool& pool = m_.kv_pool(card_);
        {
            uint64_t need = fixed_.growth(1);
            for (int il = 0; il < g_.n_layers; ++il)
                if (!pk_[(size_t) il].empty()) need += pk_[(size_t) il].growth(rows_of(il, positions));
            const std::lock_guard<std::mutex> lk(pool.mu);
            if (need > pool.pool.free()) {
                pool_short_ = true;
                err = "deepseek41: the KV pool has no room for " + std::to_string(positions) + " positions in this session (" +
                      std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
                return false;
            }
        }
        for (int attempt = 0; attempt < 3; ++attempt) {
            std::string e;
            bool ok = true;
            const uint64_t keep = tier_ ? tier_->free_floor() : 0;
            if (fixed_.backed() < 1) {
                bool refused = false;
                ok = fixed_.back(1, pool, nullptr, refused, e, keep);
            }
            for (int il = 0; il < g_.n_layers && ok; ++il) {
                if (pk_[(size_t) il].empty()) continue;
                bool refused = false;
                ok = pk_[(size_t) il].back(rows_of(il, positions), pool, nullptr, refused, e, keep);
            }
            if (ok) {
                backed_positions_ = positions;
                return true;
            }
            if (attempt == 0 && tier_) {
                cudaDeviceSynchronize();
                tier_->shrink();
                continue;
            }
            if (attempt == 1 && tier_) {
                const int64_t before = tier_->slots();
                cudaDeviceSynchronize();
                tier_->lend_all();
                if (tier_->slots() < before) {   // a prompt path that lent the tier on purpose keeps it
                    lent_here_ = true;
                    basalt::log::warn("basalt deepseek41", "the compressed caches took the VRAM tier's slots at %lld positions",
                                      (long long) positions);
                }
                continue;
            }
            err = "deepseek41: not enough free device memory for a context of " + std::to_string(positions) +
                  " tokens (" + e + "); a smaller --max-context leaves more for the expert tier";
            return false;
        }
        return false;
    }
    bool kv_pool_short() const override { return pool_short_; }

    void trim_positions() override { trim_to(m_.keep_positions(backed_positions_, card_)); }

    void trim_to(int64_t keep) override {
        if (keep >= backed_positions_) return;
        core::OnDevice here(dev_);
        for (int il = 0; il < g_.n_layers; ++il)
            if (!pk_[(size_t) il].empty()) pk_[(size_t) il].trim(keep > 0 ? rows_of(il, keep) : 0, m_.kv_pool(card_));
        if (keep <= 0) fixed_.trim(0, m_.kv_pool(card_));
        backed_positions_ = keep;
    }

    uint64_t kv_backing() const override {
        uint64_t n = fixed_.backing();
        for (const core::PooledKv& p : pk_) n += p.backing();
        return n;
    }

    bool stage_positions(int64_t pos0, int T, void* stream) {
        for (int il = 0; il < g_.n_layers; ++il) {
            const int ratio = g_.compress_ratio[(size_t) il];
            int32_t* h = h_pos_ + il * kPosStride;
            for (int t = 0; t < T; ++t) {
                const int32_t p32 = (int32_t) (pos0 + t);
                const int32_t start = std::max<int32_t>(0, p32 - (kWindow - 1));
                h[t] = p32;
                h[kMaxT + t] = start;
                h[2 * kMaxT + t] = p32 - start + 1;
                h[3 * kMaxT + t] = ratio ? (p32 + 1) / ratio : 0;
            }
        }
        cudaMemcpyAsync(dpos_, h_pos_, (size_t) g_.n_layers * kPosStride * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        staged_pos_ = pos0;
        staged_T_ = T;
        return true;
    }




    bool attention(int il, int64_t pos, int32_t token, const float* x, float* out, void* stream,
                   std::string& err) override {
        (void) token;
        if (staged_pos_ != pos || staged_T_ != 1) {
            err = "deepseek41: attention called for a position that was not staged";
            return false;
        }
        return attn_impl(il, 1, x, out, stream, err);
    }


    CompressArgs compress_args(int il) {
        const int ratio = g_.compress_ratio[(size_t) il];
        auto T = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *wc = T("attn_compressor_kv.weight"), *cn = T("attn_compressor_norm.weight");
        const DevTensor *wg = ratio == 2 ? T("attn_compressor_gate.weight") : nullptr;
        const DevTensor *ik = T("indexer.attn_k.weight"), *ikn = T("indexer.k_norm.weight");
        CompressArgs ca;
        ca.ratio = ratio;
        ca.format = fmt_;
        ca.rms_eps = g_.rms_eps;
        ca.n_embd = kAttnEmbd;
        ca.w_kv = wc ? (const uint16_t*) wc->ptr : nullptr;
        ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
        ca.norm_w = cn ? (const float*) cn->ptr : nullptr;
        ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
        ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
        ca.rope_freq = freq_[1];
        ca.state_kv = st_kv_[il];
        ca.state_score = st_sc_[il];
        ca.comp_kv = comp_kv_[il];
        ca.comp_ik = comp_ik_[il];
        return ca;
    }

    // Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass): one segment.
    bool attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
        KernelOps* self = this;
        const int row0 = 0;
        return attn_rows(il, 1, &self, &row0, &T, T, dpos_ + il * kPosStride, x, out, stream, err);
    }

    bool attention_rows(int il, int n_segs, LayerOps* const* segs, const int* row0, const int* n, int rows, const int32_t* pos,
                        const float* x, float* out, void* stream, std::string& err) override {
        KernelOps* ops[kMaxRows];
        if (n_segs < 1 || n_segs > kMaxRows || rows < 1 || rows > m_.batch_rows()) {
            err = "deepseek41: a batch window of " + std::to_string(rows) + " rows";
            return false;
        }
        int covered = 0;
        for (int i = 0; i < n_segs; ++i) {
            ops[i] = static_cast<KernelOps*>(segs[i]);
            if (n[i] < 1 || row0[i] != covered || covered + n[i] > rows) {
                err = "deepseek41: window attention segment row range out of bounds";
                return false;
            }
            if (n[i] > ops[i]->staged_T_ || n[i] > kMaxT) {
                err = "deepseek41: window attention called for a window that was not staged";
                return false;
            }
            covered += n[i];
        }
        if (covered != rows) {
            err = "deepseek41: window attention segments do not cover every row";
            return false;
        }
        return attn_rows(il, n_segs, ops, row0, n, rows, pos, x, out, stream, err);
    }

    const int32_t* window_positions(const int32_t* pos, int rows, void* stream) override {
        put_words(pos, sc_->wpos, rows, stream);
        return sc_->wpos;
    }

    void* fixed_extra() const override { return extra_; }

    // Attention of a window's rows on the card's scratch: the projections over every row (each row's bits its own:
    // native_mmvq's columns), each segment's ring, compressor, indexer and sparse attention through its session's
    // state, as its own window of that many rows. `qpos`: the rows' positions on the device.
    bool attn_rows(int il, int n_segs, KernelOps* const* seg, const int* row0, const int* nr, int R, const int32_t* qpos,
                   const float* x, float* out, void* stream, std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        auto W = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *wkv = W("attn_kv.weight"), *kvn = W("attn_kv_a_norm.weight"), *qa = W("attn_q_a.weight"),
                        *qan = W("attn_q_a_norm.weight"), *qb = W("attn_q_b.weight"), *oa = W("attn_output_a.weight"),
                        *ob = W("attn_output_b.weight"), *sk = W("attn_sinks.weight");
        if (!wkv || !kvn || !qa || !qan || !qb || !oa || !ob || !sk) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        cudaStream_t ms = (cudaStream_t) stream;
        const auto failed = [&](const char* what) {
            err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        };
        const auto dpos = [&](int i) { return seg[i]->dpos_ + il * kPosStride; };   // pos, window start, rows, visible rows

        // window latents, beside the query path: one product over every row, each segment's rows into its ring
        kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, R, stream);
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        kernels::native_mmvq(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, R, br_[0]);
        if (n_segs == 1) {
            kv_window(kvraw_, (const float*) kvn->ptr, dpos(0), nr[0], g_.rms_eps, freq_[kind], nullptr,
                      seg[0]->ring_[il], fmt_, br_[0]);
        } else {
            KvWindowBatch kb;
            for (int i = 0; i < n_segs; ++i) {
                kb.ring[i] = seg[i]->ring_[il];
                for (int t = 0; t < nr[i]; ++t) kb.row_seg[row0[i] + t] = (uint8_t) i;
            }
            kv_window_batch(kvraw_, (const float*) kvn->ptr, qpos, R, g_.rms_eps, freq_[kind], kb, fmt_, br_[0]);
        }

        // the compressor and the indexer's head weights read only x: beside the query path as well
        const int ks = ratio ? kv_source(il) : -1;
        const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
        if (compressing || indexing) {
            if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        }
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            for (int i = 0; i < n_segs; ++i) {
                const CompressArgs ca = seg[i]->compress_args(il);
                const float* xs = x + (size_t) row0[i] * kAttnEmbd;
                if (nr[i] > 1) compress_window(ca, xs, dpos(i), nr[i], seg[i]->cws_l_[il], br_[1]);
                else compress(ca, xs, dpos(i), 1, cws_, br_[1]);
            }
        }
        IndexerArgs ia;
        if (indexing) {
            const DevTensor *iqb = W("indexer.attn_q_b.weight"), *ipj = W("indexer.proj.weight");
            if (!iqb || !ipj) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                return false;
            }
            ia.mode = index_mode(il);
            ia.ratio = ratio;
            ia.format = fmt_;
            ia.n_embd = kAttnEmbd;
            ia.n_comp = ctx_ / ratio + 1;   // the buffers' row capacity; only the visible rows are scored
            ia.w_q = (const uint16_t*) iqb->ptr;
            ia.w_proj = (const uint16_t*) ipj->ptr;
            ia.rope_freq = freq_[1];
            ia.cand_ids = cand_;
            ia.cand_n = cand_n_;
        }
        const auto index_seg = [&](int i) {   // the indexer's head weights then its selection share one workspace
            ia.comp_ik = seg[i]->comp_ik_[ks];
            ia.out_ids = ids_ + (size_t) row0[i] * kTopK;
            ia.out_n = idn_ + row0[i];
            indexer_weights(ia, x + (size_t) row0[i] * kAttnEmbd, nr[i], iws_, br_[1]);
        };
        if (indexing) index_seg(0);

        // query path; its latent is also the indexer's input
        QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
        q_latent(xq_, qw, R, qr_, xq2_, stream);
        if (indexing) {
            // the selection waits for the latent, the head weights and the layer's index keys; each later segment's
            // head weights follow the last selection on the same branch (one workspace)
            if (!after(ms, br_[1], br_ev_[2])) return failed("attention branch");
            for (int i = 0; i < n_segs; ++i) {
                if (i > 0) index_seg(i);
                indexer_rank(ia, qr_ + (size_t) row0[i] * kAttnQRank, dpos(i), nr[i], iws_, br_[1]);
            }
        }
        q_heads(qw, R, qpos, rope_[kind], xq2_, q_, stream);
        if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
            return failed("attention branch");
        const int sel = ratio ? kTopK : 0;
        if (n_segs == 1) {
            const int32_t* dp = dpos(0);
            MqaArgs a;
            a.n_tokens = nr[0];
            a.q = q_;
            a.win = seg[0]->ring_[il];
            a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            a.win_cap = kWindowSlots;
            a.win_start = dp + kMaxT;
            a.win_n = dp + 2 * kMaxT;
            if (ratio) {
                a.comp = seg[0]->comp_kv_[kv_source(il)];
                a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                a.sel = ids_;
                a.n_sel = sel;
                a.comp_limit = dp + 3 * kMaxT;
            }
            a.sinks = (const float*) sk->ptr;
            a.pos = dp;
            a.rope = rope_[kind];
            a.out = attn_;
            sparse_mqa(a, mws_, stream);
        } else {
            MqaBatchArgs ba;
            ba.n_rows = R;
            ba.n_segs = n_segs;
            ba.pos_stride = kMaxT;
            ba.win_cap = kWindowSlots;
            ba.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            ba.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            ba.n_sel = sel;
            ba.q = q_;
            ba.sel = ratio ? ids_ : nullptr;
            ba.sinks = (const float*) sk->ptr;
            ba.qpos = qpos;
            ba.rope = rope_[kind];
            ba.out = attn_;
            const int kv_src = ratio ? kv_source(il) : -1;
            for (int i = 0; i < n_segs; ++i) {
                ba.seg[i].win = seg[i]->ring_[il];
                ba.seg[i].comp = ratio ? seg[i]->comp_kv_[kv_src] : nullptr;
                ba.seg[i].dpos = dpos(i);
                for (int t = 0; t < nr[i]; ++t) {
                    ba.row_seg[row0[i] + t] = (uint8_t) i;
                    ba.row_local[row0[i] + t] = (uint8_t) t;
                }
            }
            sparse_mqa_batch(ba, kMaxT, mws_, stream);
        }

        AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
        attn_out(attn_, ow, R, xq_, oa_, out, stream);
        return true;
    }

    /// The expert staging and the card's tier, built on first use.
    bool ensure_tier(std::string& err) {
        if (tier_) return true;
        core::OnDevice here(dev_);
        const int rows = m_.batch_rows();
        const int routed = rows * g_.n_used;   // routed outputs of a batch window: rows x routed experts
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (!sc_->experts) {   // the card's expert staging, once for every session
            CardScratch& c = *sc_;
            for (const ExpertLayer& el : m_.pack().experts) {
                const bool ex = layer_is_exl3(el);
                c.has_exl3 = c.has_exl3 || ex;
                c.has_gguf = c.has_gguf || !ex;
                c.has_v8 = c.has_v8 || el.has_per_expert();
            }
            const size_t plan_bytes = (size_t) (c.has_v8 ? kMaxPlanBuckets : 1) * kPlanSlotBytes;
            size_t scr_bytes = kernels::native_expert_scratch_bytes(routed, g_.n_ff_exp);
            if (c.has_exl3)
                scr_bytes = std::max(scr_bytes, kernels::exl3_expert_scratch_bytes(routed, g_.n_embd, g_.n_ff_exp));
            c.share_g.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
            if ((c.has_gguf && !c.alloc(&c.ex_xq, kernels::native_q8_1_bytes(g_.n_embd, rows))) ||
                (c.has_exl3 && !c.alloc(&c.ex_xf32, (size_t) rows * (size_t) g_.n_embd * sizeof(float))) ||
                !c.alloc(&c.ex_scr, scr_bytes) ||
                !c.alloc((void**) &c.ex_rows, (size_t) routed * g_.n_embd * 4) || !c.alloc(&c.ex_plan, plan_bytes) ||
                !c.alloc(&c.ex_plan2, plan_bytes))
                return oom(err);
            // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
            // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
            // each layer orders their reuse; the other plans travel in a kernel's parameters
            if (!c.host((void**) &c.h_plan, sizeof(ExpertPlan), kMapped) || !c.host((void**) &c.h_ids, kLookupK * 4, kMapped) ||
                !c.host((void**) &c.h_join, 64, kMapped) || cudaHostGetDevicePointer((void**) &c.d_join, c.h_join, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&c.d_plan_host, c.h_plan, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &c.d_ids_host, c.h_ids, 0) != cudaSuccess) {
                err = "deepseek41: cannot allocate the pinned expert staging";
                return false;
            }
            for (int k = 0; k < kLookupK; ++k) c.h_ids[k] = kIdPending;
            *c.h_join = 0;
            c.experts = true;
        }
        ex_xq_ = sc_->ex_xq;
        ex_xf32_ = sc_->ex_xf32;
        ex_scr_ = sc_->ex_scr;
        ex_rows_ = sc_->ex_rows;
        ex_plan_ = sc_->ex_plan;
        ex_plan2_ = sc_->ex_plan2;
        h_plan_ = sc_->h_plan;
        d_plan_host_ = sc_->d_plan_host;
        h_ids_ = sc_->h_ids;
        d_ids_host_ = sc_->d_ids_host;
        h_join_ = sc_->h_join;
        d_join_ = sc_->d_join;
        DsModel::SharedTier& shared = m_.shared_tier(card_);
        if (shared.tier) {   // another session opened this card's tier: the sessions run one at a time over the same rows
            tier_ = shared.tier;
            h_x_ = shared.h_x;
            h_rows_ = shared.h_rows;
            if (cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
                err = "deepseek41: cannot map the expert rows";
                return false;
            }
            return true;
        }
        if (cudaHostAlloc((void**) &h_x_, (size_t) rows * g_.n_embd * 4, kMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_rows_, (size_t) routed * g_.n_embd * 4, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        core::PeerExperts::set_capacity((int64_t) routed);   // a batch window's entries on a second card
        auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
        const prefillp::Dims d = m_.prompt_dims();
        const uint64_t mod_room = d.stq_dq_bytes > 0 ? kStqModuleRoom : kModuleRoom;
        core::ExpertTier::Reserve r;
        // the caches of one full-context conversation grow into the reserve beside the copies (the slots' caches beside it
        // come from the KV pool as they grow, the tier giving its copies way); a prompt borrows the copies; a card of a
        // split counts only its own layers' caches, and the image encoder opens with the first card's tier alone
        r.copies = m_.context_bytes(card_) + mod_room;
        // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
        // caches are small) the largest chunk the context allows
        const uint64_t prompt_room = std::max(m_.context_bytes(card_) + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                              prefillp::workspace_bytes(d, std::min(prefillp::kMaxChunk, ctx_)));
        r.homes = prompt_room + prefillp::ahead_bytes(d) + prefillp::kMargin + mod_room +
                  (card_ == 0 && m_.pack().vision.bytes ? kVisionRoom : 0);
        r.beside_homes = prefillp::workspace_bytes(d, prefillp::kShortChunk) + prefillp::kShortMargin;
        r.modules = mod_room;
        // the tier is opened once, in the start's plan, which reads its experts in the start's pass
        core::LoadPlan* reads = m_.planning();
        if (reads == nullptr) {
            err = "deepseek41: the expert tier opens only while the model starts";
            return false;
        }
        if (!t->open(r, h_rows_, *reads, err)) return false;
        tier_ = t;
        shared = {std::move(t), h_x_, h_rows_};
        return true;
    }

    core::ExpertTier* expert_tier(std::string& err) override { return ensure_tier(err) ? tier_.get() : nullptr; }

    // Kernels write the mapped activation and ids: no copy-engine job queues behind the copies of experts.
    void stage_rows(int T, const float* x, void* stream) override {
        copy_rows(x, d_x_host_, T * g_.n_embd, stream);
        if (ex_xq_) kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
        if (ex_xf32_) kernels::exl3_copy_rows(x, (float*) ex_xf32_, (int64_t) T * g_.n_embd, stream);
    }

    void stage_ids(int T, const int32_t* ids, void* stream) override {
        copy_words(ids, d_ids_host_, T * g_.n_used, stream);   // after the rows: the host goes on once all of them landed
    }

    bool routed_experts(int il, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                        std::string& err) override {
        if (!ensure_tier(err)) return false;
        stage_rows(1, x, stream);
        stage_ids(1, ids, stream);
        return routed_experts_staged(il, x, ids, w, out, stream, err);
    }

    bool routed_experts_staged(int il, const float*, const int32_t*, const float* w, float* out, void* stream,
                               std::string& err) override {
        return routed_run(il, w, out, nullptr, stream, err);
    }

    bool routed_and_shared_staged(int il, const float*, const int32_t*, const float* w, float* out, float* shared_out,
                                  void* stream, std::string& err) override {
        return routed_run(il, w, out, shared_out, stream, err);
    }

    // The routed experts of a window. The tier is asked once per distinct expert of the window; each card runs what it holds
    // over every row that routed to it, the CPU does the same for the rest.
    bool routed_shared_window(int il, int T, const float* w, float* out, float* shared_out, void* stream,
                              std::string& err) override {
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int K = g_.n_used;
        if (T > m_.batch_rows() || T * K > kLookupK) {
            err = "deepseek41: decode window exceeds expert lookup capacity";
            return false;
        }
        const int n = g_.n_embd;
        const bool per_expert = el.has_per_expert();
        const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
        const kernels::NativeExpertLayout L =
            per_expert ? kernels::NativeExpertLayout{} : kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
        if (!per_expert && L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        // Submit pending copies before arming the next share.
        core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
        if (per_expert && peer) {
            err = "deepseek41: v8 per-expert layers require --gpu-mode split or single GPU";
            return false;
        }
        PeerArm armed;
        if (peer && !peer->prepare_for_copy_pump(err)) return false;
        tier_->pump(tl, 0);   // retire finished promotions before lookup; new copies start behind the layer's sum
        if (peer) {
            kernels::NativeExpertLayout limited = L;
            limited.swiglu_limit = g_.clamp_exp[(size_t) il];
            if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
            armed.peer = peer;
        }
        await_ids(st, T * K);
        // the window's distinct experts, each with its entries in row order (start: the entries' ranges, CSR)
        int32_t uniq[core::ExpertTier::kMaxK];
        int nu = 0;
        int uidx[kLookupK];   // [t * K + k] -> index in uniq
        int start[core::ExpertTier::kMaxK + 1] = {}, tok[kLookupK], row[kLookupK];
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[t * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) uniq[nu++] = e;
                uidx[t * K + k] = u;
                if (e != -1) ++start[u + 1];   // --route-tail-skip dropped it: no rows (a token may drop several)
            }
        for (int u = 0; u < nu; ++u) start[u + 1] += start[u];
        {
            int fill[core::ExpertTier::kMaxK];
            std::copy(start, start + nu, fill);
            for (int r = 0; r < T * K; ++r) {
                if (h_ids_[r] == -1) continue;
                const int j = fill[uidx[r]]++;
                tok[j] = r / K;
                row[j] = r;
            }
        }
        core::ExpertTier::Lookup lk;
        if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
        const int n_fetched = tier_->fetch_rows(tl, lk, start);
        // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
        // experts it fetched over its own link are planned beside the ones it holds
        if (peer) {
            int32_t kind[kLookupK] = {};
            for (int r = 0; r < T * K; ++r) kind[r] = !lk.peer[uidx[r]] ? 0 : lk.fetched[uidx[r]] ? 3 : 2;
            if (!peer->raise(tl, h_ids_, kind, err)) return false;
        }
        // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
        // the experts still being read from the file follow it
        bool cpu = false, reading = false, on_peer = false;
        for (int i = 0; i < nu; ++i) {
            cpu = cpu || (!lk.dev[i] && !lk.peer[i] && !lk.reading[i] && !lk.dropped[i]);
            reading = reading || lk.reading[i];
            on_peer = on_peer || lk.peer[i];
        }
        core::JoinWord jw;
        CpuJoin join;
        if (cpu) {
            tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_);
            join.tier = tier_.get();
        }

        // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed
        const auto gpu_share_L = [&](const kernels::NativeExpertLayout& lay, const WindowPlan& pl, void* dev_plan, int ng,
                                     int ne) {
            put_words(&pl, dev_plan, (int) (sizeof(WindowPlan) / 4), stream);
            WindowPlan* dp = (WindowPlan*) dev_plan;
            kernels::native_expert_grouped_clamped(lay, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                   dp->tok, ng, ne, act_buf, ex_scr_, ex_rows_, stream);
        };
        // Bundled v8 EXL3/PAIR1 dispatch: one compact put_words upload + one exl3_in/mid/out pass across all rates.
        const auto dispatch_v8_exl3 = [&](bool fetched, void* dev_plan_base) -> bool {
            unsigned long long ptr[core::ExpertTier::kMaxK];
            int32_t gstart[core::ExpertTier::kMaxK + 1];
            int32_t dst[kLookupK], tok_i[kLookupK];
            uint32_t vec_off[core::ExpertTier::kMaxK], dn_off[core::ExpertTier::kMaxK];
            int gu_t_of[core::ExpertTier::kMaxK], d_t_of[core::ExpertTier::kMaxK];
            size_t up_off_of[core::ExpertTier::kMaxK];
            const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, g_.n_ff_exp);
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                const int gt = el.gu_type_of(uniq[i]), dt = el.d_type_of(uniq[i]);
                const kernels::NativeExpertLayout lb = kernels::exl3_expert_layout(gt, dt, n, g_.n_ff_exp);
                ptr[ng] = (unsigned long long) lk.dev[i];
                gstart[ng] = ne;
                vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                dn_off[ng] = (uint32_t) lb.down_off;
                gu_t_of[ng] = gt;
                d_t_of[ng] = dt;
                up_off_of[ng] = lb.up_off;
                for (int j = start[i]; j < start[i + 1]; ++j) {
                    dst[ne] = row[j];
                    tok_i[ne] = tok[j];
                    ++ne;
                }
                ++ng;
            }
            if (ng == 0) return true;
            gstart[ng] = ne;
            int32_t gu_idx[core::ExpertTier::kMaxK], d_idx[core::ExpertTier::kMaxK];
            constexpr int kMaxRateBuckets = 32;
            kernels::Exl3RateBucket gu_b[kMaxRateBuckets], d_b[kMaxRateBuckets];
            int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
            bool gdone[core::ExpertTier::kMaxK] = {}, ddone[core::ExpertTier::kMaxK] = {};
            for (int g0 = 0; g0 < ng; ++g0) {
                if (!gdone[g0]) {
                    if (n_gu >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ gate/up rates in decode window";
                        return false;
                    }
                    const int t = gu_t_of[g0];
                    const int off = gpos;
                    for (int g = g0; g < ng; ++g)
                        if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                    gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                }
                if (!ddone[g0]) {
                    if (n_d >= kMaxRateBuckets) {
                        err = "deepseek41: too many distinct STQ down rates in decode window";
                        return false;
                    }
                    const int t = d_t_of[g0];
                    const int off = dpos;
                    for (int g = g0; g < ng; ++g)
                        if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                    d_b[n_d++] = {t, off, dpos - off, 0};
                }
            }
            // Pack only active words: [ptr(2*ng) | start(ng+1) | ng(1) | dst(ne) | tok(ne) | vec(ng) | dn(ng) | gui(ng) | di(ng)]
            constexpr size_t kMaxV8Words = 7 * core::ExpertTier::kMaxK + 2 * kLookupK + 4;
            static_assert(kMaxV8Words * 4 <= (size_t) kMaxPlanBuckets * kPlanSlotBytes, "packed v8 plan fits ex_plan");
            uint32_t words[kMaxV8Words];
            const int off_start = 2 * ng;
            const int off_ng = off_start + ng + 1;
            const int off_dst = off_ng + 1;
            const int off_tok = off_dst + ne;
            const int off_vec = off_tok + ne;
            const int off_dn = off_vec + ng;
            const int off_gui = off_dn + ng;
            const int off_di = off_gui + ng;
            const int total_words = off_di + ng;
            std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
            std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
            words[off_ng] = (uint32_t) ng;
            std::memcpy(words + off_dst, dst, (size_t) ne * 4);
            std::memcpy(words + off_tok, tok_i, (size_t) ne * 4);
            std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
            std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
            std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
            std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
            put_words(words, dev_plan_base, total_words, stream);
            auto* dp = (uint32_t*) dev_plan_base;
            kernels::exl3_expert_grouped_v8(n, g_.n_ff_exp, (const unsigned long long*) dp,
                                            (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                            (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                            dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                            (const int32_t*) (dp + off_di), d_b, n_d, ne, (const float*) act_buf,
                                            ex_scr_, ex_rows_, stream, g_.clamp_exp[(size_t) il]);
            return true;
        };
        const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) -> bool {
            if (layer_is_exl3(el)) return dispatch_v8_exl3(fetched, dev_plan_base);
            bool done[core::ExpertTier::kMaxK] = {};
            int bucket = 0;
            for (int i0 = 0; i0 < nu; ++i0) {
                if (done[i0] || !lk.dev[i0] || lk.fetched[i0] != fetched) continue;
                const int gu_t = el.gu_type_of(uniq[i0]), d_t = el.d_type_of(uniq[i0]);
                WindowPlan pl{};
                int ng = 0, ne = 0;
                for (int i = i0; i < nu; ++i) {
                    if (done[i] || !lk.dev[i] || lk.fetched[i] != fetched) continue;
                    if (el.gu_type_of(uniq[i]) != gu_t || el.d_type_of(uniq[i]) != d_t) continue;
                    done[i] = true;
                    pl.ptr[ng] = (unsigned long long) lk.dev[i];
                    pl.start[ng] = ne;
                    for (int j = start[i]; j < start[i + 1]; ++j) {
                        pl.dst[ne] = row[j];
                        pl.tok[ne] = tok[j];
                        ++ne;
                    }
                    ++ng;
                }
                pl.start[ng] = ne;
                pl.ng[0] = ng;
                if (bucket > 0 && bucket % kMaxPlanBuckets == 0) cudaStreamSynchronize(st);
                void* slot_dev = (uint8_t*) dev_plan_base + (size_t) (bucket % kMaxPlanBuckets) * kPlanSlotBytes;
                const kernels::NativeExpertLayout lb = kernels::native_expert_layout(gu_t, d_t, n, g_.n_ff_exp);
                gpu_share_L(lb, pl, slot_dev, ng, ne);
                ++bucket;
            }
            return true;
        };
        if (per_expert) {
            if (!dispatch_v8(false, ex_plan_)) {
                if (n_fetched) tier_->release_fetch(st);
                return false;
            }
            if (n_fetched) {
                tier_->await_fetch(st);
                const bool ok = dispatch_v8(true, ex_plan2_);
                tier_->release_fetch(st);
                if (!ok) return false;
            }
        } else {
            const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
                int ng = 0, ne = 0;
                for (int i = 0; i < nu; ++i) {
                    if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                    pl.ptr[ng] = (unsigned long long) lk.dev[i];
                    pl.start[ng] = ne;
                    for (int j = start[i]; j < start[i + 1]; ++j) {
                        pl.dst[ne] = row[j];
                        pl.tok[ne] = tok[j];
                        ++ne;
                    }
                    ++ng;
                }
                pl.start[ng] = ne;
                pl.ng[0] = ng;
                entries = ne;
                return ng;
            };
            WindowPlan plan;
            int entries = 0;
            const int nhits = make_plan(plan, false, entries);
            if (nhits) gpu_share_L(L, plan, ex_plan_, nhits, entries);
            if (n_fetched) {
                const int ng = make_plan(plan, true, entries);
                tier_->await_fetch(st);
                gpu_share_L(L, plan, ex_plan2_, ng, entries);
                tier_->release_fetch(st);
            }
        }
        // the second card's fetched experts run once their copies land, long after these launches
        if (peer && !peer->run_fetched(err)) return false;
        // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
        // launch and the next layer's are off the path from the last rows to the sum
        WindowRowPtrs rp{};
        for (int r = 0; r < T * K; ++r)
            rp.p[r] = lk.dev[uidx[r]] ? ex_rows_ + (size_t) r * n : lk.dropped[uidx[r]] ? tier_->zero_row() : d_rows_ + (size_t) r * n;
        if (cpu || reading || on_peer) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
        // the CPU's share ran while the GPU works; its rows land in their rows
        if (cpu) join.now();
        if (reading) {
            if (!tier_->await_reads(err)) return false;
            tier_->start_cpu_rows(tl, h_x_, lk, start, tok, row, h_rows_, /*reading=*/true);
            join.tier = tier_.get();
            join.now();
        }
        if (cpu || reading) tier_->promote(tl, lk);
        if (peer && !peer->finish(nullptr, err)) return false;
        jw.raise();
        tier_->mark_gap(st);   // the promotions' copies start behind the sum, overlapping the next layer's attention/head
        tier_->pump(-1, 2 + T);
        for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
        sc_->ids_read = false;
        return true;
    }

    // Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
    // A launch that failed never writes them.
    void await_ids(cudaStream_t st, int n_ids) {
        if (sc_->ids_read) {   // a layer that failed left its ids behind
            core::window_sync::host_sync(st);
            return;
        }
        sc_->ids_read = true;
        (void) cudaStreamQuery(st);   // submit the publish before polling its host word
        constexpr int kSpins = 1 << 22;
        const volatile int32_t* ids = h_ids_;
        {   // the spin counts as the window's gpu_wait; the fallback sync below times itself
            core::window_sync::HostSpin spin;
            for (int s = 0; s < kSpins; ++s) {
                bool all = true;
                for (int k = 0; k < n_ids; ++k) all = all && ids[k] != kIdPending;
                if (all) {
                    std::atomic_thread_fence(std::memory_order_acquire);
                    return;
                }
                platform::cpu_relax();
            }
        }
        core::window_sync::host_sync(st);
    }

    // With `shared_out` set, the head has queued the shared expert, and the weighted sum adds its result.
    bool routed_run(int il, const float* w, float* out, float* shared_out, void* stream,
                    std::string& err) {
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int K = g_.n_used;
        if (K > kMaxK) {
            err = "deepseek41: routed expert count exceeds single-token decode capacity";
            return false;
        }
        const bool per_expert = el.has_per_expert();
        const void* act_buf = layer_is_exl3(el) ? ex_xf32_ : ex_xq_;
        const kernels::NativeExpertLayout L =
            per_expert ? kernels::NativeExpertLayout{}
                       : kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (!per_expert && L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        // Submit pending copies before arming the next share.
        core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
        if (per_expert && peer) {
            err = "deepseek41: v8 per-expert layers require --gpu-mode split or single GPU";
            return false;
        }
        PeerArm armed;
        if (peer && !peer->prepare_for_copy_pump(err)) return false;
        tier_->pump(tl, 0);
        if (peer) {
            kernels::NativeExpertLayout limited = L;
            limited.swiglu_limit = g_.clamp_exp[(size_t) il];
            if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
            armed.peer = peer;
        }
        if (shared_out) await_ids(st, K);
        else core::window_sync::host_sync(st);
        core::ExpertTier::Lookup lk;
        if (!tier_->lookup(tl, h_ids_, K, lk, err)) return false;
        const int n_fetched = tier_->fetch(tl, lk);
        // the second card's plan first: its share waits for it, and its rows are the last of the two cards' to land; the
        // experts it fetched over its own link are planned beside the ones it holds
        if (peer) {
            int32_t kind[kLookupK] = {};
            for (int k = 0; k < K; ++k) kind[k] = !lk.peer[k] ? 0 : lk.fetched[k] ? 3 : 2;
            if (!peer->raise(tl, lk.experts, kind, err)) return false;
        }
        // then the CPU's share: it takes longest, and the pool's workers run it while the main card's share launches;
        // the experts still being read from the file follow it
        bool cpu = false, reading = false, on_peer = false;
        for (int k = 0; k < K; ++k) {
            cpu = cpu || (!lk.dev[k] && !lk.peer[k] && !lk.reading[k] && !lk.dropped[k]);
            reading = reading || lk.reading[k];
            on_peer = on_peer || lk.peer[k];
        }
        core::JoinWord jw;
        CpuJoin join;
        if (cpu) {
            tier_->start_cpu(tl, h_x_, lk, h_rows_);
            join.tier = tier_.get();
        }

        // the GPU's share: the experts the VRAM tier holds, one group each, writing the row of their router index; the
        // fetched ones in a second plan, once their copies landed, so the hits and the shared expert do not wait for them
        if (per_expert) {
            const auto dispatch_v8 = [&](bool fetched, void* dev_plan_base) {
                if (layer_is_exl3(el)) {
                    unsigned long long ptr[kMaxK];
                    int32_t gstart[kMaxK + 1], dst[kMaxK], tok_i[kMaxK];
                    uint32_t vec_off[kMaxK], dn_off[kMaxK];
                    int gu_t_of[kMaxK], d_t_of[kMaxK];
                    size_t up_off_of[kMaxK];
                    const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(g_.n_embd, g_.n_ff_exp);
                    int ng = 0;
                    for (int k = 0; k < K; ++k) {
                        if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                        const int gt = el.gu_type_of(lk.experts[k]), dt = el.d_type_of(lk.experts[k]);
                        const kernels::NativeExpertLayout lb =
                            kernels::exl3_expert_layout(gt, dt, g_.n_embd, g_.n_ff_exp);
                        ptr[ng] = (unsigned long long) lk.dev[k];
                        gstart[ng] = ng;
                        dst[ng] = k;
                        tok_i[ng] = 0;
                        vec_off[ng] = (uint32_t) (lb.bytes - vec_bytes);
                        dn_off[ng] = (uint32_t) lb.down_off;
                        gu_t_of[ng] = gt;
                        d_t_of[ng] = dt;
                        up_off_of[ng] = lb.up_off;
                        ++ng;
                    }
                    if (ng == 0) return;
                    gstart[ng] = ng;
                    int32_t gu_idx[kMaxK], d_idx[kMaxK];
                    kernels::Exl3RateBucket gu_b[kMaxK], d_b[kMaxK];
                    int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                    bool gdone[kMaxK] = {}, ddone[kMaxK] = {};
                    for (int g0 = 0; g0 < ng; ++g0) {
                        if (!gdone[g0]) {
                            const int t = gu_t_of[g0], off = gpos;
                            for (int g = g0; g < ng; ++g)
                                if (!gdone[g] && gu_t_of[g] == t) { gdone[g] = true; gu_idx[gpos++] = g; }
                            gu_b[n_gu++] = {t, off, gpos - off, up_off_of[g0]};
                        }
                        if (!ddone[g0]) {
                            const int t = d_t_of[g0], off = dpos;
                            for (int g = g0; g < ng; ++g)
                                if (!ddone[g] && d_t_of[g] == t) { ddone[g] = true; d_idx[dpos++] = g; }
                            d_b[n_d++] = {t, off, dpos - off, 0};
                        }
                    }
                    uint32_t words[9 * kMaxK + 4];
                    const int off_start = 2 * ng;
                    const int off_ng = off_start + ng + 1;
                    const int off_dst = off_ng + 1;
                    const int off_tok = off_dst + ng;
                    const int off_vec = off_tok + ng;
                    const int off_dn = off_vec + ng;
                    const int off_gui = off_dn + ng;
                    const int off_di = off_gui + ng;
                    const int total_words = off_di + ng;
                    std::memcpy(words, ptr, (size_t) ng * sizeof(unsigned long long));
                    std::memcpy(words + off_start, gstart, (size_t) (ng + 1) * 4);
                    words[off_ng] = (uint32_t) ng;
                    std::memcpy(words + off_dst, dst, (size_t) ng * 4);
                    std::memcpy(words + off_tok, tok_i, (size_t) ng * 4);
                    std::memcpy(words + off_vec, vec_off, (size_t) ng * 4);
                    std::memcpy(words + off_dn, dn_off, (size_t) ng * 4);
                    std::memcpy(words + off_gui, gu_idx, (size_t) ng * 4);
                    std::memcpy(words + off_di, d_idx, (size_t) ng * 4);
                    put_words(words, dev_plan_base, total_words, stream);
                    auto* dp = (uint32_t*) dev_plan_base;
                    kernels::exl3_expert_grouped_v8(g_.n_embd, g_.n_ff_exp, (const unsigned long long*) dp,
                                                    (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                    (const int32_t*) (dp + off_dst), (const int32_t*) (dp + off_tok),
                                                    dp + off_vec, dp + off_dn, (const int32_t*) (dp + off_gui), gu_b,
                                                    n_gu, (const int32_t*) (dp + off_di), d_b, n_d, ng,
                                                    (const float*) act_buf, ex_scr_, ex_rows_, stream,
                                                    g_.clamp_exp[(size_t) il]);
                    return;
                }
                bool done[kMaxK] = {};
                int bucket = 0;
                for (int k0 = 0; k0 < K; ++k0) {
                    if (done[k0] || !lk.dev[k0] || lk.fetched[k0] != fetched) continue;
                    const int gu_t = el.gu_type_of(lk.experts[k0]), d_t = el.d_type_of(lk.experts[k0]);
                    ExpertPlan pl{};
                    int m = 0;
                    for (int k = k0; k < K; ++k) {
                        if (done[k] || !lk.dev[k] || lk.fetched[k] != fetched) continue;
                        if (el.gu_type_of(lk.experts[k]) != gu_t || el.d_type_of(lk.experts[k]) != d_t) continue;
                        done[k] = true;
                        pl.ptr[m] = (unsigned long long) lk.dev[k];
                        pl.start[m] = m;
                        pl.dst[m] = k;
                        pl.tok[m] = 0;
                        ++m;
                    }
                    pl.start[m] = m;
                    pl.ng[0] = m;
                    void* slot_dev = (uint8_t*) dev_plan_base + (size_t) bucket * kPlanSlotBytes;
                    put_words(&pl, slot_dev, (int) (sizeof(ExpertPlan) / 4), stream);
                    ExpertPlan* dp = (ExpertPlan*) slot_dev;
                    const kernels::NativeExpertLayout lb =
                        kernels::native_expert_layout(gu_t, d_t, g_.n_embd, g_.n_ff_exp);
                    kernels::native_expert_grouped_clamped(lb, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng,
                                                           dp->dst, dp->tok, m, m, act_buf, ex_scr_, ex_rows_, stream);
                    ++bucket;
                }
            };
            dispatch_v8(false, ex_plan_);
            if (n_fetched) {
                tier_->await_fetch(st);
                dispatch_v8(true, ex_plan2_);
                tier_->release_fetch(st);
            }
        } else {
            const auto make_plan = [&](ExpertPlan& pl, bool fetched) {
                int m = 0;
                for (int k = 0; k < K; ++k) {
                    if (!lk.dev[k] || lk.fetched[k] != fetched) continue;
                    pl.ptr[m] = (unsigned long long) lk.dev[k];
                    pl.start[m] = m;
                    pl.dst[m] = k;
                    pl.tok[m] = 0;
                    ++m;
                }
                pl.start[m] = m;
                pl.ng[0] = m;
                return m;
            };
            const int nhits = make_plan(*h_plan_, false);
            const auto gpu_share = [&] {
                copy_words(d_plan_host_, ex_plan_, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) ex_plan_;
                kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                       dp->tok, nhits, nhits, act_buf, ex_scr_, ex_rows_, stream);
            };
            if (shared_out && nhits) {
                cudaGraphExec_t& exec = sc_->share_g[(size_t) il * (kMaxK + 1) + (size_t) nhits];
                if (!exec) {
                    cudaGraph_t g = nullptr;
                    if (cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
                        err = "deepseek41: cannot capture a layer's experts";
                        return false;
                    }
                    gpu_share();
                    const cudaError_t ce = cudaStreamEndCapture(st, &g);
                    const cudaError_t ci = ce == cudaSuccess ? cudaGraphInstantiateWithFlags(&exec, g, 0) : ce;
                    if (g) cudaGraphDestroy(g);
                    if (ci != cudaSuccess) {
                        err = std::string("deepseek41: capturing a layer's experts: ") + cudaGetErrorString(ci);
                        return false;
                    }
                }
                if (core::window_sync::timed_graph_launch(exec, st) != cudaSuccess) {
                    err = "deepseek41: launching a layer's experts failed";
                    return false;
                }
            } else if (!shared_out && nhits) {
                gpu_share();
            }
            if (n_fetched) {
                ExpertPlan plan2;
                make_plan(plan2, true);
                tier_->await_fetch(st);
                put_words(&plan2, ex_plan2_, (int) (sizeof(ExpertPlan) / 4), stream);
                ExpertPlan* dp = (ExpertPlan*) ex_plan2_;
                kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst,
                                                       dp->tok, n_fetched, n_fetched, act_buf, ex_scr_, ex_rows_, stream);
                tier_->release_fetch(st);
            }
        }
        // the second card's fetched experts run once their copies land, long after these launches
        if (peer && !peer->run_fetched(err)) return false;
        // the sum goes out now, behind the word the host writes once the CPU's and the second card's rows landed: its
        // launch and the next layer's are off the path from the last rows to the sum
        RowPtrs rp{};
        for (int k = 0; k < K; ++k)
            rp.p[k] = lk.dev[k] ? ex_rows_ + (size_t) k * g_.n_embd : lk.dropped[k] ? tier_->zero_row() : d_rows_ + (size_t) k * g_.n_embd;
        if (cpu || reading || on_peer) {
            jw.word = h_join_;
            jw.value = ++sc_->join_seq;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_row_ptrs(rp, w, K, g_.n_embd, out, stream, shared_out);
        // the CPU's share ran while the GPU works; its rows land in the router index's row
        if (cpu) join.now();
        if (reading) {
            if (!tier_->await_reads(err)) return false;
            tier_->start_cpu(tl, h_x_, lk, h_rows_, /*reading=*/true);
            join.tier = tier_.get();
            join.now();
        }
        if (cpu || reading) tier_->promote(tl, lk);
        if (peer && !peer->finish(nullptr, err)) return false;
        jw.raise();
        tier_->mark_gap(st);
        tier_->pump(-1, 3);
        for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
        sc_->ids_read = false;
        return true;
    }
    bool shared_expert(int il, const float* x, float* out, void* stream, std::string& err) override {
        return shared_impl(il, 1, x, out, stream, err);
    }
    bool shared_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
        auto W = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *gt = W("ffn_gate_shexp.weight"), *up = W("ffn_up_shexp.weight"), *dn = W("ffn_down_shexp.weight");
        if (!gt || !up || !dn) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
            return false;
        }
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        kernels::native_quantize_q8_1(x, sh_q1_, kAttnEmbd, T, stream);
        kernels::native_mmvq(gt->type, gt->ptr, sh_q1_, sh_g_, kAttnEmbd, nf, T, stream);
        kernels::native_mmvq(up->type, up->ptr, sh_q1_, sh_u_, kAttnEmbd, nf, T, stream);
        kernels::swiglu_clamped(sh_g_, sh_u_, g_.clamp_shexp[(size_t) il], sh_h_, 1, nf * T, nf * T, stream);
        kernels::native_quantize_q8_1(sh_h_, sh_q2_, nf, T, stream);
        kernels::native_mmvq(dn->type, dn->ptr, sh_q2_, out, nf, kAttnEmbd, T, stream);
        return true;
    }

private:
    /// The rows layer `il`'s caches hold for `positions` positions.
    int64_t rows_of(int il, int64_t positions) const { return (int64_t) ctxp::cache_rows(positions, g_.compress_ratio[(size_t) il]); }
    /// What `to` queues from now on runs after what `from` has queued so far (a branch's fork or join).
    static bool after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev) {
        return cudaEventRecord(ev, from) == cudaSuccess && cudaStreamWaitEvent(to, ev, 0) == cudaSuccess;
    }
    // the card's decode indexer workspace, one for every session (DsModel::decode_iws)
    bool shared_iws(size_t bytes) {
        std::shared_ptr<void>& w = m_.decode_iws(card_);
        if (!w) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
            cudaMemset(v, 0, bytes);
            const int dev = dev_;
            w = std::shared_ptr<void>(v, [dev](void* q) {
                core::OnDevice here(dev);
                cudaFree(q);
            });
        }
        iws_hold_ = w;
        iws_ = w.get();
        return true;
    }
    bool alloc(void** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        allocs_.push_back(v);
        *p = v;
        return true;
    }
    static bool oom(std::string& err) {
        err = "out of device memory for the attention state";
        return false;
    }

    const DsModel& m_;
    const int card_, dev_;      // the card this instance runs, and its CUDA device (0 and the main device with one card)
    const int tier_lo_;         // the global layer its tier's layer 0 covers: a call's tier index is il - tier_lo_
    const Geometry& g_;
    std::unique_ptr<AttnBatch> batch_;
    std::vector<void*> allocs_;
    std::vector<uint8_t*> ring_, comp_kv_, comp_ik_;
    std::vector<uint64_t> host_from_;  // [layer] the first byte of its latents in pinned RAM (--kv-resident), else UINT64_MAX
    uint64_t stage_bytes_ = 0;         // the largest cache with rows in RAM: the range of a prompt's copy of one
    std::vector<core::PooledKv> pk_;   // [layer] a kv-source layer's comp_kv_ and comp_ik_, counted in rows
    core::PooledKv fixed_;             // the conversation's rings, compressor state and positions (and the session's add_fixed)
    std::shared_ptr<CardScratch> sc_;  // the card's scratch every session's ops share
    void* extra_ = nullptr;            // the session's own bytes of fixed_ (make_kernel_ops' extra_fixed)
    int64_t backed_positions_ = 0;
    bool pool_short_ = false;          // the last ensure_positions found the KV pool short
    bool lent_here_ = false;   // ensure_positions lent the tier's slots; stage_token takes back what is left
    int ctx_ = 0;
    CacheFormat fmt_ = CacheFormat::Fp8;   // the caches' rows (--kv)
    uint64_t lat_b_ = 0, idx_b_ = 0;       // a compressed row's and an index key's bytes
    std::vector<float*> st_kv_, st_sc_;
    float* freq_[2] = {nullptr, nullptr};
    RopeTable rope_[2];
    // the attention's branches beside the query path: the window latent then the selection; the compressor and the
    // indexer's head weights
    cudaStream_t br_[2] = {nullptr, nullptr};
    cudaEvent_t br_ev_[6] = {};
    void *xq_ = nullptr, *xq2_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    std::shared_ptr<void> iws_hold_;   // the card's shared workspace iws_ points into
    float *kvraw_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr, *mws_ = nullptr;
    void *ex_plan_ = nullptr, *d_plan_host_ = nullptr, *ex_xq_ = nullptr, *ex_xf32_ = nullptr, *ex_scr_ = nullptr;
    void* ex_plan2_ = nullptr;
    float* ex_rows_ = nullptr;
    ExpertPlan* h_plan_ = nullptr;
    float *h_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *d_x_host_ = nullptr;
    int32_t *h_ids_ = nullptr, *h_pos_ = nullptr, *d_ids_host_ = nullptr;
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr;   // the word a layer's weighted sum waits for (mapped)
    int64_t staged_pos_ = -1;
    std::shared_ptr<core::ExpertTier> tier_;
    static constexpr int kMaxK = 8;                 // routed experts of a token
    float *sh_g_ = nullptr, *sh_u_ = nullptr, *sh_h_ = nullptr;
    void *sh_q1_ = nullptr, *sh_q2_ = nullptr;
    static constexpr int kPosStride = 4 * kMaxT;   // per layer: pos, window start, window rows, visible compressed rows
    std::vector<void*> cws_l_;                      // [layer] compressor workspace of a window, kept until its commit
    int staged_T_ = 1;
    int win_n_ = 0;
    int64_t win_pos0_ = 0;
    int32_t *dpos_ = nullptr, *ids_ = nullptr, *idn_ = nullptr, *cand_ = nullptr, *cand_n_ = nullptr;
};

}  // namespace

std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card, uint64_t extra_fixed) {
    auto o = std::make_unique<KernelOps>(model, card);
    if (!o->init(extra_fixed, err)) return nullptr;
    return o;
}

}  // namespace basalt::models::deepseek41
