// src/models/deepseek41/session.cpp - the DeepSeek-V4.1 layer loop for one token at a time.
//
// Per layer: Engram (on its layers), hyper-connection mixes and collapse, attention, expansion, the FFN's mixes and
// collapse, router, routed and shared experts, expansion. Prefill runs the same path token by token.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/session.hpp"
#include "basalt/ggml/ggml.h"

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/context_policy.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/loop_adapter.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"

namespace basalt::models::deepseek41 {
namespace {
constexpr int kLendTierTokens = 4096;   // a prompt this long reads without the VRAM tier, in larger chunks
constexpr int kStepTailTokens = 48;     // a short prompt/tail below this runs decode windows beside the tier instead of lending it

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

constexpr int kMaxWindow = kMaxT;   // rows one session's decode window verifies
constexpr int kBatchRows = kMaxRows;   // rows of a batch window: the sessions' windows side by side

// The window rows every session's windows share on one card (DsModel::window_rows): windows run one at a time, each to
// its end, so the layers' rows, the router's and the head's live once a card, sized for a batch window, and a session
// keeps only what lives with its conversation (its logits and drafter rows: fixed regions of the pool).
struct WindowRows {
    int dev = 0;
    std::vector<void*> dev_allocs, host_allocs;
    float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
          *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
          *rlogits = nullptr, *rw = nullptr, *blogits = nullptr, *lp_buf = nullptr,
          *loop_anchor = nullptr, *loop_prev = nullptr, *loop_anchor_pre = nullptr, *loop_entry_sc = nullptr;
    int32_t *ids = nullptr, *am_dev = nullptr;
    void *am_ws = nullptr, *q8 = nullptr;
    std::vector<float*> ekv;
    std::vector<void*> eq8;
    // host, on the first card's: the split hand-off's staging and the drafter's feature rows on their way to it
    float *h_handoff = nullptr, *h_coef = nullptr, *h_feat = nullptr, *h_dfeat = nullptr;
    ~WindowRows() {
        core::OnDevice here(dev);
        for (void* p : dev_allocs) cudaFree(p);
        for (void* p : host_allocs) cudaFreeHost(p);
    }
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        dev_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool host(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMallocHost(&v, count * sizeof(*p)) != cudaSuccess) return false;
        host_allocs.push_back(v);
        p = (P*) v;
        return true;
    }
};

class Session final : public model::BatchSession {
public:
    explicit Session(DsModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            if (drafter_ && c == drafter_card_ && stream_) drafter_->after_staging(stream_);
            if (stream_) cudaStreamSynchronize(stream_);
            if (mix_st_) cudaStreamSynchronize(mix_st_);
            if (eng_st_) cudaStreamSynchronize(eng_st_);
            if (row_st_) cudaStreamSynchronize(row_st_);
        }
        set_card(0);
        for (auto& reads : eread_)   // reads still out land in eraw_ before it goes
            for (ngram::PleReader::Ticket& t : reads) finish_read(t);
        vis_.reset();
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        prefill_.reset();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            op_[(size_t) c].reset();
        }
        for (int c = 0; c < nc_; ++c) free_card(c);
        for (float* h : erow_h_) cudaFreeHost(h);
        if (h_next_) cudaFreeHost(h_next_);
        if (h_emb4_) cudaFreeHost(h_emb4_);
        if (h_drawn_) cudaFreeHost(h_drawn_);
    }

    // One card's streams, graphs and buffers, freed with that card current: a graph belongs to the context of the
    // card whose layer it replays, and a buffer to the device it was allocated on.
    void free_card(int c) {
        set_card(c);
        for (void* p : allocs_) cudaFree(p);
        allocs_.clear();
        for (cudaGraphExec_t e : head_g_)
            if (e) cudaGraphExecDestroy(e);
        head_g_.clear();
        for (cudaGraphExec_t e : tail_g_)
            if (e) cudaGraphExecDestroy(e);
        tail_g_.clear();
        if (c == head_) {
            for (cudaGraphExec_t e : loop_head_g_)
                if (e) cudaGraphExecDestroy(e);
            loop_head_g_.clear();
            for (cudaGraphExec_t e : loop_tail_g_)
                if (e) cudaGraphExecDestroy(e);
            loop_tail_g_.clear();
        }
        for (cudaEvent_t e : mix_ev_)
            if (e) cudaEventDestroy(e);
        if (mix_st_) cudaStreamDestroy(mix_st_);
        for (cudaEvent_t& e : eng_ev_)
            if (e) cudaEventDestroy(e);
        eng_ev_.clear();
        if (eng_go_) cudaEventDestroy(eng_go_);
        if (eng_st_) cudaStreamDestroy(eng_st_);
        if (feat_ev_) cudaEventDestroy(feat_ev_);
        if (feat_xfer_ev_) cudaEventDestroy(feat_xfer_ev_);
        for (cudaEvent_t e : row_ev_)
            if (e) cudaEventDestroy(e);
        if (row_st_) cudaStreamDestroy(row_st_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        split_ = nc_ > 1;
        xcut_ = m_.split_at();
        head_ = m_.head_card();
        drafter_card_ = split_ ? m_.drafter_card() : 0;   // init_drafter lets an explicit --drafter-device override it
        cs_[(size_t) 0].dev = m_.card_device(0);
        if (split_) {
            cs_[(size_t) 1].dev = m_.card_device(1);
            int can = 0;
            cudaDeviceCanAccessPeer(&can, cs_[(size_t) 0].dev, cs_[(size_t) 1].dev);
            peer_ = can != 0;
        }
        dump_dir_ = m_.diag_dump();
        const EngramInfo& en = m_.pack().engram;
        constexpr int W = kMaxWindow;
        const size_t cols = (size_t) en.hash.n_cols() * 256;
        eids_.resize((size_t) en.hash.n_cols() * W);
        erows_.resize(eids_.size());
        eraw_.assign(en.layers.size(), std::vector<uint8_t>(eids_.size() * en.row_bytes));
        eread_.resize(en.layers.size());
        efirst_ = (size_t) (std::min_element(en.layers.begin(), en.layers.end()) - en.layers.begin());
        for (size_t k = 0; k < en.layers.size(); ++k) {   // the dequantized rows: one host piece both cards read
            float* h = nullptr;
            if (cudaHostAlloc((void**) &h, cols * W * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                err = "out of host memory for the Engram rows";
                return false;
            }
            erow_h_.push_back(h);
        }
        if (cudaHostAlloc((void**) &h_next_, (size_t) W * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
            cudaHostAlloc((void**) &h_emb4_, (size_t) kHcMult * (size_t) g_.n_embd * W * sizeof(float),
                          cudaHostAllocPortable) != cudaSuccess) {
            err = "out of pinned host memory for the session";
            return false;
        }
        // One pass per card: the first builds card 0's state in the members, set_card keeps it while the second
        // builds card 1's, and the session is back on card 0 when they are done.
        if (!init_drafter(err)) return false;   // first: the cards' regions hold its feature rows
        for (int c = 0; c < nc_; ++c) {
            set_card(c);
            if (!init_card(c, err)) return false;
        }
        set_card(0);
        if (drafter_) {
            for (int c = 0; c < nc_; ++c) {
                set_card(c);
                if (cudaEventCreateWithFlags(&feat_ev_, cudaEventDisableTiming) != cudaSuccess ||
                    (split_ && cudaEventCreateWithFlags(&feat_xfer_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                    err = "out of memory for the drafter's feature rows";
                    return false;
                }
            }
            set_card(0);
        }
        // the shared host rows (on the first card's WindowRows): the drafter's features on their way to it, and the split's
        // hand-off staging, each made once
        WindowRows& wr = *rows_[0];
        if (drafter_ && !wr.h_dfeat && !wr.host(wr.h_dfeat, (size_t) drafter_->feature_floats() * kDsparkWindow)) {
            err = "out of memory for the drafter's feature rows";
            return false;
        }
        if (split_ && !wr.h_handoff &&
            (!wr.host(wr.h_handoff, (size_t) kBatchRows * kHcMult * g_.n_embd) || !wr.host(wr.h_coef, (size_t) kBatchRows * kHcCoef) ||
             (drafter_ && !wr.host(wr.h_feat, feat_layers_.size() * kBatchRows * g_.n_embd)))) {
            err = "out of pinned memory for the split hand-off";
            return false;
        }
        h_dfeat_ = wr.h_dfeat;
        h_handoff_ = wr.h_handoff;
        h_coef_ = wr.h_coef;
        h_feat_ = wr.h_feat;
        return true;
    }

    // One card's streams, events, decode rows, Engram pieces, graphs and layer state, on that card's device.
    bool init_card(int card, std::string& err) {
        // the layer's chain runs ahead of the mixes branch, one step below the attention's branches, which hold the chain
        // up on the compressor's layers (graph nodes keep their stream's priority)
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&stream_, cudaStreamDefault, greatest < least ? greatest + 1 : greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&mix_st_, cudaStreamNonBlocking, least) != cudaSuccess) {
            err = "cannot create a CUDA stream";
            return false;
        }
        for (cudaEvent_t& e : mix_ev_)
            if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
                err = "cannot create a CUDA event";
                return false;
            }
        const size_t n = (size_t) g_.n_embd;
        head_g_.assign((size_t) g_.n_layers * 2 * kMaxWindow * 2, nullptr);   // [lossy][T - 1][layer][with previous tail]
        tail_g_.assign((size_t) g_.n_layers * kMaxWindow, nullptr);
        constexpr int W = kMaxWindow;
        // the session's own rows that live with its conversation, in the card's region of it: the logits on the head card,
        // the drafter's feature rows on every card whose target layers tap them
        const uint64_t logits_b = card == head_ ? ((uint64_t) g_.n_vocab * W * sizeof(float) + 255) & ~(uint64_t) 255 : 0;
        const uint64_t dfeat_b = drafter_ ? (uint64_t) drafter_->feature_floats() * kDsparkWindow * sizeof(float) : 0;
        op_[card] = make_kernel_ops(m_, err, card, logits_b + dfeat_b);
        ops_ = op_[card].get();
        if (!ops_) return false;
        if (logits_b) logits_ = (float*) ops_->fixed_extra();
        if (dfeat_b) dfeat_ = (float*) ((uint8_t*) ops_->fixed_extra() + logits_b);
        const EngramInfo& en = m_.pack().engram;
        const size_t cols = (size_t) en.hash.n_cols() * 256;
        // the card's window rows, made by the first session on it
        std::shared_ptr<void>& shared = m_.window_rows(card);
        if (!shared) {
            auto w = std::make_shared<WindowRows>();
            w->dev = cs_[(size_t) card].dev;
            constexpr int B = kBatchRows;
            bool ok = w->buf(w->x, 4 * n * B) && w->buf(w->x2, 4 * n * B) && w->buf(w->cur, n * B) && w->buf(w->normed, n * B) &&
                      w->buf(w->attn_out, n * B) && w->buf(w->moe_out, n * B) && w->buf(w->sh_out, n * B) &&
                      w->buf(w->ffn_sum, n * B) && w->buf(w->coef_a, kHcCoef * B) && w->buf(w->coef_f[0], kHcCoef * B) &&
                      w->buf(w->coef_f[1], kHcCoef * B) && w->buf(w->hc_ws, hc_mixes_workspace_floats(B)) &&
                      w->buf(w->rlogits, (size_t) g_.n_expert * B) && w->buf(w->rw, (size_t) 8 * B) && w->buf(w->ids, (size_t) 8 * B);
            if (card == head_) {   // the head and its draws stand on the card that runs the last layer
                ok = ok && w->buf(w->blogits, (size_t) g_.n_vocab * B) &&
                     w->buf(w->lp_buf, kernels::row_logprobs_scratch_floats(W, (int) g_.n_vocab) + (size_t) W * (kernels::kLogprobStride + 1)) &&
                     w->buf(w->am_dev, (size_t) W);
                uint8_t* ws = nullptr;
                ok = ok && w->buf(ws, argmax_workspace_bytes()) && cudaMemset(ws, 0, argmax_workspace_bytes()) == cudaSuccess;
                w->am_ws = ws;
                if (ok && m_.loop_active()) {
                    const DsLoopAdapter& la = *m_.loop_adapter();
                    const size_t entry_f = 3 * 4 * n + 4 + 4 * (size_t) std::max(la.entry_rank(), 1);
                    ok = w->buf(w->loop_anchor, 4 * n * B) && w->buf(w->loop_anchor_pre, kHcCoef * B) &&
                         w->buf(w->loop_entry_sc, entry_f * B);
                    if (ok && la.cd_active()) ok = w->buf(w->loop_prev, 4 * n * B);
                }
            }
            for (size_t k = 0; ok && k < en.layers.size(); ++k) {   // a segment's Engram rows at a time (at most W)
                float* kv = nullptr;
                uint8_t* q = nullptr;
                ok = w->buf(kv, 5 * n * W) && w->buf(q, kernels::native_q8_1_bytes((int) cols, W));
                w->ekv.push_back(kv);
                w->eq8.push_back(q);
            }
            uint8_t* q8 = nullptr;
            ok = ok && w->buf(q8, std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), B), 1 << 16));
            w->q8 = q8;
            if (!ok) {
                err = "out of device memory for the window rows";
                return false;
            }
            shared = w;
        }
        rows_[(size_t) card] = std::static_pointer_cast<WindowRows>(shared);
        const WindowRows& wr = *rows_[(size_t) card];
        x_ = wr.x;
        x2_ = wr.x2;
        cur_ = wr.cur;
        normed_ = wr.normed;
        attn_out_ = wr.attn_out;
        moe_out_ = wr.moe_out;
        sh_out_ = wr.sh_out;
        ffn_sum_ = wr.ffn_sum;
        coef_a_ = wr.coef_a;
        coef_f_[0] = wr.coef_f[0];
        coef_f_[1] = wr.coef_f[1];
        hc_ws_ = wr.hc_ws;
        rlogits_ = wr.rlogits;
        rw_ = wr.rw;
        ids_ = wr.ids;
        q8_ = wr.q8;
        bool ok = true;
        if (card == head_) {
            blogits_ = wr.blogits;
            lp_buf_ = wr.lp_buf;
            am_dev_ = wr.am_dev;
            am_ws_ = wr.am_ws;
            loop_anchor_ = wr.loop_anchor;
            loop_prev_ = wr.loop_prev;
            loop_anchor_pre_ = wr.loop_anchor_pre;
            loop_entry_sc_ = wr.loop_entry_sc;
            if (m_.loop_active()) {
                const DsLoopAdapter& la = *m_.loop_adapter();
                const size_t np = (size_t) la.passes(), cl = (size_t) la.core_len();
                loop_head_g_.assign((size_t) 2 * kMaxWindow * np * cl * 2, nullptr);
                loop_tail_g_.assign((size_t) kMaxWindow * np * cl, nullptr);
            }
        }
        for (size_t k = 0; ok && k < en.layers.size(); ++k) {
            float* d = nullptr;
            ok = cudaHostGetDevicePointer((void**) &d, erow_h_[k], 0) == cudaSuccess;
            erow_d_.push_back(d);
            ekv_.push_back(wr.ekv[k]);
            eq8_.push_back(wr.eq8[k]);
            eng_ev_.push_back(nullptr);
            ok = ok && cudaEventCreateWithFlags(&eng_ev_.back(), cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&eng_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&eng_go_, cudaEventDisableTiming) == cudaSuccess &&
             cudaStreamCreateWithFlags(&row_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&row_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&row_ev_[1], cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "out of device memory for the session";
            return false;
        }
        return true;
    }

    // The shared drafter, once, on its card (where its stages read the target rows): the split's own choice from the
    // model, or the device --drafter-device names when it gives one.
    bool init_drafter(std::string& err) {
        if (!m_.tiers().draft || m_.pack().dspark.empty()) return true;
        if (m_.tiers().drafter_device >= 0) {
            drafter_dev_ = m_.tiers().drafter_device;
            drafter_card_ = split_ && drafter_dev_ == cs_[(size_t) 1].dev   ? 1
                          : split_ && drafter_dev_ == cs_[(size_t) 0].dev   ? 0
                                                                            : head_;   // beside neither card: the head's rows
        } else {
            drafter_dev_ = m_.card_device(drafter_card_);
        }
        core::OnDevice here(drafter_dev_);
        drafter_ = m_.shared_drafter().lock();
        if (!drafter_) {
            // the ranking that says which experts each stage keeps ships beside the expert profiles
            const std::string ranking = m_.tiers().profile_dir.empty() ? std::string()
                : m_.tiers().profile_dir + "/deepseek41-" + std::to_string(g_.n_layers) + "x" + std::to_string(g_.n_expert) + "-dspark.prof";
            drafter_ = DsparkDrafter::create(m_, drafter_dev_, ranking, m_.tiers().draft_experts, m_.sessions(), err);
            if (!drafter_) return false;
            m_.shared_drafter() = drafter_;
            basalt::log::info("basalt deepseek41", "drafter on GPU %d: %.2f GiB, %s, windows of at most %d tokens (--spec 0: off)", drafter_dev_,
                              (double) drafter_->device_bytes() / (1ull << 30), drafter_->kept().c_str(),
                              std::min(max_window(), kDsparkBlock + 1));
        }
        dwin_ = drafter_->open_window();
        if (dwin_ < 0) {
            err = "deepseek41: more sessions than the drafter has windows";
            return false;
        }
        for (int il = 0; il < g_.n_layers; ++il)
            if (const int slot = drafter_->feature_slot(il); slot >= 0) {
                feat_last_ = il;
                if (feat_layers_.size() <= (size_t) slot) feat_layers_.resize((size_t) slot + 1, -1);
                feat_layers_[(size_t) slot] = il;
                if (feat_first_on_[(size_t) m_.card_of(il)] < 0)
                    feat_first_on_[(size_t) m_.card_of(il)] = il;   // the taps cross the cut once per window, at the first
            }
        return true;
    }

    // A device buffer of the card that is current, freed with it.
    template <class P>
    bool buf(P*& p, size_t count) {
        void* v = nullptr;
        if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
        allocs_.push_back(v);
        p = (P*) v;
        return true;
    }

    int max_window() const override { return std::clamp(m_.tiers().spec, 1, kMaxWindow); }
    bool copy_drafts() const override { return max_window() > 1; }

    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
        holding_ = false;   // drafts a batch left unread are another round's
        last_drawn_.drawn = false;
        const int cap = std::min(max_window() - 1, kDsparkBlock);
        if (cap < 1) return {model::Status::Error, "deepseek41: drafting requires a decode window of at least 2"};
        DsparkDrawMeta dm{};
        const bool narrow = has_sampling_ &&
                            kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
        const bool use_drawn = narrow && !sampling_.greedy && sampling_.temperature > 0.0f && sampling_.draw_drafts;
        if (use_drawn) {
            dm.pos = pos;
            dm.seed = sampling_.seed;
            dm.top_k = sampling_.top_k;
            dm.min_keep = sampling_.min_keep;
            dm.temperature = sampling_.temperature;
            dm.top_p = sampling_.top_p;
            dm.min_p = sampling_.min_p;
        }
        std::string err;
        if (!flush_features(pos, err) ||
            !drafter_->draft_begin(dwin_, anchor, pos, std::clamp(n, 1, cap), err, use_drawn ? &dm : nullptr))
            return {model::Status::Error, err};
        const int c_end = split_ && split_pipe_overlap_ ? 1 : nc_;
        for (int c = 0; c < c_end; ++c) {   // the compressor commits the drafter does not read run beside it (on their cards)
            ToCard there(*this, c);
            op_[(size_t) c]->commit_window(pos, stream_);
            op_[(size_t) c]->end_window();   // what is still queued runs while it drafts
        }
        prepare_row0(anchor, pos);
        return {};
    }

    // The sessions share one drafter, which runs one block at a time: each session's block runs and is read in turn, and
    // its draft_end takes the drafts it holds.
    model::Result draft_batch(ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) override {
        if (count == 1) return peers[0]->draft_begin(anchors[0], pos[0], n[0]);
        for (int i = 0; i < count; ++i) {
            Session* s = dynamic_cast<Session*>(peers[i]);
            if (s == nullptr) return {model::Status::Error, "deepseek41: a draft batch of sessions of another model"};
            if (model::Result r = s->draft_begin(anchors[i], pos[i], n[i]); !r.ok()) return r;
            std::string err;
            if (!s->drafter_->draft_end(s->held_, err)) return {model::Status::Error, err};
            s->holding_ = true;
        }
        return {};
    }

    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) override {
        if (!drafter_) return {model::Status::NotImplemented, "deepseek41: no drafter is loaded"};
        std::string err;
        DsparkDraft d;
        if (holding_) {
            d = held_;
            holding_ = false;
        } else if (!drafter_->draft_end(d, err)) {
            return {model::Status::Error, err};
        }
        last_drawn_ = d;
        n = std::min(max_n, d.n);
        std::copy(d.token, d.token + n, ids);
        std::copy(d.conf, d.conf + n, conf);
        return {};
    }

    // The lossy routing flags apply to decode windows only, solo and batched alike: prompts route as the model does (each
    // card's own tier carries its layers' held tables). Set for one window, cleared on every way out.
    struct LossyWindow {
        Session& s;
        int lo, hi, was;
        LossyWindow(Session& s, int lo, int hi) : s(s), lo(lo), hi(hi), was(s.card_) { set(true); }
        explicit LossyWindow(Session& s) : LossyWindow(s, 0, s.nc_) {}
        ~LossyWindow() { set(false); }
        void set(bool on) {
            for (int c = lo; c < hi; ++c) {
                s.set_card(c);
                std::string e;
                core::ExpertTier* t = on && s.op_[(size_t) c] ? s.op_[(size_t) c]->expert_tier(e) : nullptr;
                s.lossy_ = t && t->route_lossy() ? t : nullptr;
            }
            s.set_card(was);
        }
    };

    model::Result decode_window(const model::DecodeRequest& r) override {
        LossyWindow lossy(*this);
        in_prompt_ = false;
        if (r.n_tokens < 1) return {model::Status::Error, "deepseek41: empty decode window"};
        if (r.row_tokens) {
            if (r.n_tokens > kMaxWindow) return {model::Status::Error, "deepseek41: the decode window is too long"};
            std::string err;
            if (!prepare_draw(r, err)) return {model::Status::Error, err};
            if (!step(r.tokens, r.n_tokens, r.pos, true, r.row_tokens, r.logits, err)) return {model::Status::Error, err};
            return {};
        }
        for (int i = 0; i < r.n_tokens; ++i) {
            const bool last = i + 1 == r.n_tokens;
            std::string err;
            if (last && !prepare_draw(r, err)) return {model::Status::Error, err};
            if (!step(r.tokens + i, 1, r.pos + i, last, last ? r.next_token : nullptr, last ? r.logits : nullptr, err))
                return {model::Status::Error, err};
        }
        return {};
    }

    model::Result prefill_chunk(const model::PrefillRequest& r) override {
        if (!prefillp::may_resume(r.pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(r.pos);
        settle_tier();
        {
            std::string fe;
            if (!flush_features(r.pos, fe)) return {model::Status::Error, fe};
        }
        if (!in_prompt_ || r.pos == 0) {
            forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
            reopen_plan_ = 0;
        }
        in_prompt_ = r.more;
        gen_pos0_ = r.pos + r.n_tokens;
        think_end_pos_ = -1;
        if (r.n_tokens > 1 && std::max(r.total_tokens, r.n_tokens) > prefillp::kStepPrompt) {
            std::string err;
            const int batched = r.n_tokens;
            // a read closed between chunks for the windows opens again as it was planned
            const int plan_tokens = reopen_plan_ > 0 ? reopen_plan_ : std::max(r.total_tokens, r.n_tokens);
            reopen_plan_ = 0;
            // a final short tail (< kStepTailTokens) after a yield boundary runs decode windows on the whole tier
            // instead of lending the tier and reopening a wide prompt workspace just for a handful of tokens
            if (!prefill_ && !r.more && r.n_tokens < kStepTailTokens && plan_tokens >= kLendTierTokens) {
                if (!ensure_positions(r.pos + r.n_tokens, err)) return prompt_failed(err);
                if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                    in_prompt_ = false;
                    return {model::Status::Error, err};
                }
                return {};
            }
            {
                if (plan_tokens > prefillp::kShortPrompt) release_short_prompt();
                open_prompt_path(plan_tokens);
                if (plan_tokens >= kLendTierTokens) lend_tiers();
                // the caches take their memory before the prompt workspaces do
                if (!ensure_positions(r.pos + r.n_tokens, err)) return positions_failed(err);
                if (!prefill_ && !make_prefill_fit(plan_tokens, err)) {
                    // a long context's caches left no room: a short prompt/tail (< kStepTailTokens) runs decode windows
                    // beside the hot VRAM tier without lending it; a longer read borrows the tier's memory
                    if (r.n_tokens < kStepTailTokens) {
                        if (short_prompt_) {
                            short_prompt_ = false;
                            if (!r.more) in_prompt_ = false;
                        } else {
                            close_prompt_path(/*reset_prompt=*/!r.more);
                        }
                        if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                            in_prompt_ = false;
                            return {model::Status::Error, err};
                        }
                        return {};
                    }
                    err.clear();
                    short_prompt_ = false;
                    lend_tiers();
                    if (!make_prefill_fit(plan_tokens, err)) return prompt_no_room(err);
                }
                if (split_) prefill_->open_split_shares(plan_tokens);
                prefill_->progress = r.progress;
                prefill_->live = r.live;
                prefill_->stop = r.stop;
                tap_features();
                if (!prefill_->run(r.tokens, batched, r.pos, r.rows_after, hist_, err, r.next_tokens, r.next_n))
                    return prompt_failed(err);
                kv_valid_ = (int64_t) hist_.size();
                if (prefill_->left_rows()) whole_from_ = prefillp::whole_from(r.pos + r.n_tokens + r.rows_after, kWindow);
                if (!r.more) {
                    close_prompt_path();
                } else if (r.between) {   // the windows run on the whole tier between the chunks
                    reopen_plan_ = plan_tokens;
                    close_prompt_path(/*reset_prompt=*/false);
                }
            }
            return {};
        }
        // a short tail of a read in chunks takes the decode path on the whole tier, as after a read that closed for the windows
        if (prefill_ && !short_prompt_) close_prompt_path(/*reset_prompt=*/false);
        {
            std::string err;
            if (!step_prompt_tokens(r.tokens, r.n_tokens, r.pos, r.progress, r.stop, err)) {
                in_prompt_ = false;
                return {model::Status::Error, err};
            }
        }
        return {};
    }

    model::Result prepare() override {
        std::string e;
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c] && !op_[(size_t) c]->expert_tier(e) && !e.empty()) return {model::Status::Error, e};
        return {};
    }

    size_t running_bytes() const override {
        size_t n = 0;
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->turn_bytes();
        return n;
    }

    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override {
        if (!ops_) return {model::Status::NotImplemented, "no state yet"};
        if (save) {
            if (!prefillp::may_save(pos, whole_from_)) return {model::Status::Error, kSkippedRows};
            sync_rewind(pos);
        }
        op_[(size_t) 0]->turn_regions(s.regions);
        s.stream = stream_on(0);
        if (split_) {   // the head card's pieces follow the others in the checkpoint's bytes, moved on their own card
            op_[(size_t) head_]->turn_regions(s.peer_regions);
            s.peer_stream = stream_on(head_);
            s.peer_device = cs_[(size_t) head_].dev;
        }
        return {};
    }

    model::Result running_restored(int64_t pos, const uint8_t*) override {
        if (!ops_) return {model::Status::Error, "no state yet"};
        if (pos > kv_valid_) return {model::Status::Error, "deepseek41: cannot restore running state past valid KV cells"};
        for (int c = 0; c < nc_; ++c) op_[(size_t) c]->turn_restored();
        whole_from_ = 0;
        if (think_end_pos_ >= 0 && pos <= think_end_pos_) think_end_pos_ = -1;
        if (pos < gen_pos0_) gen_pos0_ = pos;
        if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        if (drafter_) drafter_->forget_from(dwin_, pos);
        return {};
    }

    model::Result set_low_memory(bool low, int64_t& expert_slots) override {
        std::string e;
        core::ExpertTier* t[2] = {nullptr, nullptr};
        for (int c = 0; c < nc_; ++c) {
            t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
        }
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        release_short_prompt();
        expert_slots = 0;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (low) {
                t[c]->lend_all();
            } else {
                if (!t[c]->reclaim(e)) return {model::Status::Error, e};
                t[c]->grow();
            }
            expert_slots += t[c]->gpu_slots();
        }
        return {};
    }

    model::Result set_vram_reserve(int64_t mib, int64_t& expert_slots) override {
        std::string e;
        core::ExpertTier* t[2] = {nullptr, nullptr};
        for (int c = 0; c < nc_; ++c) {
            t[c] = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t[c] == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
        }
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        release_short_prompt();
        expert_slots = 0;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (!t[c]->replan(mib, e)) return {model::Status::Error, e};
            expert_slots += t[c]->gpu_slots();
        }
        return {};
    }

    model::Result probe_env(program::ProbeEnv& env) override {
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) return {model::Status::Error, e.empty() ? std::string("this session has no expert tier") : e};
            cudaStreamSynchronize(stream_on(c));
            t->probe_env(env);
        }
        return {};
    }

    // a read of a few thousand tokens streams every expert over the bus
    int64_t disk_min_tokens() const override { return 2048; }

    ExpertCounts expert_counts() const override {
        std::string e;
        ExpertCounts n;
        for (int c = 0; c < nc_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            n.hits += t->hits();
            n.lookups += t->lookups();
            n.offloaded += t->offloaded();
            n.files += t->file_lookups();
        }
        return n;
    }

    std::vector<CardExperts> experts_by_card() const override {
        std::string e;
        std::vector<CardExperts> out;
        for (int c = 0; c < nc_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            for (const core::ExpertTier::CardSlots& s : t->slots_by_card()) out.push_back({s.device, s.slots, s.bytes});
        }
        return out;
    }

    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override {
        std::string e;
        bool any = false;
        total = 0;
        homes.clear();
        routed.clear();
        for (int c = 0; c < nc_; ++c) {
            core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            int64_t c_total = 0;
            std::vector<uint8_t> c_homes;
            std::vector<uint32_t> c_routed;
            t->expert_map(c_total, c_homes, c_routed);
            total += c_total;
            homes.insert(homes.end(), c_homes.begin(), c_homes.end());
            routed.insert(routed.end(), c_routed.begin(), c_routed.end());
            any = true;
        }
        return any;
    }

    std::string info_words() const override {
        std::string e;
        const std::string kv = m_.cache_format() == CacheFormat::Fp8 ? "kv=fp8+fp4" : "kv=fp16";
        int64_t slots = 0, primary = 0, ram_mib = 0;
        program::ExpertSpill spill{};
        bool any = false;
        for (int c = 0; c < nc_; ++c) {
            core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (t == nullptr) continue;
            slots += (int64_t) t->gpu_slots();
            primary += (int64_t) t->slots();
            ram_mib += t->ram_bytes() >> 20;
            spill.experts += t->spill().experts;
            spill.total += t->spill().total;
            spill.bytes += t->spill().bytes;
            any = true;
        }
        return any ? "expert_slots=" + std::to_string(slots) + " expert_slots_primary=" + std::to_string(primary) +
                         " ram_experts_mib=" + std::to_string(ram_mib) + " " + kv + " " + program::spill_words(spill)
                   : kv;
    }

    size_t cells_bytes(int64_t positions) const override {
        size_t n = 0;
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->cache_bytes(positions);
        return n;
    }

    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (!ops_) return {model::Status::Error, "no state yet"};
        std::string e;
        std::vector<core::ConversationKv> part;
        if (!op_[(size_t) 0]->save_cache(stream_on(0), positions, kv, e)) return {model::Status::Error, e};
        if (split_) {   // each card saves its own caches, in the global layer order the two lists keep together
            if (!op_[(size_t) head_]->save_cache(stream_on(head_), positions, part, e)) return {model::Status::Error, e};
            kv.insert(kv.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
        }
        return {};
    }

    // The tokens below `positions` come back with them, so the n-gram history is the caller's `tokens`.
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        if (!ops_) return {model::Status::Error, "no state yet"};
        std::string e;
        if (!ensure_positions(positions, e)) return {model::Status::Error, e};
        if (!op_[(size_t) 0]->restore_cache(stream_on(0), kv, e)) return {model::Status::Error, e};
        if (split_) {
            size_t n0 = 0;
            for (int il = 0; il < g_.n_layers; ++il)
                if (m_.card_of(il) == 0 && ctxp::owns_cache(il, g_.compress_ratio[(size_t) il])) ++n0;
            const size_t at = std::min(n0, kv.size());
            const std::vector<core::ConversationKv> head_kv(kv.begin() + (ptrdiff_t) at, kv.end());
            if (!op_[(size_t) head_]->restore_cache(stream_on(head_), head_kv, e)) return {model::Status::Error, e};
        }
        kv_valid_ = positions;
        feat_n_ = 0;
        staged_ = false;
        last_drawn_.drawn = false;
        has_sampling_ = false;
        if (drafter_) drafter_->reset(dwin_);
        return {};
    }

    model::Result set_history(const int32_t* tokens, int64_t n) override {
        if (prefill_) prefill_->cancel_ahead();
        hist_.assign(tokens, tokens + n);
        return {};
    }

    void end_prompt() override {
        in_prompt_ = false;
        reopen_plan_ = 0;
        gen_pos0_ = (int64_t) hist_.size();
        think_end_pos_ = -1;
        last_drawn_.drawn = false;
        has_sampling_ = false;
        if (prefill_) {
            prefill_->cancel_ahead();
            close_prompt_path();
        }
    }

    model::Result set_logit_bias(const float* bias) override {
        bias_on_ = bias != nullptr;
        if (!bias_on_) return {};
        std::string e;
        if (!device_bias(d_bias_, bias, e)) return {model::Status::Error, e};
        return {};
    }

    model::Result resample_row(int row, const float* bias, int32_t& token) override {
        ToCard hc(*this, head_);   // the logits and draws live with the head card
        const cudaStream_t st = stream_;
        std::string e;
        if (!device_bias(d_mask_, bias, e)) return {model::Status::Error, e};
        kernels::SamplerParams sp = sampling_;
        sp.logit_bias = d_mask_;
        sp.counter += (uint64_t) row;
        sp.n_drawn = 0;
        sp.drafts = nullptr;
        sp.q_ids = nullptr;
        sp.q_p = nullptr;
        sp.q_n = 0;
        kernels::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr,
                               history_len_, sp, am_dev_, st);
        if (cudaMemcpyAsync(h_next_, am_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "the masked draw failed"};
        token = *h_next_;
        return {};
    }

    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        if (n <= 0 || row0 < 0 || row0 + n > kMaxWindow) return {model::Status::Error, "row_logprobs: rows out of range"};
        ToCard hc(*this, head_);   // the head rows stand with the head card
        const cudaStream_t st = stream_;
        float* d_out = lp_buf_ + kernels::row_logprobs_scratch_floats(kMaxWindow, (int) g_.n_vocab);
        int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + (size_t) kMaxWindow * kernels::kLogprobStride);
        if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
            return {model::Status::Error, "row_logprobs: the picks copy failed"};
        kernels::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, (int) g_.n_vocab, d_picks, top, d_out, lp_buf_, st);
        if (cudaMemcpyAsync(out, d_out, (size_t) n * kernels::kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost,
                            st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
            return {model::Status::Error, "row_logprobs: the kernel failed"};
        return {};
    }

    model::Result copy_logits(int row, float* out) override {
        ToCard hc(*this, head_);
        const cudaStream_t st = stream_;
        cudaStreamSynchronize(st);
        if (basalt::core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "the head logits copy failed"};
        return {};
    }

    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, model::ImageGrid&) override {
        std::string err;
        core::OnDevice here(m_.card_device(0));   // the encoder runs on the run's first card
        core::ExpertTier* t0 = op_[(size_t) 0] ? op_[(size_t) 0]->expert_tier(err) : nullptr;
        if (!image_) {   // this slot's image buffers, filled per request
            image_ = t0 ? m_.prompt_host().take_image() : nullptr;
            if (!image_) return {model::Status::Error, err.empty() ? "deepseek41: no image buffers for this slot" : err};
        }
        vision::Image& img = image_->picture;
        if (!vision::decode_image(data, bytes, img, err)) return {model::Status::Error, err};
        // The encoder's weights and this picture's work buffers go above the VRAM reserve: in what the tier's extra copies
        // leave, else in the room of all its copies; images_done gives it back. The room is read on the encoder's card.
        const auto above_floor = [&] {
            size_t free_b = 0, total_b = 0;
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return true;
            return !t0 || free_b >= t0->free_floor();
        };
        const auto lend = [&] {
            if (!t0) return false;
            cudaStreamSynchronize(stream_on(0));
            t0->lend_all();
            return true;
        };
        if (!vis_) {
            release_short_prompt();
            cudaStreamSynchronize(stream_on(0));
            vis_borrowed_ = true;
            if (t0) t0->shrink();
            vision::Mmproj mp;
            if (!m_.open_mmproj(mp, err)) { images_done(); return {model::Status::Error, err}; }
            vis_ = std::make_unique<VisionEncoder>();
            bool loaded = vis_->init(mp, m_.vision_blas(), err);
            if (!loaded && lend()) {
                vis_ = std::make_unique<VisionEncoder>();
                err.clear();
                loaded = vis_->init(mp, m_.vision_blas(), err);
            }
            if (!loaded) { images_done(); return {model::Status::Error, err}; }
            vis_merge_ = mp.hp().merge;
            vis_min_pixels_ = mp.hp().min_pixels;
        }
        const VisionPlan pl = plan_image(img.w, img.h, vis_merge_, vis_min_pixels_);
        bool room = vis_->reserve(pl, err) && above_floor();
        if (!room && lend()) {
            err.clear();
            room = vis_->reserve(pl, err) && above_floor();
        }
        if (!room) {
            if (err.empty()) err = "not enough free device memory for the image encoder above the VRAM reserve";
            images_done();
            return {model::Status::Error, err};
        }
        std::vector<float>& patches = image_->patches;
        image_patches(img, pl, patches);
        if (!vis_->encode(patches, pl, rows, err)) { images_done(); return {model::Status::Error, err}; }
        n_rows = pl.n_tokens();
        return {};
    }

    void images_done() override {
        if (image_) {   // the picture's decode and patch rows leave with the request
            std::vector<uint8_t>().swap(image_->picture.rgb);
            std::vector<float>().swap(image_->patches);
        }
        if (!vis_borrowed_) return;
        vis_borrowed_ = false;
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        vis_.reset();
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) {
                if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
                t->grow();
            }
        }
    }

    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) override {
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return {model::Status::Error, kSkippedRows};
        sync_rewind(pos);
        settle_tier();
        std::string err;
        if (n_rows > prefillp::kShortPrompt) release_short_prompt();
        if (!in_prompt_ || pos == 0) forget_tier_use();   // the prompt's first chunk: its topic may differ from the last one's
        reopen_plan_ = 0;
        in_prompt_ = true;   // keep prompt state across text -> image -> text so trailing text chunks do not forget mid-prompt
        open_prompt_path(n_rows);
        if (!ensure_positions(pos + n_rows, err)) return positions_failed(err);
        if (!prefill_ && !make_prefill_fit(n_rows, err)) {
            err.clear();
            short_prompt_ = false;
            lend_tiers();
            if (!make_prefill_fit(n_rows, err)) return prompt_no_room(err);
        }
        if (split_) prefill_->open_split_shares(n_rows);
        tap_features();
        if (!prefill_->run_embeddings(rows, n_rows, pos, hist_, err)) return prompt_failed(err);
        kv_valid_ = (int64_t) hist_.size();
        close_prompt_path(/*reset_prompt=*/false);
        return {};
    }

    // ---- the KV pool (model/adapter.hpp): each card's compressed caches back from that card's pool (DsModel::kv_pool)
    model::Result kv_back(int64_t positions) override {
        if (positions > m_.context()) return {model::Status::Refused, "deepseek41: positions past the context"};
        std::string e;
        if (ensure_positions(positions, e)) return {};
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]->kv_pool_short()) return {model::Status::Refused, e};
        return {model::Status::Error, e};
    }
    void kv_trim(int64_t positions) override {
        const int64_t keep = std::max<int64_t>(0, positions);
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            op_[(size_t) c]->trim_to(keep);
        }
        kv_valid_ = std::min(kv_valid_, keep);
        if ((int64_t) hist_.size() > keep) {
            hist_.resize((size_t) keep);
            if (keep < whole_from_) whole_from_ = 0;
            if (keep < gen_pos0_) gen_pos0_ = keep;
            if (think_end_pos_ >= 0 && keep <= think_end_pos_) think_end_pos_ = -1;
            feat_n_ = 0;
            staged_ = false;
            last_drawn_.drawn = false;
            if (drafter_) drafter_->forget_from(dwin_, keep);
        }
    }
    std::string kv_pool_line() const override {
        char line[200];
        const core::KvPool& p = m_.kv_pool(0).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                      (double) p.budget() / 1048576.0, (double) kv_bytes() / 1048576.0);
        return line;
    }
    // Each card's expert tier wants the slots that caches closed back (core::ExpertTier::closed_wanted).
    uint64_t kv_room_wanted(int64_t) override {
        uint64_t want = 0;
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            size_t free_b = 0, total_b = 0;
            if (t && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) want += t->closed_wanted(free_b);
        }
        return want;
    }
    // Caches gave room back (idle conversations left VRAM, a request's start trimmed its cells): the tiers' closed slots
    // open again.
    void kv_room_take() override {
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            if (!t || t->closed_wanted(0) == 0) continue;
            cudaDeviceSynchronize();
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow();
        }
    }
    int64_t kv_bytes() const override {
        uint64_t n = 0;
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]) n += op_[(size_t) c]->kv_backing();
        return (int64_t) n;
    }
    // A slot's prompt reads in chunks of the canonical grid. The prompt path shares the expert tier, the CPU pool and the
    // second cards' shares with the windows, so every chunk reads on the serving thread and the windows run between chunks.
    // While no other slot is decoding, keep the wider kHomeChunk grid (8192) so solo reads on slots >= 1 do not stream
    // RAM experts twice as often while still honouring BYIELD boundaries.
    int prefill_window_rows() const override { return prefillp::kGridChunk; }
    int prefill_alone_rows() const override { return prefillp::kHomeChunk; }
    int prefill_beside_rows() const override { return std::numeric_limits<int>::max(); }

    // ---- batch windows (docs/architecture/batching.md): several sessions' windows in one pass through the weights, on this
    // session's scratch and stream. Each conversation keeps its caches, window ring and compressor state (its layer ops),
    // its Engram reads and history, its drafter rows, logits and draws; the attention (with the compressor and the
    // indexer) and the Engram run per segment over its own state, as its solo window of that many rows would, the rest
    // over every row. The host places the experts layer by layer, so the forward runs directly every window
    // (batch_captured false). A batch window holds kBatchRows rows, a segment at most a session's own window (kMaxT).
    int batch_rows() const override { return kBatchRows; }
    // a window's cost a row is its missed experts' (the CPU's and the bus's), which wider windows share: the engine shapes
    // the rounds by what they measured (groups, and drafts only where they pay)
    bool measured_rounds() const override { return true; }
    void set_split_pipeline_overlap(bool on) override { split_pipe_overlap_ = on; }

protected:
    const char* batch_name() const override { return "deepseek41"; }
    int64_t batch_context() const override { return m_.context(); }
    model::BatchShared& batch_shared() override { return m_.batch_shared(); }
    // The batch's head rows, logits and draws live on the head card: the driver syncs this stream at the window's end
    // and queues every session's take and draw on it, so with a split it is that card's stream, not the leader's card-0 one.
    cudaStream_t batch_stream() const override { return stream_on(head_); }
    bool batch_captured() const override { return false; }
    bool batch_stage0_capable() const override {
        return split_ && (!drafter_ || drafter_card_ == 0) && cs_[0].dev != cs_[(size_t) head_].dev;
    }
    cudaStream_t batch_stream_stage0() const override { return stream_on(0); }
    cudaStream_t batch_stream_stage1() const override { return stream_on(head_); }
    // a decode window with tensor dumps runs in turn
    bool batch_ready() const override {
        std::string e;
        if (!dump_dir_.empty()) return false;
        for (int c = 0; c < nc_; ++c) {
            const core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr;
            if (!t || !op_[(size_t) c]->graph_capable()) return false;
        }
        return true;
    }
    // What step() does before the layers, on this session's stream: the draw, the drafter's rows of the last window, the
    // history, the positions staged (the last window's compressor commit), the rows' embeddings and their Engram reads.
    bool batch_reserve(const model::DecodeRequest& r, std::string& err) override {
        const int T = r.n_tokens;
        if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
            err = "a batch window of " + std::to_string(T) + " rows without row picks";
            return false;
        }
        if (!prepare_draw(r, err)) return false;
        err_.clear();
        if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/false)) {
            err = err_.empty() ? "deepseek41: the batch window failed" : err_;
            return false;
        }
        return true;
    }
    bool batch_reserve_stage0(const model::DecodeRequest& r, std::string& err) override {
        const int T = r.n_tokens;
        if (T > kMaxWindow || (!r.row_tokens && T > 1)) {
            err = "a batch window of " + std::to_string(T) + " rows without row picks";
            return false;
        }
        core::OnDevice on0(cs_[0].dev);
        err_.clear();
        if (!flush_features(r.pos, err_) || !batch_prologue(r.tokens, T, r.pos, /*card0_only=*/true)) {
            err = err_.empty() ? "deepseek41: the batch window failed" : err_;
            return false;
        }
        return true;
    }
    bool batch_reserve_stage1(const model::DecodeRequest& r, std::string& err) override {
        core::OnDevice on1(cs_[(size_t) head_].dev);
        if (r.pos == 0) op_[(size_t) head_]->reset();
        if (!prepare_draw(r, err)) return false;
        std::string se;
        if (!op_[(size_t) head_]->stage_token(r.pos, r.n_tokens, stream_on(head_), se)) {
            err = se.empty() ? "deepseek41: stage 1 token staging failed" : se;
            return false;
        }
        if (cudaStreamSynchronize(stream_on(head_)) != cudaSuccess) {
            err = "the stage-1 staged rows did not land";
            return false;
        }
        return true;
    }
    bool batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key&, std::string& err) override {
        const size_t row = (size_t) kHcMult * g_.n_embd;
        ToCard c0(*this, 0);   // the rows feed layer 0, which the first card runs: with a split they ride its stream
        const cudaStream_t st = split_ ? stream_ : (cudaStream_t) v.stream;
        for (int i = 0; i < v.n; ++i) {
            const Session* s = static_cast<const Session*>(v.ss[i]);
            const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
            if (cudaMemcpyAsync(x_ + (size_t) sg.row0 * row, s->h_emb4_, (size_t) sg.rows * row * sizeof(float), cudaMemcpyHostToDevice,
                                st) != cudaSuccess) {
                err = "the embeddings' copy failed";
                return false;
            }
        }
        return true;
    }
    bool batch_forward(const model::BatchView& v, std::string& err) override {
        err_.clear();
        LossyWindow lossy(*this);
        if (batch_layers(v)) return true;
        err = err_.empty() ? "deepseek41: the batch window failed" : err_;
        return false;
    }
    bool batch_forward_stage0(const model::BatchView& v, std::string& err) override {
        err_.clear();
        LossyWindow lossy(*this, 0, 1);
        if (batch_layers_stage0(v)) return true;
        err = err_.empty() ? "deepseek41: stage 0 failed" : err_;
        return false;
    }
    bool batch_forward_stage1(const model::BatchView& v, std::string& err) override {
        err_.clear();
        LossyWindow lossy(*this, head_, head_ + 1);
        if (batch_layers_stage1(v)) return true;
        err = err_.empty() ? "deepseek41: stage 1 failed" : err_;
        return false;
    }
    // segment i's head rows into its logits, as its solo window leaves them (every row of a verify window), and its
    // drafter rows' bookkeeping
    void batch_take(const model::BatchView& v, int i) override {
        ToCard hc(*this, head_);   // the head rows stand with the head card
        const model::DecodeRequest& r = v.reqs[i];
        const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
        const Session* lead = static_cast<const Session*>(v.ss[0]);
        const int h = v.head[i];
        const size_t V = (size_t) g_.n_vocab;
        if (drafter_) {
            feat_pos0_ = r.pos;
            feat_n_ = r.n_tokens;
        }
        if (h == 0) return;
        const float* src = lead->blogits_ + (size_t) (sg.row0 + sg.rows - h) * V;
        cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
        if (r.logits) cudaMemcpyAsync(r.logits, logits_, (size_t) (r.n_tokens > 1 ? h : 1) * V * 4, cudaMemcpyDeviceToHost, v.stream);
    }
    // its draws, as step() draws a window's (every row) or one token's
    const int32_t* batch_draw(const model::BatchView& v, int i, std::string& err) override {
        ToCard hc(*this, head_);   // the sampler reads the head card's logits
        const int h = v.head[i];
        void* st = v.stream;
        if (h > 1) {
            if (draw_kernel_) {
                if (sampling_.n_drawn > 0 &&
                    cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, (cudaStream_t) st) !=
                        cudaSuccess) {
                    err = "the drawn drafts upload failed";
                    return nullptr;
                }
                kernels::sample_tokens(logits_, h, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            } else {
                argmax_rows(logits_, h, g_.n_vocab, am_dev_, am_ws_, st);
            }
        } else if (draw_kernel_) {
            kernels::SamplerParams sp = sampling_;
            sp.n_drawn = 0;
            sp.drafts = nullptr;
            sp.q_ids = nullptr;
            sp.q_p = nullptr;
            sp.q_n = 0;
            kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, am_dev_, st);
        } else {
            argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
        }
        if (cudaMemcpyAsync(h_next_, am_dev_, (size_t) h * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) st) != cudaSuccess) {
            err = "the picks' copy failed";
            return nullptr;
        }
        return h_next_;
    }
    // The batch leaves its leader on the head card, where its last layers ran: end every batch back on the first,
    // where the engine is served.
    bool batch_end(std::optional<cudaError_t> synced) override {
        const bool ok = synced == cudaSuccess;
        set_card(0);
        return ok;
    }

public:
private:
    // The prompt path's workspaces and the expert tier share the card. The tier opens first; the workspaces size to
    // the free memory beside it. Once a prompt has run they are released and the tier takes the memory as extra slots,
    // which it gives back before the next prompt allocates them again.
    // The prompt workspaces for the largest chunk the free memory carries (a long context's caches have taken part of
    // the card). The estimate picks the first size to try, and the free memory left after the allocation confirms it.
    bool make_prefill_fit(int tokens, std::string& err) {
        // one session at a time keeps a short read's workspaces (the tier plans for one set): the holder's go first
        void*& holder = m_.short_prompt_holder();
        if (holder && holder != this) static_cast<Session*>(holder)->release_short_prompt();
        const prefillp::Dims d = m_.prompt_dims();
        // what every card holds is what the chunk gets: a split sizes to the tighter card
        uint64_t free_b = ~0ull, total_b = 0;
        std::string why;
        for (int c = 0; c < nc_; ++c) {
            uint64_t f = 0;
            if (!core::device_memory(m_.card_device(c), f, total_b, why)) {
                err = "deepseek41: cannot read the free device memory: " + why;
                return false;
            }
            free_b = std::min(free_b, f);
        }
        // the reserve stays free through the read: the chunk halves to fit above it
        std::string te;
        uint64_t floor_b = 0;
        for (int c = 0; c < nc_; ++c)
            if (const core::ExpertTier* tier = op_[(size_t) c]->expert_tier(te)) floor_b = std::max(floor_b, tier->free_floor());
        const bool beside = short_prompt_;
        const uint64_t margin = std::max(beside ? prefillp::kShortMargin : prefillp::kMargin, floor_b);
        // a short read keeps its reusable 1024-token workspace when the tiers leave room for it; when they do not,
        // plan for its own size: the chunk this prompt needs may be smaller and still fit beside them, so the run
        // reads it without lending the VRAM expert tier
        int plan_t = beside ? prefillp::kShortChunk : tokens;   // the token count the standing plan was made for
        prefillp::Fit fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
        if (beside && !fit.chunk && tokens < plan_t) {
            plan_t = tokens;
            fit = prefillp::plan_chunk(d, free_b, margin, plan_t);
        }
        if (!fit.chunk) {
            err = "deepseek41: " + fit.error;
            return false;
        }
        for (int cap = fit.chunk; cap >= prefillp::kMinChunk; cap /= 2) {
            std::string e;
            LayerOps* ops_a[2] = {op_[0].get(), op_[1].get()};
            void* sts[2] = {stream_on(0), stream_on(head_)};
            prefill_ = split_ ? make_prefill(m_, ops_a, sts, cap, e) : make_prefill(m_, *op_[0], stream_on(0), cap, e);
            const uint64_t after = prefillp::chunk_bytes(d, cap, plan_t) - prefillp::workspace_bytes(d, cap) + margin;
            bool fits = prefill_ != nullptr;
            for (int c = 0; fits && c < nc_; ++c) {
                uint64_t f = 0;
                std::string w;
                fits = core::device_memory(m_.card_device(c), f, total_b, w) && f >= after;
            }
            if (fits) {
                cudaGetLastError();   // a larger size that did not fit left its error behind
                if (short_prompt_) holder = this;
                return true;
            }
            prefill_.reset();
            if (!e.empty()) err = e;
        }
        if (err.empty()) err = "deepseek41: not enough free device memory for the prompt workspaces";
        return false;
    }

    // Both cards' tiers, and both cards' caches: a split run asks each card for its own layers.
    void lend_tiers() {
        std::string te;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(te)) t->lend_all();
        }
    }
    bool ensure_positions(int64_t positions, std::string& err) {
        for (int c = 0; c < nc_; ++c)
            if (!op_[(size_t) c]->ensure_positions(positions, err)) return false;
        return true;
    }

    // A prompt that cannot run gives its workspaces back and lets the tier take the memory again, so the engine holds
    // nothing for it; the request fails with `err` and the next one starts clean. `status` Refused: there was no room
    // for it now (the workspaces or the KV pool), and the engine serves on (a batch admission waits for a slot to end).
    model::Result prompt_failed(const std::string& err, model::Status status = model::Status::Error) {
        in_prompt_ = false;
        reopen_plan_ = 0;
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        short_prompt_ = false;
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* t = op_[(size_t) c]->expert_tier(e);
            if (!t) continue;
            if (!t->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            t->grow();
        }
        return {status, err};
    }
    // The caches' positions or the prompt workspaces found no room: refused, as kv_back refuses a short pool.
    model::Result prompt_no_room(const std::string& err) { return prompt_failed(err, model::Status::Refused); }
    model::Result positions_failed(const std::string& err) {
        for (int c = 0; c < nc_; ++c)
            if (op_[(size_t) c]->kv_pool_short()) return prompt_no_room(err);
        return prompt_failed(err);
    }

    void open_prompt_path(int n_tokens) {
        std::string e;
        // the tiers open at their normal size before anything else takes the cards; the workspaces size to what is left
        core::ExpertTier* t = ops_->expert_tier(e);
        if (!t || prefill_) return;
        short_prompt_ = n_tokens <= prefillp::kShortPrompt;   // its workspaces fit beside the copies
        if (short_prompt_) return;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e)) tc->shrink();
        }
    }
    void settle_tier() {
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c]->expert_tier(e)) t->settle();
        }
    }
    // A prompt starts, which may change the topic: the lookup counts that pick each card's main card victims start
    // again (core::ExpertTier::forget_use; the slots keep their experts).
    void forget_tier_use() {
        std::string e;
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            if (core::ExpertTier* t = op_[(size_t) c] ? op_[(size_t) c]->expert_tier(e) : nullptr) t->forget_use();
        }
    }
    void release_short_prompt() {
        if (m_.short_prompt_holder() == this) m_.short_prompt_holder() = nullptr;
        if (!short_prompt_) return;
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        short_prompt_ = false;
    }
    // A short read's workspaces stay for the next one: the tier planned for them.
    void close_prompt_path(bool reset_prompt = true) {
        if (reset_prompt) in_prompt_ = false;
        std::string e;
        core::ExpertTier* t = ops_->expert_tier(e);
        if (!t) return;
        if (short_prompt_) {
            if (prefill_) prefill_->close_split_shares();
            return;
        }
        for (int c = 0; c < nc_; ++c) cudaStreamSynchronize(stream_on(c));
        prefill_.reset();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            core::ExpertTier* tc = op_[(size_t) c]->expert_tier(e);
            if (!tc) continue;
            if (!tc->reclaim(e)) basalt::log::warn("basalt deepseek41", "VRAM expert tier stays closed: %s", e.c_str());
            tc->grow();
        }
    }

    // A chunk hands the drafter the target features of its last rows: the window a draft after it attends. Each card
    // taps into its own feature rows; the flush assembles the slots across cards (with a split the callback runs on
    // the card whose layer tapped, where the resolver stands for that card's rows).
    void tap_features() {
        if (!drafter_) return;
        prefill_->layer_tap = [this](int il, const float* x, int T, void* st) {
            const int slot = drafter_->feature_slot(il);
            if (slot < 0) return;
            tap_rows_ = std::min(T, kDsparkWindow);
            const size_t n = (size_t) g_.n_embd;
            dspark_hc_mean(x + (size_t) (T - tap_rows_) * kHcMult * n, tap_rows_, (int) n,
                           dfeat_on(m_.card_of(il)) + (size_t) slot * n, drafter_->feature_floats(), st);
        };
        prefill_->chunk_done = [this](int T, int64_t pos0, std::string& err) {
            staged_ = false;
            feat_pos0_ = pos0 + T - tap_rows_;
            feat_n_ = tap_rows_;
            tap_rows_ = 0;
            return flush_features(pos0 + T, err);
        };
    }

    // The features of the last rows before `upto` (the accepted ones) go to the drafter: every slot read from the
    // card whose target layer tapped it, into the host rows in the drafter's whole-row layout.
    bool flush_features(int64_t upto, std::string& err) {
        if (!drafter_ || !feat_n_) return true;
        const int q = (int) std::clamp<int64_t>(upto - feat_pos0_, 0, feat_n_);
        feat_n_ = 0;
        if (staged_) {   // the window's rows were made beside it: the accepted ones move into the rings
            staged_ = false;
            if (drafter_->commit(dwin_, feat_pos0_, q, err)) return true;
            if (!err.empty()) return false;
        }
        if (!q) return true;
        const size_t ff = (size_t) drafter_->feature_floats(), n = (size_t) g_.n_embd;
        if (!split_) {
            if (cudaMemcpyAsync(h_dfeat_, dfeat_, (size_t) q * ff * sizeof(float), cudaMemcpyDeviceToHost, stream_) !=
                    cudaSuccess ||
                core::window_sync::host_sync(stream_) != cudaSuccess) {
                err = "deepseek41: cannot read the drafter's features";
                return false;
            }
            return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(cs_[(size_t) c].dev);
            const float* src = dfeat_on(c);
            const cudaStream_t st = stream_on(c);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != c) continue;
                for (int r = 0; r < q; ++r)
                    if (cudaMemcpyAsync(h_dfeat_ + (size_t) r * ff + sl * n, src + (size_t) r * ff + sl * n,
                                        n * sizeof(float), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                        err = "deepseek41: cannot read the drafter's features";
                        return false;
                    }
            }
            if (core::window_sync::host_sync(st) != cudaSuccess) {
                err = "deepseek41: cannot read the drafter's features";
                return false;
            }
        }
        return drafter_->inject(dwin_, feat_pos0_, q, h_dfeat_, err);
    }

    bool device_bias(float*& dev, const float* host, std::string& err) {
        ToCard hc(*this, head_);   // the bias rides the head card's stream into its draw
        const size_t bytes = (size_t) g_.n_vocab * sizeof(float);
        if (dev == nullptr) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) { err = "out of device memory for a logit bias"; return false; }
            allocs_.push_back(v);
            dev = (float*) v;
        }
        // on the sampling stream, so the draw that reads it is ordered after the upload
        if (cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) { err = "the logit bias upload failed"; return false; }
        return true;
    }

    // How the next pick is drawn: the shared sampler when the request samples, biases or penalizes, else the argmax.
    bool prepare_draw(const model::DecodeRequest& r, std::string& err) {
        history_len_ = 0;
        draw_kernel_ = false;
        if (r.sampling != nullptr) {
            sampling_ = *r.sampling;
        } else {
            sampling_ = kernels::SamplerParams{};
            sampling_.greedy = true;
        }
        has_sampling_ = true;
        sampling_.n_drawn = 0;
        sampling_.drafts = nullptr;
        sampling_.q_ids = nullptr;
        sampling_.q_p = nullptr;
        sampling_.q_n = 0;
        sampling_.logit_bias = bias_on_ ? d_bias_ : nullptr;
        const int src_len = r.history != nullptr && r.history_len > 0 ? r.history_len : 0;
        history_len_ = std::min(src_len, kHistoryCap);
        draw_kernel_ = !sampling_.greedy || bias_on_ || history_len_ > 0;
        ToCard hc(*this, head_);   // the sampler, its wide workspace and the penalties stand with the head card
        const bool narrow = kernels::sampler_list_len(sampling_.top_k, g_.n_vocab) <= kernels::kSamplerNarrowMax;
        if (!sampling_.greedy && !narrow && !kernels::sampler_wide_reserve(g_.n_vocab, stream_)) {
            err = "out of device memory for the sampler";
            return false;
        }
        int drawn_n = 0;
        const bool have_drawn = last_drawn_.drawn && r.tokens != nullptr && last_drawn_.pos == r.pos &&
                                last_drawn_.anchor == r.tokens[0];
        last_drawn_.drawn = false;   // single-use: never pair an older proposal with a later window
        if (narrow && r.drawn_drafts && r.row_tokens && r.n_tokens > 1 && !sampling_.greedy &&
            sampling_.temperature > 0.0f && sampling_.draw_drafts && have_drawn) {
            const int lim = std::min(r.n_tokens - 1, std::min(last_drawn_.n, kDsparkBlock));
            while (drawn_n < lim && last_drawn_.token[drawn_n] == r.tokens[1 + drawn_n]) ++drawn_n;
        }
        if (drawn_n > 0) {
            if (h_drawn_ == nullptr) {
                if (cudaHostAlloc((void**) &h_drawn_, sizeof(DrawnPack), cudaHostAllocPortable) != cudaSuccess) {
                    err = "out of pinned host memory for drawn drafts";
                    return false;
                }
                std::memset(h_drawn_, 0, sizeof(DrawnPack));
            }
            if (d_drawn_ == nullptr) {
                void* v = nullptr;
                if (cudaMalloc(&v, sizeof(DrawnPack)) != cudaSuccess) {
                    err = "out of device memory for drawn drafts";
                    return false;
                }
                allocs_.push_back(v);
                d_drawn_ = static_cast<DrawnPack*>(v);
            }
            for (int i = 0; i < drawn_n; ++i) {
                h_drawn_->ids[i] = last_drawn_.token[i];
                std::memcpy(h_drawn_->q_ids + (size_t) i * kDsparkQMax, last_drawn_.q_ids[i],
                            (size_t) kDsparkQMax * sizeof(int32_t));
                std::memcpy(h_drawn_->q_p + (size_t) i * kDsparkQMax, last_drawn_.q_p[i],
                            (size_t) kDsparkQMax * sizeof(float));
            }
            sampling_.drafts = d_drawn_->ids;
            sampling_.q_ids = d_drawn_->q_ids;
            sampling_.q_p = d_drawn_->q_p;
            sampling_.q_n = kDsparkQMax;
            sampling_.n_drawn = drawn_n;
        }
        if (history_len_ > 0) {
            const int n_rows = r.row_tokens ? r.n_tokens : 1;
            const int first_row = r.row_tokens ? 0 : std::max(0, r.n_tokens - 1);
            if (n_rows < 1 || n_rows > kMaxWindow) {
                err = "deepseek41: penalty history rows out of range";
                return false;
            }
            if (d_hist_ == nullptr) {
                void* v = nullptr;
                if (cudaMalloc(&v, (size_t) kHistoryCap * kMaxWindow * sizeof(int32_t)) != cudaSuccess) {
                    err = "out of device memory for the penalties";
                    return false;
                }
                allocs_.push_back(v);
                d_hist_ = (int32_t*) v;
            }
            const int32_t* src = r.history + (size_t) first_row * (size_t) src_len + (size_t) (src_len - history_len_);
            const size_t row_bytes = (size_t) history_len_ * sizeof(int32_t);
            const cudaError_t ce =
                src_len == history_len_
                    ? cudaMemcpyAsync(d_hist_, src, (size_t) n_rows * row_bytes, cudaMemcpyHostToDevice, stream_)
                    : cudaMemcpy2DAsync(d_hist_, row_bytes, src, (size_t) src_len * sizeof(int32_t), row_bytes,
                                        (size_t) n_rows, cudaMemcpyHostToDevice, stream_);
            if (ce != cudaSuccess) {
                err = "the penalty history upload failed";
                return false;
            }
        }
        return true;
    }

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }

    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }

    // dev -> file `<dir>/<name>.<layer>.<pos>.bin` for the parity comparison
    void dump(const char* name, int layer, int64_t pos, const void* dev, size_t bytes) {
        if (dump_dir_.empty()) return;
        std::vector<char> h(bytes);
        cudaStreamSynchronize(stream_);
        basalt::core::device_copy(h.data(), dev, bytes, cudaMemcpyDefault);   // device or mapped host memory
        const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." + std::to_string(pos) + ".bin";
        if (FILE* f = std::fopen(path.c_str(), "wb")) {
            std::fwrite(h.data(), 1, bytes, f);
            std::fclose(f);
        }
    }




    bool engram_at(int il) const {
        for (int l : m_.pack().engram.layers)
            if (l == il) return true;
        return false;
    }
    // The Engram projection of layer `il` runs behind the previous layer's head (graphs only); not behind layer 0's,
    // which starts right after the rows were asked for, and never across a split cut where layer il - 1 ran on card 0
    // and its tail was already flushed before hand-off.
    bool engram_ahead(int il) const { return fused_ && il > 1 && !(split_ && il == xcut_) && engram_at(il); }

    // The n_gram - 1 tokens before position `pos`, oldest first; hist_ holds every position below it.
    void engram_prev(int64_t pos, int32_t* prev) const {
        const int np = m_.pack().engram.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos - np + j;
            prev[j] = q >= 0 ? hist_[(size_t) q] : 0;
        }
    }

    // Asks for the rows of the `n` tokens at window rows from.. (positions pos..) with read `slot` (0: row 0, from
    // prepare_row0; 1: the window's others) on the first Engram layer (`first`), whose rows are read soonest, or on the
    // others.
    void engram_issue(const int32_t* tokens, int n, int64_t pos, int from, int slot, bool first) {
        const EngramInfo& en = m_.pack().engram;
        const size_t cols = (size_t) en.hash.n_cols();
        int32_t prev[8] = {0};
        engram_prev(pos, prev);
        for (size_t k = 0; k < en.layers.size(); ++k) {
            if ((k == efirst_) != first) continue;
            ngram::PleReader::Ticket& t = eread_[k][(size_t) slot];
            finish_read(t);   // a failed window's read lands before its rows are asked for again
            engram_hash(en.hash, (int) k, tokens, n, pos, pos == 0 ? nullptr : prev, eids_.data());
            std::copy(eids_.begin(), eids_.begin() + (ptrdiff_t) (cols * n), erows_.begin());
            t = m_.engram_reader().issue(erows_.data(), cols * n, eraw_[k].data() + (size_t) from * cols * en.row_bytes);
        }
    }

    // A read whose rows no window takes ends before eraw_ is filled again.
    void finish_read(ngram::PleReader::Ticket& t) {
        if (!t.id) return;
        std::string e;
        m_.engram_reader().collect(t, e);
        t = {};
    }

    // Layer k's Engram rows of the window's `T` rows: both reads landed, dequantized into the mapped rows.
    bool engram_rows_of(size_t k, int T, std::string& err) {
        const EngramInfo& en = m_.pack().engram;
        for (ngram::PleReader::Ticket& t : eread_[k]) {
            if (t.id && !m_.engram_reader().collect(t, err)) return false;
            t = {};
        }
        for (int r = 0; r < en.hash.n_cols() * T; ++r)
            engram_row_f32(en.type, en.row_values, eraw_[k].data() + (size_t) r * en.row_bytes, erow_h_[k] + (size_t) r * 256);
        return true;
    }
    // Their projection by layer il's Engram matrix into `ekv`: the mapped rows `erow` and its scratch `q8`, all on the
    // card current (in a batch, resolved from the session that owns this layer's rows).
    bool engram_project_of(int il, int T, void* s, float* erow, void* q8, float* ekv) {
        const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
        if (!kvw) return false;
        const int n_cols = m_.pack().engram.hash.n_cols();
        dense_f32(*kvw, erow, q8, ekv, n_cols * 256, (int) (5 * g_.n_embd), T, s);
        return true;
    }

    // Row 0 of the window after the drafts is `token` at `pos`: its embedding and its Engram reads are made while the
    // drafter runs, for the window that starts there (take_row0).
    void prepare_row0(int32_t token, int64_t pos) {
        drop_row0();
        if ((int64_t) hist_.size() < pos) return;
        const size_t n = (size_t) g_.n_embd;
        std::string e;
        if (!m_.embedding_row(token, h_emb4_, e)) return;   // the window reads it again and reports why
        for (int s = 1; s < kHcMult; ++s) std::copy(h_emb4_, h_emb4_ + n, h_emb4_ + (size_t) s * n);
        if (!m_.pack().engram.layers.empty()) {
            engram_issue(&token, 1, pos, 0, 0, true);
            engram_issue(&token, 1, pos, 0, 0, false);
        }
        engram_prev(pos, row0_prev_);
        row0_token_ = token;
        row0_pos_ = pos;
        row0_ = true;
    }

    // Whether prepare_row0 made row 0 of a window of `token` at `pos`: the same token after the same n-gram tokens.
    bool take_row0(int32_t token, int64_t pos) {
        const int np = m_.pack().engram.hash.n_gram - 1;
        int32_t prev[8] = {0};
        engram_prev(pos, prev);
        if (row0_ && token == row0_token_ && pos == row0_pos_ && std::equal(prev, prev + np, row0_prev_)) {
            row0_ = false;
            return true;
        }
        drop_row0();
        return false;
    }
    void drop_row0() {
        row0_ = false;
        for (auto& reads : eread_) finish_read(reads[0]);
    }

    // The layer's work up to the router and the expert inputs' copy to the host, optionally behind the previous
    // layer's tail. Everything here is capturable: positions are read from device memory.
    bool enqueue_head(int il, int64_t pos, int32_t token, void* st, bool with_prev_tail, int T = 1, bool allow_tap = true) {
        const size_t n = (size_t) g_.n_embd;
        if (with_prev_tail && !enqueue_tail(il - 1, pos, st, T)) return false;
        if (with_prev_tail && engram_ahead(il)) {
            const std::vector<int>& el = m_.pack().engram.layers;
            for (size_t k = 0; k < el.size(); ++k) {
                if (el[k] != il) continue;
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
            }
        }
        if (drafter_ && allow_tap) {
            const int slot = drafter_->feature_slot(il);
            if (slot >= 0) dspark_hc_mean(x_, T, (int) n, dfeat_ + (size_t) slot * n, drafter_->feature_floats(), st);
        }
        const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
        float* coef_f = coef_f_[il & 1];
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        if (lossy_) {   // a decode window with the lossy routing flags: the experts the GPUs hold
            ra.held = lossy_->held_tabs(il);
            ra.prior = lossy_->route_prior();
        }

        // each sublayer's mixes run beside its collapse: only its expansion reads them (captured after the collapse, so a
        // graph launch starts the collapse's branch first)
        DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
        if (pre_prev) {
            hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
        } else {
            // the collapse of layer 0 is stream 0 of each row (kernels: a graph's copy nodes start late)
            for (int t = 0; t < T; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
            rms_norm(cur_, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, normed_, st);
        }
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
        hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), T, hca,
                 hc_ws_, coef_a_, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
        dump("hc_attn_pre", il, pos, cur_, n * sizeof(float));
        if (T == 1 ? !ops_->attention(il, pos, token, normed_, attn_out_, st, err_)
                   : !ops_->attention_window(il, T, normed_, attn_out_, st, err_))
            return false;
        dump("attn_out", il, pos, attn_out_, n * sizeof(float));
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
        hc_post(attn_out_, x_, coef_a_, kHcCoef, T, (int) n, x2_, st);
        dump("hc_attn_post", il, pos, x2_, 4 * n * sizeof(float));

        // FFN sublayer (the collapse uses the attention sublayer's pre-mix: single-pass mHC); its mixes are read by the
        // next layer, so they join at the end of the head
        DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
        DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
        hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), T, hca,
                 hc_ws_, coef_f, mix_st_);
        DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
        hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), T, (int) n, g_.rms_eps, cur_, normed_, st);
        dump("hc_ffn_pre", il, pos, cur_, n * sizeof(float));
        // the routed experts' rows go out beside the router; the ids follow both
        DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
        DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
        ops_->stage_rows(T, normed_, row_st_);
        DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
        router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), T, ra, rlogits_, ids_, rw_, st);
        if (lossy_ && lossy_->route_tail_skip() > 0)
            kernels::route_tail_skip(ids_, rw_, ra.held, T * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                     lossy_->route_counts(), st);
        dump("ffn_moe_logits", il, pos, rlogits_, (size_t) g_.n_expert * sizeof(float));
        dump("ffn_moe_topk", il, pos, ids_, (size_t) g_.n_used * sizeof(int32_t));
        dump("ffn_moe_weights_scaled", il, pos, rw_, (size_t) g_.n_used * sizeof(float));
        DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
        ops_->stage_ids(T, ids_, st);
        DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
        // it needs no routing: it runs while the host finds the routed experts' places
        if (!fused_) return true;
        return T == 1 ? ops_->shared_expert(il, normed_, sh_out_, st, err_) : ops_->shared_expert_window(il, T, normed_, sh_out_, st, err_);
    }

    // Shared expert and its sum with the routed result (unless the head and the experts' call already did both), expansion into
    // the next layer's input.
    bool enqueue_tail(int il, int64_t pos, void* st, int T = 1) {
        const size_t n = (size_t) g_.n_embd;
        dump("ffn_moe_out", il, pos, moe_out_, n * sizeof(float));
        if (!fused_) {
            if (!ops_->shared_expert(il, normed_, sh_out_, st, err_)) return false;
            dump("ffn_shexp", il, pos, sh_out_, n * sizeof(float));
            add(moe_out_, sh_out_, ffn_sum_, (int) n, st);
        }
        hc_post(ffn_sum_, x2_, coef_f_[il & 1], kHcCoef, T, (int) n, x_, st);
        dump("l_out", il, pos, x_, 4 * n * sizeof(float));
        return true;
    }

    // Captures `body` once into a graph and launches it; later calls launch the instance.
    template <class F>
    bool run_graph(cudaGraphExec_t& exec, F&& body) {
        if (!exec) {
            if (cudaStreamBeginCapture(stream_, cudaStreamCaptureModeRelaxed) != cudaSuccess)
                return fail("cannot begin a graph capture");
            const bool ok = body();
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(stream_, &g);
            if (!ok || ce != cudaSuccess) {
                if (g) cudaGraphDestroy(g);
                return ok ? fail(std::string("graph capture: ") + cudaGetErrorString(ce)) : false;
            }
            const cudaError_t ci = cudaGraphInstantiateWithFlags(&exec, g, cudaGraphInstantiateFlagUseNodePriority);
            cudaGraphDestroy(g);
            if (ci != cudaSuccess) return fail(std::string("graph instantiate: ") + cudaGetErrorString(ci));
        }
        DS_CUDA(core::window_sync::timed_graph_launch(exec, stream_));
        return true;
    }

    int graph_row(int T) const { return T - 1; }

    bool run_head(int il, int64_t pos, int32_t token, bool with_prev_tail, int T = 1) {
        const size_t lossy = lossy_ ? (size_t) g_.n_layers * 2 * kMaxWindow : 0;
        return run_graph(head_g_[lossy + (((size_t) graph_row(T) * g_.n_layers) + il) * 2 + (with_prev_tail ? 1 : 0)],
                         [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T, true); });
    }
    bool run_tail(int il, int64_t pos, int T = 1) {
        return run_graph(tail_g_[(size_t) graph_row(T) * g_.n_layers + il], [&]() { return enqueue_tail(il, pos, stream_, T); });
    }
    bool run_loop_head(int p, int il, int64_t pos, int32_t token, bool with_prev_tail, int T, bool allow_tap) {
        const DsLoopAdapter& la = *m_.loop_adapter();
        const size_t np = (size_t) la.passes(), cl = (size_t) la.core_len();
        const size_t lossy = lossy_ ? (size_t) kMaxWindow * np * cl * 2 : 0;
        const size_t idx =
            lossy + ((((size_t) graph_row(T) * np + (size_t) p) * cl + (size_t) (il - la.core_start())) * 2 +
                     (with_prev_tail ? 1 : 0));
        return run_graph(loop_head_g_[idx],
                         [&]() { return enqueue_head(il, pos, token, stream_, with_prev_tail, T, allow_tap); });
    }
    bool run_loop_tail(int p, int il, int64_t pos, int T) {
        const DsLoopAdapter& la = *m_.loop_adapter();
        const size_t np = (size_t) la.passes(), cl = (size_t) la.core_len();
        const size_t idx = ((size_t) graph_row(T) * np + (size_t) p) * cl + (size_t) (il - la.core_start());
        return run_graph(loop_tail_g_[idx], [&]() { return enqueue_tail(il, pos, stream_, T); });
    }

    // Feeds a short prompt or tail through decode windows without lending the VRAM expert tier.
    // Uses kMaxWindow-sized windows when CUDA graphs are available; falls back to 1 token when dumping or without graphs.
    bool step_prompt_tokens(const int32_t* tokens, int n, int64_t pos, const std::function<void(int)>& progress,
                            const std::function<bool()>& stop, std::string& err) {
        const bool can_win = dump_dir_.empty() && op_[0] && op_[0]->graph_capable() &&
                             (!split_ || (op_[(size_t) head_] && op_[(size_t) head_]->graph_capable()));
        const int wmax = can_win ? kMaxWindow : 1;
        for (int i = 0; i < n;) {
            const int w = std::min(wmax, n - i);
            if (!step(tokens + i, w, pos + i, false, nullptr, nullptr, err)) return false;
            i += w;
            if (progress) progress(i);
            if (stop && stop()) break;
        }
        return true;
    }

    bool step(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out, std::string& err) {
        err_.clear();
        bool ok = flush_features(pos, err_) && step_impl(tokens, T, pos, want_out, next, logits_out);
        if (ok && drafter_) {
            feat_pos0_ = pos;
            feat_n_ = T;
        }
        if (!ok) err = err_.empty() ? "deepseek41: step failed" : err_;
        return ok;
    }

    // Rows of a window past `pos` were not accepted: the compressor state keeps only the ones before it. A later position
    // than `pos` drops out of the n-gram history.
    void note_decode_tokens(const int32_t* tokens, int T, int64_t pos) {
        if (!m_.loop_active()) return;
        const int32_t te = m_.loop_adapter()->think_end_id();
        if (te < 0) return;
        if (think_end_pos_ >= 0 && pos <= think_end_pos_) think_end_pos_ = -1;
        if (think_end_pos_ < 0) {
            for (int t = 0; t < T; ++t) {
                if (pos + t >= gen_pos0_ && tokens[t] == te) {
                    think_end_pos_ = pos + t;
                    break;
                }
            }
        }
    }

    bool apply_loop_cd_rows(float* x_rows, const float* prev_rows, int T, int64_t pos, cudaStream_t st) {
        const DsLoopAdapter& la = *m_.loop_adapter();
        const size_t n = (size_t) g_.n_embd;
        const auto row_omega = [&](int t) {
            const int64_t p = pos + t;
            const int64_t gen = std::max<int64_t>(0, p - gen_pos0_);
            const bool after_think = think_end_pos_ >= 0 && p >= think_end_pos_;
            return la.effective_cd_omega(gen, after_think);
        };
        const float w0 = row_omega(0);
        bool uniform = true;
        for (int t = 1; t < T; ++t)
            if (row_omega(t) != w0) { uniform = false; break; }
        if (uniform) {
            if (w0 == 0.0f) return true;
            return ds41_loop_cd(x_rows, prev_rows, w0, T, kHcMult, (int) n, x_rows, st);
        }
        for (int t = 0; t < T; ++t) {
            const float wt = row_omega(t);
            if (wt == 0.0f) continue;
            const size_t off = (size_t) t * kHcMult * n;
            if (!ds41_loop_cd(x_rows + off, prev_rows + off, wt, 1, kHcMult, (int) n, x_rows + off, st)) return false;
        }
        return true;
    }

    void sync_rewind(int64_t pos) {
        last_drawn_.drawn = false;
        if (pos == 0) {
            whole_from_ = 0;
            kv_valid_ = 0;
            gen_pos0_ = 0;
            think_end_pos_ = -1;
            has_sampling_ = false;
        } else {
            if (think_end_pos_ >= 0 && pos <= think_end_pos_) think_end_pos_ = -1;
            if (pos < gen_pos0_) gen_pos0_ = pos;
        }
        if (prefill_ && (pos == 0 || (int64_t) hist_.size() > pos)) prefill_->cancel_ahead();
        for (int c = 0; c < nc_; ++c) {   // the window bookkeeping runs on the card whose caches it commits
            ToCard there(*this, c);
            if (!op_[(size_t) c]) continue;
            op_[(size_t) c]->commit_window(pos, stream_);
            if (pos == 0) op_[(size_t) c]->trim_positions();
        }
        if (pos == 0 && drafter_) drafter_->reset(dwin_);
        if (pos > 0 && (int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    }



    // A window's start before its layers, as step_impl's: the history, the positions staged, the rows' embeddings in the four
    // streams (h_emb4_; row 0's may have been made while the drafter ran) and their Engram reads.
    bool batch_prologue(const int32_t* tokens, int T, int64_t pos, bool card0_only) {
        const size_t n = (size_t) g_.n_embd;
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
        if (pos > 0 && (int64_t) hist_.size() < pos)
            return fail("positions must be consecutive from 0 (the session keeps one sequence)");
        const int c_end = card0_only ? 1 : nc_;
        if (pos == 0) {
            whole_from_ = 0;
            for (int c = 0; c < c_end; ++c) op_[(size_t) c]->reset();
            if (drafter_) drafter_->reset(dwin_);
        }
        {
            // the driver waits for the batch stream only, the head card's: with a split the first card's staged rows
            // and the last window's queued compressions must be read on that card's stream here instead
            std::string se;
            for (int c = 0; c < c_end; ++c) {
                if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
                if (split_ && core::window_sync::host_sync(stream_on(c)) != cudaSuccess) return fail("the staged rows did not land");
            }
        }
        fused_ = true;
        staged_ = false;
        const int from = take_row0(tokens[0], pos) ? 1 : 0;
        for (int t = from; t < T; ++t) {
            float* row = h_emb4_ + (size_t) t * kHcMult * n;
            std::string e;
            if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
            for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
        }
        hist_.resize((size_t) pos);
        hist_.insert(hist_.end(), tokens, tokens + T);
        kv_valid_ = (int64_t) hist_.size();
        if (!m_.pack().engram.layers.empty() && from < T) {
            engram_issue(tokens + from, T - from, pos + from, from, 1, true);
            engram_issue(tokens + from, T - from, pos + from, from, 1, false);
        }
        return true;
    }

    // Runs layers [il_lo, il_hi) of a batch window on the card that owns them. When `allow_cross_stage` is true
    // (serial batch_layers), handles the mid-cut hand-off and cross-card drafter staging inline; when false
    // (2-stage split pipeline), stage 0 and stage 1 run on separate threads without touching the other card.
    bool batch_layers_range(const model::BatchView& v, int il_lo, int il_hi, bool allow_cross_stage) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        void* st = stream_;
        const auto seg = [&](int i) { return static_cast<Session*>(v.ss[i]); };
        const auto row0 = [&](int i) { return (size_t) v.w.segs[(size_t) i].row0; };
        const auto rows = [&](int i) { return v.w.segs[(size_t) i].rows; };
        const EngramInfo& en = m_.pack().engram;
        HcArgs hca;
        hca.n_embd = (int) n;
        hca.rms_eps = 1e-20f;
        hca.hc_eps = g_.hc_eps;
        hca.sinkhorn_iters = g_.sinkhorn_iters;
        RouterArgs ra;
        ra.n_expert = g_.n_expert;
        ra.n_embd = (int) n;
        ra.k = g_.n_used;
        ra.weight_scale = g_.weight_scale;
        std::string err;
        if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router on this card's stream
        const int32_t* wpos[2] = {nullptr, nullptr};
        const auto run_batch_layer = [&](int il, bool expand, bool allow_tap, bool first_pass = true) -> bool {
            if (allow_cross_stage && split_ && il == xcut_ && card_ != head_) {   // card 0's part ends here: its last expansion lands on card 0, then the rows cross
                hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, st);
                if (!hand_off_rows(R)) return false;
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));   // the last staging has read the head's rows
                set_card(head_);
                st = stream_;
                if (lossy_) lossy_->publish_held(stream_);
                if (drafter_ && drafter_card_ == head_)
                    for (int i = 0; i < v.n; ++i)
                        if (!carry_feature_slots(*seg(i), rows(i), 0, head_)) return false;
            }
            const size_t card = m_.card_of(il);   // the follower sessions' rows on the card that runs this layer
            if (expand) hc_post(ffn_sum_, x2_, coef_f_[(il - 1) & 1], kHcCoef, R, (int) n, x_, st);
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                EngramArgs ea;
                ea.n_embd = (int) n;
                for (int i = 0; i < v.n; ++i) {
                    Session* s = seg(i);
                    if (!s->engram_rows_of(k, rows(i), err)) return fail(err);
                    if (!s->engram_project_of(il, rows(i), st, s->erow_d_on(k, (int) card), s->eq8_on(k, (int) card),
                                             s->ekv_on(k, (int) card)))
                        return fail("layer " + std::to_string(il) + " has no Engram tensors");
                    engram_apply(s->ekv_on(k, (int) card), (const float*) gw->ptr, nullptr, rows(i), ea, x_ + row0(i) * kHcMult * n, st);
                }
            }
            if (drafter_ && allow_tap) {
                // the batch's first taps on this card's rows wait for the last staging to have read them, and for the
                // last window's taps to have crossed the cut
                if (il == feat_first_on_[(size_t) card]) {
                    if (card == (size_t) drafter_card_) drafter_->after_staging(stream_);
                    else if (split_ && allow_cross_stage) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
                }
                if (const int slot = drafter_->feature_slot(il); slot >= 0)
                    for (int i = 0; i < v.n; ++i)
                        dspark_hc_mean(x_ + row0(i) * kHcMult * n, rows(i), (int) n, seg(i)->dfeat_on((int) card) + (size_t) slot * n, drafter_->feature_floats(), st);
            }
            const float* pre_prev = il > 0 ? coef_f_[(il - 1) & 1] : nullptr;
            float* coef_f = coef_f_[il & 1];
            DS_CUDA(cudaEventRecord(mix_ev_[0], stream_));
            if (pre_prev) {
                hc_pre_rms_norm(x_, pre_prev, kHcCoef, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
            } else {
                for (int t = 0; t < R; ++t) copy_rows(x_ + (size_t) t * kHcMult * n, cur_ + (size_t) t * n, (int) n, st);
                rms_norm(cur_, wf(il, "attn_norm.weight"), R, (int) n, g_.rms_eps, normed_, st);
            }
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[0], 0));
            hc_mixes(x_, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"), wf(il, "hc_attn_base.weight"), R, hca, hc_ws_,
                     coef_a_, mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[1], mix_st_));
            if (!wpos[card]) {   // the rows' positions on this card, once a window
                int32_t p[kBatchRows];
                for (int i = 0; i < v.n; ++i)
                    for (int t = 0; t < rows(i); ++t) p[row0(i) + (size_t) t] = (int32_t) (v.reqs[i].pos + t);
                wpos[card] = op_[card]->window_positions(p, R, st);
            }
            {
                LayerOps* segs[kBatchRows];
                int r0[kBatchRows], nr[kBatchRows];
                for (int i = 0; i < v.n; ++i) {
                    segs[i] = seg(i)->op_[card].get();
                    r0[i] = (int) row0(i);
                    nr[i] = rows(i);
                }
                if (!op_[card]->attention_rows(il, v.n, segs, r0, nr, R, wpos[card], normed_, attn_out_, st, err_)) return false;
            }
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[1], 0));
            hc_post(attn_out_, x_, coef_a_, kHcCoef, R, (int) n, x2_, st);
            DS_CUDA(cudaEventRecord(mix_ev_[2], stream_));
            DS_CUDA(cudaStreamWaitEvent(mix_st_, mix_ev_[2], 0));
            hc_mixes(x2_, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"), wf(il, "hc_ffn_base.weight"), R, hca, hc_ws_, coef_f,
                     mix_st_);
            DS_CUDA(cudaEventRecord(mix_ev_[3], mix_st_));
            hc_pre_rms_norm(x2_, coef_a_, kHcCoef, wf(il, "ffn_norm.weight"), R, (int) n, g_.rms_eps, cur_, normed_, st);
            DS_CUDA(cudaEventRecord(row_ev_[0], stream_));
            DS_CUDA(cudaStreamWaitEvent(row_st_, row_ev_[0], 0));
            ops_->stage_rows(R, normed_, row_st_);
            DS_CUDA(cudaEventRecord(row_ev_[1], row_st_));
            if (lossy_) {   // the lossy routing flags: the experts the GPUs hold, as a solo window routes
                ra.held = lossy_->held_tabs(il);
                ra.prior = lossy_->route_prior();
            }
            router(normed_, wf(il, "ffn_gate_inp.weight"), wf(il, "exp_probs_b.bias"), R, ra, rlogits_, ids_, rw_, st);
            if (lossy_ && lossy_->route_tail_skip() > 0)
                kernels::route_tail_skip(ids_, rw_, ra.held, R * g_.n_used, g_.n_used, lossy_->route_tail_skip(), g_.n_expert,
                                         lossy_->route_counts(), st);
            DS_CUDA(cudaStreamWaitEvent(stream_, row_ev_[1], 0));
            ops_->stage_ids(R, ids_, st);
            DS_CUDA(cudaStreamWaitEvent(stream_, mix_ev_[3], 0));
            if (!ops_->shared_expert_window(il, R, normed_, sh_out_, st, err_)) return false;
            if (il == 0 || (split_ && il == xcut_ && first_pass)) ops_->begin_token(v.reqs[0].pos, R);
            if (drafter_ && allow_tap && il == feat_last_) {
                // every target row is in the sessions' feature rows: the drafter stages one session's beside the window (it
                // holds one staging); the others' go in when they next draft (inject), as a window that could not stage
                Session* s = seg(v.n - 1);
                // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the last
                // staging that still reads the drafter's rows. In split-pipeline mode card 1 never touches card 0's
                // drafter; flush_features() injects every session's taps cleanly on card 0 during draft_batch().
                const bool crossed = allow_cross_stage && split_ && drafter_card_ == 0 && card == 1;
                if (crossed) {
                    drafter_->after_staging(stream_on(drafter_card_));
                    if (!carry_feature_slots(*s, rows(v.n - 1), 1, 0)) return false;
                }
                if (card == (size_t) drafter_card_ || crossed) {
                    ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                    std::string se;
                    DS_CUDA(cudaEventRecord(s->feat_ev_on(drafter_card_), stream_));
                    s->staged_ = drafter_->stage(s->dwin_, v.reqs[v.n - 1].pos, rows(v.n - 1), s->dfeat_on(drafter_card_), s->feat_ev_on(drafter_card_), se);
                    if (!se.empty()) return fail(se);
                }
            }
            if (!ops_->routed_shared_window(il, R, rw_, ffn_sum_, sh_out_, st, err_)) return false;
            return true;
        };

        if (!m_.loop_active() || il_hi <= m_.loop_adapter()->core_start()) {
            for (int il = il_lo; il < il_hi; ++il) {
                const bool expand = il > 0 && !(split_ && il == xcut_);
                if (!run_batch_layer(il, expand, true)) return false;
            }
            return true;
        }

        const DsLoopAdapter& la = *m_.loop_adapter();
        const int cs = la.core_start(), ce = la.core_end(), n_passes = la.passes();
        for (int il = il_lo; il < cs; ++il) {
            const bool expand = il > 0 && !(split_ && il == xcut_);
            if (!run_batch_layer(il, expand, true)) return false;
        }
        if (split_ && cs == xcut_) {
            if (allow_cross_stage) {
                hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, st);
                if (!hand_off_rows(R)) return false;
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
                set_card(head_);
                st = stream_;
                if (lossy_) lossy_->publish_held(stream_);
                if (drafter_ && drafter_card_ == head_)
                    for (int i = 0; i < v.n; ++i)
                        if (!carry_feature_slots(*seg(i), rows(i), 0, head_)) return false;
            }
        } else {
            // Materialize prelude's last layer expansion into x_ before saving anchor.
            hc_post(ffn_sum_, x2_, coef_f_[(cs - 1) & 1], kHcCoef, R, (int) n, x_, st);
        }
        DS_CUDA(cudaMemcpyAsync(loop_anchor_, x_, (size_t) R * kHcMult * n * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
        DS_CUDA(cudaMemcpyAsync(loop_anchor_pre_, coef_f_[(cs - 1) & 1], (size_t) R * kHcCoef * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream_));
        const auto set_batch_loop = [&](int pass, bool lora_on) {
            ops_->set_loop_state(pass, lora_on);
            for (int i = 0; i < v.n; ++i) seg(i)->op_[(size_t) head_]->set_loop_state(pass, lora_on);
        };
        struct BatchLoopReset {
            decltype(set_batch_loop)& fn;
            ~BatchLoopReset() { fn(0, false); }
        } batch_loop_reset{set_batch_loop};

        for (int p = 0; p < n_passes; ++p) {
            if (p >= 1) {
                if (loop_prev_ && p == n_passes - 1)
                    DS_CUDA(cudaMemcpyAsync(loop_prev_, x_, (size_t) R * kHcMult * n * sizeof(float),
                                            cudaMemcpyDeviceToDevice, stream_));
                const DsEntryWeights* ew = la.entry_for_pass(p);
                if (!ew || !ds41_entry_apply(loop_anchor_, x_, ew->gs, ew->gm, ew->a, ew->b, ew->rank, ew->is_zero,
                                             R, kHcMult, (int) n, x_, loop_entry_sc_, stream_))
                    return fail("deepseek41: batch loop entry_apply failed");
                DS_CUDA(cudaMemcpyAsync(coef_f_[(cs - 1) & 1], loop_anchor_pre_, (size_t) R * kHcCoef * sizeof(float),
                                        cudaMemcpyDeviceToDevice, stream_));
            }
            set_batch_loop(p, (p >= 1) || la.control());
            const bool last_pass = (p == n_passes - 1);
            for (int il = cs; il < ce; ++il)
                if (!run_batch_layer(il, il > cs, last_pass, p == 0)) return false;
            hc_post(ffn_sum_, x2_, coef_f_[(ce - 1) & 1], kHcCoef, R, (int) n, x_, st);
        }
        set_batch_loop(0, false);
        if (loop_prev_ && la.cd_active()) {
            for (int i = 0; i < v.n; ++i) {
                seg(i)->note_decode_tokens(v.reqs[i].tokens, rows(i), v.reqs[i].pos);
                const size_t off = (size_t) row0(i) * kHcMult * n;
                if (!seg(i)->apply_loop_cd_rows(x_ + off, loop_prev_ + off, rows(i), v.reqs[i].pos, stream_))
                    return fail("deepseek41: batch loop_cd failed");
            }
        }
        set_batch_loop(0, (n_passes > 1) || la.control());
        for (int il = ce; il < il_hi; ++il)
            if (!run_batch_layer(il, il > ce, true)) return false;
        return true;
    }

    // A batch window's layers and head on this session's scratch: every row through the mixes, norms, router, experts and
    // head; each segment's attention through its own session's layer ops (its caches, ring and compressor state, the same
    // calls as its solo window of that many rows), its Engram rows and drafter rows into its own buffers.
    bool batch_layers(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(0);
        if (!batch_layers_range(v, 0, g_.n_layers, /*allow_cross_stage=*/true)) return false;
        void* st = stream_;
        if (!m_.loop_active() || m_.loop_adapter()->core_end() < g_.n_layers)
            hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
        dense_f32(*m_.tensor("output.weight"), normed_, q8_, blogits_, (int) n, g_.n_vocab, R, st);
        for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        return true;   // the leader stays on the head card, where its take and draw are served from
    }

    // Split-pipeline stage 0 (card 0 only): layers [0, xcut_), last expansion, hand-off out, and card 0 tier pump.
    bool batch_layers_stage0(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(0);
        if (!batch_layers_range(v, 0, xcut_, /*allow_cross_stage=*/false)) return false;
        hc_post(ffn_sum_, x2_, coef_f_[(xcut_ - 1) & 1], kHcCoef, R, (int) n, x_, stream_);
        if (!hand_off_out(R)) return false;
        op_[0]->end_window();
        return true;
    }

    // Split-pipeline stage 1 (card 1 only): hand-off in, layers [xcut_, L), head, and card 1 tier pump.
    bool batch_layers_stage1(const model::BatchView& v) {
        const size_t n = (size_t) g_.n_embd;
        const int R = v.w.rows;
        set_card(head_);
        if (!hand_off_in(R)) return false;
        if (!batch_layers_range(v, xcut_, g_.n_layers, /*allow_cross_stage=*/false)) return false;
        void* st = stream_;
        if (!m_.loop_active() || m_.loop_adapter()->core_end() < g_.n_layers)
            hc_post(ffn_sum_, x2_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, x_, st);
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, R, (int) n, cur_, st);
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, R, (int) n, g_.rms_eps, normed_, st);
        dense_f32(*m_.tensor("output.weight"), normed_, q8_, blogits_, (int) n, g_.n_vocab, R, st);
        op_[(size_t) head_]->end_window();
        return true;   // the leader stays on the head card, where its take and draw are served from
    }

    // `T` rows at pos..; with T > 1 every row's pick lands in next[T] and the rows stay until a later call drops those past it.
    bool step_impl(const int32_t* tokens, int T, int64_t pos, bool want_out, int32_t* next, float* logits_out) {
        const size_t n = (size_t) g_.n_embd;
        struct EndOnFirst {   // every entry point is served from the first card: the window ends where it began
            Session& s;
            ~EndOnFirst() { s.set_card(0); }
        } end_on_first{*this};
        set_card(0);
        void* st = stream_;
        if (!prefillp::may_resume(pos, (int64_t) hist_.size(), whole_from_)) return fail(kSkippedRows);
        if (T > 1 && !dump_dir_.empty()) return fail("deepseek41: a decode window cannot run with tensor dumps");
        if (pos > 0 && (int64_t) hist_.size() < pos)
            return fail("positions must be consecutive from 0 (the session keeps one sequence)");
        if (pos == 0) {
            whole_from_ = 0;
            for (int c = 0; c < nc_; ++c) op_[(size_t) c]->reset();
            if (drafter_) drafter_->reset(dwin_);
        }
        {
            std::string se;
            for (int c = 0; c < nc_; ++c)
                if (!op_[(size_t) c]->stage_token(pos, T, stream_on(c), se)) return fail(se);
        }
        if (lossy_) lossy_->publish_held(stream_);   // ahead of the window's first router, on each card's stream
        if (split_ && cs_[(size_t) head_].lossy) cs_[(size_t) head_].lossy->publish_held(cs_[(size_t) head_].stream);
        const bool graphs =
            dump_dir_.empty() && op_[(size_t) 0]->graph_capable() && (!split_ || op_[(size_t) head_]->graph_capable());
        fused_ = graphs;

        // embeddings, each repeated into the four streams; row 0's may have been made while the drafter ran
        const int from = take_row0(tokens[0], pos) ? 1 : 0;
        for (int t = from; t < T; ++t) {
            float* row = h_emb4_ + (size_t) t * kHcMult * n;
            std::string e;
            if (!m_.embedding_row(tokens[t], row, e)) return fail(e);
            for (int s = 1; s < kHcMult; ++s) std::copy(row, row + n, row + (size_t) s * n);
        }
        DS_CUDA(cudaMemcpyAsync(x_, h_emb4_, n * kHcMult * T * sizeof(float), cudaMemcpyHostToDevice, stream_));
        hist_.resize((size_t) pos);   // a position before the end drops the rejected rows of a window
        hist_.insert(hist_.end(), tokens, tokens + T);
        kv_valid_ = (int64_t) hist_.size();
        dump("hc_init", -1, pos, x_, 4 * n * sizeof(float));

        // Engram rows of the window's rows not asked for with the drafts, requested now so the SSD reads overlap layer 0:
        // the first Engram layer's before layer 0's head; the others' once it is launched, since a request right after
        // another waits while the reader hands out that one's reads.
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        const auto engram_ask = [&](bool first) {
            if (!en.layers.empty() && from < T) engram_issue(tokens + from, T - from, pos + from, from, 1, first);
        };
        engram_ask(true);

        const int32_t token = tokens[0];
        bool tail_pending = false;
        std::string err;

        // A layer's rows are dequantized into mapped memory that its projection reads, so no copy waits behind the
        // expert copies. The projection of an Engram layer past layer 1 runs one layer ahead, behind that layer's head,
        // while its experts run; the Engram layer's head then only adds the result.
        const auto engram_rows = [&](size_t k) { return engram_rows_of(k, T, err); };
        const auto engram_project = [&](size_t k, int il, void* s) { return engram_project_of(il, T, s, erow_d_[k], eq8_[k], ekv_[k]); };

        const int prelude_end = m_.loop_active() ? m_.loop_adapter()->core_start() : g_.n_layers;
        for (int il = 0; il < prelude_end; ++il) {
            const int card_run = m_.card_of(il);   // the card current runs this layer
            if (split_ && il == xcut_) {   // the window crosses to the head card: its last tail, the rows, the taps
                if (tail_pending) {
                    if (!run_tail(il - 1, pos, T)) return false;
                    tail_pending = false;
                }
                if (!hand_off_rows(T)) return false;
                // the drafter's rows on the head card must not change while one stage still reads them
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
                set_card(head_);
                st = stream_;
                if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
            }

            // the window's first taps on this card's rows wait for the last staging to have read them, and for the
            // last window's taps to have crossed the cut
            if (drafter_ && il == feat_first_on_[(size_t) card_run]) {
                if (card_run == drafter_card_) drafter_->after_staging(stream_);
                else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
            }

            // Engram
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il) continue;
                if (engram_ahead(il)) {
                    DS_CUDA(cudaStreamWaitEvent(stream_, eng_ev_[k], 0));
                    continue;
                }
                if (tail_pending) {
                    if (!run_tail(il - 1, pos, T)) return false;
                    tail_pending = false;
                }
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!engram_rows(k)) return fail(err);
                dump("engram_rows", il, pos, erow_d_[k], (size_t) n_cols * T * 256 * sizeof(float));
                if (!gw || !engram_project(k, il, st)) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                dump("engram_kv", il, pos, ekv_[k], 5 * n * sizeof(float));
                EngramArgs ea;
                ea.n_embd = (int) n;
                engram_apply(ekv_[k], (const float*) gw->ptr, nullptr, T, ea, x_, st);
                dump("engram_out", il, pos, x_, 4 * n * sizeof(float));
            }

            // the later Engram layers' reads and the tier's bookkeeping (promotions that land) run while the first head does
            if (!graphs) {
                if (!enqueue_head(il, pos, token, st, false)) return false;
                if (il == 0) engram_ask(false);
                if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
                if (!ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_)) return false;
                if (!enqueue_tail(il, pos, st)) return false;
            } else {
                if (!run_head(il, pos, token, tail_pending, T)) return false;
                if (il == 0) engram_ask(false);
                if (il == 0 || (split_ && il == xcut_)) ops_->begin_token(pos, T);
                tail_pending = true;
                if (drafter_ && il == feat_last_) {   // every target row of the window is in the drafter's rows: their latents are made beside it
                    // a drafter on the first card reads no cross there: card 1's taps cross here instead, behind the
                    // last staging that still reads the drafter's rows
                    const bool crossed = split_ && drafter_card_ == 0 && card_run == 1;
                    if (crossed) {
                        drafter_->after_staging(stream_on(drafter_card_));
                        if (!carry_feature_slots(*this, T, 1, 0)) return false;
                    }
                    if (card_run == drafter_card_ || crossed) {
                        ToCard dc(*this, drafter_card_);   // stage() runs with the drafter's card current
                        std::string se;
                        DS_CUDA(cudaEventRecord(feat_ev_, stream_));
                        staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
                        if (!se.empty()) return fail(se);
                    }
                }
                {
                    ToCard ahead(*this, m_.card_of(il + 1));   // the projection's rows, scratch and wait stand on the card that runs the layer
                    for (size_t k = 0; k < en.layers.size(); ++k) {
                        if (en.layers[k] != il + 1 || !engram_ahead(il + 1)) continue;
                        if (!engram_rows(k)) return fail(err);
                        DS_CUDA(cudaEventRecord(eng_go_, stream_));
                        DS_CUDA(cudaStreamWaitEvent(eng_st_, eng_go_, 0));
                        if (!engram_project(k, il + 1, eng_st_)) return fail("layer " + std::to_string(il + 1) + " has no Engram tensors");
                        DS_CUDA(cudaEventRecord(eng_ev_[k], eng_st_));
                    }
                }
                if (T == 1 ? !ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                           : !ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_))
                    return false;
            }
        }
        if (m_.loop_active()) {
            const DsLoopAdapter& la = *m_.loop_adapter();
            const int cs = la.core_start(), ce = la.core_end(), n_passes = la.passes();
            if (tail_pending) {
                if (!run_tail(cs - 1, pos, T)) return false;
                tail_pending = false;
            }
            if (split_ && cs == xcut_) {
                if (!hand_off_rows(T)) return false;
                if (drafter_ && drafter_card_ == head_) drafter_->after_staging(stream_on(head_));
                set_card(head_);
                st = stream_;
                if (drafter_ && drafter_card_ == head_ && !carry_feature_slots(*this, T, 0, head_)) return false;
            }
            DS_CUDA(cudaMemcpyAsync(loop_anchor_, x_, (size_t) T * kHcMult * n * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_));
            DS_CUDA(cudaMemcpyAsync(loop_anchor_pre_, coef_f_[(cs - 1) & 1], (size_t) T * kHcCoef * sizeof(float),
                                    cudaMemcpyDeviceToDevice, stream_));
            struct SoloLoopReset {
                LayerOps* op;
                ~SoloLoopReset() { op->set_loop_state(0, false); }
            } solo_loop_reset{ops_};
            const auto wait_feat_first = [&](int il) -> bool {
                if (drafter_ && il == feat_first_on_[(size_t) head_]) {
                    if (head_ == drafter_card_) drafter_->after_staging(stream_);
                    else if (split_) DS_CUDA(cudaStreamWaitEvent(stream_, feat_xfer_ev_on(drafter_card_), 0));
                }
                return true;
            };
            const auto stage_drafter_if_last = [&](int il) -> bool {
                if (!drafter_ || il != feat_last_) return true;
                const bool crossed = split_ && drafter_card_ == 0 && head_ == 1;
                if (crossed) {
                    drafter_->after_staging(stream_on(drafter_card_));
                    if (!carry_feature_slots(*this, T, 1, 0)) return false;
                }
                if (head_ == drafter_card_ || crossed) {
                    ToCard dc(*this, drafter_card_);
                    std::string se;
                    DS_CUDA(cudaEventRecord(feat_ev_, stream_));
                    staged_ = drafter_->stage(dwin_, pos, T, dfeat_, feat_ev_, se);
                    if (!se.empty()) return fail(se);
                }
                return true;
            };
            const auto run_routed = [&](int il) -> bool {
                if (fused_) {
                    return T == 1 ? ops_->routed_and_shared_staged(il, normed_, ids_, rw_, ffn_sum_, sh_out_, st, err_)
                                  : ops_->routed_shared_window(il, T, rw_, ffn_sum_, sh_out_, st, err_);
                }
                return ops_->routed_experts_staged(il, normed_, ids_, rw_, moe_out_, st, err_);
            };
            for (int p = 0; p < n_passes; ++p) {
                if (p >= 1) {
                    if (loop_prev_ && p == n_passes - 1)
                        DS_CUDA(cudaMemcpyAsync(loop_prev_, x_, (size_t) T * kHcMult * n * sizeof(float),
                                                cudaMemcpyDeviceToDevice, stream_));
                    const DsEntryWeights* ew = la.entry_for_pass(p);
                    if (!ew || !ds41_entry_apply(loop_anchor_, x_, ew->gs, ew->gm, ew->a, ew->b, ew->rank, ew->is_zero,
                                                 T, kHcMult, (int) n, x_, loop_entry_sc_, stream_))
                        return fail("deepseek41: decode loop entry_apply failed");
                    DS_CUDA(cudaMemcpyAsync(coef_f_[(cs - 1) & 1], loop_anchor_pre_,
                                            (size_t) T * kHcCoef * sizeof(float), cudaMemcpyDeviceToDevice, stream_));
                }
                ops_->set_loop_state(p, (p >= 1) || la.control());
                const bool last_pass = (p == n_passes - 1);
                bool core_tail = false;
                for (int il = cs; il < ce; ++il) {
                    if (last_pass && !wait_feat_first(il)) return false;
                    if (!graphs) {
                        if (!enqueue_head(il, pos, token, st, false, T, last_pass)) return false;
                        if (last_pass && !stage_drafter_if_last(il)) return false;
                        if (!run_routed(il)) return false;
                        if (!enqueue_tail(il, pos, st, T)) return false;
                    } else {
                        if (!run_loop_head(p, il, pos, token, core_tail, T, last_pass)) return false;
                        core_tail = true;
                        if (last_pass && !stage_drafter_if_last(il)) return false;
                        if (!run_routed(il)) return false;
                    }
                }
                if (core_tail && !run_loop_tail(p, ce - 1, pos, T)) return false;
            }
            ops_->set_loop_state(0, false);
            if (loop_prev_ && la.cd_active()) {
                note_decode_tokens(tokens, T, pos);
                if (!apply_loop_cd_rows(x_, loop_prev_, T, pos, stream_))
                    return fail("deepseek41: decode loop_cd failed");
            }
            ops_->set_loop_state(0, (n_passes > 1) || la.control());
            tail_pending = false;
            for (int il = ce; il < g_.n_layers; ++il) {
                if (!wait_feat_first(il)) return false;
                if (!graphs) {
                    if (!enqueue_head(il, pos, token, st, false, T, true)) return false;
                    if (!stage_drafter_if_last(il)) return false;
                    if (!run_routed(il)) return false;
                    if (!enqueue_tail(il, pos, st, T)) return false;
                } else {
                    if (!run_head(il, pos, token, tail_pending, T)) return false;
                    tail_pending = true;
                    if (!stage_drafter_if_last(il)) return false;
                    if (!run_routed(il)) return false;
                }
            }
        }
        if (tail_pending && !run_tail(g_.n_layers - 1, pos, T)) return false;
        if (!want_out && !next && !logits_out) {
            for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
            for (int c = 0; c < nc_; ++c) DS_CUDA(core::window_sync::host_sync(stream_on(c)));
            return true;
        }

        // head: collapse with the last FFN's pre-mix, norm, Q6_K output matrix
        hc_pre(x_, coef_f_[(g_.n_layers - 1) & 1], kHcCoef, T, (int) n, cur_, st);
        dump("hc_out", -1, pos, cur_, n * sizeof(float));
        rms_norm(cur_, (const float*) m_.tensor("output_norm.weight")->ptr, T, (int) n, g_.rms_eps, normed_, st);
        dump("result_norm", -1, pos, normed_, n * sizeof(float));
        const DevTensor* head = m_.tensor("output.weight");
        dense_f32(*head, normed_, q8_, logits_, (int) n, g_.n_vocab, T, st);
        for (int c = 0; c < nc_; ++c) { ToCard there(*this, c); op_[(size_t) c]->end_window(); }
        if (T > 1) {
            if (draw_kernel_) {
                if (sampling_.n_drawn > 0)
                    DS_CUDA(cudaMemcpyAsync(d_drawn_, h_drawn_, sizeof(DrawnPack), cudaMemcpyHostToDevice, stream_));
                kernels::sample_tokens(logits_, T, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            } else {
                argmax_rows(logits_, T, g_.n_vocab, am_dev_, am_ws_, st);
            }
            DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
            if (logits_out) DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) T * g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
            DS_CUDA(core::window_sync::host_sync(stream_));
            std::copy(h_next_, h_next_ + T, next);
            return true;
        }
        if (next) {
            if (draw_kernel_)
                kernels::sample_tokens(logits_, 1, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sampling_, am_dev_, st);
            else
                argmax_index(logits_, g_.n_vocab, am_dev_, am_ws_, st);
            DS_CUDA(cudaMemcpyAsync(h_next_, am_dev_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
        if (logits_out)
            DS_CUDA(cudaMemcpyAsync(logits_out, logits_, (size_t) g_.n_vocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        DS_CUDA(core::window_sync::host_sync(stream_));
        if (next) *next = *h_next_;
        return true;
    }

    // ---- gpu-mode split: the current card's state stands in the members, the other card's in its CardState (the
    // hy4flash session's pattern). cs_[c] holds card c's state while another card is current; while its own card is,
    // it keeps a stale duplicate and must not be read: use the resolvers below. set_card rotates the two and makes its
    // device current; without a split it does nothing at all.
    struct CardState {
        int dev = 0;
        cudaStream_t stream = nullptr, mix_st = nullptr, row_st = nullptr, eng_st = nullptr;
        cudaEvent_t mix_ev[4] = {}, row_ev[2] = {}, eng_go = nullptr, feat_ev = nullptr, feat_xfer_ev = nullptr;
        std::vector<cudaEvent_t> eng_ev;
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn_out = nullptr, *moe_out = nullptr,
              *sh_out = nullptr, *ffn_sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr},
              *hc_ws = nullptr, *rlogits = nullptr, *rw = nullptr;
        int32_t* ids = nullptr;
        void* q8 = nullptr;
        std::vector<float*> erow_d, ekv;
        std::vector<void*> eq8;
        std::vector<cudaGraphExec_t> head_g, tail_g;
        float* dfeat = nullptr;
        core::ExpertTier* lossy = nullptr;
        std::vector<void*> allocs;
        LayerOps* ops = nullptr;
    };

    void set_card(int to) {
        if (!split_) return;
        if (to == card_) { cudaSetDevice(cs_[(size_t) to].dev); return; }
        CardState& k = cs_[(size_t) card_];
        CardState& g = cs_[(size_t) to];
#define CARRY(f)               \
        do {                   \
            std::swap(f##_, k.f); \
            std::swap(f##_, g.f); \
        } while (0)
        CARRY(stream); CARRY(mix_st); CARRY(row_st); CARRY(eng_st);
        CARRY(eng_go); CARRY(feat_ev); CARRY(feat_xfer_ev);
        for (int q = 0; q < 4; ++q) { std::swap(mix_ev_[q], k.mix_ev[q]); std::swap(mix_ev_[q], g.mix_ev[q]); }
        for (int q = 0; q < 2; ++q) { std::swap(row_ev_[q], k.row_ev[q]); std::swap(row_ev_[q], g.row_ev[q]); }
        for (int q = 0; q < 2; ++q) { std::swap(coef_f_[q], k.coef_f[q]); std::swap(coef_f_[q], g.coef_f[q]); }
        CARRY(x); CARRY(x2); CARRY(cur); CARRY(normed); CARRY(attn_out); CARRY(moe_out); CARRY(sh_out);
        CARRY(ffn_sum); CARRY(coef_a); CARRY(hc_ws); CARRY(rlogits); CARRY(rw); CARRY(ids); CARRY(q8);
        CARRY(dfeat); CARRY(lossy); CARRY(ops);
        CARRY(eng_ev); CARRY(allocs); CARRY(erow_d); CARRY(ekv); CARRY(eq8); CARRY(head_g); CARRY(tail_g);
#undef CARRY
        card_ = to;
        cudaSetDevice(cs_[(size_t) to].dev);
    }

    struct ToCard {
        Session& s;
        int was;
        ToCard(Session& s, int to) : s(s), was(s.card_) { s.set_card(to); }
        ~ToCard() { s.set_card(was); }
    };

    // One card's pieces, live or stored: never cs_[card_] itself.
    cudaStream_t stream_on(int c) const { return !split_ || c == card_ ? stream_ : cs_[(size_t) c].stream; }
    float* dfeat_on(int c) const { return !split_ || c == card_ ? dfeat_ : cs_[(size_t) c].dfeat; }
    cudaEvent_t feat_ev_on(int c) const { return !split_ || c == card_ ? feat_ev_ : cs_[(size_t) c].feat_ev; }
    cudaEvent_t feat_xfer_ev_on(int c) const {
        return !split_ || c == card_ ? feat_xfer_ev_ : cs_[(size_t) c].feat_xfer_ev;
    }
    float* ekv_on(size_t k, int c) const { return !split_ || c == card_ ? ekv_[k] : cs_[(size_t) c].ekv[k]; }
    float* erow_d_on(size_t k, int c) const { return !split_ || c == card_ ? erow_d_[k] : cs_[(size_t) c].erow_d[k]; }
    void* eq8_on(size_t k, int c) const { return !split_ || c == card_ ? eq8_[k] : cs_[(size_t) c].eq8[k]; }

    // The window's R rows and the last FFN's pre-mix cross to the head card, which runs the cut layer on: card 0's
    // part of the window is its last, so the copy waits for nothing but its own stream. Over the peer link where the
    // cards reach each other's memory, as a plain copy where both stand on one device (--diag-gpu-same), or through
    // pinned staging. Call it with card 0 current, before switching to the head card.
    // Card-0 half of a split hand-off (called with card 0 current): drains card 0's stream and, when there is no
    // peer link, stages x_ and coef_f_ into pinned host memory before stage 1 reads them on card 1.
    bool hand_off_out(int R) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        const CardState& o = cs_[(size_t) head_];
        if (!peer_ && cs_[0].dev != o.dev) {
            if (cudaMemcpyAsync(h_handoff_, x_, xb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
                cudaMemcpyAsync(h_coef_, coef_f_[pf], czb, cudaMemcpyDeviceToHost, stream_) != cudaSuccess)
                return fail("the rows' copy to the hand-off staging failed");
        }
        if (core::window_sync::host_sync(stream_) != cudaSuccess) return fail("the hand-off found card 0 still working");
        return true;
    }

    // Card-1 half of a split hand-off (called with card 1 / head_ current): pulls card 0's finished rows over the
    // peer link or from pinned host staging onto card 1's own stream without touching card 0's stream.
    bool hand_off_in(int R) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        const CardState& c0 = cs_[0];
        const int dst_dev = cs_[(size_t) head_].dev;
        if (peer_) {
            if (cudaMemcpyPeerAsync(x_, dst_dev, c0.x, c0.dev, xb, stream_) != cudaSuccess ||
                cudaMemcpyPeerAsync(coef_f_[pf], dst_dev, c0.coef_f[pf], c0.dev, czb, stream_) != cudaSuccess)
                return fail("the rows' copy over the card link failed");
        } else if (c0.dev == dst_dev) {
            if (cudaMemcpyAsync(x_, c0.x, xb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(coef_f_[pf], c0.coef_f[pf], czb, cudaMemcpyDeviceToDevice, stream_) != cudaSuccess)
                return fail("the rows' copy across the cut failed");
        } else {
            if (cudaMemcpyAsync(x_, h_handoff_, xb, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
                cudaMemcpyAsync(coef_f_[pf], h_coef_, czb, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return fail("the rows' copy from the hand-off staging failed");
        }
        return true;
    }

    bool hand_off_rows(int R) {
        if (!hand_off_out(R)) return false;
        CardState& o = cs_[(size_t) head_];
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) R * kHcMult * n * sizeof(float), czb = (size_t) R * kHcCoef * sizeof(float);
        const int pf = (xcut_ - 1) & 1;
        if (peer_) {
            if (cudaMemcpyPeerAsync(o.x, o.dev, x_, cs_[(size_t) 0].dev, xb, o.stream) != cudaSuccess ||
                cudaMemcpyPeerAsync(o.coef_f[pf], o.dev, coef_f_[pf], cs_[(size_t) 0].dev, czb, o.stream) != cudaSuccess)
                return fail("the rows' copy over the card link failed");
        } else if (cs_[(size_t) 0].dev == o.dev) {
            if (cudaMemcpyAsync(o.x, x_, xb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess ||
                cudaMemcpyAsync(o.coef_f[pf], coef_f_[pf], czb, cudaMemcpyDeviceToDevice, o.stream) != cudaSuccess)
                return fail("the rows' copy across the cut failed");
        } else {
            core::OnDevice there(o.dev);
            if (cudaMemcpyAsync(o.x, h_handoff_, xb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess ||
                cudaMemcpyAsync(o.coef_f[pf], h_coef_, czb, cudaMemcpyHostToDevice, o.stream) != cudaSuccess)
                return fail("the rows' copy from the hand-off staging failed");
        }
        return true;
    }

    // The window's feature rows tapped on `src_card`, into the session's rows on `dst_card` so the drafter reads a whole
    // row set beside the window. The window's work stands on the calling streams — a session's own in its solo window,
    // the leader's in a batch — so the ordering events and the copies are the caller's, the rows the session's. With a
    // card link (or both cards on one device) the rows cross on the destination's own stream: it waits on an event of
    // the source's, where that stream's taps are its last, and records its own on return, where the next window's taps
    // on the source's rows wait. Without one, pinned staging carries them, drained whole before the destination reads
    // them; no feature row is ever host-synchronised on the link path. The staging is shared, so one session crosses.
    bool carry_feature_slots(Session& s, int T, int src_card, int dst_card) {
        if (!split_ || !drafter_) return true;
        const size_t n = (size_t) g_.n_embd;
        const size_t ff = (size_t) drafter_->feature_floats();
        bool any = false;
        for (size_t sl = 0; sl < feat_layers_.size(); ++sl)
            if (feat_layers_[sl] >= 0 && m_.card_of(feat_layers_[sl]) == src_card) { any = true; break; }
        if (!any) return true;
        const int src_dev = cs_[(size_t) src_card].dev, dst_dev = cs_[(size_t) dst_card].dev;
        const cudaStream_t src_st = stream_on(src_card), dst_st = stream_on(dst_card);
        if (peer_ || src_dev == dst_dev) {
            if (cudaEventRecord(feat_xfer_ev_on(src_card), src_st) != cudaSuccess ||
                cudaStreamWaitEvent(dst_st, feat_xfer_ev_on(src_card), 0) != cudaSuccess)
                return fail("cannot order the feature rows across the cut");
            core::OnDevice here(dst_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r) {
                    const float* src = s.dfeat_on(src_card) + (size_t) r * ff + sl * n;
                    float* dst = s.dfeat_on(dst_card) + (size_t) r * ff + sl * n;
                    const cudaError_t ce =
                        peer_ ? cudaMemcpyPeerAsync(dst, dst_dev, src, src_dev, n * sizeof(float), dst_st)
                              : cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, dst_st);
                    if (ce != cudaSuccess) return fail("the feature rows' copy across the cut failed");
                }
            }
            if (cudaEventRecord(feat_xfer_ev_on(dst_card), dst_st) != cudaSuccess)
                return fail("cannot order the feature rows across the cut");
            return true;
        }
        {
            core::OnDevice here(src_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r)
                    if (cudaMemcpyAsync(h_feat_ + ((size_t) sl * kMaxWindow + r) * n, s.dfeat_on(src_card) + (size_t) r * ff + sl * n,
                                        n * sizeof(float), cudaMemcpyDeviceToHost, src_st) != cudaSuccess)
                        return fail("cannot read the feature rows across the cut");
            }
            if (core::window_sync::host_sync(src_st) != cudaSuccess)
                return fail("cannot read the feature rows across the cut");
        }
        {
            core::OnDevice here(dst_dev);
            for (size_t sl = 0; sl < feat_layers_.size(); ++sl) {
                if (feat_layers_[sl] < 0 || m_.card_of(feat_layers_[sl]) != src_card) continue;
                for (int r = 0; r < T; ++r)
                    if (cudaMemcpyAsync(s.dfeat_on(dst_card) + (size_t) r * ff + sl * n,
                                        h_feat_ + ((size_t) sl * kMaxWindow + r) * n, n * sizeof(float),
                                        cudaMemcpyHostToDevice, dst_st) != cudaSuccess)
                        return fail("cannot write the feature rows across the cut");
            }
            if (core::window_sync::host_sync(dst_st) != cudaSuccess)
                return fail("cannot write the feature rows across the cut");
        }
        return true;
    }

    DsModel& m_;
    const Geometry& g_;
    std::vector<cudaGraphExec_t> head_g_, tail_g_;
    std::vector<cudaGraphExec_t> loop_head_g_, loop_tail_g_;   // head-card core-pass graphs [lossy][T-1][pass][il-cs][prev_tail]
    core::ExpertTier* lossy_ = nullptr;   ///< in a decode window with --route-tail-skip / --route-prior on: the tier
    static constexpr int kHistoryCap = 4096;
    struct DrawnPack {
        int32_t ids[kDsparkBlock];
        int32_t q_ids[kDsparkBlock * kDsparkQMax];
        float q_p[kDsparkBlock * kDsparkQMax];
    };
    kernels::SamplerParams sampling_{};
    bool has_sampling_ = false, draw_kernel_ = false, bias_on_ = false;
    int history_len_ = 0;
    float* d_bias_ = nullptr;
    float* d_mask_ = nullptr;
    int32_t* d_hist_ = nullptr;
    DrawnPack* h_drawn_ = nullptr;   // pinned staging for drawn drafts (per session, uploaded to head_ on sample stream)
    DrawnPack* d_drawn_ = nullptr;   // head_-card device copy of DrawnPack (freed with head_ allocs_)
    cudaStream_t stream_ = nullptr;
    cudaStream_t mix_st_ = nullptr;   // the hyper-connection mixes, a branch of the head
    cudaEvent_t mix_ev_[4] = {};      // its fork and join points: attention sublayer, FFN sublayer
    cudaStream_t row_st_ = nullptr;   // the routed experts' rows, a branch beside the router
    cudaEvent_t row_ev_[2] = {};      // its fork and join
    LayerOps* ops_ = nullptr;         // the layer state of the card that is current
    std::unique_ptr<LayerOps> op_[2]; // one per card, bound to its device and tier
    int nc_ = 1;                      // the cards the run divides its layers over
    int card_ = 0;                    // the card the members stand for (always 0 without a split)
    int xcut_ = 0;                    // the first layer the head card runs
    int head_ = 0;                    // the card that runs the last layer, the head and the draws
    bool split_ = false;
    bool peer_ = false;               // the cards can copy to each other's memory directly
    bool split_pipe_overlap_ = false; // another microbatch's stage 1 is concurrently active on card 1
    CardState cs_[2];
    float* h_handoff_ = nullptr;      // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_coef_ = nullptr;
    float* h_feat_ = nullptr;         // the feature rows a stage waits for, per slot and row
    std::unique_ptr<Prefill> prefill_;
    bool short_prompt_ = false;   // prefill_ is a short read's and stays between reads
    bool in_prompt_ = false;      // a multi-chunk prompt is in flight (more chunks follow)
    int reopen_plan_ = 0;         // a read closed between its chunks for the windows: the tokens its path was planned for
    std::unique_ptr<VisionEncoder> vis_;
    int vis_merge_ = 3, vis_min_pixels_ = 0;
    bool vis_borrowed_ = false;
    std::vector<void*> allocs_;
    std::vector<int32_t> hist_;
    std::string dump_dir_, err_;
    int64_t whole_from_ = 0;   ///< the first position to save at or go back to, after a read that left rows short (prefillp::whole_from)
    int64_t kv_valid_ = 0;     ///< upper bound on valid KV cells in VRAM (zeroed by kv_trim(0) so stale checkpoints cannot mount past it)
    int64_t gen_pos0_ = 0;     ///< position where current turn's generation began (for LoopCD decay schedule)
    int64_t think_end_pos_ = -1; ///< first position where "</think>" was seen in current turn (-1 = still thinking / unseen)
    static constexpr const char* kSkippedRows = "deepseek41: that position's rows were left short by a prompt read: state is saved or resumed only at a read's stop";
    float *x_ = nullptr, *x2_ = nullptr, *cur_ = nullptr, *normed_ = nullptr, *attn_out_ = nullptr, *moe_out_ = nullptr,
          *sh_out_ = nullptr, *ffn_sum_ = nullptr, *coef_a_ = nullptr, *coef_f_[2] = {nullptr, nullptr},
          *hc_ws_ = nullptr, *rlogits_ = nullptr, *rw_ = nullptr, *logits_ = nullptr,
          *loop_anchor_ = nullptr, *loop_prev_ = nullptr, *loop_anchor_pre_ = nullptr, *loop_entry_sc_ = nullptr;
    float* blogits_ = nullptr;  // a batch window's logits (the card's WindowRows), which each segment's take copies out
    std::shared_ptr<WindowRows> rows_[2];   // [card] the window rows every session shares there
    float* lp_buf_ = nullptr;   // row_logprobs: its scratch, kLogprobStride floats a row, then the picks
    // per Engram layer: its dequantized rows (mapped host memory) as the host and the kernels see them, the projection's
    // q8_1 scratch and result; the stream a projection one layer ahead runs on, its start and its end per layer
    std::vector<float*> erow_h_, erow_d_, ekv_;
    std::vector<void*> eq8_;
    cudaStream_t eng_st_ = nullptr;
    cudaEvent_t eng_go_ = nullptr;
    std::vector<cudaEvent_t> eng_ev_;
    // per Engram layer: a window's rows as read from the table ([row][column]) and the two reads that fill them
    // (engram_issue); one read's table rows; the slot of the first Engram layer
    std::vector<std::vector<uint8_t>> eraw_;
    std::vector<std::array<ngram::PleReader::Ticket, 2>> eread_;
    std::vector<int32_t> eids_;
    std::vector<uint32_t> erows_;
    size_t efirst_ = 0;
    // row 0 of the next window, made while the drafter runs (prepare_row0): its token, position and n-gram tokens
    bool row0_ = false;
    int32_t row0_token_ = 0;
    int64_t row0_pos_ = 0;
    int32_t row0_prev_[8] = {};
    int32_t* ids_ = nullptr;
    int32_t *am_dev_ = nullptr, *h_next_ = nullptr;
    void* am_ws_ = nullptr;
    float* h_emb4_ = nullptr;   // a window's embeddings in the four streams, pinned
    bool fused_ = false;
    void* q8_ = nullptr;
    // the drafter and the main model's side of its feature hand-off
    std::shared_ptr<DsparkDrafter> drafter_;
    int dwin_ = 0;               // this session's window in the drafter
    DsparkDraft held_;           // the drafts of a draft_batch, which draft_end returns
    DsparkDraft last_drawn_{};   // last completed draft block (token + proposal distribution for drawn_drafts)
    bool holding_ = false;
    PromptHost::Image* image_ = nullptr;   ///< this slot's image buffers, filled per request
    float* dfeat_ = nullptr;     // [rows][target layers][n_embd]
    float* h_dfeat_ = nullptr;
    int64_t feat_pos0_ = 0;      // the first position of the rows in dfeat_ that await the drafter, and how many
    int feat_n_ = 0;
    bool staged_ = false;        // those rows' latents were made beside their window (DsparkDrafter::stage)
    int feat_last_ = -1;               // the drafter's last target layer
    int feat_first_on_[2] = {-1, -1};        // its first target layer on each card: where that card's taps begin
    std::vector<int> feat_layers_;   // the target layer behind each feature slot (-1: none)
    int drafter_dev_ = -1;           // the device the shared drafter runs on
    int drafter_card_ = 0;           // the card whose rows its stages read (the head card, or card 0 of a split)
    cudaEvent_t feat_ev_ = nullptr;          // the last target layer's rows are in dfeat_
    cudaEvent_t feat_xfer_ev_ = nullptr;     // this card's feature rows crossed the cut (order only, never host-synced)
    int tap_rows_ = 0;           // the rows the running prompt chunk leaves in dfeat_
};

}  // namespace

std::unique_ptr<model::ModelSession> make_session_impl(DsModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::deepseek41
