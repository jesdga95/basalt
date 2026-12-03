// src/models/deepseek41/ops_kernels.cpp - the layer ops built from the kernel groups' entry points: attention
// (window ring, compressor, indexer, query path, sparse MQA, grouped output) with per-layer state owned here. With
// gpu-mode split one instance runs one card: it allocates only its own layers' state, on that card's device.
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/elementwise.hpp"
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
constexpr uint64_t kVisionRoom = 3ull << 29;    // what the homes leave beside them when the pack carries a projector, whether or not vision is on: it sets the homes-or-copies plan, so the plan is the same in both; the encoder borrows the copies per picture and holds no memory of its own at rest
// One layer's GPU plan for the grouped expert kernel, uploaded with a single copy.
struct ExpertPlan {
    unsigned long long ptr[8];
    int32_t start[16];
    int32_t ng[4];
    int32_t dst[8];
    int32_t tok[8];
};

// Experts one lookup holds: a window of up to 8 rows, 6 each.
constexpr int kLookupK = 48;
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
    unsigned long long ptr[kLookupK];
    int32_t start[kLookupK + 2];
    int32_t ng[4];
    int32_t dst[kLookupK];
    int32_t tok[kLookupK];
};
static_assert(sizeof(WindowPlan) <= 4 * kPutWords && sizeof(ExpertPlan) <= 4 * kPutWords, "a plan fits put_words");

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

class KernelOps final : public LayerOps {
public:
    KernelOps(const DsModel& m, int card)
        : m_(m), card_(card), dev_(m.card_device(card)), tier_lo_(m.tier_lo(card)), g_(m.geo()), ctx_((int) m.context()),
          fmt_(m.cache_format()), lat_b_(ctxp::latent_row_bytes(fmt_)), idx_b_(ctxp::index_row_bytes(fmt_)) {}
    ~KernelOps() override {
        core::OnDevice here(dev_);
        batch_.reset();
        for (cudaGraphExec_t e : share_g_)
            if (e) cudaGraphExecDestroy(e);
        for (cudaEvent_t e : br_ev_)
            if (e) cudaEventDestroy(e);
        for (cudaStream_t s : br_)
            if (s) cudaStreamDestroy(s);
        for (void* p : allocs_) cudaFree(p);
    }

    bool init(std::string& err) {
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
        ring_.assign((size_t) nl, nullptr);
        comp_kv_.assign((size_t) nl, nullptr);
        comp_ik_.assign((size_t) nl, nullptr);
        pk_.resize((size_t) nl);
        st_kv_.assign((size_t) nl, nullptr);
        st_sc_.assign((size_t) nl, nullptr);
        cws_l_.assign((size_t) nl, nullptr);
        for (int il = 0; il < nl; ++il) {
            if (m_.card_of(il) != card_) continue;   // a card allocates only the layers it runs (and its streams above)
            if (!alloc((void**) &ring_[il], (size_t) kWindowSlots * win_row_bytes(fmt_))) return oom(err);
            if (g_.compress_ratio[(size_t) il] && kv_source(il) == il) {
                const int ratio = g_.compress_ratio[(size_t) il];
                // the caches reserve the address range of the whole context and are backed from the model's KV pool as
                // positions arrive, a row at a time (a layer's PooledKv counts its rows)
                const int64_t cap = (int64_t) ctx_ / ratio + 1;
                comp_kv_[il] = static_cast<uint8_t*>(pk_[il].add(lat_b_, cap, err));
                comp_ik_[il] = comp_kv_[il] ? static_cast<uint8_t*>(pk_[il].add(idx_b_, cap, err)) : nullptr;
                if (!comp_ik_[il]) return false;
                if (!alloc((void**) &st_kv_[il], (size_t) ratio * kLatent * 4) ||
                    !alloc((void**) &st_sc_[il], (size_t) ratio * kLatent * 4) || !alloc(&cws_l_[il], compress_workspace_bytes()))
                    return oom(err);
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

        const size_t xq = std::max<size_t>({kernels::native_q8_1_bytes(kAttnEmbd, kMaxT), attn_out_scratch_bytes(kMaxT), 1 << 16});
        const size_t ws_f = sparse_mqa_workspace_floats(kMaxT, kTopK) + 64;
        const size_t max_rows = (size_t) ctx_ + 1;
        if (!alloc(&xq_, xq) || !alloc(&xq2_, std::max<size_t>(q_path_scratch_bytes(kMaxT), 1 << 16)) ||
            !alloc((void**) &kvraw_, (size_t) kMaxT * kLatent * 4) || !alloc((void**) &qr_, (size_t) kMaxT * kAttnQRank * 4) ||
            !alloc((void**) &q_, (size_t) kMaxT * kAttnHeads * kAttnHeadDim * 4) ||
            !alloc((void**) &attn_, (size_t) kMaxT * kAttnHeads * kAttnHeadDim * 4) ||
            !alloc((void**) &oa_, attn_out_scratch_floats(kMaxT) * 4) || !alloc((void**) &mws_, ws_f * 4) ||
            !alloc(&cws_, compress_workspace_bytes()) || !shared_iws(indexer_workspace_bytes((int) max_rows)) ||
            !alloc((void**) &dpos_, (size_t) nl * kPosStride * 4) || !alloc((void**) &ids_, (size_t) kMaxT * kTopK * 4) ||
            !alloc((void**) &idn_, (size_t) kMaxT * 4) || !alloc((void**) &cand_, (size_t) kMaxT * kMaxCandBlocks * 4) ||
            !alloc((void**) &cand_n_, (size_t) kMaxT * 4))
            return oom(err);
        if (cudaHostAlloc((void**) &h_pos_, (size_t) nl * kPosStride * 4, cudaHostAllocPortable) != cudaSuccess) return oom(err);
        const int nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        if (!alloc((void**) &sh_g_, (size_t) nf * kMaxT * 4) || !alloc((void**) &sh_u_, (size_t) nf * kMaxT * 4) ||
            !alloc((void**) &sh_h_, (size_t) nf * kMaxT * 4) || !alloc(&sh_q1_, kernels::native_q8_1_bytes(kAttnEmbd, kMaxT)) ||
            !alloc(&sh_q2_, kernels::native_q8_1_bytes(nf, kMaxT)))
            return oom(err);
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
            const auto down = [&](const uint8_t* dev, core::ConversationBuffer& to) {
                return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                });
            };
            if (!down(comp_kv_[(size_t) il], k.k) || !down(comp_ik_[(size_t) il], k.v)) {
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
            const auto up = [&](uint8_t* dev, const core::ConversationBuffer& from) {
                return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                    return basalt::core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
            };
            if (!up(comp_kv_[(size_t) il], kv[i].k) || !up(comp_ik_[(size_t) il], kv[i].v)) {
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
        core::OnDevice here(dev_);   // the memsets name no device: they stand where the card's state lives
        for (size_t il = 0; il < st_kv_.size(); ++il) {
            if (!st_kv_[il]) continue;
            const size_t n = (size_t) g_.compress_ratio[il] * kLatent * 4;
            cudaMemset(st_kv_[il], 0, n);
            cudaMemset(st_sc_[il], 0, n);
        }
        win_n_ = 0;
        cudaMemset(ids_, 0xff, (size_t) kMaxT * kTopK * 4);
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
            uint64_t need = 0;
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
        backed_positions_ = keep;
    }

    uint64_t kv_backing() const override {
        uint64_t n = 0;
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

    // Attention of T staged tokens (T == 1: the single-token decode; T > 1 or a window: the verify pass).
    bool attn_impl(int il, int T, const float* x, float* out, void* stream, std::string& err) {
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

        const int32_t *d_pos = dpos_ + il * kPosStride, *d_start = d_pos + kMaxT, *d_n = d_pos + 2 * kMaxT,
                      *d_lim = d_pos + 3 * kMaxT;
        cudaStream_t ms = (cudaStream_t) stream;
        const auto failed = [&](const char* what) {
            err = std::string("deepseek41: ") + what + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        };

        // window latent, beside the query path
        kernels::native_quantize_q8_1(x, xq_, kAttnEmbd, T, stream);
        if (!after(ms, br_[0], br_ev_[0])) return failed("attention branch");
        kernels::native_mmvq(wkv->type, wkv->ptr, xq_, kvraw_, kAttnEmbd, kLatent, T, br_[0]);
        kv_window(kvraw_, (const float*) kvn->ptr, d_pos, T, g_.rms_eps, freq_[kind], nullptr, ring_[il], fmt_, br_[0]);

        // the compressor and the indexer's head weights read only x: beside the query path as well
        const int ks = ratio ? kv_source(il) : -1;
        const bool compressing = ratio && ks == il, indexing = ratio && index_source(il) == il;
        IndexerArgs ia;
        if (compressing || indexing) {
            if (!after(ms, br_[1], br_ev_[1])) return failed("attention branch");
        }
        if (compressing) {
            if (!W("attn_compressor_kv.weight") || !W("attn_compressor_norm.weight") ||
                (ratio == 2 && !W("attn_compressor_gate.weight"))) {
                err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
                return false;
            }
            const CompressArgs ca = compress_args(il);
            if (T > 1) compress_window(ca, x, d_pos, T, cws_l_[il], br_[1]);
            else compress(ca, x, d_pos, 1, cws_, br_[1]);
        }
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
            ia.comp_ik = comp_ik_[ks];
            ia.cand_ids = cand_;
            ia.cand_n = cand_n_;
            ia.out_ids = ids_;
            ia.out_n = idn_;
            indexer_weights(ia, x, T, iws_, br_[1]);
        }

        // query path; its latent is also the indexer's input
        QPathWeights qw{qa->ptr, qa->type, (const float*) qan->ptr, qb->ptr, qb->type, g_.rms_eps};
        q_latent(xq_, qw, T, qr_, xq2_, stream);
        if (indexing) {
            // the selection waits for the latent, the head weights and the layer's index keys
            if (!after(ms, br_[0], br_ev_[2]) || !after(br_[1], br_[0], br_ev_[3])) return failed("attention branch");
            indexer_rank(ia, qr_, d_pos, T, iws_, br_[0]);
        }
        q_heads(qw, T, d_pos, rope_[kind], xq2_, q_, stream);
        if (!after(br_[0], ms, br_ev_[4]) || ((compressing || indexing) && !after(br_[1], ms, br_ev_[5])))
            return failed("attention branch");
        const int sel = ratio ? kTopK : 0;

        MqaArgs a;
        a.n_tokens = T;
        a.q = q_;
        a.win = ring_[il];
        a.win_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
        a.win_cap = kWindowSlots;
        a.win_start = d_start;
        a.win_n = d_n;
        if (ratio) {
            a.comp = comp_kv_[kv_source(il)];
            a.comp_type = fmt_ == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
            a.sel = ids_;
            a.n_sel = sel;
            a.comp_limit = d_lim;
        }
        a.sinks = (const float*) sk->ptr;
        a.pos = d_pos;
        a.rope = rope_[kind];
        a.out = attn_;
        sparse_mqa(a, mws_, stream);

        AttnOutWeights ow{oa->ptr, oa->type, ob->ptr, ob->type};
        attn_out(attn_, ow, T, xq_, oa_, out, stream);
        return true;
    }

    /// The expert staging and the card's tier, built on first use.
    bool ensure_tier(std::string& err) {
        if (tier_) return true;
        core::OnDevice here(dev_);
        constexpr int kRows = kLookupK;   // routed outputs of a window: tokens x slots
        constexpr size_t kPlanBytes = std::max(sizeof(ExpertPlan), sizeof(WindowPlan));
        share_g_.assign((size_t) g_.n_layers * (kMaxK + 1), nullptr);
        if (!alloc(&ex_xq_, kernels::native_q8_1_bytes(g_.n_embd, kMaxT)) ||
            !alloc(&ex_scr_, kernels::native_expert_scratch_bytes(kRows, g_.n_ff_exp)) ||
            !alloc((void**) &ex_rows_, (size_t) kRows * g_.n_embd * 4) ||
            !alloc((void**) &ex_plan_, kPlanBytes) || !alloc((void**) &ex_plan2_, kPlanBytes))
            return oom(err);
        // the hits plan of a token and the CPU's rows are mapped host memory read by kernels (a captured launch reads
        // the plan at replay): no copy-engine job queues behind the promotion copies, and the host sync at the top of
        // each layer orders their reuse; the other plans travel in a kernel's parameters
        constexpr unsigned kMapped = cudaHostAllocPortable | cudaHostAllocMapped;
        if (cudaHostAlloc((void**) &h_plan_, sizeof(ExpertPlan), kMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_ids_, 64 * 4, kMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_join_, 64, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_join_, h_join_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_plan_host_, h_plan_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_ids_host_, h_ids_, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        for (int k = 0; k < 64; ++k) h_ids_[k] = kIdPending;
        *h_join_ = 0;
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
        if (cudaHostAlloc((void**) &h_x_, (size_t) kMaxT * g_.n_embd * 4, kMapped) != cudaSuccess ||
            cudaHostAlloc((void**) &h_rows_, (size_t) kRows * g_.n_embd * 4, kMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_rows_, h_rows_, 0) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d_x_host_, h_x_, 0) != cudaSuccess) {
            err = "deepseek41: cannot allocate the pinned expert staging";
            return false;
        }
        auto t = std::make_shared<core::ExpertTier>(m_.tier_spec(card_));
        const prefillp::Dims d = m_.prompt_dims();
        core::ExpertTier::Reserve r;
        // the caches of one full-context conversation grow into the reserve beside the copies (the slots' caches beside it
        // come from the KV pool as they grow, the tier giving its copies way); a prompt borrows the copies; a card of a
        // split counts only its own layers' caches, and the image encoder opens with the first card's tier alone
        r.copies = m_.context_bytes(card_) + kModuleRoom;
        // beside the homes a prompt keeps the full context's caches and a kHomeChunk chunk, and a shorter prompt (whose
        // caches are small) the largest chunk the context allows
        const uint64_t prompt_room = std::max(m_.context_bytes(card_) + prefillp::workspace_bytes(d, prefillp::kHomeChunk),
                                              prefillp::workspace_bytes(d, std::min(prefillp::kMaxChunk, ctx_)));
        r.homes = prompt_room + prefillp::ahead_bytes(d) + prefillp::kMargin + kModuleRoom +
                  (card_ == 0 && m_.pack().vision.bytes ? kVisionRoom : 0);
        r.beside_homes = prefillp::workspace_bytes(d, prefillp::kShortChunk) + prefillp::kShortMargin;
        r.modules = kModuleRoom;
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
        kernels::quantize_q8_1_rows(x, T, g_.n_embd, ex_xq_, stream);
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
        if (T * K > kLookupK) {
            err = "deepseek41: decode window exceeds expert lookup capacity";
            return false;
        }
        const int n = g_.n_embd;
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, n, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        // the second card's share goes out while the head runs: its kernels wait on the card for the plan
        core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
        PeerArm armed;
        if (peer) {
            kernels::NativeExpertLayout limited = L;
            limited.swiglu_limit = g_.clamp_exp[(size_t) il];
            if (!peer->arm(limited, h_x_, T, K, core::policy::peer_groups(T), err)) return false;
            armed.peer = peer;
        }
        tier_->pump(tl, 2 + T);   // what this layer's head leaves the bus of the promotions queued before it
        await_ids(st, T * K);
        int32_t uniq[kLookupK];
        int nu = 0;
        int uidx[kLookupK];   // [t * K + k] -> index in uniq
        core::ExpertTier::Use use[kLookupK];
        for (int t = 0; t < T; ++t)
            for (int k = 0; k < K; ++k) {
                const int32_t e = h_ids_[t * K + k];
                int u = 0;
                while (u < nu && uniq[u] != e) ++u;
                if (u == nu) {
                    uniq[nu++] = e;
                    use[u] = core::ExpertTier::Use{};
                }
                uidx[t * K + k] = u;
                if (e == -1) continue;   // --route-tail-skip dropped it: no rows (a token may drop several)
                core::ExpertTier::Use& us = use[u];
                us.tok[us.nt] = t;
                us.row[us.nt] = t * K + k;
                ++us.nt;
            }
        core::ExpertTier::Lookup lk;
        if (!tier_->lookup(tl, uniq, nu, lk, err)) return false;
        const int n_fetched = tier_->fetch(tl, lk, use);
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
            tier_->start_cpu_window(tl, h_x_, lk, use, h_rows_);
            join.tier = tier_.get();
        }

        // the GPU's share: the experts the VRAM tier holds; the fetched ones in a second plan, once their copies landed
        const auto make_plan = [&](WindowPlan& pl, bool fetched, int& entries) {
            int ng = 0, ne = 0;
            for (int i = 0; i < nu; ++i) {
                if (!lk.dev[i] || lk.fetched[i] != fetched) continue;
                pl.ptr[ng] = (unsigned long long) lk.dev[i];
                pl.start[ng] = ne;
                for (int j = 0; j < use[i].nt; ++j) {
                    pl.dst[ne] = use[i].row[j];
                    pl.tok[ne] = use[i].tok[j];
                    ++ne;
                }
                ++ng;
            }
            pl.start[ng] = ne;
            pl.ng[0] = ng;
            entries = ne;
            return ng;
        };
        const auto gpu_share = [&](const WindowPlan& pl, void* dev_plan, int ng, int ne) {
            put_words(&pl, dev_plan, (int) (sizeof(WindowPlan) / 4), stream);
            WindowPlan* dp = (WindowPlan*) dev_plan;
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, ng, ne,
                                                   ex_xq_, ex_scr_, ex_rows_, stream);
        };
        WindowPlan plan;
        int entries = 0;
        const int nhits = make_plan(plan, false, entries);
        if (nhits) gpu_share(plan, ex_plan_, nhits, entries);
        if (n_fetched) {
            const int ng = make_plan(plan, true, entries);
            tier_->await_fetch(st);
            gpu_share(plan, ex_plan2_, ng, entries);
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
            jw.value = ++join_seq_;
            jw.armed = true;
            kernels::wait_word(d_join_, jw.value, stream);
        }
        weighted_sum_window(rp, w, T, K, n, out, stream, shared_out);
        // the CPU's share ran while the GPU works; its rows land in their rows
        if (cpu) join.now();
        if (reading) {
            if (!tier_->await_reads(err)) return false;
            tier_->start_cpu_window(tl, h_x_, lk, use, h_rows_, /*reading=*/true);
            join.tier = tier_.get();
            join.now();
        }
        if (cpu || reading) tier_->promote(tl, lk);
        if (peer && !peer->finish(nullptr, err)) return false;
        jw.raise();
        tier_->mark_gap(st);   // the promotions' copies start behind the sum
        for (int r = 0; r < T * K; ++r) h_ids_[r] = kIdPending;
        ids_read_ = false;
        return true;
    }

    // Every id of the layer landed in the mapped ids (stage_ids writes them after the rows); the stream goes on meanwhile.
    // A launch that failed never writes them.
    void await_ids(cudaStream_t st, int n_ids) {
        if (ids_read_) {   // a layer that failed left its ids behind
            core::window_sync::host_sync(st);
            return;
        }
        ids_read_ = true;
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
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        // the second card's share goes out while the head runs: its kernels wait on the card for the plan
        core::PeerExperts* peer = tier_->peer_for(tl);   // the card that holds this layer's second-card homes
        PeerArm armed;
        if (peer) {
            kernels::NativeExpertLayout limited = L;
            limited.swiglu_limit = g_.clamp_exp[(size_t) il];
            if (!peer->arm(limited, h_x_, 1, K, core::policy::peer_groups(1), err)) return false;
            armed.peer = peer;
        }
        tier_->pump(tl, 3);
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
                                                   dp->tok, nhits, nhits, ex_xq_, ex_scr_, ex_rows_, stream);
        };
        if (shared_out && nhits) {
            cudaGraphExec_t& exec = share_g_[(size_t) il * (kMaxK + 1) + (size_t) nhits];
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
            kernels::native_expert_grouped_clamped(L, g_.clamp_exp[(size_t) il], dp->ptr, dp->start, dp->ng, dp->dst, dp->tok, n_fetched,
                                                   n_fetched, ex_xq_, ex_scr_, ex_rows_, stream);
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
            jw.value = ++join_seq_;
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
        for (int k = 0; k < K; ++k) h_ids_[k] = kIdPending;
        ids_read_ = false;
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
    std::vector<core::PooledKv> pk_;   // [layer] a kv-source layer's comp_kv_ and comp_ik_, counted in rows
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
    void *ex_plan_ = nullptr, *d_plan_host_ = nullptr, *ex_xq_ = nullptr, *ex_scr_ = nullptr;
    void* ex_plan2_ = nullptr;
    bool ids_read_ = false;   ///< this layer took the mapped ids and has not cleared them yet
    float* ex_rows_ = nullptr;
    ExpertPlan* h_plan_ = nullptr;
    float *h_x_ = nullptr, *h_rows_ = nullptr, *d_rows_ = nullptr, *d_x_host_ = nullptr;
    int32_t *h_ids_ = nullptr, *h_pos_ = nullptr, *d_ids_host_ = nullptr;
    uint32_t *h_join_ = nullptr, *d_join_ = nullptr;   // the word a layer's weighted sum waits for (mapped)
    uint32_t join_seq_ = 0;                             // the value it was last armed with
    int64_t staged_pos_ = -1;
    std::shared_ptr<core::ExpertTier> tier_;
    static constexpr int kMaxK = 8;                 // routed experts of a token
    std::vector<cudaGraphExec_t> share_g_;          // [layer * (kMaxK + 1) + experts on the card]: their launch and the shared expert's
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

std::unique_ptr<LayerOps> make_kernel_ops(const DsModel& model, std::string& err, int card) {
    auto o = std::make_unique<KernelOps>(model, card);
    if (!o->init(err)) return nullptr;
    return o;
}

}  // namespace basalt::models::deepseek41
