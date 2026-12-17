// src/models/deepseek41/prefill_impl.hpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens (prefill.cpp,
// prefill_pipe.cpp).
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#pragma once

#include "basalt/core/device.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill.hpp"

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_ffn.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <thread>
#include <type_traits>
#include <utility>

namespace basalt::models::deepseek41 {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

inline double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

constexpr int kMinSplitShareTokens = 128;
constexpr uint64_t kSplitShareHeadroom = 128ull << 20;

class PrefillImpl final : public Prefill {
public:
    PrefillImpl(DsModel& m, LayerOps* const ops[2], void* const stream[2], int cap)
        : m_(m), g_(m.geo()), cap_(cap) {
        nc_ = m_.cards() > 1 ? 2 : 1;
        xcut_ = m_.split_at();
        for (int c = 0; c < nc_; ++c) {
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            dev_[c] = m_.card_device(c);
        }
    }
    ~PrefillImpl() override {
        sync_streams();
        close_split_shares();
        finish_reads(ahead_);
        for (int il = 0; il < g_.n_layers && (size_t) il * 3 + 2 < ev_.size(); ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (ev_[(size_t) il * 3 + q]) cudaEventDestroy(ev_[(size_t) il * 3 + q]);
        }
        if (!ev_.empty() && ev_.back()) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_.back());
        }
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].batch_open) op_[c]->close_batch();
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);   // a copy still landing reads rows_all
            for (void* p : cd_[c].allocs) cudaFree(p);
            for (cudaEvent_t e : cd_[c].wait_ev)
                if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : cd_[c].stage_host)
                if (e) cudaEventDestroy(e);
            if (cd_[c].stage_free) cudaEventDestroy(cd_[c].stage_free);
            if (cd_[c].stage_ready) cudaEventDestroy(cd_[c].stage_ready);
            if (cd_[c].stage_raw) cudaFree(cd_[c].stage_raw);
            if (cd_[c].stage_st) cudaStreamDestroy(cd_[c].stage_st);
            cd_[c].ffn.reset();
        }
        if (ev_link_) {
            core::OnDevice here(dev_[0]);
            cudaEventDestroy(ev_link_);
        }
        if (ev_in_) {
            core::OnDevice here(dev_[1]);
            cudaEventDestroy(ev_in_);
        }
        if (h_x_) cudaFreeHost(h_x_);
        if (h_c_) cudaFreeHost(h_c_);
    }

    bool init(std::string& err) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            int can = 0;
            cudaDeviceCanAccessPeer(&can, dev_[0], dev_[1]);
            peer_ = can != 0;
            if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                err = "out of pinned memory for the split hand-off";
                return false;
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err);
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            // Alias buffers with strictly disjoint single-stream layer lifetimes (19*C*n -> 11*C*n):
            // - kv_dev [5*C*n] is live only in Engram (before attention); x2 [4*C*n] and attn/moe [C*n] live strictly after it.
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur dies at ffn hc_pre_rms_norm before sh is written by shared FFN.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, C * 5 * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
            if (ok) {
                cd.x2 = cd.kv_dev;
                cd.attn = cd.kv_dev + C * 4 * n;
                cd.moe = cd.attn;
                cd.sh = cd.cur;
                cd.sum = cd.normed;
            }
            if (!ok || cudaStreamCreateWithFlags(&cd.stage_st, cudaStreamNonBlocking) != cudaSuccess ||
                cudaEventCreate(&cd.stage_host[0]) != cudaSuccess || cudaEventCreate(&cd.stage_host[1]) != cudaSuccess ||
                cudaEventCreate(&cd.stage_ready) != cudaSuccess || cudaEventCreate(&cd.stage_free) != cudaSuccess) {
                err = ok ? "cannot create the Engram staging stream" : "out of device memory for the prefill buffers";
                return false;
            }
            // the host slots and rows_all start out free
            cudaEventRecord(cd.stage_host[0], cd.stage_st);
            cudaEventRecord(cd.stage_host[1], cd.stage_st);
            cudaEventRecord(cd.stage_free, st_[c]);
            const EngramInfo& en0 = m_.pack().engram;
            if (!en0.layers.empty()) {
                cd.stage_raw_bytes = (size_t) cap_ * (size_t) en0.hash.n_cols() * en0.row_bytes;
                if (cudaMalloc((void**) &cd.stage_raw, cd.stage_raw_bytes) != cudaSuccess) {
                    err = "out of device memory for the Engram rows";
                    return false;
                }
            }
            cd.wait_ev.assign(m_.pack().engram.layers.size() * 2, nullptr);
            for (cudaEvent_t& e : cd.wait_ev)
                if (cudaEventCreate(&e) != cudaSuccess) {
                    err = "cannot create a CUDA event";
                    return false;
                }
        }
        ev_.assign((size_t) g_.n_layers * 3 + 1, nullptr);
        for (int il = 0; il < g_.n_layers; ++il) {
            core::OnDevice here(dev_[(size_t) m_.card_of(il)]);
            for (int q = 0; q < 3; ++q)
                if (cudaEventCreate(&ev_[(size_t) il * 3 + q]) != cudaSuccess) {
                    err = "deepseek41: cannot create prefill timing events";
                    return false;
                }
        }
        {
            core::OnDevice here(dev_[0]);
            if (cudaEventCreate(&ev_.back()) != cudaSuccess) {
                err = "deepseek41: cannot create prefill timing events";
                return false;
            }
        }
        if (nc_ > 1) {
            {
                core::OnDevice here(dev_[0]);
                if (cudaEventCreate(&ev_link_) != cudaSuccess) ev_link_ = nullptr;
            }
            {
                core::OnDevice here(dev_[1]);
                if (cudaEventCreate(&ev_in_) != cudaSuccess) ev_in_ = nullptr;
            }
            if (!ev_link_ || !ev_in_) {
                err = "cannot create a CUDA event";
                return false;
            }
        }
        return true;
    }

    bool run(const int32_t* tokens, int n, int64_t pos0, int64_t rows_after, std::vector<int32_t>& hist,
             std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens) override {
        if (nc_ < 2 || dev_[0] == dev_[1] || total_tokens < kMinSplitShareTokens) return;
        if (split_share_[0] || split_share_[1] || split_stq_[0] || split_stq_[1]) return;
        const size_t slot = m_.prompt_host().slot;
        if (slot == 0) return;
        bool all_exl3 = !m_.pack().experts.empty();
        bool any_exl3 = false;
        uint64_t max_stq_blob[2] = {0, 0};
        for (size_t il = 0; il < m_.pack().experts.size(); ++il) {
            const ExpertLayer& e = m_.pack().experts[il];
            bool exl3 = kernels::cpu::exl3_supported(e.gu_type) || kernels::cpu::stq_pair_supported(e.gu_type);
            if (!exl3)
                for (int t : e.expert_gu_type)
                    if (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t)) { exl3 = true; break; }
            if (exl3) {
                any_exl3 = true;
                const int c = m_.card_of((int) il);
                for (int i = 0; i < g_.n_expert; ++i)
                    max_stq_blob[(size_t) c] = std::max<uint64_t>(max_stq_blob[(size_t) c], e.blob_size(i));
            } else {
                all_exl3 = false;
            }
        }
        const double macs = 3.0 * (double) g_.n_embd * (double) g_.n_ff_exp;
        const core::DeviceRates r[2] = {core::device_rates(dev_[0]), core::device_rates(dev_[1])};
        prefill::ShareRates rates[2]{};
        for (int c = 0; c < 2; ++c) {
            const core::DeviceRates &rm = r[c], &rp = r[1 - c];
            rates[c].link0 = rm.link_bytes;
            rates[c].link1 = rp.link_bytes;
            rates[c].rows0 = rm.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].rows1 = rp.sm_hz * prefill::kMmqMacsPerSmCycle / macs;
            rates[c].sm_hz0 = rm.sm_hz;
        }
        uint64_t floor_c[2] = {0, 0};
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr) floor_c[c] = t->free_floor();
        }
        if (any_exl3) {
            const int max_t = std::min(cap_, total_tokens);
            for (int c = 0; c < 2; ++c) {
                if (max_stq_blob[c] == 0) continue;
                std::string te;
                if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer()) continue;
                const int p = 1 - c;
                StqPeerPrefill::Dims d;
                d.main_device = dev_[c];
                d.peer_device = dev_[p];
                d.n_embd = g_.n_embd;
                d.n_ff = g_.n_ff_exp;
                d.max_tokens = max_t;
                d.max_rows = (int64_t) max_t * g_.n_used;
                d.max_blob_bytes = (size_t) max_stq_blob[c];
                d.peer_reserve_bytes = std::max(kSplitShareHeadroom, floor_c[p]);
                d.enable_reduce = true;
                d.allow_fp16_x = true;
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string ignore;
                if (!sp->open(d, ignore)) continue;
                split_stq_[c] = std::move(sp);
                if (cd_[c].ffn) cd_[c].ffn->set_split_stq(split_stq_[c].get(), rates[c]);
            }
            if (split_stq_[0] || split_stq_[1])
                basalt::log::info("basalt deepseek41",
                                  "split prompt StqPeerPrefill: card 0->1 %s%s, card 1->0 %s%s (up to %d tokens)",
                                  split_stq_[0] ? "active" : "off",
                                  (split_stq_[0] && split_stq_[0]->has_reduce()) ? "+reduce" : "",
                                  split_stq_[1] ? "active" : "off",
                                  (split_stq_[1] && split_stq_[1]->has_reduce()) ? "+reduce" : "", max_t);
        }
        if (all_exl3) return;
        const int64_t pairs = (int64_t) std::min(cap_, total_tokens) * (int64_t) g_.n_used;
        uint64_t ahead_need[2] = {0, 0};
        for (int c = 0; c < 2; ++c)
            if (pairs >= prefillp::kAheadPairs) ahead_need[c] = prefillp::ahead_bytes(m_.prompt_dims());
        const auto make_dims = [&](int lrows, int bufs) {
            prefill::PeerShare::Dims d;
            d.n_embd = g_.n_embd;
            d.n_ff = g_.n_ff_exp;
            d.launch_experts = 6;
            d.launch_rows = lrows;
            d.stage_bufs = std::min(bufs, 2);
            d.bufs = bufs;
            d.group_bytes = slot * (size_t) d.launch_experts;
            d.act_bytes = basalt::prefill::mmq::q8_bytes(cap_, g_.n_embd);
            d.max_tokens = cap_;
            d.max_rows = (int64_t) cap_ * g_.n_used;
            d.n_expert = g_.n_expert;
            return d;
        };
        const auto try_open = [&](int c, int lrows, int bufs) -> bool {
            const int p = 1 - c;
            const prefill::PeerShare::Dims d = make_dims(lrows, bufs);
            const uint64_t need_peer =
                prefill::PeerShare::peer_bytes(d) + ahead_need[p] + std::max(kSplitShareHeadroom, floor_c[p]);
            const uint64_t need_main = basalt::prefill::mmq::q8_bytes(2048, g_.n_embd) + ahead_need[c] +
                                       std::max(kSplitShareHeadroom, floor_c[c]);
            uint64_t free_p = 0, free_m = 0, tot = 0;
            std::string why;
            if (!core::device_memory(dev_[p], free_p, tot, why) || free_p < need_peer) return false;
            if (!core::device_memory(dev_[c], free_m, tot, why) || free_m < need_main) return false;
            auto sh = std::make_unique<prefill::PeerShare>();
            std::string ignore;
            if (!sh->open(dev_[c], dev_[p], d, ignore)) return false;
            split_share_[c] = std::move(sh);
            if (cd_[c].ffn) cd_[c].ffn->set_split_share(split_share_[c].get(), rates[c]);
            return true;
        };
        for (int c = 0; c < 2; ++c) {
            std::string te;
            if (const core::ExpertTier* t = op_[c] ? op_[c]->expert_tier(te) : nullptr; t && t->peer_share()) continue;
            if (!try_open(c, 2048, 3)) (void) try_open(c, 1024, 2);
        }
        if (split_share_[0] || split_share_[1])
            basalt::log::info("basalt deepseek41", "split prompt PeerShare: card 0->1 %s, card 1->0 %s (up to %d tokens)",
                              split_share_[0] ? "active" : "off", split_share_[1] ? "active" : "off", cap_);
    }

    void close_split_shares() override {
        if (!split_share_[0] && !split_share_[1] && !split_stq_[0] && !split_stq_[1]) return;
        sync_streams();
        for (int c = 0; c < nc_; ++c) {
            if (cd_[c].ffn) {
                cd_[c].ffn->set_split_share(nullptr, {});
                cd_[c].ffn->set_split_stq(nullptr, {});
            }
        }
        split_share_[0].reset();
        split_share_[1].reset();
        split_stq_[0].reset();
        split_stq_[1].reset();
    }

    bool left_rows() const override { return left_rows_; }

    // The first ratio-1 layer when it is the last to own compressed rows and no Engram sits past it, else -1.
    int skip_layer() const {
        if (!m_.tiers().prompt_skip) return -1;
        int yl = -1;
        for (int il = 0; il < g_.n_layers && yl < 0; ++il)
            if (g_.compress_ratio[(size_t) il] == 1) yl = il;
        if (yl <= 0) return -1;
        for (int il = yl; il < g_.n_layers; ++il)
            if (g_.compress_ratio[(size_t) il] != 1) return -1;
        for (int l : m_.pack().engram.layers)
            if (l >= yl) return -1;
        return yl;
    }

    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const int32_t* next_tokens = nullptr, int next_n = 0) {
        if (pos0 == 0) {
            cancel_ahead();
            hist.clear();
            for (int c = 0; c < nc_; ++c) op_[c]->reset();
        }
        if ((int64_t) hist.size() != pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        for (int off = 0; off < n; off += cap_) {
            const int T = std::min(cap_, n - off);
            err_.clear();
            const int rem = n - off - T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (tokens) {
                if (rem > 0) {
                    next_ptr = tokens + off + T;
                    next_T = std::min(cap_, rem);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            }
            if (!chunk(tokens ? tokens + off : nullptr, embd ? embd + (size_t) off * g_.n_embd : nullptr, T, pos0 + off,
                       off, hist, next_ptr, next_T)) {
                sync_streams();   // the layer ticks queued so far still point at this object
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            if (progress) progress(off + T);
            if (stop && stop()) {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                break;
            }
        }
        return true;
    }

private:
    // The Engram rows of a chunk, requested ahead of it into one of the host's two read sets (`set`). A ticket left open
    // holds the reader's pointer into it.
    struct EngramReads {
        int64_t pos0 = -1;
        int T = 0;
        uint64_t hash = 0;
        int set = -1;
        std::vector<ngram::PleReader::Ticket> tickets;
        std::vector<uint8_t> open;
    };

    static uint64_t engram_window_hash(int n_gram, const int32_t* tokens, int T, int64_t pos0,
                                       const std::vector<int32_t>& hist) {
        uint64_t h = 14695981039346656037ull;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ull;
        };
        mix((uint64_t) pos0);
        mix((uint64_t) T);
        const int np = n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            const int32_t p = (q >= 0 && q < (int64_t) hist.size()) ? hist[(size_t) q] : 0;
            mix((uint32_t) p);
        }
        for (int t = 0; t < T; ++t) mix((uint32_t) tokens[t]);
        return h;
    }

    /// Where a chunk's Engram staging went: the SSD wait, the CPU dequant, the CPU's copy and slot waits, and the GPU's
    /// wait at the layer that reads the rows.
    struct EngramTiming {
        double io = 0, dequant = 0, host = 0, wait = 0;
    };

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Reads into the set `other` does not hold.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        finish_reads(r);
        r.pos0 = pos0;
        r.T = T;
        r.hash = engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        r.set = other.set == 0 ? 1 : 0;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 1);
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        for (size_t k = 0; k < en.layers.size(); ++k) {
            std::vector<int32_t> ids((size_t) T * n_cols);
            engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
            std::vector<uint32_t> rows(ids.begin(), ids.end());
            r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
        }
    }

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32`)
    // crosses as its own bytes and is dequantized there; any other expands on the CPU into two pinned pieces, a piece's
    // slot refilled only once its own copy is done. The layer's stream waits on stage_ready where it reads the rows;
    // the work waits on stage_free, the previous user of rows_all.
    bool stage_engram(size_t k, int card, int T, const EngramInfo& en, int n_cols, EngramReads& cur, EngramTiming& t) {
        Card& cd = cd_[(size_t) card];
        core::OnDevice here(dev_[(size_t) card]);
        const size_t nr = (size_t) T * (size_t) n_cols;
        const size_t piece = (size_t) (prefillp::kEngramRows / 2) * (size_t) n_cols;   // rows one host piece holds
        float* const base = host_->engram_rows;
        cur.open[k] = 0;
        const auto io0 = std::chrono::steady_clock::now();
        if (!m_.engram_reader().collect(cur.tickets[k], err_)) return false;
        t.io += ms_since(io0, std::chrono::steady_clock::now());
        const size_t raw_bytes = nr * en.row_bytes;
        DS_CUDA(cudaStreamWaitEvent(cd.stage_st, cd.stage_free, 0));
        // a table the card expands crosses as its own bytes: the i-quant rows, and MXFP8 (engram_mxfp8_f32 gives the
        // host's engram_row_f32 values bit for bit)
        const bool iq = en.row_bytes == kernels::iq_row_bytes(en.type, 256) && kernels::embed_type_supported(en.type);
        const bool mx8 = en.type == kEngramMxfp8 && en.row_bytes == engram_row_bytes(en.type, 256);
        if (nr > 0 && en.row_values == 256 && (iq || mx8) && raw_bytes <= cd.stage_raw_bytes) {
            DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
            if (mx8) engram_mxfp8_f32(cd.stage_raw, (int64_t) nr * 256 / 32, cd.rows_all, cd.stage_st);
            else kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
            DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
            return true;
        }
        for (size_t p0 = 0, q = 0; p0 < nr; p0 += piece, ++q) {
            const size_t np = std::min(piece, nr - p0);
            float* const rows_f = base + (q & 1) * piece * 256;
            const auto slot0 = std::chrono::steady_clock::now();
            DS_CUDA(cudaEventSynchronize(cd.stage_host[q & 1]));
            auto dequant = [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    engram_row_f32(en.type, en.row_values, raw(cur, k) + (p0 + r) * en.row_bytes, rows_f + r * 256);
            };
            const auto dq0 = std::chrono::steady_clock::now();
            {
                std::vector<std::thread> th;
                const size_t step = np / kEngramThreads + 1;
                for (size_t r0 = step; r0 < np; r0 += step) th.emplace_back(dequant, r0, std::min(np, r0 + step));
                dequant(0, std::min(np, step));
                for (std::thread& th0 : th) th0.join();
            }
            const auto dq1 = std::chrono::steady_clock::now();
            t.dequant += ms_since(dq0, dq1);
            DS_CUDA(cudaMemcpyAsync(cd.rows_all + p0 * 256, rows_f, np * 256 * sizeof(float), cudaMemcpyHostToDevice,
                                    cd.stage_st));
            DS_CUDA(cudaEventRecord(cd.stage_host[q & 1], cd.stage_st));
            t.host += ms_since(slot0, std::chrono::steady_clock::now()) - ms_since(dq0, dq1);
        }
        DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
        return true;
    }

    struct Tick {
        const std::function<void(int)>* fn = nullptr;
        int tokens = 0;
    };
    static void CUDART_CB tick(void* p) {
        const Tick* t = (const Tick*) p;
        if (t->fn && *t->fn) (*t->fn)(t->tokens);
    }
    std::vector<Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    bool piped_ = false;   ///< the chunk under way runs its first layers as two interleaved sub-chunks (pipe_layers)
    static constexpr size_t kEngramThreads = 8;

    // One card's part of the run: its ops' layer state stands there already, this is the chunk's working set.
    struct Card {
        std::unique_ptr<PrefillFfn> ffn;
        std::vector<void*> allocs;
        bool batch_open = false;   // this card's ops hold this read's batched attention
        float *x = nullptr, *x2 = nullptr, *cur = nullptr, *normed = nullptr, *attn = nullptr, *moe = nullptr,
              *sh = nullptr, *sum = nullptr, *coef_a = nullptr, *coef_f[2] = {nullptr, nullptr}, *hc_ws = nullptr,
              *rlogits = nullptr, *rw = nullptr, *kv_dev = nullptr, *rows_all = nullptr;
        int32_t* ids = nullptr;
        uint8_t* q8 = nullptr;
        cudaStream_t stage_st = nullptr;          // the Engram H2D copies of the layer ahead, beside this card's stream
        cudaEvent_t stage_host[2] = {nullptr, nullptr};   // a host piece's copy is done, so its slot may be refilled
        uint8_t* stage_raw = nullptr;             // a chunk's raw Engram rows, expanded on the card
        size_t stage_raw_bytes = 0;
        cudaEvent_t stage_ready = nullptr;        // the staged layer's last copy is done
        cudaEvent_t stage_free = nullptr;         // the last user of rows_all is done with it
        std::vector<cudaEvent_t> wait_ev;         // [2 per Engram layer] the layer's stream around its wait
    };

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        cudaStreamSynchronize(st_[0]);
        if (nc_ > 1) cudaStreamSynchronize(st_[1]);
    }

    // The chunk's rows and the last FFN's pre-mix cross to card 1, which runs layer `xcut_` on from here: over the
    // peer link where the cards reach each other's memory, or on one device (--diag-gpu-same) as a plain
    // device-to-device copy behind card 0's stream, or through pinned staging when neither works. Card 0's part is
    // whole before the copy starts; the chunk syncs both streams at its end, so the staging is free again next chunk.
    bool hand_off(int T, float*& pre_prev) {
        const size_t n = (size_t) g_.n_embd;
        const size_t xb = (size_t) T * kHcMult * n * sizeof(float), czb = (size_t) T * kHcCoef * sizeof(float);
        Card& a = cd_[0];
        Card& b = cd_[1];
        const int pf = (xcut_ - 1) & 1;   // the parity of the layer whose FFN mix card 0 last wrote
        float* const ca = a.coef_f[pf];
        float* const cb = b.coef_f[pf];
        if (peer_ || dev_[0] == dev_[1]) {
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaEventRecord(ev_link_, st_[0]));   // card 0's part, queued to here
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaStreamWaitEvent(st_[1], ev_link_, 0));
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));   // card 1's part of the chunk starts here
            for (int q = 0; q < 2; ++q) {
                const float* src = q ? ca : a.x;
                float* dst = q ? cb : b.x;
                const size_t bytes = q ? czb : xb;
                if (peer_)
                    DS_CUDA(cudaMemcpyPeerAsync(dst, dev_[1], src, dev_[0], bytes, st_[1]));
                else
                    DS_CUDA(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st_[1]));
            }
        } else {   // no link: out to pinned staging, drained, then in on card 1's stream
            {
                core::OnDevice here(dev_[0]);
                DS_CUDA(cudaMemcpyAsync(h_x_, a.x, xb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaMemcpyAsync(h_c_, ca, czb, cudaMemcpyDeviceToHost, st_[0]));
                DS_CUDA(cudaStreamSynchronize(st_[0]));   // the staging is whole before card 1 reads it
            }
            core::OnDevice here(dev_[1]);
            DS_CUDA(cudaEventRecord(ev_in_, st_[1]));
            DS_CUDA(cudaMemcpyAsync(b.x, h_x_, xb, cudaMemcpyHostToDevice, st_[1]));
            DS_CUDA(cudaMemcpyAsync(cb, h_c_, czb, cudaMemcpyHostToDevice, st_[1]));
        }
        pre_prev = cb;   // card 1 reads its own copy of the mix
        return true;
    }

    // `embd` set: the chunk is input embeddings, not tokens (picture rows).
    // `next` and `next_T`: the chunk after this one, whose Engram reads start now.
    bool chunk(const int32_t* tokens_in, const float* embd, int T, int64_t pos0, int off, std::vector<int32_t>& hist,
               const int32_t* next, int next_T);

    // Layers 0..P-1 of a long chunk on one main card beside a peer card run as two interleaved
    // sub-chunks A (rows [0, r)) and B (rows [r, T)), r a multiple of the attention's 1024-row sub-chunks. Per layer:
    // A up to its routing (its peer share starts), B's previous layer's end, B up to its routing (its share starts while
    // A's is computing), the main card's experts of both, A's end. The peer computes one sub-chunk's experts while the
    // main card reads the other's attention. P is the skip layer (every row runs the layers before it), else every layer.
    // Returns the first layer the plain loop runs (0: none pipelined), -1 on failure.
    int pipe_layers(int T, int64_t pos0, int off, int n_run, int yl, bool pictures, const HcArgs& hca, const RouterArgs& ra,
                    const std::function<bool(int)>& stage_ahead, const std::function<bool(size_t)>& stage_one,
                    const std::function<bool()>& stage_wait, const std::vector<uint8_t>& staged, bool* held,
                    float*& pre_prev);

    // dev rows [T][width] -> `<dir>/<name>.<layer>.<pos>.bin` per token, as the single-token loop writes them
    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
        if (dump_dir_.empty()) return;
        core::OnDevice here(dev_[card]);
        std::vector<float> h((size_t) T * width);
        cudaStreamSynchronize(st_[card]);
        basalt::core::device_copy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t) {
            const std::string path = dump_dir_ + "/" + name + "." + std::to_string(layer) + "." +
                                     std::to_string(pos0 + t) + ".bin";
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(h.data() + (size_t) t * width, sizeof(float), width, f);
                std::fclose(f);
            }
        }
    }

    // First layer: the collapse input is the stream 0 of each token.
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st) {
        cudaMemcpy2DAsync(cd.cur, n * sizeof(float), cd.x, 4 * n * sizeof(float), n * sizeof(float), (size_t) T,
                          cudaMemcpyDeviceToDevice, st);
    }

    DsModel& m_;
    const Geometry& g_;
    int cap_;
    int nc_ = 1;      // the cards the run divides its layers over
    int xcut_ = 0;    // the first layer card 1 runs
    bool peer_ = false;   // the cards can copy to each other's memory directly
    LayerOps* op_[2] = {nullptr, nullptr};
    cudaStream_t st_[2] = {nullptr, nullptr};
    int dev_[2] = {0, 0};
    Card cd_[2];
    std::unique_ptr<prefill::PeerShare> split_share_[2];   // [0]: card 0->1, [1]: card 1->0 temporary prompt helpers
    std::unique_ptr<StqPeerPrefill> split_stq_[2];         // [0]: card 0->1, [1]: card 1->0 temporary STQ prompt helpers
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_ = nullptr;   // card 0's part, queued to the hand-off (recorded on card 0)
    cudaEvent_t ev_in_ = nullptr;     // card 1's part: its span's start (recorded and timed on card 1)
    float* h_x_ = nullptr;   // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
};

}  // namespace basalt::models::deepseek41
