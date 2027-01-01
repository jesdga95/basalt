// src/models/deepseek41/prefill.cpp - the DeepSeek-V4.1 layer loop over a chunk of prompt tokens.
//
// Same per-layer sequence as the single-token loop (session_step.cpp), with every elementwise, mixing, norm, router and
// Engram step taken over T tokens at once. Attention and the experts go through the LayerOps batch entries, which
// keep the causal order inside the chunk. With gpu-mode split the layers divide over two cards: a layer and its
// buffers stand on the card that runs it, and the chunk crosses the cut through staging the hand-off orders around.
#include "basalt/core/card_link.hpp"
#include "basalt/core/device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/platform/clock.hpp"
#include "models/deepseek41/prefill.hpp"

#include "basalt/artifact/dequant.hpp"
#include "models/deepseek41/engram_rows.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_internal.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <thread>
#include <type_traits>
#include <utility>

namespace basalt::models::deepseek41 {
namespace {

#define DS_CUDA(call)                                                                                   \
    do {                                                                                                \
        cudaError_t e_ = (call);                                                                        \
        if (e_ != cudaSuccess) return fail(std::string(#call) + ": " + cudaGetErrorString(e_));         \
    } while (0)

double ms_since(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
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
        detach();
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
            cd_[c].release_gpu();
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

    bool init(std::string& err, bool peer_windows = false) {
        const size_t n = (size_t) g_.n_embd, C = (size_t) cap_;
        const size_t cols = (size_t) m_.pack().engram.hash.n_cols() * 256;
        dump_dir_ = m_.diag_dump();
        if (nc_ > 1) {   // the chunk crosses the cut over the link where the cards reach each other's memory
            peer_ = core::can_access_peer(dev_[0], dev_[1]) && core::can_access_peer(dev_[1], dev_[0]);
            if (!peer_ && dev_[0] != dev_[1]) {
                if (cudaMallocHost((void**) &h_x_, C * kHcMult * n * sizeof(float)) != cudaSuccess ||
                    cudaMallocHost((void**) &h_c_, C * kHcCoef * sizeof(float)) != cudaSuccess) {
                    err = "out of pinned memory for the split hand-off";
                    return false;
                }
            }
        }
        const size_t q8 = std::max<size_t>(kernels::native_q8_1_bytes((int) std::max<size_t>(cols, n), 8), 1 << 16);
        host_ = &m_.prompt_host();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            Card& cd = cd_[c];
            cd.ffn = make_prefill_ffn(m_, *op_[c], cap_, err, nc_ > 1 ? c : 0, peer_windows);
            if (!cd.ffn) return false;
            if (!op_[c]->expert_tier(err)) return false;   // the FFN has it open by now
            cd.batch_open = op_[c]->open_batch(cap_, err, cd.ffn->attention_loan());
            if (!cd.batch_open) return false;
            auto buf = [&](auto*& p, size_t count) {
                void* v = nullptr;
                if (cudaMalloc(&v, count * sizeof(*p)) != cudaSuccess) return false;
                cd.allocs.push_back(v);
                p = (std::remove_reference_t<decltype(p)>) v;
                return true;
            };
            // Both HC updates overwrite x. Engram, attention and routed output share scratch in stream order.
            const size_t scratch = prefillp::engram_scratch_rows(cap_);
            // - attn dies at attention hc_post before moe is written by routed FFN.
            // - cur holds only the first attention input, consumed before the shared FFN writes sh.
            // - normed dies after shared+routed FFN read it, before sum = moe + sh is written (add keeps 3 disjoint pointers).
            bool ok = buf(cd.x, C * 4 * n) && buf(cd.kv_dev, scratch * n) && buf(cd.cur, C * n) && buf(cd.normed, C * n) &&
                      buf(cd.coef_a, C * kHcCoef) && buf(cd.coef_f[0], C * kHcCoef) && buf(cd.coef_f[1], C * kHcCoef) &&
                      buf(cd.hc_ws, hc_mixes_workspace_floats(cap_)) && buf(cd.rlogits, C * (size_t) g_.n_expert) &&
                      buf(cd.rw, C * 8) && buf(cd.ids, C * 8) &&
                      buf(cd.q8, q8) && buf(cd.rows_all, C * (cols ? cols : 1));
            if (ok) {
                cd.attn = cd.kv_dev;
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
             std::string& err, const model::PrefillCallbacks& callbacks,
             const int32_t* next_tokens = nullptr, int next_n = 0) override {
        // the layers past the first ratio-1 layer read earlier positions through its compressed rows only, and each looks
        // back one window more than the one before: rows further from the prompt's last token than that need nothing else
        const int yl = skip_layer();
        cut_ = yl > 0 && rows_after >= 0 ? prefillp::far_below(pos0 + n + rows_after, g_.n_layers, yl, kWindow) : 0;
        left_rows_ = cut_ > pos0;
        return run_rows(tokens, nullptr, n, pos0, hist, err, callbacks, next_tokens, next_n);
    }
    bool run_embeddings(const float* rows, int n, int64_t pos0, std::vector<int32_t>& hist, std::string& err,
                        const model::PrefillCallbacks& callbacks) override {
        cancel_ahead();
        cut_ = 0;
        left_rows_ = false;
        return run_rows(nullptr, rows, n, pos0, hist, err, callbacks);
    }
    void cancel_ahead() override {
        finish_reads(ahead_);
        ahead_ = EngramReads{};
    }

    void open_split_shares(int total_tokens, bool allow_skip = true) override;
    void close_split_shares() override;
    bool try_enable_dual(uint64_t after_bytes, uint64_t min_free_bytes) override;

    int capacity() const override { return cap_; }

    void detach() override {
        sync_streams();
        close_split_shares();
        cancel_ahead();
        layer_tap = {};
        chunk_done = {};
        index_tap = {};
        tail_tap = {};
        cut_ = 0;
        left_rows_ = false;
        dual_ready_ = false;
        err_.clear();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            if (cd_[c].stage_st) cudaStreamSynchronize(cd_[c].stage_st);
            cd_[c].release_dual();
            if (cd_[c].ffn) {
                cd_[c].ffn->disable_dual();
                cd_[c].ffn->detach();
            }
            if (op_[c]) op_[c]->disable_batch_dual();
            if (cd_[c].batch_open && op_[c]) op_[c]->close_batch();
            cd_[c].batch_open = false;
            op_[c] = nullptr;
            st_[c] = nullptr;
        }
    }

    bool rebind(LayerOps* const ops[2], void* const stream[2], std::string& err) override {
        if (op_[0] == ops[0] && st_[0] == (cudaStream_t) stream[0] &&
            (nc_ < 2 || (op_[1] == ops[1] && st_[1] == (cudaStream_t) stream[1])) &&
            cd_[0].batch_open && (nc_ < 2 || cd_[1].batch_open)) return true;
        detach();
        for (int c = 0; c < nc_; ++c) {
            core::OnDevice here(dev_[c]);
            op_[c] = ops[c];
            st_[c] = (cudaStream_t) stream[c];
            if (cd_[c].ffn && !cd_[c].ffn->rebind(*op_[c], err)) {
                detach();
                return false;
            }
            cd_[c].batch_open = op_[c]->open_batch(cap_, err, cd_[c].ffn->attention_loan());
            if (!cd_[c].batch_open) {
                detach();
                return false;
            }
            if (cd_[c].stage_free) cudaEventRecord(cd_[c].stage_free, st_[c]);
        }
        return true;
    }

    bool left_rows() const override { return left_rows_; }

    // The prompt-skip cut layer when enabled and its shape allows it, else -1.
    int skip_layer() const {
        return prefillp::prompt_skip_layer(m_.tiers().prompt_skip, g_.n_layers, g_.compress_ratio,
                                           m_.pack().engram.layers);
    }

    bool run_rows(const int32_t* tokens, const float* embd, int n, int64_t pos0, std::vector<int32_t>& hist,
                  std::string& err, const model::PrefillCallbacks& callbacks,
                  const int32_t* next_tokens = nullptr, int next_n = 0) {
        if (pos0 == 0) {
            cancel_ahead();
            hist.clear();
            for (int c = 0; c < nc_; ++c) op_[c]->reset();
        }
        if ((int64_t) hist.size() != pos0) {
            err = "positions must be consecutive from 0 (the session keeps one sequence)";
            return false;
        }
        static_assert(prefillp::kDualMinChunkTokens >= kDsparkWindow, "paired tail must hold the draft feature window");
        const int yl = skip_layer();
        const prefillp::Dims pd = m_.prompt_dims();
        for (int off = 0; off < n;) {
            const int T = std::min(cap_, n - off);
            err_.clear();
            // Pair two consecutive chunks layer-major across 0..yl-1 when chunk 0 stops at layer yl, halving cold-expert H2D.
            const int rem0 = n - off - T;
            const int T1 = rem0 > 0 ? std::min(cap_, rem0) : 0;
            tail_rows = 0;   // only chunk() can supply rows to the tail tap
            const bool pair_ok = dual_ready_ && nc_ == 1 && tokens && !embd && dump_dir_.empty() &&
                                 prefillp::dual_pair_shape_ok(pd, cap_, T, T1, cut_ - (pos0 + off), yl, (bool) tail_tap) &&
                                 cd_[0].ffn && cd_[0].ffn->can_dual_ahead(T);
            int step = T;
            const int32_t* next_ptr = nullptr;
            int next_T = 0;
            if (pair_ok) {
                step = T + T1;
                const int rem1 = n - off - step;
                if (rem1 > 0) {
                    next_ptr = tokens + off + step;
                    next_T = std::min(cap_, rem1);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            } else if (tokens) {
                if (rem0 > 0) {
                    next_ptr = tokens + off + T;
                    next_T = std::min(cap_, rem0);
                } else if (next_tokens && next_n > 0) {
                    next_ptr = next_tokens;
                    next_T = std::min(cap_, next_n);
                }
            }
            core::progress_at("deepseek41 prefill: preparing chunk from token", pos0 + off);
            // Queued layer ticks borrow this call's live callback until the streams finish.
            struct DrainOnFailure {
                PrefillImpl* owner;
                ~DrainOnFailure() { if (owner) owner->sync_streams(); }
            } drain{this};
            const bool ok = pair_ok
                                ? chunk_pair(tokens + off, T, pos0 + off, tokens + off + T, T1, pos0 + off + T, off,
                                             hist, next_ptr, next_T, callbacks.live)
                                : chunk(tokens ? tokens + off : nullptr,
                                        embd ? embd + (size_t) off * g_.n_embd : nullptr, T, pos0 + off, off, hist,
                                        next_ptr, next_T, callbacks.live);
            if (!ok) {
                err = err_.empty() ? "deepseek41: prefill failed" : err_;
                return false;
            }
            drain.owner = nullptr;
            off += step;
            if (callbacks.progress) callbacks.progress(off);
            if (callbacks.stop && callbacks.stop()) {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                break;
            }
        }
        return true;
    }

private:
    using EngramReads = prefill_detail::EngramReads;
    using EngramTiming = prefill_detail::EngramTiming;

    uint8_t* raw(const EngramReads& r, size_t layer) const {
        return host_->engram_raw[r.set].data() + layer * host_->engram_layer;
    }

    // Prepares `r` to read into the set `other` does not hold, without queuing SSD reads yet.
    void init_reads(EngramReads& r, const EngramReads& other, int T, int64_t pos0, uint64_t hash) {
        const EngramInfo& en = m_.pack().engram;
        finish_reads(r);
        r.pos0 = pos0;
        r.T = T;
        r.hash = hash;
        r.set = other.set == 0 ? 1 : 0;
        r.tickets.assign(en.layers.size(), {});
        r.open.assign(en.layers.size(), 0);
    }

    // Queues one Engram layer's SSD reads into `r` (caller ensures `hist` covers `[0, pos0)`).
    void issue_layer_read(EngramReads& r, size_t k, const int32_t* tokens, int T, int64_t pos0,
                          const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        int32_t prev[8] = {0};
        const int np = en.hash.n_gram - 1;
        for (int j = 0; j < np; ++j) {
            const int64_t q = pos0 - np + j;
            prev[j] = q >= 0 ? hist[(size_t) q] : 0;
        }
        std::vector<int32_t> ids((size_t) T * n_cols);
        engram_hash(en.hash, (int) k, tokens, T, pos0, pos0 == 0 ? nullptr : prev, ids.data());
        std::vector<uint32_t> rows(ids.begin(), ids.end());
        r.tickets[k] = m_.engram_reader().issue(rows.data(), rows.size(), raw(r, k));
        r.open[k] = 1;
    }

    // Reads every Engram layer into the set `other` does not hold, in layer order so earlier layers finish first.
    void issue_reads(EngramReads& r, const EngramReads& other, const int32_t* tokens, int T, int64_t pos0,
                     const std::vector<int32_t>& hist) {
        const EngramInfo& en = m_.pack().engram;
        const uint64_t h = prefill_detail::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
        init_reads(r, other, T, pos0, h);
        const std::vector<size_t> order = prefillp::engram_layer_order(en.layers, g_.n_layers, false);
        for (size_t k : order) issue_layer_read(r, k, tokens, T, pos0, hist);
    }

    void finish_reads(EngramReads& r) {
        std::string ignored;
        for (size_t k = 0; k < r.open.size(); ++k)
            if (r.open[k]) m_.engram_reader().collect(r.tickets[k], ignored);
        r.open.clear();
    }

    // Fills `card`'s rows_all with one Engram layer's rows ahead of that layer, on the card's staging stream, so the
    // H2D and the dequant land under the layers that run before it. A raw format the card expands (`iq_dequant_f32` or
    // `engram_dequant_mxfp8_f32` for MXFP8)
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
        if (nr > 0 && en.row_values == 256 && raw_bytes <= cd.stage_raw_bytes) {
            if (en.type == kEngramMxfp8 && en.row_bytes == engram_row_bytes(kEngramMxfp8, 256)) {
                DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
                engram_dequant_mxfp8_f32(cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
                DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
                return true;
            }
            if (en.row_bytes == kernels::iq_row_bytes(en.type, 256) && kernels::embed_type_supported(en.type)) {
                DS_CUDA(cudaMemcpyAsync(cd.stage_raw, raw(cur, k), raw_bytes, cudaMemcpyHostToDevice, cd.stage_st));
                kernels::iq_dequant_f32(en.type, cd.stage_raw, (int64_t) nr * 256, cd.rows_all, cd.stage_st);
                DS_CUDA(cudaEventRecord(cd.stage_ready, cd.stage_st));
                return true;
            }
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

    std::vector<prefill_detail::Tick> ticks_;
    EngramReads ahead_;
    PromptHost* host_ = nullptr;   ///< the tier's: embedding and Engram pieces, the two Engram read sets
    int64_t cut_ = 0;   ///< positions before this one stop at skip_layer()'s compressor
    bool left_rows_ = false;
    static constexpr size_t kEngramThreads = 8;

    using Card = prefill_detail::Card;

    bool fail(const std::string& s) {
        err_ = s;
        return false;
    }
    const float* wf(int layer, const char* suffix) {
        const DevTensor* t = m_.tensor(layer, suffix);
        return t ? (const float*) t->ptr : nullptr;
    }
    void sync_streams() {
        for (int c = 0; c < nc_; ++c) {
            if (!st_[c]) continue;
            core::OnDevice here(dev_[c]);
            cudaStreamSynchronize(st_[c]);
        }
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
               const int32_t* next, int next_T, const std::function<void(int)>& live) {
        const size_t n = (size_t) g_.n_embd;
        std::string err;
        const std::vector<int32_t> dead((size_t) (embd ? T : 0), -1);
        const int32_t* tokens = embd ? dead.data() : tokens_in;
        const size_t hist_before = hist.size();
        struct HistRollback {
            std::vector<int32_t>& h;
            size_t before;
            bool commit = false;
            ~HistRollback() {
                if (!commit) h.resize(before);
            }
        } rollback{hist, hist_before, false};

        // rows before `cut` stop at layer yl's compressor; with every row before it the chunk ends there
        const int yl = skip_layer();
        const int cut = yl > 0 && cut_ > pos0 ? (int) std::min<int64_t>(cut_ - pos0, T) : 0;
        const int n_run = cut == T ? yl + 1 : g_.n_layers;
        // Only the tail tap reads what leaves the last layer here (the prompt's last token runs as a decode step): once its
        // attention has written the cache, its FFN runs the tapped rows alone, or the chunk is done. A dump still gets
        // all of it.
        tail_rows = tail_tap && n_run == g_.n_layers ? std::min(T - cut, kWindow) : 0;
        const bool dumps = !dump_dir_.empty();
        const int n_ffn = cut == T ? yl : g_.n_layers - (dumps || tail_rows > 0 ? 0 : 1);
        const auto ffn_from = [&](int il) {   // the first row of the layer's FFN
            return il + 1 == g_.n_layers && !dumps ? T - tail_rows : yl > 0 && il >= yl ? cut : 0;
        };

        // Engram rows for every Engram layer: reuse lookahead if it matches, else issue only the first Engram layer
        // before embedding lookup so its SSD reads overlap embeddings and layer 0 without mutex or I/O contention from
        // later layers or the next chunk. Later Engram layers and `ahead_` are queued after GPU work is in flight.
        const EngramInfo& en = m_.pack().engram;
        const int n_cols = en.hash.n_cols();
        const std::vector<size_t> eng_order = prefillp::engram_layer_order(en.layers, n_run, embd != nullptr);
        EngramReads cur;
        struct Close {
            PrefillImpl* s;
            EngramReads* r;
            ~Close() { s->finish_reads(*r); }
        } close_reads{this, &cur};
        // Index into eng_order of the next layer not yet issued. Invariant: every eng_order[j] with j < cur_next_issue
        // is either open (SSD read queued) or already staged; issue_deferred_engram and stage_one advance it past both.
        size_t cur_next_issue = eng_order.size();
        bool ahead_pending = !en.layers.empty() && !embd && next && next_T > 0;
        if (!en.layers.empty() && !embd) {
            const uint64_t cur_hash = prefill_detail::engram_window_hash(en.hash.n_gram, tokens, T, pos0, hist);
            if (ahead_.pos0 == pos0 && ahead_.T == T && ahead_.hash == cur_hash) {
                cur = std::move(ahead_);
                ahead_ = EngramReads{};
            } else {
                finish_reads(ahead_);
                ahead_ = EngramReads{};
                init_reads(cur, ahead_, T, pos0, cur_hash);
                cur_next_issue = 0;
                if (!eng_order.empty()) {
                    issue_layer_read(cur, eng_order[0], tokens, T, pos0, hist);
                    cur_next_issue = 1;
                }
            }
        }

        // cur is free until the first layer. Upload each row once and expand it into x on the same stream.
        {
            core::OnDevice here(dev_[0]);
            const int rows = prefillp::kEmbedRows;
            float* const emb = host_->embed.data();
            for (int t0 = 0; t0 < T; t0 += rows) {
                const int nt = std::min(rows, T - t0);
                for (int i = 0; i < nt; ++i) {
                    const int t = t0 + i;
                    float* row = emb + (size_t) i * n;
                    if (embd) std::copy(embd + (size_t) t * n, embd + (size_t) (t + 1) * n, row);
                    else if (!m_.embedding_row(tokens[t], row, err)) return fail(err);
                }
                DS_CUDA(cudaMemcpyAsync(cd_[0].cur, emb, (size_t) nt * n * sizeof(float), cudaMemcpyHostToDevice, st_[0]));
                broadcast_streams(cd_[0].cur, cd_[0].x + (size_t) t0 * kHcMult * n, nt, (int) n, st_[0]);
                DS_CUDA(cudaStreamSynchronize(st_[0]));
            }
        }
        hist.insert(hist.end(), tokens, tokens + T);

        {
            std::vector<int> layer_tokens((size_t) n_ffn);
            for (size_t il = 0; il < layer_tokens.size(); ++il) layer_tokens[il] = T - ffn_from((int) il);
            // the FFNs take their card's layers in its order: card 0's entries are layer 0 up, card 1's the cut up
            const size_t n0 = std::min(layer_tokens.size(), nc_ > 1 ? (size_t) xcut_ : layer_tokens.size());
            if (cd_[0].ffn && n0 > 0)
                cd_[0].ffn->chunk_layers(std::vector<int>(layer_tokens.begin(), layer_tokens.begin() + (ptrdiff_t) n0));
            if (nc_ > 1 && cd_[1].ffn && layer_tokens.size() > (size_t) xcut_)
                cd_[1].ffn->chunk_layers(std::vector<int>(layer_tokens.begin() + xcut_, layer_tokens.end()));
        }

        EngramTiming timing;   // the chunk's Engram staging: SSD wait, CPU dequant, and the GPU's wait at its layer
        // The Engram layers this run reaches, in layer order (the meta need not list them so), and the next one staged.
        // Picture rows (`embd != nullptr`) skip Engram completely, so none are staged or timed.
        std::vector<uint8_t> staged(en.layers.size(), 0);
        // ready() also drives a non-blocking I/O reap when no thread owns DirectFile, so polling it here helps
        // drain in-flight Engram reads before queuing the next layer instead of competing with it.
        auto cur_ssd_busy = [&]() {
            for (size_t i = 0; i < cur.open.size(); ++i)
                if (cur.open[i] && !m_.engram_reader().ready(cur.tickets[i])) return true;
            return false;
        };
        const auto issue_deferred_engram = [&]() {
            if (cur_next_issue < eng_order.size() && !cur_ssd_busy()) {
                issue_layer_read(cur, eng_order[cur_next_issue++], tokens, T, pos0, hist);
            } else if (ahead_pending && cur_next_issue >= eng_order.size() && !cur_ssd_busy()) {
                issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
                ahead_pending = false;
            }
        };
        const auto next_unstaged = [&]() {
            for (size_t i : eng_order)
                if (!staged[i]) return i;
            return en.layers.size();
        };
        const auto stage_one = [&](size_t k) -> bool {
            if (k < cur.open.size() && !cur.open[k]) {
                issue_layer_read(cur, k, tokens, T, pos0, hist);
                while (cur_next_issue < eng_order.size() &&
                       (staged[eng_order[cur_next_issue]] || cur.open[eng_order[cur_next_issue]]))
                    ++cur_next_issue;
            }
            if (!stage_engram(k, m_.card_of(en.layers[k]), T, en, n_cols, cur, timing)) return false;
            staged[k] = 1;
            return true;
        };
        // rows_all (and the raw staging beside it) holds one layer's rows per card: the next layer is staged ahead only
        // once the staged one has been used, or its copies would land under the layer still reading them.
        bool held[2] = {false, false};
        const auto stage_ahead = [&](int il) -> bool {
            const size_t nk = next_unstaged();
            if (nk >= en.layers.size() || en.layers[nk] == il) return true;
            const int c = m_.card_of(en.layers[nk]);
            if (held[c] || !cur.open[nk] || !m_.engram_reader().ready(cur.tickets[nk])) return true;
            if (!stage_one(nk)) return false;
            held[c] = true;
            return true;
        };
        float* pre_prev = nullptr;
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
        const int K = g_.n_used;

        // GPU-timeline marks around the attention and FFN of every layer, summed into the split line at the end; each
        // event belongs to the card whose layer it brackets, and card 1's span starts at the hand-off
        {
            core::OnDevice here(dev_[0]);
            cudaEventRecord(ev_.back(), st_[0]);
        }

        // a host function queued after each layer reports the layers done when the GPU gets there: no synchronization
        ticks_.resize((size_t) n_run);
        for (int il = 0; il < n_run; ++il) {
            core::progress_at("deepseek41 prefill: submitting layer", il, pos0);
            const int card = m_.card_of(il);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            cudaStream_t st = st_[(size_t) card];
            if (nc_ > 1 && il == xcut_ && !hand_off(T, pre_prev)) return false;   // the layers from here run on card 1
            // A later Engram layer's rows are dequantized and copied as soon as their reads have landed, under the
            // layers before it: the CPU never waits on the SSD to start them, and the layer only waits for the rest.
            if (!embd && !stage_ahead(il)) return false;
            for (size_t k = 0; k < en.layers.size(); ++k) {
                if (en.layers[k] != il || embd) continue;   // picture rows get no Engram contribution
                if (!staged[k] && !stage_one(k)) return false;   // the reads had not landed yet: wait here
                cudaEventRecord(cd.wait_ev[2 * k], st);
                DS_CUDA(cudaStreamWaitEvent(st, cd.stage_ready, 0));   // the rows are whole before this layer reads them
                cudaEventRecord(cd.wait_ev[2 * k + 1], st);
                const DevTensor* kvw = m_.tensor(il, "engram_kv.weight");
                const DevTensor* gw = m_.tensor(il, "engram_gate.weight");
                if (!kvw || !gw) return fail("layer " + std::to_string(il) + " has no Engram tensors");
                const int in = n_cols * 256;
                const int stripe = prefillp::engram_stripe(cap_);
                for (int t = 0; t < T; t += stripe) {
                    const int count = std::min(stripe, T - t);
                    float* input = cd.rows_all + (size_t) t * in;
                    if (!(cd.ffn && cd.ffn->dense_rows(kvw->ptr, kvw->type, (int) (5 * n), in, input, count, cd.kv_dev, st))) {
                        for (int t0 = 0; t0 < count; t0 += 8) {
                            const int nc = std::min(8, count - t0);
                            dense_f32(*kvw, input + (size_t) t0 * in, cd.q8, cd.kv_dev + (size_t) t0 * 5 * n, in,
                                      (int) (5 * n), nc, st);
                        }
                    }
                    op_[card]->adapt_chunk(il, At::Engram, input, cd.kv_dev, count, st);
                    EngramArgs ea;
                    ea.n_embd = (int) n;
                    engram_apply(cd.kv_dev, (const float*) gw->ptr, nullptr, count, ea, cd.x + (size_t) t * 4 * n, st);
                }
                DS_CUDA(cudaEventRecord(cd.stage_free, st));   // rows_all is free once this layer's use runs
                held[card] = false;
                if (!stage_ahead(il)) return false;
            }

            // past layer yl only the rows from the cut on; at it every row reaches the attention sublayer's input
            const int r0 = yl > 0 && il > yl ? cut : 0;
            const int rq = yl > 0 && il >= yl ? cut : 0, r1 = ffn_from(il);
            const int Ta = T - r0, Tq = T - rq, Tf = T - r1;
            if (cd.ffn && il < n_ffn && !cd.ffn->prime_files(il, Tf, err)) return fail(err);
            if (layer_tap) layer_tap(il, cd.x + (size_t) r0 * 4 * n, Ta, st);
            // attention sublayer
            hc_mixes_prompt(cd.x + (size_t) r0 * 4 * n, wf(il, "hc_attn_fn.weight"), wf(il, "hc_attn_scale.weight"),
                            wf(il, "hc_attn_base.weight"), Ta, hca, cd.hc_ws, cd.coef_a + (size_t) r0 * kHcCoef, st);
            if (pre_prev) {
                hc_pre_rms_norm(cd.x + (size_t) r0 * 4 * n, pre_prev + (size_t) r0 * kHcCoef, kHcCoef, wf(il, "attn_norm.weight"), Ta, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r0 * n, st);
            } else {
                hc_pre_first(cd, T, n, st);
                rms_norm(cd.cur, wf(il, "attn_norm.weight"), T, (int) n, g_.rms_eps, cd.normed, st);
            }
            cudaEventRecord(ev_[(size_t) il * 3], st);
            if (il == yl && cut > 0 && !op_[card]->compress_batch(il, pos0, cut, cd.normed, st, err)) return fail(err);
            if (Tq > 0 && !op_[card]->attention_batch(il, pos0 + rq, Tq, tokens + rq, cd.normed + (size_t) rq * n, cd.attn + (size_t) rq * n, (int) n, st, err))
                return fail(err);
            if (Tq > 0 && index_tap && !index_tap(il, Tq, st)) return fail("deepseek41: the index rows' tap failed");
            cudaEventRecord(ev_[(size_t) il * 3 + 1], st);
            if (Tf > 0 && il < n_ffn) {
                dump_rows("attn_out", il, pos0 + r1, Tf, cd.attn + (size_t) r1 * n, n, card);
                hc_post(cd.attn + (size_t) r1 * n, cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);

                // FFN sublayer
                float* coef_f = cd.coef_f[il & 1];   // consecutive layers alternate the card's two mixes
                hc_mixes_prompt(cd.x + (size_t) r1 * 4 * n, wf(il, "hc_ffn_fn.weight"), wf(il, "hc_ffn_scale.weight"),
                                wf(il, "hc_ffn_base.weight"), Tf, hca, cd.hc_ws, coef_f + (size_t) r1 * kHcCoef, st);
                hc_pre_rms_norm(cd.x + (size_t) r1 * 4 * n, cd.coef_a + (size_t) r1 * kHcCoef, kHcCoef, wf(il, "ffn_norm.weight"), Tf, (int) n, g_.rms_eps,
                                nullptr, cd.normed + (size_t) r1 * n, st);
                // picture rows select experts with the image bias
                const float* bias = embd ? wf(il, "exp_probs_b_vl.bias") : nullptr;
                if (!bias) bias = wf(il, "exp_probs_b.bias");
                const float* nx = cd.normed + (size_t) r1 * n;
                route_tokens(m_, il, nx, bias, Tf, ra, cd.rlogits, cd.ids, cd.rw, st, Tf >= 256 && n % 32 == 0);
                if (cd.ffn) {
                    if (!cd.ffn->prepare_routed(il, Tf, cd.ids, st, nx, err)) return fail(err);
                    if (!cd.ffn->shared(il, Tf, nx, cd.sh, st, err)) return fail(err);
                    if (!cd.ffn->routed(il, Tf, nx, cd.ids, cd.rw, cd.moe, st, err)) return fail(err);
                } else {
                    if (!op_[card]->routed_experts_batch(il, pos0 + r1, Tf, nx, cd.ids, cd.rw, K, cd.moe, (int) n, st, err)) return fail(err);
                    if (!op_[card]->shared_expert_batch(il, pos0 + r1, Tf, nx, cd.sh, (int) n, st, err)) return fail(err);
                }
                dump_rows("ffn_moe_out", il, pos0 + r1, Tf, cd.moe, n, card);
                dump_rows("ffn_shexp", il, pos0 + r1, Tf, cd.sh, n, card);
                add(cd.moe, cd.sh, cd.sum, (int) (Tf * n), st);
                hc_post(cd.sum, cd.x + (size_t) r1 * 4 * n, coef_f + (size_t) r1 * kHcCoef, kHcCoef, Tf, (int) n, cd.x + (size_t) r1 * 4 * n, st);
                op_[card]->adapt_chunk(il, At::Stream, cd.x + (size_t) r1 * 4 * n, cd.x + (size_t) r1 * 4 * n, Tf, st);
                dump_rows("l_out", il, pos0 + r1, Tf, cd.x + (size_t) r1 * 4 * n, 4 * n, card);
                pre_prev = coef_f;
            }
            cudaEventRecord(ev_[(size_t) il * 3 + 2], st);
            if (live && il + 1 < n_run) {   // the chunk's end is reported by `progress`
                ticks_[(size_t) il] = {&live, off + (int) ((int64_t) T * (il + 1) / n_run)};
                DS_CUDA(cudaLaunchHostFunc(st, &prefill_detail::tick, &ticks_[(size_t) il]));
            }
            if (!embd) issue_deferred_engram();
        }
        if (ahead_pending) {
            finish_reads(cur);
            issue_reads(ahead_, cur, next, next_T, pos0 + T, hist);
            ahead_pending = false;
        }
        if (tail_rows > 0) {   // the head's input for the chunk's last rows, as a decode window computes it
            const int card = m_.card_of(g_.n_layers - 1);
            core::OnDevice here(dev_[(size_t) card]);
            Card& cd = cd_[(size_t) card];
            const size_t from = (size_t) (T - tail_rows);
            hc_pre_rms_norm(cd.x + from * 4 * n, pre_prev + from * kHcCoef, kHcCoef,
                            (const float*) m_.tensor("output_norm.weight")->ptr, tail_rows, (int) n, g_.rms_eps, nullptr,
                            cd.normed, st_[(size_t) card]);
            if (!tail_tap(cd.normed, tail_rows, st_[(size_t) card])) return fail("deepseek41: the last rows' tap failed");
        }
        for (int c = 0; c < nc_; ++c) {
            core::progress_at("deepseek41 prefill: waiting for CUDA device", dev_[c], pos0);
            DS_CUDA(cudaStreamSynchronize(st_[c]));
        }
        core::progress_at("deepseek41 prefill: finishing chunk from token", pos0);
        auto elapsed_ms = [](cudaEvent_t a, cudaEvent_t b) -> float {
            float ms = 0.f;
            if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
                (void) cudaGetLastError();   // best-effort telemetry must never leave a sticky CUDA error
                return 0.f;
            }
            return ms;
        };
        for (size_t i : eng_order) {   // the GPU's wait for each Engram layer's rows, from the marks at the layer
            const int c = m_.card_of(en.layers[i]);
            core::OnDevice there(dev_[(size_t) c]);
            timing.wait += elapsed_ms(cd_[(size_t) c].wait_ev[2 * i], cd_[(size_t) c].wait_ev[2 * i + 1]);
        }
        if (chunk_done && !chunk_done(T, pos0, err)) return fail(err);
        {
            float attn_ms = 0, ffn_ms = 0, all_ms = 0;
            for (int il = 0; il < n_run; ++il) {
                attn_ms += elapsed_ms(ev_[(size_t) il * 3], ev_[(size_t) il * 3 + 1]);
                ffn_ms += elapsed_ms(ev_[(size_t) il * 3 + 1], ev_[(size_t) il * 3 + 2]);
            }
            // the whole is each card's span, end to end; events only time across one card's timeline
            const int last0 = std::min(n_run, nc_ > 1 ? xcut_ : n_run) - 1;
            all_ms = elapsed_ms(ev_.back(), ev_[(size_t) last0 * 3 + 2]);
            // the first layer also carries the one-time tier load; the rest scale to a whole pass
            float rest_ms = all_ms;
            if (last0 > 0) rest_ms = elapsed_ms(ev_[2], ev_[(size_t) last0 * 3 + 2]);
            if (nc_ > 1 && n_run > xcut_) {
                const float t = elapsed_ms(ev_in_, ev_[(size_t) (n_run - 1) * 3 + 2]);
                all_ms += t;
                rest_ms += t;
            }
            const float pass_ms = n_run > 1 ? rest_ms * (float) n_run / (float) (n_run - 1) : all_ms;
            char far_note[48] = "";   // not `far`: a macro on Windows
            if (cut > 0) std::snprintf(far_note, sizeof far_note, ", %d of them to layer %d", cut, yl);
            basalt::log::info("basalt deepseek41", "prefill chunk of %d tokens%s: attention %.0f ms, ffn %.0f ms, engram %.0f ms "
                         "(wait %.0f, io %.0f, dequant %.0f, host %.0f), other %.0f ms; layers 1.. %.0f ms (%.0f ms per pass)\n",
                         T, far_note, attn_ms, ffn_ms, timing.wait + timing.io + timing.dequant + timing.host, timing.wait, timing.io,
                         timing.dequant, timing.host, all_ms - attn_ms - ffn_ms, rest_ms, pass_ms);
        }
        rollback.commit = true;
        return true;
    }

    void dump_rows(const char* name, int layer, int64_t pos0, int T, const float* dev, size_t width, int card) {
        prefill_detail::dump_rows_to_dir(dump_dir_, name, layer, pos0, T, dev, width, dev_[card], st_[card]);
    }

    // First layer: the collapse input is the stream 0 of each token.
    void hc_pre_first(const Card& cd, int T, size_t n, cudaStream_t st, const float* x_src = nullptr) {
        cudaMemcpy2DAsync(cd.cur, n * sizeof(float), x_src ? x_src : cd.x, 4 * n * sizeof(float), n * sizeof(float),
                          (size_t) T, cudaMemcpyDeviceToDevice, st);
    }
    bool chunk_pair(const int32_t* tok0, int T0, int64_t pos0, const int32_t* tok1, int T1, int64_t pos1, int off0,
                    std::vector<int32_t>& hist, const int32_t* next, int next_T, const std::function<void(int)>& live);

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
    bool split_share_skip_ = false;
    std::unique_ptr<StqPeerPrefill> split_stq_[2];         // [0]: card 0->1, [1]: card 1->0 temporary STQ prompt helpers
    std::vector<cudaEvent_t> ev_;
    cudaEvent_t ev_link_ = nullptr;   // card 0's part, queued to the hand-off (recorded on card 0)
    cudaEvent_t ev_in_ = nullptr;     // card 1's part: its span's start (recorded and timed on card 1)
    float* h_x_ = nullptr;   // the pinned staging of a hand-off with no link: the rows, and the FFN's pre-mix
    float* h_c_ = nullptr;
    std::string err_;
    std::string dump_dir_;
    bool dual_ready_ = false;
};

#include "prefill_split_shares.hpp"
#include "prefill_dual.hpp"

}  // namespace

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps& ops, void* stream, int max_chunk,
                                      std::string& err, bool peer_windows) {
    LayerOps* op[2] = { &ops, &ops };
    void* st[2] = { stream, stream };
    auto p = std::make_unique<PrefillImpl>(model, op, st, max_chunk);
    if (!p->init(err, peer_windows)) return nullptr;
    return p;
}

std::unique_ptr<Prefill> make_prefill(DsModel& model, LayerOps* const ops[2], void* const stream[2], int max_chunk,
                                      std::string& err) {
    auto p = std::make_unique<PrefillImpl>(model, ops, stream, max_chunk);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
