// src/models/deepseek41/attn_batch.cpp - attention of a chunk of prompt tokens for one layer.
//
// The dense projections (wkv, wq_a, wq_b, wo_a, wo_b) run over sub-chunks of kSub tokens as MMQ GEMMs. Between them
// the window, compressor and indexer run over the whole sub-chunk and the sparse attention in groups of kMqaT tokens,
// with the positions, window bounds and top-k ids of the whole chunk held on the device. The window rows of a
// sub-chunk are staged in a larger ring than the decode ring, which still receives the rows decode will read.
#include "models/deepseek41/attn_batch.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include "basalt/adapter/apply.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"
#include "basalt/models/deepseek41/prefill_attn.hpp"
#include "basalt/models/deepseek41/prefill_index.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/attn_dense.hpp"
#include "models/deepseek41/dense_exl3_prompt.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::deepseek41 {
namespace {

int kv_source(int il) {
    if (il < 2) return -1;
    if (il < 8) return 2;
    if (il < 14) return 8;
    if (il < 20) return 14;
    return 20;
}
IndexMode index_mode(int il) { return il == 20 ? IndexMode::Level1 : il > 20 ? IndexMode::Level2 : IndexMode::Full; }

constexpr int kSub = kAttnBatchRows;
constexpr int kMqaT = kSub;  // single fused sparse-attention launch per sub-chunk (zero workspace)
constexpr int kStageSlots = kSub + kWindow;   // staged window ring: a sub-chunk plus the rows before it
constexpr size_t kIndexBudget = 160u << 20;   // bytes of indexer workspace

// Device bytes of the buffers that do not grow with the chunk, in the order init allocates them.
struct Sizes {
    size_t xq, kvraw, qr, q, attn, oa, ident, stage, mws, cws, iws, fixed, ad_z;
    size_t scratch() const { return q + attn + iws + oa + xq; }
};
Sizes sizes(CacheFormat f, int adapter_rank) {
    namespace mmq = basalt::prefill::mmq;
    const size_t S = kSub;
    Sizes z;
    z.xq = std::max({mmq::q8_bytes((int64_t) S, kAttnEmbd), mmq::q8_bytes((int64_t) S, kAttnQRank),
                     mmq::q8_bytes((int64_t) S * kAttnGroups, kAttnGroupIn),
                     mmq::q8_bytes((int64_t) S, kAttnGroups * kAttnOutRank), (size_t) 1 << 16});
    z.kvraw = S * kLatent * 4;
    z.qr = S * kAttnQRank * 4;
    z.q = z.attn = S * kAttnHeads * kAttnHeadDim * 4;
    z.oa = S * kAttnGroups * kAttnOutRank * 4;
    z.ident = S * 4;
    z.stage = (size_t) kStageSlots * win_row_bytes(f);
    z.mws = 256;
    z.cws = compress_batch_workspace_bytes(kSub);
    z.iws = kIndexBudget;
    z.fixed = (size_t) (kAttnGroups * S + 16) * 4;   // each of the two sub-chunk sizes' index arrays
    z.ad_z = adapter_rank > 0 ? kernels::adapter::scratch_floats(2, kSub, adapter_rank) * 4 : 0;
    return z;
}
// per token of the chunk: positions, window bounds, both visible-row limits, top-k ids and count, candidates and count
constexpr size_t kTokenBytes = 4 * (5 + kTopK + 1 + kMaxCandBlocks + 1);

class Impl final : public AttnBatch {
public:
    Impl(const DsModel& m, const AttnCaches& c, int cap, int max_pos)
        : m_(m), g_(m.geo()), c_(c), dev_(m.device()), cap_(cap), max_pos_(max_pos) {}
    ~Impl() override {
        core::OnDevice g(dev_);
        for (ChunkSlot& sl : slots_) release_slot(sl);
        for (void* p : allocs_) cudaFree(p);
        for (Fixed& f : fixed_)
            if (f.host) cudaFreeHost(f.host);
    }

    bool init(std::string& err) {
        cudaGetDevice(&dev_);
        namespace mmq = basalt::prefill::mmq;
        // Unlike the norm and compressor tensors, these five projections go
        // straight to MMQ (or the dense EXL3 prompt path). Check before
        // quantize selects its activation layout.
        for (int il = 0; il < g_.n_layers; ++il) {
            const auto fits = [&](const char* name, int rows) {
                const DevTensor* w = m_.tensor(il, name);
                if (!w || kernels::dense_exl3_k2(w->type) != 0 || mmq::fits(w->type, rows)) return true;  // missing weights are reported by dense_in/out
                err = "deepseek41: batched attention cannot use blk." + std::to_string(il) + "." + name +
                      " (ggml type " + std::to_string(w->type) + ", " + std::to_string(rows) + " MMQ rows)";
                return false;
            };
            if (!fits("attn_kv.weight", kLatent) || !fits("attn_q_a.weight", kAttnQRank) ||
                !fits("attn_q_b.weight", kAttnHeads * kAttnHeadDim) || !fits("attn_output_b.weight", kAttnEmbd)) return false;
            // attn_output_a: the legacy single weight (MMQ grouped product) or the eight dense EXL3 slices
            const DevTensor* oa = m_.tensor(il, "attn_output_a.weight");
            if (oa) {
                if (kernels::dense_exl3_k2(oa->type) != 0) {
                    err = "deepseek41: batched attention cannot use the single dense EXL3 blk." + std::to_string(il) +
                          ".attn_output_a.weight: the prompt path takes the eight dense EXL3 attn_output_a.slice.<g>.weight "
                          "tensors (a single block-diagonal blob cannot be multiplied as one [K, 8192] matrix)";
                    return false;
                }
                if (!fits("attn_output_a.weight", kAttnOutRank)) return false;
            } else {
                for (int g = 0; g < kAttnGroups; ++g) {
                    const DevTensor* s = m_.attn_out_a_slice(il, g);
                    if (!s || kernels::dense_exl3_k2(s->type) == 0) {
                        err = "deepseek41: batched attention cannot use blk." + std::to_string(il) + ".attn_output_a.slice." +
                              std::to_string(g) + ".weight (" +
                              (s ? "ggml type " + std::to_string(s->type) : std::string("missing")) +
                              "); the dense EXL3 pack needs the eight dense EXL3 slices";
                        return false;
                    }
                }
            }
        }
        // dense EXL3 prompt path (a hybrid pack): the Q8 scratch layout (weight scratch, activation plane, hoisted
        // wo_a slice planes); all zero for a pack without dense EXL3 prompt tensors
        const AttnDenseQ8 q8 = attn_dense_q8_layout(m_);
        q8_w_bytes_ = (size_t) q8.w_bytes;
        const size_t C = (size_t) cap_, S = kSub;
        const Sizes z = sizes(c_.format, g_.adapter_rank);
        // Only overwrite scratch. Position metadata and persistent selection tables
        // keep their own allocations across layers. No borrowed pointer enters allocs_.
        if (c_.loan) {
            auto* base = static_cast<uint8_t*>(c_.loan);
            q_ = reinterpret_cast<float*>(base);
            attn_ = reinterpret_cast<float*>(base + z.q);
            iws_ = base + z.q + z.attn;
            oa_ = reinterpret_cast<float*>(base + z.q + z.attn + z.iws);
            xq_ = base + z.q + z.attn + z.iws + z.oa;
        }
        bool ok = (xq_ || alloc(&xq_, z.xq)) && alloc(&kvraw_, z.kvraw) && alloc(&qr_, z.qr) && (q_ || alloc(&q_, z.q)) &&
                  (attn_ || alloc(&attn_, z.attn)) && (oa_ || alloc(&oa_, z.oa)) && alloc(&ident_, z.ident) && alloc(&stage_, z.stage) &&
                  alloc(&mws_, z.mws) && alloc(&cws_, z.cws) && (iws_ || alloc(&iws_, z.iws)) &&
                  alloc(&cand_, C * kMaxCandBlocks * 4) && alloc(&cand_n_, C * 4) &&
                  alloc_slot(slots_[0], C);
        if (ok && q8.w_bytes > 0) ok = alloc(&q8_w_, (size_t) q8.w_bytes) && alloc(&q8_act_, (size_t) q8.act_bytes);
        if (ok && q8.slice_bytes > 0) ok = alloc(&q8_slices_, (size_t) q8.slice_bytes);
        if (ok && q8.w_bytes + q8.act_bytes + q8.slice_bytes > 0)
            basalt::log::info("basalt deepseek41", "dense exl3 attn q8 scratch: w %llu act %llu slices %llu bytes",
                              (unsigned long long) q8.w_bytes, (unsigned long long) q8.act_bytes,
                              (unsigned long long) q8.slice_bytes);
        if (ok && z.ad_z > 0) ok = alloc(&ad_z_, z.ad_z);
        // layer-independent index arrays of the full and the tail sub-chunk, uploaded once from pinned memory
        for (Fixed& f : fixed_) {
            f.dev = nullptr;
            ok = ok && alloc(&f.dev, z.fixed) && cudaMallocHost((void**) &f.host, z.fixed) == cudaSuccess;
        }
        if (ok) {
            mmq::iota(ident_, (int64_t) S, nullptr);
            cudaDeviceSynchronize();
        }
        if (!ok) err = "out of device memory for the batched attention";
        return ok;
    }

    bool run(int il, int64_t pos0, int T, const float* x, float* out, void* stream, std::string& err) override {
        cudaStream_t st = (cudaStream_t) stream;
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        ChunkSlot& sl = slots_[slot_];
        if (il == 0 || sl.chunk_pos0 != pos0 || sl.chunk_n != T) upload_positions(sl, pos0, T, st);
        for (int s0 = 0; s0 < T; s0 += kSub) {
            const int S = std::min(kSub, T - s0);
            const float* xs = x + (size_t) s0 * kAttnEmbd;
            select_fixed(S, stream);
            if (!dense_in(il, s0, S, xs, stream, err)) return false;
            if (!sub(il, pos0, s0, S, xs, stream, err)) return false;
            if (!dense_out(il, S, out + (size_t) s0 * kAttnEmbd, stream, err)) return false;
        }
        return true;
    }

    bool compress_only(int il, int64_t pos0, int T, const float* x, void* stream, std::string& err) override {
        if (pos0 + T > max_pos_ || T > cap_) {
            err = "deepseek41: the chunk exceeds the compressed cache capacity";
            return false;
        }
        ChunkSlot& sl = slots_[slot_];
        if (sl.chunk_pos0 != pos0 || sl.chunk_n != T) upload_positions(sl, pos0, T, (cudaStream_t) stream);
        for (int s0 = 0; s0 < T; s0 += kSub)
            if (!compress_sub(il, x + (size_t) s0 * kAttnEmbd, sl.d_pos + s0, std::min(kSub, T - s0), stream, err)) return false;
        return true;
    }

    float* adapter_scratch() const override { return ad_z_; }

    void rebind(const AttnCaches& caches) override {
        detach();
        c_ = caches;
    }

    void detach() override {
        core::OnDevice g(dev_);
        for (ChunkSlot& sl : slots_) {
            if (sl.pos_live) {
                cudaEventSynchronize(sl.pos_copied);
                sl.pos_live = false;
            }
            sl.chunk_pos0 = -1;
            sl.chunk_n = 0;
        }
        slot_ = 0;
        c_ = {};
        chunk_pos0_ = -1;
        chunk_n_ = 0;
        slice_layer_ = -1;   // the slice planes' contents survive; the cache key is reset
    }

    bool enable_dual(std::string& err) override {
        if (slots_[1].d_pos_buf) return true;
        core::OnDevice g(dev_);
        if (!alloc_slot(slots_[1], (size_t) cap_)) {
            release_slot(slots_[1]);
            cudaGetLastError();
            err = "out of device memory for dual-chunk attention slot";
            return false;
        }
        return true;
    }

    void disable_dual() override {
        core::OnDevice g(dev_);
        release_slot(slots_[1]);
        slot_ = 0;
    }

    void set_slot(int slot) override { slot_ = (slot == 1 && slots_[1].d_pos_buf) ? 1 : 0; }

private:
    // the steps of the conversation's adapter, behind the products that read x
    void adapt(int il, std::initializer_list<std::pair<At, float*>> to, const float* x, int S, void* stream) {
        if (!c_.adapter || *c_.adapter < 0) return;
        const adapter::Bank& bank = *m_.adapters();
        std::vector<adapter::Step> steps;
        for (const auto& [at, y] : to) steps.push_back({place_of(il, at), y, bank.places().list[(size_t) place_of(il, at)].out});
        adapter::chunk(bank, m_.card_device(m_.card_of(il)), *c_.adapter, steps, x, adapter::Num::F32, adapter::Num::F32, S, ad_z_, stream);
    }

    struct ChunkSlot {
        int64_t chunk_pos0 = -1;
        int chunk_n = 0;
        int32_t *d_pos_buf = nullptr, *h_pos = nullptr;
        int32_t *d_pos = nullptr, *d_start = nullptr, *d_n = nullptr, *d_lim[2] = {nullptr, nullptr};
        int32_t *ids = nullptr, *idn = nullptr;
        cudaEvent_t pos_copied = nullptr;
        bool pos_live = false;
    };

    bool alloc_slot(ChunkSlot& sl, size_t C) {
        auto alloc_dev = [](int32_t*& p, size_t bytes) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
            cudaMemset(v, 0, bytes);
            p = (int32_t*) v;
            return true;
        };
        bool ok = alloc_dev(sl.d_pos_buf, 5 * C * 4) && alloc_dev(sl.ids, C * kTopK * 4) && alloc_dev(sl.idn, C * 4) &&
                  cudaHostAlloc((void**) &sl.h_pos, 5 * C * 4, cudaHostAllocPortable) == cudaSuccess &&
                  cudaEventCreateWithFlags(&sl.pos_copied, cudaEventDisableTiming) == cudaSuccess;
        if (ok) {
            sl.d_pos = sl.d_pos_buf;
            sl.d_start = sl.d_pos + C;
            sl.d_n = sl.d_start + C;
            sl.d_lim[0] = sl.d_n + C;
            sl.d_lim[1] = sl.d_lim[0] + C;
        }
        return ok;
    }

    void release_slot(ChunkSlot& sl) {
        if (sl.pos_copied) {
            if (sl.pos_live) cudaEventSynchronize(sl.pos_copied);
            cudaEventDestroy(sl.pos_copied);
            sl.pos_copied = nullptr;
        }
        sl.pos_live = false;
        if (sl.h_pos) { cudaFreeHost(sl.h_pos); sl.h_pos = nullptr; }
        if (sl.d_pos_buf) { cudaFree(sl.d_pos_buf); sl.d_pos_buf = nullptr; }
        if (sl.ids) { cudaFree(sl.ids); sl.ids = nullptr; }
        if (sl.idn) { cudaFree(sl.idn); sl.idn = nullptr; }
        sl.d_pos = sl.d_start = sl.d_n = sl.d_lim[0] = sl.d_lim[1] = nullptr;
        sl.chunk_pos0 = -1;
        sl.chunk_n = 0;
    }

    // positions, window bounds and visible compressed rows of the whole chunk
    void upload_positions(ChunkSlot& sl, int64_t pos0, int T, cudaStream_t st) {
        if (sl.pos_live) cudaEventSynchronize(sl.pos_copied);
        int32_t* pos = sl.h_pos;
        int32_t* start = pos + T;
        int32_t* n = start + T;
        int32_t* l1 = n + T;
        int32_t* l2 = l1 + T;
        for (int t = 0; t < T; ++t) {
            const int32_t p = (int32_t) (pos0 + t);
            pos[t] = p;
            start[t] = std::max<int32_t>(0, p - (kWindow - 1));
            n[t] = p - start[t] + 1;
            l1[t] = p + 1;
            l2[t] = (p + 1) / 2;
        }
        sl.d_pos = sl.d_pos_buf;
        sl.d_start = sl.d_pos + T;
        sl.d_n = sl.d_start + T;
        sl.d_lim[0] = sl.d_n + T;
        sl.d_lim[1] = sl.d_lim[0] + T;
        cudaMemcpyAsync(sl.d_pos_buf, sl.h_pos, (size_t) 5 * (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaEventRecord(sl.pos_copied, st);
        sl.pos_live = true;
        sl.chunk_pos0 = pos0;
        sl.chunk_n = T;
    }

    struct Fixed {
        int32_t *dev = nullptr, *host = nullptr;
        int S = -1;
    };

    // Points wo_ids_ / bounds_ at the arrays for S tokens, uploading them the first time S is seen.
    void select_fixed(int S, void* stream) {
        Fixed& f = fixed_[S == kSub ? 0 : 1];
        if (f.S != S) {
            f.S = S;
            int32_t* h = f.host;
            for (int g = 0; g < kAttnGroups; ++g)
                for (int t = 0; t < S; ++t) h[(size_t) g * S + t] = t * kAttnGroups + g;
            int32_t* bd = h + (size_t) kAttnGroups * S;
            bd[0] = 0;
            bd[1] = S;
            for (int g = 0; g <= kAttnGroups; ++g) bd[2 + g] = g * S;
            cudaMemcpyAsync(f.dev, h, (size_t) (kAttnGroups * S + 16) * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        }
        wo_ids_ = f.dev;
        bounds_ = f.dev + (size_t) kAttnGroups * S;
    }

    // y[S][rows] = x . W^T for one dense matrix (x already quantized for its type)
    void gemm(const DevTensor* w, int rows, int cols, const void* xq, int S, float* dst, void* stream) {
        namespace mmq = basalt::prefill::mmq;
        mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds_;
        p.ids = ident_;
        p.total_rows = S;
        p.max_rows = S;
        p.dst = dst;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }

    bool dense_in(int il, int s0, int S, const float* x, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        auto Tn = [&](const char* n) { return m_.tensor(il, n); };
        const DevTensor *wkv = Tn("attn_kv.weight"), *qa = Tn("attn_q_a.weight"), *qan = Tn("attn_q_a_norm.weight"),
                        *qb = Tn("attn_q_b.weight");
        if (!wkv || !qa || !qan || !qb) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const int k2kv = kernels::dense_exl3_k2(wkv->type), k2qa = kernels::dense_exl3_k2(qa->type),
                  k2qb = kernels::dense_exl3_k2(qb->type);
        if ((k2kv || k2qa || k2qb) && (!q8_w_ || !q8_act_)) {
            err = "deepseek41: the dense EXL3 attention scratch was not allocated";
            return false;
        }
        if (k2kv) {
            exl3_prompt_gemm(wkv->ptr, kAttnEmbd, kLatent, k2kv, x, kAttnEmbd, S, kvraw_, kLatent, q8_w_, q8_w_bytes_,
                             q8_act_, stream);
        } else {
            mmq::quantize(x, nullptr, xq_, wkv->type, kAttnEmbd, kAttnEmbd, S, stream);
            gemm(wkv, kLatent, kAttnEmbd, xq_, S, kvraw_, stream);
        }
        if (k2qa) {
            exl3_prompt_gemm(qa->ptr, kAttnEmbd, kAttnQRank, k2qa, x, kAttnEmbd, S, qr_, kAttnQRank, q8_w_, q8_w_bytes_,
                             q8_act_, stream);
        } else {
            if (k2kv || qa->type != wkv->type) mmq::quantize(x, nullptr, xq_, qa->type, kAttnEmbd, kAttnEmbd, S, stream);
            gemm(qa, kAttnQRank, kAttnEmbd, xq_, S, qr_, stream);
        }
        adapt(il, {{At::Kv, kvraw_}, {At::Qa, qr_}}, x, S, stream);
        rms_norm_rows(qr_, (const float*) qan->ptr, kAttnQRank, g_.rms_eps, S, stream);
        if (k2qb) {
            exl3_prompt_gemm(qb->ptr, kAttnQRank, kAttnHeads * kAttnHeadDim, k2qb, qr_, kAttnQRank, S, q_,
                             kAttnHeads * kAttnHeadDim, q8_w_, q8_w_bytes_, q8_act_, stream);
        } else {
            mmq::quantize(qr_, nullptr, xq_, qb->type, kAttnQRank, kAttnQRank, S, stream);
            gemm(qb, kAttnHeads * kAttnHeadDim, kAttnQRank, xq_, S, q_, stream);
        }
        adapt(il, {{At::Qb, q_}}, qr_, S, stream);
        rope_rows(q_, S * kAttnHeads, kAttnHeadDim, kAttnHeads, slots_[slot_].d_pos + s0, c_.rope[g_.compress_ratio[(size_t) il] ? 1 : 0],
                  false, stream);
        return true;
    }

    bool dense_out(int il, int S, float* out, void* stream, std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const DevTensor *oa = m_.tensor(il, "attn_output_a.weight"), *ob = m_.tensor(il, "attn_output_b.weight");
        if (!ob) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const int k2ob = kernels::dense_exl3_k2(ob->type);
        if ((k2ob != 0 || !oa) && (!q8_w_ || !q8_act_)) {
            err = "deepseek41: the dense EXL3 attention scratch was not allocated";
            return false;
        }
        // wo_a is block-diagonal: group g multiplies column g of every token's [8][4096] attention row
        if (oa) {
            if (kernels::dense_exl3_k2(oa->type) != 0) {
                err = "deepseek41: batched attention cannot use the single dense EXL3 blk." + std::to_string(il) +
                      ".attn_output_a.weight: the prompt path takes the eight dense EXL3 attn_output_a.slice.<g>.weight tensors";
                return false;
            }
            mmq::quantize(attn_, wo_ids_, xq_, oa->type, kAttnGroupIn, kAttnGroupIn, (int64_t) kAttnGroups * S, stream);
            mmq::Product p;
            p.w = oa->ptr;
            p.type = oa->type;
            p.w_rows = kAttnOutRank;
            p.w_cols = kAttnGroupIn;
            p.expert_bytes = mmq::matrix_bytes(oa->type, kAttnOutRank, kAttnGroupIn);
            p.n = kAttnGroups;
            p.xq = xq_;
            p.bounds = bounds_ + 2;
            p.ids = wo_ids_;
            p.total_rows = (int64_t) kAttnGroups * S;
            p.max_rows = S;
            p.dst = oa_;
            p.ld_dst = kAttnOutRank;
            ctx_.run(p, stream);
        } else {
            // dense EXL3 slices: slice g reads attention columns [g*4096, (g+1)*4096) and writes oa columns
            // [g*1024, (g+1)*1024). The eight slice weight planes are dequantized once per layer per chunk (hoisted
            // across the chunk's sub-chunks, refreshed when the layer changes), the sub-chunk's attention rows are
            // quantized once into one 8*4096-wide activation plane, and ONE segmented gemm produces all eight slice
            // products: bitwise the same as the eight separate dense_mul1_to_q8 + quantize + gemm calls.
            if (!q8_slices_ || !q8_act_) {
                err = "deepseek41: the dense EXL3 attention slice scratch was not allocated";
                return false;
            }
            const size_t sb = kernels::dense_q8_scratch_bytes(kAttnOutRank, kAttnGroupIn);
            if (slice_layer_ != il) {
                for (int g = 0; g < kAttnGroups; ++g) {
                    const DevTensor* sl = m_.attn_out_a_slice(il, g);
                    const int k2 = sl ? kernels::dense_exl3_k2(sl->type) : 0;
                    if (!k2) {
                        err = "deepseek41: layer " + std::to_string(il) + " lacks dense EXL3 attn_output_a.slice." +
                              std::to_string(g) + ".weight";
                        return false;
                    }
                    kernels::dense_mul1_to_q8(sl->ptr, (uint8_t*) q8_slices_ + (size_t) g * sb, sb, kAttnGroupIn,
                                              kAttnOutRank, k2, stream);
                }
                slice_layer_ = il;
            }
            const int ld_a = kAttnHeads * kAttnHeadDim;   // 32768 = kAttnGroups * kAttnGroupIn
            basalt::prefill::q8::quantize(attn_, S, (int64_t) kAttnGroups * kAttnGroupIn, ld_a, q8_act_, stream);
            basalt::prefill::q8::Segment seg[kAttnGroups];
            for (int g = 0; g < kAttnGroups; ++g) {
                const uint8_t* buf = (const uint8_t*) q8_slices_ + (size_t) g * sb;
                seg[g].w = (const int8_t*) buf;
                seg[g].rows = kAttnOutRank;
                seg[g].w_scales_t = (const uint16_t*) (buf + kernels::dense_q8_scales_offset(kAttnOutRank, kAttnGroupIn));
                seg[g].dst = oa_ + (size_t) g * kAttnOutRank;
                seg[g].ld_dst = kAttnGroups * kAttnOutRank;
                seg[g].act_col0 = (int64_t) g * kAttnGroupIn;
            }
            basalt::prefill::q8::gemm_segmented(seg, kAttnGroups, kAttnGroupIn, q8_act_, S,
                                                 basalt::prefill::q8::Epilogue::Store, stream);
        }
        if (k2ob) {
            exl3_prompt_gemm(ob->ptr, kAttnGroups * kAttnOutRank, kAttnEmbd, k2ob, oa_, kAttnGroups * kAttnOutRank, S, out,
                             kAttnEmbd, q8_w_, q8_w_bytes_, q8_act_, stream);
        } else {
            mmq::quantize(oa_, nullptr, xq_, ob->type, kAttnGroups * kAttnOutRank, kAttnGroups * kAttnOutRank, S, stream);
            gemm(ob, kAttnEmbd, kAttnGroups * kAttnOutRank, xq_, S, out, stream);
        }
        adapt(il, {{At::Out, out}}, oa_, S, stream);
        adapt(il, {{At::OutAfter, out}}, out, S, stream);
        return true;
    }

    // The compressed latents and index keys of S tokens of a kv-source layer.
    bool compress_sub(int il, const float* x, const int32_t* d_pos, int S, void* stream, std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *wc = Tn("attn_compressor_kv.weight"), *cn = Tn("attn_compressor_norm.weight");
        const DevTensor *wg = ratio == 2 ? Tn("attn_compressor_gate.weight") : nullptr;
        const DevTensor *ik = Tn("indexer.attn_k.weight"), *ikn = Tn("indexer.k_norm.weight");
        if (!wc || !cn || (ratio == 2 && !wg)) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks compressor tensors";
            return false;
        }
        CompressArgs ca;
        ca.ratio = ratio;
        ca.format = c_.format;
        ca.rms_eps = g_.rms_eps;
        ca.n_embd = kAttnEmbd;
        ca.w_kv = (const uint16_t*) wc->ptr;
        ca.w_gate = wg ? (const uint16_t*) wg->ptr : nullptr;
        ca.norm_w = (const float*) cn->ptr;
        ca.w_idx_k = ik ? (const uint16_t*) ik->ptr : nullptr;
        ca.idx_k_norm_w = ikn ? (const float*) ikn->ptr : nullptr;
        ca.rope_freq = c_.freq[1];
        ca.state_kv = (*c_.st_kv)[(size_t) il];
        ca.state_score = (*c_.st_sc)[(size_t) il];
        ca.comp_kv = (*c_.comp_kv)[(size_t) il];
        ca.comp_ik = (*c_.comp_ik)[(size_t) il];
        compress_batch(ca, x, d_pos, S, cws_, stream);
        return true;
    }

    // One sub-chunk of S tokens starting at token s0 of the chunk: window, compressor, indexer, sparse attention.
    bool sub(int il, int64_t pos0, int s0, int S, const float* x, void* stream, std::string& err) {
        const int ratio = g_.compress_ratio[(size_t) il];
        const int kind = ratio ? 1 : 0;
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *kvn = Tn("attn_kv_a_norm.weight"), *sk = Tn("attn_sinks.weight");
        if (!kvn || !sk) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks attention tensors";
            return false;
        }
        const ChunkSlot& sl = slots_[slot_];
        const int32_t *d_pos = sl.d_pos + s0, *d_start = sl.d_start + s0, *d_n = sl.d_n + s0;
        const int32_t* d_lim = ratio ? sl.d_lim[ratio == 2 ? 1 : 0] + s0 : nullptr;
        const int64_t p0 = pos0 + s0, pos_last = p0 + S - 1;
        uint8_t* ring = (*c_.ring)[(size_t) il];

        const int64_t lo = std::max<int64_t>(0, p0 - (kWindow - 1));
        window_stage_copy(ring, (uint8_t*) stage_, kStageSlots, lo, (int) (p0 - lo), c_.format, stream);
        kv_window_stage(kvraw_, (const float*) kvn->ptr, d_pos, S, g_.rms_eps, c_.freq[kind], (uint8_t*) stage_, kStageSlots, ring,
                        std::max(0, S - kWindowSlots), c_.format, stream);

        int sel = 0;
        if (ratio) {
            const int ks = kv_source(il);
            if (ks == il) {
                if (!compress_sub(il, x, d_pos, S, stream, err)) return false;
            }
            if (index_source(il) == il) {
                const DevTensor *iqb = Tn("indexer.attn_q_b.weight"), *ipj = Tn("indexer.proj.weight");
                if (!iqb || !ipj) {
                    err = "deepseek41: layer " + std::to_string(il) + " lacks indexer tensors";
                    return false;
                }
                // tokens per indexer call: the score buffers of a call (rows x tokens) stay inside the workspace
                const size_t rows = (size_t) ((p0 + S) / ratio) + 1;
                const int index_tokens = (int) std::max<size_t>(16, std::min<size_t>(kSub, (kIndexBudget - 4096) /
                    ((kIdxHeads * kIdxDim + kIdxHeads) * 4 + rows * 9)));
                for (int g0 = 0; g0 < S; g0 += index_tokens) {
                    const int n = std::min(index_tokens, S - g0);
                    IndexerArgs ia;
                    ia.mode = index_mode(il);
                    ia.ratio = ratio;
                    ia.format = c_.format;
                    ia.n_embd = kAttnEmbd;
                    ia.n_comp = std::max<int>(1, (int) ((p0 + g0 + n) / ratio));
                    ia.w_q = (const uint16_t*) iqb->ptr;
                    ia.w_proj = (const uint16_t*) ipj->ptr;
                    ia.rope_freq = c_.freq[1];
                    ia.comp_ik = (*c_.comp_ik)[(size_t) ks];
                    ia.cand_ids = cand_ + (size_t) (s0 + g0) * kMaxCandBlocks;
                    ia.cand_n = cand_n_ + s0 + g0;
                    ia.out_ids = sl.ids + (size_t) (s0 + g0) * kTopK;
                    ia.out_n = sl.idn + s0 + g0;
                    indexer_select_batch(ia, qr_ + (size_t) g0 * kAttnQRank, x + (size_t) g0 * kAttnEmbd, d_pos + g0, n, iws_,
                                         stream);
                }
            }
            sel = kTopK;
        }
        (void) pos_last;

        for (int l0 = 0; l0 < S; l0 += kMqaT) {
            MqaArgs a;
            a.n_tokens = std::min(kMqaT, S - l0);
            a.q = q_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            a.win = stage_;
            a.win_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp8 : LatentType::F16;
            a.win_cap = kStageSlots;
            a.win_start = d_start + l0;
            a.win_n = d_n + l0;
            if (ratio) {
                a.comp = (*c_.comp_kv)[(size_t) kv_source(il)];
                a.comp_type = c_.format == CacheFormat::Fp8 ? LatentType::Fp4 : LatentType::F16;
                a.sel = sl.ids + (size_t) (s0 + l0) * kTopK;
                a.n_sel = sel;
                a.comp_limit = d_lim + l0;
            }
            a.sinks = (const float*) sk->ptr;
            a.pos = d_pos + l0;
            a.rope = c_.rope[kind];
            a.out = attn_ + (size_t) l0 * kAttnHeads * kAttnHeadDim;
            sparse_mqa_tc(a, mws_, stream);
        }
        return true;
    }

    template <class P>
    bool alloc(P** p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        cudaMemset(v, 0, bytes);
        allocs_.push_back(v);
        *p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    AttnCaches c_;
    int dev_ = 0;
    int cap_, max_pos_;
    ChunkSlot slots_[2];
    int slot_ = 0;
    Fixed fixed_[2];
    void* stage_ = nullptr;
    std::vector<void*> allocs_;
    void *xq_ = nullptr, *cws_ = nullptr, *iws_ = nullptr;
    // dense EXL3 prompt path only (a hybrid pack): the Q8-plane weight scratch of one projection and the activation
    // planes of up to kSub rows; null for every other pack
    void *q8_w_ = nullptr, *q8_act_ = nullptr;
    size_t q8_w_bytes_ = 0;
    // the eight hoisted dense EXL3 attn_output_a slice Q8 planes (attn_dense_q8_layout's slice_bytes) and the layer
    // they hold: run() walks all sub-chunks of one layer before returning and layers run 0..n-1 in order, so the
    // planes are decoded on a layer's first sub-chunk and reused for the rest; detach() clears the key
    void* q8_slices_ = nullptr;
    int slice_layer_ = -1;
    float *kvraw_ = nullptr, *qr_ = nullptr, *q_ = nullptr, *attn_ = nullptr, *oa_ = nullptr, *mws_ = nullptr, *ad_z_ = nullptr;
    int32_t *cand_ = nullptr, *cand_n_ = nullptr, *ident_ = nullptr, *wo_ids_ = nullptr, *bounds_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
};

}  // namespace

uint64_t attn_batch_fixed_bytes(CacheFormat format, int adapter_rank) {
    const Sizes z = sizes(format, adapter_rank);
    return z.xq + z.kvraw + z.qr + z.q + z.attn + z.oa + z.ident + z.stage + z.mws + z.cws + z.iws + 2 * z.fixed + z.ad_z;
}

uint64_t attn_batch_scratch_bytes(CacheFormat format, int rank) { return sizes(format, rank).scratch(); }

uint64_t attn_batch_token_bytes() { return kTokenBytes; }

AttnDenseQ8 attn_dense_q8_layout(const DsModel& m) {
    const int S = kAttnBatchRows;
    int64_t max_cols = 0;
    uint64_t w = 0;
    bool slices = false;
    const auto need_q8 = [&](const DevTensor* t, int rows, int cols) {
        if (t && kernels::dense_exl3_k2(t->type) != 0) {
            w = std::max<uint64_t>(w, kernels::dense_q8_scratch_bytes(rows, cols));
            max_cols = std::max<int64_t>(max_cols, cols);
        }
    };
    for (int il = 0; il < m.geo().n_layers; ++il) {
        need_q8(m.tensor(il, "attn_kv.weight"), kLatent, kAttnEmbd);
        need_q8(m.tensor(il, "attn_q_a.weight"), kAttnQRank, kAttnEmbd);
        need_q8(m.tensor(il, "attn_q_b.weight"), kAttnHeads * kAttnHeadDim, kAttnQRank);
        need_q8(m.tensor(il, "attn_output_b.weight"), kAttnEmbd, kAttnGroups * kAttnOutRank);
        for (int g = 0; g < kAttnGroups; ++g) {
            const DevTensor* s = m.attn_out_a_slice(il, g);
            if (s && kernels::dense_exl3_k2(s->type) != 0) slices = true;
            need_q8(s, kAttnOutRank, kAttnGroupIn);
        }
    }
    uint64_t slice_bytes = 0;
    if (slices) {
        slice_bytes = 8ull * kernels::dense_q8_scratch_bytes(kAttnOutRank, kAttnGroupIn);
        max_cols = std::max<int64_t>(max_cols, (int64_t) kAttnGroups * kAttnGroupIn);
    }
    const uint64_t act = max_cols > 0 ? (uint64_t) basalt::prefill::q8::act_bytes(S, max_cols) : 0;
    return {w, act, slice_bytes};
}

uint64_t attn_batch_dense_q8_bytes(const DsModel& model) {
    const AttnDenseQ8 q8 = attn_dense_q8_layout(model);
    return q8.w_bytes + q8.act_bytes + q8.slice_bytes;
}

std::unique_ptr<AttnBatch> make_attn_batch(const DsModel& model, const AttnCaches& caches, int max_tokens, int max_positions,
                                           std::string& err) {
    auto p = std::make_unique<Impl>(model, caches, max_tokens, max_positions);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
