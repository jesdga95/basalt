// src/models/glm5next/forward_proj.cpp - the forward pass's projections: fp32 and packed products, the mmq path, weights and the embedding.
#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"

#include "basalt/kernels/adapter.hpp"

#include "basalt/artifact/dequant.hpp"        // the host dequantizers for an embedding row the pack stores packed
#include "basalt/artifact/gguf_reader.hpp"  // ggml_type_name, for the dense types a pack carries
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"   // add_inplace, the drafter block's residual adds
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/mhc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/platform/file.hpp"  // pread_all, for one embedding row
#include "basalt/prefill/moe_mmq.hpp"  // the wide-window product against a packed weight

#include "models/glm5next/kernels/cell_expand.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/kernels/head_transpose.hpp"
#include "models/glm5next/kernels/idx_score.hpp"
#include "models/glm5next/kernels/idx_select.hpp"
#include "models/glm5next/kernels/kda.hpp"
#include "models/glm5next/kernels/kda_front.hpp"
#include "models/glm5next/kernels/kda_norm.hpp"
#include "models/glm5next/kernels/kpool.hpp"
#include "models/glm5next/kernels/mla_sparse.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"
#include "models/glm5next/prompt_moe.hpp"
#include "models/glm5next/session.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::glm5next {

namespace {

constexpr int kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kQ5_K = 13, kQ6_K = 14;  // ggml's type ids

}  // namespace

bool GlmForward::proj(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err,
                      bool q8_ready) {
    if (!w || !w->ptr) {
        err = "glm5next forward: the pack is missing a projection the geometry describes";
        return false;
    }
    // GGUF shapes are innermost first and the pack's bytes match, so dim 0 (the product's input) is the contiguous
    // one: the tensor is [K] followed by the N output rows. A 3-D weight (MLA's per-head projections) is the same
    // flat [N][K] with its outer axes split, so only the first axis and the total say anything here.
    uint64_t out_rows = 1;
    for (size_t a = 1; a < w->shape.size(); ++a) out_rows *= w->shape[a];
    if (w->shape.empty() || w->shape[0] != (uint64_t) K || out_rows != (uint64_t) N) {
        err = "glm5next forward: '" + w->name + "' is " + std::to_string(w->shape.empty() ? 0 : w->shape[0]) + "x" +
              std::to_string(out_rows) + " (" + std::to_string(w->shape.size()) + "-D), the geometry wants " +
              std::to_string(N) + " rows over " + std::to_string(K) + " inputs";
        return false;
    }
    return proj_at(w, x, y, T, N, K, err, q8_ready);
}

/// The product itself, past any shape check, from a tensor the pass assembled rather than read from the pack.
bool GlmForward::proj_at(const DevTensor* w, const float* x, float* y, int T, int N, int K, std::string& err,
                         bool q8_ready) {
    if (w->type == 0) return proj_rows((const float*) w->ptr, w->name.c_str(), x, y, T, N, K, err);
    // A packed weight: the mmvq kernels want this window's activations as one q8_1 row per token. The constructor
    // checked the type and that the pack's bytes are exactly what the kernel wants for [N][K], so the only thing left
    // to say here is that the block was never allocated - which only a caller that skipped grow() could arrange.
    if (!dq8_) {
        err = "glm5next forward: '" + w->name + "' is " + ggml_type_name(w->type) +
              " but no q8_1 block was allocated to quantize its activations into";
        return false;
    }
    // The mmvq kernels are the decode-shaped product: one to eight columns. A wider window goes to the prefill MMQ
    // path, which reads the same packed bytes at tensor-core speed; a build without that path says so by name rather
    // than multiplying the whole weight once per eight tokens.
    if (T > kMmvqCols) {
        if (!mmq_) {
            err = "glm5next forward: '" + w->name + "' is " + ggml_type_name(w->type) + " and the window carries " +
                  std::to_string(T) + " tokens; this build has no wide-window product for a packed weight, and the "
                  "narrow one runs one to " + std::to_string(kMmvqCols) + " at a time";
            return false;
        }
        return proj_mmq(*w, x, y, T, N, K, err);
    }
    if (!q8_ready) kernels::native_quantize_q8_1(x, dq8_, K, T, session_.stream());
    kernels::native_mmvq((int) w->type, w->ptr, dq8_, y, K, N, T, session_.stream());
    return true;
}

/// One quantization for the projections of one input: native_mmvq's q8_1 block, which `proj` reads when its caller
/// says the activation is already there.
bool GlmForward::quantize_act(const float* x, int T, int K, std::string& err) {
    (void) err;
    // A pack whose dense weights are all fp32 never allocated the block: its projections read the activation as floats,
    // so there is nothing to quantize and every caller's product takes the float path.
    if (dq8_) kernels::native_quantize_q8_1(x, dq8_, K, T, session_.stream());
    return true;
}

/// A per-head projection: `w` is [K][N][H], dim 0 contiguous, so head h's matrix is the h-th block of N rows of K
/// inputs, and every head multiplies its own slice of `x`'s [T][H][K] row. The shared products read a token's row as
/// `K` values after the last, so a window gets one head-major copy of `x` first; a lone token is already in that
/// shape, and a window that fits the mmvq columns or not, packed or not, is `proj_at`'s business, not this one's.
bool GlmForward::proj_heads(const DevTensor* w, const float* x, float* y, int T, int H, int N, int K,
                            std::string& err) {
    if (!w || !w->ptr) {
        err = "glm5next forward: the pack is missing a projection the geometry describes";
        return false;
    }
    // A per-head weight comes as its three dimensions, or flattened to two: the pack lists the drafter's pool tensors
    // that way, and GGUF's order makes the two the same bytes - element (k, n, h) sits at k + K*(n + N*h) either way.
    const bool shaped = w->shape.size() == 3 && w->shape[0] == (uint64_t) K && w->shape[1] == (uint64_t) N &&
                        w->shape[2] == (uint64_t) H;
    const bool flat = w->shape.size() == 2 && w->shape[0] == (uint64_t) K && w->shape[1] == (uint64_t) N * (uint64_t) H;
    if (!shaped && !flat) {
        std::string got;
        for (uint64_t d : w->shape) got += (got.empty() ? "" : "x") + std::to_string(d);
        err = "glm5next forward: '" + w->name + "' is " + (got.empty() ? std::string("scalar") : got) +
              ", the geometry wants " + std::to_string(K) + "x" + std::to_string(N) + "x" + std::to_string(H) +
              " for its per-head product";
        return false;
    }
    if (K % 4 || N % 4) {
        err = "glm5next forward: '" + w->name + "' has a " + std::to_string(K) + "-by-" + std::to_string(N) +
              " per-head matrix, whose widths the per-head product does not take";
        return false;
    }
    if (T > 1 && N > head_wide_) {
        err = "glm5next forward: a per-head product of '" + w->name + "' wants " + std::to_string(N) +
              " outputs a head, wider than the " + std::to_string(head_wide_) + " the scratch stages for one";
        return false;
    }
    const size_t head_bytes = w->bytes / (size_t) H;
    if (!head_bytes || head_bytes * (size_t) H != w->bytes) {
        err = "glm5next forward: '" + w->name + "' is " + std::to_string(w->bytes) +
              " bytes, which does not divide into per-head matrices";
        return false;
    }
    DevTensor head;
    head.name = w->name;
    head.type = w->type;
    head.bytes = head_bytes;
    head.shape = {(uint64_t) K, (uint64_t) N};
    const uint8_t* wsrc = (const uint8_t*) w->ptr;
    // A Q8_0 per-head weight goes out as one launch: head h's rows of this tensor times its own activation row, which
    // is the per-head loop below's arithmetic block for block (native_q8_0_mmvq_heads).
    if (T == 1 && w->type == kQ8_0 && H <= 65535 &&
        head_bytes == kernels::native_mmvq_weight_bytes(kQ8_0, K, N)) {
        const size_t need = kernels::native_q8_1_bytes(K, H);
        if (need > hq8_bytes_) {
            cudaFree(hq8_);
            hq8_ = nullptr;
            hq8_bytes_ = 0;
            if (!ck(cudaMalloc(&hq8_, need), "per-head activations", err)) return false;
            hq8_bytes_ = need;
        }
        kernels::native_quantize_q8_1(x, hq8_, K, H, session_.stream());
        kernels::native_q8_0_mmvq_heads(w->ptr, hq8_, y, K, N, H, session_.stream());
        return true;
    }
    if (T == 1) {
        for (int h = 0; h < H; ++h) {
            head.ptr = (void*) (wsrc + (size_t) h * head_bytes);
            if (!proj_at(&head, x + (size_t) h * K, y + (size_t) h * N, 1, N, K, err)) return false;
        }
        return true;
    }
    head_major(x, s_->head_t, T, H, K, session_.stream());
    if (!ck(cudaGetLastError(), "head-major activations", err)) return false;
    // A product writes its rows one after another, so one head's [T][N] block needs a home of its own; `y`'s rows are
    // token-major, with the heads inside them, so each block goes back into its head's slice of every token's row.
    for (int h = 0; h < H; ++h) {
        head.ptr = (void*) (wsrc + (size_t) h * head_bytes);
        if (!proj_at(&head, s_->head_t + (size_t) h * T * K, s_->head_out, T, N, K, err)) return false;
        head_store(s_->head_out, y, T, H, h, N, session_.stream());
    }
    return true;
}

bool GlmForward::proj_rows(const float* w, const char* what, const float* x, float* y, int T, int N, int K,
                           std::string& err) {
    if (K % 16) {
        err = "glm5next forward: '" + std::string(what) + "' has an input width of " + std::to_string(K) +
              ", which the fp32 product does not take";
        return false;
    }
    kernels::f32_rows_dot(x, w, y, T, N, K, session_.stream());
    return true;
}

bool GlmForward::grow_mmq(int rows, std::string& err) {
    if (rows <= mmq_cap_) return true;
    void* xq = nullptr;
    int32_t* ids = nullptr;
    if (!ck(cudaMalloc(&xq, prefill::mmq::q8_bytes(rows, kqmax_)), "wide-window activations", err) ||
        !ck(cudaMalloc(reinterpret_cast<void**>(&ids), (size_t) rows * sizeof(int32_t)), "wide-window row map", err)) {
        if (xq) cudaFree(xq);
        if (ids) cudaFree(ids);
        return false;
    }
    if (!mmq_bounds_ &&
        !ck(cudaMalloc(reinterpret_cast<void**>(&mmq_bounds_), 2 * sizeof(int32_t)), "wide-window bounds", err)) {
        cudaFree(xq);
        cudaFree(ids);
        return false;
    }
    if (mmq_xq_) cudaFree(mmq_xq_);
    if (mmq_ids_) cudaFree(mmq_ids_);
    mmq_xq_ = xq;
    mmq_ids_ = ids;
    mmq_cap_ = rows;
    mmq_ids_n_ = 0;
    return true;
}

const void* GlmForward::mmq_weight(const DevTensor& w, int K, std::string& err) {
    const size_t past = prefill::mmq::read_past_bytes(w.type, K);
    if (!past) return w.ptr;  // whole tiles: rows of 256 values or a multiple, nothing read past the last one
    // MMQ's tiles step along a weight's rows 256 values at a time, so the last row of a matrix whose rows are shorter
    // is read on to the next multiple. The activations out there are zeros, so a zeroed tail multiplies nothing - but
    // the pack's allocation is exactly the tensor, so such a weight gets a padded copy of its own bytes.
    for (size_t i = 0; i < mmq_src_.size(); ++i)
        if (mmq_src_[i] == w.ptr) return mmq_pad_[i];
    void* pad = nullptr;
    if (!ck(cudaMalloc(&pad, w.bytes + past), w.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(pad, w.ptr, w.bytes, cudaMemcpyDeviceToDevice), w.name.c_str(), err) ||
        !ck(cudaMemset((uint8_t*) pad + w.bytes, 0, past), w.name.c_str(), err)) {
        cudaFree(pad);
        return nullptr;
    }
    mmq_src_.push_back(w.ptr);
    mmq_pad_.push_back(pad);
    memo_bytes_ += w.bytes + past;
    return pad;
}

bool GlmForward::proj_mmq(const DevTensor& w, const float* x, float* y, int T, int N, int K, std::string& err) {
    namespace mmq = prefill::mmq;
    if (!mmq::supported(w.type) || !mmq::fits(w.type, N)) {
        err = "glm5next forward: '" + w.name + "' is " + ggml_type_name(w.type) + " and the window carries " +
              std::to_string(T) + " tokens; MMQ has no product for that type at " + std::to_string(N) + " rows";
        return false;
    }
    if (!mmq_xq_ || T > mmq_cap_) {
        err = "glm5next forward: '" + w.name + "' wants the wide-window product and its buffers were never sized";
        return false;
    }
    const void* wdev = mmq_weight(w, K, err);
    if (!wdev) return false;
    const int64_t tile = ((int64_t) w.type << 32) | (uint32_t) N;  // a type's tiles are readied once per row count
    if (std::find(mmq_tiles_.begin(), mmq_tiles_.end(), tile) == mmq_tiles_.end()) {
        mmq::load(w.type, N);
        mmq_tiles_.push_back(tile);
    }
    if (mmq_ids_n_ != T) {
        mmq::iota(mmq_ids_, T, session_.stream());
        mmq_ids_n_ = T;
    }
    mmq::quantize(x, nullptr, mmq_xq_, w.type, K, K, T, session_.stream());
    host_bounds_ = {0, T};  // one matrix, so one expert's rows are all of them
    if (!ck(cudaMemcpyAsync(mmq_bounds_, host_bounds_.data(), host_bounds_.size() * sizeof(int32_t),
                            cudaMemcpyHostToDevice, session_.stream()), "wide-window bounds", err))
        return false;
    mmq::Product p;
    p.w = wdev;
    p.type = w.type;
    p.w_rows = N;
    p.w_cols = K;
    p.expert_bytes = mmq::matrix_bytes(w.type, N, K);
    p.n = 1;
    p.xq = mmq_xq_;
    p.bounds = mmq_bounds_;
    p.ids = mmq_ids_;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = N;
    mmq_->run(p, session_.stream());
    return true;
}

const float* GlmForward::weight(int layer, const char* name, std::string& err) {
    const DevTensor* t = layer < 0 ? model_.tensor(name) : model_.tensor(layer, name);
    if (!t || !t->ptr) {
        err = "glm5next forward: layer " + std::to_string(layer) + " is missing '" + name +
              "' that the geometry describes";
        if (layer < 0) err = "glm5next forward: the pack is missing '" + std::string(name) + "'";
        return nullptr;
    }
    if (t->type == 0) return (const float*) t->ptr;
    // Not fp32. These are the weights the code multiplies as rows rather than through the packed product - the mHC
    // mixes, MLA's per-head key, the router's gate, the norms and biases - and a pack is free to store any of them
    // packed, as the release pack does. The bytes come up fp32 once, on the first window that needs them, and stay.
    for (size_t i = 0; i < fp32_src_.size(); ++i)
        if (fp32_src_[i] == t->ptr) return fp32_val_[i];
    uint64_t values = 1;
    for (uint64_t d : t->shape) values *= d;
    if (values >= kFp32SlotValues) {  // too big to keep: the next one of these uploads over this one
        if (big_src_ == t->ptr) return big_val_;
        float* up = dequantized(*t, err, big_values_ >= values ? big_val_ : nullptr, big_values_);
        if (!up) return nullptr;
        if (up != big_val_) {
            cudaFree(big_val_);
            big_val_ = up;
            big_values_ = values;
        }
        big_src_ = t->ptr;
        return up;
    }
    float* up = dequantized(*t, err);
    if (!up) return nullptr;
    fp32_src_.push_back(t->ptr);
    fp32_val_.push_back(up);
    memo_bytes_ += values * sizeof(float);
    return up;
}

/// A pack tensor's bytes, run through the same host dequantizers the embedding row uses - over the whole tensor this
/// time, in the order the tensor holds its values, which is the order fp32 rows want.
float* GlmForward::dequantized(const DevTensor& t, std::string& err, float* reuse, uint64_t reuse_values) {
    uint64_t blck = 0, bytes_per_block = 0;
    switch (t.type) {
        case kQ8_0: blck = 32; bytes_per_block = 34; break;
        case kQ4_K: blck = 256; bytes_per_block = 144; break;
        case kQ5_K: blck = 256; bytes_per_block = 176; break;
        case kQ6_K: blck = 256; bytes_per_block = 210; break;
        default: break;
    }
    uint64_t values = 1;
    for (uint64_t d : t.shape) values *= d;
    if (!blck || values % blck || t.bytes != values / blck * bytes_per_block) {
        err = "glm5next forward: '" + t.name + "' is " + ggml_type_name(t.type) +
              ", which this pass cannot bring up as fp32 rows";
        return nullptr;
    }
    std::vector<uint8_t> raw(t.bytes);
    if (!ck(cudaMemcpy(raw.data(), t.ptr, raw.size(), cudaMemcpyDeviceToHost), t.name.c_str(), err)) return nullptr;
    std::vector<float> vals(values);
    for (uint64_t b = 0, nb = values / blck; b < nb; ++b) {
        const uint8_t* p = raw.data() + b * bytes_per_block;
        float* o = vals.data() + b * blck;
        switch (t.type) {
            case kQ8_0: dequantize_q8_0(p, o); break;
            case kQ4_K: dequantize_q4_K(p, o); break;
            case kQ5_K: dequantize_q5_K(p, o); break;
            default: dequantize_q6_K(p, o); break;
        }
    }
    if (reuse && reuse_values >= values) {
        if (!ck(cudaMemcpy(reuse, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice), t.name.c_str(),
                  err))
            return nullptr;
        return reuse;
    }
    float* out = nullptr;
    if (!ck(cudaMalloc(reinterpret_cast<void**>(&out), values * sizeof(float)), t.name.c_str(), err)) return nullptr;
    if (!ck(cudaMemcpy(out, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice), t.name.c_str(), err)) {
        cudaFree(out);
        return nullptr;
    }
    return out;
}

/// The embedding: token_embd rows read straight from the pack, which is where that tensor deliberately stays. GGUF
/// order puts dim 0 - the embedding width - first, so a token's row is one contiguous run of the type's blocks, and
/// one read of that row is all it costs. The release pack does not store it in fp32, so the row comes out quantized
/// and is dequantized here, into the [T][E] block the streams want: the same trade deepseek41's embedding makes.
bool GlmForward::embed(const int32_t* tokens, int T, float* out, std::string& err, bool adapt_embed) {
    const int E = geo_.n_embd;
    const TensorRef* te = model_.pack().find("token_embd.weight");
    if (!te || (int) te->shape[0] != E) {
        err = "glm5next forward: token_embd.weight is not the geometry's width";
        return false;
    }
    // One row's bytes, and the block the type quantizes over: the width has to fill whole blocks of it.
    int blck = 0;
    uint64_t row = 0;
    switch (te->type) {
        case kF32:  blck = 1;   row = 4ull * E; break;
        case kQ8_0: blck = 32;  row = (uint64_t) E / 32 * 34; break;
        case kQ4_K: blck = 256; row = (uint64_t) E / 256 * 144; break;
        case kQ5_K: blck = 256; row = (uint64_t) E / 256 * 176; break;
        case kQ6_K: blck = 256; row = (uint64_t) E / 256 * 210; break;
        default: break;
    }
    if (!row || E % blck) {
        err = "glm5next forward: token_embd.weight is " + std::string(ggml_type_name(te->type)) +
              ", which this pass cannot turn into a row of " + std::to_string(E) +
              " floats; it reads fp32, q8_0, q4_k, q5_k and q6_k on the host";
        return false;
    }
    if (te->bytes < row * te->shape[1]) {
        err = "glm5next forward: token_embd.weight holds " + std::to_string(te->bytes / row) +
              " rows of " + std::to_string(row) + " bytes, fewer than the " + std::to_string(te->shape[1]) +
              " its shape claims";
        return false;
    }
    std::vector<float> host((size_t) T * E);
    std::vector<uint8_t> buf(te->type == kF32 ? 0 : row);
    for (int t = 0; t < T; ++t) {
        const int32_t v = tokens[t];
        if (v < 0 || v >= (int32_t) geo_.n_vocab) {
            err = "glm5next forward: token id " + std::to_string(v) + " is outside the pack's vocab";
            return false;
        }
        float* dst = host.data() + (size_t) t * E;
        void* raw = te->type == kF32 ? (void*) dst : (void*) buf.data();
        if (!platform::pread_all(model_.read_fd(), raw, row, te->offset + (uint64_t) v * row)) {
            err = "glm5next forward: cannot read the embedding of token " + std::to_string(v);
            return false;
        }
        const uint8_t* p = buf.data();
        if (te->type == kQ8_0)
            for (int b = 0; b < E / 32; ++b) dequantize_q8_0(p + b * 34, dst + b * 32);
        else if (te->type == kQ4_K)
            for (int b = 0; b < E / 256; ++b) dequantize_q4_K(p + b * 144, dst + b * 256);
        else if (te->type == kQ5_K)
            for (int b = 0; b < E / 256; ++b) dequantize_q5_K(p + b * 176, dst + b * 256);
        else if (te->type == kQ6_K)
            for (int b = 0; b < E / 256; ++b) dequantize_q6_K(p + b * 210, dst + b * 256);
    }
    if (!ck(cudaMemcpyAsync(out, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice,
                            session_.stream()), "embedding", err))
        return false;
    if (adapt_embed && model_.adapters() != nullptr && session_.active_adapter() >= 0) {
        const int ep = embed_place(geo_);
        const adapter::Bank& bank = *model_.adapters();
        const int ad = session_.active_adapter();
        if (bank.host(ep, ad) != nullptr) {
            if (!ck(cudaMemcpyAsync(s_->tok_ids, tokens, (size_t) T * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, session_.stream()), "adapter token ids", err))
                return false;
            const kernels::adapter::Dest dst{
                bank.slots(ep, model_.device()) + (size_t) ad * (size_t) bank.stride(), out, E, E};
            kernels::adapter::embed_chunk(s_->tok_ids, geo_.n_vocab, dst, T, session_.stream());
        }
    }
    return true;
}

bool GlmForward::layernorm_rows(const float* x, const float* w, const float* b, float* y, int T, int n, float eps,
                                std::string& err) {
    // One launch, the host loop's arithmetic term for term: one thread a row, double mean and variance in index order,
    // one rounding to fp32 (row_norm_parity compares the bits at this width). It used to be three stream drains a layer
    // and a host loop between them.
    kernels::layernorm_affine_rows(x, w, b, T, n, eps, y, session_.stream());
    return ck(cudaGetLastError(), "indexer key norm", err);
}

}  // namespace basalt::models::glm5next
