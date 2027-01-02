// GGUF projections and embedding for a single Muse Glimmer slot.
#include "models/museglimmer/model.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

// Dense GGUF matrices keep their GGML block alignment inside one allocation.
static uint64_t aligned_matrix(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

static bool native_matrix(const std::string& name, int type) {
    if (name.starts_with("dflash.")) return type == 12;
    if (name == "token_embd") return type == 10 || type == 11 || type == 12 || type == 18 || type == 21;
    if (name == "output") return type == 12 || type == 13 || type == 14 || type == 21;
    if (name.ends_with(".attn_gate")) return native_iq(type);
    if (name.ends_with(".attn_v")) return type == 12 || type == 13 || type == 14 || type == 18 || type == 22 || type == 23;
    if (name.ends_with(".ffn_down")) return type == 10 || type == 12 || native_iq(type);
    if (name.ends_with(".ffn_gate") || name.ends_with(".ffn_up")) return type == 12 || native_iq(type);
    return type == 12 || type == 13 || native_iq(type);  // attention Q, K and output
}

uint64_t native_bytes(const Pack& pack, bool draft) {
    uint64_t size = 0;
    for (const auto& [name, t] : pack.tensors)
        if ((draft || !name.starts_with("dflash.")) && (native_iq(t.type) || (t.type >= 10 && t.type <= 14)))
            size += aligned_matrix(t.bytes);
    return size;
}

model::Result MuseGlimmerModel::allocate_native(const model::LoadRequest& req) {
    const auto& g = pack_.geo;
    if (req.sessions > 1 || req.gpus.cards.size() > 1 || req.vision)
        return {model::Status::Error, "native Muse Glimmer requires a single text slot and one card"};
    const size_t bytes = (size_t) kRows * g.n_ff * sizeof(float);
    auto* p = (float*) device_buf(5 * bytes);
    if (!p) return {model::Status::Error, "no space for the native projection scratch"};
    const size_t n = bytes / sizeof(float);
    native_ = {p, p + n, p + 2 * n, p + 3 * n, p + 4 * n};
    blocks_left_ = native_bytes(pack_, req.draft);
    blocks_ = (uint8_t*) device_buf(blocks_left_);
    if (!blocks_) return {model::Status::Error, "not enough VRAM for native weight blocks"};
    return {};
}

bool MuseGlimmerModel::native_layer(const std::string& b, LayerWeights& w, core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    return mat(b + "attn_q", qd, E, reads, file, w.q, err) &&
           mat(b + "attn_gate", qd, E, reads, file, w.qgate, err) &&
           mat(b + "attn_k", kd, E, reads, file, w.k, err) &&
           mat(b + "attn_v", kd, E, reads, file, w.v, err) &&
           mat(b + "attn_output", E, qd, reads, file, w.o, err) &&
           mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, err) &&
           mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) &&
           mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, err);
}

bool MuseGlimmerModel::native_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    const int type = t ? t->type : -1;
    if (!t || !native_matrix(name, type) || t->shape.size() != 2 || (int64_t) t->shape[0] != K ||
        (int64_t) t->shape[1] != rows || t->bytes != rows * kernels::iq_row_bytes(type, K)) {
        err = name + ": invalid native matrix";
        return false;
    }
    const uint64_t bytes = aligned_matrix(t->bytes);
    if (bytes > blocks_left_) {
        err = "matrix exceeds native weight allocation";
        return false;
    }
    auto* p = blocks_;
    blocks_ += bytes;
    blocks_left_ -= bytes;
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m = {p, nullptr, rows, K, type, &native_};
    weight_bytes_ += t->bytes;
    return true;
}

void native_embed(const Mat& m, const int32_t* tokens, int rows, float eps, float* out, cudaStream_t st) {
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), tokens, rows, m.K, out, st);
    if (eps > 0.f) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

void native_product(const Mat& m, const void* bf16, float* y, int64_t ld, int rows, cudaStream_t st) {
    auto& b = *m.native;
    const int K = (int) m.K, N = (int) m.rows;
    if (rows <= 0 || rows > kRows || K > 19968 || ld < N || (N != ld && N > 19968))
        throw std::invalid_argument("museglimmer: native window exceeds scratch");
    // Sibling projections on this stream consume the same rows of Q8_1.
    if (bf16) {
        bk::to_f32(static_cast<const uint16_t*>(bf16), b.x, (int64_t) rows * K, st);
        bk::quantize_q8_1_rows(b.x, rows, K, b.q8, st);
    }
    // The generalized aligned entry covers every 16-column MMA type (its own gate decides); K-quants keep the
    // native MMVQ adapter when the output is contiguous, IQ types fall back to 8-column iq_mmvq tiles.
    // Q2_K (10) has no native_mmvq kernel, so it goes through iq_mmvq like the IQ types.
    const bool via_iq = native_iq(m.type) || m.type == 10;
    if (bk::mmvq_mma_aligned(m.type, m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (!via_iq && N == ld) return bk::native_mmvq(m.type, m.w, b.q8, y, K, N, rows, st);
    float* dst = N == ld ? y : b.tmp;
    for (int i = 0; i < rows; i += 8) {
        const auto* q = static_cast<const uint8_t*>(b.q8) + i * (K / 32) * 36;
        const int n = std::min(rows - i, 8);
        if (via_iq) bk::iq_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
        else bk::native_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
    }
    if (dst != y && cudaMemcpy2DAsync(y, ld * sizeof(float), dst, N * sizeof(float), N * sizeof(float), rows,
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("museglimmer: cannot assemble native projection");
}

void native_glu(const Mat& gate, const Mat& up, const void* bf16, void* act, int rows, cudaStream_t st) {
    auto& b = *gate.native;
    native_product(gate, bf16, b.gate, gate.rows, rows, st);
    native_product(up, nullptr, b.up, up.rows, rows, st);
    bk::swiglu_bf16(b.gate, b.up, act, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
