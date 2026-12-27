// GGUF projections and embedding for a single Muse Glimmer slot.
#include "models/museglimmer/model.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

// Dense GGUF matrices keep their GGML block alignment inside one allocation.
static uint64_t aligned_matrix(uint64_t bytes) { return (bytes + 255) & ~uint64_t(255); }

static bool native_matrix(const std::string& name, int type) {
    if (name.starts_with("dflash.")) return type == 12;
    if (name == "token_embd") return type == 12 || native_iq(type);
    if (name == "output") return type == 12 || type == 14 || native_iq(type);
    if (name.ends_with(".attn_gate")) return native_iq(type);
    if (name.ends_with(".attn_v")) return (type >= 12 && type <= 14) || type == 23;
    if (name.ends_with(".ffn_down")) return type == 12 || native_iq(type);
    if (name.ends_with(".ffn_gate") || name.ends_with(".ffn_up")) return type == 12 || native_iq(type);
    return type == 12 || type == 13 || native_iq(type);  // attention Q, K and output
}

uint64_t native_bytes(const Pack& pack, bool draft) {
    uint64_t size = 0;
    for (const auto& [name, t] : pack.tensors)
        if ((draft || !name.starts_with("dflash.")) && (native_iq(t.type) || (t.type >= 12 && t.type <= 14)))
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

// Temporary profiling (BASALT_NATIVE_TIMING=1): time the whole native_product call per (type, rows, quantizes)
// with event pairs buffered in a ring and flushed every 256 calls, so timing does not break pipelining.
namespace {
struct NativeTiming {
    struct Pair { cudaEvent_t a, b; int type = 0, rows = 0; bool quant = false, pending = false; };
    std::vector<Pair> ring;
    size_t next = 0;
    std::map<std::tuple<int, int, bool>, std::pair<long, double>> acc;  // key -> (calls, ms)
    long flushed = 0;
    bool on;
    NativeTiming() : on(std::getenv("BASALT_NATIVE_TIMING") && std::string(std::getenv("BASALT_NATIVE_TIMING")) != "0") {}
    ~NativeTiming() {
        if (!on) return;
        flush();  // settle the partial ring before printing
        if (acc.empty()) return;
        for (auto& [k, v] : acc)
            basalt::log::info("basalt museglimmer", "native-timing final type=%d rows=%d quant=%d calls=%ld total=%.2fms avg=%.3fms",
                              std::get<0>(k), std::get<1>(k), (int) std::get<2>(k), v.first, v.second, v.second / v.first);
    }
    void begin(cudaStream_t st, int type, int rows, bool quant) {
        if (!on) return;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;  // capture-safe: no events inside a graph
        if (ring.empty()) { ring.resize(256); for (auto& p : ring) { cudaEventCreate(&p.a); cudaEventCreate(&p.b); } }
        Pair& p = ring[next]; p.type = type; p.rows = rows; p.quant = quant; p.pending = false;
        cudaEventRecord(p.a, st);
        next = (next + 1) % ring.size();
    }
    void end(cudaStream_t st) {
        if (!on) return;
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
        Pair& p = ring[(next + ring.size() - 1) % ring.size()];
        cudaEventRecord(p.b, st);
        p.pending = true;
        if (next == 0) flush();  // ring wrapped: all pairs complete
    }
    void flush() {
        for (auto& p : ring) {
            if (!p.pending) continue;
            float ms = 0;
            cudaEventSynchronize(p.b);
            cudaEventElapsedTime(&ms, p.a, p.b);
            auto& e = acc[{p.type, p.rows, p.quant}]; e.first++; e.second += ms;
            p.pending = false;
        }
        flushed += ring.size();
        if (flushed % 1024 == 0) {
            for (auto& [k, v] : acc)
                basalt::log::info("basalt museglimmer", "native-timing type=%d rows=%d quant=%d calls=%ld total=%.2fms avg=%.3fms",
                                  std::get<0>(k), std::get<1>(k), (int) std::get<2>(k), v.first, v.second, v.second / v.first);
        }
    }
};
}  // namespace

void native_product_impl(const Mat& m, const void* bf16, float* y, int64_t ld, int rows, cudaStream_t st) {
    auto& b = *m.native;
    const int K = (int) m.K, N = (int) m.rows;
    if (rows <= 0 || rows > kRows || K > 19968 || ld < N || (N != ld && N > 19968))
        throw std::invalid_argument("museglimmer: native window exceeds scratch");
    // Sibling projections on this stream consume the same rows of Q8_1.
    if (bf16) {
        bk::to_f32(static_cast<const uint16_t*>(bf16), b.x, (int64_t) rows * K, st);
        bk::quantize_q8_1_rows(b.x, rows, K, b.q8, st);
    }
    if (m.type == 12 && bk::q4k_mmvq_aligned(m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (m.type == 13 && bk::q5k_mmvq_aligned(m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (m.type == 14 && bk::q6k_mmvq_aligned(m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (!native_iq(m.type) && N == ld) return bk::native_mmvq(m.type, m.w, b.q8, y, K, N, rows, st);
    if (bk::iq3_mmvq_aligned(m.type, m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (m.type == 17 && bk::iq2xs_mmvq_aligned(m.w, b.q8, y, K, N, rows, ld, st)) return;
    if (m.type == 22 && bk::iq2s_mmvq_aligned(m.w, b.q8, y, K, N, rows, ld, st)) return;
    // One call for all rows: mmvq_multi_kernel tiles internally (NC <= 8) and reuses the row from L1,
    // instead of re-reading the weight matrix from HBM for every 8-row chunk.
    float* dst = N == ld ? y : b.tmp;
    if (native_iq(m.type)) bk::iq_mmvq(m.type, m.w, b.q8, dst, K, N, rows, st);
    else bk::native_mmvq(m.type, m.w, b.q8, dst, K, N, rows, st);
    if (dst != y && cudaMemcpy2DAsync(y, ld * sizeof(float), dst, N * sizeof(float), N * sizeof(float), rows,
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("museglimmer: cannot assemble native projection");
}

void native_product(const Mat& m, const void* bf16, float* y, int64_t ld, int rows, cudaStream_t st) {
    static NativeTiming timing;
    timing.begin(st, m.type, rows, bf16 != nullptr);
    native_product_impl(m, bf16, y, ld, rows, st);
    timing.end(st);
}

void native_glu(const Mat& gate, const Mat& up, const void* bf16, void* act, int rows, cudaStream_t st) {
    auto& b = *gate.native;
    native_product(gate, bf16, b.gate, gate.rows, rows, st);
    native_product(up, nullptr, b.up, up.rows, rows, st);
    bk::swiglu_bf16(b.gate, b.up, act, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
