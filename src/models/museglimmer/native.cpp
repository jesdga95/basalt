// Native GGUF projections share the engine's Q8_1 activation and matrix-vector paths.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

void embedding_rows(const Mat& m, const int32_t* ids, int rows, float eps, float* out, cudaStream_t st, bool norm) {
    if (!m.native()) return embed_rows(m.w, m.scale, m.rows, ids, rows, (int) m.K, eps, out, st, norm);
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), ids, rows, m.K, out, st);
    if (norm) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

namespace {
const void* pack(const void* act, int64_t K, int rows, float* tmp, cudaStream_t st) {
    bk::to_f32(static_cast<const uint16_t*>(act), tmp, K * rows, st);
    void* q = tmp + K * rows;
    bk::quantize_q8_1_rows(tmp, rows, K, q, st);
    return q;
}

void product(const Mat& m, const void* q, float* y, int rows, cudaStream_t st) {
    if (bk::native_mmvq_supported(m.type))
        bk::native_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    else
        bk::iq_mmvq(m.type, m.w, q, y, (int) m.K, (int) m.rows, rows, st);
    if (m.gguf_scale != 1.0f) bk::scale_inplace(y, m.rows * rows, m.gguf_scale, st);
}
}  // namespace

void native_product(const Mat& m, const void* act, float* y, int rows, const bk::wgemm::Workspace& ws, cudaStream_t st) {
    product(m, pack(act, m.K, rows, ws.partial, st), y, rows, st);
}

void native_swiglu(const Mat& gate, const Mat& up, const void* act, void* bf16, float* y, int rows,
                   const bk::wgemm::Workspace& ws, cudaStream_t st) {
    float* g = ws.partial;
    float* u = g + gate.rows * rows;
    const void* q = pack(act, gate.K, rows, u + gate.rows * rows, st);
    product(gate, q, g, rows, st);
    product(up, q, u, rows, st);
    if (bf16) bk::swiglu_bf16(g, u, bf16, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(g, u, nullptr, nullptr, y, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
