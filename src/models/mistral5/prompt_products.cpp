#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

namespace {

// Tiled FP16 dequant + cuBLAS FP16->FP32 GEMM for non-MXFP8 prompt matrices: y[rows][ld_y] = x[rows][K] . w^T.
void gemm_iq_f16(void* blas, void* blas_ws, size_t blas_ws_bytes, int type, const void* w, int64_t n_out, int64_t K,
                 const float* x, int rows, float* y, int64_t ld_y, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws, blas_ws_bytes);
    uint16_t* x16 = nullptr;
    const size_t x_bytes = (size_t) rows * (size_t) K * sizeof(uint16_t);
    if (cudaMallocAsync(&x16, x_bytes, st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt iq: out of device memory for FP16 activations");
    bk::f32_to_f16_bulk(x, x16, (int64_t) rows * K, st);
    const int64_t tile = std::min<int64_t>(n_out, std::max<int64_t>(256, (32ll << 20) / (K * 2)));
    uint16_t* w16 = nullptr;
    if (cudaMallocAsync(&w16, (size_t) tile * (size_t) K * sizeof(uint16_t), st) != cudaSuccess) {
        cudaFreeAsync(x16, st);
        throw std::runtime_error("mistral5 prompt iq: out of device memory for FP16 weight tile");
    }
    const size_t rb = bk::iq_row_bytes(type, K);
    const float one = 1.0f, zero = 0.0f;
    for (int64_t r0 = 0; r0 < n_out; r0 += tile) {
        const int64_t nr = std::min(tile, n_out - r0);
        const uint8_t* wp = static_cast<const uint8_t*>(w) + (size_t) r0 * rb;
        bk::dequant_f16(type, wp, 0, nr, K, w16, st);
        const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) nr, rows, (int) K, &one, w16,
                                              CUDA_R_16F, (int) K, x16, CUDA_R_16F, (int) K, &zero, y + r0,
                                              CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (e != CUBLAS_STATUS_SUCCESS) {
            cudaFreeAsync(w16, st);
            cudaFreeAsync(x16, st);
            throw std::runtime_error("mistral5 prompt iq: cuBLAS status " + std::to_string((int) e));
        }
    }
    cudaFreeAsync(w16, st);
    cudaFreeAsync(x16, st);
}

void ensure_dev_bytes(void*& ptr, size_t& cap, size_t need, const char* what) {
    if (need <= cap) return;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    if (cudaMalloc(&ptr, need) != cudaSuccess) throw std::runtime_error(what);
    cap = need;
}

int32_t* ensure_identity(int32_t*& ptr, size_t& cap, size_t need, cudaStream_t st) {
    if (need <= cap) return ptr;
    if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
    if (cudaMalloc(&ptr, need * sizeof(int32_t)) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt mmq: out of device memory for identity table");
    std::vector<int32_t> id_h(need);
    std::iota(id_h.begin(), id_h.end(), 0);
    if (cudaMemcpyAsync(ptr, id_h.data(), need * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt mmq: cannot upload identity table");
    cap = need;
    return ptr;
}

// INT8 tensor-core MMQ GEMM for non-MXFP8 prompt matrices: y[rows][ld_y] = x[rows][K] . w^T.
// Returns false if MMQ cannot run this type/shape so the caller falls back to gemm_iq_f16.
bool gemm_iq_mmq(mmq::Context& ctx, int type, const void* w, int64_t n_out, int64_t K, const float* x, int rows,
                 const int32_t* bounds1, int32_t*& id_tab, size_t& id_cap, void*& xq_buf, size_t& xq_cap,
                 float* y, int64_t ld_y, cudaStream_t st) {
    if (rows <= 0 || !mmq::built() || !mmq::supported(type) || !mmq::fits(type, n_out) ||
        mmq::read_past_bytes(type, K) != 0)
        return false;
    ensure_dev_bytes(xq_buf, xq_cap, mmq::q8_bytes(rows, K),
                     "mistral5 prompt mmq: out of device memory for q8_1 activations");
    int32_t* ids = ensure_identity(id_tab, id_cap, (size_t) rows, st);
    mmq::quantize(x, nullptr, xq_buf, type, K, K, rows, st);
    mmq::Product p;
    p.w = w;
    p.type = type;
    p.w_rows = n_out;
    p.w_cols = K;
    p.expert_bytes = mmq::matrix_bytes(type, n_out, K);
    p.n = 1;
    p.xq = xq_buf;
    p.bounds = bounds1;
    p.ids = ids;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = ld_y;
    ctx.run(p, st);
    return true;
}

}  // namespace

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!m.parts.empty()) {
        if (!x) throw std::runtime_error("mistral5 prompt: mixed-type matrix requires FP32 input");
        for (const MatPart& pt : m.parts) {
            if (pt.type == kTypeBF16) {
                bf16(reinterpret_cast<const uint16_t*>(pt.w), pt.rows, m.K, x, rows, y + pt.row0, m.rows, st);
            } else if (pt.type == kTypeMxfp8) {
                void* p = planes ? planes : (y == w_->upd ? out_act_ : act_);
                mx::quantize_tokens(x, rows, m.K, m.K, p, st);
                const mx::DenseOut d{pt.w, pt.rows, y + pt.row0, m.rows};
                if (mx::dense_fits(m.K, &d, 1)) mx::dense(&d, 1, m.K, p, rows, false, st);
                else {
                    plan_rows(rows, st);
                    mx::Product pr = one(Mx8{pt.w, pt.rows, m.K, kTypeMxfp8, false, {}}, p, rows);
                    pr.dst = y + pt.row0;
                    pr.ld_dst = m.rows;
                    mx::run(pr, st);
                }
            } else {
                if (!mmq_) mmq_ = std::make_unique<mmq::Context>();
                plan_rows(rows, st);
                if (!gemm_iq_mmq(*mmq_, pt.type, pt.w, pt.rows, m.K, x, rows, bounds1_, mmq_ids_, mmq_ids_cap_,
                                 mmq_xq_, mmq_xq_cap_, y + pt.row0, m.rows, st))
                    gemm_iq_f16(blas_, blas_ws_, kBlasWorkspace, pt.type, pt.w, pt.rows, m.K, x, rows, y + pt.row0, m.rows, st);
            }
        }
        return;
    }
    if (m.type == kTypeBF16) {
        if (!x) throw std::runtime_error("mistral5 prompt: BF16 matrix requires FP32 input");
        bf16(reinterpret_cast<const uint16_t*>(m.w), m.rows, m.K, x, rows, y, m.rows, st);
        return;
    }
    if (m.type != kTypeMxfp8) {
        if (!x) throw std::runtime_error("mistral5 prompt: IQ/K-quant matrix requires FP32 input");
        if (!mmq_) mmq_ = std::make_unique<mmq::Context>();
        plan_rows(rows, st);
        if (!gemm_iq_mmq(*mmq_, m.type, m.w, m.rows, m.K, x, rows, bounds1_, mmq_ids_, mmq_ids_cap_,
                         mmq_xq_, mmq_xq_cap_, y, m.rows, st))
            gemm_iq_f16(blas_, blas_ws_, kBlasWorkspace, m.type, m.w, m.rows, m.K, x, rows, y, m.rows, st);
        return;
    }
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) l];
    const bool mxfp4 = el.gu_type == kTypeMxfp4 && el.d_type == kTypeMxfp4;
    if (mxfp4 && !lat_ready) quantize_latent(lat, rows, st);
    if (mxfp4 && staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    if (!mxfp4) {
        const int LT = g.n_latent, k = g.n_used, F = g.n_ff_exp;
        // When lay_work overlays w.upd inside w.ex_rows, w.lat (inside w.upd) overlaps out.
        // Non-MXFP4 experts run in row tiles and read FP32 lat per tile, so copy lat into the
        // dead route_act_ buffer (or a temporary) before earlier tiles overwrite w.lat.
        float* lat_tmp = nullptr;
        const size_t lat_bytes = (size_t) rows * (size_t) LT * sizeof(float);
        const uintptr_t lat0 = reinterpret_cast<uintptr_t>(lat), lat1 = lat0 + lat_bytes;
        const uintptr_t out0 = reinterpret_cast<uintptr_t>(out);
        const uintptr_t out1 = out0 + (size_t) rows * (size_t) k * (size_t) LT * sizeof(float);
        if (lat0 < out1 && out0 < lat1) {
            const size_t ra_cap = inp_alias_ ? (size_t) rows_ * (size_t) g.n_embd * sizeof(float)
                                             : (size_t) rows_ * (size_t) g.n_embd * sizeof(uint16_t);
            const uintptr_t ra0 = reinterpret_cast<uintptr_t>(route_act_), ra1 = ra0 + ra_cap;
            const bool ra_ok = route_act_ && ra_cap >= lat_bytes &&
                               !(ra0 < out1 && out0 < ra1) && !(ra0 < lat1 && lat0 < ra1);
            float* dst = ra_ok ? reinterpret_cast<float*>(route_act_) : nullptr;
            if (!dst) {
                if (cudaMallocAsync(&lat_tmp, lat_bytes, st) != cudaSuccess)
                    throw std::runtime_error("mistral5 prompt iq experts: out of device memory for latent copy");
                dst = lat_tmp;
            }
            if (cudaMemcpyAsync(dst, lat, lat_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                if (lat_tmp) cudaFreeAsync(lat_tmp, st);
                throw std::runtime_error("mistral5 prompt iq experts: failed to copy latent rows");
            }
            lat = dst;
        }
        struct LatGuard {
            float* p;
            cudaStream_t st;
            ~LatGuard() { if (p) cudaFreeAsync(p, st); }
        } lat_guard{lat_tmp, st};
        const bool use_mmq = mmq::built() && mmq::supported(el.gu_type) && mmq::fits(el.gu_type, F) &&
                             mmq::supported(el.d_type) && mmq::fits(el.d_type, LT) &&
                             mmq::read_past_bytes(el.gu_type, LT) == 0 && mmq::read_past_bytes(el.d_type, F) == 0;
        if (use_mmq) {
            // Native IQ/K-quant gateless experts on INT8 tensor cores via MMQ in bounded row tiles
            // with reusable device scratch, max_rows = n (no per-tile host sync), and fused relu2 + quantize.
            if (!mmq_) mmq_ = std::make_unique<mmq::Context>();
            constexpr size_t kHiddenBudget = 96ull << 20;
            const int tile = std::max(1, std::min(rows, (int) (kHiddenBudget / ((size_t) k * (size_t) F * sizeof(float)))));
            const int max_pairs = tile * k;
            ensure_dev_bytes(mmq_xq_, mmq_xq_cap_, mmq::q8_bytes(max_pairs, LT),
                             "mistral5 prompt mmq experts: out of device memory for xq_lat");
            ensure_dev_bytes(mmq_xq_h_, mmq_xq_h_cap_, mmq::q8_bytes(max_pairs, F),
                             "mistral5 prompt mmq experts: out of device memory for xq_h");
            void* h_raw = mmq_h_;
            ensure_dev_bytes(h_raw, mmq_h_cap_, (size_t) max_pairs * (size_t) F * sizeof(float),
                             "mistral5 prompt mmq experts: out of device memory for hidden buffer");
            mmq_h_ = static_cast<float*>(h_raw);
            int32_t* id_tab = ensure_identity(mmq_ids_, mmq_ids_cap_, (size_t) max_pairs, st);
            for (int r0 = 0; r0 < rows; r0 += tile) {
                const int n = std::min(tile, rows - r0);
                const int pairs = n * k;
                bk::moe_sort(ids + (size_t) r0 * k, n, k, NE, eb_.sort_scr, eb_.bounds, eb_.tok, eb_.dst, nullptr, st);
                mmq::quantize(lat + (size_t) r0 * LT, eb_.tok, mmq_xq_, el.gu_type, LT, LT, pairs, st);
                mmq::Product up;
                up.w_ptrs = up_ptrs_ + (size_t) l * NE;
                up.type = el.gu_type;
                up.w_rows = F;
                up.w_cols = LT;
                up.expert_bytes = mmq::matrix_bytes(el.gu_type, F, LT);
                up.n = NE;
                up.xq = mmq_xq_;
                up.bounds = eb_.bounds;
                up.ids = id_tab;
                up.total_rows = pairs;
                up.max_rows = n;
                up.dst = mmq_h_;
                up.ld_dst = F;
                mmq_->run(up, st);
                mmq::relu2_quantize(mmq_h_, mmq_xq_h_, el.d_type, pairs, F, g.clamp, st);
                mmq::Product dn;
                dn.w_ptrs = dn_ptrs_ + (size_t) l * NE;
                dn.type = el.d_type;
                dn.w_rows = LT;
                dn.w_cols = F;
                dn.expert_bytes = mmq::matrix_bytes(el.d_type, LT, F);
                dn.n = NE;
                dn.xq = mmq_xq_h_;
                dn.bounds = eb_.bounds;
                dn.ids = eb_.dst;
                dn.total_rows = pairs;
                dn.max_rows = n;
                dn.dst = out + (size_t) r0 * k * LT;
                dn.ld_dst = LT;
                mmq_->run(dn, st);
            }
        } else {
            // Fallback for types/shapes outside MMQ: native_expert_grouped in bounded row tiles.
            bk::NativeExpertLayout L = bk::native_expert_layout(el.gu_type, el.d_type, LT, F);
            bk::native_expert_gateless(L, g.clamp);
            const size_t per_pair = std::max<size_t>(1, bk::native_expert_scratch_bytes(L, 1));
            constexpr size_t kScratchBudget = 96ull << 20;
            const int tile = std::max(1, std::min({rows, 320, (int) (kScratchBudget / (per_pair * (size_t) k))}));
            const int max_pairs = tile * k;
            const size_t xq_b = (size_t) tile * (size_t) (LT / 32) * 36;
            const size_t ptr_b = (size_t) NE * sizeof(unsigned long long);
            const size_t st_b = (size_t) (NE + 2) * sizeof(int32_t);
            const size_t dst_b = (size_t) max_pairs * sizeof(int32_t);
            const size_t scr_b = bk::native_expert_scratch_bytes(L, max_pairs);
            void *xq = nullptr, *scr = nullptr;
            unsigned long long* grp_ptr = nullptr;
            int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr;
            if (cudaMallocAsync(&xq, xq_b, st) != cudaSuccess ||
                cudaMallocAsync(&grp_ptr, ptr_b, st) != cudaSuccess ||
                cudaMallocAsync(&grp_start, st_b, st) != cudaSuccess ||
                cudaMallocAsync(&n_groups, sizeof(int32_t), st) != cudaSuccess ||
                cudaMallocAsync(&ent_dst, dst_b, st) != cudaSuccess ||
                cudaMallocAsync(&ent_tok, dst_b, st) != cudaSuccess ||
                cudaMallocAsync(&scr, scr_b, st) != cudaSuccess) {
                for (void* p : {(void*) xq, (void*) grp_ptr, (void*) grp_start, (void*) n_groups, (void*) ent_dst,
                                (void*) ent_tok, (void*) scr})
                    if (p) cudaFreeAsync(p, st);
                throw std::runtime_error("mistral5 prompt iq experts: out of device memory");
            }
            const auto* tab = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
            for (int r0 = 0; r0 < rows; r0 += tile) {
                const int n = std::min(tile, rows - r0);
                const int pairs = n * k;
                const int cap_groups = std::min(pairs, NE);
                bk::native_quantize_q8_1(lat + (size_t) r0 * LT, xq, LT, n, st);
                bk::moe_plan(ids + (size_t) r0 * k, n, k, NE, tab, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, st);
                bk::native_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, pairs, xq, scr,
                                          out + (size_t) r0 * k * LT, st);
            }
            for (void* p : {(void*) xq, (void*) grp_ptr, (void*) grp_start, (void*) n_groups, (void*) ent_dst,
                            (void*) ent_tok, (void*) scr})
                cudaFreeAsync(p, st);
        }
    } else {
        const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
        expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                        reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                        (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    }
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
