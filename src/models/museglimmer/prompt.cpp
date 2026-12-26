// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/models/museglimmer/prompt_i8.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split_blas.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <cublas_v2.h>

namespace basalt::models::museglimmer {

namespace wg = basalt::kernels::wgemm;
namespace bk = basalt::kernels;
namespace fp4d = basalt::prefill::fp4_dense;
namespace mx = basalt::prefill::mxfp8;
namespace i8 = basalt::prefill::i8;

// One allocation carved into the chunk's buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

bool PromptPath::normed_input(int l) const { return mxa_ != nullptr || w8_ != nullptr || m_->layer(l).stq_qgkv.blob != nullptr; }

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    const size_t C = (size_t) prompt_chunk(g), E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    io_ = c.take<int32_t>(2 * kChunk);
    const size_t plane = std::max(C * E, ((size_t) stage_cells * kd + 1) / 2);
    stage_bytes_ = plane * sizeof(float);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(plane), mlp_ = c.take<float>(plane);
    // Lay out qp_, qg_, att_ contiguously with qp_ first: during attn_qgkv (writes qg_) and attn_output (reads att_)
    // qp_ is dead and holds STQ's single-matrix hi_in[0]; during the MLP all three (qp_ + qg_ + att_) are dead and hold
    // both hi_in[0..1] and hi_down, saving ~130 MiB per card without touching attention/MLP lifetimes.
    const size_t qp_at = (c.at + 255) & ~(size_t) 255;
    qp_ = c.take<float>(C * qd);
    const size_t qp_bytes = c.at - qp_at;
    qg_ = c.take<float>(C * (2 * qd + 2 * kd));
    att_ = c.take<float>(C * qd);
    const size_t attn_pool_bytes = c.at - qp_at;
    w8_ = nullptr, ws_ = nullptr, x8_ = h8_ = nullptr, g16_ = u16_ = nullptr;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        h16_ = c.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else if (g.native) {
        gate_ = c.take<float>(C * F), up_ = c.take<float>(C * F), hidden_ = c.take<float>(C * F);
        q8_ = c.take<uint8_t>(prefill::mmq::q8_bytes(C, std::max({F, E, qd})));
        ids_ = c.take<int32_t>((g.hierarchical ? 2 : 1) * C + 1), bounds_ = c.take<int32_t>(2);
    } else if (!has_stq && prompt_i8()) {
        w8_ = c.take<int8_t>(std::max(std::max(F, 2 * qd + 2 * kd) * E, E * std::max(F, qd)));
        ws_ = c.take<float>(std::max({F, E, 2 * qd + 2 * kd}));
        x8_ = c.take<uint8_t>(i8::plane_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        h8_ = c.take<uint8_t>(i8::plane_bytes((int64_t) C, (int64_t) F));
        // the SwiGLU's halves: over the attention's rows, and over the product's input and output rows (tmp_, mlp_), the one
        // rounded to x8_ before the first half is written, the other written after the second is read
        const size_t half = C * F * sizeof(uint16_t);
        g16_ = half <= attn_pool_bytes ? reinterpret_cast<uint16_t*>(qp_) : c.take<uint16_t>(C * F);
        u16_ = half <= 2 * stage_bytes_ ? reinterpret_cast<uint16_t*>(tmp_) : c.take<uint16_t>(C * F);
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            stq_.u_gu = c.take<float>(2u * C * (size_t) StqPromptScratch::kStripRows);
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        wb_ = c.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
        blas_ws_ = c.take<uint8_t>(kBlasWorkspace);
        zero_ = c.take<float>(2);
        dacc_ = c.take<float>(C * E), dact_ = c.take<uint16_t>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8);
    return c.at;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (base_ && !m_->shared_region()) cudaFree(base_);
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) kChunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, hi) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (m.geo().native) {
        mmq_ = std::make_unique<prefill::mmq::Context>();
        if (!mmq_->reserve_fixup()) {
            err = "cannot reserve GGUF prompt MMQ workspace";
            return false;
        }
    }
    if (use_draft) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            err = "cannot open cuBLAS for the prompt path";
            return false;
        }
        blas_ = h;
        int dev = 0;
        cudaGetDevice(&dev);
        if (m.cut().split() && dev != m.device()) {   // [split] a later card: its products take the main card's algorithms
            main_bits_ = std::make_unique<MainCardBlas>();
            if (!main_bits_->init(m.device(), err)) return false;
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
        cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_ || m_->shared_region()) return;
    cudaDeviceSynchronize();   // every chunk's stream has finished with them
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().has_stq, mx8 = m_->pack().mx8;
    Carve c;
    const int64_t cells = !m_->cut().split() && m_->kv_type() != KvType::F16 ? m_->context() : 0;
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8);
    base_ = m_->shared_region();
    if (!base_ && cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path's buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8);
    if (!set_constants()) {
        park();   // the next call starts over
        err = "cannot set the drafter products' constants";
        return false;
    }
    return true;
}

bool PromptPath::set_constants() {
    if (!zero_) return true;
    const float constants[] = {0.f, 1.f};   // the products' beta, and the alpha of a matrix without a tensor scale
    if (cudaMemcpy(zero_, constants, sizeof(constants), cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaStreamSynchronize(nullptr) == cudaSuccess)   // there before any chunk's stream reads them
        return true;
    cudaGetLastError();
    return false;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) io_h_[kChunk + i] = (int32_t) (pos0 + i);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    return io_ + kChunk;
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);   // `rows` may be pageable and go away after the call
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens[i];
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
    embed_tokens(m, io_, rows, x_, st);
    const int32_t* pos = io_ + kChunk;
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    const uint16_t* wb = wb_;
    if (w.type == 30) wb = reinterpret_cast<const uint16_t*>(w.w);
    else if (w.native()) bk::dequant_bf16(w.type, w.w, 0, w.rows, w.K, wb_, st);
    else bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.native() ? zero_ + 1 : w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().has_stq, true);
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (g.native) bk::rms_norm_rows(x_, m.layer(l).attn_norm, tmp_, rows, E, g.rms_eps, st);
        else if (normed_input(l)) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
        else fp4d::rms_norm_quantize(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, a4_, gs_, nullptr, st);
    };
    if (l0 == 0) attn_input(0);
    // an 8-bit pack: the rows of this call as the one dense matrix of the block-scaled product, its plan written when
    // the rows change
    if (mx8 && rows != plan_rows_) {
        const int32_t bounds[2] = {0, rows};
        cudaMemcpyAsync(plan_, bounds, sizeof bounds, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
        mx::plan_blocks(plan_, 1, plan_ + 2, st);
        plan_rows_ = rows;
    }
    const auto one = [&](const Mat& w, const void* act) {   // w times the MXFP8 planes of `rows` rows in `act`
        mx::Product p;
        p.base = w.w, p.w_rows = w.rows, p.w_cols = w.K, p.n = 1;
        p.act = act, p.act_rows = rows, p.bounds = plan_, p.blk_off = plan_ + 2, p.blocks = mx::max_blocks(rows, 1);
        return p;
    };
    const int grid = g.hierarchical ? prompt_chunk(g) : ((rows + 7) & ~7);
    const int shift = g.hierarchical ? (int) (pos0 % grid) : 0;
    int32_t* ids = ids_;
    if (g.native) {
        prefill::mmq::iota(ids_, grid + 1, st);
        if (g.hierarchical && shift) {
            prefill::mmq::iota(ids_ + grid, grid + 1, st);
            ids += grid - shift;
        }
        cudaMemsetAsync(bounds_, 0, sizeof(int32_t), st);
        cudaMemcpyAsync(bounds_ + 1, ids_ + (ids == ids_ ? grid : 2 * grid), sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    }
    const auto mul = [&](const Mat& mat, float* x, float* y, int64_t ld) {
        // BF16 and scaled NVFP4 need packed rows. Q/G/K/V share a wider row before the MLP uses gate_.
        const bool packed = mat.type == 30 || mat.gguf_scale != 1.0f;
        float* dst = packed && ld != mat.rows ? gate_ : y;
        if (mat.type == 30) {
            bk::bf16_rows_dot(x, reinterpret_cast<const uint16_t*>(mat.w), dst, rows, mat.rows, mat.K, st);
        } else {
            namespace mmq = prefill::mmq;
            if (grid > rows) cudaMemsetAsync(x + rows * mat.K, 0, (grid - rows) * mat.K * sizeof(float), st);
            mmq::quantize(x, ids == ids_ ? nullptr : ids, q8_, mat.type, mat.K, mat.K, grid, st);
            mmq::Product p;
            p.w = mat.w, p.type = mat.type, p.w_rows = mat.rows, p.w_cols = mat.K;
            p.expert_bytes = mmq::matrix_bytes(mat.type, mat.rows, mat.K);
            p.n = 1, p.xq = q8_, p.bounds = bounds_, p.ids = ids, p.total_rows = p.max_rows = grid;
            p.dst = dst, p.ld_dst = packed ? mat.rows : ld;
            mmq_->run(p, st);
            if (mat.gguf_scale != 1.0f) bk::scale_inplace(dst, rows * mat.rows, mat.gguf_scale, st);
        }
        if (dst != y) {
            const size_t width = mat.rows * sizeof(float);
            if (cudaMemcpy2DAsync(y, ld * sizeof(float), dst, width, width, rows, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
                throw std::runtime_error("museglimmer prompt: failed to interleave attention rows");
        }
    };
    // y [rows][ld] = the int8 rows `act` of w.K values times w, FP32 or BF16
    const auto w8a8 = [&](const Mat& w, const void* act, void* y, int64_t ld, i8::Epilogue epi) {
        planes_to_i8(w.w, w.scale, w.rows, w.K, w8_, ws_, st);
        const i8::Segment s{w8_, w.rows, y, ld, ws_};
        i8::gemm_segmented(&s, 1, w.K, act, rows, epi, st);
    };
    constexpr int kSlice = 4;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(((int64_t) rows * std::min(kSlice, g.n_layers - l) + g.n_layers - 1) / g.n_layers);
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (g.native) {
            mul(w.q, tmp_, qg_, QG);
            mul(w.attn_gate, tmp_, qg_ + qd, QG);
            mul(w.k, tmp_, qg_ + 2 * qd, QG);
            mul(w.v, tmp_, qg_ + 2 * qd + kd, QG);
        } else if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product p = one(w.qgkv, mxa_);
            p.dst = qg_, p.ld_dst = QG;
            mx::run(p, st);
        } else if (w8_) {
            i8::quantize(tmp_, i8::In::F32, rows, E, E, x8_, st);
            w8a8(w.qgkv, x8_, qg_, QG, i8::Epilogue::Store);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        // from sm_90 up a short chunk, or a short cache, converts its tiles inline
        if (a.kv_type != KvType::F16 && !m.cut().split() && (BASALT_CUDA_CC < 90 || (rows >= 128 && pos0 + rows >= 4096))) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
        }
        if (g.hierarchical && !s.window)
            zha::attend(m.hierarchy()[l], {pos, a.q, s.n_head, 1.f, a.out, nullptr, nullptr, nullptr,
                                           a.gate, a.ld_gate}, rows, st);
        else
            attn_prompt(a, rows, st);
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            mx::Product p = one(w.o, mxa_);
            p.dst = tmp_, p.ld_dst = E;
            mx::run(p, st);
        } else if (g.native) {
            mul(w.o, att_, tmp_, E);
        } else if (w8_) {
            i8::quantize(att_, i8::In::F32, rows, qd, qd, x8_, st);
            w8a8(w.o, x8_, tmp_, E, i8::Epilogue::Store);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, tmp_, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, tmp_, E, false, st);
        }
        if (w.ablate_attn) ablate_sublayer(tmp_, w.ablate_attn, w.ablate_attn_s, rows, E, st);
        add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
        if (g.native) {
            bk::rms_norm_rows(x_, w.ffn_norm, tmp_, rows, E, g.rms_eps, st);
            mul(w.gate, tmp_, gate_, F);
            mul(w.up, tmp_, up_, F);
            bk::swiglu_scaled(gate_, up_, nullptr, nullptr, hidden_, rows, F, F, st);
            mul(w.down, hidden_, mlp_, E);
        } else if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            mx::Product gu = one(w.gate_up, mxa_);
            gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
            mx::run(gu, st);
            mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            mx::Product dn = one(w.down, mxh_);
            dn.dst = mlp_, dn.ld_dst = E;
            mx::run(dn, st);
        } else if (w8_) {
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            i8::quantize(tmp_, i8::In::F32, rows, E, E, x8_, st);
            w8a8(w.gate, x8_, g16_, F, i8::Epilogue::StoreBF16);
            w8a8(w.up, x8_, u16_, F, i8::Epilogue::StoreBF16);
            swiglu_i8(g16_, u16_, h8_, rows, F, st);
            w8a8(w.down, h8_, mlp_, E, i8::Epilogue::Store);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (!w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob) {
            fp4d::rms_norm_quantize_static(x_, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        if (w.ablate_mlp) ablate_sublayer(mlp_, w.ablate_mlp, w.ablate_mlp_s, rows, E, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
        const bool next_stq = l + 1 < g.n_layers && normed_input(l + 1);
        if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
        ffn_end(fe, rows, E, st);
        if (l + 1 < g.n_layers && !next_stq) attn_input(l + 1);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::museglimmer
