// src/models/museglimmer/prompt.cpp - the prompt path of a Muse Glimmer session (prompt.hpp).
#include "models/museglimmer/prompt.hpp"

#include "basalt/adapter/apply.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/tp_rows10.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/places.hpp"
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

/// From these rows a chunk and cells read on, a quantized cache is expanded to fp16 once a chunk.
constexpr int kExpandRows = 128;
constexpr int64_t kExpandCells = 4096;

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
    /// Where the drafter's matrix, cuBLAS workspace and activation would end.
    size_t drafter_end(size_t E, size_t C) {
        take<uint16_t>(E * E), take<uint8_t>(kBlasWorkspace), take<uint16_t>(C * E);
        return at;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                        size_t min_stage_bytes, bool split, bool has_stq_drafter, bool drafter_blas) {
    const size_t C = (size_t) g.chunk, E = (size_t) g.n_embd, qd = (size_t) g.n_head * g.hd, kd = (size_t) g.n_kv * g.hd, F = (size_t) g.n_ff;
    const bool use_draft = drafter && g.draft.layers > 0;
    const bool need_stq_draft = use_draft && has_stq_drafter;
    io_ = c.take<int32_t>(2 * C);
    // Device KV expands in slices that fit the two idle projection outputs.
    // Host VMM needs full planes and may also alias two decode slots here.
    const size_t min_floats = (min_stage_bytes + sizeof(float) - 1) / sizeof(float);
    const size_t plane = std::max({C * E, ((size_t) stage_cells * kd + 1) / 2, min_floats});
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
    ad_z_ = g.adapter_rank > 0 ? c.take<float>(bk::adapter::scratch_floats(bk::adapter::kMaxDests, (int64_t) C, g.adapter_rank)) : nullptr;
    a4_ = a4d_ = mxa_ = mxh_ = nullptr, gs_ = gsd_ = nullptr, h16_ = nullptr, plan_ = nullptr;
    if (mx8) {
        mxa_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        mxh_ = c.take<uint8_t>(mx::act_bytes((int64_t) C, (int64_t) F));
        // The unfused SwiGLU writes its FP16 rows after attention and consumes them before the next tap.
        // Keep mxh_ separate because it also holds running sums during staged attention.
        Carve dead{c.base, qp_at};
        Carve& hidden = !split && C * F * sizeof(uint16_t) <= attn_pool_bytes ? dead : c;
        h16_ = hidden.take<uint16_t>(C * F);
        plan_ = c.take<int32_t>(4);
        plan_rows_ = 0;
    } else {
        a4_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, qd)));
        a4d_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) F));
        gs_ = c.take<float>(C), gsd_ = c.take<float>(C);
    }
    if (has_stq || need_stq_draft) {
        const int64_t max_e = (int64_t) std::max(E, qd);
        const size_t hi_in_one = C * (size_t) max_e * sizeof(uint16_t);
        const size_t hi_in_all = 2u * hi_in_one;
        const size_t hi_down_off = (hi_in_all + 255) & ~(size_t) 255;
        const size_t hi_down_bytes = C * F * sizeof(uint16_t);
        if (has_stq && hi_in_one <= qp_bytes && hi_down_off + hi_down_bytes <= attn_pool_bytes) {
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = (int64_t) F;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.hi_down = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at + hi_down_off) : nullptr;
            stq_.attn_pool_bytes = qp_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.spare = reinterpret_cast<uint8_t*>(mlp_), stq_.spare_bytes = plane * sizeof(float);   // written after the attention
            stq_.inv_in = c.take<float>(2u * C * (size_t) (max_e / 128));
            stq_.inv_down = c.take<float>(C * (F / 128));
            // The MLP's output is written after its last gate and up strip, and nothing before the MLP is left in it.
            const size_t strips = 2u * C * (size_t) StqPromptScratch::kStripRows;
            stq_.u_gu = strips <= plane ? mlp_ : c.take<float>(strips);
        } else if (!has_stq && hi_in_one <= qp_bytes) {
            // Drafter-only STQ prompt calls (fc, k, v) run single-matrix stq_prompt_gemm after attention (qp_+qg_+att_ all dead).
            stq_ = StqPromptScratch{};
            stq_.max_rows = (int) C;
            stq_.max_e = max_e;
            stq_.max_f = max_e;
            stq_.hi_in = c.base ? reinterpret_cast<uint16_t*>(c.base + qp_at) : nullptr;
            stq_.attn_pool_bytes = attn_pool_bytes;
            stq_.mlp_pool_bytes = attn_pool_bytes;
            stq_.inv_in = c.take<float>(C * (size_t) (max_e / 128));
        } else {
            uint8_t* p = c.take<uint8_t>(stq_prompt_scratch_bytes((int) C, max_e, (int64_t) F));
            stq_prompt_scratch_init(stq_, p, (int) C, max_e, (int64_t) F);
        }
    } else {
        stq_ = StqPromptScratch{};
    }
    stq_.async_dequant = split && has_stq;
    wb_ = nullptr, blas_ws_ = nullptr, zero_ = nullptr, dacc_ = nullptr, dact_ = nullptr, cpos_ = nullptr;
    if (use_draft) {
        // A tap and the commit run at a layer's end, where the attention's rows (qp_, qg_, att_) are dead. A split's first
        // card has the next chunk's attention there then, and a later card keeps taps in wb_.
        // STQ drafter prompt calls read dact_ while using stq_.hi_in at qp_at, so they keep dact_ outside qp_at.
        Carve dead{c.base, qp_at};
        Carve& d = !split && !need_stq_draft && Carve{nullptr, qp_at}.drafter_end(E, C) <= qp_at + attn_pool_bytes ? dead : c;
        if (drafter_blas) {
            wb_ = d.take<uint16_t>(E * E);   // the drafter's matrices (its fc blocks [E][E] the largest)
            blas_ws_ = d.take<uint8_t>(kBlasWorkspace);
            zero_ = c.take<float>(1);
        }
        dact_ = d.take<uint16_t>(C * E);
        dacc_ = c.take<float>(C * E), cpos_ = c.take<int32_t>(C * 3);
    }
}

uint64_t PromptPath::bytes(const Geometry& g, bool drafter, bool has_stq, int64_t stage_cells, bool mx8,
                           size_t min_stage_bytes, bool split, bool has_stq_drafter, bool drafter_blas) {
    PromptPath p;
    Carve c;
    p.layout(c, g, drafter, has_stq, stage_cells, mx8, min_stage_bytes, split, has_stq_drafter, drafter_blas);
    return c.at;
}

void PromptPath::free_kv_prefetch() {
    if (kv_copy_) cudaStreamSynchronize(kv_copy_);
    if (kv_k_) {
        cudaFree(kv_k_);
        kv_k_ = nullptr;
    }
    if (kv_v_) {
        cudaFree(kv_v_);
        kv_v_ = nullptr;
    }
    kv_cap_ = 0;
}

PromptPath::~PromptPath() {
    for (cudaEvent_t e : {pace_[0], pace_[1]})
        if (e) cudaEventDestroy(e);
    free_kv_prefetch();
    if (kv_ready_) cudaEventDestroy(kv_ready_);
    if (kv_done_) cudaEventDestroy(kv_done_);
    if (kv_copy_) cudaStreamDestroy(kv_copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    for (cudaEvent_t e : {tap_sent_, tap_used_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (cpos_h_) cudaFreeHost(cpos_h_);
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    free_base();
}

bool PromptPath::init(const MuseGlimmerModel& m, std::string& err) {
    m_ = &m;
    const bool use_draft = m.has_drafter();
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) m_->geo().chunk * 4) != cudaSuccess ||
        (use_draft && cudaMallocHost((void**) &cpos_h_, 3 * (size_t) m_->geo().chunk * 4) != cudaSuccess) ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path's staging";
        return false;
    }
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, lo) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path's stream";
        return false;
    }
    if (use_draft) {
        int dev = 0;
        cudaGetDevice(&dev);
        later_split_ = m.cut().split() && dev != m.device();
        if (later_split_) {
            bool ok = cudaEventCreateWithFlags(&tap_sent_, cudaEventDisableTiming) == cudaSuccess;
            const core::OnDevice on(m.device());
            ok = ok && cudaEventCreateWithFlags(&tap_used_, cudaEventDisableTiming) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                err = "cannot create the prompt path's tap events";
                return false;
            }
        }
        if (m.pack().drafter_blas) {
            cublasHandle_t h = nullptr;
            if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
                err = "cannot open cuBLAS for the prompt path";
                return false;
            }
            blas_ = h;
            if (later_split_) {   // [split] a later card: its products take the main card's algorithms
                main_bits_ = std::make_unique<MainCardBlas>();
                if (!main_bits_->init(m.device(), err)) return false;
            }
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
            cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);   // the matrices' tensor scales are on the device
        }
    }
    return unpark(err);
}

std::span<uint8_t> PromptPath::vision_scratch() const {
    if (!base_) return {};
    auto* first = static_cast<uint8_t*>(base_);
    // The cached product plan and the drafter's beta must survive across chunks. The plan comes first when both exist.
    if (plan_) return {first, reinterpret_cast<uint8_t*>(plan_)};
    if (zero_) return {first, reinterpret_cast<uint8_t*>(zero_)};
    return {first, base_bytes_};
}

void PromptPath::park() {
    if (!base_ && !kv_k_ && !kv_v_) return;
    free_kv_prefetch();
    free_base();
}

bool PromptPath::map_pieces(size_t bytes) {
    const uint64_t g = core::vmm::supported() ? core::vmm::granularity() : 0;
    if (g == 0) return false;
    const uint64_t total = (bytes + g - 1) / g * g;
    const uint64_t step = std::max<uint64_t>(g, kPieceBytes / g * g);
    pieces_.reserve((total + step - 1) / step);
    uint8_t* va = core::vmm::reserve(total);
    if (va == nullptr) return false;
    for (uint64_t off = 0; off < total; off += step) {
        const uint64_t n = std::min(step, total - off);
        const unsigned long long h = core::vmm::map(va + off, n);
        if (h == 0) {
            for (const Piece& p : pieces_) (void) core::vmm::unmap(va + p.off, p.bytes, p.handle);
            pieces_.clear();
            (void) core::vmm::release_range(va, total);
            return false;
        }
        pieces_.push_back({off, n, h});
    }
    base_ = va, range_bytes_ = total;
    basalt::log::info("basalt museglimmer", "prompt path: %.2f GiB mapped as %zu pieces (no single free block that large)",
                      (double) total / (double) (1ull << 30), pieces_.size());
    return true;
}

void PromptPath::free_base() {
    if (!base_) return;
    if (pieces_.empty()) {
        cudaFree(base_);
    } else {
        uint8_t* va = static_cast<uint8_t*>(base_);
        for (const Piece& p : pieces_) (void) core::vmm::unmap(va + p.off, p.bytes, p.handle);
        pieces_.clear();
        (void) core::vmm::release_range(va, range_bytes_);
        range_bytes_ = 0;
    }
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const bool use_draft = m_->has_drafter();
    const bool has_stq = m_->pack().stq_trunk(), mx8 = m_->pack().mx8;
    const bool has_stq_drafter = !later_split_ && m_->pack().stq_drafter(), drafter_blas = m_->pack().drafter_blas;
    Carve c;
    const int64_t cells = m_->kv_host_vmm() ? m_->context() : 0;
    const size_t min_stage_bytes =
        (m_->kv_host_vmm() && !m_->multi_card() && m_->sessions() == 1)
            ? host_vmm_alias_bytes(m_->geo(), m_->context(), m_->kv_type())
            : 0;
    const bool split = m_->cut().split();
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes, split, has_stq_drafter, drafter_blas);
    const cudaError_t rc = cudaMalloc(&base_, c.at);
    if (rc != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        if (rc != cudaErrorMemoryAllocation) {
            err = std::string("prompt buffer allocation failed: ") + cudaGetErrorString(rc);
            return false;
        }
        // A card whose free memory is split into smaller holes than the block still holds it as mapped pieces of one range.
        if (!map_pieces(c.at)) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            err = "out of memory for the prompt path's buffers (" + std::to_string(c.at >> 20) + " MiB asked, " +
                  std::to_string(free_b >> 20) + " MiB free)";
            return false;
        }
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m_->geo(), use_draft, has_stq, cells, mx8, min_stage_bytes, split, has_stq_drafter, drafter_blas);
    base_bytes_ = c.at;
    if (zero_) cudaMemset(zero_, 0, sizeof(float));
    return true;
}


void PromptPath::check_stage(cudaError_t status, cudaStream_t st, const char* operation, bool reuse) {
    if (status == cudaSuccess) return;
    const auto retire = [&](const char* pending, cudaError_t wait) {
        try {
            basalt::log::error("basalt museglimmer", "prompt input %s failed (%s). Cannot drain %s (%s)",
                               operation, core::cuda_error_text(status).c_str(), pending, core::cuda_error_text(wait).c_str());
        } catch (...) {
            // Formatting the CUDA errors can allocate. The staging buffers are still unsafe to reuse.
        }
        core::end_engine(1);
    };
    (void) cudaGetLastError();
    // The previous uploads may be on a different stream from this chunk.
    if (reuse) {
        if (const cudaError_t wait = cudaEventSynchronize(staged_); wait != cudaSuccess) retire("the staging event", wait);
    }
    // A refused copy or record can leave earlier work using the host and device buffers.
    if (cudaError_t wait = cudaStreamSynchronize(st); wait != cudaSuccess) {
        (void) cudaGetLastError();
        wait = cudaStreamSynchronize(st);
        if (wait != cudaSuccess) retire("the prompt stream", wait);
    }
    throw std::runtime_error(std::string("prompt input ") + operation + " failed (" + core::cuda_error_text(status) + ")");
}

const int32_t* PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    check_stage(cudaEventSynchronize(staged_), st, "reuse wait", true);
    if (tokens) std::copy_n(tokens, rows, io_h_);
    for (int i = 0; i < rows; ++i) io_h_[m_->geo().chunk + i] = (int32_t) (pos0 + i);
    const size_t bytes = (size_t) rows * sizeof(*io_h_);
    if (tokens) check_stage(cudaMemcpyAsync(io_, io_h_, bytes, cudaMemcpyHostToDevice, st), st, "token copy");
    check_stage(cudaMemcpyAsync(io_ + m_->geo().chunk, io_h_ + m_->geo().chunk, bytes, cudaMemcpyHostToDevice, st), st, "position copy");
    check_stage(cudaEventRecord(staged_, st), st, "completion record");
    return io_ + m_->geo().chunk;
}

const int32_t* PromptPath::positions(int rows, int64_t pos0, cudaStream_t st) {
    return stage(nullptr, rows, pos0, st);
}

void PromptPath::picture(const float* rows, int n, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, int l1, int adapter) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    check_stage(cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st), st, "picture copy");
    // Picture rows may be pageable and go away after the call.
    check_stage(cudaStreamSynchronize(st), st, "picture copy wait");
    forward(0, l1 < 0 ? m_->geo().n_layers : l1, n, pos0, pos, caches, st, false, adapter);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced,
                       int l1, int adapter, bool taps, bool kv_only, std::span<const PictureRows> pics) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int32_t* pos = stage(tokens, rows, pos0, st);
    if (const int at = embed_place(g); adapter >= 0 && m.adapters()->host(at, adapter) != nullptr) {   // the step comes before the rows' norm
        const adapter::Bank& bank = *m.adapters();
        embed_tokens(m, io_, rows, tmp_, st, false);
        bk::adapter::embed_chunk(io_, g.n_vocab, {bank.slots(at, m.device()) + (size_t) adapter * bank.stride(), tmp_, g.n_embd, g.n_embd}, rows, st);
        bk::rms_norm_rows(tmp_, m.ones(), x_, rows, g.n_embd, g.rms_eps, st);
    } else {
        embed_tokens(m, io_, rows, x_, st);
    }
    for (const PictureRows& p : pics)
        check_stage(cudaMemcpyAsync(x_ + (size_t) p.at * g.n_embd, p.rows, (size_t) p.n * g.n_embd * 4,
                                   cudaMemcpyHostToDevice, st),
                    st, "picture copy");
    forward(0, l1 < 0 ? g.n_layers : l1, rows, pos0, pos, caches, st, paced, adapter, taps, kv_only);
}

// The drafter's products: the release's NVFP4 weights against bf16 rows on the BF16 tensor cores (cuBLAS, FP32
// accumulation) from the matrix's values written out as bf16 for the call (exact), its tensor scale applied to the sums.
void PromptPath::product(const Mat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st) {
    bk::nvfp4p::to_bf16(w.w, w.rows, w.K, wb_, st);
    const uint16_t* wb = wb_;
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    if (main_bits_) {   // [split] a later card: the main card's algorithm
        if (!main_bits_->gemm(w.rows, rows, w.K, w.scale, wb, act, zero_, y, ld, blas_ws_, kBlasWorkspace, st))
            throw std::runtime_error("museglimmer prompt: the main card's cuBLAS algorithm does not run on this card");
        return;
    }
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) w.rows, rows, (int) w.K, w.scale, wb, CUDA_R_16BF,
                                          (int) w.K, act, CUDA_R_16BF, (int) w.K, zero_, y, CUDA_R_32F, (int) ld,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("museglimmer prompt: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::stq_product(const StqMat& w, float* y, int64_t ld, const void* act, int rows, cudaStream_t st, bool x_bf16) {
    bk::PdlScope pdl(true, true);
    StqPromptScratch lsc = stq_;
    lsc.attn_pool_bytes = lsc.mlp_pool_bytes;   // qp_ + qg_ + att_ are all dead during tap / draft_commit
    lsc.spare = nullptr;
    lsc.spare_bytes = 0;
    stq_prompt_gemm(dense_of(w), act, x_bf16, y, ld, rows, lsc, st);
}

// The base's products and scales, with gate, up and their SwiGLU in FP32 between them. The attention's rows (qp_, qg_ and att_, one
// after the other) are free here and hold a slice's.
void PromptPath::adapted_mlp(int l, int rows, int adapter, cudaStream_t st) {
    using adapter::Num;
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    const int64_t E = g.n_embd, F = g.n_ff;
    if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
        // Keep qp_ exclusively as STQ scratch (non-overlapping with qg_+att_ and mlp_)
        const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
        const int64_t room = (int64_t) m_->geo().chunk * (3 * qd + 2 * kd);
        const int slice = (int) std::min<int64_t>({(int64_t) 512, (int64_t) m_->geo().chunk, room / (2 * F)});
        float *gate = qg_, *up = qg_ + (size_t) slice * F;
        StqPromptScratch lsc = stq_;
        lsc.hi_down = lsc.hi_in;
        lsc.mlp_pool_bytes = lsc.attn_pool_bytes;
        lsc.spare = nullptr;
        lsc.spare_bytes = 0;
        for (int t0 = 0; t0 < rows; t0 += slice) {
            const int n = std::min(slice, rows - t0);
            const float* x = x_ + (size_t) t0 * E;
            float* y = mlp_ + (size_t) t0 * E;
            stq_rms_norm_f32(x, w.ffn_norm, g.rms_eps, n, (int) E, tmp_, st);
            stq_prompt_gemm(dense_of(w.stq_gate), tmp_, false, gate, F, n, lsc, st);
            stq_prompt_gemm(dense_of(w.stq_up), tmp_, false, up, F, n, lsc, st);
            const adapter::Step gu[] = {{place_of(l, At::MlpGate), gate, F}, {place_of(l, At::MlpUp), up, F}}, dn{place_of(l, At::Down), y, E};
            adapter::chunk(*m.adapters(), m.device(), adapter, gu, tmp_, Num::F32, Num::F32, n, ad_z_, st);
            bk::swiglu_scaled(gate, up, nullptr, nullptr, gate, n, F, F, st);
            stq_prompt_gemm(dense_of(w.stq_down), gate, false, y, E, n, lsc, st);
            adapter::chunk(*m.adapters(), m.device(), adapter, {&dn, 1}, gate, Num::F32, Num::F32, n, ad_z_, st);
        }
        return;
    }
    const int64_t room = (int64_t) m_->geo().chunk * (4 * (int64_t) g.n_head * g.hd + 2 * (int64_t) g.n_kv * g.hd);
    const int slice = (int) std::min<int64_t>(m_->geo().chunk, room / (2 * F));
    float *gate = qp_, *up = qp_ + (size_t) slice * F;
    for (int t0 = 0; t0 < rows; t0 += slice) {
        const int n = std::min(slice, rows - t0);
        const float* x = x_ + (size_t) t0 * E;
        float* y = mlp_ + (size_t) t0 * E;
        fp4d::rms_norm_quantize_static(x, w.ffn_norm, g.rms_eps, n, E, w.in_gate_up, a4_, gs_, st);
        fp4d::product(w.gate.w, w.gate.scale, F, E, a4_, gs_, n, gate, F, false, st);
        fp4d::product(w.up.w, w.up.scale, F, E, a4_, gs_, n, up, F, false, st);
        stq_rms_norm_f32(x, w.ffn_norm, g.rms_eps, n, (int) E, tmp_, st);
        const adapter::Step gu[] = {{place_of(l, At::MlpGate), gate, F}, {place_of(l, At::MlpUp), up, F}}, dn{place_of(l, At::Down), y, E};
        adapter::chunk(*m.adapters(), m.device(), adapter, gu, tmp_, Num::F32, Num::F32, n, ad_z_, st);
        bk::swiglu_scaled(gate, up, nullptr, nullptr, gate, n, F, F, st);
        fp4d::quantize_static(gate, n, F, F, w.in_down, a4d_, gsd_, st);
        fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, n, y, E, false, st);
        adapter::chunk(*m.adapters(), m.device(), adapter, {&dn, 1}, gate, Num::F32, Num::F32, n, ad_z_, st);
    }
}

void PromptPath::forward(int l0, int l1, int rows, int64_t pos0, const int32_t* pos, const std::vector<SegKv>& caches,
                         cudaStream_t st, bool paced, int adapter, bool taps, bool kv_only) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const bool mx8 = m.pack().mx8;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd, QG = 2 * qd + 2 * kd, F = g.n_ff;
    bk::PdlScope pdl(m.pack().stq_trunk(), true);
    // The attention output is spent before the MLP writes its rows. Share that space on the first card
    // of a pipelined split so tmp_ can hold the previous chunk's tap sum throughout the next chunk.
    float* const out = l0 == 0 && m.has_drafter() && split_ahead(m.pack(), m.cut(), true) ? mlp_ : tmp_;
    // a layer's attention input, its norm on the card of the layer before (model.cpp): the next layer's at a layer's end
    const auto attn_input = [&](int l) {
        if (mx8 || m.layer(l).stq_qgkv.blob) stq_rms_norm_f32(x_, m.layer(l).attn_norm, g.rms_eps, rows, E, tmp_, st);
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
    // A dense product against one MXFP8 weight: the TMA dense kernel when the shapes fit it, else the MoE path
    const auto dense_or_run = [&](const Mat& w, const void* act, float* dst, int64_t ld) {
        mx::DenseOut o{w.w, w.rows, dst, ld};
        if (mx::dense_fits(w.K, &o, 1)) mx::dense(&o, 1, w.K, act, rows, false, st);
        else {
            mx::Product p = one(w, act);
            p.dst = dst, p.ld_dst = ld;
            mx::run(p, st);
        }
    };
    const auto has = [&](int l, std::initializer_list<At> at) {
        return adapter >= 0 && std::any_of(at.begin(), at.end(), [&](At a) { return m.adapters()->host(place_of(l, a), adapter) != nullptr; });
    };
    const auto adapt = [&](int l, std::initializer_list<std::pair<At, float*>> to, int64_t ld, const float* x) {
        std::vector<adapter::Step> steps;
        for (const auto& [at, y] : to) steps.push_back({place_of(l, at), y, ld});
        adapter::chunk(*m.adapters(), m.device(), adapter, steps, x, adapter::Num::F32, adapter::Num::F32, rows, ad_z_, st);
    };
    // Async DMA prefetch of `[0 .. pos0)` raw host-VMM global KV behind intervening layers/GEMMs.
    const bool use_kv_prefetch = m.kv_host_vmm() && pos0 > 0 && !m.cut().split();
    const uint64_t kv_keep = std::max<uint64_t>(kPrefetchKeep, m.pool_spare(0));
    const auto ensure_kv_buf = [&](size_t need_bytes) -> bool {
        if (!use_kv_prefetch || need_bytes == 0) return false;
        if (need_bytes <= kv_cap_) return kv_k_ && kv_v_ && kv_copy_ && kv_ready_ && kv_done_;
        if (kv_k_ || kv_v_) {
            cudaStreamSynchronize(st);
            free_kv_prefetch();
        }
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess || free_b <= kv_keep ||
            need_bytes * 2 > free_b - kv_keep)
            return false;
        if (!kv_copy_) {
            int lo = 0, hi = 0;
            cudaDeviceGetStreamPriorityRange(&lo, &hi);
            if (cudaStreamCreateWithPriority(&kv_copy_, cudaStreamNonBlocking, lo) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_ready_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&kv_done_, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
        }
        const size_t alloc_b = std::min((size_t) (free_b - kv_keep) / 2, need_bytes + need_bytes / 4);
        if (cudaMalloc((void**) &kv_k_, alloc_b) != cudaSuccess || cudaMalloc((void**) &kv_v_, alloc_b) != cudaSuccess) {
            cudaGetLastError();
            free_kv_prefetch();
            return false;
        }
        kv_cap_ = alloc_b;
        return true;
    };
    // the last layer's rows have no reader: it ends at its keys and values, and no cells are fetched for its attention
    const bool cut_last = kv_only && l1 == g.n_layers && !(taps && tap_after(l1 - 1));
    const auto next_global = [&](int from) {
        for (int k = from; k < l1 - (cut_last ? 1 : 0); ++k)
            if (m.layer_host_vmm(k)) return k;
        return l1;
    };
    int prefetched_l = -1;
    const auto start_prefetch = [&](int gl) {
        if (!use_kv_prefetch || gl >= l1) return;
        const LayerShape& gs = m.layer(gl).sh;
        const int64_t cb = (int64_t) kv_cell_bytes(m.layer_kv_type(gl), gs.n_kv, gs.hd);
        const SegKv& gk = caches[(size_t) gl];
        if (cb <= 0 || gk.cap < pos0 + rows || (gk.cs && gk.cs != cb) || (gk.vcs && gk.vcs != cb)) return;
        const size_t need_bytes = (size_t) (pos0 + rows) * (size_t) cb;
        if (!ensure_kv_buf(need_bytes)) return;
        const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
        if (cudaEventRecord(kv_ready_, st) == cudaSuccess &&
            cudaStreamWaitEvent(kv_copy_, kv_ready_, 0) == cudaSuccess &&
            cudaMemcpyAsync(kv_k_, gk.k, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaMemcpyAsync(kv_v_, gk.v, pfx_bytes, cudaMemcpyDefault, kv_copy_) == cudaSuccess &&
            cudaEventRecord(kv_done_, kv_copy_) == cudaSuccess) {
            prefetched_l = gl;
        } else {
            cudaGetLastError();
        }
    };
    if (use_kv_prefetch) start_prefetch(next_global(l0));
    constexpr int kSlice = 2;
    for (int l = l0; l < l1; ++l) {
        if (paced && l % kSlice == 0) {
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);
            model::beside_take(model::beside_slice_cost(rows, std::min(kSlice, l1 - l), g.n_layers, pos0));
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        if (mx8) {
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            dense_or_run(w.qgkv, mxa_, qg_, QG);
        } else if (w.stq_qgkv.blob) stq_prompt_gemm(dense_of(w.stq_qgkv), tmp_, false, qg_, QG, rows, stq_, st);
        else fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
        if (has(l, {At::Q, At::Gate, At::K, At::V})) {   // the projections' input again, not rounded to FP4
            stq_rms_norm_f32(x_, w.attn_norm, g.rms_eps, rows, E, tmp_, st);
            adapt(l, {{At::Q, qg_}, {At::Gate, qg_ + qd}, {At::K, qg_ + 2 * qd}, {At::V, qg_ + 2 * qd + kd}}, QG, tmp_);
        }
        Prep p;
        p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
        p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
        p.q_out = qp_;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        if (cut_last && l + 1 == l1) {
            if (paced) cudaEventRecord(pace_[(l / kSlice) % 2], st);
            break;
        }
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = caches[(size_t) l];
        a.out = att_;
        const bool stage_host = m.layer_host_vmm(l) && s.window == 0;
        const bool used_prefetch = stage_host && prefetched_l == l;
        if (used_prefetch) {
            const int64_t cb = (int64_t) kv_cell_bytes(a.kv_type, s.n_kv, s.hd);
            const size_t pfx_bytes = (size_t) pos0 * (size_t) cb;
            const size_t tail_bytes = (size_t) rows * (size_t) cb;
            cudaStreamWaitEvent(st, kv_done_, 0);
            cudaMemcpyAsync(kv_k_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.k) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            cudaMemcpyAsync(kv_v_ + pfx_bytes, static_cast<const uint8_t*>(a.kv.v) + pfx_bytes, tail_bytes,
                            cudaMemcpyDefault, st);
            a.kv.k = kv_k_;
            a.kv.v = kv_v_;
            a.kv.cap = pos0 + rows;
            a.kv.cs = a.kv.vcs = cb;
            prefetched_l = -1;
        }
        const SplitStage stage = split_stage(m.pack(), m.cut(), l0, a.kv_type);
        // A short read can expand the prefetched cells into the same idle planes as a full chunk.
        a.prefetched = used_prefetch;
        const bool need_stage = (stage_host && (!used_prefetch || a.kv_type == KvType::I8)) ||
                                (a.kv_type != KvType::F16 && (!m.cut().split() || stage != SplitStage::None) && rows >= kExpandRows &&
                                 pos0 + rows >= kExpandCells);
        a.host_vmm = stage_host && !used_prefetch;
        if (need_stage) {
            a.stage_k = tmp_;
            a.stage_v = mlp_;
            a.stage_bytes = stage_bytes_;
            if (stage == SplitStage::Slabs && l0 == 0 && wb_) {
                // The first split card may hold a tap sum in tmp_. Only it can borrow wb_.
                a.stage_k = wb_;
                a.stage_bytes = std::min(stage_bytes_, (size_t) E * E * sizeof(*wb_));
            }
            if (stage == SplitStage::Slabs || (!m.cut().split() && !stage_host && !s.window)) {
                // The packed down input is idle until the feed-forward step.
                a.stage_state = mx8 ? mxh_ : a4d_;
                a.stage_state_bytes = mx8 ? mx::act_bytes(m_->geo().chunk, F) : fp4d::act_bytes(m_->geo().chunk, F);
            }
        }
        attn_prompt(a, rows, st);
        if (used_prefetch) start_prefetch(next_global(l + 1));
        if (mx8) {
            mx::quantize_tokens(att_, rows, qd, qd, mxa_, st);
            dense_or_run(w.o, mxa_, out, E);
        } else if (w.stq_o.blob) {
            stq_prompt_gemm(dense_of(w.stq_o), att_, false, out, E, rows, stq_, st);
        } else {
            fp4d::quantize(att_, rows, qd, qd, a4_, gs_, st);
            fp4d::product(w.o.w, w.o.scale, E, qd, a4_, gs_, rows, out, E, false, st);
        }
        if (has(l, {At::O})) adapt(l, {{At::O, out}}, E, att_);
        const bool mlp_adapted = has(l, {At::MlpGate, At::MlpUp, At::Down});
        const bool nvfp4_mlp = !mx8 && !mlp_adapted && !w.stq_gate.blob && !w.stq_up.blob && !w.stq_down.blob;
        if (!nvfp4_mlp) add_norm(x_, out, w.post_attn, g.post_eps, rows, E, st);
        if (mx8) {   // the SwiGLU of gate and up fused into their product, its fp16 rows rounded again for down
            stq_rms_norm_f32(x_, w.ffn_norm, g.rms_eps, rows, E, tmp_, st);
            mx::quantize_tokens(tmp_, rows, E, E, mxa_, st);
            // gate and up, their SwiGLU and its MXFP8 quantization in one TMA launch when the shape fits, else the two
            if (mx::dense_swiglu_fits(E, w.gate_up.w, F, mxh_)) mx::dense_swiglu_mxfp8(w.gate_up.w, F, E, mxa_, rows, mxh_, st);
            else {
                mx::Product gu = one(w.gate_up, mxa_);
                gu.dst_f16 = h16_, gu.ld_dst = F, gu.swiglu = true;
                mx::run(gu, st);
                mx::quantize_f16(h16_, rows, F, F, mxh_, st);
            }
            dense_or_run(w.down, mxh_, mlp_, E);
        } else if (mlp_adapted) {
            adapted_mlp(l, rows, adapter, st);
        } else if (w.stq_gate.blob && w.stq_up.blob && w.stq_down.blob) {
            stq_prompt_norm_mlp(dense_of(w.stq_gate), dense_of(w.stq_up), dense_of(w.stq_down), x_, w.ffn_norm,
                                g.rms_eps, mlp_, E, rows, stq_, st);
        } else if (nvfp4_mlp) {   // the residual's norm and sum and the MLP's FP4 input in one launch
            fp4d::add_norm_rms_quantize_static(x_, out, w.post_attn, g.post_eps, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up,
                                               a4_, gs_, st);
            fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
            fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, mlp_, E, false, st);
        } else {
            throw std::runtime_error("museglimmer prompt: mixed STQ and NVFP4 within one layer's MLP is not supported");
        }
        const bool next_stq = (l + 1 < g.n_layers) && (mx8 || m.layer(l + 1).stq_qgkv.blob != nullptr);
        const bool moved = has(l, {At::Stream});
        if (mx8 || next_stq) {
            FfnEnd fe;
            fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.eps_post = g.post_eps, fe.eps = g.rms_eps;
            if (next_stq) fe.next_w = m.layer(l + 1).attn_norm, fe.xn = tmp_;
            ffn_end(fe, rows, E, st);
        } else {   // with the next layer's FP4 input in the same launch
            const float* next_w = l + 1 < g.n_layers && !moved ? m.layer(l + 1).attn_norm : nullptr;
            fp4d::add_norm_rms_quantize(x_, mlp_, w.post_ffw, g.post_eps, next_w, g.rms_eps, rows, E, a4_, gs_, st);
        }
        if (moved) {   // a residual step moves x_ after its norm: the next layer's input is made from what it leaves
            adapt(l, {{At::Stream, x_}}, E, x_);
            if (l + 1 < g.n_layers) attn_input(l + 1);
        }
        for (int j = 0; taps && j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x_, rows, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == l1)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

const int32_t* PromptPath::tensor_embed(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const int32_t* pos = stage(tokens, rows, pos0, st);
    const Mat& em = m.embedding();
    embed_rows(em.w, em.scale, em.rows, io_, rows, g.n_embd, g.rms_eps, x_, st);
    return pos;
}

const int32_t* PromptPath::tensor_picture(const float* rows, int n, int64_t pos0, cudaStream_t st) {
    const int E = m_->geo().n_embd;
    const int32_t* pos = positions(n, pos0, st);
    check_stage(cudaMemcpyAsync(x_, rows, (size_t) n * E * 4, cudaMemcpyHostToDevice, st), st, "picture copy");
    // Picture rows may be pageable and go away after the call.
    check_stage(cudaStreamSynchronize(st), st, "picture copy wait");
    return pos;
}

void PromptPath::tensor_attn_input(int l, int rank, int rows, cudaStream_t st) {
    const Geometry& g = m_->geo();
    fp4d::rms_norm_quantize(x_, m_->layer(l, rank).attn_norm, g.rms_eps, rows, g.n_embd, a4_, gs_, nullptr, st);
}

uint8_t* PromptPath::inbox(bool attn) const { return outbox(attn) + (size_t) m_->geo().chunk * m_->geo().n_embd * 2; }

size_t PromptPath::outbox_bytes(bool attn, int rows) const {
    const Geometry& g = m_->geo();
    return attn ? fp4d::act_bytes(rows, (int64_t) (g.n_head / 2) * g.hd) + (size_t) rows * sizeof(float)
                : (size_t) rows * bk::tp_row10_bytes(g.n_embd);
}

void PromptPath::tensor_attn(int l, int rank, int rows, int64_t pos0, const int32_t* pos, const SegKv& cache, cudaEvent_t before,
                             cudaEvent_t read, bool kv_only, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l, rank);
    const LayerShape& s = w.sh;
    const int E = g.n_embd;
    const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd, QG = 2 * qd + 2 * kd;
    fp4d::product(w.qgkv.w, w.qgkv.scale, QG, E, a4_, gs_, rows, qg_, QG, false, st);
    cudaStreamWaitEvent(st, before, 0);
    Prep p;
    p.q = qg_, p.k = qg_ + 2 * qd, p.v = qg_ + 2 * qd + kd, p.ldq = p.ldk = p.ldv = QG, p.pos = pos;
    p.q_scale = g.q_scale / std::sqrt((float) g.hd), p.rope = w.rope, p.eps = g.rms_eps, p.sh = s, p.kv_type = m.layer_kv_type(l);
    p.q_out = qp_;
    p.kv.c[0] = cache;
    attn_prep(p, rows, st);
    if (kv_only) {
        cudaEventRecord(read, st);
        return;
    }
    AttnPrompt a;
    a.q = qp_, a.pos0 = pos0, a.gate = qg_ + qd, a.ld_gate = QG, a.sh = s, a.kv_type = m.layer_kv_type(l), a.kv = cache;
    a.out = att_;
    if (a.kv_type != KvType::F16 && rows >= kExpandRows && pos0 + rows >= kExpandCells) {
        a.stage_k = tmp_;
        a.stage_v = mlp_;
        a.stage_bytes = stage_bytes_;
        if (!s.window) {
            // Each lane's packed down input is idle until the MLP on this stream.
            a.stage_state = a4d_;
            a.stage_state_bytes = fp4d::act_bytes(m_->geo().chunk, g.n_ff);
        }
    }
    attn_prompt(a, rows, st);
    cudaEventRecord(read, st);
    fp4d::quantize(att_, rows, qd, qd, outbox(true), reinterpret_cast<float*>(outbox(true) + fp4d::act_bytes(rows, qd)), st);
}

void PromptPath::tensor_mlp(int l, int rank, int r0, int rows, cudaStream_t st) {
    const MuseGlimmerModel& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l, rank);
    const int E = g.n_embd;
    const int64_t F = w.gate.rows;
    float* const y = mlp_ + (size_t) r0 * E;
    fp4d::rms_norm_quantize_static(x_ + (size_t) r0 * E, w.ffn_norm, g.rms_eps, rows, E, w.in_gate_up, a4_, gs_, st);
    fp4d::swiglu_quantize_static(w.gate.w, w.up.w, w.gate.scale, w.up.scale, F, E, a4_, gs_, rows, w.in_down, a4d_, gsd_, st);
    fp4d::product(w.down.w, w.down.scale, E, F, a4d_, gsd_, rows, y, E, false, st);
    bk::tp_pack_rows10(y, outbox(false) + (size_t) r0 * bk::tp_row10_bytes(E), rows, E, st);
}

void PromptPath::tensor_attn_sum(int l, int rank, int rows, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const LayerWeights& w = m_->layer(l, rank);
    const int E = g.n_embd;
    for (int h = 0; h < 2; ++h) {   // card 0's heads first on both cards, so both hold the same rows
        const Mat& o = w.o_half[h];
        const uint8_t* const in = h == rank ? outbox(true) : inbox(true);
        fp4d::product(o.w, o.scale, E, o.K, in, reinterpret_cast<const float*>(in + fp4d::act_bytes(rows, o.K)), rows, tmp_, E, h == 1,
                      st);
    }
    add_norm(x_, tmp_, w.post_attn, g.post_eps, rows, E, st);
}

void PromptPath::tensor_mlp_sum(int l, int rank, int r0, int rows, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const int E = g.n_embd;
    const size_t at = (size_t) r0 * bk::tp_row10_bytes(E);
    const uint8_t *mine = outbox(false) + at, *other = inbox(false) + at;
    tp_sum_add_norm(x_ + (size_t) r0 * E, rank == 0 ? mine : other, rank == 0 ? other : mine, m_->layer(l, rank).post_ffw, g.post_eps, rows,
                    E, st);
}

}  // namespace basalt::models::museglimmer
