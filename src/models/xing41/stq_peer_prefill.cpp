// src/models/xing41/stq_peer_prefill.cpp - parallel peer-GPU STQ/EXL3 prefill with peer-side FP32 weighted reduction.
#include "models/xing41/stq_peer_prefill.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::xing41 {
namespace {

using core::OnDevice;

constexpr int64_t kChunkCandidates[3] = {1024, 512, 256};

struct alignas(32) FusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

uint64_t peer_footprint(const StqPeerPrefill::Dims& d, int64_t cr) {
    const uint64_t E = (uint64_t) d.n_embd;
    const uint64_t F = (uint64_t) d.n_ff;
    const uint64_t T = (uint64_t) d.max_tokens;
    const uint64_t R = (uint64_t) d.max_rows;
    uint64_t bytes = 0;
    bytes += T * E * 4;                      // d_x_ (FP32 for fused experts)
    bytes += T * E * 2;                      // d_x_f16_ (FP16 for large GEMM experts)
    bytes += T * E * 4;                      // d_acc_ (reduced FP32 output)
    bytes += R * 4 * 3;                      // d_tok_, d_pair_, d_w_
    bytes += (uint64_t) cr * 4;              // d_ident_
    bytes += (uint64_t) cr * E * 2;          // d_xq1_
    bytes += (uint64_t) cr * F * 2;          // d_xq2_
    bytes += (uint64_t) cr * 2 * F * 4;      // d_gu_
    bytes += (uint64_t) cr * E * 4;          // d_out_
    bytes += 2 * d.max_blob_bytes;           // d_blob_[0..1]
    bytes += 2 * 2 * F * E * 2;              // dq_gu_[0..1]
    bytes += 2 * E * F * 2;                  // dq_dn_[0..1]
    bytes += (uint64_t) kernels::exl3_expert_scratch_bytes(kStqFusedRows, d.n_embd, d.n_ff);
    bytes += 2 * sizeof(FusedPlan) + (32ull << 20);  // fused plan + cuBLAS workspace
    return bytes;
}

}  // namespace

uint64_t StqPeerPrefill::min_reserve_bytes(const Dims& d) {
    if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) return 0;
    return peer_footprint(d, kChunkCandidates[2]) + kStqPeerSlackBytes;
}

struct StqPeerPrefill::Impl {
    Dims d{};
    bool open_ = false;
    bool p2p_ = false;
    int64_t chunk_rows_ = 0;

    cudaStream_t copy_st_ = nullptr;
    cudaStream_t dq_st_ = nullptr;
    cudaStream_t comp_st_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    void* blas_ws_ = nullptr;

    float* d_x_ = nullptr;
    uint16_t* d_x_f16_ = nullptr;
    float* d_acc_ = nullptr;
    float* d_w_ = nullptr;
    int32_t* d_tok_ = nullptr;
    int32_t* d_pair_ = nullptr;
    int32_t* d_ident_ = nullptr;
    uint16_t* d_xq1_ = nullptr;
    uint16_t* d_xq2_ = nullptr;
    float* d_gu_ = nullptr;
    float* d_out_ = nullptr;
    uint8_t* d_blob_[2] = {nullptr, nullptr};
    uint16_t* dq_gu_[2] = {nullptr, nullptr};
    uint16_t* dq_dn_[2] = {nullptr, nullptr};
    void* d_fused_scr_ = nullptr;
    FusedPlan* d_fused_plan_ = nullptr;

    // Pinned host staging (tok/pair double-buffered with completion events; x/w/acc only for non-P2P)
    int32_t* h_tok_[2] = {nullptr, nullptr};
    int32_t* h_pair_[2] = {nullptr, nullptr};
    float* h_x_ = nullptr;
    uint16_t* h_x_f16_ = nullptr;
    float* h_w_ = nullptr;
    float* h_acc_ = nullptr;

    cudaEvent_t x_ready_ev_ = nullptr;
    cudaEvent_t done_ev_ = nullptr;
    cudaEvent_t main_copy_done_ev_ = nullptr;
    cudaEvent_t tok_done_ev_[2] = {nullptr, nullptr};
    cudaEvent_t blob_free_ev_[2] = {nullptr, nullptr};
    cudaEvent_t blob_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t dq_free_ev_[2] = {nullptr, nullptr};
    cudaEvent_t dq_ready_ev_[2] = {nullptr, nullptr};

    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    bool in_flight_ = false;
    std::string worker_err_;
    uint64_t tok_seq_ = 0, blob_seq_ = 0, dq_seq_ = 0, fused_seq_ = 0;

    struct Job {
        const float* x_main = nullptr;
        const uint16_t* x_f16_main = nullptr;
        const float* w_main = nullptr;
        int64_t w_count = 0;
        float* acc_dst = nullptr;
        int n_tokens = 0;
        int tok_slot = 0;
        int64_t total_rows = 0;
        bool need_fp32_x = false;
        std::vector<Expert> experts;
    } job_;

    std::vector<void*> dev_, pin_;

    template <class P>
    bool dv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = static_cast<P*>(v);
        return true;
    }
    template <class P>
    bool pv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, cudaHostAllocDefault) != cudaSuccess) return false;
        pin_.push_back(v);
        p = static_cast<P*>(v);
        return true;
    }

    bool ck(cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            if (worker_err_.empty())
                worker_err_ = std::string("xing41 stq peer prefill: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }

    bool open(const Dims& dims, std::string& err) {
        if (open_) return true;
        d = dims;
        if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0 || d.main_device == d.peer_device) {
            err = "xing41 stq peer prefill: invalid dimensions or devices";
            return false;
        }
        size_t free_b = 0, total_b = 0;
        {
            OnDevice od(d.peer_device);
            if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                err = "xing41 stq peer prefill: gpu_mem_info failed on peer";
                return false;
            }
        }
        const uint64_t avail = free_b > d.peer_reserve_bytes ? free_b - d.peer_reserve_bytes : 0;
        int64_t picked = 0;
        for (int64_t c : kChunkCandidates) {
            if (peer_footprint(d, c) + kStqPeerSlackBytes <= avail) {
                picked = c;
                break;
            }
        }
        if (picked == 0) {
            err = "xing41 stq peer prefill: insufficient peer VRAM";
            return false;
        }
        chunk_rows_ = std::min<int64_t>(picked, d.max_rows);
        core::enable_peer_access_pair(d.main_device, d.peer_device);
        core::enable_peer_access_pair(d.peer_device, d.main_device);
        p2p_ = core::can_access_peer(d.main_device, d.peer_device) && core::can_access_peer(d.peer_device, d.main_device);

        {
            OnDevice od(d.main_device);
            if (cudaEventCreateWithFlags(&x_ready_ev_, cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&main_copy_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
                err = "xing41 stq peer prefill: failed creating main events";
                close();
                return false;
            }
        }
        OnDevice od(d.peer_device);
        const size_t E = (size_t) d.n_embd, F = (size_t) d.n_ff, T = (size_t) d.max_tokens, R = (size_t) d.max_rows;
        const size_t cr = (size_t) chunk_rows_;
        constexpr size_t kBlasWs = 32ull << 20;
        bool ok = dv(d_x_, T * E * 4) && dv(d_x_f16_, T * E * 2) && dv(d_acc_, T * E * 4) && dv(d_w_, R * 4) &&
                  dv(d_tok_, R * 4) && dv(d_pair_, R * 4) && dv(d_ident_, cr * 4) && dv(d_xq1_, cr * E * 2) &&
                  dv(d_xq2_, cr * F * 2) && dv(d_gu_, cr * 2 * F * 4) && dv(d_out_, cr * E * 4) &&
                  (d.max_blob_bytes == 0 || (dv(d_blob_[0], d.max_blob_bytes) && dv(d_blob_[1], d.max_blob_bytes))) &&
                  dv(dq_gu_[0], 2 * F * E * 2) && dv(dq_gu_[1], 2 * F * E * 2) && dv(dq_dn_[0], E * F * 2) &&
                  dv(dq_dn_[1], E * F * 2) && dv(blas_ws_, kBlasWs) &&
                  dv(d_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, d.n_embd, d.n_ff)) &&
                  dv(d_fused_plan_, 2 * sizeof(FusedPlan)) && pv(h_tok_[0], R * 4) && pv(h_tok_[1], R * 4) &&
                  pv(h_pair_[0], R * 4) && pv(h_pair_[1], R * 4);
        if (ok && !p2p_) {
            ok = pv(h_x_, T * E * 4) && pv(h_x_f16_, T * E * 2) && pv(h_w_, R * 4) && pv(h_acc_, T * E * 4);
        }
        if (ok) {
            std::vector<int32_t> ident(cr);
            for (size_t i = 0; i < cr; ++i) ident[i] = (int32_t) i;
            ok = cudaMemcpy(d_ident_, ident.data(), cr * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (ok) {
            ok = cudaStreamCreateWithFlags(&copy_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&comp_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&done_ev_, cudaEventDisableTiming) == cudaSuccess &&
                 cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS &&
                 cublasSetStream(blas_, comp_st_) == CUBLAS_STATUS_SUCCESS &&
                 cublasSetWorkspace(blas_, blas_ws_, kBlasWs) == CUBLAS_STATUS_SUCCESS;
            for (int i = 0; i < 2 && ok; ++i) {
                ok = cudaEventCreateWithFlags(&tok_done_ev_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&blob_free_ev_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&blob_ready_ev_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&dq_free_ev_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&dq_ready_ev_[i], cudaEventDisableTiming) == cudaSuccess;
                if (ok) {
                    cudaEventRecord(tok_done_ev_[i], comp_st_);
                    cudaEventRecord(blob_free_ev_[i], comp_st_);
                    cudaEventRecord(dq_free_ev_[i], comp_st_);
                }
            }
        }
        if (!ok) {
            cudaGetLastError();
            err = "xing41 stq peer prefill: peer allocation or stream init failed";
            close();
            return false;
        }
        open_ = true;
        worker_ = std::thread([this] { loop(); });
        return true;
    }

    void execute(const Job& j) {
        OnDevice od(d.peer_device);
        const int64_t E = d.n_embd, F = d.n_ff;
        const size_t acc_bytes = (size_t) j.n_tokens * (size_t) E * sizeof(float);
        const size_t xf16_bytes = (size_t) j.n_tokens * (size_t) E * sizeof(uint16_t);
        const size_t w_bytes = (size_t) j.w_count * sizeof(float);

        if (!ck(cudaStreamWaitEvent(comp_st_, x_ready_ev_, 0), "wait x_ready")) return;
        if (!ck(cudaMemsetAsync(d_acc_, 0, acc_bytes, comp_st_), "clear d_acc")) return;
        if (p2p_) {
            if (!ck(cudaMemcpyPeerAsync(d_w_, d.peer_device, j.w_main, d.main_device, w_bytes, comp_st_), "p2p w"))
                return;
            if (!ck(cudaMemcpyPeerAsync(d_x_f16_, d.peer_device, j.x_f16_main, d.main_device, xf16_bytes, comp_st_),
                    "p2p x_f16"))
                return;
            if (j.need_fp32_x &&
                !ck(cudaMemcpyPeerAsync(d_x_, d.peer_device, j.x_main, d.main_device, acc_bytes, comp_st_), "p2p x"))
                return;
        } else {
            if (!ck(cudaMemcpyAsync(d_w_, h_w_, w_bytes, cudaMemcpyHostToDevice, comp_st_), "h2d w")) return;
            if (!ck(cudaMemcpyAsync(d_x_f16_, h_x_f16_, xf16_bytes, cudaMemcpyHostToDevice, comp_st_), "h2d x_f16"))
                return;
            if (j.need_fp32_x &&
                !ck(cudaMemcpyAsync(d_x_, h_x_, acc_bytes, cudaMemcpyHostToDevice, comp_st_), "h2d x"))
                return;
        }
        if (!ck(cudaMemcpyAsync(d_tok_, h_tok_[j.tok_slot], (size_t) j.total_rows * 4, cudaMemcpyHostToDevice, comp_st_),
                "h2d tok") ||
            !ck(cudaMemcpyAsync(d_pair_, h_pair_[j.tok_slot], (size_t) j.total_rows * 4, cudaMemcpyHostToDevice,
                                comp_st_),
                "h2d pair") ||
            !ck(cudaEventRecord(tok_done_ev_[j.tok_slot], comp_st_), "rec tok_done")) {
            return;
        }

        const float one = 1.0f, zero = 0.0f;
        int64_t row_off = 0;
        for (const Expert& ex : j.experts) {
            const void* blob_dev = ex.blob;
            int bslot = -1;
            if (!ex.on_peer) {
                bslot = (int) (blob_seq_++ & 1);
                if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[bslot], 0), "wait blob_free") ||
                    !ck(cudaMemcpyAsync(d_blob_[bslot], ex.blob, (size_t) ex.ebytes, cudaMemcpyHostToDevice, copy_st_),
                        "h2d blob") ||
                    !ck(cudaEventRecord(blob_ready_ev_[bslot], copy_st_), "rec blob_ready")) {
                    return;
                }
                blob_dev = d_blob_[bslot];
            }
            if (ex.n <= kStqFusedRows) {
                if (bslot >= 0 && !ck(cudaStreamWaitEvent(comp_st_, blob_ready_ev_[bslot], 0), "wait blob_ready"))
                    return;
                const int fslot = (int) (fused_seq_++ & 1);
                FusedPlan hp{};
                hp.ptr = reinterpret_cast<unsigned long long>(blob_dev);
                hp.start[0] = 0;
                hp.start[1] = ex.n;
                hp.ng = 1;
                FusedPlan* dp = d_fused_plan_ + fslot;
                put_words(&hp, dp, (int) (sizeof(FusedPlan) / 4), comp_st_);
                kernels::exl3_expert_grouped(ex.L, &dp->ptr, dp->start, &dp->ng, d_ident_, d_tok_ + row_off, 1, ex.n,
                                             d_x_, d_fused_scr_, d_out_, comp_st_, 1);
                kernels::accum_weighted_rows(d_acc_, d_out_, d_tok_ + row_off, d_w_, d_pair_ + row_off, ex.n, E,
                                             comp_st_);
                if (bslot >= 0 && !ck(cudaEventRecord(blob_free_ev_[bslot], comp_st_), "rec blob_free")) return;
            } else {
                const int dslot = (int) (dq_seq_++ & 1);
                if (bslot >= 0 && !ck(cudaStreamWaitEvent(dq_st_, blob_ready_ev_[bslot], 0), "dq wait blob")) return;
                if (!ck(cudaStreamWaitEvent(dq_st_, dq_free_ev_[dslot], 0), "dq wait free")) return;
                kernels::exl3_dequant_gu_f16(ex.L, blob_dev, dq_gu_[dslot], dq_st_);
                kernels::exl3_dequant_down_f16(ex.L, blob_dev, dq_dn_[dslot], dq_st_);
                if (!ck(cudaEventRecord(dq_ready_ev_[dslot], dq_st_), "rec dq_ready")) return;
                if (bslot >= 0 && !ck(cudaEventRecord(blob_free_ev_[bslot], dq_st_), "rec blob_free")) return;
                if (!ck(cudaStreamWaitEvent(comp_st_, dq_ready_ev_[dslot], 0), "comp wait dq")) return;
                for (int r0 = 0; r0 < ex.n; r0 += (int) chunk_rows_) {
                    const int nc = std::min<int>((int) chunk_rows_, ex.n - r0);
                    gather_f16(d_x_f16_, d_tok_ + row_off + r0, d_xq1_, nc, (int) E, comp_st_);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, (int) (2 * F), nc, (int) E, &one, dq_gu_[dslot],
                                     CUDA_R_16F, (int) E, d_xq1_, CUDA_R_16F, (int) E, &zero, d_gu_, CUDA_R_32F,
                                     (int) (2 * F), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) !=
                        CUBLAS_STATUS_SUCCESS) {
                        worker_err_ = "xing41 stq peer prefill: cuBLAS gate/up GEMM failed";
                        return;
                    }
                    swiglu_interleaved_f16(d_gu_, d_xq2_, nc, (int) F, comp_st_);
                    if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, (int) E, nc, (int) F, &one, dq_dn_[dslot],
                                     CUDA_R_16F, (int) F, d_xq2_, CUDA_R_16F, (int) F, &zero, d_out_, CUDA_R_32F,
                                     (int) E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) !=
                        CUBLAS_STATUS_SUCCESS) {
                        worker_err_ = "xing41 stq peer prefill: cuBLAS down GEMM failed";
                        return;
                    }
                    kernels::accum_weighted_rows(d_acc_, d_out_, d_tok_ + row_off + r0, d_w_, d_pair_ + row_off + r0,
                                                 nc, E, comp_st_);
                }
                if (!ck(cudaEventRecord(dq_free_ev_[dslot], comp_st_), "rec dq_free")) return;
            }
            row_off += ex.n;
        }
        if (p2p_) {
            if (!ck(cudaMemcpyPeerAsync(j.acc_dst, d.main_device, d_acc_, d.peer_device, acc_bytes, comp_st_),
                    "p2p acc return") ||
                !ck(cudaEventRecord(done_ev_, comp_st_), "rec done")) {
                return;
            }
        } else {
            if (!ck(cudaMemcpyAsync(h_acc_, d_acc_, acc_bytes, cudaMemcpyDeviceToHost, comp_st_), "d2h acc") ||
                !ck(cudaStreamSynchronize(comp_st_), "sync acc")) {
                return;
            }
        }
    }

    void loop() {
        for (;;) {
            Job j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || in_flight_; });
                if (stop_ && !in_flight_) break;
                j = std::move(job_);
            }
            execute(j);
            {
                std::lock_guard<std::mutex> lk(mu_);
                in_flight_ = false;
            }
            cv_.notify_all();
        }
    }

    void close() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            cv_.notify_all();
            worker_.join();
        }
        open_ = false;
        {
            OnDevice od(d.main_device);
            if (x_ready_ev_) { cudaEventDestroy(x_ready_ev_); x_ready_ev_ = nullptr; }
            if (main_copy_done_ev_) { cudaEventDestroy(main_copy_done_ev_); main_copy_done_ev_ = nullptr; }
        }
        {
            OnDevice od(d.peer_device);
            if (copy_st_) cudaStreamSynchronize(copy_st_);
            if (dq_st_) cudaStreamSynchronize(dq_st_);
            if (comp_st_) cudaStreamSynchronize(comp_st_);
            for (int i = 0; i < 2; ++i) {
                if (tok_done_ev_[i]) { cudaEventDestroy(tok_done_ev_[i]); tok_done_ev_[i] = nullptr; }
                if (blob_free_ev_[i]) { cudaEventDestroy(blob_free_ev_[i]); blob_free_ev_[i] = nullptr; }
                if (blob_ready_ev_[i]) { cudaEventDestroy(blob_ready_ev_[i]); blob_ready_ev_[i] = nullptr; }
                if (dq_free_ev_[i]) { cudaEventDestroy(dq_free_ev_[i]); dq_free_ev_[i] = nullptr; }
                if (dq_ready_ev_[i]) { cudaEventDestroy(dq_ready_ev_[i]); dq_ready_ev_[i] = nullptr; }
            }
            if (done_ev_) { cudaEventDestroy(done_ev_); done_ev_ = nullptr; }
            if (blas_) { cublasDestroy(blas_); blas_ = nullptr; }
            if (copy_st_) { cudaStreamDestroy(copy_st_); copy_st_ = nullptr; }
            if (dq_st_) { cudaStreamDestroy(dq_st_); dq_st_ = nullptr; }
            if (comp_st_) { cudaStreamDestroy(comp_st_); comp_st_ = nullptr; }
            for (void* p : dev_) cudaFree(p);
            dev_.clear();
        }
        for (void* p : pin_) cudaFreeHost(p);
        pin_.clear();
    }
};

StqPeerPrefill::StqPeerPrefill() : m_(std::make_unique<Impl>()) {}
StqPeerPrefill::~StqPeerPrefill() { close(); }
bool StqPeerPrefill::open(const Dims& dims, std::string& err) { return m_->open(dims, err); }
void StqPeerPrefill::close() { if (m_) m_->close(); }
bool StqPeerPrefill::is_open() const { return m_ && m_->open_; }

bool StqPeerPrefill::run(const float* x_main, const uint16_t* x_f16_main, const float* w_main, int64_t w_count,
                         int n_tokens, const std::vector<Expert>& experts, float* acc_dst, void* main_stream,
                         std::string& err) {
    if (!m_->open_ || experts.empty()) return true;
    Impl& m = *m_;
    const int slot = (int) (m.tok_seq_++ & 1);
    {
        OnDevice od(m.d.peer_device);
        if (cudaEventSynchronize(m.tok_done_ev_[slot]) != cudaSuccess) {
            err = "xing41 stq peer prefill: tok buffer sync failed";
            return false;
        }
    }
    int64_t total_rows = 0;
    bool need_fp32_x = false;
    for (const Expert& ex : experts) {
        if (ex.n <= kStqFusedRows) need_fp32_x = true;
        std::memcpy(m.h_tok_[slot] + total_rows, ex.tok, (size_t) ex.n * 4);
        std::memcpy(m.h_pair_[slot] + total_rows, ex.pair, (size_t) ex.n * 4);
        total_rows += ex.n;
    }
    if (total_rows == 0) return true;
    {
        OnDevice od(m.d.main_device);
        auto st = static_cast<cudaStream_t>(main_stream);
        if (!m.p2p_) {
            const size_t acc_bytes = (size_t) n_tokens * (size_t) m.d.n_embd * sizeof(float);
            const size_t xf16_bytes = (size_t) n_tokens * (size_t) m.d.n_embd * sizeof(uint16_t);
            if (cudaMemcpyAsync(m.h_w_, w_main, (size_t) w_count * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaMemcpyAsync(m.h_x_f16_, x_f16_main, xf16_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                (need_fp32_x &&
                 cudaMemcpyAsync(m.h_x_, x_main, acc_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess)) {
                err = "xing41 stq peer prefill: non-P2P D2H staging failed";
                return false;
            }
        }
        if (cudaEventRecord(m.x_ready_ev_, st) != cudaSuccess) {
            err = "xing41 stq peer prefill: event record failed";
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> lk(m.mu_);
        m.worker_err_.clear();
        m.job_ = {x_main, x_f16_main, w_main, w_count, acc_dst, n_tokens, slot, total_rows, need_fp32_x, experts};
        m.in_flight_ = true;
    }
    m.cv_.notify_one();
    return true;
}

bool StqPeerPrefill::join(void* main_stream, std::string& err) {
    Impl& m = *m_;
    {
        std::unique_lock<std::mutex> lk(m.mu_);
        m.cv_.wait(lk, [&] { return !m.in_flight_; });
        if (!m.worker_err_.empty()) {
            err = m.worker_err_;
            return false;
        }
    }
    OnDevice od(m.d.main_device);
    auto st = static_cast<cudaStream_t>(main_stream);
    if (m.p2p_) {
        if (cudaStreamWaitEvent(st, m.done_ev_, 0) != cudaSuccess) {
            err = "xing41 stq peer prefill: stream wait failed";
            return false;
        }
    } else {
        const size_t acc_bytes = (size_t) m.job_.n_tokens * (size_t) m.d.n_embd * sizeof(float);
        if (cudaMemcpyAsync(m.job_.acc_dst, m.h_acc_, acc_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            err = "xing41 stq peer prefill: non-P2P H2D return failed";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::xing41
