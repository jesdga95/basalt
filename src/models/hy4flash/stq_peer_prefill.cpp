// src/models/hy4flash/stq_peer_prefill.cpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer), with the existing CUDA kernels only: small experts (<= kFusedRows rows) run the fused
// exl3_expert_grouped with the clamped SwiGLU over the compressed blob, large experts dequantize to FP16 and run
// cuBLAS GEMMs + swiglu_interleaved_clamped_f16, matching the single-card prompt path. The chunk's activations cross
// to the peer card once per layer; each expert's rows cross back into the main card's row block. One persistent worker
// thread queues the peer-side work so run() returns without blocking on the GPU; join() orders the main stream behind
// the peer's row copies.
//
// Every buffer is double-buffered with explicit events: the blob staging ring (copy_st_ writes, the consumer reads),
// the dequant ring (dq_st_ writes, comp_st_ reads), the output ring (comp_st_ writes, out_st_ copies back) and the
// fused-plan and token-index staging (host writes, streams read) - no in-flight staging is ever overwritten.
#include "models/hy4flash/stq_peer_prefill.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::hy4flash {
namespace {

using basalt::core::OnDevice;

constexpr int kFusedRows = 24;    // experts with at most this many rows run fused exl3_expert_grouped
constexpr int64_t kChunkCandidates[4] = {2048, 1024, 512, 256};
constexpr uint64_t kSlackBytes = 64ull << 20;   // headroom for streams, events and driver overhead

// The fused plan the grouped kernel reads: one group of rows over one blob, its entries writing contiguously.
struct alignas(32) FusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

constexpr size_t kFusedPlanBytes = 2 * sizeof(FusedPlan);

// The exact device footprint one chunk_rows configuration costs on the peer card (clamped to max_rows): every buffer
// open() allocates there. The pinned host staging is host RAM, not peer VRAM, and does not count here.
uint64_t footprint(const StqPeerPrefill::Dims& d, int64_t chunk_rows) {
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, std::max<int64_t>(d.max_rows, 1)));
    const int64_t n = d.n_embd, ff = d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * (uint64_t) n * 4;                                  // d_x_
    b += (uint64_t) d.max_rows * 4;                                                   // d_tok_
    b += (uint64_t) cr * 4;                                                           // d_ident_
    b += (uint64_t) cr * (uint64_t) n * 2;                                            // d_xq1_
    b += (uint64_t) cr * (uint64_t) ff * 2;                                           // d_xq2_
    b += (uint64_t) cr * 2 * (uint64_t) ff * 4;                                       // d_gu_
    b += 2 * (uint64_t) d.max_blob_bytes;                                             // d_blob_[2]
    b += 2 * 2 * (uint64_t) ff * (uint64_t) n * 2;                                    // dq_gu_[2]
    b += 2 * (uint64_t) n * (uint64_t) ff * 2;                                        // dq_dn_[2]
    b += 2 * (uint64_t) cr * (uint64_t) n * 4;                                        // d_out_[2]
    b += (uint64_t) basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff);    // d_fused_scr_
    b += kFusedPlanBytes;                                                             // d_fused_plan_[2]
    return b;
}

}  // namespace

struct StqPeerPrefill::Impl {
    StqPeerPrefill::Dims d{};
    bool open_ = false;
    int64_t chunk_rows_ = 0;
    int main_device = 0, peer_device = 0;

    cudaStream_t copy_st_ = nullptr, dq_st_ = nullptr, comp_st_ = nullptr, out_st_ = nullptr;
    cublasHandle_t blas_ = nullptr;

    float* d_x_ = nullptr;
    int32_t *d_tok_ = nullptr, *d_ident_ = nullptr;
    uint16_t *d_xq1_ = nullptr, *d_xq2_ = nullptr;
    float *d_gu_ = nullptr, *d_out_[2] = {nullptr, nullptr};
    uint8_t* d_blob_[2] = {nullptr, nullptr};
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    void* d_fused_scr_ = nullptr;
    FusedPlan* d_fused_plan_ = nullptr;
    FusedPlan* h_fused_plan_[2] = {nullptr, nullptr};   // pinned
    int32_t* h_tok_[2] = {nullptr, nullptr};           // pinned

    cudaEvent_t x_ready_ev_ = nullptr, x_free_ev_ = nullptr, x_on_peer_ev_ = nullptr, layer_done_ev_ = nullptr;
    cudaEvent_t tok_safe_ev_[2] = {nullptr, nullptr};
    cudaEvent_t plan_safe_ev_[2] = {nullptr, nullptr};
    cudaEvent_t blob_free_ev_[2] = {nullptr, nullptr}, blob_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t dq_free_ev_[2] = {nullptr, nullptr}, dq_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t out_free_ev_[2] = {nullptr, nullptr}, out_ready_ev_[2] = {nullptr, nullptr};

    // the persistent worker thread and the one layer in flight
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_ = false, in_flight_ = false;
    std::string worker_err_;   // sticky until close(): the first failure is the root cause
    uint64_t tok_seq_ = 0, fused_seq_ = 0, blob_seq_ = 0, dq_seq_ = 0, out_seq_ = 0;
    bool tok_used_[2] = {false, false}, fused_used_[2] = {false, false};

    struct Job {
        const float* x_main = nullptr;
        const uint16_t* x_f16_main = nullptr;
        bool use_f16_x = false;
        float* dst_main = nullptr;
        void* main_stream = nullptr;
        int n_tokens = 0;
        float swiglu_limit = 0;
        int tok_slot = 0;
        int64_t tok_rows = 0;
        std::vector<StqPeerPrefill::Expert> experts;   // run() copies the caller's vector in synchronously
    };
    Job job_;

    std::vector<void*> dev_, pin_;   // every allocation, for a leak-free cleanup

    template <class P>
    bool dv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }
    template <class P>
    bool pv(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pin_.push_back(v);
        p = (P*) v;
        return true;
    }

    bool ck(cudaError_t e, const char* what) {
        if (e != cudaSuccess) {
            if (worker_err_.empty())
                worker_err_ = std::string("hy4flash: stq peer prefill: ") + what + ": " + cudaGetErrorString(e);
            return false;
        }
        return true;
    }
    void failc(const char* what) {
        if (worker_err_.empty()) worker_err_ = std::string("hy4flash: stq peer prefill: ") + what;
    }

    bool open(const StqPeerPrefill::Dims& dims, std::string& err) {
        if (open_) {
            err = "hy4flash: stq peer prefill: already open";
            return false;
        }
        d = dims;
        main_device = d.main_device;
        peer_device = d.peer_device;
        if (d.n_embd <= 0 || d.n_ff <= 0 || d.max_tokens <= 0 || d.max_rows <= 0) {
            err = "hy4flash: stq peer prefill: invalid dimensions";
            return false;
        }
        if (main_device == peer_device) {
            err = "hy4flash: stq peer prefill: main and peer device are the same";
            return false;
        }
        int peer_major = 0;
        if (cudaDeviceGetAttribute(&peer_major, cudaDevAttrComputeCapabilityMajor, peer_device) != cudaSuccess ||
            peer_major < 12) {
            err = "hy4flash: stq peer prefill: peer card requires sm_120+ (hy4flash ops kernels)";
            return false;
        }
        size_t free_b = 0, total_b = 0;
        {
            OnDevice od(peer_device);
            if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
                err = "hy4flash: stq peer prefill: gpu_mem_info failed on the peer card";
                return false;
            }
        }
        // the largest chunk whose buffers fit in the peer's free VRAM beside its reserve
        const uint64_t avail = free_b > d.peer_reserve_bytes ? free_b - d.peer_reserve_bytes : 0;
        int64_t picked = 0;
        for (const int64_t c : kChunkCandidates) {
            const uint64_t need = footprint(d, c);
            if (need + kSlackBytes <= avail) {
                picked = c;
                break;
            }
        }
        if (picked == 0) {
            err = "hy4flash: stq peer prefill: not enough free VRAM on the peer card";
            return false;
        }
        chunk_rows_ = std::min<int64_t>(picked, d.max_rows);

        // Peer access is opportunistic: where the cards reach each other's memory the copies cross the link directly,
        // elsewhere the runtime stages them through host memory.
        auto p2p = [&](int from, int to) {
            int can = 0;
            OnDevice od(from);
            if (cudaDeviceCanAccessPeer(&can, from, to) == cudaSuccess && can) {
                const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
                if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
            }
            cudaGetLastError();   // clear any stale error state
        };
        p2p(peer_device, main_device);
        p2p(main_device, peer_device);

        OnDevice od(peer_device);
        const int64_t n = d.n_embd, ff = d.n_ff, cr = chunk_rows_;
        bool ok = dv(d_x_, (size_t) d.max_tokens * (size_t) n * 4) &&
                  dv(d_tok_, (size_t) d.max_rows * 4) && dv(d_ident_, (size_t) cr * 4) &&
                  dv(d_xq1_, (size_t) cr * (size_t) n * 2) && dv(d_xq2_, (size_t) cr * (size_t) ff * 2) &&
                  dv(d_gu_, (size_t) cr * 2 * (size_t) ff * 4) &&
                  (d.max_blob_bytes == 0 || (dv(d_blob_[0], d.max_blob_bytes) && dv(d_blob_[1], d.max_blob_bytes))) &&
                  dv(dq_gu_[0], 2 * (size_t) ff * (size_t) n * 2) && dv(dq_gu_[1], 2 * (size_t) ff * (size_t) n * 2) &&
                  dv(dq_dn_[0], (size_t) n * (size_t) ff * 2) && dv(dq_dn_[1], (size_t) n * (size_t) ff * 2) &&
                  dv(d_out_[0], (size_t) cr * (size_t) n * 4) && dv(d_out_[1], (size_t) cr * (size_t) n * 4) &&
                  dv(d_fused_scr_, basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff)) &&
                  dv(d_fused_plan_, kFusedPlanBytes) && pv(h_fused_plan_[0], sizeof(FusedPlan)) &&
                  pv(h_fused_plan_[1], sizeof(FusedPlan)) && pv(h_tok_[0], (size_t) d.max_rows * 4) &&
                  pv(h_tok_[1], (size_t) d.max_rows * 4);
        if (ok) {
            // the fused plan's entries write contiguously: the destination rows are 0 .. chunk_rows - 1
            std::vector<int32_t> ident((size_t) cr);
            for (int64_t i = 0; i < cr; ++i) ident[(size_t) i] = (int32_t) i;
            ok = cudaMemcpy(d_ident_, ident.data(), (size_t) cr * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (ok) {
            ok = cudaStreamCreateWithFlags(&copy_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&comp_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&out_st_, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (ok) {
            cudaEvent_t* evs[] = {&x_free_ev_, &x_on_peer_ev_, &layer_done_ev_, &tok_safe_ev_[0], &tok_safe_ev_[1],
                                  &plan_safe_ev_[0], &plan_safe_ev_[1], &blob_free_ev_[0], &blob_free_ev_[1],
                                  &blob_ready_ev_[0], &blob_ready_ev_[1], &dq_free_ev_[0], &dq_free_ev_[1],
                                  &dq_ready_ev_[0], &dq_ready_ev_[1], &out_free_ev_[0], &out_free_ev_[1],
                                  &out_ready_ev_[0], &out_ready_ev_[1]};
            for (cudaEvent_t* e : evs) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) {
            OnDevice main_od(main_device);
            ok = cudaEventCreateWithFlags(&x_ready_ev_, cudaEventDisableTiming) == cudaSuccess;
        }
        if (ok) ok = cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
        if (!ok) {
            destroy_all();
            err = "hy4flash: stq peer prefill: peer-card allocation failed";
            return false;
        }
        stop_ = false;
        in_flight_ = false;
        worker_err_.clear();
        tok_seq_ = fused_seq_ = blob_seq_ = dq_seq_ = out_seq_ = 0;
        tok_used_[0] = tok_used_[1] = fused_used_[0] = fused_used_[1] = false;
        try {
            worker = std::thread([this] { worker_loop(); });
        } catch (...) {
            destroy_all();
            err = "hy4flash: stq peer prefill: worker thread failed to start";
            return false;
        }
        open_ = true;
        return true;
    }

    void close() {
        if (!open_) return;
        {
            std::unique_lock<std::mutex> lk(mu);
            stop_ = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
        destroy_all();
        open_ = false;
    }

    void destroy_all() {
        OnDevice od(peer_device);
        if (copy_st_) cudaStreamSynchronize(copy_st_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
        if (comp_st_) cudaStreamSynchronize(comp_st_);
        if (out_st_) cudaStreamSynchronize(out_st_);
        if (x_ready_ev_) {
            OnDevice main_od(main_device);
            cudaEventDestroy(x_ready_ev_);
            x_ready_ev_ = nullptr;
        }
        cudaEvent_t evs[] = {x_free_ev_, x_on_peer_ev_, layer_done_ev_, tok_safe_ev_[0], tok_safe_ev_[1],
                             plan_safe_ev_[0], plan_safe_ev_[1], blob_free_ev_[0], blob_free_ev_[1], blob_ready_ev_[0],
                             blob_ready_ev_[1], dq_free_ev_[0], dq_free_ev_[1], dq_ready_ev_[0], dq_ready_ev_[1],
                             out_free_ev_[0], out_free_ev_[1], out_ready_ev_[0], out_ready_ev_[1]};
        for (cudaEvent_t e : evs)
            if (e) cudaEventDestroy(e);
        x_free_ev_ = x_on_peer_ev_ = layer_done_ev_ = nullptr;
        for (cudaEvent_t& e : tok_safe_ev_) e = nullptr;
        for (cudaEvent_t& e : plan_safe_ev_) e = nullptr;
        for (cudaEvent_t& e : blob_free_ev_) e = nullptr;
        for (cudaEvent_t& e : blob_ready_ev_) e = nullptr;
        for (cudaEvent_t& e : dq_free_ev_) e = nullptr;
        for (cudaEvent_t& e : dq_ready_ev_) e = nullptr;
        for (cudaEvent_t& e : out_free_ev_) e = nullptr;
        for (cudaEvent_t& e : out_ready_ev_) e = nullptr;
        if (copy_st_) cudaStreamDestroy(copy_st_);
        if (dq_st_) cudaStreamDestroy(dq_st_);
        if (comp_st_) cudaStreamDestroy(comp_st_);
        if (out_st_) cudaStreamDestroy(out_st_);
        copy_st_ = dq_st_ = comp_st_ = out_st_ = nullptr;
        if (blas_) cublasDestroy(blas_);
        blas_ = nullptr;
        for (void* p : dev_) cudaFree(p);
        for (void* p : pin_) cudaFreeHost(p);
        dev_.clear();
        pin_.clear();
        d_x_ = nullptr;
        d_tok_ = d_ident_ = nullptr;
        d_xq1_ = d_xq2_ = nullptr;
        d_gu_ = nullptr;
        d_out_[0] = d_out_[1] = nullptr;
        d_blob_[0] = d_blob_[1] = nullptr;
        dq_gu_[0] = dq_gu_[1] = nullptr;
        dq_dn_[0] = dq_dn_[1] = nullptr;
        d_fused_scr_ = nullptr;
        d_fused_plan_ = nullptr;
        h_fused_plan_[0] = h_fused_plan_[1] = nullptr;
        h_tok_[0] = h_tok_[1] = nullptr;
        job_ = Job();
        stop_ = in_flight_ = false;
        tok_used_[0] = tok_used_[1] = fused_used_[0] = fused_used_[1] = false;
        worker_err_.clear();
    }

    void worker_loop() {
        // worker thread: the peer card is current (OnDevice at the thread's start)
        OnDevice od(peer_device);
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop_ || in_flight_; });
                if (stop_) break;
                job = job_;
            }
            queue_layer(job);
            {
                std::unique_lock<std::mutex> lk(mu);
                in_flight_ = false;
            }
            cv.notify_one();
        }
    }

    // One expert with at most kFusedRows rows: the fused grouped kernel over the compressed blob, its rows landing
    // contiguously in d_out_[ob][0 .. n), then one D2Main copy of the block.
    bool queue_fused(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off) {
        const int n = d.n_embd;
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
            // a pinned blob crosses to VRAM once; the fused kernel never reads host memory
            if (d.max_blob_bytes == 0 || e.ebytes > d.max_blob_bytes) {
                failc("expert blob exceeds the staged blob size");
                return false;
            }
            const int b = (int) (blob_seq_++ & 1);
            blob_slot = b;
            if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[b], 0), "wait blob_free")) return false;
            if (!ck(cudaMemcpyAsync(d_blob_[b], e.blob, (size_t) e.ebytes, cudaMemcpyHostToDevice, copy_st_),
                    "stage blob"))
                return false;
            if (!ck(cudaEventRecord(blob_ready_ev_[b], copy_st_), "record blob_ready")) return false;
            blob_dev = d_blob_[b];
        }
        // one double-buffered plan slot per expert: never refill a slot the products have not consumed
        const int b = (int) (fused_seq_++ & 1);
        if (fused_used_[b] && !ck(cudaEventSynchronize(plan_safe_ev_[b]), "wait plan_safe")) return false;
        fused_used_[b] = true;
        FusedPlan& hp = *h_fused_plan_[b];
        hp.ptr = (unsigned long long) blob_dev;
        hp.start[0] = 0;
        hp.start[1] = e.n;
        hp.ng = 1;
        if (!ck(cudaMemcpyAsync(d_fused_plan_ + b, h_fused_plan_[b], sizeof(FusedPlan), cudaMemcpyHostToDevice,
                                comp_st_),
                "upload fused plan"))
            return false;
        const int ob = (int) (out_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(comp_st_, blob_ready_ev_[blob_slot], 0), "comp wait blob"))
            return false;
        FusedPlan* const dp = d_fused_plan_ + b;
        basalt::kernels::exl3_expert_grouped(e.L, &dp->ptr, dp->start, &dp->ng, d_ident_, d_tok_ + tok_off, 1, e.n,
                                             d_x_, d_fused_scr_, d_out_[ob], comp_st_, 1, job.swiglu_limit);
        if (!ck(cudaEventRecord(plan_safe_ev_[b], comp_st_), "record plan_safe")) return false;
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], comp_st_), "record blob_free"))
            return false;
        if (!ck(cudaEventRecord(out_ready_ev_[ob], comp_st_), "record out_ready")) return false;
        if (!ck(cudaStreamWaitEvent(out_st_, out_ready_ev_[ob], 0), "out wait ready")) return false;
        if (!ck(cudaMemcpyPeerAsync(job.dst_main + (size_t) e.out_off * (size_t) n, main_device, d_out_[ob],
                                    peer_device, (size_t) e.n * (size_t) n * sizeof(float), out_st_),
                "copy rows to main"))
            return false;
        if (!ck(cudaEventRecord(out_free_ev_[ob], out_st_), "record out_free")) return false;
        return true;
    }

    // One expert with more than kFusedRows rows: FP16 dequant on dq_st_, clamped-SwiGLU GEMMs on comp_st_ in row
    // chunks, each chunk's rows copied back on out_st_ right behind its products.
    bool queue_large(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const float one = 1.0f, zero = 0.0f;
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
            // the blob crosses over the peer's link once, or is read in place when it already lives on the peer card
            if (d.max_blob_bytes == 0 || e.ebytes > d.max_blob_bytes) {
                failc("expert blob exceeds the staged blob size");
                return false;
            }
            const int b = (int) (blob_seq_++ & 1);
            blob_slot = b;
            if (!ck(cudaStreamWaitEvent(copy_st_, blob_free_ev_[b], 0), "wait blob_free")) return false;
            if (!ck(cudaMemcpyAsync(d_blob_[b], e.blob, (size_t) e.ebytes, cudaMemcpyHostToDevice, copy_st_),
                    "stage blob"))
                return false;
            if (!ck(cudaEventRecord(blob_ready_ev_[b], copy_st_), "record blob_ready")) return false;
            blob_dev = d_blob_[b];
        }
        const int dq = (int) (dq_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(dq_st_, dq_free_ev_[dq], 0), "wait dq_free")) return false;
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(dq_st_, blob_ready_ev_[blob_slot], 0), "dq wait blob"))
            return false;
        basalt::kernels::exl3_dequant_gu_f16(e.L, blob_dev, dq_gu_[dq], dq_st_);
        basalt::kernels::exl3_dequant_down_f16(e.L, blob_dev, dq_dn_[dq], dq_st_);
        if (!ck(cudaEventRecord(dq_ready_ev_[dq], dq_st_), "record dq_ready")) return false;
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], dq_st_), "record blob_free"))
            return false;

        if (!ck(cudaStreamWaitEvent(comp_st_, dq_ready_ev_[dq], 0), "comp wait dq")) return false;
        for (int64_t r0 = 0; r0 < e.n; r0 += chunk_rows_) {
            const int nc = (int) std::min<int64_t>(chunk_rows_, e.n - r0);
            const int ob = (int) (out_seq_++ & 1);
            if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
            if (job.use_f16_x)
                gather_f16_to_f16((const uint16_t*) d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            else
                gather_f32_to_f16(d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[dq], CUDA_R_16F, n, d_xq1_,
                             CUDA_R_16F, n, &zero, d_gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                failc("gate/up GEMM");
                return false;
            }
            swiglu_interleaved_clamped_f16(d_gu_, d_xq2_, nc, ff, job.swiglu_limit, comp_st_);
            if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[dq], CUDA_R_16F, ff, d_xq2_,
                             CUDA_R_16F, ff, &zero, d_out_[ob], CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                failc("down GEMM");
                return false;
            }
            if (!ck(cudaEventRecord(out_ready_ev_[ob], comp_st_), "record out_ready")) return false;
            if (!ck(cudaStreamWaitEvent(out_st_, out_ready_ev_[ob], 0), "out wait ready")) return false;
            if (!ck(cudaMemcpyPeerAsync(job.dst_main + (size_t) (e.out_off + r0) * (size_t) n, main_device, d_out_[ob],
                                        peer_device, (size_t) nc * (size_t) n * sizeof(float), out_st_),
                    "copy rows to main"))
                return false;
            if (!ck(cudaEventRecord(out_free_ev_[ob], out_st_), "record out_free")) return false;
        }
        // the activations are free once the products have run; the peer's row copies complete the layer
        if (!ck(cudaEventRecord(dq_free_ev_[dq], comp_st_), "record dq_free")) return false;
        return true;
    }

    void queue_layer(const Job& job) {
        const int n = d.n_embd;
        if (!ck(cudaStreamWaitEvent(copy_st_, x_ready_ev_, 0), "wait x_ready")) return;
        if (!ck(cudaStreamWaitEvent(copy_st_, x_free_ev_, 0), "wait x_free")) return;
        if (job.use_f16_x) {
            if (!ck(cudaMemcpyPeerAsync(d_x_, peer_device, job.x_f16_main, main_device,
                                        (size_t) job.n_tokens * (size_t) n * sizeof(uint16_t), copy_st_),
                    "copy x_f16 to peer"))
                return;
        } else {
            if (!ck(cudaMemcpyPeerAsync(d_x_, peer_device, job.x_main, main_device,
                                        (size_t) job.n_tokens * (size_t) n * sizeof(float), copy_st_),
                    "copy x to peer"))
                return;
        }
        if (!ck(cudaMemcpyAsync(d_tok_, h_tok_[job.tok_slot], (size_t) job.tok_rows * 4, cudaMemcpyHostToDevice,
                                copy_st_),
                "upload tok"))
            return;
        if (!ck(cudaEventRecord(x_on_peer_ev_, copy_st_), "record x_on_peer")) return;
        if (!ck(cudaEventRecord(tok_safe_ev_[job.tok_slot], copy_st_), "record tok_safe")) return;
        if (!ck(cudaStreamWaitEvent(comp_st_, x_on_peer_ev_, 0), "comp wait x_on_peer")) return;
        if (cublasSetStream(blas_, comp_st_) != CUBLAS_STATUS_SUCCESS) {
            failc("cublasSetStream");
            return;
        }
        int64_t tok_off = 0;
        for (const StqPeerPrefill::Expert& e : job.experts) {
            const bool ok = e.n <= kFusedRows ? queue_fused(e, job, tok_off) : queue_large(e, job, tok_off);
            if (!ok) return;
            tok_off += e.n;
        }
        if (!ck(cudaEventRecord(x_free_ev_, comp_st_), "record x_free")) return;
        if (!ck(cudaEventRecord(layer_done_ev_, out_st_), "record layer_done")) return;
    }
};

StqPeerPrefill::StqPeerPrefill() : m_(new Impl) {}

StqPeerPrefill::~StqPeerPrefill() {
    if (m_) {
        m_->close();
        delete m_;
        m_ = nullptr;
    }
}

bool StqPeerPrefill::is_open() const { return m_ && m_->open_; }

bool StqPeerPrefill::open(const Dims& d, std::string& err) { return m_->open(d, err); }

void StqPeerPrefill::close() { m_->close(); }

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float swiglu_limit,
                         const std::vector<Expert>& experts, float* dst_main, void* main_stream, std::string& err,
                         const uint16_t* x_f16_main) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "hy4flash: stq peer prefill: not open";
        return false;
    }
    if (experts.empty()) return true;   // nothing for the peer to do this layer
    if (n_tokens <= 0 || (int64_t) n_tokens > m->d.max_tokens) {
        err = "hy4flash: stq peer prefill: token count outside the chunk cap";
        return false;
    }
    int64_t total = 0;
    for (const Expert& e : experts) {
        if (e.n <= 0 || e.blob == nullptr || e.tok == nullptr || e.out_off < 0) {
            err = "hy4flash: stq peer prefill: invalid expert";
            return false;
        }
        total += e.n;
    }
    if (total > m->d.max_rows) {
        err = "hy4flash: stq peer prefill: layer rows exceed the peer's row budget";
        return false;
    }
    std::unique_lock<std::mutex> lk(m->mu);
    m->cv.wait(lk, [&] { return !m->in_flight_ || m->stop_; });
    if (m->stop_) {
        err = "hy4flash: stq peer prefill: closed while a layer was queued";
        return false;
    }
    if (!m->worker_err_.empty()) {
        err = m->worker_err_;
        return false;
    }
    {
        OnDevice od(m->main_device);
        if (cudaEventRecord(m->x_ready_ev_, (cudaStream_t) main_stream) != cudaSuccess) {
            err = "hy4flash: stq peer prefill: recording x_ready failed";
            return false;
        }
    }
    const int slot = (int) (m->tok_seq_++ & 1);
    // the previous layer using this slot must have crossed its token copy
    if (m->tok_used_[slot] && cudaEventSynchronize(m->tok_safe_ev_[slot]) != cudaSuccess) {
        err = "hy4flash: stq peer prefill: waiting for the token slot failed";
        return false;
    }
    m->tok_used_[slot] = true;
    int32_t* const ht = m->h_tok_[slot];
    int64_t off = 0;
    for (const Expert& e : experts) {
        for (int i = 0; i < e.n; ++i) {
            const int32_t t = e.tok[i];
            if (t < 0 || t >= n_tokens) {
                err = "hy4flash: stq peer prefill: token index outside the chunk";
                return false;
            }
            ht[off + (size_t) i] = t;
        }
        off += e.n;
    }
    bool any_fused = false;
    for (const Expert& e : experts) {
        if (e.n <= kFusedRows) {
            any_fused = true;
            break;
        }
    }
    m->job_.x_main = x_main;
    m->job_.x_f16_main = x_f16_main;
    m->job_.use_f16_x = (x_f16_main != nullptr && !any_fused);
    m->job_.dst_main = dst_main;
    m->job_.main_stream = main_stream;
    m->job_.n_tokens = n_tokens;
    m->job_.swiglu_limit = swiglu_limit;
    m->job_.tok_slot = slot;
    m->job_.tok_rows = total;
    m->job_.experts = experts;   // the synchronous copy: the caller may destroy its vector right away
    m->in_flight_ = true;
    lk.unlock();
    m->cv.notify_one();
    return true;
}

bool StqPeerPrefill::join(void* main_stream, std::string& err) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "hy4flash: stq peer prefill: not open";
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(m->mu);
        m->cv.wait(lk, [&] { return !m->in_flight_; });
        if (!m->worker_err_.empty()) {
            err = m->worker_err_;
            return false;
        }
    }
    OnDevice od(m->main_device);
    const cudaError_t e = cudaStreamWaitEvent((cudaStream_t) main_stream, m->layer_done_ev_, 0);
    if (e != cudaSuccess) {
        err = std::string("hy4flash: stq peer prefill: ordering the main stream failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
