// src/models/hy4flash/stq_peer_prefill.cpp - one STQ/EXL3 layer's routed experts on the second card beside the main
// card (--gpu-mode peer), with the existing CUDA kernels only: small peer-resident experts (<= kFusedRows rows) batch
// into grouped v8 launches (exl3_expert_grouped_v8) with single-expert exl3_expert_grouped fallback, large experts
// dequantize to FP16 and run cuBLAS GEMMs + swiglu_interleaved_clamped_f16, matching the single-card prompt path.
// Outputs stay in FP32 through the weighted sum on the main card. When direct P2P access is
// unavailable (e.g. consumer PHB hosts), transfers run asynchronously through double-buffered pinned host staging.
// Lightweight same-device timing events feed StqPeerTuner to self-balance main vs. peer across arbitrary hardware.
#include "models/hy4flash/stq_peer_prefill.hpp"

#include "models/hy4flash/stq_gemm_lt.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/prefill/moe_stq.hpp"
#include "basalt/models/hy4flash/kernels.hpp"

#include <cublasLt.h>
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

constexpr int kFusedRows = 24;          // experts with at most this many rows use fused/grouped v8 kernels
constexpr int64_t kChunkCandidates[4] = {2048, 1024, 512, 256};
constexpr uint64_t kSlackBytes = 64ull << 20;   // headroom for streams, events and driver overhead
constexpr size_t kFusedPlanCap = 512;           // max single-expert fused plans per layer before ring wrap
constexpr size_t kFusedPlanRings = 4;           // multi-layer parity ring so worker never stalls on comp_st_
constexpr size_t kMaxV8Words = 4096;            // words per grouped v8 plan ring (covers 2x 256-group batches)
constexpr int kMaxV8Buckets = basalt::kernels::cpu::kExl3MaxRateBuckets;  // matches main GPU Phase 1
constexpr int kMaxV8Groups = 256;               // max experts per grouped v8 launch (matches main GPU Phase 1)

// The fused plan the single-expert grouped kernel reads: one group of rows over one blob, writing contiguously.
struct alignas(32) FusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

constexpr size_t kFusedPlanBytes = kFusedPlanRings * kFusedPlanCap * sizeof(FusedPlan);
constexpr size_t kV8PlanBytes = kFusedPlanRings * kMaxV8Words * sizeof(uint32_t);

// Largest grouped v8 batch row count whose scratch fits inside `gu_bytes` (capped to `cr`).
int64_t v8_max_rows_for(int64_t cr, int64_t n, int64_t ff) {
    const size_t gu_bytes = (size_t) cr * 2 * (size_t) ff * sizeof(float);
    int64_t lo = 0, hi = cr;
    while (lo < hi) {
        const int64_t mid = lo + (hi - lo + 1) / 2;
        if (basalt::kernels::exl3_expert_scratch_bytes(mid, n, ff) <= gu_bytes)
            lo = mid;
        else
            hi = mid - 1;
    }
    return lo;
}

// The exact device footprint one chunk_rows configuration costs on the peer card (clamped to max_rows): every buffer
// open() allocates there. The pinned host staging is host RAM, not peer VRAM, and does not count here.
uint64_t footprint(const StqPeerPrefill::Dims& d, int64_t chunk_rows) {
    const int64_t cr = std::max<int64_t>(1, std::min<int64_t>(chunk_rows, std::max<int64_t>(d.max_rows, 1)));
    const int64_t n = d.n_embd, ff = d.n_ff;
    uint64_t b = 0;
    b += (uint64_t) d.max_tokens * (uint64_t) n * 4;                                  // d_x_
    b += (uint64_t) d.max_rows * 4;                                                   // d_tok_
    b += 2 * (uint64_t) d.max_blob_bytes;                                             // d_blob_[2]
    b += 2 * (uint64_t) cr * (uint64_t) n * 4;                                        // d_out_[2]
    if (d.pair1_only && (n % 128) == 0 && (ff % 128) == 0) {
        const int64_t cap = std::min<int64_t>(cr, 1024);
        b += (uint64_t) d.max_tokens * (uint64_t) n * 2;                              // d_x_f16_
        b += (uint64_t) basalt::prefill::stq::scratch_bytes(cap, 32, n, ff);          // d_pair1_scr_
        return b;
    }
    b += (uint64_t) cr * 4;                                                           // d_ident_
    b += (uint64_t) cr * (uint64_t) n * 2;                                            // d_xq1_
    b += (uint64_t) cr * (uint64_t) ff * 2;                                           // d_xq2_
    b += (uint64_t) cr * 2 * (uint64_t) ff * 4;                                       // d_gu_
    b += 2 * 2 * (uint64_t) ff * (uint64_t) n * 2;                                    // dq_gu_[2]
    b += 2 * (uint64_t) n * (uint64_t) ff * 2;                                        // dq_dn_[2]
    b += (uint64_t) basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff);    // d_fused_scr_
    b += kFusedPlanBytes;                                                             // d_fused_plan_
    b += kV8PlanBytes;                                                                // d_v8_plan_
    if (d.reduce_on_peer)
        b += (uint64_t) d.max_tokens * ((uint64_t) n + (uint64_t) d.n_used) * 4 + (uint64_t) d.max_rows * 4;
    return b;
}

}  // namespace

struct StqPeerPrefill::Impl {
    StqPeerPrefill::Dims d{};
    bool open_ = false;
    bool has_p2p_ = false;
    bool reduce_on_peer_ = false;
    bool acc_used_ = false;
    int64_t chunk_rows_ = 0;
    int64_t v8_max_rows_ = 0;
    int64_t stq_cap_rows_ = 0;
    int stq_max_group_ = 0;
    int main_device = 0, peer_device = 0;
    StqPeerTuner tuner_{true};

    cudaStream_t copy_st_ = nullptr, dq_st_ = nullptr, comp_st_ = nullptr, out_st_ = nullptr;
    cudaStream_t main_tx_st_ = nullptr, main_rx_st_ = nullptr;   // on main_device when !has_p2p_
    cublasLtHandle_t lt_ = nullptr;

    float* d_x_ = nullptr;
    uint16_t* d_x_f16_ = nullptr;
    void* d_pair1_scr_ = nullptr;
    int32_t *d_tok_ = nullptr, *d_ident_ = nullptr;
    uint16_t *d_xq1_ = nullptr, *d_xq2_ = nullptr;
    float *d_gu_ = nullptr, *d_out_[2] = {nullptr, nullptr};
    float *d_acc_ = nullptr, *d_rw_ = nullptr;
    int32_t *d_pair_ = nullptr, *h_pair_[2] = {nullptr, nullptr};
    uint8_t* d_blob_[2] = {nullptr, nullptr};
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    void* d_fused_scr_ = nullptr;
    FusedPlan* d_fused_plan_ = nullptr;
    FusedPlan* h_fused_plan_[kFusedPlanRings] = {};   // pinned, each kFusedPlanCap entries
    uint32_t* d_v8_plan_ = nullptr;
    uint32_t* h_v8_plan_[kFusedPlanRings] = {};       // pinned, each kMaxV8Words entries
    int32_t* h_tok_[2] = {nullptr, nullptr};          // pinned
    uint8_t* h_x_bounce_ = nullptr;                   // pinned, !has_p2p_
    uint8_t* h_out_bounce_[2] = {nullptr, nullptr};   // pinned, !has_p2p_

    cudaEvent_t x_ready_ev_ = nullptr, x_free_ev_ = nullptr, x_on_peer_ev_ = nullptr, layer_done_ev_ = nullptr;
    cudaEvent_t x_host_ready_ev_ = nullptr, x_host_free_ev_ = nullptr, main_layer_done_ev_ = nullptr;
    cudaEvent_t out_host_ready_ev_[2] = {nullptr, nullptr}, out_bounce_free_ev_[2] = {nullptr, nullptr};
    cudaEvent_t tok_safe_ev_[2] = {nullptr, nullptr};
    cudaEvent_t plan_safe_ev_[kFusedPlanRings] = {};
    cudaEvent_t blob_free_ev_[2] = {nullptr, nullptr}, blob_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t dq_free_ev_[2] = {nullptr, nullptr}, dq_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t out_free_ev_[2] = {nullptr, nullptr}, out_ready_ev_[2] = {nullptr, nullptr};
    cudaEvent_t acc_ready_ev_ = nullptr, acc_copied_ev_ = nullptr;
    // Timing-enabled events for StqPeerTuner (same-device pairs: main on main_device, peer on peer_device if has_p2p_
    // else main_device).
    cudaEvent_t main_t0_ev_[2] = {nullptr, nullptr}, main_t1_ev_[2] = {nullptr, nullptr};
    cudaEvent_t peer_t0_ev_[2] = {nullptr, nullptr}, peer_t1_ev_[2] = {nullptr, nullptr};
    bool timed_[2] = {false, false};
    int last_slot_ = 0;

    // the persistent worker thread and the one layer in flight
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    bool stop_ = false, in_flight_ = false;
    std::string worker_err_;   // sticky until close(): the first failure is the root cause
    uint64_t tok_seq_ = 0, plan_ring_seq_ = 0, blob_seq_ = 0, dq_seq_ = 0, out_seq_ = 0;
    bool tok_used_[2] = {false, false};
    bool plan_used_[kFusedPlanRings] = {};

    struct Job {
        const float* x_main = nullptr;
        const uint16_t* x_f16_main = nullptr;
        const float* rw_main = nullptr;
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
        tuner_ = StqPeerTuner(d.tune);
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
        v8_max_rows_ = v8_max_rows_for(chunk_rows_, d.n_embd, d.n_ff);
        init_pair1_cap();

        has_p2p_ = StqPeerPrefill::direct_link(main_device, peer_device);
        reduce_on_peer_ = d.reduce_on_peer && has_p2p_;

        OnDevice od(peer_device);
        const int64_t n = d.n_embd, ff = d.n_ff, cr = chunk_rows_;
        const bool pair1_only = d.pair1_only && (n % 128) == 0 && (ff % 128) == 0;
        bool ok = dv(d_x_, (size_t) d.max_tokens * (size_t) n * 4) &&
                  dv(d_tok_, (size_t) d.max_rows * 4) &&
                  (d.max_blob_bytes == 0 || (dv(d_blob_[0], d.max_blob_bytes) && dv(d_blob_[1], d.max_blob_bytes))) &&
                  dv(d_out_[0], (size_t) cr * (size_t) n * 4) && dv(d_out_[1], (size_t) cr * (size_t) n * 4) &&
                  pv(h_tok_[0], (size_t) d.max_rows * 4) && pv(h_tok_[1], (size_t) d.max_rows * 4);
        if (ok && pair1_only) {
            ok = open_pair1_bufs(n, ff, cr);
        } else if (ok) {
            ok = dv(d_ident_, (size_t) cr * 4) && dv(d_xq1_, (size_t) cr * (size_t) n * 2) &&
                 dv(d_xq2_, (size_t) cr * (size_t) ff * 2) && dv(d_gu_, (size_t) cr * 2 * (size_t) ff * 4) &&
                 dv(dq_gu_[0], 2 * (size_t) ff * (size_t) n * 2) && dv(dq_gu_[1], 2 * (size_t) ff * (size_t) n * 2) &&
                 dv(dq_dn_[0], (size_t) n * (size_t) ff * 2) && dv(dq_dn_[1], (size_t) n * (size_t) ff * 2) &&
                 dv(d_fused_scr_, basalt::kernels::exl3_expert_scratch_bytes(kFusedRows, n, ff)) &&
                 dv(d_fused_plan_, kFusedPlanBytes) && dv(d_v8_plan_, kV8PlanBytes);
            for (size_t r = 0; ok && r < kFusedPlanRings; ++r)
                ok = pv(h_fused_plan_[r], kFusedPlanCap * sizeof(FusedPlan)) && pv(h_v8_plan_[r], kMaxV8Words * sizeof(uint32_t));
            if (ok) {
                std::vector<int32_t> ident((size_t) cr);
                for (int64_t i = 0; i < cr; ++i) ident[(size_t) i] = (int32_t) i;
                ok = cudaMemcpy(d_ident_, ident.data(), (size_t) cr * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (ok && reduce_on_peer_) {
                ok = dv(d_acc_, (size_t) d.max_tokens * (size_t) n * 4) &&
                     dv(d_rw_, (size_t) d.max_tokens * (size_t) d.n_used * 4) &&
                     dv(d_pair_, (size_t) d.max_rows * 4) &&
                     pv(h_pair_[0], (size_t) d.max_rows * 4) &&
                     pv(h_pair_[1], (size_t) d.max_rows * 4);
            }
        }
        if (ok && !has_p2p_) {
            ok = pv(h_x_bounce_, (size_t) d.max_tokens * (size_t) n * 4) &&
                 pv(h_out_bounce_[0], (size_t) cr * (size_t) n * 4) &&
                 pv(h_out_bounce_[1], (size_t) cr * (size_t) n * 4);
        }
        if (ok) {
            ok = cudaStreamCreateWithFlags(&copy_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&comp_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaStreamCreateWithFlags(&out_st_, cudaStreamNonBlocking) == cudaSuccess;
        }
        if (ok) {
            cudaEvent_t* evs[] = {&x_free_ev_, &x_on_peer_ev_, &layer_done_ev_, &x_host_free_ev_,
                                  &out_host_ready_ev_[0], &out_host_ready_ev_[1],
                                  &tok_safe_ev_[0], &tok_safe_ev_[1],
                                  &blob_free_ev_[0], &blob_free_ev_[1], &blob_ready_ev_[0], &blob_ready_ev_[1],
                                  &dq_free_ev_[0], &dq_free_ev_[1], &dq_ready_ev_[0], &dq_ready_ev_[1],
                                  &out_free_ev_[0], &out_free_ev_[1], &out_ready_ev_[0], &out_ready_ev_[1],
                                  &acc_ready_ev_, &acc_copied_ev_};
            for (cudaEvent_t* e : evs) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
            for (size_t r = 0; ok && r < kFusedPlanRings; ++r)
                ok = cudaEventCreateWithFlags(&plan_safe_ev_[r], cudaEventDisableTiming) == cudaSuccess;
            if (ok && has_p2p_ && d.tune) {
                for (int i = 0; ok && i < 2; ++i)
                    ok = cudaEventCreate(&peer_t0_ev_[i]) == cudaSuccess &&
                         cudaEventCreate(&peer_t1_ev_[i]) == cudaSuccess;
            }
        }
        if (ok) {
            OnDevice main_od(main_device);
            ok = cudaEventCreateWithFlags(&x_ready_ev_, cudaEventDisableTiming) == cudaSuccess;
            if (ok && d.tune) {
                for (int i = 0; ok && i < 2; ++i)
                    ok = cudaEventCreate(&main_t0_ev_[i]) == cudaSuccess &&
                         cudaEventCreate(&main_t1_ev_[i]) == cudaSuccess;
            }
            if (ok && !has_p2p_) {
                ok = cudaStreamCreateWithFlags(&main_tx_st_, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaStreamCreateWithFlags(&main_rx_st_, cudaStreamNonBlocking) == cudaSuccess &&
                     cudaEventCreateWithFlags(&x_host_ready_ev_, cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&out_bounce_free_ev_[0], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&out_bounce_free_ev_[1], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&main_layer_done_ev_, cudaEventDisableTiming) == cudaSuccess;
                if (ok && d.tune) {
                    for (int i = 0; ok && i < 2; ++i)
                        ok = cudaEventCreate(&peer_t0_ev_[i]) == cudaSuccess &&
                             cudaEventCreate(&peer_t1_ev_[i]) == cudaSuccess;
                }
            }
        }
        if (ok) ok = cublasLtCreate(&lt_) == CUBLAS_STATUS_SUCCESS;
        if (!ok) {
            destroy_all();
            err = "hy4flash: stq peer prefill: peer-card allocation failed";
            return false;
        }
        stop_ = false;
        in_flight_ = false;
        worker_err_.clear();
        tok_seq_ = plan_ring_seq_ = blob_seq_ = dq_seq_ = out_seq_ = 0;
        tok_used_[0] = tok_used_[1] = timed_[0] = timed_[1] = false;
        acc_used_ = false;
        last_slot_ = 0;
        for (bool& u : plan_used_) u = false;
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
        {
            OnDevice main_od(main_device);
            if (main_tx_st_) cudaStreamSynchronize(main_tx_st_);
            if (main_rx_st_) cudaStreamSynchronize(main_rx_st_);
        }
        OnDevice od(peer_device);
        if (copy_st_) cudaStreamSynchronize(copy_st_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
        if (comp_st_) cudaStreamSynchronize(comp_st_);
        if (out_st_) cudaStreamSynchronize(out_st_);
        {
            OnDevice main_od(main_device);
            for (cudaStream_t st : {main_tx_st_, main_rx_st_}) if (st) cudaStreamSynchronize(st);
            cudaEvent_t* mevs[] = {&x_ready_ev_, &x_host_ready_ev_, &out_bounce_free_ev_[0], &out_bounce_free_ev_[1],
                                   &main_layer_done_ev_, &main_t0_ev_[0], &main_t0_ev_[1], &main_t1_ev_[0], &main_t1_ev_[1]};
            for (cudaEvent_t* e : mevs) { if (*e) cudaEventDestroy(*e); *e = nullptr; }
            if (!has_p2p_) {
                for (cudaEvent_t* e : {&peer_t0_ev_[0], &peer_t0_ev_[1], &peer_t1_ev_[0], &peer_t1_ev_[1]}) {
                    if (*e) cudaEventDestroy(*e);
                    *e = nullptr;
                }
            }
            for (cudaStream_t* st : {&main_tx_st_, &main_rx_st_}) { if (*st) cudaStreamDestroy(*st); *st = nullptr; }
        }
        cudaEvent_t* evs[] = {&x_free_ev_, &x_on_peer_ev_, &layer_done_ev_, &x_host_free_ev_,
                              &out_host_ready_ev_[0], &out_host_ready_ev_[1], &tok_safe_ev_[0], &tok_safe_ev_[1],
                              &blob_free_ev_[0], &blob_free_ev_[1], &blob_ready_ev_[0], &blob_ready_ev_[1],
                              &dq_free_ev_[0], &dq_free_ev_[1], &dq_ready_ev_[0], &dq_ready_ev_[1],
                              &out_free_ev_[0], &out_free_ev_[1], &out_ready_ev_[0], &out_ready_ev_[1],
                              &acc_ready_ev_, &acc_copied_ev_,
                              &peer_t0_ev_[0], &peer_t0_ev_[1], &peer_t1_ev_[0], &peer_t1_ev_[1]};
        for (cudaEvent_t* e : evs) { if (*e) cudaEventDestroy(*e); *e = nullptr; }
        for (cudaEvent_t& e : plan_safe_ev_) { if (e) cudaEventDestroy(e); e = nullptr; }
        for (cudaStream_t* st : {&copy_st_, &dq_st_, &comp_st_, &out_st_}) {
            if (*st) cudaStreamDestroy(*st);
            *st = nullptr;
        }
        if (lt_) { cublasLtDestroy(lt_); lt_ = nullptr; }
        for (void* p : dev_) cudaFree(p);
        for (void* p : pin_) cudaFreeHost(p);
        dev_.clear();
        pin_.clear();
        d_x_ = nullptr;
        d_x_f16_ = nullptr;
        d_pair1_scr_ = nullptr;
        d_tok_ = d_ident_ = d_pair_ = nullptr;
        d_xq1_ = d_xq2_ = nullptr;
        d_gu_ = nullptr;
        d_acc_ = d_rw_ = nullptr;
        d_out_[0] = d_out_[1] = nullptr;
        d_blob_[0] = d_blob_[1] = nullptr;
        dq_gu_[0] = dq_gu_[1] = nullptr;
        dq_dn_[0] = dq_dn_[1] = nullptr;
        d_fused_scr_ = nullptr;
        d_fused_plan_ = nullptr;
        d_v8_plan_ = nullptr;
        h_tok_[0] = h_tok_[1] = h_pair_[0] = h_pair_[1] = nullptr;
        h_x_bounce_ = h_out_bounce_[0] = h_out_bounce_[1] = nullptr;
        for (FusedPlan*& hp : h_fused_plan_) hp = nullptr;
        for (uint32_t*& hp : h_v8_plan_) hp = nullptr;
        acc_used_ = false;
        job_ = Job();
        stop_ = in_flight_ = false;
        tok_used_[0] = tok_used_[1] = timed_[0] = timed_[1] = false;
        for (bool& u : plan_used_) u = false;
        worker_err_.clear();
    }

    // Non-blocking poll of a previously timed parity slot; updates tuner_ when both devices have completed it.
    void poll_timing(int slot) {
        if (!d.tune || !timed_[slot]) return;
        float main_ms = 0.0f, peer_ms = 0.0f;
        {
            OnDevice mod(main_device);
            if (cudaEventQuery(main_t1_ev_[slot]) != cudaSuccess) return;
            if (cudaEventElapsedTime(&main_ms, main_t0_ev_[slot], main_t1_ev_[slot]) != cudaSuccess) {
                cudaGetLastError();
                timed_[slot] = false;
                return;
            }
        }
        {
            OnDevice pod(has_p2p_ ? peer_device : main_device);
            if (cudaEventQuery(peer_t1_ev_[slot]) != cudaSuccess) return;
            if (cudaEventElapsedTime(&peer_ms, peer_t0_ev_[slot], peer_t1_ev_[slot]) != cudaSuccess) {
                cudaGetLastError();
                timed_[slot] = false;
                return;
            }
        }
        timed_[slot] = false;
        tuner_.observe((double) main_ms, (double) peer_ms);
    }

    void worker_loop() {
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

    bool finish_out(int ob, int64_t out_off, int64_t tok_off, int n_rows, const Job& job) {
        if (!reduce_on_peer_) return queue_out_copy(ob, out_off, n_rows, job);
        basalt::kernels::accum_weighted_rows(d_acc_, d_out_[ob], d_tok_ + tok_off, d_rw_, d_pair_ + tok_off,
                                             n_rows, d.n_embd, comp_st_);
        return ck(cudaEventRecord(out_free_ev_[ob], comp_st_), "record out_free");
    }

    bool queue_out_copy(int ob, int64_t out_off, int n_rows, const Job& job) {
        const int n = d.n_embd;
        const size_t out_bytes = (size_t) n_rows * (size_t) n * sizeof(float);
        float* const dst_ptr = job.dst_main + (size_t) out_off * (size_t) n;
        if (!ck(cudaEventRecord(out_ready_ev_[ob], comp_st_), "record out_ready")) return false;
        if (!ck(cudaStreamWaitEvent(out_st_, out_ready_ev_[ob], 0), "out wait ready")) return false;
        if (has_p2p_) {
            if (!ck(cudaMemcpyPeerAsync(dst_ptr, main_device, d_out_[ob], peer_device, out_bytes, out_st_),
                    "copy rows to main"))
                return false;
            if (!ck(cudaEventRecord(out_free_ev_[ob], out_st_), "record out_free")) return false;
            return true;
        }
        if (!ck(cudaStreamWaitEvent(out_st_, out_bounce_free_ev_[ob], 0), "out wait bounce_free")) return false;
        if (!ck(cudaMemcpyAsync(h_out_bounce_[ob], d_out_[ob], out_bytes, cudaMemcpyDeviceToHost, out_st_),
                "out D2H bounce"))
            return false;
        if (!ck(cudaEventRecord(out_free_ev_[ob], out_st_), "record out_free")) return false;
        if (!ck(cudaEventRecord(out_host_ready_ev_[ob], out_st_), "record out_host_ready")) return false;
        {
            OnDevice mod(main_device);
            if (!ck(cudaStreamWaitEvent(main_rx_st_, out_host_ready_ev_[ob], 0), "main_rx wait host_ready"))
                return false;
            if (!ck(cudaMemcpyAsync(dst_ptr, h_out_bounce_[ob], out_bytes, cudaMemcpyHostToDevice, main_rx_st_),
                    "out H2D main"))
                return false;
            if (!ck(cudaEventRecord(out_bounce_free_ev_[ob], main_rx_st_), "record out_bounce_free")) return false;
        }
        return true;
    }

#include "models/hy4flash/stq_peer_pair1.inc"

    // Batches a contiguous run [b0, b1) of peer-resident small experts (on_peer && n <= kFusedRows) into a single
    // exl3_expert_grouped_v8 launch + single contiguous return copy, matching main GPU Phase 1.
    bool queue_v8_batch(const Job& job, size_t b0, size_t b1, int64_t tok_off, int64_t batch_rows, size_t plan_ring,
                        size_t& v8_plan_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const int ng = (int) (b1 - b0);
        const size_t vec_bytes = basalt::kernels::cpu::exl3_vec_bytes(n, ff);

        std::vector<unsigned long long> ptr((size_t) ng);
        std::vector<int32_t> gstart((size_t) ng + 1);
        std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
        std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
        std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
        int32_t row_cur = 0;
        for (int g = 0; g < ng; ++g) {
            const StqPeerPrefill::Expert& e = job.experts[b0 + (size_t) g];
            ptr[(size_t) g] = (unsigned long long) e.blob;
            gstart[(size_t) g] = row_cur;
            row_cur += (int32_t) e.n;
            vec_off[(size_t) g] = (uint32_t) (e.L.bytes - vec_bytes);
            dn_off[(size_t) g] = (uint32_t) e.L.down_off;
        }
        gstart[(size_t) ng] = row_cur;

        basalt::kernels::Exl3RateBucket gu_b[kMaxV8Buckets], d_b[kMaxV8Buckets];
        int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
        for (int g0 = 0; g0 < ng; ++g0) {
            if (!gdone[(size_t) g0]) {
                if (n_gu >= kMaxV8Buckets) {
                    failc("too many distinct STQ gate/up rates in a peer v8 batch");
                    return false;
                }
                const int t = job.experts[b0 + (size_t) g0].L.gu_type;
                const int off = gpos;
                for (int g = g0; g < ng; ++g)
                    if (!gdone[(size_t) g] && job.experts[b0 + (size_t) g].L.gu_type == t) {
                        gdone[(size_t) g] = 1;
                        gu_idx[(size_t) gpos++] = g;
                    }
                gu_b[n_gu++] = {t, off, gpos - off, job.experts[b0 + (size_t) g0].L.up_off};
            }
            if (!ddone[(size_t) g0]) {
                if (n_d >= kMaxV8Buckets) {
                    failc("too many distinct STQ down rates in a peer v8 batch");
                    return false;
                }
                const int t = job.experts[b0 + (size_t) g0].L.d_type;
                const int off = dpos;
                for (int g = g0; g < ng; ++g)
                    if (!ddone[(size_t) g] && job.experts[b0 + (size_t) g].L.d_type == t) {
                        ddone[(size_t) g] = 1;
                        d_idx[(size_t) dpos++] = g;
                    }
                d_b[n_d++] = {t, off, dpos - off, 0};
            }
        }

        const size_t off_start = 2 * (size_t) ng;
        const size_t off_ng = off_start + (size_t) ng + 1;
        const size_t off_vec = off_ng + 1;
        const size_t off_dn = off_vec + (size_t) ng;
        const size_t off_gui = off_dn + (size_t) ng;
        const size_t off_di = off_gui + (size_t) ng;
        const size_t total_words = off_di + (size_t) ng;
        if (total_words > kMaxV8Words) {
            failc("peer v8 plan exceeds staging cap");
            return false;
        }
        if (v8_plan_off + total_words > kMaxV8Words) {
            if (!ck(cudaEventRecord(plan_safe_ev_[plan_ring], comp_st_), "record v8 plan_wrap")) return false;
            if (!ck(cudaEventSynchronize(plan_safe_ev_[plan_ring]), "wait v8 plan_wrap")) return false;
            v8_plan_off = 0;
        }
        uint32_t* const hp = h_v8_plan_[plan_ring] + v8_plan_off;
        std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
        std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
        hp[off_ng] = (uint32_t) ng;
        std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
        std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
        std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
        std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));

        uint32_t* const dp = d_v8_plan_ + plan_ring * kMaxV8Words + v8_plan_off;
        v8_plan_off = (v8_plan_off + total_words + 1) & ~(size_t) 1;
        if (!ck(cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, comp_st_),
                "upload peer v8 plan"))
            return false;

        const int ob = (int) (out_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        basalt::kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                d_ident_, d_tok_ + tok_off, dp + off_vec, dp + off_dn,
                                                (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                                (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, d_x_, d_gu_,
                                                d_out_[ob], comp_st_, job.swiglu_limit);
        if (reduce_on_peer_) {
            for (int g = 0; g < ng; ++g) {
                const int64_t r0g = gstart[(size_t) g];
                const int64_t ng_rows = gstart[(size_t) g + 1] - r0g;
                basalt::kernels::accum_weighted_rows(d_acc_, d_out_[ob] + (size_t) r0g * (size_t) n,
                                                     d_tok_ + tok_off + r0g, d_rw_, d_pair_ + tok_off + r0g,
                                                     ng_rows, n, comp_st_);
            }
            return ck(cudaEventRecord(out_free_ev_[ob], comp_st_), "record out_free");
        }
        return queue_out_copy(ob, job.experts[b0].out_off, (int) batch_rows, job);
    }

    bool queue_fused(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off, size_t plan_ring,
                     size_t& fused_idx) {
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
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
        if (fused_idx >= kFusedPlanCap) {
            if (!ck(cudaEventRecord(plan_safe_ev_[plan_ring], comp_st_), "record plan_wrap")) return false;
            if (!ck(cudaEventSynchronize(plan_safe_ev_[plan_ring]), "wait plan_wrap")) return false;
            fused_idx = 0;
        }
        const size_t pi = fused_idx++;
        FusedPlan& hp = h_fused_plan_[plan_ring][pi];
        hp.ptr = (unsigned long long) blob_dev;
        hp.start[0] = 0;
        hp.start[1] = e.n;
        hp.ng = 1;
        FusedPlan* const dp = d_fused_plan_ + plan_ring * kFusedPlanCap + pi;
        if (!ck(cudaMemcpyAsync(dp, &hp, sizeof(FusedPlan), cudaMemcpyHostToDevice, comp_st_), "upload fused plan"))
            return false;
        const int ob = (int) (out_seq_++ & 1);
        if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
        if (blob_slot >= 0 && !ck(cudaStreamWaitEvent(comp_st_, blob_ready_ev_[blob_slot], 0), "comp wait blob"))
            return false;
        basalt::kernels::exl3_expert_grouped(e.L, &dp->ptr, dp->start, &dp->ng, d_ident_, d_tok_ + tok_off, 1, e.n,
                                             d_x_, d_fused_scr_, d_out_[ob], comp_st_, 1, job.swiglu_limit);
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], comp_st_), "record blob_free"))
            return false;
        return finish_out(ob, e.out_off, tok_off, e.n, job);
    }

    bool queue_large(const StqPeerPrefill::Expert& e, const Job& job, int64_t tok_off) {
        const int n = d.n_embd, ff = d.n_ff;
        const void* blob_dev = e.blob;
        int blob_slot = -1;
        if (!e.on_peer) {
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
        basalt::kernels::exl3_dequant_expert_f16(e.L, blob_dev, dq_gu_[dq], dq_dn_[dq], dq_st_);
        if (!ck(cudaEventRecord(dq_ready_ev_[dq], dq_st_), "record dq_ready")) return false;
        if (blob_slot >= 0 && !ck(cudaEventRecord(blob_free_ev_[blob_slot], dq_st_), "record blob_free"))
            return false;

        if (!ck(cudaStreamWaitEvent(comp_st_, dq_ready_ev_[dq], 0), "comp wait dq")) return false;
        for (int64_t r0 = 0; r0 < e.n;) {
            const int nc = stq_gemm_slice_rows(e.n - r0, chunk_rows_);
            const int ob = (int) (out_seq_++ & 1);
            if (!ck(cudaStreamWaitEvent(comp_st_, out_free_ev_[ob], 0), "wait out_free")) return false;
            if (job.use_f16_x)
                gather_f16_to_f16((const uint16_t*) d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            else
                gather_f32_to_f16(d_x_, d_tok_ + tok_off + r0, d_xq1_, nc, n, comp_st_);
            if (!stq_lt_gemm_f16(lt_, peer_device, main_device, peer_device, 2 * ff, nc, n, dq_gu_[dq], d_xq1_,
                                 d_gu_, comp_st_)) {
                failc("gate/up GEMM");
                return false;
            }
            swiglu_interleaved_clamped_f16(d_gu_, d_xq2_, nc, ff, job.swiglu_limit, comp_st_);
            if (!stq_lt_gemm_f16(lt_, peer_device, main_device, peer_device, n, nc, ff, dq_dn_[dq], d_xq2_,
                                 d_out_[ob], comp_st_)) {
                failc("down GEMM");
                return false;
            }
            if (!finish_out(ob, e.out_off + r0, tok_off + r0, nc, job)) return false;
            r0 += nc;
        }
        if (!ck(cudaEventRecord(dq_free_ev_[dq], comp_st_), "record dq_free")) return false;
        return true;
    }

    void queue_layer(const Job& job) {
        const int n = d.n_embd;
        const int tslot = job.tok_slot;
        const void* const x_src = job.use_f16_x ? (const void*) job.x_f16_main : (const void*) job.x_main;
        void* const x_dst = (job.use_f16_x && d_x_f16_ != nullptr) ? (void*) d_x_f16_ : (void*) d_x_;
        const size_t x_bytes = (size_t) job.n_tokens * (size_t) n * (job.use_f16_x ? sizeof(uint16_t) : sizeof(float));
        if (has_p2p_) {
            if (!ck(cudaStreamWaitEvent(copy_st_, x_ready_ev_, 0), "wait x_ready")) return;
            if (d.tune && !ck(cudaEventRecord(peer_t0_ev_[tslot], copy_st_), "record peer_t0")) return;
            if (!ck(cudaStreamWaitEvent(copy_st_, x_free_ev_, 0), "wait x_free")) return;
            if (!ck(cudaMemcpyPeerAsync(x_dst, peer_device, x_src, main_device, x_bytes, copy_st_), "copy x to peer"))
                return;
            if (reduce_on_peer_) {
                if (!ck(cudaMemcpyPeerAsync(d_rw_, peer_device, job.rw_main, main_device,
                                            (size_t) job.n_tokens * (size_t) d.n_used * sizeof(float), copy_st_),
                        "copy rw to peer"))
                    return;
            }
        } else {
            {
                OnDevice mod(main_device);
                if (!ck(cudaStreamWaitEvent(main_tx_st_, x_ready_ev_, 0), "main_tx wait x_ready")) return;
                if (d.tune && !ck(cudaEventRecord(peer_t0_ev_[tslot], main_tx_st_), "record peer_t0")) return;
                if (!ck(cudaStreamWaitEvent(main_tx_st_, x_host_free_ev_, 0), "main_tx wait x_host_free")) return;
                if (!ck(cudaMemcpyAsync(h_x_bounce_, x_src, x_bytes, cudaMemcpyDeviceToHost, main_tx_st_),
                        "x D2H bounce"))
                    return;
                if (!ck(cudaEventRecord(x_host_ready_ev_, main_tx_st_), "record x_host_ready")) return;
            }
            if (!ck(cudaStreamWaitEvent(copy_st_, x_host_ready_ev_, 0), "copy wait x_host_ready")) return;
            if (!ck(cudaStreamWaitEvent(copy_st_, x_free_ev_, 0), "wait x_free")) return;
            if (!ck(cudaMemcpyAsync(x_dst, h_x_bounce_, x_bytes, cudaMemcpyHostToDevice, copy_st_), "x H2D peer"))
                return;
            if (!ck(cudaEventRecord(x_host_free_ev_, copy_st_), "record x_host_free")) return;
        }
        if (!ck(cudaMemcpyAsync(d_tok_, h_tok_[tslot], (size_t) job.tok_rows * 4, cudaMemcpyHostToDevice, copy_st_),
                "upload tok"))
            return;
        if (reduce_on_peer_) {
            if (!ck(cudaMemcpyAsync(d_pair_, h_pair_[tslot], (size_t) job.tok_rows * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, copy_st_),
                    "upload peer pair"))
                return;
        }
        if (!ck(cudaEventRecord(x_on_peer_ev_, copy_st_), "record x_on_peer")) return;
        if (!ck(cudaEventRecord(tok_safe_ev_[tslot], copy_st_), "record tok_safe")) return;
        if (reduce_on_peer_) {
            if (acc_used_ && !ck(cudaStreamWaitEvent(comp_st_, acc_copied_ev_, 0), "comp wait acc_copied")) return;
            if (!ck(cudaMemsetAsync(d_acc_, 0, (size_t) job.n_tokens * (size_t) n * sizeof(float), comp_st_),
                    "zero peer acc"))
                return;
        }
        if (!ck(cudaStreamWaitEvent(comp_st_, x_on_peer_ev_, 0), "comp wait x_on_peer")) return;
        if (job.use_f16_x && d_x_f16_ != nullptr) {
            f16_to_f32(d_x_f16_, d_x_, (int64_t) job.n_tokens * (int64_t) n, comp_st_);
        }
        const auto is_pair1 = [&](const StqPeerPrefill::Expert& e) {
            return (!job.use_f16_x || d_x_f16_ != nullptr) && stq_cap_rows_ > 0 &&
                   basalt::kernels::cpu::stq_pair_supported(e.L.gu_type) &&
                   basalt::kernels::cpu::stq_pair_supported(e.L.d_type);
        };
        bool any_fused = false;
        for (const StqPeerPrefill::Expert& e : job.experts)
            if (!is_pair1(e) && e.n <= kFusedRows) {
                any_fused = true;
                break;
            }
        size_t plan_ring = 0, fused_idx = 0, v8_plan_off = 0;
        if (any_fused) {
            plan_ring = (size_t) (plan_ring_seq_++ % kFusedPlanRings);
            if (plan_used_[plan_ring] && !ck(cudaEventSynchronize(plan_safe_ev_[plan_ring]), "wait plan_safe")) return;
            plan_used_[plan_ring] = true;
        }
        int64_t tok_off = 0;
        for (size_t idx = 0; idx < job.experts.size();) {
            const StqPeerPrefill::Expert& e = job.experts[idx];
            if (is_pair1(e)) {
                if (!queue_pair1_step(job, idx, tok_off)) return;
                continue;
            }
            if (e.on_peer && e.n <= kFusedRows && v8_max_rows_ >= kFusedRows) {
                // Collect a maximal contiguous batch of peer-resident small experts for a single grouped v8 launch.
                size_t b1 = idx;
                int64_t batch_rows = 0;
                const int64_t base_out = e.out_off;
                int gu_seen[kMaxV8Buckets], d_seen[kMaxV8Buckets];
                int n_gu = 0, n_d = 0;
                while (b1 < job.experts.size() && (int) (b1 - idx) < kMaxV8Groups) {
                    const StqPeerPrefill::Expert& nxt = job.experts[b1];
                    if (!nxt.on_peer || nxt.n > kFusedRows) break;
                    if (nxt.out_off != base_out + batch_rows) break;
                    if (batch_rows + nxt.n > v8_max_rows_) break;
                    bool gu_new = true, d_new = true;
                    for (int k = 0; k < n_gu; ++k)
                        if (gu_seen[k] == nxt.L.gu_type) { gu_new = false; break; }
                    for (int k = 0; k < n_d; ++k)
                        if (d_seen[k] == nxt.L.d_type) { d_new = false; break; }
                    if ((gu_new && n_gu >= kMaxV8Buckets) || (d_new && n_d >= kMaxV8Buckets)) break;
                    if (gu_new) gu_seen[n_gu++] = nxt.L.gu_type;
                    if (d_new) d_seen[n_d++] = nxt.L.d_type;
                    batch_rows += nxt.n;
                    ++b1;
                }
                if (b1 - idx >= 2) {
                    if (!queue_v8_batch(job, idx, b1, tok_off, batch_rows, plan_ring, v8_plan_off)) return;
                    tok_off += batch_rows;
                    idx = b1;
                    continue;
                }
            }
            const bool ok = e.n <= kFusedRows ? queue_fused(e, job, tok_off, plan_ring, fused_idx)
                                              : queue_large(e, job, tok_off);
            if (!ok) return;
            tok_off += e.n;
            ++idx;
        }
        if (any_fused && !ck(cudaEventRecord(plan_safe_ev_[plan_ring], comp_st_), "record plan_safe")) return;
        if (!ck(cudaEventRecord(x_free_ev_, comp_st_), "record x_free")) return;
        if (has_p2p_) {
            if (reduce_on_peer_) {
                if (!ck(cudaEventRecord(acc_ready_ev_, comp_st_), "record acc_ready")) return;
                if (!ck(cudaStreamWaitEvent(out_st_, acc_ready_ev_, 0), "out wait acc_ready")) return;
                if (!ck(cudaMemcpyPeerAsync(job.dst_main, main_device, d_acc_, peer_device,
                                            (size_t) job.n_tokens * (size_t) n * sizeof(float), out_st_),
                        "peer acc P2P return"))
                    return;
                if (!ck(cudaEventRecord(acc_copied_ev_, out_st_), "record acc_copied")) return;
                acc_used_ = true;
            }
            if (d.tune && !ck(cudaEventRecord(peer_t1_ev_[tslot], out_st_), "record peer_t1")) return;
            if (!ck(cudaEventRecord(layer_done_ev_, out_st_), "record layer_done")) return;
        } else {
            if (!ck(cudaEventRecord(layer_done_ev_, out_st_), "record layer_done")) return;
            OnDevice mod(main_device);
            if (d.tune && !ck(cudaEventRecord(peer_t1_ev_[tslot], main_rx_st_), "record peer_t1")) return;
            if (!ck(cudaEventRecord(main_layer_done_ev_, main_rx_st_), "record main_layer_done")) return;
        }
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

bool StqPeerPrefill::has_p2p() const { return m_ && m_->open_ && m_->has_p2p_; }

bool StqPeerPrefill::reduces_on_peer() const { return m_ && m_->open_ && m_->reduce_on_peer_; }

int64_t StqPeerPrefill::chunk_rows() const { return m_ && m_->open_ ? m_->chunk_rows_ : 0; }

int StqPeerPrefill::peer_device() const { return m_ && m_->open_ ? m_->peer_device : -1; }

double StqPeerPrefill::peer_scale() const { return m_ ? m_->tuner_.scale() : 1.0; }

bool StqPeerPrefill::direct_link(int main, int peer) {
    return core::can_access_peer(peer, main) && core::can_access_peer(main, peer);
}

bool StqPeerPrefill::open(const Dims& d, std::string& err) { return m_->open(d, err); }

void StqPeerPrefill::close() { m_->close(); }

bool StqPeerPrefill::run(const float* x_main, int n_tokens, float swiglu_limit,
                         const std::vector<Expert>& experts, float* dst_main, void* main_stream, std::string& err,
                         const uint16_t* x_f16_main, const float* rw_main) {
    Impl* const m = m_;
    if (!m->open_) {
        err = "hy4flash: stq peer prefill: not open";
        return false;
    }
    if (experts.empty()) return true;
    if (n_tokens <= 0 || (int64_t) n_tokens > m->d.max_tokens) {
        err = "hy4flash: stq peer prefill: token count outside the chunk cap";
        return false;
    }
    int64_t total = 0;
    for (const Expert& e : experts) {
        if (e.n <= 0 || e.blob == nullptr || e.tok == nullptr || e.out_off < 0 || e.out_off > m->d.max_rows - e.n) {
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
    const int slot = (int) (m->tok_seq_++ & 1);
    // Harvest completed timing from this parity's previous layer (non-blocking) before overwriting its events.
    m->poll_timing(slot);
    m->timed_[slot] = false;
    m->last_slot_ = slot;
    {
        OnDevice od(m->main_device);
        if (cudaEventRecord(m->x_ready_ev_, (cudaStream_t) main_stream) != cudaSuccess) {
            err = "hy4flash: stq peer prefill: recording x_ready failed";
            return false;
        }
        if (m->d.tune && cudaEventRecord(m->main_t0_ev_[slot], (cudaStream_t) main_stream) != cudaSuccess) {
            err = "hy4flash: stq peer prefill: recording main_t0 failed";
            return false;
        }
    }
    if (m->tok_used_[slot] && cudaEventSynchronize(m->tok_safe_ev_[slot]) != cudaSuccess) {
        err = "hy4flash: stq peer prefill: waiting for the token slot failed";
        return false;
    }
    m->tok_used_[slot] = true;
    int32_t* const ht = m->h_tok_[slot];
    int32_t* const hp = m->reduce_on_peer_ ? m->h_pair_[slot] : nullptr;
    int64_t off = 0;
    for (const Expert& e : experts) {
        if (m->reduce_on_peer_ && e.pair == nullptr) {
            err = "hy4flash: stq peer prefill: missing pair indices for peer reduction";
            return false;
        }
        for (int i = 0; i < e.n; ++i) {
            const int32_t t = e.tok[i];
            if (t < 0 || t >= n_tokens) {
                err = "hy4flash: stq peer prefill: token index outside the chunk";
                return false;
            }
            ht[off + (size_t) i] = t;
            if (hp) hp[off + (size_t) i] = e.pair[i];
        }
        off += e.n;
    }
    bool any_fused = false;
    if (m->d_x_f16_ == nullptr) {
        for (const Expert& e : experts) {
            const bool p1 = m->stq_cap_rows_ > 0 &&
                            basalt::kernels::cpu::stq_pair_supported(e.L.gu_type) &&
                            basalt::kernels::cpu::stq_pair_supported(e.L.d_type);
            if (e.n <= kFusedRows || p1) {
                any_fused = true;
                break;
            }
        }
    }
    m->job_.x_main = x_main;
    m->job_.x_f16_main = x_f16_main;
    m->job_.rw_main = rw_main;
    m->job_.use_f16_x = (x_f16_main != nullptr && !any_fused);
    m->job_.dst_main = dst_main;
    m->job_.main_stream = main_stream;
    m->job_.n_tokens = n_tokens;
    m->job_.swiglu_limit = swiglu_limit;
    m->job_.tok_slot = slot;
    m->job_.tok_rows = total;
    m->job_.experts = experts;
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
    if (m->d.tune) {
        if (cudaEventRecord(m->main_t1_ev_[m->last_slot_], (cudaStream_t) main_stream) == cudaSuccess)
            m->timed_[m->last_slot_] = true;
        else
            cudaGetLastError();
    }
    const cudaEvent_t done_ev = m->has_p2p_ ? m->layer_done_ev_ : m->main_layer_done_ev_;
    const cudaError_t e = cudaStreamWaitEvent((cudaStream_t) main_stream, done_ev, 0);
    if (e != cudaSuccess) {
        err = std::string("hy4flash: stq peer prefill: ordering the main stream failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace basalt::models::hy4flash
