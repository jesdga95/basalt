// src/prefill/peer_share_internal.hpp - private implementation details shared by peer_share.cpp and peer_share_bufs.cpp.
#pragma once

#include "basalt/prefill/peer_share.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::prefill {
namespace peer_share_detail {

// The main card quantizes a layer's activations this many rows at a time into its own memory and its copy engine moves
// them to the peer or host: a kernel writing to mapped host memory would hold the main card's SMs for the whole transfer.
constexpr int64_t kQuantRows = 2048;
// Free device memory left untouched on the second card above peer_reserve_bytes when allocating d_acc.
constexpr uint64_t kReduceHeadroom = 32ull << 20;
// Free device memory left untouched on the second card above peer_reserve_bytes when expanding optional staging
// (covers lazy MMQ stream-k fixup pool allocations and CUDA allocator slab rounding).
constexpr uint64_t kExtraStageHeadroom = 48ull << 20;
// Cap on total RAM experts pre-staged across dynamic staging buffers (enough to hide pre-route attention).
constexpr int kMaxDynamicStageExperts = 36;

inline size_t reduce_keep_bytes(const PeerShare::Dims& d) {
    return d.peer_reserve_bytes + (size_t) kReduceHeadroom;
}

inline size_t extra_stage_keep_bytes(const PeerShare::Dims& d) {
    return d.peer_reserve_bytes + (size_t) kExtraStageHeadroom;
}

inline size_t malloc_bytes_or_zero(size_t b) {
    return b > 0 ? (size_t) core::cuda_malloc_bytes(b) : 0;
}

inline int64_t max_launches(const PeerShare::Dims& d) {
    // a launch closes at its rows, at its experts, or splits an expert: at most one launch more per expert
    const int64_t min_r = d.reduce_primary ? std::min<int64_t>(d.launch_rows, 1024) : d.launch_rows;
    return (d.max_rows + min_r - 1) / min_r + d.n_expert + 1;
}

inline size_t launch_scratch_bytes(const PeerShare::Dims& d, int64_t rows) {
    if (rows <= 0) return 0;
    return (size_t) core::cuda_malloc_bytes(mmq::q8_bytes(rows, d.n_embd)) +
           (size_t) core::cuda_malloc_bytes((size_t) rows * (size_t) d.n_embd * 4) +
           (size_t) core::cuda_malloc_bytes((size_t) rows * (size_t) d.n_ff * 2 * 4) +
           (size_t) core::cuda_malloc_bytes(mmq::q8_bytes(rows, d.n_ff));
}

inline int64_t target_launch_rows(const PeerShare::Dims& d, int n_tokens) {
    if (!d.reduce_primary || n_tokens <= 0) return d.launch_rows;
    const int64_t avg_tok_k = std::max<int64_t>(1, d.max_rows / std::max(d.max_tokens, 1));
    const int64_t est_grp_rows = (int64_t) n_tokens * avg_tok_k * d.launch_experts / std::max(d.n_expert, 1);
    if (est_grp_rows <= 1024) return std::min<int64_t>(d.launch_rows, 1024);
    if (est_grp_rows <= 2048) return std::min<int64_t>(d.launch_rows, 2048);
    return d.launch_rows;
}

inline int ram_per_buf(const PeerShare::Dims& d) {
    return (d.stage_experts > 0 && d.stage_experts < d.launch_experts) ? d.stage_experts : d.launch_experts;
}

// The buffers in one place, so that the sizes `open` takes and the ones the plans count are the same.
template <class Peer, class Host>
inline void layout(const PeerShare::Dims& d, Peer&& peer, Host&& host) {
    const int64_t R = d.launch_rows, G = max_launches(d);
    host(d.act_bytes);                                               // hxq
    host((size_t) d.max_rows * 4);                                   // hw
    peer(d.act_bytes);                                               // d_act
    for (int b = 0; b < d.stage_bufs; ++b) {
        peer(d.group_bytes);                                         // stage
        peer((size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*));   // w_ptrs
    }
    peer(mmq::q8_bytes(R, d.n_embd));                                // xq
    const int peer_out_bufs = d.reduce_primary ? 1 : d.bufs;
    for (int b = 0; b < d.bufs; ++b) {
        if (b < peer_out_bufs) peer((size_t) R * (size_t) d.n_embd * 4);   // out
        host((size_t) R * (size_t) d.n_embd * 4);                    // hrows
    }
    peer((size_t) R * (size_t) d.n_ff * 2 * 4);                      // gu
    if (!d.fused_act) peer((size_t) R * (size_t) d.n_ff * 4);        // h
    peer(mmq::q8_bytes(R, d.n_ff));                                  // hq
    peer((size_t) R * 4);                                            // ident
    peer((size_t) d.max_rows * 4);                                   // tok
    peer((size_t) d.max_rows * 4);                                   // pair
    peer((size_t) d.max_rows * 4);                                   // w_dev
    peer((size_t) G * (size_t) (d.launch_experts + 1) * 4);          // bounds
    if (d.reduce_tokens > 0) peer((size_t) d.reduce_tokens * (size_t) d.n_embd * 4);   // d_acc (fixed)
    for (int s = 0; s < 2; ++s) {
        host((size_t) d.max_rows * 4);                               // tok
        host((size_t) d.max_rows * 4);                               // pair
        host((size_t) G * (size_t) (d.launch_experts + 1) * 4);      // bounds
    }
}

}  // namespace peer_share_detail

struct PeerShare::Impl {
    int main = -1, peer = -1;
    bool p2p_m2p = false;
    Dims d;
    std::vector<void*> dev_peer, host;
    // main card
    cudaStream_t s_main = nullptr, s_rows = nullptr;
    cudaEvent_t ev_x = nullptr, ev_xq = nullptr, ev_end = nullptr, ev_rows[kMaxBufs] = {};
    // second card
    cudaStream_t s_stage = nullptr, s_prod = nullptr, s_out = nullptr;
    cudaEvent_t ev_xin = nullptr, ev_acc_out = nullptr;
    cudaEvent_t ev_done[kMaxBufs] = {}, ev_out[kMaxBufs] = {};
    cudaEvent_t ev_staged[kMaxStageBufs] = {}, ev_free[kMaxStageBufs] = {};
    uint8_t* stage[kMaxStageBufs] = {};
    const void** w_ptrs[kMaxStageBufs] = {};
    int stage_count = 0;
    void* d_act = nullptr;
    size_t d_act_bytes = 0;
    int64_t active_launch_rows = 0;
    void* xq = nullptr;
    void* hq = nullptr;
    float *gu = nullptr, *h = nullptr, *out[kMaxBufs] = {};
    bool h_lazy = false;
    bool out_lazy[kMaxBufs] = {};
    float* w_dev = nullptr;
    float* d_acc = nullptr;                 // peer-side [n_tokens, n_embd] accumulator (fixed when d_acc_fixed, else on-demand)
    size_t d_acc_bytes = 0;
    bool d_acc_fixed = false;
    int32_t *ident = nullptr, *tok_dev = nullptr, *pair_dev = nullptr, *bounds_dev = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    // pinned, portable; the activations and rows mapped too
    void* hxq = nullptr;
    float* hw = nullptr;
    void* dxq = nullptr;                    // main card: kQuantRows rows of q8_1 on their way to peer or hxq
    float* hrows[kMaxBufs] = {};
    int32_t *tok_h[2] = {}, *pair_h[2] = {}, *bounds_h[2] = {};
    int set = 0;
    uint64_t launch = 0;
    int next_sb = 0;
    cudaError_t err = cudaSuccess;          // the worker's last error, read after `drain`
    // groups of the next run staged by `prepare`: how many, their staging buffer indices, their blobs
    int prepared = 0;
    std::vector<int> prepared_sb;
    std::vector<const uint8_t*> prepared_blobs;
    std::vector<uint32_t> tok_stamp;
    uint32_t tok_gen = 0;

    // The second card's calls are issued by a thread of its own: when its queues are full a call waits, and the main card's
    // thread must not.
    std::thread worker;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::function<void()>> jobs;
    bool busy = false, quit = false;

    void post(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> lk(mu);
            jobs.push_back(std::move(f));
        }
        cv.notify_all();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return jobs.empty() && !busy; });
    }
    void work() {
        cudaSetDevice(peer);
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !jobs.empty(); });
                if (jobs.empty()) return;
                f = std::move(jobs.front());
                jobs.pop_front();
                busy = true;
            }
            f();
            {
                std::lock_guard<std::mutex> lk(mu);
                busy = false;
            }
            cv.notify_all();
        }
    }
    void note_err(cudaError_t e) {
        if (e != cudaSuccess && err == cudaSuccess) err = e;
    }
    void flush_stream(cudaStream_t s) {
        const cudaError_t q = cudaStreamQuery(s);
        if (q != cudaSuccess && q != cudaErrorNotReady) note_err(q);
    }
    bool use_zero_copy(const Layer& L, size_t count) const {
        return L.zero_copy && !L.stage && count <= (size_t) mmq::kGatherGroupMax;
    }
    int active_stage_bufs() const { return stage_count; }
    size_t extra_stage_bytes() const {
        const size_t extra = stage_count > d.stage_bufs ? (size_t) (stage_count - d.stage_bufs) : 0;
        const size_t wp_b = (size_t) (3 * mmq::kGatherGroupMax) * sizeof(void*);
        return extra * ((size_t) core::cuda_malloc_bytes(d.group_bytes) + (size_t) core::cuda_malloc_bytes(wp_b));
    }

    // peer_share.cpp
    void stage_group(const Layer& L, const std::vector<std::pair<const uint8_t*, bool>>& blobs, int b);
    void products(const Layer& L, const Launch& l, int sb, int b, bool wait_out, cudaStream_t ps);
    // peer_share_bufs.cpp
    bool ensure_act();
    int ensure_nonreduce_out();
    void free_lazy_out();
    void free_extra_stage();
    int64_t fit_launch_rows(int n_tokens, bool want_reduce) const;
    bool ensure_launch_bufs(int64_t want_rows);
    bool ensure_act_dev(size_t need);
    bool ensure_reduce(size_t need);
    void ensure_extra_stage(int prepared_n);
    void free_reduce();
    ~Impl();
};

}  // namespace basalt::prefill
