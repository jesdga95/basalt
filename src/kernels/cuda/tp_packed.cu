// src/kernels/cuda/tp_packed.cu - the packed prompt all-reduce over the sync pair: each card sends its whole partial as
// 12-bit rows and both sum the two (see include/basalt/kernels/tp_allreduce.hpp and tp_rows.hpp).
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_rows.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <functional>

namespace basalt::kernels {

// ---- the packed all-reduce (tp_allreduce.hpp).  Per epoch, on each rank's host thread:
//   begin: per slice, pack its rows into the send area on the caller's stream and record sl_in_ev[s]; rendezvous `sent`
//          (the peer recorded sl_used_ev of the epoch before, so its receive area is free once that event completes);
//          the copy stream waits for both, then pushes each slice's packed rows into the peer's area and records
//          sl_sent_ev[s]; rendezvous `posted` (the peer recorded this epoch's sl_sent_ev); the sum stream waits for this
//          rank's sl_used_ev (the sums write `out16`), then per slice for sl_in_ev[s] and the peer's sl_sent_ev[s], sums
//          both packed partials into `out16` and records sl_sum_ev[s]
//   slice: `stream` waits for sl_sum_ev[s]
//   end:   record sl_used_ev after the caller's reads; the caller's stream waits for this rank's last send, so the next
//          epoch may write the send area
bool tp_packed_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.sl_send != nullptr && sync.sl_copy != nullptr && sync.dma_bar != nullptr && sync.my_recv_sl != nullptr &&
           sync.peer_recv_sl != nullptr && sync.peer_dev >= 0 && rows > 0 && row_elems > 0 && row_elems % 32 == 0 &&
           (int64_t) rows * row_elems <= sync.sl_elems;
}

TpSliced tp_packed_begin(const float* in_local, uint16_t* out16, int rows, int row_elems, const TpSync& sync, void* stream,
                         const std::function<void(int r0, int nr)>& produce) {
    TpSliced p{in_local, out16, rows, row_elems, tp_sliced_count(rows), false};
    if (!tp_packed_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_packed_begin: %d rows of %d do not fit the receive area", rows, row_elems);
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    const uint64_t ep = ++sync.sl_epoch;
    const size_t rb = tp_row_bytes(row_elems);
    uint8_t* const peer = reinterpret_cast<uint8_t*>(sync.peer_recv_sl);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        if (produce) produce(r0, nr);
        tp_pack_rows(in_local + (size_t) r0 * row_elems, sync.sl_send + (size_t) r0 * rb, nr, row_elems, cs);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!detail::tp_dma_rendezvous(sync, 0, ep)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer + (size_t) r0 * rb, sync.sl_send + (size_t) r0 * rb, (size_t) nr * rb, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
    }
    if (!detail::tp_dma_rendezvous(sync, 1, ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) p.slices)) return p;
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);
    for (int s = 0; s < p.slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_rows(p, s, r0, nr);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const uint8_t* mine = sync.sl_send + (size_t) r0 * rb;
        const uint8_t* other = reinterpret_cast<const uint8_t*>(sync.my_recv_sl) + (size_t) r0 * rb;
        if (sync.sl_stage != nullptr) {
            uint8_t* const st = reinterpret_cast<uint8_t*>(sync.sl_stage) + (size_t) r0 * rb;
            cudaMemcpyAsync(st, other, (size_t) nr * rb, cudaMemcpyDefault, ss);
            other = st;
        }
        tp_sum_rows_bf16(sync.rank == 0 ? mine : other, sync.rank == 0 ? other : mine, out16 + (size_t) r0 * row_elems, nr, row_elems, ss);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
    }
    p.live = true;
    return p;
}

const uint16_t* tp_packed_slice(const TpSliced& p, int s, const TpSync& sync, void* stream) {
    int r0 = 0, nr = 0;
    tp_sliced_rows(p, s, r0, nr);   // aborted: the run fails at its finish, nothing waits on the link
    if (p.live) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
    return p.out16 + (size_t) r0 * (size_t) p.row_elems;
}

void tp_packed_end(const TpSliced& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
}

}  // namespace basalt::kernels
