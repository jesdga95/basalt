// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the merge
// that takes the host's rows back (basalt/models/mistral5/kernels.hpp).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include "peer_flags.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

namespace bk = basalt::kernels;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kRingThreads = 256;
constexpr int kWarmBlocks = 64;   // a merge's L2-warming blocks

struct Q81 {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ void quantize_latent(const float* lat, Q81* q8, int i) {
    // Match native_mmvq.cu (--use_fast_math) FTZ butterfly and div.approx scale/code bits exactly.
    const float x = lat[i];
    float amax = fabsf(x), sum = x;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const float a = __shfl_xor_sync(~0u, amax, o), b = __shfl_xor_sync(~0u, sum, o);
        asm("max.ftz.f32 %0, %1, %2;" : "=f"(amax) : "f"(amax), "f"(a));
        asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(sum) : "f"(sum), "f"(b));
    }
    float scale, code;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(scale) : "f"(amax), "f"(127.f));
    const float d = bk::q8_1_finite(scale);
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(code) : "f"(x), "f"(d));
    const float q = amax == 0.f ? 0.f : roundf(code);
    q8[i / 32].qs[i % 32] = (int8_t) (q > 127.f ? 127.f : q < -127.f ? -127.f : q);
    if (i % 32 == 0) q8[i / 32].ds = bk::q8_1_ds(d, sum);
}

// Block 0 forms the stable on-card expert plan (9-bit ballot radix count); other blocks quantize latent rows to q8_1.
__global__ void __launch_bounds__(64) plan_q8_kernel(const int32_t* ids, int pairs, const unsigned long long* tab,
                                                     const float* lat, Q81* q8, unsigned long long* ptr,
                                                     int32_t* start, int32_t* ng, int32_t* dst, int32_t* tok) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = threadIdx.x;
    if (blockIdx.x != 0) {
        const int i = (blockIdx.x - 1) * 64 + t;
        quantize_latent(lat, q8, i);
        return;
    }
    const int lane = t & 31, warp = t >> 5;
    const int a_raw = lane < pairs ? ids[lane] : -1;
    const int b_raw = lane + 32 < pairs ? ids[lane + 32] : -1;
    const bool a_ok = a_raw >= 0 && a_raw < 512;
    const bool b_ok = b_raw >= 0 && b_raw < 512;
    const int a = a_ok ? a_raw : 0;
    const int b = b_ok ? b_raw : 0;
    const int raw = warp ? b_raw : a_raw;
    const int id = warp ? b : a;
    const unsigned long long blob = (t < pairs && raw >= 0 && raw < 512) ? tab[id] : 0;
    unsigned lt0 = 0, lt1 = 0;
    unsigned eq0 = __ballot_sync(~0u, a_ok), eq1 = __ballot_sync(~0u, b_ok);
#pragma unroll
    for (int bit = 256; bit; bit >>= 1) {
        const unsigned u = __ballot_sync(~0u, a & bit), v = __ballot_sync(~0u, b & bit);
        const unsigned mask = 0u - unsigned((id & bit) != 0);
        lt0 |= eq0 & ~u & mask;
        lt1 |= eq1 & ~v & mask;
        eq0 &= ~(u ^ mask);
        eq1 &= ~(v ^ mask);
    }
    const unsigned prior = (1u << lane) - 1u;
    const int rank = warp ? __popc(eq0) + __popc(eq1 & prior) : __popc(eq0 & prior);
    __shared__ unsigned active[2], leaders[2];
    const unsigned live = __ballot_sync(~0u, blob != 0);
    const unsigned lead = __ballot_sync(~0u, blob && rank == 0);
    if (!lane) {
        active[warp] = live;
        leaders[warp] = lead;
    }
    __syncthreads();
    if (!t) {
        const int groups = __popc(leaders[0]) + __popc(leaders[1]);
        const int n = __popc(active[0]) + __popc(active[1]);
        start[groups] = start[groups + 1] = n;
        *ng = groups;
    }
    if (blob) {
        const int first = __popc(lt0 & active[0]) + __popc(lt1 & active[1]);
        if (!rank) {
            const int group = __popc(lt0 & leaders[0]) + __popc(lt1 & leaders[1]);
            ptr[group] = blob;
            start[group] = first;
        }
        dst[first + rank] = t;
        tok[first + rank] = t / 10;
    }
}

// 65-320 routes (rows 7..32): publish resident masks and 9 bit planes per warp, then ballot-count in stable order.
template <int W>
__global__ void __launch_bounds__(32 * W) plan_q8_wide_kernel(const int32_t* ids, int pairs,
                                                              const unsigned long long* tab, const float* lat, Q81* q8,
                                                              unsigned long long* ptr, int32_t* start, int32_t* ng,
                                                              int32_t* dst, int32_t* tok) {
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const int t = threadIdx.x;
    if (blockIdx.x != 0) {
        const int i = (blockIdx.x - 1) * (32 * W) + t;
        if (i < (pairs / 10) * 768) quantize_latent(lat, q8, i);
        return;
    }
    const int lane = t & 31, warp = t >> 5;
    const int raw = t < pairs ? ids[t] : -1;
    const bool ok = raw >= 0 && raw < 512;
    const int id = ok ? raw : 0;
    const unsigned long long blob = ok ? tab[id] : 0;
    __shared__ unsigned bits[W][9], active[W], leaders[W];
#pragma unroll
    for (int bit = 0; bit < 9; ++bit) {
        const unsigned on = __ballot_sync(~0u, id & (1 << bit));
        if (!lane) bits[warp][bit] = on;
    }
    const unsigned live = __ballot_sync(~0u, blob != 0);
    if (!lane) active[warp] = live;
    __syncthreads();
    unsigned lt[W];
    int first = 0, rank = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) {
        unsigned smaller = 0, eq = active[w];
#pragma unroll
        for (int b = 8; b >= 0; --b) {
            const unsigned u = bits[w][b];
            const unsigned mask = 0u - unsigned((id & (1 << b)) != 0);
            smaller |= eq & ~u & mask;
            eq &= ~(u ^ mask);
        }
        lt[w] = smaller;
        first += __popc(smaller);
        const unsigned prior = w < warp ? ~0u : w == warp ? (1u << lane) - 1u : 0u;
        rank += __popc(eq & prior);
    }
    const unsigned lead = __ballot_sync(~0u, blob && rank == 0);
    if (!lane) leaders[warp] = lead;
    __syncthreads();
    if (!t) {
        int groups = 0, count = 0;
#pragma unroll
        for (int w = 0; w < W; ++w) {
            groups += __popc(leaders[w]);
            count += __popc(active[w]);
        }
        start[groups] = start[groups + 1] = count;
        *ng = groups;
    }
    if (blob) {
        if (!rank) {
            int group = 0;
#pragma unroll
            for (int w = 0; w < W; ++w) group += __popc(lt[w] & leaders[w]);
            ptr[group] = blob;
            start[group] = first;
        }
        dst[first + rank] = t;
        tok[first + rank] = t / 10;
    }
}

constexpr int kSplitWords = kSplitExperts / 32;

// The card's part of the window's distinct experts off it, a bit each in `own`: of m of them the first take[m], by their
// number, that have a RAM copy the card can read. Every window writes the layer's table. How many it takes.
__device__ __forceinline__ int split_ram(const int32_t* __restrict__ ids, int n, const unsigned long long* __restrict__ tab,
                                         const RamSplit& split, uint32_t* own) {
    __shared__ uint32_t missed[kSplitWords], readable[kSplitWords];
    const int t = threadIdx.x;
    if (t < kSplitWords) missed[t] = readable[t] = own[t] = 0;
    __syncthreads();
    for (int i = t; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e < 0 || tab[e]) continue;
        atomicOr(&missed[e / 32], 1u << (e % 32));
        if (split.ram[e]) atomicOr(&readable[e / 32], 1u << (e % 32));
    }
    __syncthreads();
    int m = 0, have = 0, before = 0;
    for (int w = 0; w < kSplitWords; ++w) {
        if (w == t) before = have;
        m += __popc(missed[w]);
        have += __popc(readable[w]);
    }
    const int take = min((int) split.take[m], have);
    if (t < kSplitWords) {
        uint32_t left = readable[t], mine = 0;
        for (int i = before; left && i < take; ++i) {
            mine |= left & (0u - left);
            left &= left - 1;
        }
        own[t] = mine;
    }
    __syncthreads();
    for (int e = t; e < split.n_expert; e += kRingThreads)
        split.tab[e] = tab[e] ? tab[e] : own[e / 32] >> (e % 32) & 1u ? split.ram[e] : 0ull;
    return take;
}

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer, float* x_m,
                                                                int32_t* ids_m, MoeBell* bell, uint32_t* seq, uint32_t mode,
                                                                const uint8_t* __restrict__ has, RamSplit split) {
    namespace bk = basalt::kernels;
    __shared__ uint32_t off_rows[kBatchCap / 32], stopped, own[kSplitWords];
    const int n = rows * k;
    const int taken = split.tab ? split_ram(ids, n, tab, split, own) : 0;
    // The pairs the host does not compute: the peer card's, where `has` says so, and those of the experts this card took.
    const auto carded = [&](int e) { return (has && has[e]) || (split.tab && (own[e / 32] >> (e % 32) & 1u)); };
    if (threadIdx.x < kBatchCap / 32) off_rows[threadIdx.x] = 0;
    int any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e] && !carded(e)) {
            atomicOr(&off_rows[i / k / 32], 1u << (i / k % 32));
            any = 1;
        }
    }
    if (!__syncthreads_or(any)) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
    }
    // Another warp can read the host flag while the first advances the ticket.
    if (threadIdx.x == 32) stopped = bk::doorbell_load_acquire(&bell->abort);
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        ids_m[i] = e >= 0 && carded(e) ? -1 : e;
    }
    for (int r = 0; r < rows; ++r) {
        if (!(off_rows[r / 32] >> (r % 32) & 1)) continue;
        const float* src = x + (size_t) r * width;
        float* dst = x_m + (size_t) r * width;
        if (width == 3 * kRingThreads) {
            const int t = threadIdx.x;
            const float a = src[t], b = src[t + kRingThreads], c = src[t + 2 * kRingThreads];
            dst[t] = a, dst[t + kRingThreads] = b, dst[t + 2 * kRingThreads] = c;
        } else {
            for (int c = threadIdx.x; c < width; c += kRingThreads) dst[c] = src[c];
        }
    }
    if (threadIdx.x == 0) {
        if (split.tab) bk::doorbell_store_relaxed(&bell->taken, (uint32_t) taken);
        bk::doorbell_store_relaxed(&bell->ticket, ticket);
    }
    // The barrier orders every writer before thread zero publishes the ring. Its system-scope
    // release makes those stores visible to the host thread that acquires ring.
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, mode | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq, int n,
                                                                 const char* warm, size_t warm_bytes, PeerLink link, bool split) {
    namespace bk = basalt::kernels;
    const int p = blockIdx.x;
    if (p >= n) {   // a warming block: the next weights into L2 while a pair waits on the host
        int off = 0;
        for (int i = threadIdx.x; i < n; i += kRingThreads) off |= ids[i] >= 0 && !tab[ids[i]] && !(link.has && link.has[ids[i]]);
        if (!__syncthreads_or(off)) return;
        const size_t lines = warm_bytes / 128, per = (lines + gridDim.x - n - 1) / (gridDim.x - n);
        const size_t l0 = (size_t) (p - n) * per, l1 = l0 + per < lines ? l0 + per : lines;
        for (size_t l = l0 + threadIdx.x; l < l1; l += kRingThreads) asm volatile("prefetch.global.L2 [%0];" ::"l"(warm + l * 128));
        return;
    }
    const int e = ids[p];
    if (e < 0 || tab[e]) return;
    const int peer = link.has != nullptr ? link.has[e] : 0;   // a peer card's pair (1: the link's card, 2: its second): the flag was waited for (peer_wait)
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) {
        if (split) bk::doorbell_store_relaxed(&bell->reached, *seq);
        taken = peer ? load_flag(peer == 2 ? link.second.done : link.done) >= load_flag(link.sent)
                     : bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    }
    __syncthreads();
    if (!taken) return;
    const float* src = peer == 2 ? link.second.rows : peer ? link.rows : host_rows;
    float* o = out + (size_t) p * width;
    src += (size_t) p * width;
    if (width == 3 * kRingThreads) {
        const int t = threadIdx.x;
        const float x = __ldcv(src + t), y = __ldcv(src + t + kRingThreads), z = __ldcv(src + t + 2 * kRingThreads);
        o[t] = x, o[t + kRingThreads] = y, o[t + 2 * kRingThreads] = z;
    } else {
        for (int c = threadIdx.x; c < width; c += kRingThreads) o[c] = __ldcv(src + c);
    }
}

}  // namespace

void moe_plan_q8(const int32_t* ids, int rows, const unsigned long long* tab, const float* lat, void* q8,
                 unsigned long long* ptr, int32_t* start, int32_t* ng, int32_t* dst, int32_t* tok, void* stream) {
    if (rows <= 0) return;
    if (rows > 32) throw std::runtime_error("mistral5 moe_plan_q8: rows > 32");
    const auto launch = [&](auto kernel, int warps) {
        const int blocks = 1 + (rows * 24 + warps - 1) / warps;
        bk::launch_pdl(kernel, dim3(blocks), dim3(32 * warps), 0, (cudaStream_t) stream, ids, rows * 10, tab, lat,
                       static_cast<Q81*>(q8), ptr, start, ng, dst, tok);
    };
    if (rows <= 6) launch(plan_q8_kernel, 2);
    else if (rows <= 9) launch(plan_q8_wide_kernel<3>, 3);
    else if (rows <= 12) launch(plan_q8_wide_kernel<4>, 4);
    else if (rows <= 16) launch(plan_q8_wide_kernel<5>, 5);
    else launch(plan_q8_wide_kernel<10>, 10);
    check("moe_plan_q8");
}

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only, const uint8_t* peer_has,
              const RamSplit& split) {
    if (rows <= 0) return;
    if (rows > kBatchCap || rows * k > 16 * kBatchCap || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    if (split.tab && (peer_only || peer_has || split.n_expert > kSplitExperts))
        throw std::runtime_error("mistral5 moe_ring: a split beside a second card, or of too many experts");
    moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq,
                                                                   peer_only ? 3u : 1u, peer_only ? nullptr : peer_has, split);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm, size_t warm_bytes,
               const PeerLink& link, bool split) {
    if (rows <= 0) return;
    // The return buffer is shared by the layers: wait once on this stream even for a layer without peer picks, so the next
    // layer's copy cannot overwrite it while an earlier one is still in flight.
    if (link.has) peer_wait(link, stream, warm, warm_bytes);
    const int n = rows * k, warmers = warm && warm_bytes ? kWarmBlocks : 0;
    moe_merge_kernel<<<(unsigned) (n + warmers), kRingThreads, 0, (cudaStream_t) stream>>>(
        ids, tab, host_rows, out, width, bell, seq, n, static_cast<const char*>(warm), warm_bytes, link, split);
    check("moe_merge");
}

}  // namespace basalt::models::mistral5
