// src/models/mistral5/kernels/moe_ring.cu - the experts off the card: the ring that hands a window's rows to the host and the merge
// that takes the host's rows back (basalt/models/mistral5/kernels.hpp).
#include "basalt/models/mistral5/kernels.hpp"

#include "basalt/kernels/doorbell.cuh"

#include "peer_flags.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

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

__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ x, int width, int layer, float* x_m,
                                                                int32_t* ids_m, MoeBell* bell, uint32_t* seq, uint32_t mode,
                                                                const uint8_t* __restrict__ has) {
    namespace bk = basalt::kernels;
    __shared__ uint32_t off_rows[kBatchCap / 32], stopped;
    const int n = rows * k;
    if (threadIdx.x < kBatchCap / 32) off_rows[threadIdx.x] = 0;
    int any = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e] && !(has && has[e])) {   // (the peer card's pairs, where `has` says so, do not ring)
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
        ids_m[i] = has && e >= 0 && has[e] ? -1 : e;   // the peer card's pairs are not the host's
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
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    // The barrier orders every writer before thread zero publishes the ring. Its system-scope
    // release makes those stores visible to the host thread that acquires ring.
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, mode | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

// An all-resident layer did not ring. Never replay a previous layer's plan in that case.
__global__ void prepare_stage(const int32_t* ids, int n, const unsigned long long* tab, MoeBell* bell,
                              const uint32_t* seq, int pass, StagePlan* plan, uint8_t* buf, size_t bytes) {
    const int i = threadIdx.x;
    const StagePlan& src = bell->stage[pass];
    const bool off = i < n && ids[i] >= 0 && !tab[ids[i]];
    const int any = __syncthreads_or(off);
    __shared__ int groups;
    if (!i) {
        groups = any && bk::doorbell_spin(&bell->planned, *seq, &bell->abort, 8) ? __ldcv(&src.count) : 0;
        plan->count = groups;
        plan->start[0] = 0;
    }
    __syncthreads();
    if (!groups) return;
    if (i < groups) {
        plan->src[i] = __ldcv(&src.src[i]);
        plan->ptr[i] = buf ? (unsigned long long) (buf + (size_t) i * bytes) : plan->src[i];
    }
    if (i && i <= groups) plan->start[i] = __ldcv(&src.start[i]);
    if (i < kStageRows) plan->mask[i] = __ldcv(&src.mask[i]);
    __syncthreads();
    if (i < plan->start[groups]) {
        plan->dst[i] = __ldcv(&src.dst[i]);
        plan->tok[i] = __ldcv(&src.tok[i]);
    }
}

__global__ void fetch_stage(const StagePlan* plan, size_t words) {
    const int g = blockIdx.y;
    if (g >= plan->count) return;
    const auto* src = reinterpret_cast<const uint4*>(plan->src[g]);
    auto* dst = reinterpret_cast<uint4*>(plan->ptr[g]);
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
        dst[i] = __ldg(src + i);
}

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kRingThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                 const unsigned long long* __restrict__ tab,
                                                                 const float* host_rows, float* __restrict__ out, int width,
                                                                 MoeBell* bell, const uint32_t* seq, int n, int k,
                                                                 const char* warm, size_t warm_bytes, PeerLink link, const StagePlan* stage) {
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
    if (stage) {
        const int row = p / k;
        const StagePlan& plan = stage[row / kStageRows];
        if (plan.count && (plan.mask[row % kStageRows] & (1u << (p % k)))) return;
    }
    const bool peer = link.has != nullptr && link.has[e];   // the peer card's pair: its flag was waited for (peer_wait)
    __shared__ uint32_t taken;
    if (threadIdx.x == 0)
        taken = peer ? load_flag(link.done) >= load_flag(link.sent) : bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    const float* src = peer ? link.rows : host_rows;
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

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* x, int width, int layer,
              float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream, bool peer_only, const uint8_t* peer_has) {
    if (rows <= 0) return;
    if (rows > kBatchCap || rows * k > 16 * kBatchCap || layer < 0 || layer > 0xff)
        throw std::runtime_error("mistral5 moe_ring: rows, pairs or layer");
    moe_ring_kernel<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, rows, k, tab, x, width, layer, x_m, ids_m, bell, seq,
                                                                   peer_only ? 3u : 1u, peer_only ? nullptr : peer_has);
    check("moe_ring");
}

void moe_stage(const int32_t* ids, int n, const unsigned long long* tab, MoeBell* bell, const uint32_t* seq,
               int pass, StagePlan* plan, uint8_t* buf, size_t bytes, void* stream) {
    static_assert(kStageRows * 16 <= kRingThreads);
    prepare_stage<<<1, kRingThreads, 0, (cudaStream_t) stream>>>(ids, n, tab, bell, seq, pass, plan, buf, bytes);
    check("prepare_stage");
    if (!buf) return;   // stage_dot loads the mapped rows directly into shared memory
    fetch_stage<<<dim3(32, kRamStageCap), kRingThreads, 0, (cudaStream_t) stream>>>(plan, bytes / sizeof(uint4));
    check("fetch_stage");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out,
               int width, MoeBell* bell, const uint32_t* seq, void* stream, const void* warm, size_t warm_bytes,
               const PeerLink& link, const StagePlan* stage) {
    if (rows <= 0) return;
    // The return buffer is shared by the layers: wait once on this stream even for a layer without peer picks, so the next
    // layer's copy cannot overwrite it while an earlier one is still in flight.
    if (link.has) peer_wait(link, stream, warm, warm_bytes);
    const int n = rows * k, warmers = warm && warm_bytes ? kWarmBlocks : 0;
    moe_merge_kernel<<<(unsigned) (n + warmers), kRingThreads, 0, (cudaStream_t) stream>>>(
        ids, tab, host_rows, out, width, bell, seq, n, k, static_cast<const char*>(warm), warm_bytes, link, stage);
    check("moe_merge");
}

}  // namespace basalt::models::mistral5

namespace basalt::models::mistral5 {

namespace {
struct StageQ {
    int v[8];
    float d;
};
static_assert(sizeof(StageQ) == 36);
__global__ void stage_quant(const StagePlan *p, const float *x, StageQ *q, bool activate) {
    int t = blockIdx.y;
    if (t >= p->start[p->count])
        return;
    x += activate ? t * 4096 : p->tok[t] * 768;
    q += t * (activate ? 128 : 24);
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = i / 32, l = i % 32;
    float a = x[i];
    if (activate) {
        float v = 16.f * float(tanh(double(fmaxf(a, 0.f)) / 16.));
        a = v * v;
    }
    float m = fabsf(a);
    for (int j = 16; j; j /= 2)
        m = fmaxf(m, __shfl_xor_sync(~0u, m, j));
    if (l == 0)
        q[b].d = __half2float(__float2half_rn(__fdiv_rn(m, 127.f)));
    reinterpret_cast<signed char *>(q[b].v)[l] = __float2int_rn(a * (m ? __fdiv_rn(127.f, m) : 0.f));
}
template <int cols, int rows, bool up> __global__ void stage_dot(const StagePlan *p, const StageQ *q, float *y, int offset) {
    int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x, r = i / 16, l = i % 16;
    if (t >= p->start[p->count])
        return;
    int g = 0;
    while (p->start[g + 1] <= t)
        ++g;
    // All 128 threads take the same entry. Read its eight weight rows in
    // contiguous vectors, then do the CPU-order reduction from the shared tile.
    constexpr int stride = cols / 32 * 17;
    constexpr int words = 8 * stride / sizeof(uint4);
    static_assert(8 * stride % sizeof(uint4) == 0);
    __shared__ uint4 tile[words];
    const auto *src = reinterpret_cast<const uint4 *>(p->ptr[g] + offset) + blockIdx.x * words;
    for (int j = threadIdx.x; j < words; j += blockDim.x)
        tile[j] = __ldg(src + j);
    __syncthreads();
    const auto *w = reinterpret_cast<const unsigned char *>(tile) + (r % 8) * stride;
    q += t * (cols / 32);
    float acc = 0;
    for (int k = l / 8; k < cols / 32; k += 2) {
        const unsigned char *p = w + k * 17;
        int e = *p;
        float s = __uint_as_float(e < 2 ? 0x200000u << e : (unsigned)(e - 1) << 23);
        unsigned idx = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
            idx |= ((p[1 + 4 * (l % 4) + j] >> ((l % 8) / 4 * 4)) & 15u) << (4 * j);
        unsigned v = __byte_perm(0x03020100u, 0x0c080604u, idx & 0x7777);
        unsigned mask = __byte_perm(0u, ~0u, (idx >> 1) & 0x4444);
        int wt = __vsub4(v ^ mask, mask);
        acc = __fmaf_rn(s * q[k].d, float(__dp4a(wt, q[k].v[l % 8], 0)), acc);
    }
    for (int j = 8; j; j /= 2)
        acc = __fadd_rn(acc, __shfl_down_sync(~0u, acc, j, 16));
    if (!l) {
        y[(up ? t : p->dst[t]) * rows + r] = acc;
    }
}
} // namespace
void staged_product(const StagePlan *p, const float *lat, void *scratch, float *out, int entries, int down, void *stream) {
    auto s = static_cast<cudaStream_t>(stream);
    // Each entry needs one hidden row and two packed vectors, less than the existing grouped scratch.
    auto *h = static_cast<float *>(scratch);
    auto *iq = reinterpret_cast<StageQ *>(h + entries * 4096);
    auto *hq = iq + entries * 24;
    stage_quant<<<dim3(6, entries), 128, 0, s>>>(p, lat, iq, false);
    stage_dot<768, 4096, true><<<dim3(512, entries), 128, 0, s>>>(p, iq, h, 0);
    stage_quant<<<dim3(32, entries), 128, 0, s>>>(p, h, hq, true);
    stage_dot<4096, 768, false><<<dim3(96, entries), 128, 0, s>>>(p, hq, out, down);
    check("staged_product");
}
} // namespace basalt::models::mistral5
