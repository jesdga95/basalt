// Compact previews for streamed tensor slots. The FP32 host key remains authoritative.
#pragma once
#include "qsa_select_seg.cuh"
#include <math_constants.h>

namespace basalt::kernels {
namespace {
namespace index12 {
constexpr int words = kIndex12Bytes / sizeof(uint32_t);
static_assert(words == 50);
__device__ __forceinline__ float warp_total(float a) {
#pragma unroll
    for (int k = 16; k; k /= 2) a += __shfl_xor_sync(0xffffffffu, a, k);
    return a;
}
__device__ __forceinline__ float length2_4(float4 a) {
    return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
}

// Each lane stores four signed low bytes and the corresponding four high nibbles.
// Measure the residual after rounding the reconstructed components. A non-finite
// row or one outside the bounded range forces an exact load.
__device__ __forceinline__ void pack_stage(int cta, const float* keys, int end, uint32_t* preview, int stride) {
    const int b = cta * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (b >= end) return;
    const float4 x = reinterpret_cast<const float4*>(keys)[b * 32 + lane];
    const float v[] = {x.x, x.y, x.z, x.w};
    float m = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) m = fmaxf(m, fabsf(v[i]));
#pragma unroll
    for (int i = 16; i; i /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
    const float scale = fmaxf(m / 2047.f, 1.e-20f);
    uint32_t low = 0, high = 0;
    float e = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        int q = max(-2047, min(2047, __float2int_rn(v[i] / scale)));
        low |= (unsigned(q) & 255u) << (8 * i);
        high |= ((unsigned(q) >> 8) & 15) << (4 * i);
        float r = v[i] - __fmul_rn(float(q), scale);
        e += r * r;
    }
    auto* row = preview + size_t(b) * stride;
    row[lane] = low;
    reinterpret_cast<unsigned short*>(row + 32)[lane] = static_cast<unsigned short>(high);
    // Cauchy-Schwarz on the residual plus FP32 dot and reduction rounding.
    // At most four products per lane, five shuffles and three head additions.
    // 1e-4 exceeds twice gamma(16), including norm reduction and reconstruction.
    const float err = 1.01f * sqrtf(warp_total(e)) + 1.e-4f * sqrtf(warp_total(length2_4(x))) + 1.e-5f;
    if (!lane) {
        row[48] = __float_as_uint(scale);
        row[49] = __float_as_uint(isfinite(err) && m < 1.e5f ? err : CUDART_INF_F);
    }
}
__global__ void pack_keys(const float* keys, int end, uint32_t* preview, int stride, int* visible) {
    if (!blockIdx.x && !threadIdx.x) *visible = end;
    pack_stage(blockIdx.x, keys, end, preview, stride);
}
__device__ __forceinline__ float4 load_key(const uint32_t* p, int lane) {
    const float scale = __uint_as_float(p[48]);
    const unsigned lo = p[lane], hi = reinterpret_cast<const unsigned short*>(p + 32)[lane];
    auto deq = [=](int i) {
        const unsigned z = ((lo >> (i * 8)) & 255u) | (((hi >> (i * 4)) & 15u) << 8);
        return (int(z << 20) >> 20) * scale;
    };
    return make_float4(deq(0), deq(1), deq(2), deq(3));
}
// During refinement only, the sign bit marks a score already recomputed in FP32.
// 128 bins per factor of two. The coarse bucket edge is always rounded
// DOWN. Rank whole 8-bin groups first, then inspect at most eight counts.
constexpr int kFineBins = 4096, kFineBias = 115 * 128;
// Reuse the not-yet-live top-k output for per-query bins of exact keys.
// Center the bins on the approximate pivot, with an overflow bin at
// either end. Counts below bin 1 never support a positive cutoff.
constexpr int kExactBins = 1024, kExactShift = 13;
__device__ __forceinline__ int pivot_bin(float s) {
    return int(__float_as_uint(s) >> kExactShift);
}
__device__ __forceinline__ int higher_groups(int v) {
#pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        const int other = __shfl_down_sync(0xffffffffu, v, offset);
        if (int(threadIdx.x % 32) + offset < 32) v += other;
    }
    return v;
}
template <int Items> __device__ __forceinline__ int fine_bin(int* hist, int* warp_sums, int need) {
    const int t = threadIdx.x, warp = t / 32, lane = t % 32;
    int total = 0;
#pragma unroll
    for (int i = 0; i < Items; ++i) total += hist[Items * t + i];
    int through = higher_groups(total);
    if (!lane) warp_sums[warp] = through;
    __syncthreads();
    if (!warp) {
        const int higher = higher_groups(lane < 15 ? warp_sums[lane + 1] : 0);
        __syncwarp();
        if (lane < 16) warp_sums[lane] = higher;
    }
    __syncthreads();
    need -= warp_sums[warp] + through - total;
    if (need > 0 && need <= total) {
#pragma unroll
        for (int i = Items - 1; i >= 0; --i)
            if ((need -= hist[Items * t + i]) <= 0) return Items * t + i;
    }
    return -1;
}

// The reduction order for each head is identical to score_seg_run.
constexpr int kHintPack = 4;
struct QueryPack {
    float4 q[kHintPack][4];
    int nb[kHintPack];
    int row, count, top, tail;
    __device__ __forceinline__ void load(int first, int size, const float* query, const int* steps, int lane) {
        row = first;
        count = min(kHintPack, size);
        top = -1;
        tail = 0;
#pragma unroll
        for (int i = 0; i < kHintPack; ++i) {
            const int r = first + min(i, count - 1);
            const int* st = steps + r * kStepCount;
            nb[i] = i < count && st[kStepNKv] > st[kStepWidth] ? st[kStepNBid] : -1;
            top = max(top, nb[i]);
            if (st[kStepNKv] & 3) tail |= 1 << i;
#pragma unroll
            for (int h = 0; h < 4; ++h) q[i][h] = reinterpret_cast<const float4*>(query)[(r * 4 + h) * 32 + lane];
        }
    }
    template <bool Refine, bool Mark = false>
    __device__ __forceinline__ void apply(float4 key, const float* dead, int b, int lane, float* scores, int pitch,
                                          unsigned selected = 0u, const float2* cuts = nullptr, int* bins = nullptr) const {
        float x[kHintPack * 4];
#pragma unroll
        for (int i = 0; i < kHintPack; ++i) {
            float4 k = key;
            if constexpr (!Refine) {
                if (b == nb[i] && b < top) k = reinterpret_cast<const float4*>(dead)[lane];
            }
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float4 v = q[i][h];
                x[i * 4 + h] = k.x * v.x + k.y * v.y + k.z * v.z + k.w * v.w;
            }
        }
        XorTree<kHintPack * 4, 16>::run(x, lane);
        const float a = x[0] > 0.f ? x[0] : 0.f;
        const float y = __shfl_down_sync(0xffffffffu, a, 2), z = __shfl_down_sync(0xffffffffu, a, 4),
                    w = __shfl_down_sync(0xffffffffu, a, 6);
        float score = ((a + y) + z) + w;
        const int mine = lane / 8;
        if (lane % 8 || mine >= count) return;
        if constexpr (Refine) {
            if (!(selected & (1u << mine))) return;
        } else {
            // Select the lane's own endpoint without spilling the array.
            int stop = -1;
#pragma unroll
            for (int i = 0; i < kHintPack; ++i)
                if (mine == i) stop = nb[i];
            if (b > stop) return;
            if (b == stop && (tail & (1 << mine))) score += 1.e9f;
        }
        if constexpr (Mark) {
            // Account for all valid queries sharing the fetched key. The
            // sign mark prevents a second host load for any of them.
            if (score > 0 && isfinite(score)) {
                const int bin = pivot_bin(score) - pivot_bin(cuts[row + mine].x) + kExactBins / 2;
                atomicAdd(&bins[(row + mine) * kExactBins + min(kExactBins - 1, max(0, bin))], 1);
            }
        }
        scores[int64_t(row + mine) * pitch + b] = Mark ? __uint_as_float(__float_as_uint(score) | 0x80000000u) : score;
    }
};

// One warp shares a host load across up to four queries from the same slot.
// The final incomplete block always uses the dead key, including inside a pack.
__device__ __forceinline__ void preview_stage(int cta, QsaSeg sg, const QsaSegSlot& sl, const float* query, const int* steps,
                                              int pitch, float* out) {
    const int lane = threadIdx.x & 31;
    const int end = sl.preview ? sl.map.ctl[kIndex12End] : 0;
    for (int j = 0; j < sg.len; j += kHintPack) {
        QueryPack pack;
        pack.load(sg.first + j, sg.len - j, query, steps, lane);
        for (int b = cta * 4 + threadIdx.x / 32; b <= pack.top; b += gridDim.x * 4) {
            const float4 k = b == pack.top ? reinterpret_cast<const float4*>(sl.dead)[lane]
                             : b < end     ? load_key(sl.preview + size_t(b) * sl.preview_stride, lane)
                                           : reinterpret_cast<const float4*>(sl.pooled + size_t(b) * sl.pooled_stride)[lane];
            pack.apply<false>(k, sl.dead, b, lane, out, pitch);
        }
    }
}
__global__ void __launch_bounds__(128, 2)
    preview_scores(QsaSegTable tab, const float* query, const int* steps, int pitch, float* out) {
    const auto sg = tab.segs[blockIdx.y];
    if (sg.slot >= 0 && sg.len > 0) preview_stage(blockIdx.x, sg, tab.slots[sg.slot], query, steps, pitch, out);
}

// The first cutoff only schedules exact votes. It cannot reject a block.
// Summing the four head norms bounds the error after ReLU (1-Lipschitz).
__device__ __forceinline__ void seed_stage(int row, const float* queries, const int* step, int end, int pitch,
                                           const float* scores, float2* cuts) {
    const int t = threadIdx.x;
    __shared__ int hist[kFineBins], sums[16], bucket;
    for (int i = t; i < kFineBins; i += 512) hist[i] = 0;
    int* bins = reinterpret_cast<int*>(cuts + gridDim.x) + row * kExactBins;
    for (int i = t; i < kExactBins; i += 512) bins[i] = 0;
    if (!t) bucket = 0;
    __shared__ float norm;
    if (t < 32) {
        float z = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float4 v = reinterpret_cast<const float4*>(queries)[(row * 4 + i) * 32 + t];
            z += sqrtf(warp_total(length2_4(v)));
        }
        if (!t) norm = (isfinite(z) && z < 1.e6f) ? 1.01f * z + 1.e-5f : CUDART_INF_F;
    }
    __syncthreads();
    for (int b = t; b < end; b += 512) {
        const float low = scores[size_t(row) * pitch + b];
        if (low > 0 && isfinite(low)) {
            int bin = min(kFineBins - 1, max(0, int(__float_as_uint(low) >> 16) - kFineBias));
            atomicAdd(&hist[bin], 1);
        }
    }
    __syncthreads();
    int need = (step[kStepWidth] + 3) / 4 + 1;
    const int hit = fine_bin<8>(hist, sums, need + need / 16);
    if (hit >= 0) bucket = hit;
    __syncthreads();
    if (!t) cuts[row] = make_float2(bucket ? __uint_as_float(unsigned(bucket + kFineBias) << 16) : 0.f, norm);
}

__device__ __forceinline__ int active_end(QsaSegTable tab, int row, const int* step) {
    const int slot = tab.rows[row].slot;
    if (slot < 0 || !tab.slots[slot].preview || step[kStepNKv] <= step[kStepWidth]) return 0;
    return min(step[kStepNBid], tab.slots[slot].map.ctl[kIndex12End]);
}
__global__ void seed_cut(QsaSegTable tab, const float* queries, const int* steps, int pitch, const float* scores, float2* cuts) {
    int row = blockIdx.x;
    const auto* step = steps + row * kStepCount;
    const int end = active_end(tab, row, step);
    if (end > 0) seed_stage(row, queries, step, end, pitch, scores, cuts);
}

// Only exact, complete keys may vote. At least ceil(width/4)+1 have
// scores >= the returned value even if the seed estimate was poor.
// Fewer votes, no positive bucket, or bad inputs give zero (keep all).

__device__ __forceinline__ void exact_stage(int row, const int* step, float2* cuts) {
    const int t = threadIdx.x;
    __shared__ int hist[kExactBins], sums[16], bucket;
    const int* bins = reinterpret_cast<const int*>(cuts + gridDim.x) + row * kExactBins;
    for (int i = t; i < kExactBins; i += 512) hist[i] = bins[i];
    if (!t) bucket = 0;
    __syncthreads();
    const int hit = fine_bin<2>(hist, sums, (step[kStepWidth] + 3) / 4 + 1);
    if (hit >= 0) bucket = hit;
    __syncthreads();
    if (!t) {
        const int bin = pivot_bin(cuts[row].x) - kExactBins / 2 + bucket;
        const bool valid = bucket > 0 && bin > 0;
        cuts[row].x = valid ? __uint_as_float(unsigned(bin) << kExactShift) : 0.f;
    }
}

__global__ void exact_cut(QsaSegTable tab, const int* steps, float2* cuts) {
    const int row = blockIdx.x;
    const auto* step = steps + row * kStepCount;
    if (active_end(tab, row, step) > 0) exact_stage(row, step, cuts);
}

// A complete block is excluded only if its upper bound is strictly below a
// threshold supported by enough exact full blocks. Zero and ties stay live.
template <bool seed>
__device__ __forceinline__ void rescore_stage(int cta, QsaSeg sg, const QsaSegSlot& sl, const float* query, const int* steps,
                                              int pitch, float* out, float2* cuts, int n) {
    const int end = sl.map.ctl[kIndex12End];
    if (end <= 0) return;
    const float* pooled = sl.pooled;
    const int lane = threadIdx.x & 31;
    for (int j = 0; j < sg.len; j += kHintPack) {
        QueryPack pack;
        pack.load(sg.first + j, sg.len - j, query, steps, lane);
        const int limit = min(pack.top, end);
        for (int k = cta * 128 + int(threadIdx.x / 32) * 32; k < limit; k += int(gridDim.x) * 128) {
            const int b = k + lane;
            unsigned select = 0;
            if (b < limit) {
                const float e = seed ? 0.f : __uint_as_float(sl.preview[size_t(b) * sl.preview_stride + 49]);
                unsigned valid = 0;
#pragma unroll
                for (int i = 0; i < kHintPack; ++i)
                    if (b < pack.nb[i]) {
                        const float2 cut = cuts[pack.row + i];
                        float& sc = out[int64_t(pack.row + i) * pitch + b];
                        if constexpr (seed) {
                            valid |= 1u << i;
                            if (cut.x > 0 && sc >= cut.x) select |= 1u << i;
                        } else {
                            if (__float_as_uint(sc) >> 31) {
                                sc = fabsf(sc);
                                continue;
                            }
                            const float delta = e * cut.y + 1.e-4f, up = sc + delta;
                            if (!(up < cut.x) || !isfinite(up))
                                select |= 1u << i;
                            else
                                sc = 0.f;
                        }
                    }
                if constexpr (seed) select = select ? valid : 0u;
            }
            unsigned mask = __ballot_sync(0xffffffffu, select != 0);

            while (mask) {
                const int bit = __ffs(mask) - 1;
                mask &= mask - 1;
                const unsigned keep = __shfl_sync(0xffffffffu, select, bit);

                const auto key = reinterpret_cast<const float4*>(pooled + size_t(k + bit) * sl.pooled_stride)[lane];
                pack.apply<true, seed>(key, nullptr, k + bit, lane, out, pitch, keep, cuts, reinterpret_cast<int*>(cuts + n));
            }
        }
    }
}
template <bool seed>
__global__ void __launch_bounds__(128, 2)
    rescore(QsaSegTable tab, const float* query, const int* steps, int pitch, float* out, float2* cuts) {
    const auto sg = tab.segs[blockIdx.y];
    if (sg.slot >= 0 && sg.len > 0 && tab.slots[sg.slot].preview)
        rescore_stage<seed>(blockIdx.x, sg, tab.slots[sg.slot], query, steps, pitch, out, cuts, tab.n_rows);
}

} // namespace index12
} // namespace

void qsa_pack_index12(const float* keys, int count, uint32_t* preview, int stride, int* end, void* stream) {
    index12::pack_keys<<<std::max(1, (count + 3) / 4), 128, 0, static_cast<cudaStream_t>(stream)>>>(keys, count, preview, stride,
                                                                                                    end);
}

void qsa_index12_scores(QsaSegTable tab, const float* query, const int* steps, int n, int pitch, float* out, int* ids,
                        void* stream) {
    auto cs = static_cast<cudaStream_t>(stream);
    auto* cuts = reinterpret_cast<float2*>(ids);
    const dim3 grid(n <= 8 ? 1536 : 512, tab.n_seg), refine(128, tab.n_seg);
    index12::preview_scores<<<grid, 128, 0, cs>>>(tab, query, steps, pitch, out);
    index12::seed_cut<<<n, 512, 0, cs>>>(tab, query, steps, pitch, out, cuts);
    index12::rescore<true><<<refine, 128, 0, cs>>>(tab, query, steps, pitch, out, cuts);
    index12::exact_cut<<<n, 512, 0, cs>>>(tab, steps, cuts);
    index12::rescore<false><<<refine, 128, 0, cs>>>(tab, query, steps, pitch, out, cuts);
}
} // namespace basalt::kernels
