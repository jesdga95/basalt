// Included inside q80_vhead.cu's private namespace.
#pragma once

// Lane L takes blocks L, L + 32, ... of a row (below NB): their scales and bits 2..7.
template <int NB>
struct ScreenRow {
    static constexpr int N = (NB + 31) / 32;
    uint4 nib[N];
    uint2 top[N];
    float d[N];
};
template <int NB>
__device__ __forceinline__ void screen_load(const uint8_t* __restrict__ row, int lane, ScreenRow<NB>& r) {
#pragma unroll
    for (int i = 0; i < ScreenRow<NB>::N; ++i) {
        const int b = lane + 32 * i;
        if (b < NB) {
            r.nib[i] = __ldcs(reinterpret_cast<const uint4*>(row + q80p::nib_at(NB)) + b);
            r.top[i] = __ldcs(reinterpret_cast<const uint2*>(row + q80p::top_at(NB)) + b);
            r.d[i] = __half2float(__ldcs(reinterpret_cast<const half*>(row + q80p::kScales) + b));
        }
    }
}

// Flush one warp's disjoint chunk of rows' per-column maximum lower bounds into the histogram and reset lmax.
template <int NC>
__device__ __forceinline__ void emit_screen_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {   // the lanes holding column j share its maximum
        float m = lmax[j];
#pragma unroll
        for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
        if (lane == 0 && !bad[j] && m > __int_as_float(0xff800000)) {
            m = fminf(fmaxf(m, -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// Every screened row's upper bound into y (rows [0, n_scr); the entries of the rows past it -inf); each warp flushes
// disjoint row-chunk maximum lower bounds to the histogram, and the last block turns the histogram into the columns'
// thresholds: the lower edge of the bin holding the K-th largest chunk maximum, at or below the K-th largest lower
// bound and so at or below the K-th largest exact logit.  Warps and chunks hold disjoint rows, so their maxima are K
// distinct rows' bounds even on GPUs with fewer than K active blocks.
// With `pub` (the split's link), the last block also publishes the thresholds there for the window; with `sub` (the
// link, on the share's card), it raises each threshold to the one published for this window, when that comes within
// kPubWaitNs.
template <int NB, int NC>
__global__ void __launch_bounds__(WPB * WARP) q80p_screen_kernel(const uint8_t* __restrict__ w,
                                                                 const Q81Block* __restrict__ x, float* __restrict__ y,
                                                                 int n_out, int n_scr, const int* __restrict__ k,
                                                                 VScratch* __restrict__ vs, unsigned* pub,
                                                                 const unsigned* sub) {
    __shared__ __align__(16) int4 sy[NC][2][NB];   // a column's codes per block, in two halves
    __shared__ __align__(16) float4 sc[NC][NB];    // {4 d, -31.625 sum q, 1.5 d sum |q|, 0}
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    constexpr size_t RB = q80p::row_bytes(NB);
    ScreenRow<NB> cur;
    if (keep != 0 && row0 < n_scr) screen_load<NB>(w + (size_t) row0 * RB, lane, cur);   // weights: before the wait
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    if (n_scr < n_out) {     // another card's rows: below every entry of the merged column
        const int nr = n_out - n_scr;
        for (int i = blockIdx.x * blockDim.x + tid; i < NC * nr; i += gridDim.x * blockDim.x)
            y[(size_t) (i / nr) * n_out + n_scr + i % nr] = __int_as_float(0xff800000);
    }
    if (tid < NC) bad[tid] = 0;
    __syncthreads();
    for (int i = tid; i < NC * NB; i += blockDim.x) {
        const int j = i / NB, b = i % NB;
        const Q81Block* blk = x + (size_t) j * NB + b;
        const int* q = reinterpret_cast<const int*>(blk->qs);
        int v[8], sum = 0;
        unsigned sabs = 0u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            v[t] = __ldg(q + t);
            sum = DP4A(v[t], 0x01010101, sum);
            sabs = __dp4a((unsigned) __vabs4((unsigned) v[t]), 0x01010101u, sabs);   // |-128| counts 128
        }
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        const float d = __low2float(*reinterpret_cast<const half2*>(&dsb));
        sy[j][0][b] = make_int4(v[0], v[1], v[2], v[3]);
        sy[j][1][b] = make_int4(v[4], v[5], v[6], v[7]);
        sc[j][b] = make_float4(4.0f * d, -31.625f * (float) sum, 1.5f * d * (float) sabs, 0.0f);
        if ((__float_as_uint(d) & 0x7f800000u) == 0x7f800000u) bad[j] = 1;   // not finite (a bit test: fast math)
    }
    __syncthreads();
    const int chunk = max(1, n_scr / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    for (int row = row0; row < n_scr; row += stride) {
        const int nrow = row + stride;
        ScreenRow<NB> nxt;
        if (nrow < n_scr) screen_load<NB>(w + (size_t) nrow * RB, lane, nxt);
        constexpr int P = NC <= 1 ? 1 : NC <= 2 ? 2 : NC <= 4 ? 4 : 8;   // the columns, padded to a power of two
        float v[2 * P];   // c of each column, then its half-width
#pragma unroll
        for (int j = 0; j < 2 * P; ++j) v[j] = 0.0f;
#pragma unroll
        for (int i = 0; i < ScreenRow<NB>::N; ++i) {
            const int b = lane + 32 * i;
            if (b < NB) {
                const uint32_t nb[4] = {cur.nib[i].x, cur.nib[i].y, cur.nib[i].z, cur.nib[i].w};
                const uint32_t tp[2] = {cur.top[i].x, cur.top[i].y};
                uint32_t h[8];
#pragma unroll
                for (int p = 0; p < 4; ++p) q80p::hi6(nb[p], tp[p >> 1], p, h[2 * p], h[2 * p + 1]);
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const int4 a = sy[j][0][b], e = sy[j][1][b];
                    int u = 0;
                    u = DP4A((int) h[0], a.x, u);
                    u = DP4A((int) h[1], a.y, u);
                    u = DP4A((int) h[2], a.z, u);
                    u = DP4A((int) h[3], a.w, u);
                    u = DP4A((int) h[4], e.x, u);
                    u = DP4A((int) h[5], e.y, u);
                    u = DP4A((int) h[6], e.z, u);
                    u = DP4A((int) h[7], e.w, u);
                    const float4 f = sc[j][b];
                    v[j] = fmaf(cur.d[i] * f.x, (float) u + f.y, v[j]);   // (float) u + f.y is exact
                    v[P + j] = fmaf(cur.d[i], f.z, v[P + j]);
                }
            }
        }
        // lane L holds c of column (L / (16 / P)) % P when L < 16, and lane L + 16 its half-width
        const float cs = sum_scatter<2 * P>(v, lane);
        const float ws = __shfl_xor_sync(0xffffffff, cs, 16);
        const int col = (lane / (16 / P)) % P;
        // the rounding of both sides is far inside the 1/16 margin (see the header)
        const float m = fmaf(ws, 1.0625f, 1e-6f);
        if (lane < 16 && lane % (16 / P) == 0 && col < NC) y[(size_t) col * n_out + row] = cs + m;
#pragma unroll
        for (int j = 0; j < NC; ++j)
            if (col == j && lane < 16) lmax[j] = fmaxf(lmax[j], cs - m);
        cur = nxt;
        if (++sub_cnt == chunk) {
            emit_screen_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_screen_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicInc(&vs->done, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kQ80pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without finite scales: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    // All producing warps must finish before lane zero publishes or tightens the thresholds.
    if (pub || sub) __syncthreads();
    if (pub && tid == 0) {
        for (int c = 0; c < NC; ++c) pub[kLinkPub + 4 + c] = __float_as_uint(__ldcg(&vs->thr[c]));
        doorbell_store_release(pub + kLinkPub, link_seq(pub));
    }
    if (sub != nullptr && tid == 0) {   // the share: CUDA0's thresholds of this window, when they come in time
        const unsigned want = link_seq(sub);
        unsigned long long t0 = 0;
        for (unsigned i = 0;; ++i) {
            if (doorbell_load_relaxed(sub + kLinkPub) == want) {
                cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
                const auto* thresholds = reinterpret_cast<const uint4*>(sub + kLinkPub + 4);
                const uint4 a = __ldcv(thresholds), b = __ldcv(thresholds + 1);
                const unsigned t[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
                for (int c = 0; c < NC; ++c) vs->thr[c] = fmaxf(__ldcg(&vs->thr[c]), __uint_as_float(t[c]));
                break;
            }
            if ((i & 63u) == 0u) {
                const unsigned long long t = dm_now_ns();
                if (t0 == 0) t0 = t;
                else if (t - t0 > kPubWaitNs) break;   // its own thresholds: complete, only wider
            }
            __nanosleep(64);
        }
    }
}
