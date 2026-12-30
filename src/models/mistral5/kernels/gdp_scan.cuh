// Included inside ops.cu's private namespace.
#pragma once

// The inputs of one row for one (head, value row) warp, in registers.
template <int N>
struct ScanRow {
    float k[N][4], q[4], v[N], beta[N], decay;
};

template <int N>
__device__ __forceinline__ void scan_load(ScanRow<N>& x, const float* __restrict__ cr, const float* __restrict__ abr, int heads,
                                          int h, int v, int lane) {
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#pragma unroll
    for (int i = 0; i < 4; ++i) x.q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j) {
#pragma unroll
        for (int i = 0; i < 4; ++i) x.k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
        x.v[j] = cr[qc + kc + ((size_t) h * N + j) * kGdpV + v];
        x.beta[j] = abr[heads + h * N + j];
    }
    x.decay = abr[h];
}

// A warp per (head, value row): the row of the state in registers (4 values a lane), the rows of the call in order, the
// next row's inputs loaded while this one runs.
constexpr int kScanWarps = 8;
template <int N, int Warps = kScanWarps>
__device__ __forceinline__ void scan_rows(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                                          const float* state, float* state_out, int rows, int heads,
                                          float* __restrict__ out, int64_t conv_ld = 0) {
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * Warps + (threadIdx.x >> 5);   // head * kGdpV + v
    if (gw >= heads * kGdpV) return;
    const int h = gw / kGdpV, v = gw % kGdpV;
    const int64_t cols = conv_ld > 0 ? conv_ld : (int64_t) (heads * kGdpK + heads * N * kGdpK + heads * N * kGdpV);
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = srow[lane + 32 * i];
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    ScanRow<N> cur, nxt;
    scan_load<N>(cur, conv, ab, heads, h, v, lane);
    for (int r = 0; r < rows; ++r) {
        if (r + 1 < rows) scan_load<N>(nxt, conv + (size_t) (r + 1) * cols, ab + (size_t) (r + 1) * ld_ab, heads, h, v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] *= cur.decay;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sk += s[i] * cur.k[j][i];
            sk = warp_sum(sk);
            const float d = cur.beta[j] * (cur.v[j] - sk);
#pragma unroll
            for (int i = 0; i < 4; ++i) s[i] += d * cur.k[j][i];
        }
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) o += s[i] * cur.q[i];
        o = warp_sum(o);
        if (lane == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
        cur = nxt;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) orow[lane + 32 * i] = s[i];
}

template <int N, int Warps = kScanWarps>
__global__ void __launch_bounds__(Warps * 32)
gdp_scan_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab, const float* state,
                float* state_out, int rows, int heads, float* __restrict__ out, int64_t conv_ld = 0) {
    bk::pdl_wait();
    scan_rows<N, Warps>(conv, ab, ld_ab, state, state_out, rows, heads, out, conv_ld);
}

// The kept prefix is the same for every layer. Replay the layers together without writing the window's outputs.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_commit_kernel(const float* conv, const float* ab, float* state,
                                                                    int kept, int heads) {
    bk::pdl_wait();
    const size_t first = (size_t) blockIdx.y * kRows;
    const int cols = heads * ((N + 1) * kGdpK + N * kGdpV), ld = heads * (1 + N);
    float* layer = state + (size_t) blockIdx.y * heads * kGdpV * kGdpK;
    scan_rows<N>(conv + first * cols, ab + first * ld, ld, layer, layer, kept, heads, nullptr);
}

// A batch window's segments (blockIdx.y), each its rows on its own session's records and state as its own window's.
template <int N>
__global__ void __launch_bounds__(kScanWarps * 32) gdp_scan_segs_kernel(int64_t ld_ab, int heads, float* __restrict__ out,
                                                                        const GdpSeg* __restrict__ segs, GdpOff off) {
    bk::pdl_wait();
    const GdpSeg sg = segs[blockIdx.y];
    scan_rows<N>(sg.rec_conv + off.rec, sg.rec_ab + off.ab, ld_ab, sg.state + off.state, sg.state_win + off.state, sg.rows,
                 heads, out + (size_t) sg.row0 * heads * kGdpV);
}


// MV values summed over the warp together (MV a power of two at most 16): each stage swaps half of a lane's values with its
// partner's, so a stage costs half the shuffles of the one before, then the last sums over the lanes left; value j ends in
// every lane as the sum of all lanes' x[j]. The values' sums associate in this order, not warp_sum's.
template <int MV>
__device__ __forceinline__ void warp_sum_multi(float (&x)[MV], int lane) {
    constexpr int L = MV == 2 ? 1 : MV == 4 ? 2 : MV == 8 ? 3 : 4;
    int off = 16;
#pragma unroll
    for (int c = MV / 2; c >= 1; c >>= 1, off >>= 1) {
        const bool hi = (lane & off) != 0;
#pragma unroll
        for (int i = 0; i < c; ++i) {
            const float keep = hi ? x[i + c] : x[i];
            const float send = hi ? x[i] : x[i + c];
            x[i] = keep + __shfl_xor_sync(0xffffffffu, send, off);
        }
    }
#pragma unroll
    for (; off >= 1; off >>= 1) x[0] += __shfl_xor_sync(0xffffffffu, x[0], off);
    float r[MV];
#pragma unroll
    for (int j = 0; j < MV; ++j) {
        int src = 0;
#pragma unroll
        for (int t = 0; t < L; ++t) src |= ((j >> (L - 1 - t)) & 1) << (4 - t);
        r[j] = __shfl_sync(0xffffffffu, x[0], src);
    }
#pragma unroll
    for (int j = 0; j < MV; ++j) x[j] = r[j];
}

__host__ __device__ constexpr int constexpr_pow2(int n) { return n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }

// A warp per (row, head): the inner products k_i . k_j (i < j) and k_j . q of the prepared rows, to the tail of the row's ab.
template <int N>
__global__ void __launch_bounds__(256) gdp_gram_kernel(const float* __restrict__ conv, int64_t ld, float* __restrict__ ab, int64_t ld_ab, int heads) {
    constexpr int G = N * (N - 1) / 2 + N, MV = constexpr_pow2(G);
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y, h = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5);
    if (h >= heads) return;
    const int qc = heads * kGdpK;
    const float* cr = conv + (size_t) r * ld;
    float q[4], k[N][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = cr[(size_t) h * kGdpK + lane + 32 * i];
#pragma unroll
    for (int j = 0; j < N; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) k[j][i] = cr[qc + ((size_t) h * N + j) * kGdpK + lane + 32 * i];
    float x[MV];
#pragma unroll
    for (int g = 0; g < MV; ++g) x[g] = 0.f;
    int g = 0;
#pragma unroll
    for (int a = 0; a < N; ++a)
#pragma unroll
        for (int b = a + 1; b < N; ++b, ++g)
#pragma unroll
            for (int i = 0; i < 4; ++i) x[g] += k[a][i] * k[b][i];
#pragma unroll
    for (int j = 0; j < N; ++j, ++g)
#pragma unroll
        for (int i = 0; i < 4; ++i) x[g] += k[j][i] * q[i];
    warp_sum_multi<MV>(x, lane);
    if (lane < 16) {
        const float* abr = ab + (size_t) r * ld_ab;
        float v = 0.f;   // decay, betas, inner products, zero
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float c = t == 0 ? abr[h] : t <= N ? abr[heads + h * N + t - 1] : t <= N + G ? x[t - 1 - N] : 0.f;
            v = lane == t ? c : v;
        }
        ab[(size_t) r * ld_ab + (size_t) heads * (1 + N) + (size_t) h * 16 + lane] = v;
    }
}

// gdp_scan_kernel's recurrence for a prompt slice: a row's dots of the state with k_0..k_{n-1} and q are taken together
// before the row's steps (the state before the steps, decayed after the sum), the steps' coupling is the inner products
// of gdp_gram: step j sees k_j . s + sum_{i<j} d_i (k_i . k_j), and the output is q . s + sum_j d_j (k_j . q).
// A state row (kGdpK values) is spread over 8 lanes, 16 values each (4 float4 chunks, chunk c of lane p at c * 8 + p), a warp
// holds 4 value rows, a block 16 or 32 value rows of one head. A producer warp feeds them: separate lanes copy each row's q, k's,
// record and the block's v values to a ring of kScanStages rows in shared memory with bulk copies and an mbarrier a row, the
// consumers' arrivals on a second one freeing the slot; the consumers' per-row reads are shared-memory ones and their 8
// lanes' dots are summed in 3 shuffle steps.
// Below sm_90 (no bulk copies) there is no producer warp: each thread copies its one or two 16-byte pieces of a row
// kScanStages - 1 rows ahead with cp.async, and one barrier a row covers the row's arrival and the freed slot's last reads.
#if BASALT_CUDA_CC >= 90
constexpr int kScanStages = 8, kScanFeedWarps = 1;
#else
constexpr int kScanStages = 4, kScanFeedWarps = 0;
#endif
constexpr int kScanRec = 16;    // a row's decay, betas and inner products
constexpr int kScanRowsWarp = 4;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
#else
    (void) b; (void) n;
#endif
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
#else
    (void) b; (void) bytes;
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
#else
    (void) b;
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
#else
    (void) b; (void) parity;
#endif
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)), "l"(src),
                 "r"(bytes), "r"(su32(b))
                 : "memory");
#else
    (void) dst; (void) src; (void) bytes; (void) b;
#endif
}

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}

template <int N, int kScanBlkWarps>
__global__ void __launch_bounds__((kScanBlkWarps + kScanFeedWarps) * 32)
gdp_scan_prompt_kernel(const float* __restrict__ conv, int64_t ld, const float* __restrict__ ab, int64_t ld_ab,
                       const float* state, float* state_out, int rows, int heads, float* __restrict__ out) {
    constexpr int kScanBlkRows = kScanBlkWarps * kScanRowsWarp;
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * kScanBlkRows;   // a staged row's floats
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5, part = lane & 7, rl = lane >> 3;
    const int h = blockIdx.x / (kGdpV / kScanBlkRows), v0 = blockIdx.x % (kGdpV / kScanBlkRows) * kScanBlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
#if BASALT_CUDA_CC >= 90
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * RS);
    uint64_t* empty = full + kScanStages;
    if (threadIdx.x == 0) {
        // Each producer announces its own copy. Every consumer lane releases the slot after its last read.
        for (int i = 0; i < kScanStages; ++i) {
            mbar_init(full + i, N + 3);
            mbar_init(empty + i, kScanBlkWarps * 32);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (wl == kScanBlkWarps) {
        if (lane >= N + 3) return;
        const float* src;
        int to, n;
        if (lane == 0) {
            src = conv + h * kGdpK, to = 0, n = kGdpK;
        } else if (lane == 1) {
            src = conv + qc + h * N * kGdpK, to = kGdpK, n = N * kGdpK;
        } else if (lane == 2) {
            src = ab + heads * (1 + N) + h * kScanRec, to = REC, n = kScanRec;
        } else {
            const int j = lane - 3;
            src = conv + qc + kc + (h * N + j) * kGdpV + v0, to = VOFF + j * kScanBlkRows, n = kScanBlkRows;
        }
        const int64_t stride = lane == 2 ? ld_ab : ld;
        for (int r = 0; r < rows; ++r) {
            const int sl = r % kScanStages;
            if (r >= kScanStages) mbar_wait(empty + sl, ((r / kScanStages) - 1) & 1);
            mbar_expect(full + sl, n * 4);
            bulk_copy(stage + (size_t) sl * RS + to, src + (size_t) r * stride, n * 4, full + sl);
        }
        return;
    }
#else
    constexpr int kPieces = RS / 4, kThreads = kScanBlkWarps * 32;
    static_assert(kPieces <= 2 * kThreads);
    const float* src[2];   // this thread's pieces of row 0, and the floats from a row to the next
    int64_t step[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int f = 4 * (threadIdx.x + i * kThreads);   // the piece's first float in the staged row
        step[i] = f >= REC && f < VOFF ? ld_ab : ld;
        src[i] = f < kGdpK ? conv + (size_t) h * kGdpK + f
                 : f < REC ? conv + qc + (size_t) h * N * kGdpK + (f - kGdpK)
                 : f < VOFF ? ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + (f - REC)
                            : conv + qc + kc + ((size_t) h * N + (f - VOFF) / kScanBlkRows) * kGdpV + v0 + (f - VOFF) % kScanBlkRows;
    }
    const auto feed = [&](int r) {
        if (r < rows) {
            float* dst = stage + (size_t) (r % kScanStages) * RS + 4 * threadIdx.x;
            if (threadIdx.x < kPieces) copy16(dst, src[0] + r * step[0]);
            if (threadIdx.x + kThreads < kPieces) copy16(dst + 4 * kThreads, src[1] + r * step[1]);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    for (int r = 0; r < kScanStages - 1; ++r) feed(r);
#endif
    const int vl = wl * kScanRowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[16];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * 8 + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    for (int r = 0; r < rows; ++r) {
        const int sl = r % kScanStages;
#if BASALT_CUDA_CC >= 90
        mbar_wait(full + sl, (r / kScanStages) & 1);
#else
        asm volatile("cp.async.wait_group %0;" ::"n"(kScanStages - 2) : "memory");
        __syncthreads();
        feed(r + kScanStages - 1);
#endif
        const float* row = stage + (size_t) sl * RS;
        // Read the coefficients with the keys so their latency overlaps the state dots.
        float sc[kScanRec];
#pragma unroll
        for (int i = 0; i < kScanRec / 4; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        float values[N];
#pragma unroll
        for (int j = 0; j < N; ++j) values[j] = row[VOFF + j * kScanBlkRows + vl];
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * 8 + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = 4; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (values[j] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * 8 + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
#if BASALT_CUDA_CC >= 90
        // Order every consumer's shared reads before the producer refills this slot.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        mbar_arrive(empty + sl);
#endif
    }
#pragma unroll
    for (int c = 0; c < 4; ++c)
        *reinterpret_cast<float4*>(orow + (c * 8 + part) * 4) = make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}
