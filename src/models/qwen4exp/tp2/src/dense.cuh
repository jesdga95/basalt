// Dense Q8_0 matrix x up to MAXT q8_1 rows, from the split layout (int8 rows, f16 scale per 32) (included by
// kernels.cu). Each lane takes 16 columns per step (one 16-byte load per row), each warp Q8S_R rows, so a lane's
// activation values are loaded once per step for all its rows. Fewer rows per warp for small matrices: more blocks.
namespace {

constexpr int Q8S_THREADS = 256, Q8S_SEGS = 3;

// up to Q8S_SEGS matrices over the same activations in one launch, their rows one after another: segment s holds rows
// [end[s - 1], end[s]) of the launch, its own weights and output (row r of the segment at out[s][t * stride[s] + r])
struct Q8Segs {
    const int8_t* q[Q8S_SEGS];
    const uint16_t* d[Q8S_SEGS];
    float* out[Q8S_SEGS];
    int end[Q8S_SEGS];
    int stride[Q8S_SEGS];
};
__device__ __forceinline__ int q8s_seg(const Q8Segs& g, int row) { return row < g.end[0] ? 0 : row < g.end[1] ? 1 : 2; }
// a segment's field by selects: indexing the parameter arrays by a run-time s puts them in local memory (q8s 60% slower)
template <typename F> __device__ __forceinline__ F q8s_pick(int s, F a, F b, F c) { return s == 0 ? a : s == 1 ? b : c; }

// SEG: the rows' segments looked up (q8s_gemv_segs); else one matrix, g's first segment, its row pointers made in the
// loops as before (held per row in registers they cost the 16-row path ~30-80%)
// block bx of the launch (a kernel of its own, or part of a launch shared with other work: k_q8s_ab)
template <int T, int Q8S_R, bool SPLIT, bool SEG>
__device__ __forceinline__ void q8s_block(const Q8Segs& g, int rows, int cols, const block_q8_1* __restrict__ y,
                                          const int8_t* __restrict__ tq, const float* __restrict__ td, int bx) {
    constexpr int Q8S_ROWS = Q8S_THREADS / 32 * Q8S_R;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = bx * Q8S_ROWS + warp * Q8S_R, nb = cols / 32;
    // each of the warp's rows: its segment's weights at the row's place in it
    const int8_t* qr[Q8S_R];
    const uint16_t* dr[Q8S_R];
    if constexpr (SEG) {
#pragma unroll
        for (int r = 0; r < Q8S_R; ++r) {
            const int row = min(row0 + r, rows - 1), s = q8s_seg(g, row), lr = row - q8s_pick(s, 0, g.end[0], g.end[1]);
            qr[r] = q8s_pick(s, g.q[0], g.q[1], g.q[2]) + (size_t) lr * cols;
            dr[r] = q8s_pick(s, g.d[0], g.d[1], g.d[2]) + (size_t) lr * nb;
        }
    }
    auto wq = [&](int r) { return SEG ? qr[r] : g.q[0] + (size_t) min(row0 + r, rows - 1) * cols; };
    auto wd = [&](int r) { return SEG ? dr[r] : g.d[0] + (size_t) min(row0 + r, rows - 1) * nb; };
    float acc[Q8S_R][T];
#pragma unroll
    for (int r = 0; r < Q8S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    if constexpr ((T > 8 && Q8S_R >= 2) || (Q8S_R >= 4 && T > 4)) {
        // the step's weights for the warp's rows held, the activations TC rows at a time against them: all T rows'
        // held took up to ~160 registers (16 rows, 4 a warp: one block an SM, 12% occupancy). kbench, 16 rows: the
        // head 722 -> 495 us, qkvz 60 -> 48; at 5-8 rows it pays only with 4 rows a warp, and not at all with 1. Each
        // sum takes the same steps in the same order
        constexpr int TC = 4;
#pragma unroll 1
        for (int c = lane * 16; c < cols; c += 512) {
            const int b = c >> 5, half = (c >> 4) & 1;
            int4 w[Q8S_R];
            float dw[Q8S_R];
#pragma unroll
            for (int r = 0; r < Q8S_R; ++r) {
#if !FNX_HIP
                w[r] = (!SEG && Q8S_R == 4) ? __ldcs(reinterpret_cast<const int4*>(wq(r) + c))
                                            : __ldg(reinterpret_cast<const int4*>(wq(r) + c));
                const uint16_t dh = (!SEG && Q8S_R == 4) ? __ldcs(wd(r) + b) : __ldg(wd(r) + b);
#else
                w[r] = __ldg(reinterpret_cast<const int4*>(wq(r) + c));
                const uint16_t dh = __ldg(wd(r) + b);
#endif
                dw[r] = __half2float(__ushort_as_half(dh));
            }
#pragma unroll
            for (int t0 = 0; t0 < T; t0 += TC) {
                int a[TC][4];
                float da[TC];
#pragma unroll
                for (int tt = 0; tt < TC; ++tt) {
                    const int t = min(t0 + tt, T - 1);
                    if constexpr (SPLIT) {
                        const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                        a[tt][0] = v.x;
                        a[tt][1] = v.y;
                        a[tt][2] = v.z;
                        a[tt][3] = v.w;
                        da[tt] = td[(size_t) t * nb + b];
                    } else {
                        const block_q8_1* yb = y + (size_t) t * nb + b;
                        const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
#pragma unroll
                        for (int k = 0; k < 4; ++k) a[tt][k] = qs[k];
                        da[tt] = __low2float(yb->ds);
                    }
                }
#pragma unroll
                for (int r = 0; r < Q8S_R; ++r) {
                    if (row0 + r >= rows) break;
#pragma unroll
                    for (int tt = 0; tt < TC; ++tt) {
                        if (t0 + tt >= T) break;
                        int s = __dp4a(w[r].x, a[tt][0], 0);
                        s = __dp4a(w[r].y, a[tt][1], s);
                        s = __dp4a(w[r].z, a[tt][2], s);
                        s = __dp4a(w[r].w, a[tt][3], s);
                        acc[r][t0 + tt] = fmaf(dw[r] * da[tt], (float) s, acc[r][t0 + tt]);
                    }
                }
            }
        }
    } else {
#pragma unroll 2
    for (int c = lane * 16; c < cols; c += 512) {
        const int b = c >> 5, half = (c >> 4) & 1;
        int a[T][4];
        float da[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (SPLIT) {
                // the twin: 16 values in one load, the block's scale as a float
                const int4 v = *reinterpret_cast<const int4*>(tq + (size_t) t * cols + c);
                a[t][0] = v.x;
                a[t][1] = v.y;
                a[t][2] = v.z;
                a[t][3] = v.w;
                da[t] = td[(size_t) t * nb + b];
            } else {
                const block_q8_1* yb = y + (size_t) t * nb + b;
                const int* qs = reinterpret_cast<const int*>(yb->qs) + half * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) a[t][k] = qs[k];
                da[t] = __low2float(yb->ds);
            }
        }
#pragma unroll
        for (int r = 0; r < Q8S_R; ++r) {
            if (row0 + r >= rows) break;
#if !FNX_HIP
            const int4 w = (!SEG && Q8S_R == 4) ? __ldcs(reinterpret_cast<const int4*>(wq(r) + c))
                                                : __ldg(reinterpret_cast<const int4*>(wq(r) + c));
            const uint16_t dh = (!SEG && Q8S_R == 4) ? __ldcs(wd(r) + b) : __ldg(wd(r) + b);
#else
            const int4 w = __ldg(reinterpret_cast<const int4*>(wq(r) + c));
            const uint16_t dh = __ldg(wd(r) + b);
#endif
            const float dw = __half2float(__ushort_as_half(dh));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s = __dp4a(w.x, a[t][0], 0);
                s = __dp4a(w.y, a[t][1], s);
                s = __dp4a(w.z, a[t][2], s);
                s = __dp4a(w.w, a[t][3], s);
                acc[r][t] = fmaf(dw * da[t], (float) s, acc[r][t]);
            }
        }
    }
    }
#pragma unroll
    for (int r = 0; r < Q8S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) {
                const int row = row0 + r, s = SEG ? q8s_seg(g, row) : 0;
                q8s_pick(s, g.out[0], g.out[1], g.out[2])[(size_t) t * q8s_pick(s, g.stride[0], g.stride[1], g.stride[2]) + row -
                                                          q8s_pick(s, 0, g.end[0], g.end[1])] = v;
            }
        }
}

template <int T, int Q8S_R, bool SPLIT, bool SEG>
__global__ void __launch_bounds__(Q8S_THREADS) k_q8s(const Q8Segs g, int rows, int cols, const block_q8_1* __restrict__ y,
                                                    const int8_t* __restrict__ tq, const float* __restrict__ td) {
    q8s_block<T, Q8S_R, SPLIT, SEG>(g, rows, cols, y, tq, td, blockIdx.x);
}

// Split Q4_0 matrix x T q8_1 rows: coalesced uint4 nibble loads [rows][cols/2] + uint16_t f16 scales [rows][cols/32]
template <int T, int Q4S_R>
__global__ void __launch_bounds__(Q8S_THREADS) k_q4s(
    const uint4* __restrict__ q4, const uint16_t* __restrict__ d4, int rows, int cols,
    const block_q8_1* __restrict__ y, float* __restrict__ out, int out_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (Q8S_THREADS / 32) + warp) * Q4S_R, nb = cols >> 5;
    float acc[Q4S_R][T];
#pragma unroll
    for (int r = 0; r < Q4S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    for (int b = lane; b < nb; b += 32) {
        int a0[T][4], a1[T][4];
        float da[T], sa[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const block_q8_1* yb = y + (size_t) t * nb + b;
            const int* yq = reinterpret_cast<const int*>(yb->qs);
            a0[t][0] = __ldg(yq + 0);
            a0[t][1] = __ldg(yq + 1);
            a0[t][2] = __ldg(yq + 2);
            a0[t][3] = __ldg(yq + 3);
            a1[t][0] = __ldg(yq + 4);
            a1[t][1] = __ldg(yq + 5);
            a1[t][2] = __ldg(yq + 6);
            a1[t][3] = __ldg(yq + 7);
            const float2 ds = __half22float2(__ldg(&yb->ds));
            da[t] = ds.x;
            sa[t] = ds.y;
        }
#pragma unroll
        for (int r = 0; r < Q4S_R; ++r) {
            if (row0 + r >= rows) break;
#if FNX_HIP
            const uint4 w = __ldg(q4 + (size_t) (row0 + r) * nb + b);
            const float dw = __half2float(__ushort_as_half(__ldg(d4 + (size_t) (row0 + r) * nb + b)));
#else
            const uint4 w = __ldcs(q4 + (size_t) (row0 + r) * nb + b);
            const float dw = __half2float(__ushort_as_half(__ldcs(d4 + (size_t) (row0 + r) * nb + b)));
#endif
            const int w0_lo = (int) (w.x) & 0x0F0F0F0F, w0_hi = (int) (w.x >> 4) & 0x0F0F0F0F;
            const int w1_lo = (int) (w.y) & 0x0F0F0F0F, w1_hi = (int) (w.y >> 4) & 0x0F0F0F0F;
            const int w2_lo = (int) (w.z) & 0x0F0F0F0F, w2_hi = (int) (w.z >> 4) & 0x0F0F0F0F;
            const int w3_lo = (int) (w.w) & 0x0F0F0F0F, w3_hi = (int) (w.w >> 4) & 0x0F0F0F0F;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                int s = __dp4a(w0_lo, a0[t][0], 0);
                s = __dp4a(w0_hi, a1[t][0], s);
                s = __dp4a(w1_lo, a0[t][1], s);
                s = __dp4a(w1_hi, a1[t][1], s);
                s = __dp4a(w2_lo, a0[t][2], s);
                s = __dp4a(w2_hi, a1[t][2], s);
                s = __dp4a(w3_lo, a0[t][3], s);
                s = __dp4a(w3_hi, a1[t][3], s);
                acc[r][t] = fmaf(dw, (float) s * da[t] - 8.0f * sa[t], acc[r][t]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < Q4S_R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0 && row0 + r < rows) out[(size_t) t * out_stride + row0 + r] = v;
        }
}

// The shared expert inside the routed experts' launches (no second stream): its gate|up as extra blocks of the router's
// launch, its swiglu and down as extra blocks of the routed gate|up's launch. Both matrices have fewer than 4096 rows:
// q8s with one row a warp, as q8s_gemv runs them alone. Its FF slice is SH_MAXF at most (model.hpp).
// Q8S_SHROWS: rows of the shared expert's down in one of its blocks (two a warp): half the blocks and half the
// per-block swiglu work, each row's sum still the same steps in the same order
constexpr int Q8S_SHROWS = Q8S_THREADS / 32 * 2;
struct ShexpUp {               // gate|up: rows 2 * ffs over the hc read's q8_1 rows y (and its split twin tq / td)
    Q8Segs w;
    int rows = 0, cols = 0, blocks = 0;   // blocks: the launch's last `blocks` blocks (0: none)
    const block_q8_1* y = nullptr;
    const int8_t* tq = nullptr;
    const float* td = nullptr;
};
struct ShexpDown {             // swiglu of gu ([T][2 * ffs]: gate, then up), as int8 per 32, then down (rows N) into w's out
    Q8Segs w;
    int rows = 0, ffs = 0;     // rows 0: none
    const float* gu = nullptr;
};
template <int T> __device__ __forceinline__ void shexp_up_block(const ShexpUp& s, int bx) {
    if (s.tq) q8s_block<T, 1, true, false>(s.w, s.rows, s.cols, s.y, s.tq, s.td, bx);
    else q8s_block<T, 1, false, false>(s.w, s.rows, s.cols, s.y, nullptr, nullptr, bx);
}
// this block's share (q8s blocks bx0, bx0 + nbx, ...) of the down rows, after the swiglu made in shared memory as
// k_swiglu_stacked makes its split twin
template <int T> __device__ void shexp_down_blocks(const ShexpDown& s, int bx0, int nbx) {
    __shared__ __align__(16) int8_t tq[T * SH_MAXF];
    __shared__ float td[T * (SH_MAXF / 32)];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = s.ffs / 32;
    for (int it = warp; it < T * nb; it += blockDim.x / 32) {
        const int t = it / nb, b = it % nb;
        const float* g = s.gu + (size_t) t * 2 * s.ffs;
        const float xi = silu_(g[b * 32 + lane]) * g[s.ffs + b * 32 + lane];
        const float amax = wmax(fabsf(xi)), d = amax / 127.0f;
        tq[t * s.ffs + b * 32 + lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
        if (lane == 0) td[t * nb + b] = __half2float(__float2half(d));
    }
    __syncthreads();
    const int nqb = (s.rows + Q8S_SHROWS - 1) / Q8S_SHROWS;
    for (int bx = bx0; bx < nqb; bx += nbx) q8s_block<T, 2, true, false>(s.w, s.rows, s.ffs, nullptr, tq, td, bx);
}

}  // namespace
