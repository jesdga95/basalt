// Included inside dflash2.cu's private namespace.
#pragma once

// ---- barrier-minimal exact Q8-rescored Top-16 + full-vocab tail LSE extraction ---------------------------------------

__device__ __forceinline__ int q80_word(const uint8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// A lane's share of a head row's dot with x (the warp sums the lanes' shares).
__device__ __forceinline__ float q80_lane_dot(const uint8_t* __restrict__ w, const Q81* x, int nb, int lane) {
    const int k = 2 * (lane & 3);
    float s = 0.f;
    for (int b = lane >> 2; b < nb; b += 8) {
        const uint8_t* blk = w + (size_t) b * kQ8Block;
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int sumi = __dp4a(q80_word(blk + 2, k), xq[k], 0);
        sumi = __dp4a(q80_word(blk + 2, k + 1), xq[k + 1], sumi);
        s += __half2float(*reinterpret_cast<const __half*>(blk)) * __low2float(x[b].ds) * (float) sumi;
    }
    return s;
}

__device__ __forceinline__ float q8p_lane_dot(const void* __restrict__ planes, int64_t n_vocab, int64_t v, const Q81* x,
                                              int nb, int lane) {
    const int n_in = nb * 32;
    const int8_t* codes = static_cast<const int8_t*>(planes) + v * n_in;
    const __half* scales = reinterpret_cast<const __half*>(static_cast<const int8_t*>(planes) + n_vocab * n_in) + v * nb;
    const int half_b = lane & 1;
    float s = 0.f;
    for (int b = lane >> 1; b < nb; b += 16) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(codes + b * 32 + half_b * 16));
        const int* xq = reinterpret_cast<const int*>(x[b].qs) + half_b * 4;
        int sumi = __dp4a(q.x, xq[0], 0);
        sumi = __dp4a(q.y, xq[1], sumi);
        sumi = __dp4a(q.z, xq[2], sumi);
        sumi = __dp4a(q.w, xq[3], sumi);
        s += __half2float(__ldg(scales + b)) * __low2float(x[b].ds) * (float) sumi;
    }
    return s;
}

// Stage 1: grid (rows, chunks), 256 threads = 8 warps. Each warp extracts its exact Top-16 via pure warp shuffles (0 CTA
// barriers), then 128 threads rank the 128 warp winners in parallel (1 barrier), while computing chunk softcapped LSE.
__global__ void __launch_bounds__(256) top16_part_kernel(const float* logits, int n_vocab, int64_t ld, float cap,
                                                         float2* part, float2* part_lse) {
    __shared__ float w_val[8 * kDf2TopK];
    __shared__ int w_id[8 * kDf2TopK];
    __shared__ float lse_sh[8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x, chunk = (int) blockIdx.y;
    const int c0 = chunk * kTopChunk;
    const float* row = logits + (int64_t) r * ld;

    pdl_wait();
    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_vocab) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            if (part_lse) tm = fmaxf(tm, softcap_val(v, cap));
        } else {
            vals[j] = -INFINITY;
        }
    }

    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                if (better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kDf2TopK + k] = bv;
            w_id[warp * kDf2TopK + k] = bi;
        }
    }
    if (part_lse) {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
    __syncthreads();
    pdl_launch_dependents();

    float2* dst = part + ((int64_t) r * gridDim.y + chunk) * kDf2TopK;
    if (tid < 8 * kDf2TopK) {
        const float mv = w_val[tid];
        const int mi = w_id[tid];
        int rk = 0;
        for (int j = 0; j < 8 * kDf2TopK; ++j)
            if (strict_better(w_val[j], w_id[j], j, mv, mi, tid)) ++rk;
        if (rk < kDf2TopK) dst[rk] = make_float2(mv, __int_as_float(mi));
    }

    if (part_lse) {
        float cm = lse_sh[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
        float tl = 0.f;
        if (isfinite(cm)) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int col = c0 + j * 256 + tid;
                if (col < n_vocab) tl += __expf(softcap_val(vals[j], cap) - cm);
            }
        }
        const float wl = warp_sum(tl);
        __syncthreads();
        if (lane == 0) lse_sh[warp] = wl;
        __syncthreads();
        if (tid == 0) {
            float sl = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) sl += lse_sh[w];
            part_lse[(int64_t) r * gridDim.y + chunk] = make_float2(cm, sl);
        }
    }
}

// Stage 2: grid (rows), 512 threads = 16 warps. The chunks' candidates are sorted in shared memory (bitonic, by logit
// then id: the order the unrescored path keeps and the rescore draws its 64 from); each warp rescores 4 of the best 64,
// their head rows read together.
__global__ void __launch_bounds__(512) top16_rescore_kernel(const float2* part, const float2* part_lse, int chunks,
                                                            const void* __restrict__ head_q8, bool head_planes,
                                                            const Q81* hq, int n_vocab, float cap, int32_t* cand_out,
                                                            float* tail_lse_out, const int32_t* __restrict__ col_map,
                                                            int n_cols) {
    constexpr int kSlots = 64 * kDf2TopK;   // 1024: every chunk's 16, then empty slots
    __shared__ float all_v[kSlots];
    __shared__ int all_id[kSlots];
    __shared__ int cand64_id[kDf2Rescore];
    __shared__ float cand64_v[kDf2Rescore];
    __shared__ float cand64_unary[kDf2Rescore];
    __shared__ float win16_unary[kDf2TopK];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;
    __shared__ Q81 xh_sh[kHeadNb];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r = (int) blockIdx.x;
    const int n_cand = chunks * kDf2TopK;
    const int n_rescore = head_q8 ? kDf2Rescore : kDf2TopK;
    const float2* src = part + (int64_t) r * n_cand;

    pdl_wait();
    for (int idx = tid; idx < kSlots; idx += 512) {
        float vo = -INFINITY;
        int io = 0x7fffffff;
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int col = __float_as_int(p.y);
            const int id = col_map ? (col >= 0 && col < n_cols ? __ldg(col_map + col) : -1) : col;
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            }
        }
        all_v[idx] = vo;
        all_id[idx] = io;
    }

    if (head_q8) {
        const Q81* xh_g = hq + (int64_t) r * kHeadNb;
        for (int k = tid; k < kHeadNb * 9; k += 512)
            reinterpret_cast<int*>(xh_sh)[k] = reinterpret_cast<const int*>(xh_g)[k];
    }

    if (tail_lse_out && part_lse && warp == 15) {
        const float2* lr = part_lse + (int64_t) r * chunks;
        const int c0 = lane, c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    // the best first; equal (logit, id) pairs are empty slots, alike in every field
    for (int k = 2; k <= kSlots; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int i = 2 * tid - (tid & (j - 1)), o = i + j;
            const float vi = all_v[i], vo = all_v[o];
            const int ii = all_id[i], io = all_id[o];
            if (((i & k) == 0) == better_cand(vo, io, vi, ii)) {
                all_v[i] = vo;
                all_id[i] = io;
                all_v[o] = vi;
                all_id[o] = ii;
            }
            __syncthreads();
        }
    if (tid < kDf2Rescore) {
        const bool in = tid < n_rescore;
        cand64_id[tid] = in ? all_id[tid] : 0x7fffffff;
        cand64_v[tid] = in ? all_v[tid] : -INFINITY;
        cand64_unary[tid] = in ? all_v[tid] : -INFINITY;
    }
    __syncthreads();

    int32_t* out = cand_out + (int64_t) r * 2 * kDf2TopK;
    if (!head_q8) {
        pdl_launch_dependents();
        if (tid < kDf2TopK) {
            out[tid] = cand64_id[tid];
            out[kDf2TopK + tid] = __float_as_int(cand64_v[tid]);
        }
        if (tail_lse_out && warp == 0) {
            const float m_all = m_all_sh;
            const float u = (lane < kDf2TopK && cand64_id[lane] < n_vocab) ? cand64_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
        return;
    }

    {
        constexpr int kPer = kDf2Rescore / 16;
        float part_dot[kPer];
#pragma unroll
        for (int u = 0; u < kPer; ++u) {
            const int id = cand64_id[warp + 16 * u];
            const int v = id >= 0 && id < n_vocab ? id : 0;
            part_dot[u] = head_planes
                              ? q8p_lane_dot(head_q8, n_vocab, v, xh_sh, kHeadNb, lane)
                              : q80_lane_dot(static_cast<const uint8_t*>(head_q8) + (size_t) v * kQ8Row, xh_sh, kHeadNb, lane);
        }
#pragma unroll
        for (int u = 0; u < kPer; ++u) {
            const int c = warp + 16 * u;
            const int id = cand64_id[c];
            const float ex = warp_sum(part_dot[u]);
            if (lane == 0) cand64_v[c] = id >= 0 && id < n_vocab ? ex : -INFINITY;
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    if (tid < kDf2Rescore) {
        const float mv = cand64_v[tid];
        const int mi = cand64_id[tid] < n_vocab ? cand64_id[tid] : 0x7fffffff;
        int rk = 0;
        for (int j = 0; j < kDf2Rescore; ++j) {
            const int ji = cand64_id[j] < n_vocab ? cand64_id[j] : 0x7fffffff;
            if (strict_better(cand64_v[j], ji, j, mv, mi, tid)) ++rk;
        }
        if (rk < kDf2TopK) {
            out[rk] = mi;
            out[kDf2TopK + rk] = __float_as_int(mv);
            win16_unary[rk] = mi < n_vocab ? cand64_unary[tid] : -INFINITY;
        }
    }
    if (tail_lse_out) {
        __syncthreads();
        if (warp == 0) {
            const float m_all = m_all_sh;
            const float u = lane < kDf2TopK ? win16_unary[lane] : -INFINITY;
            const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.f;
            const float s16 = warp_sum(term);
            if (lane == 0) {
                tail_lse_out[2 * r] = m_all;
                tail_lse_out[2 * r + 1] = fmaxf(0.f, l_all_sh - s16);
            }
        }
    }
}
