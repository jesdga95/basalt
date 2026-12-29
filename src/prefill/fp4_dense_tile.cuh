// Included inside fp4_dense.cu's private namespace.
#pragma once

// SWIGLU: a block's 128 rows are 64 gate rows and the same 64 up rows (two descriptor sets, each warp holds the gate and
// the up product of the same outputs), and the output is silu(s_gate g) (s_up u).  ADD: dst += the product.
// BF: the plain product's dst is BF16, rounded once (Add widens it, adds in fp32 and rounds once).  F32: SwiGLU's output
// is FP32 (dst), stored from the accumulators as the plain product's is.
template <int BT, bool SWIGLU, bool ADD, bool BF, bool F32>
__global__ __launch_bounds__(kThreads, 1) void kernel(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int kWarpTokens = BT / 4, kMmaTokens = kWarpTokens / 16;
    constexpr int kSlabBytes = BT * kSlabRows * 2;
    constexpr int branches = SWIGLU ? 2 : 1;
    constexpr int loaded_rows = kBR / branches;
    extern __shared__ __align__(128) unsigned char shared_bytes[];
    Shared& sh = *reinterpret_cast<Shared*>(shared_bytes);
    const CUtensorMap* a_codes_map = reinterpret_cast<const CUtensorMap*>(&p.a_codes);
    const CUtensorMap* a_scales_map = reinterpret_cast<const CUtensorMap*>(&p.a_scales);
    const CUtensorMap* b_codes_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_codes[0]),
                                         reinterpret_cast<const CUtensorMap*>(&p.b_codes[1])};
    const CUtensorMap* b_scales_map[2] = {reinterpret_cast<const CUtensorMap*>(&p.b_scales[0]),
                                          reinterpret_cast<const CUtensorMap*>(&p.b_scales[1])};
    // BF16 outputs go through the block's tile: `rows_out` rows of BT tokens, in slabs
    constexpr bool staged = (SWIGLU && !F32) || BF;
    constexpr int rows_out = SWIGLU ? kBR / 2 : kBR;
    constexpr int slabs = rows_out / kSlabRows;
    const CUtensorMap* out_map = reinterpret_cast<const CUtensorMap*>(&p.out);
    unsigned char* tile = shared_bytes;

    // token tiles fastest: the CTAs that run together share one weight tile, so the matrix is read about once
    const int tok_tile = (int) blockIdx.x % p.tok_tiles;
    const int row_begin = ((int) blockIdx.x / p.tok_tiles) * loaded_rows;
    const int token_begin = tok_tile * kBT;
    const int K = p.K;
    const int ktiles = K / 128;

    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(&sh.full[s], 1);
            mbar_init(&sh.empty[s], kConsumerWarps);
        }
        mbar_init(&sh.tile_in, 1);
        mbar_init(&sh.tile_out, kConsumerWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if (threadIdx.x < kProducerThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
        if (threadIdx.x >= 32) return;
        // the producer warp: every lane keeps the ring's pace (so the lanes can each do a share of the copies and
        // prefetches below), the first lane issues the tensor copies
        const bool lead = threadIdx.x == 0;
        const auto issue = [&](int kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.empty[stage], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                constexpr uint32_t kScaleBytes = BT * 16;
                constexpr uint32_t kTx = BT * 64 + kBR * 64 + kScaleBytes + branches * kBR * kK64 * 4;
                // a scale tile covers two K stages: fetched on the even one, the odd one expects that many bytes fewer
                const bool load_scales = (kt & 1) == 0;
                mbar_expect_tx(&sh.full[stage], load_scales ? kTx : kTx - kScaleBytes);
                tma_load_2d(sh.a_codes[stage], a_codes_map, kt * 64, token_begin, &sh.full[stage]);
#pragma unroll
                for (int b = 0; b < branches; ++b)
                    tma_load_2d(sh.b_codes[stage] + b * loaded_rows * 64, b_codes_map[b], kt * 64, row_begin,
                                &sh.full[stage]);
                if (load_scales) {
                    const int scale_tile = tok_tile * (K / 256) + kt / 2;
                    tma_load_2d(sh.a_scale4[(kt / 2) % kScaleSlots], a_scales_map, 0, scale_tile * 16, &sh.full[stage]);
                }
#pragma unroll
                for (int b = 0; b < branches; ++b) {
                    const int scale_row = ((row_begin / 128) * (K / 64) + kt * kK64) * 32;
                    tma_load_2d(sh.b_scales[stage][b], b_scales_map[b], 0, scale_row, &sh.full[stage]);
                }
            }
        };
        const int first = min(kStages, ktiles);   // the ring's first fill waits for no stage
#pragma unroll 1
        for (int kt = 0; kt < first; ++kt) issue(kt);
        if constexpr (staged) {   // the tile's token scales, 16-byte pieces, while the first stages come in
#pragma unroll
            for (int i = 0; i < BT / 4 / 32; ++i) {
                const int c = (int) threadIdx.x + i * 32;
                const int t = token_begin + c * 4;
                cp16z(sh.gs + c * 4, p.gs + t, min(max(p.tokens - t, 0), 4) * 4);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
        }
        const int fetch_at = max(first, ktiles - kFetchStages);
#pragma unroll 1
        for (int kt = first; kt < ktiles; ++kt) {
            issue(kt);
            if constexpr (ADD && BF) {
                if (kt == fetch_at) {   // the residual tile's lines (8 tokens x 2 lines a lane) toward the last level cache
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const int t = token_begin + (int) threadIdx.x * 8 + (i >> 1);
                        if (t < p.tokens)
                            asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const __nv_bfloat16*>(p.dst) + (int64_t) t * p.ld + row_begin + (i & 1) * 64) : "memory");
                    }
                }
            }
        }
        if constexpr (staged) {
            // the stages are the consumers' until every warp has left the last one; then the code stages' memory is the
            // output tile: an Add's residual comes in first, the consumers write it, and it goes out
            for (int kt = ktiles; kt < ktiles + kStages; ++kt) mbar_wait(&sh.empty[kt % kStages], 1u ^ ((kt / kStages) & 1u));
            if (lead) {
                if constexpr (ADD) {
                    mbar_expect_tx(&sh.tile_in, slabs * kSlabBytes);
#pragma unroll
                    for (int s = 0; s < slabs; ++s)
                        tma_load_2d(tile + s * kSlabBytes, out_map, row_begin + s * kSlabRows, token_begin, &sh.tile_in);
                } else {
                    mbar_arrive(&sh.tile_in);
                }
            }
            mbar_wait(&sh.tile_out, 0);
            if (lead) {
#pragma unroll
                for (int s = 0; s < slabs; ++s) tma_store_2d(out_map, row_begin + s * kSlabRows, token_begin, tile + s * kSlabBytes);
                stores_read();
            }
        }
        return;
    }

    asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" ::: "memory");
    const int ct = (int) threadIdx.x - kProducerThreads;
    const int lane = ct & 31, warp = ct >> 5;
    const int warp_m = warp >> 1, warp_n = warp & 1;   // token quarter, row half

    const int a_matrix = lane >> 3;
    const int a_row_offset = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    // One x4 load supplies two adjacent eight-row weight fragments. The upper
    // half of the warp addresses the second fragment in the same branch.
    const int b_row_offset = (lane & 7) + (lane >> 4) * 8;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row = lane >> 2;

    float acc[kMmaTokens][kMmaRows][4] = {};
    // `live` of this warp's 16-token fragments hold tokens of the call: the others run no MMA, their sums are never
    // stored, and every stored output keeps its own K order
    const auto consume = [&](const auto live) {
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
#pragma unroll
            for (int k64 = 0; k64 < kK64; ++k64) {
                unsigned af[kMmaTokens][4], bf[kMmaRows][2], asc[kMmaTokens], bsc[kMmaRows];
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
                    const int plane_row = warp_m * kWarpTokens + mm * 16;
                    const int row = plane_row + a_row_offset;
                    const int lb = k64 * 32 + a_column_byte;
                    const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                    ldmatrix_x4(af[mm][0], af[mm][1], af[mm][2], af[mm][3], smem_addr(sh.a_codes[stage] + row * 64 + pb));
                    asc[mm] = sh.a_scale4[(kt / 2) % kScaleSlots][(plane_row + sfa_row) * 4 + (kt & 1) * kK64 + k64];
                }
#pragma unroll
                for (int mn = 0; mn < kMmaRows; ++mn) {
                    constexpr int per_branch = kMmaRows / branches;
                    const int branch = mn / per_branch, fragment = mn % per_branch;
                    const int pair_row = warp_n * (kWarpRows / branches) + fragment * 8;
                    if ((mn & 1) == 0) {
                        const int row = branch * loaded_rows + pair_row + b_row_offset;
                        const int lb = k64 * 32 + b_column_byte;
                        const int pb = ((lb >> 4) ^ ((row >> 1) & 3)) * 16 + (lb & 15);
                        ldmatrix_x4(bf[mn][0], bf[mn][1], bf[mn + 1][0], bf[mn + 1][1],
                                    smem_addr(sh.b_codes[stage] + row * 64 + pb));
                    }
                    const int srow = (row_begin & 127) + pair_row + sfb_row;
                    bsc[mn] = *reinterpret_cast<const unsigned*>(sh.b_scales[stage][branch] +
                                                                 (k64 * 32 + (srow & 31)) * 16 + (srow >> 5) * 4);
                }
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm) {
                    if (mm >= decltype(live)::value) continue;
#pragma unroll
                    for (int mn = 0; mn < kMmaRows; ++mn) mma_fp4(acc[mm][mn], af[mm], bf[mn][0], bf[mn][1], asc[mm], bsc[mn]);
                }
            }
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
    };
    // A short block owns the first half of the only scale tile. The unused half is zero in
    // quantize_static's packed layout too. Each writer owns both bytes.
    const auto store_scale = [&](int t, int b, uint8_t value) {
        const int64_t tile = (int64_t) (t / kBT) * (p.q_cols / 256) + b / 16;
        uint8_t* dst = p.q_scales + tile * kScaleTileBytes + (t % kBT) * 16 + (b & 15);
        *dst = value;
        if constexpr (BT == kBT / 2) dst[BT * 16] = 0;
    };
    const int live_fragments = (p.tokens - token_begin - warp_m * kWarpTokens + 15) / 16;
    if (live_fragments > 0) {
        with_live<kMmaTokens>(live_fragments, consume);
    } else {   // no live token: the barrier protocol alone keeps the producer's refills going
#pragma unroll 1
        for (int kt = 0; kt < ktiles; ++kt) {
            const int stage = kt % kStages;
            mbar_wait(&sh.full[stage], (kt / kStages) & 1u);
            fence_reads_before_refill();
            __syncwarp();
            if (lane == 0) mbar_arrive(&sh.empty[stage]);
        }
        if constexpr (staged)
            if (lane == 0) mbar_arrive(&sh.tile_out);   // it writes nothing into the tile
        if constexpr (SWIGLU && F32)
            if (p.q_codes)   // a quantized SwiGLU: its tokens' scales of the warp's two groups are zero
                for (int i = lane; i < kWarpTokens * 2; i += 32) {
                    const int t = token_begin + warp_m * kWarpTokens + i / 2, b = (row_begin + warp_n * 32) / 16 + (i & 1);
                    store_scale(t, b, 0);
                }
        return;
    }

    // The epilogue straight from the accumulators: thread (lane) holds tokens lane / 4 and lane / 4 + 8 of each 16-token
    // fragment, weight rows 2 * (lane & 3) and +1 of each 8-row fragment.  The scale is a rounded multiply, and the
    // add after it a separate rounded add, so a column's bits do not depend on whether its tile is full.
    const float s0 = *p.ws[0];
    const float s1 = SWIGLU ? *p.ws[1] : 0.0f;
    if constexpr (staged) {
        // Into the block's tile, a token row at a time.  A token past the call has a zero scale: its rows are written
        // too (the store leaves them out), so the loops have no branch and the rows' arithmetic runs side by side.
        mbar_wait(&sh.tile_in, 0);
        [[maybe_unused]] float amax[kMmaTokens][2];   // SwiGLU: each of the thread's tokens' largest |value|
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                const float g = sh.gs[tl];
                if constexpr (SWIGLU) {
                    // the thread's pair of output fragment f: token row tl, 16-byte piece 4 warp_n + f (swizzled by the token)
                    unsigned char* pr = tile + tl * 128 + (lane & 3) * 4;
                    const float ag = __fmul_rn(g, s0), au = __fmul_rn(g, s1);
                    float m = 0.0f;
#pragma unroll
                    for (int f = 0; f < 4; ++f) {
                        float v[2];
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], ag);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[e] = __fmul_rn(kernels::silu_quotient(gg), uu);
                        }
                        const __nv_bfloat162 hv = __floats2bfloat162_rn(v[0], v[1]);   // the amax is of the stored values
                        m = fmaxf(m, fmaxf(fabsf(__low2float(hv)), fabsf(__high2float(hv))));
                        *reinterpret_cast<__nv_bfloat162*>(pr + (((warp_n * 4 + f) ^ (tl & 7)) << 4)) = hv;
                    }
                    amax[mm][h] = m;
                } else {
                    // the thread's pair of fragment f: the warp's slab, token row tl, 16-byte piece f (swizzled by the token)
                    unsigned char* pr = tile + warp_n * kSlabBytes + tl * 128 + (lane & 3) * 4;
                    const float alpha = __fmul_rn(g, s0);
                    float2 res[kMmaRows];   // Add: every residual pair read before any is written back
                    if constexpr (ADD) {
#pragma unroll
                        for (int f = 0; f < kMmaRows; ++f)
                            res[f] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)));
                    }
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) {
                        float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                        if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                        *reinterpret_cast<__nv_bfloat162*>(pr + ((f ^ (tl & 7)) << 4)) = __floats2bfloat162_rn(v.x, v.y);
                    }
                }
            }
        // the tile's writes (generic proxy) are ordered before the store's async-proxy read
        fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) mbar_arrive(&sh.tile_out);
        if constexpr (SWIGLU) {
            if (p.amax) {   // each token's largest |value|: the four lanes of the token, then one atomic (max is exact)
#pragma unroll
                for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                        float m = amax[mm][h];
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        if ((lane & 3) == 0 && t < p.tokens) atomicMax(reinterpret_cast<int*>(p.amax + t), __float_as_int(m));
                    }
            }
        }
    } else {
#pragma unroll
        for (int mm = 0; mm < kMmaTokens; ++mm)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = token_begin + warp_m * kWarpTokens + mm * 16 + (lane >> 2) + 8 * h;
                // a quantized SwiGLU runs every token of the tile, as zeros past the call's (their group shuffles take
                // the whole warp, and their scales are zero)
                const bool live = t < p.tokens;
                if (!live && !(SWIGLU && p.q_codes)) continue;
                const float g = live ? p.gs[t] : 0.0f;
                float* out = p.dst + (int64_t) t * p.ld;
                const float alpha = __fmul_rn(g, s0);
                if constexpr (SWIGLU) {   // gate fragments f, up fragments f + 4: output rows warp_n 32 + 8 f
                    const float au = __fmul_rn(g, s1);
                    const int o0 = row_begin + warp_n * 32 + 2 * (lane & 3);
                    float v[4][2];
#pragma unroll
                    for (int f = 0; f < 4; ++f)
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const float gg = __fmul_rn(acc[mm][f][2 * h + e], alpha);
                            const float uu = __fmul_rn(acc[mm][f + 4][2 * h + e], au);
                            v[f][e] = live ? __fmul_rn(kernels::silu_quotient(gg), uu) : 0.0f;   // (a dead fragment's sums are not set)
                        }
                    if (!p.q_codes) {
#pragma unroll
                        for (int f = 0; f < 4; ++f) *reinterpret_cast<float2*>(out + o0 + 8 * f) = make_float2(v[f][0], v[f][1]);
                        continue;
                    }
                    // quantize_static's arithmetic on the warp's two groups of 16 outputs (fragments 0-1 and 2-3): the
                    // four lanes of the token hold pairs 4 f' + (lane & 3) of a group, codes byte (lane & 3) and 4 + (lane & 3)
                    const float qg = *p.q_g, raw_inv_g = qg > 0.0f ? 1.0f / qg : 0.0f, inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
#pragma unroll
                    for (int grp = 0; grp < 2; ++grp) {
                        float m = 0.0f;
#pragma unroll
                        for (int f = 2 * grp; f < 2 * grp + 2; ++f) m = fmaxf(m, fmaxf(fabsf(v[f][0]), fabsf(v[f][1])));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                        const float sd_g = sd * qg;
                        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
                        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                        uint32_t w[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            const int f = 2 * grp + k;
                            unsigned short c;
                            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                                : "=h"(c) : "f"(v[f][0] * inv), "f"(v[f][1] * inv));   // the first source is the high nibble
                            w[k] = (uint32_t) (c & 0xff) << (8 * (lane & 3));
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 1);
                            w[k] |= __shfl_xor_sync(0xffffffffu, w[k], 2);
                        }
                        const int b = (row_begin + warp_n * 32) / 16 + grp;   // the group's index in the row
                        if ((lane & 3) == grp) {
                            if (live) *reinterpret_cast<uint2*>(p.q_codes + (int64_t) t * (p.q_cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                            store_scale(t, b, (uint8_t) sb);
                        }
                    }
                    if (live && row_begin == 0 && warp_n == 0 && (lane & 3) == 0) p.q_gs[t] = qg;
                    continue;
                }
                const int r0 = row_begin + warp_n * kWarpRows + 2 * (lane & 3);
                float2 res[kMmaRows];   // ADD: every residual pair loaded before any is written back
                if constexpr (ADD) {
#pragma unroll
                    for (int f = 0; f < kMmaRows; ++f) res[f] = __ldcg(reinterpret_cast<const float2*>(out + r0 + 8 * f));
                }
#pragma unroll
                for (int f = 0; f < kMmaRows; ++f) {
                    float2 v = make_float2(__fmul_rn(acc[mm][f][2 * h], alpha), __fmul_rn(acc[mm][f][2 * h + 1], alpha));
                    if constexpr (ADD) v = make_float2(__fadd_rn(res[f].x, v.x), __fadd_rn(res[f].y, v.y));
                    *reinterpret_cast<float2*>(out + r0 + 8 * f) = v;
                }
            }
    }
#else
    (void) p;
#ifdef __CUDA_ARCH__
    if (blockIdx.x == 0 && threadIdx.x == 0)
        printf("fp4 dense: TMA/NVFP4 block-scaled MMA kernel requires sm_100+ (built for sm_%d)\n", __CUDA_ARCH__ / 10);
#endif
    __trap();
#endif
}
