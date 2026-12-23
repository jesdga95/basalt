// src/kernels/cuda/head_topk_hi6.cuh - lossless 6-bit (i8p::hi6) screening pass for head_topk.cu.
//
// Reads nib + top (96 of 128 bytes per tile, skipping the 2-bit low plane), computes error-bounded [lo, hi] logit
// intervals using exact int8_t q_hi = 4 * u_hi - 128 on BF16 tensor cores, picks each column's exact 16th-largest
// disjoint producer lower bound (deterministic, zero atomicAdd / memset), then runs exact full-code MMA only on tiles
// containing rows with !(hi < thr[col]). Guarantees bitwise-identical top-16 IDs and scores to topk_sliced_kernel.
#pragma once

namespace basalt::kernels::head_topk {
namespace {

constexpr int64_t kHi6MinRows = 65536;

// Decode 96-byte nib+top planes into signed int8_t q_hi = 4 * u_hi - 128 in place (exact in int8_t and BF16).
__device__ __forceinline__ uint32_t hi6_word_to_qhi(uint32_t h) { return ((h << 2) & 0xfcfcfcfcu) ^ 0x80808080u; }

template <int Capacity>
__global__ __launch_bounds__(kSlicedWarps * 32, 3) void hi6_screen_kernel(
    const __nv_bfloat16* __restrict__ hidden, Map map, const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ row_scales, const int32_t* __restrict__ row_ids, int valid_rows,
    float* __restrict__ bounds_hi, float* __restrict__ partial_lo, int producer_groups, int columns) {
    constexpr int kTileK = kSlicedTileK, kWarps = kSlicedWarps, kRows = kSlicedTileRows;
    constexpr int kBlockK = kSlicedBlockK, kGroups = kHidden / kBlockK, kTileCols = Capacity;
    constexpr int kTokenMmas = kTileCols / 8, kRowTiles = kSlicedRows / kRows, kRowsPerLoaderWarp = kRows / kWarps;
    constexpr int kM = kRows / 16;
    static_assert(kHidden % kBlockK == 0 && kBlockK % 128 == 0 && Capacity % 8 == 0);
    union SharedStorage {
        struct {
            uint8_t codes[kRows][kBlockK];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
        } staging;
        float partial[kWarps * kM * kTokenMmas * 32 * 4 + kRows * kTileCols];
    };
    struct Meta {
        float off_lo[Capacity], off_hi[Capacity], lo_max[Capacity];
        int bad[Capacity];
    };
    __shared__ __align__(16) SharedStorage shared;
    __shared__ Meta meta;
    auto& code_shared = shared.staging.codes;
    auto& x_shared = shared.staging.activations;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_k_offset = ((lane >> 3) & 1) << 3, warp_k0 = warp * kTileK;
    if (tid < Capacity) meta.lo_max[tid] = -INFINITY;

    const auto stage_codes_hi6 = [&](int row_begin, int group_k0) {
        constexpr int kTiles = kBlockK / 128;
        constexpr int kChunksPerGroup = kTiles * 6;   // 4 nib + 2 top 16-byte chunks per 128-byte tile (skips low)
#pragma unroll
        for (int row_item = 0; row_item < kRowsPerLoaderWarp; ++row_item) {
            const int local_row = warp * kRowsPerLoaderWarp + row_item;
            const int row = max(head_row(row_ids, row_begin + local_row), 0);
            for (int ci = lane; ci < kChunksPerGroup; ci += 32) {
                const int tile = ci / 6, c = ci - tile * 6;
                const int logical_chunk = tile * 8 + c;
                const int swizzled_chunk = logical_chunk ^ (local_row & 7);
                cp_async_cg(&code_shared[local_row][swizzled_chunk * 16],
                            weight_codes + (int64_t) row * kHidden + group_k0 + logical_chunk * 16);
            }
        }
    };
    __syncthreads();
    stage_codes_hi6((int) blockIdx.x * kSlicedRows, 0);
    pdl_wait();

    // Per-column exact sign sums and error padding in double (once per block, 2048 BF16 elements/col).
    for (int col = warp; col < columns; col += kWarps) {
        const int source = map.row(col);
        double sp = 0.0, sn = 0.0;
        int any_bad = 0;
        for (int k = lane; k < kHidden; k += 32) {
            const float v = __bfloat162float(hidden[(int64_t) source * kHidden + k]);
            if (!isfinite(v)) any_bad = 1;
            else if (v > 0.0f) sp += (double) v;
            else sn += (double) v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sp += __shfl_xor_sync(0xffffffffu, sp, o);
            sn += __shfl_xor_sync(0xffffffffu, sn, o);
        }
        any_bad = __any_sync(0xffffffffu, any_bad);
        if (lane == 0) {
            const double sabs = sp - sn;
            const bool bad = any_bad != 0 || !isfinite(sabs);
            meta.bad[col] = bad ? 1 : 0;
            const double pad = 0.02 * sabs;   // well above worst-case BF16 mma rounding over K=2048
            meta.off_lo[col] = bad ? 0.0f : (float) (3.0 * sn - pad);
            meta.off_hi[col] = bad ? 0.0f : (float) (3.0 * sp + pad);
        }
    }
    __syncthreads();

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin = (int) blockIdx.x * kSlicedRows + row_tile * kRows;
        const auto stage_activation = [&](int group_k0) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column = item / (kTileK / 8);
                const int k8 = item - column * (kTileK / 8);
                const int source = map.row(column < columns ? column : 0);
                cp_async_ca(&x_shared[warp][column * kTileK + swizzle_xor_64(column, k8 * 8)],
                            hidden + (int64_t) source * kHidden + group_k0 + warp * kTileK + k8 * 8, column < columns ? 16 : 0);
            }
        };
        const auto decode_hi6 = [&]() {
            static_assert(kRows * (kBlockK / 32) % (kWarps * 32) == 0, "blocks a thread");
#pragma unroll
            for (int item = tid; item < kRows * (kBlockK / 32); item += kWarps * 32) {
                const int local_row = item / (kBlockK / 32), b = item % (kBlockK / 32), tile = b / 4, j = b % 4;
                const auto at = [&](int logical) {
                    return &code_shared[local_row][(((logical >> 4) ^ (local_row & 7)) << 4) + (logical & 15)];
                };
                i8p::Block blk;
                blk.nib = *reinterpret_cast<const uint4*>(at(128 * tile + 16 * j));
                blk.top = *reinterpret_cast<const uint2*>(at(128 * tile + 64 + 8 * j));
                uint32_t h[8];
                i8p::hi6(blk, h);
                __syncwarp();
                *reinterpret_cast<uint4*>(at(32 * b)) = make_uint4(
                    hi6_word_to_qhi(h[0]), hi6_word_to_qhi(h[1]), hi6_word_to_qhi(h[2]), hi6_word_to_qhi(h[3]));
                *reinterpret_cast<uint4*>(at(32 * b + 16)) = make_uint4(
                    hi6_word_to_qhi(h[4]), hi6_word_to_qhi(h[5]), hi6_word_to_qhi(h[6]), hi6_word_to_qhi(h[7]));
            }
        };
        float accumulators[kM][kTokenMmas][4] = {};
        if (row_tile > 0) stage_codes_hi6(row_begin, 0);
        stage_activation(0);
        cp_commit();
        cp_wait_all();
        __syncthreads();
        decode_hi6();
        __syncthreads();
#pragma unroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col = k_step * 16 + lid * 2;
                const auto load_pair = [&](int local_row, int col) {
                    const int chunk = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const uint16_t*>(&code_shared[local_row][offset]);
                };
#pragma unroll
                for (int m = 0; m < kM; ++m) {
                    const unsigned a0 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col));
                    const unsigned a1 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col));
                    const unsigned a2 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col + 8));
                    const unsigned a3 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col + 8));
#pragma unroll
                    for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                        unsigned b0, b1;
                        const int row = token_mma * 8 + b_row;
                        ldmatrix_x2(b0, b1, smem_addr(&x_shared[warp][row * kTileK + swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                        mma_bf16(accumulators[m][token_mma], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if (group_index + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (group_index + 1) * kBlockK;
                stage_codes_hi6(row_begin, next_k0);
                stage_activation(next_k0);
                cp_commit();
                cp_wait_all();
                __syncthreads();
                decode_hi6();
                __syncthreads();
            }
        }
        __syncthreads();
        float* partial = shared.partial;
        const auto slot = [&](int w, int m, int token_mma) { return partial + (((w * kM + m) * kTokenMmas + token_mma) * 32 + lane) * 4; };
        float* dots = partial + kWarps * kM * kTokenMmas * 32 * 4;
        if ((warp & 1) != 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                        make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                    accumulators[m][token_mma][3]);
        }
        __syncthreads();
        if ((warp & 1) == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const float4 partner = *reinterpret_cast<const float4*>(slot(warp + 1, m, token_mma));
                    accumulators[m][token_mma][0] += partner.x;
                    accumulators[m][token_mma][1] += partner.y;
                    accumulators[m][token_mma][2] += partner.z;
                    accumulators[m][token_mma][3] += partner.w;
                    if (warp != 0)
                        *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                            make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                        accumulators[m][token_mma][3]);
                }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m) {
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    float4 sum = make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1],
                                             accumulators[m][token_mma][2], accumulators[m][token_mma][3]);
#pragma unroll
                    for (int split = 2; split < kWarps; split += 2) {
                        const float4 value = *reinterpret_cast<const float4*>(slot(split, m, token_mma));
                        sum.x += value.x;
                        sum.y += value.y;
                        sum.z += value.z;
                        sum.w += value.w;
                    }
                    const int column0 = token_mma * 8 + 2 * lid, r0 = 16 * m + gid;
                    dots[r0 * kTileCols + column0] = sum.x;
                    dots[(r0 + 8) * kTileCols + column0] = sum.z;
                    dots[r0 * kTileCols + column0 + 1] = sum.y;
                    dots[(r0 + 8) * kTileCols + column0 + 1] = sum.w;
                }
            }
        }
        __syncthreads();
        for (int column = warp; column < columns; column += kWarps) {
            const float o_lo = meta.off_lo[column], o_hi = meta.off_hi[column];
            const bool col_bad = meta.bad[column] != 0;
            float lm = -INFINITY;
            const int row = row_begin + lane;
            const int head = row < valid_rows ? head_row(row_ids, row) : -1;
            float hi_s = -INFINITY;
            if (head >= 0) {
                const float swr = row_scales[head];
                const float d = dots[lane * kTileCols + column];
                if (col_bad || !isfinite(swr) || !isfinite(d)) {
                    hi_s = INFINITY;
                } else {
                    const float a = (d + o_lo) * swr, b = (d + o_hi) * swr;
                    float lo_s = fminf(a, b);
                    hi_s = fmaxf(a, b);
                    if (!isfinite(lo_s) || !isfinite(hi_s)) {
                        lo_s = -INFINITY;
                        hi_s = INFINITY;
                    } else {
                        lo_s -= fabsf(lo_s) * 1e-5f;
                        hi_s += fabsf(hi_s) * 1e-5f;
                    }
                    lm = lo_s;
                }
            }
            if (row < valid_rows) bounds_hi[(int64_t) column * valid_rows + row] = hi_s;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
            if (lane == 0 && lm > meta.lo_max[column]) meta.lo_max[column] = lm;
        }
        __syncthreads();
    }
    if (tid < columns) partial_lo[(int64_t) tid * producer_groups + blockIdx.x] = meta.lo_max[tid];
}

// One block per column: exact 16th-largest disjoint producer lower bound (deterministic, zero memset / atomicAdd).
__global__ __launch_bounds__(256) void hi6_thr_kernel(const float* __restrict__ partial_lo, int producer_groups,
                                                      float* __restrict__ lo_thr) {
    constexpr int kWarps = 8;
    __shared__ uint64_t warp_top[kWarps][kTop];
    __shared__ typename PairSort::TempStorage sort[kWarps];
    const int col = (int) blockIdx.x, tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float* in = partial_lo + (int64_t) col * producer_groups;
    uint64_t best[1] = {0};
    if (lane < kTop) warp_top[warp][lane] = 0;
    __syncwarp();
    const int per_warp = (producer_groups + kWarps - 1) / kWarps;
    const int p0 = warp * per_warp, p1 = min(producer_groups, p0 + per_warp);
    for (int base = p0; base < p1; base += kTop) {
        if (lane < kTop) {
            const int p = base + lane;
            const float v = p < p1 ? in[p] : -INFINITY;
            best[0] = (p < p1 && v > -INFINITY && isfinite(v)) ? order_key(v, p) : 0;
        } else {
            best[0] = warp_top[warp][lane - kTop];
        }
        __syncwarp();
        PairSort(sort[warp]).Sort(best, Greater{});
        if (lane < kTop) warp_top[warp][lane] = best[0];
        __syncwarp();
    }
    __syncthreads();
    if (warp != 0) return;
    uint64_t merged[1] = {0};
    if (lane < kTop) merged[0] = warp_top[0][lane];
    __syncwarp();
    for (int w = 1; w < kWarps; ++w) {
        if (lane < kTop) merged[0] = warp_top[w][lane];
        else merged[0] = warp_top[0][lane - kTop];
        __syncwarp();
        PairSort(sort[0]).Sort(merged, Greater{});
        if (lane < kTop) warp_top[0][lane] = merged[0];
        __syncwarp();
    }
    if (lane == 0) {
        const uint64_t k16 = warp_top[0][kTop - 1];
        lo_thr[col] = (producer_groups >= kTop && k16 != 0) ? score_of(k16) : -INFINITY;
    }
}

// Exact full-code pass over surviving rows only; skips entire 32-row tiles with zero survivors.
template <int Capacity>
__global__ __launch_bounds__(kSlicedWarps * 32, 3) void hi6_exact_kernel(
    const __nv_bfloat16* __restrict__ hidden, Map map, const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ row_scales, const int32_t* __restrict__ row_ids, int valid_rows,
    const float* __restrict__ bounds_hi, const float* __restrict__ lo_thr, uint64_t* __restrict__ partial_keys,
    int producer_groups, int columns) {
    constexpr int kTileK = kSlicedTileK, kWarps = kSlicedWarps, kRows = kSlicedTileRows;
    constexpr int kBlockK = kSlicedBlockK, kGroups = kHidden / kBlockK, kTileCols = Capacity;
    constexpr int kTokenMmas = kTileCols / 8, kRowTiles = kSlicedRows / kRows, kRowsPerLoaderWarp = kRows / kWarps;
    constexpr int kM = kRows / 16;
    static_assert(kHidden % kBlockK == 0 && Capacity % 8 == 0);
    union SharedStorage {
        struct {
            uint8_t codes[kRows][kBlockK];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
        } staging;
        float partial[kWarps * kM * kTokenMmas * 32 * 4 + kRows * kTileCols];
    };
    struct TopK {
        uint64_t top_keys[Capacity][kTop];
        float thr[Capacity];
        uint8_t active_row[kRows];
        typename PairSort::TempStorage sort[kWarps];
    };
    __shared__ __align__(16) SharedStorage shared;
    __shared__ TopK topk;
    auto& code_shared = shared.staging.codes;
    auto& x_shared = shared.staging.activations;
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, lid = lane & 3;
    const int b_row = lane & 7, b_k_offset = ((lane >> 3) & 1) << 3, warp_k0 = warp * kTileK;
    for (int p = tid; p < Capacity * kTop; p += blockDim.x) topk.top_keys[p / kTop][p % kTop] = 0;
    pdl_wait();
    if (tid < columns) topk.thr[tid] = lo_thr[tid];
    __syncthreads();

    for (int row_tile = 0; row_tile < kRowTiles; ++row_tile) {
        const int row_begin = (int) blockIdx.x * kSlicedRows + row_tile * kRows;
        int my_active = 0;
        if (tid < kRows) {
            const int row = row_begin + tid;
            const int head = row < valid_rows ? head_row(row_ids, row) : -1;
            if (head >= 0) {
                for (int c = 0; c < columns; ++c)
                    if (!(bounds_hi[(int64_t) c * valid_rows + row] < topk.thr[c])) { my_active = 1; break; }
            }
            topk.active_row[tid] = (uint8_t) my_active;
        }
        if (!__syncthreads_or(my_active)) continue;
        const auto stage_codes = [&](int group_k0) {
#pragma unroll
            for (int row_item = 0; row_item < kRowsPerLoaderWarp; ++row_item) {
                const int local_row = warp * kRowsPerLoaderWarp + row_item;
                if (!topk.active_row[local_row]) continue;
                const int row = max(head_row(row_ids, row_begin + local_row), 0);
                for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                    const int swizzled_chunk = chunk ^ (local_row & 7);
                    cp_async_cg(&code_shared[local_row][swizzled_chunk * 16],
                                weight_codes + (int64_t) row * kHidden + group_k0 + chunk * 16);
                }
            }
        };
        const auto stage_activation = [&](int group_k0) {
            constexpr int kItems = Capacity * (kTileK / 8);
            for (int item = lane; item < kItems; item += 32) {
                const int column = item / (kTileK / 8);
                const int k8 = item - column * (kTileK / 8);
                const int source = map.row(column < columns ? column : 0);
                cp_async_ca(&x_shared[warp][column * kTileK + swizzle_xor_64(column, k8 * 8)],
                            hidden + (int64_t) source * kHidden + group_k0 + warp * kTileK + k8 * 8, column < columns ? 16 : 0);
            }
        };
        const auto decode_codes = [&]() {
            static_assert(kRows * (kBlockK / 32) % (kWarps * 32) == 0, "blocks a thread");
#pragma unroll
            for (int item = tid; item < kRows * (kBlockK / 32); item += kWarps * 32) {
                const int local_row = item / (kBlockK / 32), b = item % (kBlockK / 32), tile = b / 4, j = b % 4;
                const bool live = topk.active_row[local_row] != 0;
                const auto at = [&](int logical) {
                    return &code_shared[local_row][(((logical >> 4) ^ (local_row & 7)) << 4) + (logical & 15)];
                };
                uint32_t q[8];
                if (live) {
                    i8p::Block blk;
                    blk.nib = *reinterpret_cast<const uint4*>(at(128 * tile + 16 * j));
                    blk.top = *reinterpret_cast<const uint2*>(at(128 * tile + 64 + 8 * j));
                    blk.low = *reinterpret_cast<const uint2*>(at(128 * tile + 96 + 8 * j));
                    i8p::codes(blk, q);
                }
                __syncwarp();
                if (live) {
                    *reinterpret_cast<uint4*>(at(32 * b)) = make_uint4(q[0], q[1], q[2], q[3]);
                    *reinterpret_cast<uint4*>(at(32 * b + 16)) = make_uint4(q[4], q[5], q[6], q[7]);
                }
            }
        };
        float accumulators[kM][kTokenMmas][4] = {};
        stage_codes(0);
        stage_activation(0);
        cp_commit();
        cp_wait_all();
        __syncthreads();
        decode_codes();
        __syncthreads();
#pragma unroll
        for (int group_index = 0; group_index < kGroups; ++group_index) {
#pragma unroll
            for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
                const int code_col = k_step * 16 + lid * 2;
                const auto load_pair = [&](int local_row, int col) {
                    const int chunk = (warp_k0 + col) >> 4;
                    const int offset = (chunk ^ (local_row & 7)) * 16 + (col & 15);
                    return (unsigned) *reinterpret_cast<const uint16_t*>(&code_shared[local_row][offset]);
                };
#pragma unroll
                for (int m = 0; m < kM; ++m) {
                    const unsigned a0 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col));
                    const unsigned a1 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col));
                    const unsigned a2 = i8x2_to_bf16x2(load_pair(16 * m + gid, code_col + 8));
                    const unsigned a3 = i8x2_to_bf16x2(load_pair(16 * m + gid + 8, code_col + 8));
#pragma unroll
                    for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                        unsigned b0, b1;
                        const int row = token_mma * 8 + b_row;
                        ldmatrix_x2(b0, b1, smem_addr(&x_shared[warp][row * kTileK + swizzle_xor_64(row, k_step * 16 + b_k_offset)]));
                        mma_bf16(accumulators[m][token_mma], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if (group_index + 1 < kGroups) {
                __syncthreads();
                const int next_k0 = (group_index + 1) * kBlockK;
                stage_codes(next_k0);
                stage_activation(next_k0);
                cp_commit();
                cp_wait_all();
                __syncthreads();
                decode_codes();
                __syncthreads();
            }
        }
        __syncthreads();
        float* partial = shared.partial;
        const auto slot = [&](int w, int m, int token_mma) { return partial + (((w * kM + m) * kTokenMmas + token_mma) * 32 + lane) * 4; };
        float* scores = partial + kWarps * kM * kTokenMmas * 32 * 4;
        if ((warp & 1) != 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                        make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                    accumulators[m][token_mma][3]);
        }
        __syncthreads();
        if ((warp & 1) == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m)
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const float4 partner = *reinterpret_cast<const float4*>(slot(warp + 1, m, token_mma));
                    accumulators[m][token_mma][0] += partner.x;
                    accumulators[m][token_mma][1] += partner.y;
                    accumulators[m][token_mma][2] += partner.z;
                    accumulators[m][token_mma][3] += partner.w;
                    if (warp != 0)
                        *reinterpret_cast<float4*>(slot(warp, m, token_mma)) =
                            make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1], accumulators[m][token_mma][2],
                                        accumulators[m][token_mma][3]);
                }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                const int top_row = head_row(row_ids, row_begin + 16 * m + gid), bot_row = head_row(row_ids, row_begin + 16 * m + gid + 8);
                const float top_scale = top_row >= 0 ? row_scales[top_row] : 0.0f;
                const float bot_scale = bot_row >= 0 ? row_scales[bot_row] : 0.0f;
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    float4 sum = make_float4(accumulators[m][token_mma][0], accumulators[m][token_mma][1],
                                             accumulators[m][token_mma][2], accumulators[m][token_mma][3]);
#pragma unroll
                    for (int split = 2; split < kWarps; split += 2) {
                        const float4 value = *reinterpret_cast<const float4*>(slot(split, m, token_mma));
                        sum.x += value.x;
                        sum.y += value.y;
                        sum.z += value.z;
                        sum.w += value.w;
                    }
                    const int column0 = token_mma * 8 + 2 * lid, r0 = 16 * m + gid;
                    scores[r0 * kTileCols + column0] = sum.x * top_scale;
                    scores[(r0 + 8) * kTileCols + column0] = sum.z * bot_scale;
                    scores[r0 * kTileCols + column0 + 1] = sum.y * top_scale;
                    scores[(r0 + 8) * kTileCols + column0 + 1] = sum.w * bot_scale;
                }
            }
        }
        __syncthreads();
        for (int column = warp; column < columns; column += kWarps) {
#pragma unroll
            for (int m = 0; m < kM; ++m) {
                uint64_t key[1] = {0};
                if (lane < kTop) {
                    const int lr = 16 * m + lane;
                    if (topk.active_row[lr]) {
                        const int head = head_row(row_ids, row_begin + lr);
                        if (head >= 0) key[0] = order_key(scores[lr * kTileCols + column], head);
                    }
                } else {
                    key[0] = topk.top_keys[column][lane - kTop];
                }
                __syncwarp();
                PairSort(topk.sort[warp]).Sort(key, Greater{});
                if (lane < kTop) topk.top_keys[column][lane] = key[0];
                __syncwarp();
            }
        }
        __syncthreads();
    }
    for (int p = tid; p < columns * kTop; p += blockDim.x) {
        const int column = p / kTop, rank = p - column * kTop;
        partial_keys[((int64_t) column * producer_groups + blockIdx.x) * kTop + rank] = topk.top_keys[column][rank];
    }
}

template <int Capacity>
void launch_hi6(const uint16_t* x, Map map, int columns, const uint8_t* codes, const float* scales, const int32_t* ids,
                int rows, uint64_t* partial, float* bounds_hi, float* partial_lo, float* lo_thr, int producers,
                cudaStream_t s) {
    launch_pdl(hi6_screen_kernel<Capacity>, dim3((unsigned) producers), dim3(kSlicedWarps * 32), 0, s,
               reinterpret_cast<const __nv_bfloat16*>(x), map, codes, scales, ids, rows, bounds_hi, partial_lo, producers,
               columns);
    launch_pdl(hi6_thr_kernel, dim3((unsigned) columns), dim3(256), 0, s, (const float*) partial_lo, producers, lo_thr);
    launch_pdl(hi6_exact_kernel<Capacity>, dim3((unsigned) producers), dim3(kSlicedWarps * 32), 0, s,
               reinterpret_cast<const __nv_bfloat16*>(x), map, codes, scales, ids, rows, (const float*) bounds_hi,
               (const float*) lo_thr, partial, producers, columns);
}

}  // namespace
}  // namespace basalt::kernels::head_topk
