// Included inside stq_prompt_mxfp8.cu's private namespace.
#pragma once

constexpr int kPackedWarps = 8, kPackedThreads = 32 * kPackedWarps;
constexpr int kPackedWarpRows = 16, kPackedBlockRows = kPackedWarpRows * kPackedWarps;
constexpr int kCodeRowQuads = kMxBK / 16;
constexpr int kPackedTransformTokens = 8, kPackedTransformGroups = kPackedThreads / kHad;
constexpr int kPackedMaxSharedBytes = 99 * 1024;
constexpr int kUnpackCostInTokens = 60;
constexpr int kTrellisTileRows = 32, kTrellisTileInputs = 16, kTrellisTileMaxWords = 64;
constexpr int kStageTiles = kMxBK / kTrellisTileInputs;
constexpr int kTrellisRowMaxBytes = kStageTiles * kTrellisTileMaxWords * sizeof(uint32_t);

using AnyRateWindow = DynPairWin<2>;

template<int TokenTiles>
struct PackedSchedule {
    static constexpr int kBlockTokens = 16 * TokenTiles;
    static constexpr int kScalesOffset = kBlockTokens * kMxBK;
    static constexpr int kTrellisOffset = kScalesOffset + kBlockTokens * sizeof(uint32_t);
    static constexpr int kStageBytes = kTrellisOffset + kPackedBlockRows / kTrellisTileRows * kTrellisRowMaxBytes;
    static constexpr int kMaxStages = 5;
    static constexpr int kStages = std::min(kMaxStages, kPackedMaxSharedBytes / kStageBytes);

    using Exchange = float[kPackedTransformTokens * kHad];
    static constexpr int kOutputTileBytes = 16 * kPackedBlockRows * sizeof(float);
    static constexpr int kOutputTilesThatFit =
        (kPackedMaxSharedBytes - kPackedTransformGroups * sizeof(Exchange)) / kOutputTileBytes;
    static constexpr int kPasses = TokenTiles > kOutputTilesThatFit ? 2 : 1;
    static constexpr int kPassTiles = TokenTiles / kPasses, kPassTokens = 16 * kPassTiles;
    struct Output {
        float sums[kPassTokens][kPackedBlockRows];
        Exchange exchange[kPackedTransformGroups];
    };

    static constexpr int kCodeQuadsPerThread = kBlockTokens * kCodeRowQuads / kPackedThreads;
    static constexpr int kSharedBytes = std::max<int>(kStages * kStageBytes, sizeof(Output));
    static_assert(kBlockTokens * kCodeRowQuads % kPackedThreads == 0);
    static_assert(kStages >= 2 && kPassTiles <= kOutputTilesThatFit && TokenTiles % kPasses == 0);
    static_assert(kSharedBytes <= kPackedMaxSharedBytes);
};

struct PackedMatrix {
    const uint32_t* trellis;
    const uint16_t* svh;
    PairParams pair;
    int tile_words;
};

struct PackedGemmArgs {
    PackedMatrix mats[2];
    const uint8_t* token_codes;
    const uint8_t* token_scales;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n_mat;
};

__device__ __forceinline__ __half2 half2_from_bits(uint32_t bits) {
    return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ uint32_t half2_bits(__half2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t e4m3x2_from_half2(__half2 v) {
    unsigned short codes;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(codes) : "r"(half2_bits(v)));
    return codes;
}

__device__ __forceinline__ uint32_t ue8m0x2_at_or_above(float2 v) {
    unsigned short scales;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %2;" : "=h"(scales) : "f"(v.y), "f"(v.x));
    return scales;
}

__device__ __forceinline__ __half2 pow2_half2(int exponent) {
    constexpr int kHalfBias = 15;
    return half2_from_bits((uint32_t) (exponent + kHalfBias) * 0x04000400u);
}

__device__ __forceinline__ void scale_by_pow2(__half2 (&v)[4], int exponent) {
    constexpr int kHalfMaxExponent = 15;
    while (exponent > kHalfMaxExponent) {
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __hmul2(v[i], pow2_half2(kHalfMaxExponent));
        exponent -= kHalfMaxExponent;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __hmul2(v[i], pow2_half2(exponent));
}

__device__ __forceinline__ __half2 abs_max(const __half2 (&v)[4]) {
    return __hmax2(__hmax2(__habs2(v[0]), __habs2(v[1])), __hmax2(__habs2(v[2]), __habs2(v[3])));
}

struct MxRowPair {
    uint32_t codes[2][2];
    uint32_t scales;
};

__device__ __forceinline__ MxRowPair quantize_row_pair(__half2 (&weights)[2][4]) {
    constexpr float kInvE4m3Max = 1.0f / 448.0f;
    constexpr int kUe8m0Bias = 127;
    const uint32_t max0 = half2_bits(abs_max(weights[0])), max1 = half2_bits(abs_max(weights[1]));
    __half2 row_max = __hmax2(half2_from_bits(__byte_perm(max0, max1, 0x5410)),
                              half2_from_bits(__byte_perm(max0, max1, 0x7632)));
#pragma unroll
    for (int lane_bit = 1; lane_bit < 4; lane_bit <<= 1)
        row_max = __hmax2(row_max, half2_from_bits(__shfl_xor_sync(0xffffffffu, half2_bits(row_max), lane_bit)));
    const float2 amax = __half22float2(row_max);
    MxRowPair rows;
    rows.scales = ue8m0x2_at_or_above(make_float2(amax.x * kInvE4m3Max, amax.y * kInvE4m3Max));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        scale_by_pow2(weights[r], kUe8m0Bias - (int) (rows.scales >> (8 * r) & 0xffu));
#pragma unroll
        for (int c = 0; c < 2; ++c)
            rows.codes[r][c] = e4m3x2_from_half2(weights[r][2 * c]) | e4m3x2_from_half2(weights[r][2 * c + 1]) << 16;
    }
    return rows;
}

__device__ __forceinline__ void unpack_row_pair(const uint32_t* tiles, int tile_words, const AnyRateWindow& window,
                                                const PairParams& pair, __half2 (&weights)[2][4]) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        uint32_t words[4], frag[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) words[i] = tiles[tile * tile_words + window.idx[i]];
        window.frag(words, pair.mult, pair.mask0, pair.mask1, pair.cw_mask, frag);
        weights[0][2 * tile] = half2_from_bits(frag[0]);
        weights[0][2 * tile + 1] = half2_from_bits(frag[2]);
        weights[1][2 * tile] = half2_from_bits(frag[1]);
        weights[1][2 * tile + 1] = half2_from_bits(frag[3]);
    }
}

template<int TokenTiles>
__device__ __forceinline__ void stq_mxfp8_packed_store(const PackedGemmArgs& a, uint8_t* smem,
                                                       const float (&sums)[TokenTiles][2][4], int m, int strip_row,
                                                       int first_token) {
    using Schedule = PackedSchedule<TokenTiles>;
    typename Schedule::Output& output = *reinterpret_cast<typename Schedule::Output*>(smem);
    const int tid = (int) threadIdx.x, warp = tid >> 5, group = (tid & 31) >> 2, tig = tid & 3;
    const int transform_group = tid >> 7, i128 = tid & 127;
    const float sv = __half2float(__ushort_as_half(a.mats[m].svh[a.row0 + strip_row + i128]));
    float* const out_column = a.out + (size_t) m * (size_t) a.M * (size_t) a.ld_y + strip_row + i128;
    const auto store_pass = [&]<int Pass>() {
        const int pass_token = first_token + Pass * Schedule::kPassTokens;
        if (pass_token >= a.M) return;
#pragma unroll
        for (int t = 0; t < Schedule::kPassTiles; ++t)
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float(&sum)[4] = sums[Pass * Schedule::kPassTiles + t][r];
                const int row = warp * kPackedWarpRows + r * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&output.sums[t * 16 + group][row]) = make_float2(sum[0], sum[1]);
                *reinterpret_cast<float2*>(&output.sums[t * 16 + group + 8][row]) = make_float2(sum[2], sum[3]);
            }
        __syncthreads();
        constexpr int kTransformedTokens = kPackedTransformGroups * kPackedTransformTokens;
        for (int t = 0; t < Schedule::kPassTokens && pass_token + t < a.M; t += kTransformedTokens) {
            const int group_token = t + transform_group * kPackedTransformTokens;
            float v[kPackedTransformTokens];
#pragma unroll
            for (int j = 0; j < kPackedTransformTokens; ++j)
                v[j] = fwht32_in_warp(output.sums[group_token + j][i128], i128);
            fwht128_across_warps(v, output.exchange[transform_group], i128);
#pragma unroll
            for (int j = 0; j < kPackedTransformTokens; ++j)
                if (pass_token + group_token + j < a.M)
                    out_column[(size_t) (pass_token + group_token + j) * (size_t) a.ld_y] = v[j] * kFwht128Scale * sv;
        }
        __syncthreads();
    };
    store_pass.template operator()<0>();
    if constexpr (Schedule::kPasses == 2) store_pass.template operator()<1>();
}

template<int TokenTiles>
__device__ __forceinline__ void stq_mxfp8_packed_stage(const PackedGemmArgs& a, uint8_t* smem, int token_block,
                                                       int row_block) {
    using Schedule = PackedSchedule<TokenTiles>;
    constexpr int kBlockTokens = Schedule::kBlockTokens, kStages = Schedule::kStages;

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, group = lane >> 2;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3), a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;
    const int trellis_row = warp >> 1, trellis_half = warp & 1;

    const int row_blocks = a.strip_rows / kPackedBlockRows;
    const int m = row_block / row_blocks, strip_row = (row_block % row_blocks) * kPackedBlockRows;
    const int first_token = token_block * kBlockTokens, k_blocks = a.K / kMxBK;
    const PairParams pair = a.mats[m].pair;
    const int tile_words = a.mats[m].tile_words;
    const AnyRateWindow window(lane, tile_words);

    const auto stage_at = [&](int kb) { return smem + (kb % kStages) * Schedule::kStageBytes; };
    const int trellis_offset = Schedule::kTrellisOffset + trellis_row * kTrellisRowMaxBytes;
    const int stage_quads = kStageTiles * tile_words / 4;
    const size_t trellis_row_words = (size_t) (a.K / kTrellisTileInputs) * (size_t) tile_words;
    const uint4* const trellis = reinterpret_cast<const uint4*>(
        a.mats[m].trellis + (size_t) ((a.row0 + strip_row) / kTrellisTileRows + trellis_row) * trellis_row_words);
    const auto load_weights = [&](int kb) {
        uint4* dst = reinterpret_cast<uint4*>(stage_at(kb) + trellis_offset);
        const uint4* src = trellis + (size_t) kb * (size_t) stage_quads;
#pragma unroll
        for (int i = tid & 63; i < kStageTiles * kTrellisTileMaxWords / 4; i += 64)
            if (i < stage_quads) cp_async_cg_16(dst + i, src + i);
    };
    const uint8_t* const token_codes = a.token_codes + (size_t) m * (size_t) a.M * (size_t) a.K;
    const uint32_t* const token_scales = reinterpret_cast<const uint32_t*>(a.token_scales) + m * a.M;
    const auto load_tokens = [&](int kb) {
        uint8_t* const stage = stage_at(kb);
        const auto clamped_token = [&](int t) { return min(first_token + t, a.M - 1); };
#pragma unroll
        for (int i = 0; i < Schedule::kCodeQuadsPerThread; ++i) {
            const int quad = tid + kPackedThreads * i, t = quad / kCodeRowQuads, byte = quad % kCodeRowQuads * 16;
            cp_async_cg_16(stage + sw128(t, byte),
                           token_codes + (size_t) clamped_token(t) * (size_t) a.K + (size_t) (kb * kMxBK + byte));
        }
#pragma unroll
        for (int i = 0; i < (kBlockTokens + kPackedThreads - 1) / kPackedThreads; ++i)
            if (const int t = tid + kPackedThreads * i; t < kBlockTokens)
                cp_async_ca_4(stage + Schedule::kScalesOffset + t * 4,
                              token_scales + clamped_token(t) + (size_t) kb * (size_t) (a.n_mat * a.M));
    };

#pragma unroll
    for (int kb = 0; kb < kStages - 1; ++kb)
        if (kb < k_blocks) load_weights(kb);
    cp_async_commit();
    bk::pdl_wait();
#pragma unroll
    for (int kb = 0; kb < kStages - 1; ++kb) {
        if (kb < k_blocks) load_tokens(kb);
        cp_async_commit();
    }

    float sums[TokenTiles][2][4] = {};
#pragma unroll 1
    for (int kb = 0; kb < k_blocks; ++kb) {
        cp_async_wait<kStages - 2>();
        __syncthreads();
        if (const int next = kb + kStages - 1; next < k_blocks) load_weights(next), load_tokens(next);
        cp_async_commit();

        const uint8_t* const stage = stage_at(kb);
        const uint32_t* const stage_scales = reinterpret_cast<const uint32_t*>(stage + Schedule::kScalesOffset);
        const uint32_t* const packed_rows =
            reinterpret_cast<const uint32_t*>(stage + trellis_offset) + trellis_half * tile_words / 2;
        unsigned sfa[TokenTiles];
#pragma unroll
        for (int t = 0; t < TokenTiles; ++t) sfa[t] = stage_scales[t * 16 + sfa_row];
        const auto step = [&]<int KS>() {
            __half2 weights[2][4];
            unpack_row_pair(packed_rows + 2 * KS * tile_words, tile_words, window, pair, weights);
            const MxRowPair rows = quantize_row_pair(weights);
            unsigned next_tiles[2][4];
            const auto load_token_tile = [&](int t) {
                unsigned(&af)[4] = next_tiles[t & 1];
                ldsm4(af[0], af[1], af[2], af[3], smem_u32(stage + sw128(t * 16 + a_row, KS * 32 + a_col)));
            };
            load_token_tile(0), load_token_tile(1);
#pragma unroll
            for (int t = 0; t < TokenTiles; ++t) {
                mma_mxfp8<KS, 0>(sums[t][0], next_tiles[t & 1], rows.codes[0][0], rows.codes[0][1], sfa[t], rows.scales);
                mma_mxfp8<KS, 1>(sums[t][1], next_tiles[t & 1], rows.codes[1][0], rows.codes[1][1], sfa[t], rows.scales);
                if (t + 2 < TokenTiles) load_token_tile(t + 2);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
    __syncthreads();
    bk::pdl_launch_dependents();
    stq_mxfp8_packed_store<TokenTiles>(a, smem, sums, m, strip_row, first_token);
}

template<int TokenTiles>
__global__ void __launch_bounds__(kPackedThreads, 1) stq_mxfp8_packed_kernel(const __grid_constant__ PackedGemmArgs a) {
    extern __shared__ __align__(1024) uint8_t smem[];
    stq_mxfp8_packed_stage<TokenTiles>(a, smem, (int) blockIdx.x, (int) blockIdx.y);
}

template<class F>
void for_each_packed_schedule(F&& f) {
    [&]<int... TokenTiles>(std::integer_sequence<int, TokenTiles...>) {
        (f.template operator()<TokenTiles>(), ...);
    }(std::integer_sequence<int, 4, 8, 10, 12, 16, 20>{});
}
