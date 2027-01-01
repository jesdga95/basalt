// include/basalt/kernels/fp8_tma/fp8_gemm_epilogue.cuh - SwiGLU and shared-F32 epilogue structs extracted from fp8_gemm.cuh.
#pragma once

struct SwiGluTokenMajorMmaRows {
    static_assert(Schedule::kWarpRows % 16 == 0);
    static constexpr bool kPaired = true;
    static constexpr bool kWarpPaired = true;
    static constexpr bool kContiguous = false;
    static constexpr bool kContiguousPairs = true;

    __device__ __forceinline__ int weight_row(int begin, int local_row, int rows) const {
        constexpr int half_warp = Schedule::kWarpRows / 2;
        const int warp = local_row / Schedule::kWarpRows;
        const int within = local_row % Schedule::kWarpRows;
        return begin + warp * half_warp + within % half_warp + (within >= half_warp ? rows / 2 : 0);
    }
};

struct SwiGluTokenMajorMmaEpilogue {
    __device__ __forceinline__ float apply_pair(int, int, float gate, float up) const { return silu(gate) * up; }

    template <class Schedule>
    static constexpr int kSharedBytes = Schedule::kBlockTokens * (Schedule::kBlockRows / 2 + 8) * 2;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch,
                                                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int, int token_end) const {
        static_assert(S::kMmaRows % 2 == 0);
        constexpr int rows = S::kBlockRows / 2;
        constexpr int stride = rows + 8;
        constexpr int gate_fragments = S::kMmaRows / 2;
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        const int tid = static_cast<int>(threadIdx.x) - producers, warp = tid >> 5, lane = tid & 31;
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" ::"r"(threads) : "memory");
            else
                __syncthreads();
        };
        const int wt = warp / S::kWarpsRows, wr = warp % S::kWarpsRows;
        auto* final_tile = reinterpret_cast<__nv_bfloat16*>(scratch);
        synchronize();
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
#pragma unroll
            for (int mr = 0; mr < gate_fragments; ++mr) {
                const int row = wr * (S::kWarpRows / 2) + mr * 8 + 2 * (lane & 3);
                const auto& gate = acc[mt][mr];
                const auto& up = acc[mt][mr + gate_fragments];
                // Invalid token fragments never reach the output. Avoid their exp/div work while keeping every valid
                // gate/up pair in FP32 through the product.
                if (Full || token_begin + token < token_end)
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + token * stride + row) =
                        __floats2bfloat162_rn(silu(gate[0]) * up[0], silu(gate[1]) * up[1]);
                if (Full || token_begin + token + 8 < token_end)
                    *reinterpret_cast<__nv_bfloat162*>(final_tile + (token + 8) * stride + row) =
                        __floats2bfloat162_rn(silu(gate[2]) * up[2], silu(gate[3]) * up[3]);
            }
        }
        synchronize();
        for (int item = tid; item < S::kBlockTokens * (rows / 8); item += threads) {
            const int token = item / (rows / 8), row = (item % (rows / 8)) * 8;
            if (Full || token_begin + token < token_end)
                linear_store_bf16_vector(output, row_begin + row, token_begin + token,
                                         load_vec<uint4>(final_tile + token * stride + row));
        }
    }
};

// ---- the shared expert's down product (ninfer moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_shared.cu) --------

// out[t][r] = routed[t][r] + beta[t] * value (FP32 rows of `rows`; routed may be null).
struct SharedF32Output {
    float* data;
    const float* beta;
    const float* routed;
    int rows;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int index = token * rows + row;
        const float local = routed ? routed[index] : 0;
        data[index] = fmaf(beta[token], value, local);
    }

    __device__ __forceinline__ void store_eight(int row, int token, const float* values) const {
        const int index = token * rows + row;
        const float weight = beta[token];
        const auto combine = [&](int offset) {
            const auto local = routed ? load_vec<float4>(routed + index + offset) : float4{};
            const auto part = load_vec<float4>(values + offset);
            return make_float4(fmaf(weight, part.x, local.x), fmaf(weight, part.y, local.y),
                               fmaf(weight, part.z, local.z), fmaf(weight, part.w, local.w));
        };
        store_vec(data + index, combine(0));
        store_vec(data + index + 4, combine(4));
    }
};

struct SharedA8Epilogue {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 8) * sizeof(float);

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch,
                                                float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        constexpr int stride = S::kBlockRows + 8;
        const int tid = threadIdx.x - producers, warp = tid / 32, lane = tid % 32;
        const int token = (warp / S::kWarpsRows) * S::kWarpTokens + lane / 4;
        const int row = (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" : : "r"(threads) : "memory");
            else
                __syncthreads();
        };
        auto* tile = reinterpret_cast<float*>(scratch);
        // The contraction has released its input staging. Transpose the FP32 fragments so each group of lanes can load
        // and store consecutive rows.
#pragma unroll
        for (int n = 0; n < S::kMmaTokens; ++n) {
            const int t = token + n * 16;
#pragma unroll
            for (int m = 0; m < S::kMmaRows; ++m) {
                const int r = row + m * 8;
                *reinterpret_cast<float2*>(tile + t * stride + r) = make_float2(acc[n][m][0], acc[n][m][1]);
                *reinterpret_cast<float2*>(tile + (t + 8) * stride + r) = make_float2(acc[n][m][2], acc[n][m][3]);
            }
        }
        synchronize();
        constexpr int vectors = S::kBlockRows / 8;
        for (int item = tid; item < S::kBlockTokens * vectors; item += threads) {
            const int t = item / vectors;
            const int r = (item % vectors) * 8;
            if (Full || token_begin + t < token_end) output.store_eight(row_begin + r, token_begin + t, tile + t * stride + r);
        }
    }
};

using Fp8A8T16R64K128 = Fp8A8MmaSchedule<16, 64, 128, 1, 2, 2, 4, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;

