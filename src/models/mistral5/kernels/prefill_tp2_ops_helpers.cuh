// src/models/mistral5/kernels/prefill_tp2_ops_helpers.cuh - device helpers and block-sum kernel for prefill_tp2_ops.cu.
// Included inside prefill_tp2_ops.cu anonymous namespace.
#pragma once


void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        basalt::throw_runtime("mistral5 %s: %s", what, cudaGetErrorString(e));
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) tot += part[w];
    return tot;
}

__device__ __forceinline__ float bf16_scale_to_f32(uint16_t sb) {
    return __uint_as_float((uint32_t) sb << 16);
}

__device__ __forceinline__ float q8_to_f32(uint8_t code, float scale) {
    return (float) static_cast<int8_t>(code) * scale;
}

__device__ __forceinline__ float4 q8x4_to_f32x4(uint32_t packed, float scale) {
    const float b0 = (float) static_cast<int8_t>(packed & 0xFFu);
    const float b1 = (float) static_cast<int8_t>((packed >> 8) & 0xFFu);
    const float b2 = (float) static_cast<int8_t>((packed >> 16) & 0xFFu);
    const float b3 = (float) static_cast<int8_t>(packed >> 24);
    return make_float4(b0 * scale, b1 * scale, b2 * scale, b3 * scale);
}

// ---- SM-balanced gdp_scan_prompt_tp2 --------------------------------------------------------------------------------
// Hybrid-producer, batch-staged DeltaProduct prompt scan for TP=2 prefill (sm_120).
// Splitting the producer warp (lane 0: TMA q, lane 1: TMA k, lanes 2..1+RVA: cp.async.cg rec+v) drops TMA ops from
// 6 -> 2/row so producer latency stays hidden behind consumer compute. Batching BatchRows=16 rows per mbarrier
// (Stages=2 double-buffered) cuts mbarrier traffic 16x, and __launch_bounds__(..., 1) + #pragma unroll 8 lets ptxas
// software-pipeline SMEM loads across rows. Bit-exact against gdp_scan_prompt for LanesRow=8.
// Supports BlkWarps = 1, 2, 4 (LanesRow=8, RowsWarp=4) and BlkWarps = 8 (LanesRow=16, RowsWarp=2, BlkRows=16).
constexpr int kScanStages = 2;
constexpr int kScanBatchRows = 16;
constexpr int kScanRec = 16;

__device__ __forceinline__ uint32_t su32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint64_t* b, int n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su32(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su32(b)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t parity) {
    uint32_t done = 0;
    while (!done)
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 0x989680; selp.u32 %0, 1, 0, p; }"
                     : "=r"(done)
                     : "r"(su32(b)), "r"(parity)
                     : "memory");
}
__device__ __forceinline__ void bulk_copy(void* dst, const void* src, uint32_t bytes, uint64_t* b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(su32(dst)),
                 "l"(src), "r"(bytes), "r"(su32(b))
                 : "memory");
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(su32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_noinc(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(su32(b)) : "memory");
}

template <int N, int BlkWarps, int LanesRow>
__global__ void __launch_bounds__((BlkWarps + 1) * 32, 1)
gdp_scan_prompt_tp2_kernel(const float* __restrict__ conv, const float* __restrict__ ab, int64_t ld_ab,
                           const float* state, float* state_out, int rows, int heads,
                           float* __restrict__ out) {
    constexpr int RowsWarp = 32 / LanesRow;
    constexpr int BlkRows = BlkWarps * RowsWarp;
    constexpr int Chunks = (kGdpK / 4) / LanesRow;
    static_assert(kGdpV % BlkRows == 0 && (kGdpK / 4) % LanesRow == 0, "gdp_scan tiling");
    constexpr int RS = kGdpK * (1 + N) + kScanRec + N * BlkRows;
    constexpr int REC = kGdpK * (1 + N), VOFF = REC + kScanRec;
    constexpr int StageFloats = kScanBatchRows * RS;
    constexpr int RVA = (kScanRec / 4) + N * (BlkRows / 4);
    static_assert(1 + N + N * (N - 1) / 2 + N <= kScanRec && RS % 4 == 0 && (2 + RVA) <= 32, "a row's staging");
    extern __shared__ __align__(16) float stage[];
    uint64_t* full = reinterpret_cast<uint64_t*>(stage + (size_t) kScanStages * StageFloats);
    uint64_t* empty = full + kScanStages;
    bk::pdl_wait();
    const int lane = threadIdx.x & 31, wl = threadIdx.x >> 5;
    const int part = lane & (LanesRow - 1), rl = lane / LanesRow;
    const int h = blockIdx.x / (kGdpV / BlkRows), v0 = (blockIdx.x % (kGdpV / BlkRows)) * BlkRows;
    const int qc = heads * kGdpK, kc = heads * N * kGdpK;
    const int cols = qc + kc + heads * N * kGdpV;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kScanStages; ++i) mbar_init(full + i, 2 + RVA), mbar_init(empty + i, BlkWarps);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    const int full_b = rows / kScanBatchRows;
    if (wl == BlkWarps) {
        if (lane >= 2 + RVA) return;
        if (lane < 2) {
            const float* src = (lane == 0) ? (conv + (size_t) h * kGdpK) : (conv + qc + (size_t) h * N * kGdpK);
            const int dst_off = (lane == 0) ? 0 : kGdpK;
            const uint32_t bytes = (lane == 0) ? (kGdpK * 4) : (N * kGdpK * 4);
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (kScanBatchRows * bytes));
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                mbar_expect(full + sl, (uint32_t) (bn * bytes));
                for (int b = 0; b < bn; ++b) {
                    bulk_copy(bdst + (size_t) b * RS, src, bytes, full + sl);
                    src += cols;
                }
            }
        } else {
            const int id = lane - 2;
            const float* src;
            int dst_off;
            int64_t stride;
            if (id < kScanRec / 4) {
                src = ab + (size_t) heads * (1 + N) + (size_t) h * kScanRec + id * 4;
                dst_off = REC + id * 4;
                stride = ld_ab;
            } else {
                const int vv = id - (kScanRec / 4);
                const int j = vv / (BlkRows / 4), vo = (vv % (BlkRows / 4)) * 4;
                src = conv + qc + kc + ((size_t) h * N + j) * kGdpV + v0 + vo;
                dst_off = VOFF + j * BlkRows + vo;
                stride = cols;
            }
            for (int bi = 0; bi < full_b; ++bi) {
                const int sl = bi % kScanStages;
                if (bi >= kScanStages) mbar_wait(empty + sl, ((bi / kScanStages) - 1) & 1);
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
#pragma unroll
                for (int b = 0; b < kScanBatchRows; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
            if (full_b * kScanBatchRows < rows) {
                const int sl = full_b % kScanStages;
                if (full_b >= kScanStages) mbar_wait(empty + sl, ((full_b / kScanStages) - 1) & 1);
                const int bn = rows - full_b * kScanBatchRows;
                float* bdst = stage + (size_t) sl * StageFloats + dst_off;
                for (int b = 0; b < bn; ++b) {
                    cp_async16_cg(bdst + (size_t) b * RS, src);
                    src += stride;
                }
                cp_async_mbar_noinc(full + sl);
            }
        }
        return;
    }
    const int vl = wl * RowsWarp + rl, v = v0 + vl;
    const float* srow = state + ((size_t) h * kGdpV + v) * kGdpK;
    float* orow = state_out + ((size_t) h * kGdpV + v) * kGdpK;
    float s[Chunks * 4];
#pragma unroll
    for (int c = 0; c < Chunks; ++c) {
        const float4 t = *reinterpret_cast<const float4*>(srow + (c * LanesRow + part) * 4);
        s[4 * c] = t.x, s[4 * c + 1] = t.y, s[4 * c + 2] = t.z, s[4 * c + 3] = t.w;
    }
    const float qscale = 1.0f / sqrtf((float) kGdpK);
    auto do_row = [&](const float* row, int r) {
        float x[N + 1];
#pragma unroll
        for (int j = 0; j <= N; ++j) {
            float acc = 0.f;
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                const float4 k =
                    *reinterpret_cast<const float4*>(row + kGdpK * (j == N ? 0 : 1 + j) + (c * LanesRow + part) * 4);
                acc += s[4 * c] * k.x + s[4 * c + 1] * k.y + s[4 * c + 2] * k.z + s[4 * c + 3] * k.w;
            }
            x[j] = acc;
        }
#pragma unroll
        for (int off = LanesRow / 2; off >= 1; off >>= 1)
#pragma unroll
            for (int j = 0; j <= N; ++j) x[j] += __shfl_xor_sync(0xffffffffu, x[j], off);
        constexpr int ScVecs = (N == 4) ? (kScanRec / 4) : 3;
        float sc[ScVecs * 4];
#pragma unroll
        for (int i = 0; i < ScVecs; ++i) {
            const float4 t4 = *reinterpret_cast<const float4*>(row + REC + i * 4);
            sc[4 * i] = t4.x, sc[4 * i + 1] = t4.y, sc[4 * i + 2] = t4.z, sc[4 * i + 3] = t4.w;
        }
        const float decay = sc[0];
        float d[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            float sk = decay * x[j];
#pragma unroll
            for (int i = 0; i < j; ++i) sk += d[i] * sc[1 + N + i * (2 * N - i - 1) / 2 + (j - i - 1)];
            d[j] = sc[1 + j] * (row[VOFF + j * BlkRows + vl] - sk);
        }
        float o = decay * x[N];
#pragma unroll
        for (int j = 0; j < N; ++j) o += d[j] * sc[1 + N + N * (N - 1) / 2 + j];
        if (part == 0 && out) out[((size_t) r * heads + h) * kGdpV + v] = o * qscale;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            float a[4] = {s[4 * c] * decay, s[4 * c + 1] * decay, s[4 * c + 2] * decay, s[4 * c + 3] * decay};
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const float4 k = *reinterpret_cast<const float4*>(row + kGdpK * (1 + j) + (c * LanesRow + part) * 4);
                a[0] += d[j] * k.x, a[1] += d[j] * k.y, a[2] += d[j] * k.z, a[3] += d[j] * k.w;
            }
            s[4 * c] = a[0], s[4 * c + 1] = a[1], s[4 * c + 2] = a[2], s[4 * c + 3] = a[3];
        }
    };
    for (int bi = 0; bi < full_b; ++bi) {
        const int sl = bi % kScanStages;
        mbar_wait(full + sl, (bi / kScanStages) & 1);
        const int r0 = bi * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
#pragma unroll 8
        for (int b = 0; b < kScanBatchRows; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
    if (full_b * kScanBatchRows < rows) {
        const int sl = full_b % kScanStages;
        mbar_wait(full + sl, (full_b / kScanStages) & 1);
        const int r0 = full_b * kScanBatchRows;
        const float* bptr = stage + (size_t) sl * StageFloats;
        for (int b = 0; b < rows - r0; ++b) do_row(bptr + (size_t) b * RS, r0 + b);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (lane == 0) mbar_arrive(empty + sl);
    }
#pragma unroll
    for (int c = 0; c < Chunks; ++c)
        *reinterpret_cast<float4*>(orow + (c * LanesRow + part) * 4) =
            make_float4(s[4 * c], s[4 * c + 1], s[4 * c + 2], s[4 * c + 3]);
}

// ---- stream_step_fp8_halves -----------------------------------------------------------------------------------------
constexpr int kSplit = 8;
constexpr int kStepThreads = 128;
constexpr int kPer = 4;

struct Fp8StepArgs {
    float* streams;
    const uint8_t *lo_codes, *lo_scales, *hi_codes, *hi_scales;
    const float *write, *retain;
    float max_forget, eps;
    int width, reads;
    StreamRead read[2];
};

