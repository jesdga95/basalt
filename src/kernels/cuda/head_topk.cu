// src/kernels/cuda/head_topk.cu - see include/basalt/kernels/head_topk.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/topk/fp8/kernel/mma.cuh
// (fp8_mma_linear_topk_kernel and its schedules), src/ops/linear/topk/merge.cu, src/ops/linear/topk/workspace.h and the
// score/id order keys of src/ops/common/cuda/reduce.cuh. The head here is the pack's int8 rows with FP32 row scales in
// place of FP8 rows with BF16 scales: a code widens to BF16 exactly.
#include "basalt/kernels/head_topk.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/warp/warp_merge_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstdint>

namespace basalt::kernels::head_topk {
namespace {

constexpr int kRowsPerProducer = 64;
constexpr int kMergeFanIn = 32;
constexpr int kMaxChunk = 128;
constexpr int kMergeThreads = 256, kMergeItems = 2;

__device__ __forceinline__ int swizzle_xor_64(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async_ca(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldmatrix_x4(unsigned& a, unsigned& b, unsigned& c, unsigned& d, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x2(unsigned& a, unsigned& b, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// larger scores win, ties prefer lower ids; key 0 is below every score/id pair
struct Greater {
    __device__ __forceinline__ bool operator()(uint64_t l, uint64_t r) const { return l > r; }
};
__device__ __forceinline__ uint32_t ordered_score_bits(float v) {
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b ^ 0x80000000u);
}
__device__ __forceinline__ uint64_t order_key(float v, int32_t id) {
    return ((uint64_t) ordered_score_bits(v) << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}
__device__ __forceinline__ float score_of(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0 ? (o ^ 0x80000000u) : ~o);
}
__device__ __forceinline__ int32_t id_of(uint64_t key) { return key == 0 ? -1 : (int32_t) (0xffffffffu - (uint32_t) key); }

// two int8 codes as a BF16 pair (exact)
__device__ __forceinline__ unsigned i8x2_to_bf16x2(unsigned w) {
    const __nv_bfloat162 p = __floats2bfloat162_rn((float) (int8_t) (w & 0xffu), (float) (int8_t) ((w >> 8) & 0xffu));
    return *reinterpret_cast<const unsigned*>(&p);
}

struct Map {   // a chunk's column c -> its source row
    int first, block, per;
    __device__ __forceinline__ int row(int c) const {
        const int g = first + c;
        return (g / per) * block + (block - per) + g % per;
    }
};

using WarpSort = cub::WarpMergeSort<uint64_t, 2, 32>;

template <int TileColumns, int kBlockK>
struct Schedule {
    static constexpr int kColumnWarps = TileColumns == 120 ? 3 : TileColumns <= 48 ? TileColumns / 8 : 2;
    static constexpr int kWarps = 4 * kColumnWarps;
    static constexpr int kThreads = kWarps * 32;
};

template <int TileColumns, int kBlockK>
struct alignas(16) Mainloop {
    __nv_bfloat16 weights[kRowsPerProducer][kBlockK];
    __nv_bfloat16 activations[TileColumns][kBlockK];
    uint8_t codes[kRowsPerProducer][kBlockK];
};
template <int TileColumns, int kBlockK>
struct Reduction {
    float scores[TileColumns][kRowsPerProducer];
    typename WarpSort::TempStorage sort[Schedule<TileColumns, kBlockK>::kWarps];
};
template <int TileColumns, int kBlockK>
union alignas(16) Storage {
    Mainloop<TileColumns, kBlockK> mainloop;
    Reduction<TileColumns, kBlockK> reduction;
};

template <int TileColumns, int kBlockK>
__global__ __launch_bounds__(Schedule<TileColumns, kBlockK>::kThreads, 2) void topk_mma_kernel(
    const __nv_bfloat16* __restrict__ hidden, Map map, const uint8_t* __restrict__ weight_codes,
    const float* __restrict__ row_scales, int valid_rows, uint64_t* __restrict__ partial_keys, int producer_groups,
    int columns) {
    constexpr int kKTiles = kHidden / kBlockK;
    constexpr int kBlockRows = kRowsPerProducer;
    constexpr int kSortItems = 2;
    constexpr int kWarps = Schedule<TileColumns, kBlockK>::kWarps;
    constexpr int kThreads = Schedule<TileColumns, kBlockK>::kThreads;
    constexpr int kColumnWarps = Schedule<TileColumns, kBlockK>::kColumnWarps;
    constexpr int kWarpColumns = TileColumns / kColumnWarps;
    constexpr int kTokenMmas = kWarpColumns / 8;
    static_assert(TileColumns % 8 == 0 && TileColumns <= 128 && kHidden % kBlockK == 0);
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<Storage<TileColumns, kBlockK>*>(shared_bytes);
    const int producer = (int) blockIdx.x;
    const int column_begin = (int) blockIdx.y * TileColumns;
    const int live_columns = min(TileColumns, columns - column_begin);
    auto& mainloop = reusable.mainloop;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row = warp / kColumnWarps;
    const int warp_col = warp - warp_row * kColumnWarps;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int a_matrix = lane >> 3;
    const int a_rowoff = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_coloff = (a_matrix >> 1) << 3;
    const int b_row = lane & 7;
    const int b_coloff = ((lane >> 3) & 1) << 3;

    const int row_begin = producer * kBlockRows;
    {
        float accumulators[kTokenMmas][4] = {};

        const auto stage_activation = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kItems = TileColumns * (kBlockK / 8);
            for (int item = tid; item < kItems; item += kThreads) {
                const int column = item / (kBlockK / 8);
                const int k8 = item - column * (kBlockK / 8);
                auto* destination = &mainloop.activations[column][swizzle_xor_64(column, k8 * 8)];
                if (column < live_columns)
                    cp_async_ca(destination, hidden + (int64_t) map.row(column_begin + column) * kHidden + k_begin + k8 * 8, 16);
                else
                    cp_async_ca(destination, hidden + k_begin + k8 * 8, 0);
            }
        };
        const auto stage_codes = [&](int k_tile) {
            const int k_begin = k_tile * kBlockK;
            constexpr int kChunks = kBlockRows * (kBlockK / 16);
            for (int item = tid; item < kChunks; item += kThreads) {
                const int local_row = item / (kBlockK / 16);
                const int chunk = item - local_row * (kBlockK / 16);
                const int row = min(row_begin + local_row, valid_rows - 1);
                cp_async_cg(&mainloop.codes[local_row][chunk * 16], weight_codes + (int64_t) row * kHidden + k_begin + chunk * 16);
            }
        };
        const auto decode_codes = [&]() {
            constexpr int kChunksPerRow = kBlockK / 8;
            for (int item = tid; item < kBlockRows * kChunksPerRow; item += kThreads) {
                const int row = item / kChunksPerRow;
                const int chunk = item - row * kChunksPerRow;
                const int col = chunk * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(&mainloop.codes[row][col]);
                uint4 decoded;
                decoded.x = i8x2_to_bf16x2(packed.x & 0xffffu);
                decoded.y = i8x2_to_bf16x2(packed.x >> 16);
                decoded.z = i8x2_to_bf16x2(packed.y & 0xffffu);
                decoded.w = i8x2_to_bf16x2(packed.y >> 16);
                *reinterpret_cast<uint4*>(&mainloop.weights[row][swizzle_xor_64(row, col)]) = decoded;
            }
        };

        stage_activation(0);
        stage_codes(0);
        cp_commit();

#pragma unroll 1
        for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
            cp_wait_all();
            __syncthreads();
            decode_codes();
            __syncthreads();

            const int next = k_tile + 1;
            if (next < kKTiles) {
                stage_codes(next);
                cp_commit();
            }

            const auto load_fragments = [&](int k_step, unsigned(&a)[4], unsigned(&b)[kTokenMmas][2]) {
                const int weight_row = warp_row * 16 + a_rowoff;
                const int weight_col = k_step * 16 + a_coloff;
                ldmatrix_x4(a[0], a[1], a[2], a[3],
                            smem_addr(&mainloop.weights[weight_row][swizzle_xor_64(weight_row, weight_col)]));
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                    const int activation_row = warp_col * kWarpColumns + token_mma * 8 + b_row;
                    const int activation_col = k_step * 16 + b_coloff;
                    ldmatrix_x2(b[token_mma][0], b[token_mma][1],
                                smem_addr(&mainloop.activations[activation_row][swizzle_xor_64(activation_row, activation_col)]));
                }
            };

            unsigned a_fragments[2][4];
            unsigned b_fragments[2][kTokenMmas][2];
            load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
            for (int k_step = 0; k_step < kBlockK / 16; ++k_step) {
                const int slot = k_step & 1;
                if (k_step + 1 < kBlockK / 16) load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
#pragma unroll
                for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma)
                    mma_bf16(accumulators[token_mma], a_fragments[slot][0], a_fragments[slot][1], a_fragments[slot][2],
                             a_fragments[slot][3], b_fragments[slot][token_mma][0], b_fragments[slot][token_mma][1]);
            }

            if (next < kKTiles) {
                __syncthreads();
                stage_activation(next);
                cp_commit();
            }
        }

        __syncthreads();
        auto& scores = reusable.reduction.scores;
        const int local_row0 = warp_row * 16 + gid;
        const int local_row1 = local_row0 + 8;
        const float scale0 = row_begin + local_row0 < valid_rows ? row_scales[row_begin + local_row0] : 0.0f;
        const float scale1 = row_begin + local_row1 < valid_rows ? row_scales[row_begin + local_row1] : 0.0f;
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const int column0 = warp_col * kWarpColumns + token_mma * 8 + 2 * lid;
            scores[column0][local_row0] = accumulators[token_mma][0] * scale0;
            scores[column0][local_row1] = accumulators[token_mma][2] * scale1;
            scores[column0 + 1][local_row0] = accumulators[token_mma][1] * scale0;
            scores[column0 + 1][local_row1] = accumulators[token_mma][3] * scale1;
        }
    }
    __syncthreads();

    const int reducer_warp = tid >> 5;
    const int reducer_lane = tid & 31;
    for (int column = reducer_warp; column < live_columns; column += kWarps) {
        uint64_t keys[kSortItems] = {};
#pragma unroll
        for (int item = 0; item < 2; ++item) {
            const int local_row = reducer_lane * 2 + item;
            const int row = row_begin + local_row;
            if (row < valid_rows) keys[item] = order_key(reusable.reduction.scores[column][local_row], row);
        }
        WarpSort(reusable.reduction.sort[reducer_warp]).Sort(keys, Greater{});
#pragma unroll
        for (int item = 0; item < kSortItems; ++item) {
            const int rank = reducer_lane * kSortItems + item;
            if (rank < kTop)
                partial_keys[((int64_t) (column_begin + column) * producer_groups + producer) * kTop + rank] = keys[item];
        }
    }
}

using MergeSort = cub::BlockMergeSort<uint64_t, kMergeThreads, kMergeItems>;

__global__ __launch_bounds__(kMergeThreads, 2) void reduce_kernel(const uint64_t* __restrict__ input_keys,
                                                                   uint64_t* __restrict__ output_keys, int input_groups,
                                                                   int output_groups) {
    const int output_group = (int) blockIdx.x;
    const int column = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    __shared__ typename MergeSort::TempStorage sort_storage;
    uint64_t keys[kMergeItems];
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int p = tid * kMergeItems + item;
        const int local_partial = p / kTop;
        const int rank = p - local_partial * kTop;
        const int input_group = output_group * kMergeFanIn + local_partial;
        keys[item] = input_group < input_groups ? input_keys[((int64_t) column * input_groups + input_group) * kTop + rank] : 0;
    }
    MergeSort(sort_storage).Sort(keys, Greater{});
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = tid * kMergeItems + item;
        if (rank < kTop) output_keys[((int64_t) column * output_groups + output_group) * kTop + rank] = keys[item];
    }
}

__global__ __launch_bounds__(kMergeThreads, 2) void final_merge_kernel(const uint64_t* input, int input_groups, Map map,
                                                                       float* out, int stride) {
    __shared__ typename MergeSort::TempStorage storage;
    const int column = (int) blockIdx.x;
    uint64_t keys[kMergeItems];
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        keys[item] = rank < input_groups * kTop ? input[(int64_t) column * input_groups * kTop + rank] : 0;
    }
    MergeSort(storage).Sort(keys, Greater{});
    float* o = out + (int64_t) map.row(column) * stride;
    if (threadIdx.x == 0) o[0] = o[1] = 0.0f;
#pragma unroll
    for (int item = 0; item < kMergeItems; ++item) {
        const int rank = (int) threadIdx.x * kMergeItems + item;
        if (rank < kTop) {
            const int32_t id = id_of(keys[item]);
            o[2 + 2 * rank] = __int_as_float(id);
            o[3 + 2 * rank] = score_of(keys[item]);
        }
    }
}

struct Groups {
    int producer, merge, secondary;
};
Groups groups_for(int64_t rows) {
    Groups g;
    g.producer = (int) ((rows + kRowsPerProducer - 1) / kRowsPerProducer);
    g.merge = (g.producer + kMergeFanIn - 1) / kMergeFanIn;
    g.secondary = g.merge > kMergeFanIn ? (g.merge + kMergeFanIn - 1) / kMergeFanIn : 0;
    return g;
}

template <int TileColumns, int kBlockK>
void launch_mma(const uint16_t* x, Map map, int columns, const int8_t* codes, const float* scales, int rows,
                uint64_t* partial, int producers, cudaStream_t s) {
    constexpr int smem = (int) sizeof(Storage<TileColumns, kBlockK>);
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(topk_mma_kernel<TileColumns, kBlockK>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        attr = true;
    }
    const dim3 grid((unsigned) producers, (unsigned) ((columns + TileColumns - 1) / TileColumns));
    topk_mma_kernel<TileColumns, kBlockK><<<grid, Schedule<TileColumns, kBlockK>::kThreads, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x), map, reinterpret_cast<const uint8_t*>(codes), scales, rows, partial,
        producers, columns);
}

}  // namespace

size_t scratch_bytes(int64_t rows, int max_columns) {
    const Groups g = groups_for(rows);
    const int c = max_columns < kMaxChunk ? max_columns : kMaxChunk;
    return ((size_t) g.producer + g.merge + g.secondary) * c * kTop * sizeof(uint64_t);
}

void run(const uint16_t* x, int columns, int block, int per, const int8_t* codes, const float* row_scales, int64_t rows,
         float* out, int stride, void* scratch, void* stream) {
    const cudaStream_t s = (cudaStream_t) stream;
    const Groups g = groups_for(rows);
    for (int first = 0; first < columns; first += kMaxChunk) {
        const int n = columns - first < kMaxChunk ? columns - first : kMaxChunk;
        uint64_t* partial = static_cast<uint64_t*>(scratch);
        uint64_t* merged = partial + (size_t) g.producer * n * kTop;
        uint64_t* secondary = merged + (size_t) g.merge * n * kTop;
        const Map map{first, block, per};
        if (n <= 32) launch_mma<32, 128>(x, map, n, codes, row_scales, (int) rows, partial, g.producer, s);
        else if (n <= 64) launch_mma<64, 128>(x, map, n, codes, row_scales, (int) rows, partial, g.producer, s);
        else if (n <= 96) launch_mma<96, 64>(x, map, n, codes, row_scales, (int) rows, partial, g.producer, s);
        else if (n <= 112) launch_mma<112, 64>(x, map, n, codes, row_scales, (int) rows, partial, g.producer, s);
        else launch_mma<128, 64>(x, map, n, codes, row_scales, (int) rows, partial, g.producer, s);
        const uint64_t* final_input = partial;
        int final_groups = g.producer;
        if (g.producer > kMergeFanIn) {
            reduce_kernel<<<dim3((unsigned) g.merge, (unsigned) n), kMergeThreads, 0, s>>>(partial, merged, g.producer, g.merge);
            final_input = merged;
            final_groups = g.merge;
            if (g.secondary != 0) {
                reduce_kernel<<<dim3((unsigned) g.secondary, (unsigned) n), kMergeThreads, 0, s>>>(merged, secondary, g.merge,
                                                                                                    g.secondary);
                final_input = secondary;
                final_groups = g.secondary;
            }
        }
        final_merge_kernel<<<(unsigned) n, kMergeThreads, 0, s>>>(final_input, final_groups, map, out, stride);
    }
}

}  // namespace basalt::kernels::head_topk
