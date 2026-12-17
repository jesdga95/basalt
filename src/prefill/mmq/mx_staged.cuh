// src/prefill/mmq/mx_staged.cuh - MXFP4 packed weight staging for the grouped MMQ dot. The destination is the same padded
// int8 tile as ggml_cuda_mmq_load_tiles_mxfp4. All K partitions and scales stay unchanged.
#pragma once

namespace mmq_mx {

constexpr int rows = 128, threads = 256;
constexpr int row_bytes = 8 * sizeof(block_mxfp4);
static_assert(row_bytes == 136 && MMQ_ITER_K == 256 && sizeof(block_q8_1_mmq) == 144);

template<int J>
constexpr int extra_bytes = rows * row_bytes + J * sizeof(block_q8_1_mmq);

__device__ __forceinline__ void load_weights(const char* x, int stride, int* packed, int tid) {
    // One K tile has eight 17-byte blocks per row. A 64-bit copy is aligned even on odd rows.
#pragma unroll
    for (int t = tid; t < rows * 17; t += threads) {
        const int i = t / 17;
        const char* src = x + i * stride + (t % 17) * 8;
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8;"
                     :: "r"((uint32_t) __cvta_generic_to_shared(packed + 2 * t)), "l"(src) : "memory");
    }
}

template<int J>
__device__ __forceinline__ void load_act(const int* src, int* tile, int tid) {
    // 4 scale words followed by 32 words of quants. The input allocation includes a padded last tile.
#pragma unroll
    for (int i = tid; i < J * 9; i += threads)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"((uint32_t) __cvta_generic_to_shared(tile + 4 * i)), "l"(src + 4 * i) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template<int pitch>
__device__ __forceinline__ void unpack(const int* packed, int* tile) {
    const int lane = threadIdx.x;
    const int block = lane / 4;
    const int col = lane % 4;
    const int shift = (block & 3) * 8;
#pragma unroll
    for (int i = threadIdx.y; i < rows; i += 8) {
        const int* src = packed + i * 34 + block * 4 + block / 4 + col;
        const unsigned lo = src[0], hi = src[1];
        // The last byte-alignment case shifts by 32. Use the clamping funnel shift.
        const int word = __funnelshift_rc(lo, hi, shift + 8);
        const int2 q = get_int_from_table_16(word, kvalues_mxfp4);
        int* out = tile + i * pitch;
        out[block * 8 + col] = q.x;
        out[block * 8 + col + 4] = q.y;
        if (col == 0) reinterpret_cast<float*>(out)[64 + block] = mxfp4_scale(uint8_t(lo >> shift));
    }
}

template<int J>
__device__ __forceinline__ void product(const char* x, int row_stride, const int* y, int act_rows,
                                        int first, int end, int* decoded, int* act0, float* sum) {
    constexpr auto type = GGML_TYPE_MXFP4;
    constexpr int pitch = ggml_cuda_mmq_get_sram_stride(type, J, false);
    constexpr auto dot = ggml_cuda_mmq_get_vec_dot<type, J, false>();
    static_assert(ggml_cuda_mmq_get_I(type, J, false) == rows);
    static_assert(ggml_cuda_mmq_get_nthreads(type, J, false) == threads);
    const int tid = threadIdx.y * 32 + threadIdx.x;
    const int a_stride = act_rows * 36;
    int* act1 = decoded + rows * pitch;
    int* packed = act1 + J * 36;
    if (first >= end) return;

    x += first * sizeof(block_mxfp4);
    y += (first / 4) * a_stride;
    load_weights(x, row_stride, packed, tid);
    load_act<J>(y, act0, tid);

    for (int k = first; k < end; k += 8) {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        load_act<J>(y + a_stride, act1, tid);
        unpack<pitch>(packed, decoded);
        __syncthreads();

        // The next packed tile can land while both products read the expanded one.
        const bool more = k + 8 < end;
        if (more) load_weights(x + row_bytes, row_stride, packed, tid);
        asm volatile("cp.async.commit_group;" ::: "memory");
        dot(decoded, act0, sum, 0);

        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if (more) load_act<J>(y + 2 * a_stride, act0, tid);
        dot(decoded, act1, sum, MMQ_TILE_NE_K);
        x += row_bytes;
        y += 2 * a_stride;
    }
    __syncthreads();
}
}  // namespace mmq_mx
