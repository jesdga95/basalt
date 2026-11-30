// src/models/qwen4exp/kernels/kv_k8v5.cu - see include/basalt/models/qwen4exp/kernels/kv_k8v5.hpp.
//
// The packers quantize against the STORED fp16 scales (as kv_q8.cu does), so a kernel and a host reference that
// dequantizes with the stored bits agree exactly. Ties round to even (`__float2int_rn`), the contract in
// kv_k8v5.hpp for Q8_0 and the nearest-integer rule for Q5_1's codes.
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "kv_k8v5: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void validate(const QsaShapes& s, const char* what) {
    if (s.head_dim % K8V5_BLOCK != 0 || s.n_head_kv <= 0 || s.page_size <= 0) {
        basalt::log::error("basalt", "kv_k8v5: %s: head_dim %lld must be a multiple of %d", what,
                           (long long) s.head_dim, K8V5_BLOCK);
        std::exit(1);
    }
}

// One 32-value group in one warp (lane = element). ggml Q8_0: d = fp16(amax / 127), q = rn(x / d) in [-127, 127].
__device__ __forceinline__ int8_t q8_0_lane(float x, int lane, uint16_t& d) {
    float amax = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint16_t bits = f16_from_f32(amax / 127.0f);
    const float df = f32_from_f16(bits);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn(x / df);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    (void) lane;
    d = bits;
    return (int8_t) q;
}

// One 32-value group in one warp. ggml Q5_1: m = fp16(min), d = fp16((max - min) / 31), q = rn((x - m) / d) in
// [0, 31]; element e's low four bits live in qs[e % 16]'s nibble and its fifth bit in qh's bit e.
__device__ __forceinline__ uint8_t q5_1_lane(float x, int lane, uint16_t& d, uint16_t& m, uint32_t& qh) {
    float mn = x, mx = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, o));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    }
    const uint16_t db = f16_from_f32((mx - mn) / 31.0f);
    const uint16_t mb = f16_from_f32(mn);
    const float df = f32_from_f16(db), mf = f32_from_f16(mb);
    int q = 0;
    if (df > 0.0f) {
        q = __float2int_rn((x - mf) / df);
        q = q < 0 ? 0 : (q > 31 ? 31 : q);
    }
    qh = __ballot_sync(0xffffffffu, (q & 16) != 0);
    const int qhi = __shfl_down_sync(0xffffffffu, q, 16);
    d = db;
    m = mb;
    return (uint8_t) ((q & 15) | ((qhi & 15) << 4));
}

__device__ __forceinline__ void store_key(uint8_t* base, long long row, int b, int lane, uint16_t d, int8_t q,
                                          int head_dim) {
    const uint64_t row_bytes = (uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q8_0_kv);
    block_q8_0_kv* blk = reinterpret_cast<block_q8_0_kv*>(base + (uint64_t) row * row_bytes) + b;
    if (lane == 0) blk->d = d;
    blk->qs[lane] = q;
}

__device__ __forceinline__ void store_value(uint8_t* base, long long row, int b, int lane, uint16_t d, uint16_t m,
                                            uint32_t qh, uint8_t byte, int head_dim) {
    const uint64_t row_bytes = (uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q5_1_kv);
    block_q5_1_kv* blk = reinterpret_cast<block_q5_1_kv*>(base + (uint64_t) row * row_bytes) + b;
    if (lane == 0) {
        blk->d = d;
        blk->m = m;
        for (int i = 0; i < 4; ++i) blk->qh[i] = (uint8_t) (qh >> (8 * i));
    }
    if (lane < 16) blk->qs[lane] = byte;
}

// One block = one 32-value group of one KV head of K (blockIdx.z = 0) or V (1); 32 threads.
__global__ void kv_append_k8v5_kernel(uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51,
                                      const int32_t* __restrict__ table, const int32_t* __restrict__ step,
                                      const float* __restrict__ kcur, const float* __restrict__ vcur, int kv_heads,
                                      int head_dim, int page_size) {
    const long long pos = (long long) __ldg(step + kStepPos);
    const int h = blockIdx.x, b = blockIdx.y, lane = threadIdx.x;
    const bool is_v = blockIdx.z == 1;
    const int page = table[pos / page_size];
    if (page < 0) return;   // not resident (KV streaming); K8V5 runs mode 0 only
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const float x = (is_v ? vcur : kcur)[h * head_dim + b * K8V5_BLOCK + lane];
    if (is_v) {
        uint16_t d, m;
        uint32_t qh;
        const uint8_t byte = q5_1_lane(x, lane, d, m, qh);
        store_value(v_q51, row, b, lane, d, m, qh, byte, head_dim);
    } else {
        uint16_t d;
        const int8_t q = q8_0_lane(x, lane, d);
        store_key(k_q80, row, b, lane, d, q, head_dim);
    }
}

// The prompt form: grid (T, kv_heads, 2 * blocks), one 32-value group per block, K then V.
__global__ void kv_append_k8v5_batch_kernel(uint8_t* __restrict__ k_q80, uint8_t* __restrict__ v_q51,
                                            const int32_t* __restrict__ table, int64_t pos0,
                                            const float* __restrict__ K, const float* __restrict__ V, int kv_heads,
                                            int head_dim, int page_size) {
    const int blocks = head_dim / K8V5_BLOCK;
    const int is_v = blockIdx.z >= blocks;
    const int b = blockIdx.z - (is_v ? blocks : 0);
    const int h = blockIdx.y, lane = threadIdx.x;
    const long long pos = pos0 + blockIdx.x;
    const int page = table[pos / page_size];
    if (page < 0) return;
    const long long row = ((long long) page * kv_heads + h) * page_size + (pos % page_size);
    const float* src = is_v ? V : K;
    const float x = src[(blockIdx.x * kv_heads + h) * head_dim + b * K8V5_BLOCK + lane];
    if (is_v) {
        uint16_t d, m;
        uint32_t qh;
        const uint8_t byte = q5_1_lane(x, lane, d, m, qh);
        store_value(v_q51, row, b, lane, d, m, qh, byte, head_dim);
    } else {
        uint16_t d;
        const int8_t q = q8_0_lane(x, lane, d);
        store_key(k_q80, row, b, lane, d, q, head_dim);
    }
}

// One thread = 4 consecutive values of one cell and head (as kv_q8's gather does with char4/ushort4).
__global__ void kv_gather_k8v5_kernel(const uint8_t* __restrict__ k_q80, const uint8_t* __restrict__ v_q51,
                                      const int32_t* __restrict__ table, const int32_t* __restrict__ ids,
                                      const int32_t* __restrict__ step, int kv_heads, int head_dim, int page_size,
                                      uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    const long long n_ids = (long long) __ldg(step + kStepWidth);
    const int per = head_dim / 4;
    const long long total = n_ids * kv_heads * per;
    const long long i = blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long long id = i / (kv_heads * (long long) per);
    const int rem = (int) (i % (kv_heads * (long long) per));
    const int h = rem / per, q4 = rem - h * per;
    const int cell = ids[id];
    const int page = table[cell / page_size];
    const long long dst = (id * kv_heads + h) * (long long) per + q4;
    if (page < 0) {
        const ushort4 zero = make_ushort4(0, 0, 0, 0);
        reinterpret_cast<ushort4*>(k_scratch)[dst] = zero;
        reinterpret_cast<ushort4*>(v_scratch)[dst] = zero;
        return;
    }
    const long long row = ((long long) page * kv_heads + h) * page_size + (cell % page_size);
    const int d0 = q4 * 4;
    const int b = d0 / K8V5_BLOCK, at = d0 % K8V5_BLOCK;

    const block_q8_0_kv* kb = reinterpret_cast<const block_q8_0_kv*>(
        k_q80 + (uint64_t) row * ((uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q8_0_kv))) + b;
    const float kd = f32_from_f16(kb->d);
    ushort4 ko;
    ko.x = f16_from_f32((float) kb->qs[at + 0] * kd);
    ko.y = f16_from_f32((float) kb->qs[at + 1] * kd);
    ko.z = f16_from_f32((float) kb->qs[at + 2] * kd);
    ko.w = f16_from_f32((float) kb->qs[at + 3] * kd);

    const block_q5_1_kv* vb = reinterpret_cast<const block_q5_1_kv*>(
        v_q51 + (uint64_t) row * ((uint64_t) (head_dim / K8V5_BLOCK) * sizeof(block_q5_1_kv))) + b;
    const float vd = f32_from_f16(vb->d), vm = f32_from_f16(vb->m);
    uint32_t qh = 0;
    for (int j = 0; j < 4; ++j) qh |= (uint32_t) vb->qh[j] << (8 * j);
    ushort4 vo;
    float out[4];
    for (int j = 0; j < 4; ++j) {
        const int e = at + j;
        const int code = ((vb->qs[e & 15] >> (e < 16 ? 0 : 4)) & 15) | (int) ((qh >> e) & 1u) << 4;
        out[j] = vd * (float) code + vm;
    }
    vo.x = f16_from_f32(out[0]); vo.y = f16_from_f32(out[1]);
    vo.z = f16_from_f32(out[2]); vo.w = f16_from_f32(out[3]);

    reinterpret_cast<ushort4*>(k_scratch)[dst] = ko;
    reinterpret_cast<ushort4*>(v_scratch)[dst] = vo;
}

}  // namespace

void kv_append_k8v5_step(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, const int32_t* step,
                         const float* kcur, const float* vcur, const QsaShapes& s, void* stream) {
    validate(s, "kv_append_k8v5");
    const dim3 grid((unsigned) s.n_head_kv, (unsigned) (s.head_dim / K8V5_BLOCK), 2);
    kv_append_k8v5_kernel<<<grid, K8V5_BLOCK, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, page_table, step, kcur, vcur, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_k8v5 launch");
}

void kv_append_k8v5(uint8_t* k_q80, uint8_t* v_q51, const int32_t* page_table, int64_t pos0, int64_t T,
                    const float* K, const float* V, const QsaShapes& s, void* stream) {
    if (T <= 0) return;
    validate(s, "kv_append_k8v5");
    const dim3 grid((unsigned) T, (unsigned) s.n_head_kv, (unsigned) (2 * (s.head_dim / K8V5_BLOCK)));
    kv_append_k8v5_batch_kernel<<<grid, K8V5_BLOCK, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size);
    check("kv_append_k8v5 batch launch");
}

void kv_gather_k8v5_step(const uint8_t* k_q80, const uint8_t* v_q51, const int32_t* page_table, const int32_t* ids,
                         const int32_t* step, int64_t max_ids, const QsaShapes& s, uint16_t* k_scratch,
                         uint16_t* v_scratch, void* stream) {
    validate(s, "kv_gather_k8v5");
    if (max_ids <= 0) return;
    const long long total = max_ids * s.n_head_kv * (s.head_dim / 4);
    const unsigned blocks = (unsigned) ((total + 255) / 256);
    kv_gather_k8v5_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        k_q80, v_q51, page_table, ids, step, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, k_scratch,
        v_scratch);
    check("kv_gather_k8v5 launch");
}

}  // namespace basalt::kernels
