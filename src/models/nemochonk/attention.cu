// BF16 NoPE MQA. Before the sparse boundary the indexer only writes its key.
#include "attention.hpp"

#include "basalt/kernels/fp8_tma/common.cuh"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::nemochonk {
namespace {

namespace bk = basalt::kernels::fp8_tma;
using BF = __nv_bfloat16;
constexpr int heads = 16, dim = 256, index_heads = 4, index_dim = 128;
constexpr int row = 2 * dim + index_dim;
constexpr int top = 2048, tile = 64, parts = top / tile;
constexpr int query_tile = 16;

struct Piece {
    float peak, denominator;
    float numerator[dim];
};
constexpr size_t pieces_bytes = heads * parts * sizeof(Piece);
static_assert(pieces_bytes % 256 == 0);

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk attention: ") + cudaGetErrorString(e));
}

__device__ __forceinline__ void store_stage(int i, int pos, const float* k, const float* v, const float* ik, BF* cache) {
    BF* r = cache + pos * row;
    r[i] = __float2bfloat16_rn(k[i]);
    r[dim + i] = __float2bfloat16_rn(v[i]);
    if (i < index_dim) r[2 * dim + i] = __float2bfloat16_rn(ik[i]);
}

__global__ void store_kernel(const int* pos, const float* k, const float* v, const float* ik, BF* cache) {
    const int r = blockIdx.x;
    store_stage(threadIdx.x, pos[r], k+r*dim, v+r*dim, ik+r*index_dim, cache);
}

// Each lane owns four key channels. The same index key is shared by all
// four index queries. The signed head weights apply after the positive part.
__device__ __forceinline__ void index_stage(int j, int lane, int pos, int bucket, const float* iq, const float* iw,
                                           const BF* cache, float* scores, int* ids) {
    if (j >= bucket) return;
    float score = -CUDART_INF_F;
    if (j <= pos) {
        const BF* ik = cache + j * row + 2 * dim;
        const auto* key = reinterpret_cast<const __nv_bfloat162*>(ik);
        const float2 a = __bfloat1622float2(key[2 * lane]);
        const float2 b = __bfloat1622float2(key[2 * lane + 1]);
        score = 0.f;
#pragma unroll
        for (int h = 0; h < index_heads; ++h) {
            const auto* q = reinterpret_cast<const float4*>(iq + h * index_dim);
            const float4 v = q[lane];
            const float dot = bk::warp_reduce_sum((v.x * a.x + v.y * a.y) + (v.z * b.x + v.w * b.y));
            score = fmaf(iw[h] * rsqrtf(float(index_dim * index_heads)), fmaxf(dot, 0.f), score);
        }
    }
    if (lane == 0) {
        scores[j] = score;
        ids[j] = j;
    }
}

__global__ void index_kernel(const int* pos, int bucket, const float* iq, const float* iw,
                             const BF* cache, float* scores, int* ids) {
    index_stage(blockIdx.x * 8 + threadIdx.x / 32, threadIdx.x % 32, *pos, bucket, iq, iw, cache, scores, ids);
}

struct Tile {
    int rows[tile];
    float weight[tile];
};

// Each warp forms a query-key dot at a time. Then all channels apply the
// local, max-shifted exponentials to the same set of values.
__device__ __forceinline__ void tile_stage(int head, int part, int tid, int pos, const float* q, const int* ids,
                                          const BF* cache, Tile& t, Piece* pieces) {
    const int first = part * tile;
    const int n = min(tile, pos + 1 - first);
    if (n <= 0) return;
    const int lane = tid % 32;
    auto& p = pieces[head * parts + part];
    const float* query = q + head * dim;
    float qv[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) qv[d] = query[lane + 32 * d];
    for (int i = tid / 32; i < n; i += 8) {
        const int j = pos < top ? first + i : ids[first + i];
        const BF* key = cache + j * row;
        float dot = 0.f;
#pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(qv[d], __bfloat162float(key[lane + 32 * d]), dot);
        dot = bk::warp_reduce_sum(dot);
        if (lane == 0) {
            t.rows[i] = j;
            t.weight[i] = dot * (1.f / 16.f);
        }
    }
    __syncthreads();
    if (tid < 32) {
        const float a = tid < n ? t.weight[tid] : -CUDART_INF_F;
        const float b = tid + 32 < n ? t.weight[tid + 32] : -CUDART_INF_F;
        const float peak = bk::warp_max(fmaxf(a, b));
        const float u = expf(a - peak), v = expf(b - peak);
        const float denom = bk::warp_reduce_sum(u + v);
        t.weight[tid] = u;
        t.weight[tid + 32] = v;
        if (tid == 0) {
            p.peak = peak;
            p.denominator = denom;
        }
    }
    __syncthreads();
    float sum = 0.f;
#pragma unroll 8
    for (int i = 0; i < n; ++i)
        sum = fmaf(t.weight[i], __bfloat162float(cache[t.rows[i] * row + dim + tid]), sum);
    p.numerator[tid] = sum;
}

__global__ void tile_kernel(const int* pos, const float* q, const int* ids, const BF* cache, Piece* pieces) {
    __shared__ Tile t;
    const int r = blockIdx.z;
    tile_stage(blockIdx.y, blockIdx.x, threadIdx.x, pos[r], q+r*heads*dim, ids, cache, t, pieces+r*heads*parts);
}

__device__ __forceinline__ void merge_stage(int head, int tid, int pos, const Piece* pieces, float* coeff, float* out) {
    const int n = min(pos / tile + 1, parts);
    const auto* p = pieces + head * parts;
    if (tid < 32) {
        const float m = tid < n ? p[tid].peak : -CUDART_INF_F;
        const float scale = expf(m - bk::warp_max(m));
        const float denom = bk::warp_sum(tid < n ? scale * p[tid].denominator : 0.f);
        coeff[tid] = scale / denom;
    }
    __syncthreads();
    float v = 0.f;
#pragma unroll 4
    for (int i = 0; i < n; ++i) v = fmaf(coeff[i], p[i].numerator[tid], v);
    out[head * dim + tid] = v;
}

__global__ void merge_kernel(const int* pos, const Piece* pieces, float* out) {
    __shared__ float coeff[parts];
    const int r = blockIdx.y;
    merge_stage(blockIdx.x, threadIdx.x, pos[r], pieces+r*heads*parts, coeff, out+r*heads*dim);
}

size_t sort_bytes(int n) {
    size_t bytes = 0;
    check(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, (const float*) nullptr, (float*) nullptr,
                                                    (const int*) nullptr, (int*) nullptr, n));
    return bytes;
}

size_t padded(int n) { return (size_t(n) + 63) / 64 * 64; }

}  // namespace

size_t attention_scratch_bytes(int capacity) {
    if (capacity <= top) return query_tile*pieces_bytes;
    size_t bytes = sort_bytes(capacity);
    for (int n = 2 * top; n < capacity; n *= 2) bytes = std::max(bytes, sort_bytes(n));
    return std::max(query_tile*pieces_bytes, pieces_bytes + 4 * padded(capacity) * sizeof(float) + bytes);
}

void attention(const int* pos, int capacity, int bucket, const float* q, const float* k, const float* v,
               const float* iq, const float* ik, const float* iw, uint16_t* cache, void* scratch, float* out,
               cudaStream_t stream, int n) {
    if (n < 1 || bucket < 1 || bucket > capacity || (bucket > top && (!iq || !iw)))
        throw std::invalid_argument("nemochonk attention: invalid bucket or missing indexer");
    auto* kv = reinterpret_cast<BF*>(cache);
    auto* pieces = static_cast<Piece*>(scratch);
    // Each query is bounded by its own absolute position, even though all
    // of this block's keys are present when attention starts.
    store_kernel<<<n, dim, 0, stream>>>(pos, k, v, ik, kv);
    if (bucket <= top) {
        const int chunks = (bucket+tile-1)/tile;
        for (int r = 0; r < n; r += query_tile) {
            const int count = std::min(n-r,query_tile);
            tile_kernel<<<dim3(chunks,heads,count),dim,0,stream>>>(pos+r,q+r*heads*dim,nullptr,kv,pieces);
            merge_kernel<<<dim3(heads,count),dim,0,stream>>>(pos+r,pieces,out+r*heads*dim);
        }
        check(cudaGetLastError());
        return;
    }
    // Reuse a single index workspace even for the longest supported context.
    for (int r = 0; r < n; ++r) {
        int* selected = nullptr;
        const size_t stride = padded(bucket);
        auto* scores = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + pieces_bytes);
        auto* sorted = scores + stride;
        auto* ids = reinterpret_cast<int*>(sorted + stride);
        selected = ids + stride;
        index_kernel<<<(bucket + 7) / 8, 256, 0, stream>>>(pos+r, bucket, iq+r*index_dim*index_heads, iw+r*index_heads, kv, scores, ids);
        // A stable sort preserves lower token positions on equal scores.
        size_t bytes = sort_bytes(bucket);
        check(cub::DeviceRadixSort::SortPairsDescending(selected + stride, bytes, scores, sorted, ids,
                                                       selected, bucket, 0, 32, stream));
        tile_kernel<<<dim3(parts,heads),dim,0,stream>>>(pos+r,q+r*heads*dim,selected,kv,pieces);
        merge_kernel<<<heads,dim,0,stream>>>(pos+r,pieces,out+r*heads*dim);
    }
    check(cudaGetLastError());
}

}  // namespace basalt::models::nemochonk
