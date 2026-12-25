// src/core/region_copy.cu - see include/basalt/core/region_copy.hpp.
#include "basalt/core/region_copy.hpp"

#include <algorithm>

namespace basalt::core {
namespace {

constexpr int kLaunchRegions = 256;   // regions one launch takes (its arguments by value)
constexpr int kLaunchSpans = 64;      // spans one launch takes (keeps parameter struct well under 4 KiB)
constexpr int kThreads = 256;
constexpr int kBlocksPerRegion = 32;
constexpr int kSpanTotalBlocks = 192;

struct Batch {
    int n = 0;
    uint8_t* dev[kLaunchRegions] = {};
    uint64_t at[kLaunchRegions] = {};      // each region's offset in the packed buffer
    uint64_t bytes[kLaunchRegions] = {};
};

struct SpanBatch {
    int n = 0;
    uint8_t* dst[kLaunchSpans] = {};
    const uint8_t* src[kLaunchSpans] = {};
    uint64_t bytes[kLaunchSpans] = {};
};

__device__ inline void copy_span_stage(uint8_t* __restrict__ to, const uint8_t* __restrict__ from, uint64_t n,
                                       uint64_t bx, uint64_t gx) {
    const uint64_t stride = gx * kThreads;
    const uint64_t first = bx * kThreads + threadIdx.x;
    if ((((uintptr_t) to | (uintptr_t) from) & 15) == 0) {
        const uint64_t words = n >> 4;
        for (uint64_t i = first; i < words; i += stride)
            reinterpret_cast<uint4*>(to)[i] = reinterpret_cast<const uint4*>(from)[i];
        const uint64_t tail = words << 4;
        for (uint64_t i = tail + first; i < n; i += stride) to[i] = from[i];
    } else {
        for (uint64_t i = first; i < n; i += stride) to[i] = from[i];
    }
}

// Block (x, region): the region's bytes in 16-byte words when the region and its packed place allow, else bytes;
// blocks x stride over the region.
template<bool GATHER>
__global__ void __launch_bounds__(kThreads) region_copy_kernel(Batch b, uint8_t* packed) {
    const int r = blockIdx.y;
    uint8_t* dev = b.dev[r];
    uint8_t* pk = packed + b.at[r];
    uint8_t* to = GATHER ? pk : dev;
    const uint8_t* from = GATHER ? dev : pk;
    copy_span_stage(to, from, b.bytes[r], blockIdx.x, gridDim.x);
}

__global__ void __launch_bounds__(kThreads) span_copy_kernel(SpanBatch b) {
    const int r = blockIdx.y;
    copy_span_stage(b.dst[r], b.src[r], b.bytes[r], blockIdx.x, gridDim.x);
}

struct PermuteBatch {
    int n = 0;
    uint8_t* ptrs[kLaunchSpans] = {};
};

// Permutes one row-major MXFP4 W_down matrix [n_embd][n_ff] into a column-major destination (`dst`).
// Layout matches kernels::cpu::mxfp4_permute_down_colmajor bit for bit: per group cg in [0, n_ff / 32), n_embd E8M0
// scale bytes followed by 32 columns of (n_embd / 2) nibble bytes.
__device__ inline void permute_mxfp4_down_stage(uint8_t* __restrict__ dst_blob, const uint8_t* __restrict__ src,
                                                int n_embd, int n_ff, int cg) {
    const int n_groups = n_ff >> 5;
    const int n_chunks = n_embd >> 6;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t row_bytes = (size_t) n_groups * 17u;
    uint8_t* __restrict__ dst = dst_blob + (size_t) cg * group_bytes;

    for (int r = threadIdx.x; r < n_embd; r += kThreads)
        dst[r] = src[(size_t) r * row_bytes + (size_t) cg * 17u];

    uint8_t* __restrict__ cols = dst + (size_t) n_embd;
    __shared__ uint8_t smem[32][33];
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int r_lo_base = ch * 64;
        const int r_hi_base = r_lo_base + 32;
        const size_t ch_off = (size_t) ch * 32u;
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * kThreads;
            const int k = idx >> 4;
            const int m = idx & 15;
            const uint8_t vlo = src[(size_t) (r_lo_base + k) * row_bytes + (size_t) cg * 17u + 1u + (size_t) m];
            const uint8_t vhi = src[(size_t) (r_hi_base + k) * row_bytes + (size_t) cg * 17u + 1u + (size_t) m];
            smem[m][k] = (uint8_t) ((vlo & 0x0Fu) | ((vhi & 0x0Fu) << 4));
            smem[m + 16][k] = (uint8_t) (((vlo >> 4) & 0x0Fu) | (vhi & 0xF0u));
        }
        __syncthreads();
        for (int p = 0; p < 2; ++p) {
            const int idx = threadIdx.x + p * kThreads;
            const int m_col = idx >> 5;
            const int k = idx & 31;
            cols[(size_t) m_col * col_stride + ch_off + (size_t) k] = smem[m_col][k];
            cols[(size_t) (m_col + 16) * col_stride + ch_off + (size_t) k] = smem[m_col + 16][k];
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(kThreads) permute_mxfp4_down_kernel(PermuteBatch b, uint8_t* scratch, int n_embd,
                                                                      int n_ff) {
    const size_t down_bytes = (size_t) n_embd * (size_t) (n_ff >> 5) * 17u;
    permute_mxfp4_down_stage(scratch + (size_t) blockIdx.y * down_bytes, b.ptrs[blockIdx.y], n_embd, n_ff, blockIdx.x);
}

template<bool GATHER>
cudaError_t region_copy(const std::vector<DeviceRegion>& regions, uint8_t* packed, cudaStream_t stream) {
    uint64_t at = 0;
    size_t i = 0;
    while (i < regions.size()) {
        Batch b;
        uint64_t most = 0;
        for (; i < regions.size() && b.n < kLaunchRegions; ++i) {
            const DeviceRegion& r = regions[i];
            if (r.bytes == 0) continue;
            b.dev[b.n] = static_cast<uint8_t*>(r.dev);
            b.at[b.n] = at;
            b.bytes[b.n] = r.bytes;
            most = std::max<uint64_t>(most, r.bytes);
            at += r.bytes;
            ++b.n;
        }
        if (b.n == 0) break;
        const uint64_t want = (most / 16 + kThreads - 1) / kThreads;
        const unsigned gx = (unsigned) std::max<uint64_t>(1, std::min<uint64_t>(want, kBlocksPerRegion));
        region_copy_kernel<GATHER><<<dim3(gx, (unsigned) b.n), kThreads, 0, stream>>>(b, packed);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace

cudaError_t regions_gather(const std::vector<DeviceRegion>& regions, uint8_t* dst, cudaStream_t stream) {
    return region_copy<true>(regions, dst, stream);
}

cudaError_t regions_scatter(const std::vector<DeviceRegion>& regions, const uint8_t* src, cudaStream_t stream) {
    return region_copy<false>(regions, const_cast<uint8_t*>(src), stream);
}

cudaError_t copy_spans_sm(const SpanCopy* copies, int count, cudaStream_t stream) {
    int i = 0;
    while (i < count) {
        SpanBatch b;
        uint64_t most = 0;
        for (; i < count && b.n < kLaunchSpans; ++i) {
            const SpanCopy& c = copies[i];
            if (c.bytes == 0 || c.dst == nullptr || c.src == nullptr) continue;
            b.dst[b.n] = static_cast<uint8_t*>(c.dst);
            b.src[b.n] = static_cast<const uint8_t*>(c.src);
            b.bytes[b.n] = c.bytes;
            most = std::max<uint64_t>(most, c.bytes);
            ++b.n;
        }
        if (b.n == 0) break;
        const uint64_t want = ((most + 15) / 16 + kThreads - 1) / kThreads;
        const uint64_t cap = std::max<uint64_t>(1, (uint64_t) kSpanTotalBlocks / (uint64_t) b.n);
        const unsigned gx = (unsigned) std::max<uint64_t>(1, std::min<uint64_t>(want, cap));
        span_copy_kernel<<<dim3(gx, (unsigned) b.n), kThreads, 0, stream>>>(b);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

cudaError_t permute_mxfp4_down_colmajor_batch(uint8_t* const* downs, int count, int n_embd, int n_ff, uint8_t* scratch,
                                              size_t scratch_bytes, cudaStream_t stream) {
    if (count <= 0) return cudaSuccess;
    if (!downs || !scratch || n_embd <= 0 || n_ff <= 0 || (n_embd % 64) != 0 || (n_ff % 32) != 0)
        return cudaErrorInvalidValue;
    const int n_groups = n_ff / 32;
    const size_t down_bytes = (size_t) n_embd * (size_t) n_groups * 17u;
    const size_t batch_cap = std::min<size_t>((size_t) kLaunchSpans, scratch_bytes / down_bytes);
    if (batch_cap == 0) return cudaErrorInvalidValue;
    int i = 0;
    while (i < count) {
        PermuteBatch pb;
        SpanCopy cp[kLaunchSpans];
        for (; i < count && (size_t) pb.n < batch_cap; ++i) {
            if (!downs[i]) continue;
            pb.ptrs[pb.n] = downs[i];
            cp[pb.n] = {downs[i], scratch + (size_t) pb.n * down_bytes, down_bytes};
            ++pb.n;
        }
        if (pb.n == 0) break;
        permute_mxfp4_down_kernel<<<dim3((unsigned) n_groups, (unsigned) pb.n), kThreads, 0, stream>>>(pb, scratch,
                                                                                                       n_embd, n_ff);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
        if (const cudaError_t e = copy_spans_sm(cp, pb.n, stream); e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

}  // namespace basalt::core
