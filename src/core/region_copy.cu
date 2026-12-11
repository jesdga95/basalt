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

}  // namespace basalt::core
