// Only called during initial placement and before any reader can observe a tile.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include "iq_kernels_files.hpp"

namespace basalt::kernels {
namespace {
struct ResidentChunk {
    uint8_t* at[256];
};
__device__ __forceinline__ uint32_t resident_word(const uint8_t* s, int pos) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(s + (pos & ~3));
    const int offset = (pos & 3) * 8;
    return offset ? __funnelshift_r(w[0], w[1], offset) : w[0];
}
template <bool Inverse>
__global__ void __launch_bounds__(256) resident_kernel(const __grid_constant__ ResidentChunk blobs, int* invalid) {
    extern __shared__ __align__(128) uint8_t tile[];
    const int t = threadIdx.x;
    uint8_t* dst = blobs.at[blockIdx.y] + blockIdx.x * 139264;
    // A whole 64-row tile no longer fits in shared memory. Hold the
    // second half in registers until the first is consumed. Complete
    // both reads before the first store to either half of the tile.
    uint4 second[17];
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const int j = t + 256 * i;
        reinterpret_cast<uint4*>(tile)[j] = reinterpret_cast<const uint4*>(dst)[j];
        second[i] = reinterpret_cast<const uint4*>(dst)[j + 4352];
    }
    __syncthreads();
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 17; ++i) reinterpret_cast<uint4*>(tile)[t + 256 * i] = second[i];
            __syncthreads();
        }
        if constexpr (!Inverse) {
            const int r = t & 15;
            for (int b = t >> 4; b < 128; b += 16) {
                const int pos = r * 2176 + b * 17;
                const auto x = tile[pos], y = tile[pos + 34816];
                if (unsigned(x - 48) > 122u || unsigned(y - 48) > 122u) atomicExch(invalid, 1);
                auto* lane = dst + (b & 1) * 69632;
                auto* d = lane + (b >> 1) * 64 + half * 32 + r;
                d[0] = x;
                d[16] = y;
                auto* q = reinterpret_cast<uint16_t*>(lane + 4096 + (b >> 1) * 1024 + half * 32) + (r & 7) * 2 + (r >> 3);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const auto a = resident_word(tile, pos + 1 + 4 * i);
                    const auto h = resident_word(tile, pos + 34817 + 4 * i);
                    const uint32_t low = (a & 0x0f0f0f0fu) | ((h & 0x0f0f0f0fu) << 4);
                    const uint32_t high = ((a >> 4) & 0x0f0f0f0fu) | (h & 0xf0f0f0f0u);
                    q[32 * i] = uint16_t(low);
                    q[32 * i + 256] = uint16_t(low >> 16);
                    q[32 * i + 128] = uint16_t(high);
                    q[32 * i + 384] = uint16_t(high >> 16);
                }
            }
        } else {
            // Here each source half is one block parity across all 64 rows.
            const int r = t & 63, shift = (r & 16) >> 2;
            for (int k = t >> 6; k < 64; k += 4) {
                uint8_t* p = dst + 2176 * r + (2 * k + half) * 17;
                p[0] = tile[k * 64 + r];
                const uint8_t* s = tile + 4096 + k * 1024 + (r & 32) + (r & 7) * 4 + ((r & 8) >> 2);
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int a = (i >> 2) * 64 + (i & 1) + ((i & 2) << 8);
                    p[1 + i] = ((s[a] >> shift) & 15) | (((s[256 + a] >> shift) & 15) << 4);
                }
            }
        }
    }
}
} // namespace

// Addresses are distinct private device planes. A failed operation fails the
// attach, so a partially changed representation can never reach a session.
bool resident_mxfp4(uint8_t* const* planes, int n, bool inverse, bool& valid) {
    valid = true;
    if (!n) return true;
    iq_files::load_modules();
    auto kernel = inverse ? resident_kernel<true> : resident_kernel<false>;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 69632) != cudaSuccess) return false;
    int* flag = nullptr;
    if (cudaMalloc(&flag, sizeof(int)) != cudaSuccess) return false;
    bool ok = cudaMemset(flag, 0, sizeof(int)) == cudaSuccess;
    for (int base = 0; ok && base < n; base += 256) {
        const int count = n - base < 256 ? n - base : 256;
        ResidentChunk map{};
        for (int i = 0; i < count; ++i) map.at[i] = planes[base + i];
        kernel<<<dim3(12, count), 256, 69632>>>(map, flag);
        ok = cudaGetLastError() == cudaSuccess;
    }
    int failed = 0;
    ok = cudaStreamSynchronize(nullptr) == cudaSuccess && ok;
    if (ok) ok = cudaMemcpy(&failed, flag, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
    valid = failed == 0;
    return cudaFree(flag) == cudaSuccess && ok;
}
} // namespace basalt::kernels
