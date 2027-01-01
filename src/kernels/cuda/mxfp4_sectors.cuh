#pragma once
namespace basalt::kernels {
namespace {
// Each half warp reads either or both 32-byte halves for 16 pairs of outputs.
// Skip loads of inactive groups, keeping the original lane and reduction
// order. The zero input still contributes a zero integer product.
__device__ __forceinline__ int sector_load(const unsigned short* p, int active) {
    int q = 0;
    asm("{ .reg .pred take; setp.ne.b32 take, %1, 0; @take ld.global.cg.u16 %0, [%2]; }" : "+r"(q) : "r"(active), "l"(p));
    return q;
}

__device__ __forceinline__ float sector_scale(uint8_t e) {
    // The resident path has already checked the [48,170] E8M0 range.
    return __uint_as_float((static_cast<unsigned>(e) - 1u) << 23);
}
template <int N, bool Paired, bool Mapped>
__device__ __forceinline__ void sector_dot(const unsigned char* __restrict__ tile, uint8_t* __restrict__ staged,
                                           const int* __restrict__ dst, float* __restrict__ out,
                                           float* __restrict__ partial) {
    const auto* hq = reinterpret_cast<const block_q8_1*>(staged);
    const int t = threadIdx.x, j = t >> 4, r = t & 15;
    const int start = j >> 1, iq = 2 * (j & 1);
    const auto* base = tile + (start & 1) * 69632 + (start >> 1) * 64 + r + 32 * (blockIdx.x & 1);
    // The two adjacent halfwords feed the same eight-row tensor lane.
    const auto* blocks = tile + (start & 1) * 69632 + 4096 + (start >> 1) * 1024 + iq * 64 + 32 * (blockIdx.x & 1);
    const auto* head = reinterpret_cast<const unsigned short*>(blocks) + 2 * (r & 7) + (r >> 3);
    float s[N][2] = {};
#pragma unroll 4
    for (int i = 0; i < 8; i++) {
        const int b = i * 16 + start;
        const float w0 = sector_scale(base[512 * i]), w1 = sector_scale(base[512 * i + 16]);
        int v[N][2] = {};
#pragma unroll
        for (int g = 0; g < 4; g++) {
            int l = (g & 1) + (g & 2) * 2;
            int a[N], any = 0;
#pragma unroll
            for (int n = 0; n < N; n++) {
                a[n] = reinterpret_cast<const int*>(hq[n * 128 + b].qs)[iq + l];
                any |= a[n];
            }
            const auto* wp = head + 4096 * i + 32 * l;
            int2 q;
            if constexpr (Paired) {
                q = mx4_join(sector_load(wp, any & 65535), sector_load(wp + 256, unsigned(any) >> 16));
            } else {
                unsigned word =
                    unsigned(sector_load(wp, any & 65535)) | (unsigned(sector_load(wp + 256, unsigned(any) >> 16)) << 16);
                q = get_int_from_table_16(word, kvalues_mxfp4);
            }
#pragma unroll
            for (int n = 0; n < N; n++) {
                v[n][0] = ggml_cuda_dp4a(q.x, a[n], v[n][0]);
                v[n][1] = ggml_cuda_dp4a(q.y, a[n], v[n][1]);
            }
        }
#pragma unroll
        for (int n = 0; n < N; n++) {
            const float d = __low2float(hq[n * 128 + b].ds);
            s[n][0] += (d * w0) * v[n][0];
            s[n][1] += (d * w1) * v[n][1];
        }
    }
#pragma unroll
    for (int n = 0; n < N; n++) {
        partial[n * 1024 + (r << 5) + (j ^ (r << 1))] = s[n][0];
        partial[n * 1024 + 512 + (r << 5) + (j ^ (r << 1))] = s[n][1];
    }
    __syncthreads();
    // All warps have finished reading the inputs. Reuse the buffer to collect
    // the warp leaders' results for one contiguous store per mapped row and block.
    auto* reply = reinterpret_cast<float*>(staged);
    const int warp = t >> 5, lane = t & 31;
#pragma unroll
    for (int n = 0; n < N; n++) {
#pragma unroll
        for (int a = 0; a < 2; a++) {
            float v = warp_sum(partial[n * 1024 + a * 512 + (warp << 5) + (lane ^ (warp << 1))]);
            if (!lane) {
                if constexpr (Mapped) reply[n * 32 + warp + 16 * a] = v;
                else out[dst[n] * 768 + blockIdx.x * 32 + warp + 16 * a] = v;
            }
        }
    }
    if constexpr (Mapped) {
        __syncthreads();
        if (warp < N) out[dst[warp] * 768 + blockIdx.x * 32 + lane] = reply[t];
    }
}
template <bool Paired, bool Mapped>
__global__ void __launch_bounds__(512, 2)
    sector_down(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ start, const int* __restrict__ ng,
                const int* __restrict__ ent, const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                float* __restrict__ out) {
    // A mapped response can have four rows referencing the same
    // expert. Visit the data once for that case, preserving row order.
    constexpr int batch = Mapped && Paired ? 4 : 3;
    __shared__ float partial[batch * 1024];
    // All 32 outputs share each quantized input strip.
    __shared__ alignas(16) uint8_t staged[batch * 4608];
    pdl_wait();
    for (int g = blockIdx.y; g < *ng; g += gridDim.y) {
        const auto* tile = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + L.down_off + (blockIdx.x >> 1) * 139264;
        int end = start[g + 1];
        for (int e = start[g]; e < end; e += batch) {
            if (e != start[g] || g != (int)blockIdx.y) __syncthreads();
            for (int r = threadIdx.x; r < min(end - e, batch) * 288; r += 512)
                mxfp4_cp_async_ca_16(staged + r * 16, reinterpret_cast<const uint8_t*>(hq + 128 * e) + r * 16);
            mxfp4_cp_async_commit();
            mxfp4_cp_async_wait<0>();
            __syncthreads();
            if (end - e == 1)
                sector_dot<1, Paired, Mapped>(tile, staged, ent + e, out, partial);
            else if (end - e == 2)
                sector_dot<2, Paired, Mapped>(tile, staged, ent + e, out, partial);
            else if constexpr (batch == 4) {
                if (end - e == 3)
                    sector_dot<3, Paired, Mapped>(tile, staged, ent + e, out, partial);
                else
                    sector_dot<4, Paired, Mapped>(tile, staged, ent + e, out, partial);
            } else sector_dot<3, Paired, Mapped>(tile, staged, ent + e, out, partial);
        }
    }
}
} // namespace
} // namespace basalt::kernels
