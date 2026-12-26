// Cache readers for Hy4-flash chunked attention.
#pragma once

#include "basalt/kernels/mqa_chunk.cuh"
#include "basalt/models/hy4flash/kernels.hpp"
#include "kv_latent.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace basalt::models::hy4flash {
namespace {

namespace mqa = basalt::kernels::mqa;
constexpr int kFp8Codes = 512, kFp8ScaleOff = 512, kFp8RopeOff = 528;

// How the chunk stage reads a cache row (576 values: the latent, then the rope part; mqa_chunk.cuh has the interface).
struct RowF32 {
    using Raw4 = float4;
    using Raw2 = float2;
    using RawR = float2;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = 576 * 4;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const float4*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r)[i]; }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) { return reinterpret_cast<const float2*>(r + 2048)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { k[0] = v.x; k[1] = v.y; k[2] = v.z; k[3] = v.w; }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
    static __device__ __forceinline__ void cvtr(const RawR& v, float k[2]) { k[0] = v.x; k[1] = v.y; }
};
__device__ __forceinline__ void bf16x2(uint32_t v, float* k) {
    k[0] = __uint_as_float(v << 16);
    k[1] = __uint_as_float(v & 0xffff0000u);
}
__device__ __forceinline__ void f16x2(uint32_t v, float* k) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&v));
    k[0] = f.x;
    k[1] = f.y;
}
struct RowF16 {
    using Raw4 = uint2;
    using Raw2 = uint32_t;
    using RawR = uint32_t;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = 576 * 2;
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint2*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r + 1024)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) { f16x2(v.x, k); f16x2(v.y, k + 2); }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) { f16x2(v, k); }
    static __device__ __forceinline__ void cvtr(const RawR& v, float k[2]) { f16x2(v, k); }
};
// the FP8 row: a code times its group's scale (load4's j is its group: values 4 (lane + 32 j)..)
__device__ __forceinline__ float fp8_value(uint32_t code, float scale) {
    const __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3);
    return __half2float(__half(h)) * scale;
}
struct RowFp8 {
    using Raw4 = uint32_t;
    using Raw2 = uint2;   // two codes, the scale's bits
    using RawR = uint32_t;
    using Scales = float4;
    static constexpr int kRowBytes = kFp8RowBytes;
    static __device__ __forceinline__ Scales scales(const uint8_t* r) { return *reinterpret_cast<const float4*>(r + kFp8ScaleOff); }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r)[i]; }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) {
        return make_uint2(reinterpret_cast<const uint16_t*>(r)[i], __float_as_uint(reinterpret_cast<const float*>(r + kFp8ScaleOff)[i >> 6]));
    }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r + kFp8RopeOff)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales& s, int j, float k[4]) {
        const float sc = j == 0 ? s.x : j == 1 ? s.y : j == 2 ? s.z : s.w;
#pragma unroll
        for (int e = 0; e < 4; ++e) k[e] = fp8_value((v >> (8 * e)) & 0xffu, sc);
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        const float sc = __uint_as_float(v.y);
        k[0] = fp8_value(v.x & 0xffu, sc);
        k[1] = fp8_value((v.x >> 8) & 0xffu, sc);
    }
    static __device__ __forceinline__ void cvtr(const RawR& v, float k[2]) { bf16x2(v, k); }
};

// Each two- or four-value read lies inside one scale group. Carry that scale with its codes.
template <KvRow F>
struct RowPacked {
    using K = KvLatent<F>;
    using Raw4 = uint2;
    using Raw2 = uint2;
    using RawR = uint32_t;
    using Scales = mqa::NoScales;
    static constexpr int kRowBytes = K::bytes;
    uint8_t bytes[kRowBytes];
    static __device__ __forceinline__ Scales scales(const uint8_t*) { return {}; }
    static __device__ __forceinline__ Raw4 load4(const uint8_t* r, int i) {
        using Codes = std::conditional_t<K::int8, uint32_t, uint16_t>;
        return make_uint2(reinterpret_cast<const Codes*>(r)[i], __float_as_uint(K::scale(r, i * 4)));
    }
    static __device__ __forceinline__ Raw2 load2(const uint8_t* r, int i) {
        using Codes = std::conditional_t<K::int8, uint16_t, uint8_t>;
        return make_uint2(reinterpret_cast<const Codes*>(r)[i], __float_as_uint(K::scale(r, i * 2)));
    }
    static __device__ __forceinline__ RawR loadr(const uint8_t* r, int i) { return reinterpret_cast<const uint32_t*>(r + K::rope)[i]; }
    static __device__ __forceinline__ void cvt4(const Raw4& v, const Scales&, int, float k[4]) {
#pragma unroll
        for (int e = 0; e < 4; ++e) k[e] = K::decode(v.x >> (K::bits * e), __uint_as_float(v.y));
    }
    static __device__ __forceinline__ void cvt2(const Raw2& v, float k[2]) {
        k[0] = K::decode(v.x, __uint_as_float(v.y));
        k[1] = K::decode(v.x >> K::bits, __uint_as_float(v.y));
    }
    static __device__ __forceinline__ void cvtr(const RawR& v, float k[2]) { bf16x2(v, k); }
};

}  // namespace
}  // namespace basalt::models::hy4flash
