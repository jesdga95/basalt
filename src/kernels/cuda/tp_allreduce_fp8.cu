// src/kernels/cuda/tp_allreduce_fp8.cu - the compressed sliced 2-GPU P2P all-reduces for prefill (BF16, and
// block-scaled INT8: Q8_0 with a BF16 scale) and the sequence-parallel Q8_0 prompt exchange.
//
// BF16: each rank packs the half of its FP32 partial the peer sums to BF16 and sends it contiguously; the sums go back
// as BF16 and are read in place from the two all-gather halves (no unpack copy).
//
// Each 32-element block along a row encodes as 32 signed INT8 codes (32 B) + 1 BF16 exact scale (2 B), cutting
// P2P traffic relative to BF16 (1.0625 vs 2 B/elem) while preserving 7-bit mantissa precision and reusing the
// existing TpSync sliced receive buffers with zero extra VRAM.
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

struct Fp8SliceLayout {
    size_t off;         // byte offset of this slice's codes from buffer half base (16B aligned)
    size_t scale_off;   // byte offset of this slice's scales from slice's codes (16B aligned)
    size_t bytes;       // total contiguous bytes for this half-slice (16B aligned)
};

void slice_bounds(int rows, int slices, int s, int& r0, int& nr) noexcept {
    r0 = (int) ((int64_t) rows * s / slices);
    nr = (int) ((int64_t) rows * (s + 1) / slices) - r0;
}

int fp8_slice_count(int rows, int row_elems) noexcept {
    int slices = detail::tp_sliced_count_wide(rows);
    if (row_elems <= 1024) slices = std::min(slices, 2);
    return slices;
}

Fp8SliceLayout fp8_slice_layout(int rows, int row_elems, int slices, int s) noexcept {
    const size_t h = (size_t) (row_elems / 2);
    size_t cur = 0;
    Fp8SliceLayout out{};
    for (int i = 0; i <= s; ++i) {
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, i, r0, nr);
        const size_t half_elems = (size_t) nr * h;
        const size_t scale_off = (half_elems + 15u) & ~(size_t) 15u;
        const size_t scale_bytes = (half_elems >> 5) * sizeof(uint16_t);
        const size_t half_bytes = scale_off + ((scale_bytes + 15u) & ~(size_t) 15u);
        out = {cur, scale_off, half_bytes};
        cur += half_bytes;
    }
    return out;
}

size_t fp8_total_bytes(int rows, int row_elems, int slices) noexcept {
    const Fp8SliceLayout last = fp8_slice_layout(rows, row_elems, slices, slices - 1);
    return last.off + last.bytes;
}

__device__ __forceinline__ float bf16_scale_to_f32(uint16_t sb) {
    return __uint_as_float((uint32_t) sb << 16);
}

__device__ __forceinline__ void encode_q8_bf16(float amax, uint16_t& sb, float& inv) {
    if (!(amax > 0.0f) || !isfinite(amax)) {
        sb = 0u;
        inv = 0.0f;
        return;
    }
    const float raw = amax * (1.0f / 127.0f);
    uint32_t u = __float_as_uint(raw);
    if (u < 0x7F7F0000u && (u & 0xFFFFu)) u += 0x00010000u;   // ceil to BF16 so |x| / scale <= 127
    sb = (uint16_t) (u >> 16);
    const float s = __uint_as_float((uint32_t) sb << 16);
    inv = s > 0.0f ? (1.0f / s) : 0.0f;
}

__device__ __forceinline__ uint32_t f32x4_to_q8x4(float4 v, float inv) {
    auto q = [inv](float x) -> uint32_t {
        int i = __float2int_rn(x * inv);
        i = i < -127 ? -127 : (i > 127 ? 127 : i);
        return (uint32_t) (i & 0xFF);
    };
    return q(v.x) | (q(v.y) << 8) | (q(v.z) << 16) | (q(v.w) << 24);
}

__device__ __forceinline__ float4 q8x4_to_f32x4(uint32_t packed, float scale) {
    const float b0 = (float) static_cast<int8_t>(packed & 0xFFu);
    const float b1 = (float) static_cast<int8_t>((packed >> 8) & 0xFFu);
    const float b2 = (float) static_cast<int8_t>((packed >> 16) & 0xFFu);
    const float b3 = (float) static_cast<int8_t>(packed >> 24);
    return make_float4(b0 * scale, b1 * scale, b2 * scale, b3 * scale);
}

// Each warp of 32 lanes covers 4 independent 32-element blocks (8 lanes per block, 1 float4 per lane).
// h is guaranteed to be a multiple of 32, so hv = h >> 2 is a multiple of 8; looping to hv_pad (multiple of 32)
// keeps all 32 lanes active for __shfl_xor_sync(0xffffffffu, ...).
template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_pack_fp8_half_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                        uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                        int nr, int row_elems, int c0, int h) {
    const int hv = h >> 2;
    const int hv_pad = (hv + 31) & ~31;
    const int hs = h >> 5;
    const int part = threadIdx.x & 7;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t src_off = (int64_t) row * row_elems + c0;
        uint32_t* dst_c = reinterpret_cast<uint32_t*>(out_codes + (size_t) row * h);
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(out_scales) + (size_t) row * hs;
        for (int vi = (int) threadIdx.x; vi < hv_pad; vi += kThreads) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
            float amax = 0.f;
            if (vi < hv) {
                const int col = vi << 2;
                a = *reinterpret_cast<const float4*>(in_local + src_off + col);
                if (in_local2) {
                    const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + src_off + col);
                    a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
                }
                amax = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            }
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            uint16_t sb = 0u;
            float inv = 0.f;
            encode_q8_bf16(amax, sb, inv);
            if (vi < hv) {
                dst_c[vi] = f32x4_to_q8x4(a, inv);
                if (part == 0) dst_s[vi >> 3] = sb;
            }
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_fp8_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                         const uint8_t* __restrict__ recv_codes, const uint8_t* __restrict__ recv_scales,
                         uint8_t* __restrict__ out_codes, uint8_t* __restrict__ out_scales,
                         int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    const int hv_pad = (hv + 31) & ~31;
    const int hs = h >> 5;
    const int part = threadIdx.x & 7;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const uint32_t* rc = reinterpret_cast<const uint32_t*>(recv_codes + (size_t) row * h);
        const uint16_t* rs = reinterpret_cast<const uint16_t*>(recv_scales) + (size_t) row * hs;
        uint32_t* dst_c = reinterpret_cast<uint32_t*>(out_codes + (size_t) row * h);
        uint16_t* dst_s = reinterpret_cast<uint16_t*>(out_scales) + (size_t) row * hs;
        for (int vi = (int) threadIdx.x; vi < hv_pad; vi += kThreads) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            float amax = 0.f;
            if (vi < hv) {
                const int col = vi << 2;
                float4 a = *reinterpret_cast<const float4*>(in_local + row_off + col);
                if (in_local2) {
                    const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + row_off + col);
                    a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
                }
                const float4 b = q8x4_to_f32x4(rc[vi], bf16_scale_to_f32(rs[vi >> 3]));
                const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
                sum = make_float4(r0.x + r1.x, r0.y + r1.y, r0.z + r1.z, r0.w + r1.w);
                amax = fmaxf(fmaxf(fabsf(sum.x), fabsf(sum.y)), fmaxf(fabsf(sum.z), fabsf(sum.w)));
            }
#pragma unroll
            for (int off = 4; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            uint16_t sb = 0u;
            float inv = 0.f;
            encode_q8_bf16(amax, sb, inv);
            if (vi < hv) {
                dst_c[vi] = f32x4_to_q8x4(sum, inv);
                if (part == 0) dst_s[vi >> 3] = sb;
            }
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_pack_bf16_half_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                         uint16_t* __restrict__ out16, int nr, int row_elems, int c0, int h) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t src_off = (int64_t) row * row_elems + c0;
        const int64_t dst_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            float4 a = *reinterpret_cast<const float4*>(in_local + src_off + col);
            if (in_local2) {
                const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + src_off + col);
                a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
            }
            const __nv_bfloat162 lo = __floats2bfloat162_rn(a.x, a.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(a.z, a.w);
            *reinterpret_cast<uint2*>(out16 + dst_off + col) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    }
}

template <int kThreads>
__global__ void __launch_bounds__(kThreads)
tp_sliced_sum_bf16_kernel(const float* __restrict__ in_local, const float* __restrict__ in_local2,
                          const uint16_t* __restrict__ recv16, uint16_t* __restrict__ out16,
                          int nr, int row_elems, int c0, int h, int rank) {
    const int hv = h >> 2;
    for (int row = (int) blockIdx.x; row < nr; row += (int) gridDim.x) {
        const int64_t row_off = (int64_t) row * row_elems + c0;
        const int64_t half_off = (int64_t) row * h;
        for (int vi = (int) threadIdx.x; vi < hv; vi += kThreads) {
            const int col = vi << 2;
            float4 a = *reinterpret_cast<const float4*>(in_local + row_off + col);
            if (in_local2) {
                const float4 a2 = *reinterpret_cast<const float4*>(in_local2 + row_off + col);
                a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
            }
            const uint2 rb = *reinterpret_cast<const uint2*>(recv16 + half_off + col);
            const float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.x));
            const float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rb.y));
            const float4 b = make_float4(b0.x, b0.y, b1.x, b1.y);
            const float4 r0 = rank == 0 ? a : b, r1 = rank == 0 ? b : a;
            const __nv_bfloat162 lo = __floats2bfloat162_rn(r0.x + r1.x, r0.y + r1.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(r0.z + r1.z, r0.w + r1.w);
            *reinterpret_cast<uint2*>(out16 + half_off + col) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
        }
    }
}

}  // namespace

bool tp_sliced_bf16_fits(const TpSync& sync, int rows, int row_elems) {
    return sync.link == TpLink::P2P && (sync.sl_elems & 7) == 0 && (row_elems & 7) == 0 &&
           tp_sliced_f32_fits(sync, rows, row_elems);
}

void tp_sliced_bf16_rows(const TpSlicedBf16& p, int s, int& r0, int& nr) {
    r0 = (int) ((int64_t) p.rows * s / p.slices);
    nr = (int) ((int64_t) p.rows * (s + 1) / p.slices) - r0;
}

TpSlicedBf16 tp_sliced_begin_bf16(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                  const std::function<void(int r0, int nr)>& produce, const float* in_local2) {
    if (!tp_sliced_bf16_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_bf16: %d rows of %d unsupported", rows, row_elems);
        std::exit(1);
    }
    const size_t half_cap = (size_t) sync.sl_elems / 2;
    uint16_t* const my_recv_sl = reinterpret_cast<uint16_t*>(sync.my_recv_sl);
    uint16_t* const my_send_sl = my_recv_sl + half_cap;
    uint16_t* const peer_recv_sl = reinterpret_cast<uint16_t*>(sync.peer_recv_sl);
    uint16_t* const my_recv_ag = reinterpret_cast<uint16_t*>(sync.my_recv_ag_f32);
    uint16_t* const my_send_ag = my_recv_ag + half_cap;
    uint16_t* const peer_recv_ag = reinterpret_cast<uint16_t*>(sync.peer_recv_ag_f32);

    int slices = detail::tp_sliced_count_wide(rows);
    if (row_elems <= 1024) slices = std::min(slices, 2);
    TpSlicedBf16 p{in_local, in_local2, my_send_ag, my_recv_ag, rows, row_elems, slices, sync.rank, false};
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    const uint64_t ep = ++sync.sl_epoch;
    const int h = row_elems / 2;
    const int my_c0 = sync.rank * h;
    const int peer_c0 = (1 - sync.rank) * h;

    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        if (produce) produce(r0, nr);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        tp_pack_bf16_half_kernel<256><<<blocks, 256, 0, cs>>>(
            in_local + (size_t) r0 * row_elems, in2_s, my_send_sl + (size_t) r0 * h, nr, row_elems, peer_c0, h);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!detail::tp_dma_rendezvous(sync, 0, ep)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);

    auto push_rs = [&](int s) -> bool {
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        const size_t half_off = (size_t) r0 * (size_t) h;
        const size_t bytes = (size_t) nr * (size_t) h * sizeof(uint16_t);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_sl + half_off, my_send_sl + half_off, bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        return detail::tp_dma_rendezvous(sync, 1, post_ep);
    };
    if (!push_rs(0)) return p;
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices && !push_rs(s + 1)) return p;
        int r0 = 0, nr = 0;
        tp_sliced_bf16_rows(p, s, r0, nr);
        const size_t half_off = (size_t) r0 * (size_t) h;
        const size_t bytes = (size_t) nr * (size_t) h * sizeof(uint16_t);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        tp_sliced_sum_bf16_kernel<256><<<blocks, 256, 0, ss>>>(
            in_local + (size_t) r0 * row_elems, in2_s, my_recv_sl + half_off, my_send_ag + half_off,
            nr, row_elems, my_c0, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_ag + half_off, my_send_ag + half_off, bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[s]), cp);
    }
    if (!detail::tp_dma_rendezvous(sync, 2, ep)) return p;
    p.live = true;
    return p;
}

void tp_sliced_slice_bf16(const TpSlicedBf16& p, int s, const TpSync& sync, void* stream,
                          const uint16_t*& lo_bf16, const uint16_t*& hi_bf16) {
    int r0 = 0, nr = 0;
    tp_sliced_bf16_rows(p, s, r0, nr);
    const size_t half_off = (size_t) r0 * (size_t) (p.row_elems / 2);
    if (p.live) {
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
    }
    lo_bf16 = (p.rank == 0 ? p.my_ag : p.peer_ag) + half_off;
    hi_bf16 = (p.rank == 0 ? p.peer_ag : p.my_ag) + half_off;
}

void tp_sliced_end_bf16(const TpSlicedBf16& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

bool tp_sliced_fp8_fits(const TpSync& sync, int rows, int row_elems) noexcept {
    if (sync.link != TpLink::P2P || sync.sl_copy == nullptr || sync.dma_bar == nullptr ||
        sync.my_recv_sl == nullptr || sync.peer_recv_sl == nullptr ||
        sync.my_recv_ag_f32 == nullptr || sync.peer_recv_ag_f32 == nullptr ||
        sync.peer_dev < 0 || rows <= 0 || row_elems <= 0 || (row_elems % 64) != 0 ||
        (sync.sl_elems & 15) != 0 || (int64_t) rows * row_elems > sync.sl_elems) {
        return false;
    }
    const int slices = fp8_slice_count(rows, row_elems);
    return fp8_total_bytes(rows, row_elems, slices) <= (size_t) sync.sl_elems;
}

void tp_sliced_fp8_rows(const TpSlicedFp8& p, int s, int& r0, int& nr) noexcept {
    slice_bounds(p.rows, p.slices, s, r0, nr);
}

TpSlicedFp8 tp_sliced_begin_fp8(const float* in_local, int rows, int row_elems, const TpSync& sync, void* stream,
                                const std::function<void(int r0, int nr)>& produce, const float* in_local2) {
    if (!tp_sliced_fp8_fits(sync, rows, row_elems)) {
        basalt::log::error("basalt tp", "tp_sliced_begin_fp8: %d rows of %d unsupported", rows, row_elems);
        std::exit(1);
    }
    // my_recv_sl / my_recv_ag_f32 each hold sl_elems/2 floats = 2 * sl_elems bytes; split evenly into recv + send.
    const size_t half_cap_bytes = (size_t) sync.sl_elems;
    uint8_t* const my_recv_sl = reinterpret_cast<uint8_t*>(sync.my_recv_sl);
    uint8_t* const my_send_sl = my_recv_sl + half_cap_bytes;
    uint8_t* const peer_recv_sl = reinterpret_cast<uint8_t*>(sync.peer_recv_sl);
    uint8_t* const my_recv_ag = reinterpret_cast<uint8_t*>(sync.my_recv_ag_f32);
    uint8_t* const my_send_ag = my_recv_ag + half_cap_bytes;
    uint8_t* const peer_recv_ag = reinterpret_cast<uint8_t*>(sync.peer_recv_ag_f32);

    const int slices = fp8_slice_count(rows, row_elems);
    TpSlicedFp8 p{in_local, in_local2, my_send_ag, my_recv_ag, rows, row_elems, slices, sync.rank, false};
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    cudaStream_t ss = static_cast<cudaStream_t>(sync.sl_sum);
    const uint64_t ep = ++sync.sl_epoch;
    const int h = row_elems / 2;
    const int my_c0 = sync.rank * h;
    const int peer_c0 = (1 - sync.rank) * h;

    for (int s = 0; s < slices; ++s) {
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, s, r0, nr);
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        if (produce) produce(r0, nr);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        uint8_t* dst_c = my_send_sl + lay.off;
        uint8_t* dst_s = dst_c + lay.scale_off;
        tp_pack_fp8_half_kernel<256><<<blocks, 256, 0, cs>>>(
            in_local + (size_t) r0 * row_elems, in2_s, dst_c, dst_s, nr, row_elems, peer_c0, h);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_in_ev[s]), cs);
    }
    if (!detail::tp_dma_rendezvous(sync, 0, ep)) return p;
    cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_used_ev), 0);

    auto push_rs = [&](int s) -> bool {
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_sl + lay.off, my_send_sl + lay.off, lay.bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sent_ev[s]), cp);
        const uint64_t post_ep = ep * (uint64_t) TpSync::kMaxSlices + (uint64_t) (s + 1);
        return detail::tp_dma_rendezvous(sync, 1, post_ep);
    };
    if (!push_rs(0)) return p;
    for (int s = 0; s < slices; ++s) {
        if (s + 1 < slices && !push_rs(s + 1)) return p;
        int r0 = 0, nr = 0;
        slice_bounds(rows, slices, s, r0, nr);
        const Fp8SliceLayout lay = fp8_slice_layout(rows, row_elems, slices, s);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.sl_in_ev[s]), 0);
        cudaStreamWaitEvent(ss, static_cast<cudaEvent_t>(sync.peer_sl_sent_ev[s]), 0);
        const int blocks = std::max(1, std::min(256, nr));
        const float* in2_s = in_local2 ? in_local2 + (size_t) r0 * row_elems : nullptr;
        const uint8_t* rc = my_recv_sl + lay.off;
        const uint8_t* rs = rc + lay.scale_off;
        uint8_t* oc = my_send_ag + lay.off;
        uint8_t* os = oc + lay.scale_off;
        tp_sliced_sum_fp8_kernel<256><<<blocks, 256, 0, ss>>>(
            in_local + (size_t) r0 * row_elems, in2_s, rc, rs, oc, os, nr, row_elems, my_c0, h, sync.rank);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), ss);
        cudaStreamWaitEvent(cp, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaMemcpyAsync(peer_recv_ag + lay.off, my_send_ag + lay.off, lay.bytes, cudaMemcpyDefault, cp);
        cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_push_ev[s]), cp);
    }
    if (!detail::tp_dma_rendezvous(sync, 2, ep)) return p;
    p.live = true;
    return p;
}

void tp_sliced_slice_fp8(const TpSlicedFp8& p, int s, const TpSync& sync, void* stream,
                         const uint8_t*& lo_codes, const uint8_t*& lo_scales,
                         const uint8_t*& hi_codes, const uint8_t*& hi_scales) {
    const Fp8SliceLayout lay = fp8_slice_layout(p.rows, p.row_elems, p.slices, s);
    if (p.live) {
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sum_ev[s]), 0);
        cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.peer_sl_push_ev[s]), 0);
    }
    const uint8_t* lo_base = (p.rank == 0 ? p.my_ag : p.peer_ag) + lay.off;
    const uint8_t* hi_base = (p.rank == 0 ? p.peer_ag : p.my_ag) + lay.off;
    lo_codes = lo_base;
    lo_scales = lo_base + lay.scale_off;
    hi_codes = hi_base;
    hi_scales = hi_base + lay.scale_off;
}

void tp_sliced_end_fp8(const TpSlicedFp8& p, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_sent_ev[p.slices - 1]), 0);
    cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(sync.sl_push_ev[p.slices - 1]), 0);
    cudaEventRecord(static_cast<cudaEvent_t>(sync.sl_used_ev), cs);
}

// ---- Sequence-parallel exchange ------------------------------------------------------------------------------------
// Rank r's receive area (my_recv_sl's first sl_elems bytes) holds the peer's Q8_0 partials of r's slices back to back;
// the send area (the next sl_elems bytes) holds this rank's Q8_0 partials of the peer's slices at the offsets the peer's
// receive area uses. Events: sl_in_ev[s] (peer slice packed), sl_sent_ev[s] (peer slice landed in the peer),
// sl_sum_ev[s] (own slice's outputs written), sl_push_ev[s] (own slice's outputs landed in the peer), sl_used_ev
// (recorded at begin, after every earlier reader of the receive area and of the gather targets, and again at end).
namespace {

Fp8SliceLayout sp_slice_layout(const TpSpPlan& pl, int s) noexcept {
    const int lo = pl.own_lo(pl.owner(s));
    size_t cur = 0;
    Fp8SliceLayout out{};
    for (int i = lo; i <= s; ++i) {
        const size_t elems = (size_t) pl.nr[i] * (size_t) pl.row_elems;
        const size_t scale_off = (elems + 15u) & ~(size_t) 15u;
        const size_t scale_bytes = (elems >> 5) * sizeof(uint16_t);
        const size_t bytes = scale_off + ((scale_bytes + 15u) & ~(size_t) 15u);
        out = {cur, scale_off, bytes};
        cur += bytes;
    }
    return out;
}

cudaEvent_t ev(void* e) { return static_cast<cudaEvent_t>(e); }

}  // namespace

int tp_sp_split(int rows) noexcept {
    if (rows < 256) return (rows + 1) / 2;
    return std::min(rows, (((rows + 1) / 2 + 127) / 128) * 128);
}

bool tp_sp_plan(const TpSync& sync, int rows, int row_elems, int max_slice_rows, TpSpPlan& pl) noexcept {
    pl = TpSpPlan{};
    if (sync.link != TpLink::P2P || sync.sl_copy == nullptr || sync.sl_push == nullptr || sync.dma_bar == nullptr ||
        sync.my_recv_sl == nullptr || sync.peer_recv_sl == nullptr || sync.peer_dev < 0 || rows < 2 ||
        row_elems <= 0 || (row_elems % 64) != 0 || max_slice_rows <= 0 || (sync.sl_elems & 15) != 0)
        return false;
    const int n0 = tp_sp_split(rows);
    if (n0 <= 0 || n0 >= rows) return false;
    pl.rows = rows, pl.row_elems = row_elems, pl.n0 = n0;
    int s = 0;
    for (int r = 0; r < 2; ++r) {
        const int base = r == 0 ? 0 : n0, n = r == 0 ? n0 : rows - n0;
        const int k = std::min({TpSync::kMaxSlices / 2, std::max(1, (n + 2047) / 2048), n});
        if ((n + k - 1) / k > max_slice_rows) return false;
        if (r == 1) pl.first1 = s;
        for (int j = 0; j < k; ++j) {
            const int a = (int) ((int64_t) n * j / k), b = (int) ((int64_t) n * (j + 1) / k);
            pl.r0[s] = base + a;
            pl.nr[s] = b - a;
            ++s;
        }
    }
    pl.slices = s;
    for (int r = 0; r < 2; ++r) {
        const Fp8SliceLayout last = sp_slice_layout(pl, pl.own_hi(r) - 1);
        if (last.off + last.bytes > (size_t) sync.sl_elems) {
            pl = TpSpPlan{};
            return false;
        }
    }
    return true;
}

TpSp tp_sp_begin(const TpSpPlan& plan, const float* in_local, const float* in_local2, const TpSync& sync,
                 void* stream, const std::function<void(int r0, int nr)>& produce) {
    TpSp p{plan, 0, sync.rank, in_local != nullptr, false};
    if (plan.slices <= 0) {
        basalt::log::error("basalt tp", "tp_sp_begin: empty plan");
        std::exit(1);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t cp = static_cast<cudaStream_t>(sync.sl_copy);
    const size_t half_cap = (size_t) sync.sl_elems;
    uint8_t* const my_send = reinterpret_cast<uint8_t*>(sync.my_recv_sl) + half_cap;
    uint8_t* const peer_recv = reinterpret_cast<uint8_t*>(sync.peer_recv_sl);
    const int E = plan.row_elems, peer = 1 - sync.rank;
    p.ep = ++sync.sl_epoch;
    cudaEventRecord(ev(sync.sl_used_ev), cs);
    for (int s = plan.own_lo(peer); s < plan.own_hi(peer); ++s) {
        const int r0 = plan.r0[s], nr = plan.nr[s];
        if (produce) produce(r0, nr);
        if (!in_local) continue;
        const Fp8SliceLayout lay = sp_slice_layout(plan, s);
        const int blocks = std::max(1, std::min(256, nr));
        tp_pack_fp8_half_kernel<256><<<blocks, 256, 0, cs>>>(
            in_local + (size_t) r0 * E, in_local2 ? in_local2 + (size_t) r0 * E : nullptr, my_send + lay.off,
            my_send + lay.off + lay.scale_off, nr, E, 0, E);
        cudaEventRecord(ev(sync.sl_in_ev[s]), cs);
    }
    if (produce)
        for (int s = plan.own_lo(sync.rank); s < plan.own_hi(sync.rank); ++s) produce(plan.r0[s], plan.nr[s]);
    if (!detail::tp_dma_rendezvous(sync, 0, p.ep)) return p;
    if (in_local) {
        cudaStreamWaitEvent(cp, ev(sync.peer_sl_used_ev), 0);
        for (int s = plan.own_lo(peer); s < plan.own_hi(peer); ++s) {
            const Fp8SliceLayout lay = sp_slice_layout(plan, s);
            cudaStreamWaitEvent(cp, ev(sync.sl_in_ev[s]), 0);
            cudaMemcpyAsync(peer_recv + lay.off, my_send + lay.off, lay.bytes, cudaMemcpyDefault, cp);
            cudaEventRecord(ev(sync.sl_sent_ev[s]), cp);
        }
    }
    if (!detail::tp_dma_rendezvous(sync, 1, p.ep * (uint64_t) TpSync::kMaxSlices + 1u)) return p;
    p.live = true;
    return p;
}

void tp_sp_peer_partial(const TpSp& p, int s, const TpSync& sync, void* stream, const uint8_t*& codes,
                        const uint8_t*& scales) {
    codes = scales = nullptr;
    if (!p.reduce) return;
    const Fp8SliceLayout lay = sp_slice_layout(p.plan, s);
    if (p.live) cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), ev(sync.peer_sl_sent_ev[s]), 0);
    codes = reinterpret_cast<const uint8_t*>(sync.my_recv_sl) + lay.off;
    scales = codes + lay.scale_off;
}

void tp_sp_push(const TpSp& p, int s, const TpSpCopy* copies, int n, const TpSync& sync, void* stream) {
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStream_t ps = static_cast<cudaStream_t>(sync.sl_push);
    cudaEventRecord(ev(sync.sl_sum_ev[s]), cs);
    if (!p.live) return;
    cudaStreamWaitEvent(ps, ev(sync.peer_sl_used_ev), 0);
    cudaStreamWaitEvent(ps, ev(sync.sl_sum_ev[s]), 0);
    for (int i = 0; i < n; ++i)
        if (copies[i].bytes > 0)
            cudaMemcpyAsync(copies[i].peer_dst, copies[i].src, copies[i].bytes, cudaMemcpyDefault, ps);
    cudaEventRecord(ev(sync.sl_push_ev[s]), ps);
}

bool tp_sp_defer_end(const TpSp& p, const TpSync& sync) noexcept {
    if (!p.live) return false;
    return detail::tp_dma_rendezvous(sync, 2, p.ep);
}

void tp_sp_wait_slice(const TpSp& p, int s, const TpSync& sync, void* stream) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamWaitEvent(cs, ev(sync.peer_sl_push_ev[s]), 0);
    if (p.reduce) cudaStreamWaitEvent(cs, ev(sync.sl_sent_ev[s]), 0);
}

void tp_sp_finish_own(const TpSp& p, const TpSync& sync, void* stream, bool record_used) {
    if (!p.live) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int s = p.plan.own_lo(p.rank); s < p.plan.own_hi(p.rank); ++s)
        cudaStreamWaitEvent(cs, ev(sync.sl_push_ev[s]), 0);
    if (record_used) cudaEventRecord(ev(sync.sl_used_ev), cs);
}

void tp_sp_end(const TpSp& p, const TpSync& sync, void* stream) {
    if (!tp_sp_defer_end(p, sync)) return;
    const int peer = 1 - p.rank;
    for (int s = p.plan.own_lo(peer); s < p.plan.own_hi(peer); ++s) tp_sp_wait_slice(p, s, sync, stream);
    tp_sp_finish_own(p, sync, stream, true);
}

}  // namespace basalt::kernels
