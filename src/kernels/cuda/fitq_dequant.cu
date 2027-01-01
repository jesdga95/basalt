// src/kernels/cuda/fitq_dequant.cu - FITQ 2.0 original-basis FP16 dequantizer for large-row prompt prefill.
#include "fitq_common.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kDqBatch = 8;
constexpr int kTileStride = 129;   // padded to avoid 32-way shared-memory bank conflicts
constexpr size_t kDeqSmemBytes = (size_t) 128 * (size_t) kTileStride * sizeof(float);

struct FitqDqMat {
    const uint32_t* w;
    const float* s_row;
    const uint32_t* sign_in;
    const uint32_t* sign_out;
    const float* unit_ptr;   // device pointer (read in kernel; never dereferenced on host)
    uint16_t* dst;
    int n_in;
    int n_out;
    int row_mul;
    int row_add;
};

struct FitqDqArgs {
    FitqDqMat m[2 * kDqBatch];
};

__device__ __forceinline__ void had128_stride_dev(float* v, int stride) {
#pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = i; j < i + len; ++j) {
                const float a = v[j * stride];
                const float b = v[(j + len) * stride];
                v[j * stride] = a + b;
                v[(j + len) * stride] = a - b;
            }
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831844f;
    for (int i = 0; i < 128; ++i) v[i * stride] *= inv_sqrt128;
}

// One CTA decodes and unrotates one 128x128 block: W = diag(s_out) H_128 diag(s_row * unit) Q H_128 diag(s_in).
// Grid: (n_in / 128, n_out / 128, n_mats), 128 threads.
__global__ void __launch_bounds__(128) fitq_dequant_f16_kernel(int type, FitqDqArgs args) {
    extern __shared__ float smem[];
    const FitqDqMat& M = args.m[blockIdx.z];
    const int c0 = (int) blockIdx.x * 128;
    const int r0 = (int) blockIdx.y * 128;
    const int tx = (int) threadIdx.x;
    const fitq_dev::FitqDevDesc& cd = fitq_dev::kDevCodes[type - cpu::kFitqTypeBase];
    const int kt_n = M.n_in / 16;

    // 1. Decode all 8x8 = 64 tiles of size 16x16 into padded shared memory [128][129].
    if (tx < 64) {
        const int tr = tx >> 3;
        const int tc = tx & 7;
        const int band = (r0 >> 4) + tr;
        const int kt = (c0 >> 4) + tc;
        uint32_t words[48];
        const uint32_t* src = M.w + ((size_t) band * (size_t) kt_n + (size_t) kt) * (size_t) cd.W;
        for (int i = 0; i < cd.W; ++i) words[i] = src[i];
        uint8_t q[256];
        fitq_dev::decode_ring_u8_rt(type, words, q);
        const float unit = *M.unit_ptr;
        for (int rr = 0; rr < 16; ++rr) {
            const int r = tr * 16 + rr;
            const float sr = M.s_row[r0 + r] * unit;
            float* dst_row = smem + r * kTileStride + tc * 16;
            for (int cc = 0; cc < 16; ++cc) dst_row[cc] = ((float) q[rr * 16 + cc] - cd.centre) * sr;
        }
    }
    __syncthreads();

    // 2. Column Hadamard-128 per row + sign_in (each thread exclusively owns row tx).
    float* my_row = smem + tx * kTileStride;
    had128_stride_dev(my_row, 1);
    if (M.sign_in) {
        for (int k = 0; k < 128; ++k) my_row[k] *= fitq_dev::sign_mul_dev(M.sign_in, c0 + k);
    }
    __syncthreads();

    // 3. Row Hadamard-128 per column + sign_out + single round to FP16 (each thread exclusively owns column tx).
    had128_stride_dev(smem + tx, kTileStride);
    __half* dst = reinterpret_cast<__half*>(M.dst);
    for (int r = 0; r < 128; ++r) {
        float v = smem[r * kTileStride + tx];
        if (M.sign_out) v *= fitq_dev::sign_mul_dev(M.sign_out, r0 + r);
        const int r_dst = (r0 + r) * M.row_mul + M.row_add;
        dst[(size_t) r_dst * (size_t) M.n_in + (size_t) (c0 + tx)] = __float2half_rn(v);
    }
}

void ensure_smem_attr() {
    static uint32_t dev_mask = 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    if (dev < 32 && (dev_mask & (1u << dev))) return;
    const cudaError_t e = cudaFuncSetAttribute(fitq_dequant_f16_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kDeqSmemBytes);
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fitq_dequant_f16: cudaFuncSetAttribute failed: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    if (dev < 32) dev_mask |= (1u << dev);
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void fitq_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    fitq_dequant_gu_f16_multi(L, &blob, &dst, 1, stream);
}

void fitq_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream) {
    if (n <= 0) return;
    ensure_smem_attr();
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t vec_off = L.bytes - cpu::fitq_expert_tail_bytes(ne, nf);
    const size_t gu_sr_off = 0;
    const size_t dn_sr_off = gu_sr_off + cpu::fitq_align16((size_t) (2 * nf) * 4u);
    const size_t gu_si_off = dn_sr_off + cpu::fitq_align16((size_t) ne * 4u);
    const size_t gu_so_off = gu_si_off + cpu::fitq_sign_bytes(ne);
    const size_t dn_si_off = gu_so_off + cpu::fitq_sign_bytes(2 * nf);
    const size_t dn_so_off = dn_si_off + cpu::fitq_sign_bytes(nf);
    const size_t units_off = dn_so_off + cpu::fitq_sign_bytes(ne);
    cudaStream_t s = (cudaStream_t) stream;
    for (int base = 0; base < n; base += kDqBatch) {
        const int cur = std::min(kDqBatch, n - base);
        FitqDqArgs a{};
        for (int i = 0; i < cur; ++i) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blobs[base + i]);
            const uint8_t* tail = b + vec_off;
            const float* gu_sr = reinterpret_cast<const float*>(tail + gu_sr_off);
            const uint32_t* gu_si = reinterpret_cast<const uint32_t*>(tail + gu_si_off);
            const uint32_t* gu_so = reinterpret_cast<const uint32_t*>(tail + gu_so_off);
            const float* unit_gu = reinterpret_cast<const float*>(tail + units_off);
            for (int mat = 0; mat < 2; ++mat) {   // row 2r = gate r, row 2r + 1 = up r
                FitqDqMat& M = a.m[2 * i + mat];
                M.w = reinterpret_cast<const uint32_t*>(b + (mat ? L.up_off : 0));
                M.s_row = mat ? (gu_sr + nf) : gu_sr;
                M.sign_in = gu_si;
                M.sign_out = mat ? (gu_so + (nf / 32)) : gu_so;
                M.unit_ptr = unit_gu;
                M.dst = dst[base + i];
                M.n_in = ne; M.n_out = nf; M.row_mul = 2; M.row_add = mat;
            }
        }
        const dim3 grid((unsigned) (ne / 128), (unsigned) (nf / 128), (unsigned) (2 * cur));
        fitq_dequant_f16_kernel<<<grid, 128, kDeqSmemBytes, s>>>(L.gu_type, a);
    }
    check_cuda("fitq_dequant_gu_f16_multi");
}

void fitq_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream) {
    fitq_dequant_down_f16_multi(L, &blob, &dst, 1, stream);
}

void fitq_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream) {
    if (n <= 0) return;
    ensure_smem_attr();
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t vec_off = L.bytes - cpu::fitq_expert_tail_bytes(ne, nf);
    const size_t dn_sr_off = cpu::fitq_align16((size_t) (2 * nf) * 4u);
    const size_t gu_si_off = dn_sr_off + cpu::fitq_align16((size_t) ne * 4u);
    const size_t gu_so_off = gu_si_off + cpu::fitq_sign_bytes(ne);
    const size_t dn_si_off = gu_so_off + cpu::fitq_sign_bytes(2 * nf);
    const size_t dn_so_off = dn_si_off + cpu::fitq_sign_bytes(nf);
    const size_t units_off = dn_so_off + cpu::fitq_sign_bytes(ne);
    cudaStream_t s = (cudaStream_t) stream;
    for (int base = 0; base < n; base += kDqBatch) {
        const int cur = std::min(kDqBatch, n - base);
        FitqDqArgs a{};
        for (int i = 0; i < cur; ++i) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(blobs[base + i]);
            const uint8_t* tail = b + vec_off;
            FitqDqMat& M = a.m[i];
            M.w = reinterpret_cast<const uint32_t*>(b + L.down_off);
            M.s_row = reinterpret_cast<const float*>(tail + dn_sr_off);
            M.sign_in = reinterpret_cast<const uint32_t*>(tail + dn_si_off);
            M.sign_out = reinterpret_cast<const uint32_t*>(tail + dn_so_off);
            M.unit_ptr = reinterpret_cast<const float*>(tail + units_off) + 1;
            M.dst = dst[base + i];
            M.n_in = nf; M.n_out = ne; M.row_mul = 1; M.row_add = 0;
        }
        const dim3 grid((unsigned) (nf / 128), (unsigned) (ne / 128), (unsigned) cur);
        fitq_dequant_f16_kernel<<<grid, 128, kDeqSmemBytes, s>>>(L.d_type, a);
    }
    check_cuda("fitq_dequant_down_f16_multi");
}

}  // namespace basalt::kernels
