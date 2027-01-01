// src/kernels/cuda/fitq_dense.cu - FITQ 2.0 dense and block-diagonal grouped GEMM host/kernel entry points.
#include "fitq_act.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace basalt::kernels {
namespace {

using fitq_dev::kHad;

constexpr size_t al256(size_t n) { return (n + 255u) & ~size_t(255u); }

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Grid: (n_groups * (n_in / 128), T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_in_kernel(const float* __restrict__ x,
                                                             const uint32_t* __restrict__ sign_in,
                                                             bool do_rot,
                                                             int8_t* __restrict__ out_a,
                                                             float* __restrict__ out_scale,
                                                             int32_t* __restrict__ out_sum,
                                                             int n_in, int n_groups,
                                                             float* __restrict__ zero_y,
                                                             float* __restrict__ zero_y2, int zero_cols) {
    pdl_wait();
    __shared__ float sm[kHad];
    __shared__ float red4[4];
    const int t = (int) blockIdx.y;
    const int blk_global = (int) blockIdx.x;
    const int blocks_per_grp = n_in / kHad;
    const int grp = blk_global / blocks_per_grp;
    const int blk = blk_global % blocks_per_grp;
    const int total_in = n_groups * n_in;
    const int total_blocks = n_groups * blocks_per_grp;
    fitq_dev::fitq_in_block_stage(x + (size_t) t * (size_t) total_in + (size_t) grp * (size_t) n_in,
                                  sign_in, do_rot, blk, (int) threadIdx.x, sm, red4,
                                  out_a + (size_t) t * (size_t) total_in + (size_t) grp * (size_t) n_in,
                                  out_scale + (size_t) t * (size_t) total_blocks + (size_t) grp * (size_t) blocks_per_grp,
                                  out_sum + (size_t) t * (size_t) total_blocks + (size_t) grp * (size_t) blocks_per_grp);
    if (zero_y != nullptr) {
        const size_t row_off = (size_t) t * (size_t) zero_cols;
        float* yr = zero_y + row_off;
        float* yr2 = zero_y2 ? (zero_y2 + row_off) : nullptr;
        for (int i = blk_global * kHad + (int) threadIdx.x; i < zero_cols; i += (int) gridDim.x * kHad) {
            yr[i] = 0.0f;
            if (yr2 != nullptr) yr2[i] = 0.0f;
        }
    }
    pdl_launch_dependents();
}

// In-place output unrotation for rot_out == 128: y[t][r] = sign_out[r] * H_128(y[t])[r].
// Grid: (n_out / 128, T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_out_kernel(float* __restrict__ y,
                                                              const uint32_t* __restrict__ sign_out,
                                                              int n_out, int ld_y) {
    pdl_wait();
    __shared__ float sm[kHad];
    const int t = (int) blockIdx.y;
    const int off = (int) blockIdx.x * kHad;
    const int tx = (int) threadIdx.x;
    float* yr = y + (size_t) t * (size_t) ld_y + off;
    float v = fitq_dev::hadamard128_reg(yr[tx], sm, tx);
    yr[tx] = v * (sign_out ? fitq_dev::sign_mul_dev(sign_out, off + tx) : 1.0f);
    pdl_launch_dependents();
}

// Fused shared-expert mid stage: unrotate gate & up (1 barrier when both rotated), apply SwiGLU, rotate for down,
// and quantize dynamic A8 into `out_a/out_scale/out_sum` (optionally zeroing `zero_out` for split-K down).
// Grid: (n_ff / 128, T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_mid_kernel(const float* __restrict__ sh_g,
                                                              const float* __restrict__ sh_u,
                                                              const uint32_t* __restrict__ sign_out_g,
                                                              bool rot_g,
                                                              const uint32_t* __restrict__ sign_out_u,
                                                              bool rot_u,
                                                              const uint32_t* __restrict__ sign_in_d,
                                                              bool rot_d_in,
                                                              float swiglu_limit,
                                                              int8_t* __restrict__ out_a,
                                                              float* __restrict__ out_scale,
                                                              int32_t* __restrict__ out_sum,
                                                              int n_ff,
                                                              float* __restrict__ zero_out, int zero_cols) {
    pdl_wait();
    __shared__ float sm_g[kHad];
    __shared__ float sm_u[kHad];
    __shared__ float red4[4];
    const int t = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const int off = blk * kHad;
    const int tx = (int) threadIdx.x;
    const int n_blocks = n_ff / kHad;

    float gv = sh_g[(size_t) t * (size_t) n_ff + off + tx];
    float uv = sh_u[(size_t) t * (size_t) n_ff + off + tx];
    if (rot_g && rot_u) {
        sm_g[tx] = fitq_dev::hadamard128_h32(gv, tx);
        sm_u[tx] = fitq_dev::hadamard128_h32(uv, tx);
        __syncthreads();
        gv = fitq_dev::hadamard128_h4_from_sm(sm_g, tx);
        uv = fitq_dev::hadamard128_h4_from_sm(sm_u, tx);
    } else {
        if (rot_g) gv = fitq_dev::hadamard128_reg(gv, sm_g, tx);
        if (rot_u) uv = fitq_dev::hadamard128_reg(uv, sm_u, tx);
    }
    if (rot_g && sign_out_g) gv *= fitq_dev::sign_mul_dev(sign_out_g, off + tx);
    if (rot_u && sign_out_u) uv *= fitq_dev::sign_mul_dev(sign_out_u, off + tx);
    float h = fitq_dev::fitq_swiglu_dev(gv, uv, swiglu_limit, 0.0f, 0.0f);
    if (rot_d_in) {
        if (sign_in_d) h *= fitq_dev::sign_mul_dev(sign_in_d, off + tx);
        if (rot_g || rot_u) __syncthreads();
        h = fitq_dev::hadamard128_reg(h, sm_g, tx);
    }
    fitq_dev::quant_a8_block128_reg(h, tx, out_a + (size_t) t * (size_t) n_ff + off,
                                    out_scale + (size_t) t * (size_t) n_blocks + blk,
                                    out_sum + (size_t) t * (size_t) n_blocks + blk, red4);
    if (zero_out != nullptr) {
        float* yr = zero_out + (size_t) t * (size_t) zero_cols;
        for (int i = off + tx; i < zero_cols; i += (int) gridDim.x * kHad) yr[i] = 0.0f;
    }
    pdl_launch_dependents();
}

// Fused output unrotation of projection `a` followed by input rotation + A8 quantization of projection `b`.
// Grid: (n_mid / 128, T), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_dense_out_in_kernel(const float* __restrict__ mid,
                                                                 const uint32_t* __restrict__ sign_out_a,
                                                                 bool rot_a_out,
                                                                 const uint32_t* __restrict__ sign_in_b,
                                                                 bool rot_b_in,
                                                                 int8_t* __restrict__ out_a,
                                                                 float* __restrict__ out_scale,
                                                                 int32_t* __restrict__ out_sum,
                                                                 int n_mid,
                                                                 float* __restrict__ zero_y, int zero_cols) {
    pdl_wait();
    __shared__ float sm[kHad];
    __shared__ float red4[4];
    const int t = (int) blockIdx.y;
    const int blk = (int) blockIdx.x;
    const int off = blk * kHad;
    const int tx = (int) threadIdx.x;
    const int n_blocks = n_mid / kHad;

    float v = mid[(size_t) t * (size_t) n_mid + off + tx];
    if (rot_a_out) {
        v = fitq_dev::hadamard128_reg(v, sm, tx);
        if (sign_out_a) v *= fitq_dev::sign_mul_dev(sign_out_a, off + tx);
    }
    if (rot_b_in) {
        if (sign_in_b) v *= fitq_dev::sign_mul_dev(sign_in_b, off + tx);
        if (rot_a_out) __syncthreads();
        v = fitq_dev::hadamard128_reg(v, sm, tx);
    }
    fitq_dev::quant_a8_block128_reg(v, tx, out_a + (size_t) t * (size_t) n_mid + off,
                                    out_scale + (size_t) t * (size_t) n_blocks + blk,
                                    out_sum + (size_t) t * (size_t) n_blocks + blk, red4);
    if (zero_y != nullptr) {
        float* yr = zero_y + (size_t) t * (size_t) zero_cols;
        for (int i = off + tx; i < zero_cols; i += (int) gridDim.x * kHad) yr[i] = 0.0f;
    }
    pdl_launch_dependents();
}

struct DenseBlobView {
    const uint8_t* w;
    const float* s_row;
    const uint32_t* sign_in;
    const uint32_t* sign_out;
    float unit;
};

DenseBlobView dense_blob_view(int type, const cpu::FitqMatHeader& hdr, const void* blob, int64_t group_in,
                              int64_t total_out) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    DenseBlobView v{};
    v.w = bp + sizeof(cpu::FitqMatHeader);
    v.s_row = reinterpret_cast<const float*>(bp + cpu::fitq_dense_srow_off(type, group_in, total_out));
    v.sign_in = (hdr.rot_in > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_in_off(type, group_in, total_out))
        : nullptr;
    v.sign_out = (hdr.rot_out > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_out_off(type, group_in, total_out, hdr.rot_in))
        : nullptr;
    v.unit = 1.0f;
    std::memcpy(&v.unit, &hdr.unit_bits, 4);
    return v;
}

void run_dense_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                    int64_t group_in, int64_t group_out, int n_groups, int T, void* scratch, void* stream) {
    if (T <= 0 || n_groups <= 0) return;
    if (!cpu::fitq_dense_supported(type) || group_in <= 0 || group_out <= 0 ||
        group_in % kHad != 0 || group_out % 16 != 0 || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_gemm: invalid config (type=%d, %lldx%lld, g=%d, T=%d)",
                           type, (long long) group_in, (long long) group_out, n_groups, T);
        std::exit(1);
    }
    if (hdr.magic != cpu::kFitqMatMagic) {
        basalt::log::error("basalt", "fitq_dense_gemm: bad magic 0x%08x", hdr.magic);
        std::exit(1);
    }
    const int64_t total_out = (int64_t) n_groups * group_out;
    const int64_t total_in = (int64_t) n_groups * group_in;
    const int blocks_per_grp = (int) (group_in / kHad);
    const int total_blocks = n_groups * blocks_per_grp;
    const DenseBlobView bv = dense_blob_view(type, hdr, blob, group_in, total_out);

    FitqActBuf act = fitq_act_buf_at(scratch, total_in, total_blocks, T);

    cudaStream_t s = (cudaStream_t) stream;
    const int bands = (int) (total_out / 16);
    const int split_k = fitq_dense_decode_split_k(bands, (int) group_in, T);
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) total_blocks, (unsigned) T), dim3(kHad), 0, s,
               x, bv.sign_in, hdr.rot_in > 1, act.a, act.scale, act.sum_a, (int) group_in, n_groups,
               split_k > 1 ? y : nullptr, nullptr, (int) total_out);

    FitqDenseRowsArgs a{bv.w, bv.s_row, bv.unit, act, y, (int) group_in, (int) group_out, n_groups, T, (int) total_in};
    if (!fitq_launch_dense_lo(type, a, stream) && !fitq_launch_dense_hi(type, a, stream)) {
        basalt::log::error("basalt", "fitq_dense_gemm: unsupported type %d", type);
        std::exit(1);
    }
    if (hdr.rot_out > 1) {
        if (total_out % kHad != 0) {
            basalt::log::error("basalt", "fitq_dense_gemm: rot_out=%u requires total_out %% 128 == 0 (%lld)",
                               hdr.rot_out, (long long) total_out);
            std::exit(1);
        }
        launch_pdl(fitq_dense_out_kernel, dim3((unsigned) (total_out / kHad), (unsigned) T), dim3(kHad), 0, s,
                   y, bv.sign_out, (int) total_out, (int) total_out);
    }
    check_cuda("fitq_dense_gemm");
}

}  // namespace

size_t fitq_dense_scratch_bytes(int64_t max_k, int max_rows) {
    if (max_k <= 0 || max_rows <= 0) return 0;
    const size_t r = (size_t) max_rows;
    const size_t nb = (size_t) ((max_k + kHad - 1) / kHad);
    return al256(r * (size_t) max_k) + al256(r * nb * sizeof(float)) + al256(r * nb * sizeof(int32_t));
}

void fitq_dense_quantize_act(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x,
                             int64_t n_in, int64_t n_out, int T, void* scratch, void* stream) {
    if (T <= 0) return;
    if (!cpu::fitq_dense_supported(type) || hdr.magic != cpu::kFitqMatMagic || n_in <= 0 || n_out <= 0 ||
        n_in % kHad != 0 || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_quantize_act: invalid config (type=%d, %lldx%lld, T=%d)",
                           type, (long long) n_in, (long long) n_out, T);
        std::exit(1);
    }
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(blob);
    const uint32_t* sign_in = (hdr.rot_in > 1)
        ? reinterpret_cast<const uint32_t*>(bp + cpu::fitq_dense_sign_in_off(type, n_in, n_out))
        : nullptr;
    const int n_blocks = (int) (n_in / kHad);
    FitqActBuf act = fitq_act_buf_at(scratch, n_in, n_blocks, T);
    cudaStream_t s = (cudaStream_t) stream;
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) n_blocks, (unsigned) T), dim3(kHad), 0, s,
               x, sign_in, hdr.rot_in > 1, act.a, act.scale, act.sum_a, (int) n_in, 1, nullptr, nullptr, 0);
    check_cuda("fitq_dense_quantize_act");
}

void fitq_dense_act_slice(const void* src_scratch, int src_rows, int row0, int n_rows, int64_t n_in,
                          void* dst_scratch, void* stream) {
    if (n_rows <= 0) return;
    const int64_t n_blocks = n_in / kHad;
    FitqActBuf src = fitq_act_buf_at(const_cast<void*>(src_scratch), n_in, n_blocks, src_rows);
    FitqActBuf dst = fitq_act_buf_at(dst_scratch, n_in, n_blocks, n_rows);
    cudaStream_t s = (cudaStream_t) stream;
    cudaMemcpyAsync(dst.a, src.a + (size_t) row0 * (size_t) n_in, (size_t) n_rows * (size_t) n_in,
                    cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(dst.scale, src.scale + (size_t) row0 * (size_t) n_blocks,
                    (size_t) n_rows * (size_t) n_blocks * sizeof(float), cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(dst.sum_a, src.sum_a + (size_t) row0 * (size_t) n_blocks,
                    (size_t) n_rows * (size_t) n_blocks * sizeof(int32_t), cudaMemcpyDeviceToDevice, s);
    check_cuda("fitq_dense_act_slice");
}

void fitq_dense_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                     int64_t n_in, int64_t n_out, int T, void* scratch, void* stream) {
    run_dense_gemm(type, hdr, blob, x, y, n_in, n_out, 1, T, scratch, stream);
}

void fitq_dense_grouped_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                             int64_t group_in, int64_t group_out, int n_groups, int T, void* scratch, void* stream) {
    run_dense_gemm(type, hdr, blob, x, y, group_in, group_out, n_groups, T, scratch, stream);
}

void fitq_dense_pair_swiglu_down(int gu_type, const cpu::FitqMatHeader& g_hdr, const void* g_blob,
                                 const cpu::FitqMatHeader& u_hdr, const void* u_blob,
                                 int dn_type, const cpu::FitqMatHeader& d_hdr, const void* d_blob,
                                 const float* x, float* sh_g, float* sh_u, float* out,
                                 int64_t n_in, int64_t n_ff, int T, float swiglu_limit,
                                 void* act_in_scr, void* act_mid_scr, void* stream) {
    if (T <= 0) return;
    if (!cpu::fitq_dense_supported(gu_type) || !cpu::fitq_dense_supported(dn_type) ||
        g_hdr.magic != cpu::kFitqMatMagic || u_hdr.magic != cpu::kFitqMatMagic || d_hdr.magic != cpu::kFitqMatMagic ||
        g_hdr.rot_in != u_hdr.rot_in || n_in <= 0 || n_ff <= 0 ||
        n_in % kHad != 0 || n_ff % kHad != 0 || n_in % 16 != 0 || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_pair_swiglu_down: invalid config (gu=%d, dn=%d, %lldx%lld, T=%d)",
                           gu_type, dn_type, (long long) n_in, (long long) n_ff, T);
        std::exit(1);
    }
    const DenseBlobView gv = dense_blob_view(gu_type, g_hdr, g_blob, n_in, n_ff);
    const DenseBlobView uv = dense_blob_view(gu_type, u_hdr, u_blob, n_in, n_ff);
    const DenseBlobView dv = dense_blob_view(dn_type, d_hdr, d_blob, n_ff, n_in);

    const int in_blocks = (int) (n_in / kHad);
    const int ff_blocks = (int) (n_ff / kHad);
    FitqActBuf act_in = fitq_act_buf_at(act_in_scr, n_in, in_blocks, T);
    FitqActBuf act_mid = fitq_act_buf_at(act_mid_scr, n_ff, ff_blocks, T);

    cudaStream_t s = (cudaStream_t) stream;
    const int gu_sk = (T <= 8) ? fitq_dense_decode_split_k((int) (n_ff / 16), (int) n_in, T) : 1;
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) in_blocks, (unsigned) T), dim3(kHad), 0, s,
               x, gv.sign_in, g_hdr.rot_in > 1, act_in.a, act_in.scale, act_in.sum_a, (int) n_in, 1,
               gu_sk > 1 ? sh_g : nullptr, gu_sk > 1 ? sh_u : nullptr, (int) n_ff);

    FitqDensePairArgs pa{gv.w, uv.w, gv.s_row, uv.s_row, gv.unit, uv.unit, act_in, sh_g, sh_u,
                         (int) n_in, (int) n_ff, T};
    if (!fitq_launch_dense_pair_lo(gu_type, pa, stream) && !fitq_launch_dense_pair_hi(gu_type, pa, stream)) {
        basalt::log::error("basalt", "fitq_dense_pair_swiglu_down: unsupported gu type %d", gu_type);
        std::exit(1);
    }

    const int dn_sk = fitq_dense_decode_split_k((int) (n_in / 16), (int) n_ff, T);
    launch_pdl(fitq_dense_mid_kernel, dim3((unsigned) ff_blocks, (unsigned) T), dim3(kHad), 0, s,
               sh_g, sh_u, gv.sign_out, g_hdr.rot_out > 1, uv.sign_out, u_hdr.rot_out > 1,
               dv.sign_in, d_hdr.rot_in > 1, swiglu_limit,
               act_mid.a, act_mid.scale, act_mid.sum_a, (int) n_ff,
               dn_sk > 1 ? out : nullptr, (int) n_in);

    FitqDenseRowsArgs da{dv.w, dv.s_row, dv.unit, act_mid, out, (int) n_ff, (int) n_in, 1, T, (int) n_ff};
    if (!fitq_launch_dense_lo(dn_type, da, stream) && !fitq_launch_dense_hi(dn_type, da, stream)) {
        basalt::log::error("basalt", "fitq_dense_pair_swiglu_down: unsupported dn type %d", dn_type);
        std::exit(1);
    }
    if (d_hdr.rot_out > 1) {
        launch_pdl(fitq_dense_out_kernel, dim3((unsigned) (n_in / kHad), (unsigned) T), dim3(kHad), 0, s,
                   out, dv.sign_out, (int) n_in, (int) n_in);
    }
    check_cuda("fitq_dense_pair_swiglu_down");
}

void fitq_dense_grouped_then_dense(int a_type, const cpu::FitqMatHeader& a_hdr, const void* a_blob,
                                   int b_type, const cpu::FitqMatHeader& b_hdr, const void* b_blob,
                                   const float* x, float* mid, float* y,
                                   int64_t group_in, int64_t group_out, int n_groups, int64_t final_out,
                                   int T, void* scratch, void* stream) {
    if (T <= 0 || n_groups <= 0) return;
    const int64_t total_in = (int64_t) n_groups * group_in;
    const int64_t total_mid = (int64_t) n_groups * group_out;
    if (!cpu::fitq_dense_supported(a_type) || !cpu::fitq_dense_supported(b_type) ||
        a_hdr.magic != cpu::kFitqMatMagic || b_hdr.magic != cpu::kFitqMatMagic ||
        group_in <= 0 || group_out <= 0 || final_out <= 0 ||
        group_in % kHad != 0 || group_out % 16 != 0 || total_mid % kHad != 0 ||
        final_out % 16 != 0 || (b_hdr.rot_out > 1 && final_out % kHad != 0) || T > 65535) {
        basalt::log::error("basalt", "fitq_dense_grouped_then_dense: invalid config (a=%d, b=%d, g=%d %lldx%lld->%lld, T=%d)",
                           a_type, b_type, n_groups, (long long) group_in, (long long) group_out,
                           (long long) final_out, T);
        std::exit(1);
    }
    const DenseBlobView av = dense_blob_view(a_type, a_hdr, a_blob, group_in, total_mid);
    const DenseBlobView bv = dense_blob_view(b_type, b_hdr, b_blob, total_mid, final_out);

    const int blocks_per_grp = (int) (group_in / kHad);
    const int total_blocks_a = n_groups * blocks_per_grp;
    const int total_blocks_b = (int) (total_mid / kHad);
    FitqActBuf act_a = fitq_act_buf_at(scratch, total_in, total_blocks_a, T);
    FitqActBuf act_b = fitq_act_buf_at(scratch, total_mid, total_blocks_b, T);

    cudaStream_t s = (cudaStream_t) stream;
    const int a_sk = fitq_dense_decode_split_k((int) (total_mid / 16), (int) group_in, T);
    launch_pdl(fitq_dense_in_kernel, dim3((unsigned) total_blocks_a, (unsigned) T), dim3(kHad), 0, s,
               x, av.sign_in, a_hdr.rot_in > 1, act_a.a, act_a.scale, act_a.sum_a, (int) group_in, n_groups,
               a_sk > 1 ? mid : nullptr, nullptr, (int) total_mid);

    FitqDenseRowsArgs aa{av.w, av.s_row, av.unit, act_a, mid, (int) group_in, (int) group_out, n_groups, T, (int) total_in};
    if (!fitq_launch_dense_lo(a_type, aa, stream) && !fitq_launch_dense_hi(a_type, aa, stream)) {
        basalt::log::error("basalt", "fitq_dense_grouped_then_dense: unsupported a type %d", a_type);
        std::exit(1);
    }

    const int b_sk = fitq_dense_decode_split_k((int) (final_out / 16), (int) total_mid, T);
    launch_pdl(fitq_dense_out_in_kernel, dim3((unsigned) total_blocks_b, (unsigned) T), dim3(kHad), 0, s,
               mid, av.sign_out, a_hdr.rot_out > 1, bv.sign_in, b_hdr.rot_in > 1,
               act_b.a, act_b.scale, act_b.sum_a, (int) total_mid,
               b_sk > 1 ? y : nullptr, (int) final_out);

    FitqDenseRowsArgs ba{bv.w, bv.s_row, bv.unit, act_b, y, (int) total_mid, (int) final_out, 1, T, (int) total_mid};
    if (!fitq_launch_dense_lo(b_type, ba, stream) && !fitq_launch_dense_hi(b_type, ba, stream)) {
        basalt::log::error("basalt", "fitq_dense_grouped_then_dense: unsupported b type %d", b_type);
        std::exit(1);
    }
    if (b_hdr.rot_out > 1) {
        launch_pdl(fitq_dense_out_kernel, dim3((unsigned) (final_out / kHad), (unsigned) T), dim3(kHad), 0, s,
                   y, bv.sign_out, (int) final_out, (int) final_out);
    }
    check_cuda("fitq_dense_grouped_then_dense");
}

}  // namespace basalt::kernels
