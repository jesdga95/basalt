// src/kernels/cuda/fitq_experts.cu - FITQ 2.0 routed-expert grouped launches (single-rate and multi-rate v8).
#include "fitq_act.cuh"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <cstdlib>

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

void launch_expert_rows(int type, const FitqExpertRowsArgs& a, void* stream) {
    if (fitq_launch_rows_lo(type, a, stream) || fitq_launch_rows_hi(type, a, stream)) return;
    basalt::log::error("basalt", "fitq_expert_rows: unsupported type %d", type);
    std::exit(1);
}

// Grid: (n_embd / 128, cap_entries), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_in_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                       const int32_t* __restrict__ grp_start,
                                                       const int32_t* __restrict__ n_groups,
                                                       const int32_t* __restrict__ ent_tok,
                                                       const float* __restrict__ x,
                                                       int8_t* __restrict__ out_a,
                                                       float* __restrict__ out_scale,
                                                       int32_t* __restrict__ out_sum,
                                                       size_t vec_off,
                                                       const uint32_t* __restrict__ grp_vec_off,
                                                       int n_embd, int n_ff) {
    pdl_wait();
    __shared__ float sm[kHad];
    __shared__ float red4[4];
    const int e = (int) blockIdx.y;
    const int g = fitq_dev::group_of_entry(grp_start, *n_groups, e);
    if (g < 0) return;
    const int blk = (int) blockIdx.x;
    const int n_blocks = n_embd / kHad;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    const fitq_dev::FitqExpertTailDev tl = fitq_dev::fitq_expert_tail_dev(blob + vo, n_embd, n_ff);
    const int tok = ent_tok[e];
    fitq_dev::fitq_in_block_stage(x + (size_t) tok * (size_t) n_embd, tl.gu_sign_in, true, blk, (int) threadIdx.x,
                                  sm, red4, out_a + (size_t) e * (size_t) n_embd,
                                  out_scale + (size_t) e * (size_t) n_blocks,
                                  out_sum + (size_t) e * (size_t) n_blocks);
    pdl_launch_dependents();
}

// Unrotate gate & up, apply SwiGLU (optional clamp/softcap), rotate with dn_sign_in, quantize A8.
// Grid: (n_ff / 128, cap_entries), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_mid_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const float* __restrict__ gu,
                                                        int8_t* __restrict__ out_a,
                                                        float* __restrict__ out_scale,
                                                        int32_t* __restrict__ out_sum,
                                                        size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off,
                                                        int n_embd, int n_ff, int64_t cap_entries,
                                                        float swiglu_limit, float gate_softcap, float up_softcap) {
    pdl_wait();
    __shared__ float sm_g[kHad];
    __shared__ float sm_u[kHad];
    __shared__ float red4[4];
    const int e = (int) blockIdx.y;
    const int g = fitq_dev::group_of_entry(grp_start, *n_groups, e);
    if (g < 0) return;
    const int blk = (int) blockIdx.x;
    const int off = blk * kHad;
    const int tx = (int) threadIdx.x;
    const int n_blocks = n_ff / kHad;

    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    const fitq_dev::FitqExpertTailDev tl = fitq_dev::fitq_expert_tail_dev(blob + vo, n_embd, n_ff);

    sm_g[tx] = fitq_dev::hadamard128_h32(gu[(size_t) e * (size_t) n_ff + off + tx], tx);
    sm_u[tx] = fitq_dev::hadamard128_h32(gu[((size_t) cap_entries + (size_t) e) * (size_t) n_ff + off + tx], tx);
    __syncthreads();
    const float gv = fitq_dev::hadamard128_h4_from_sm(sm_g, tx) * fitq_dev::sign_mul_dev(tl.gu_sign_out, off + tx);
    const float uv = fitq_dev::hadamard128_h4_from_sm(sm_u, tx) * fitq_dev::sign_mul_dev(tl.gu_sign_out, n_ff + off + tx);
    const float h0 = fitq_dev::fitq_swiglu_dev(gv, uv, swiglu_limit, gate_softcap, up_softcap) *
                     fitq_dev::sign_mul_dev(tl.dn_sign_in, off + tx);
    __syncthreads();
    const float h = fitq_dev::hadamard128_reg(h0, sm_g, tx);
    fitq_dev::quant_a8_block128_reg(h, tx, out_a + (size_t) e * (size_t) n_ff + off,
                                    out_scale + (size_t) e * (size_t) n_blocks + blk,
                                    out_sum + (size_t) e * (size_t) n_blocks + blk, red4);
    pdl_launch_dependents();
}

// Unrotate down inner product and write out[ent_dst[e]].
// Grid: (n_embd / 128, cap_entries), 128 threads.
__global__ void __launch_bounds__(kHad) fitq_out_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_dst,
                                                        const float* __restrict__ dn,
                                                        float* __restrict__ out,
                                                        size_t vec_off,
                                                        const uint32_t* __restrict__ grp_vec_off,
                                                        int n_embd, int n_ff) {
    pdl_wait();
    __shared__ float sm[kHad];
    const int e = (int) blockIdx.y;
    const int g = fitq_dev::group_of_entry(grp_start, *n_groups, e);
    if (g < 0) return;
    const int off = (int) blockIdx.x * kHad;
    const int tx = (int) threadIdx.x;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const size_t vo = grp_vec_off ? (size_t) grp_vec_off[g] : vec_off;
    const fitq_dev::FitqExpertTailDev tl = fitq_dev::fitq_expert_tail_dev(blob + vo, n_embd, n_ff);

    const float v = fitq_dev::hadamard128_reg(dn[(size_t) e * (size_t) n_embd + off + tx], sm, tx);
    out[(size_t) ent_dst[e] * (size_t) n_embd + off + tx] = v * fitq_dev::sign_mul_dev(tl.dn_sign_out, off + tx);
    pdl_launch_dependents();
}

FitqActBuf alloc_act(uint8_t*& p, size_t rows, int n) {
    FitqActBuf r{};
    const size_t nb = (size_t) (n / kHad);
    r.a = (int8_t*) p;
    p += al256(rows * (size_t) n);
    r.scale = (float*) p;
    p += al256(rows * nb * sizeof(float));
    r.sum_a = (int32_t*) p;
    p += al256(rows * nb * sizeof(int32_t));
    return r;
}

}  // namespace

bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    return cpu::fitq_supported(gu_type) && cpu::fitq_supported(d_type) &&
           n_embd > 0 && n_ff > 0 &&
           n_embd % kHad == 0 && n_ff % kHad == 0 &&
           n_embd / kHad <= 65535 && n_ff / kHad <= 65535;
}

NativeExpertLayout fitq_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.up_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = cpu::fitq_row_bytes(gu_type, n_embd);
    L.up_row = L.gu_row;
    L.d_row = cpu::fitq_row_bytes(d_type, n_ff);
    L.up_off = cpu::fitq_matrix_bytes(gu_type, n_embd, n_ff);
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + cpu::fitq_matrix_bytes(d_type, n_ff, n_embd) + cpu::fitq_expert_tail_bytes(n_embd, n_ff);
    return L;
}

size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff) {
    const size_t c = (size_t) cap_entries;
    auto act_sz = [&](int64_t n) {
        const size_t nb = (size_t) (n / kHad);
        return al256(c * (size_t) n) + al256(c * nb * sizeof(float)) + al256(c * nb * sizeof(int32_t));
    };
    return act_sz(n_embd) + al256(2 * c * (size_t) n_ff * sizeof(float)) +
           act_sz(n_ff) + al256(c * (size_t) n_embd * sizeof(float));
}

void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!fitq_expert_supported(L.gu_type, L.d_type, L.n_embd, L.n_ff) || cap_entries > 65535 || cap_groups > 65535) {
        basalt::log::error("basalt", "fitq_expert_grouped: invalid config (%d/%d, %lldx%lld, g=%lld, e=%lld)",
                           L.gu_type, L.d_type, (long long) L.n_embd, (long long) L.n_ff,
                           (long long) cap_groups, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) L.n_embd, nf = (int) L.n_ff;
    const size_t c = (size_t) cap_entries;
    uint8_t* p = (uint8_t*) scratch;
    const FitqActBuf xa = alloc_act(p, c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * sizeof(float));
    const FitqActBuf ha = alloc_act(p, c, nf);
    float* dn = (float*) p;
    const size_t vec_off = L.bytes - cpu::fitq_expert_tail_bytes(ne, nf);
    const int gy = (int) ((grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups);

    launch_pdl(fitq_in_kernel, dim3((unsigned) (ne / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, ent_tok, x, xa.a, xa.scale, xa.sum_a, vec_off, nullptr, ne, nf);

    FitqExpertRowsArgs gu_a{grp_ptr, grp_start, n_groups, nullptr, nullptr, nullptr,
                            xa, gu, 0, L.up_off, vec_off, 2, ne, nf, ne, nf, cap_entries, gy};
    launch_expert_rows(L.gu_type, gu_a, stream);

    launch_pdl(fitq_mid_kernel, dim3((unsigned) (nf / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, gu, ha.a, ha.scale, ha.sum_a, vec_off, nullptr, ne, nf, cap_entries,
               swiglu_limit, gate_softcap, up_softcap);

    FitqExpertRowsArgs dn_a{grp_ptr, grp_start, n_groups, nullptr, nullptr, nullptr,
                            ha, dn, L.down_off, 0, vec_off, 1, ne, nf, nf, ne, cap_entries, gy};
    launch_expert_rows(L.d_type, dn_a, stream);

    launch_pdl(fitq_out_kernel, dim3((unsigned) (ne / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, ent_dst, dn, out, vec_off, nullptr, ne, nf);
    check_cuda("fitq_expert_grouped");
}

void fitq_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const FitqRateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const FitqRateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit, float gate_softcap, float up_softcap) {
    if (cap_entries <= 0 || n_gu_buckets <= 0 || n_d_buckets <= 0) return;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % kHad != 0 || n_ff % kHad != 0 || cap_entries > 65535) {
        basalt::log::error("basalt", "fitq_expert_grouped_v8: bad geometry %lld x %lld, entries %lld",
                           (long long) n_embd, (long long) n_ff, (long long) cap_entries);
        std::exit(1);
    }
    cudaStream_t s = (cudaStream_t) stream;
    const int ne = (int) n_embd, nf = (int) n_ff;
    const size_t c = (size_t) cap_entries;
    uint8_t* p = (uint8_t*) scratch;
    const FitqActBuf xa = alloc_act(p, c, ne);
    float* gu = (float*) p;
    p += al256(2 * c * (size_t) nf * sizeof(float));
    const FitqActBuf ha = alloc_act(p, c, nf);
    float* dn = (float*) p;

    launch_pdl(fitq_in_kernel, dim3((unsigned) (ne / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, ent_tok, x, xa.a, xa.scale, xa.sum_a, 0, grp_vec_off, ne, nf);

    for (int bi = 0; bi < n_gu_buckets; ++bi) {
        const FitqRateBucket& b = gu_buckets[bi];
        if (b.count <= 0) continue;
        FitqExpertRowsArgs gu_a{grp_ptr, grp_start, n_groups, gu_grp_idx + b.off, grp_vec_off, nullptr,
                                xa, gu, 0, b.up_off, 0, 2, ne, nf, ne, nf, cap_entries, b.count};
        launch_expert_rows(b.type, gu_a, stream);
    }

    launch_pdl(fitq_mid_kernel, dim3((unsigned) (nf / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, gu, ha.a, ha.scale, ha.sum_a, 0, grp_vec_off, ne, nf, cap_entries,
               swiglu_limit, gate_softcap, up_softcap);

    for (int bi = 0; bi < n_d_buckets; ++bi) {
        const FitqRateBucket& b = d_buckets[bi];
        if (b.count <= 0) continue;
        FitqExpertRowsArgs dn_a{grp_ptr, grp_start, n_groups, d_grp_idx + b.off, grp_vec_off, grp_down_off,
                                ha, dn, 0, 0, 0, 1, ne, nf, nf, ne, cap_entries, b.count};
        launch_expert_rows(b.type, dn_a, stream);
    }

    launch_pdl(fitq_out_kernel, dim3((unsigned) (ne / kHad), (unsigned) cap_entries), dim3(kHad), 0, s,
               grp_ptr, grp_start, n_groups, ent_dst, dn, out, 0, grp_vec_off, ne, nf);
    check_cuda("fitq_expert_grouped_v8");
}

}  // namespace basalt::kernels
