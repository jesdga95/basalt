// include/basalt/kernels/fitq_kernels.hpp - FITQ 2.0 routed experts, dense projections, and FP16 dequant on Blackwell.
//
// Format spec & blob layouts: include/basalt/kernels/cpu/fitq_cpu.hpp.
// All decode and dense products use native INT8 tensor cores (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// with normative block-128 dynamic A8 activations (FP32 ties-to-even, 1e-8 floor) and factored-centre epilogue.
// Output for any token is bitwise invariant to batch width and token position.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// Whether FITQ 2.0 expert kernels support `(gu_type, d_type)` at `(n_embd, n_ff)`.
bool fitq_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept;
/// Layout of a FITQ 2.0 routed expert blob (types 240..254).
NativeExpertLayout fitq_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff);
/// Bytes of scratch required by `fitq_expert_grouped` / `fitq_expert_grouped_v8` for `cap_entries`.
size_t fitq_expert_scratch_bytes(int64_t cap_entries, int64_t n_embd, int64_t n_ff);

/// One rate bucket of a multi-rate v8 FITQ 2.0 grouped call.
struct FitqRateBucket {
    int type = 0;       ///< FITQ matrix type id (240..254)
    int off = 0;        ///< start offset in device `grp_idx`
    int count = 0;      ///< number of groups in this bucket
    size_t up_off = 0;  ///< gate->up byte stride (gate/up buckets only; 0 for down)
};

/// Single-rate grouped FITQ 2.0 routed experts (same contract as `exl3_expert_grouped`).
void fitq_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                         const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                         int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                         int64_t grid_groups, float swiglu_limit = 0.f,
                         float gate_softcap = 0.f, float up_softcap = 0.f);

/// Multi-rate v8 grouped FITQ 2.0 routed experts (same contract as `exl3_expert_grouped_v8`).
void fitq_expert_grouped_v8(int64_t n_embd, int64_t n_ff, const unsigned long long* grp_ptr,
                            const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                            const int32_t* ent_tok, const uint32_t* grp_vec_off, const uint32_t* grp_down_off,
                            const int32_t* gu_grp_idx, const FitqRateBucket* gu_buckets, int n_gu_buckets,
                            const int32_t* d_grp_idx, const FitqRateBucket* d_buckets, int n_d_buckets,
                            int64_t cap_entries, const float* x, void* scratch, float* out, void* stream,
                            float swiglu_limit = 0.f,
                            float gate_softcap = 0.f, float up_softcap = 0.f);

/// Dequantizes a FITQ 2.0 expert's gate+up in original basis as FP16, INTERLEAVED (row 2r = gate r, row 2r+1 = up r).
void fitq_dequant_gu_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
/// Dequantizes a FITQ 2.0 expert's down matrix in original basis as FP16: n_embd rows of n_ff.
void fitq_dequant_down_f16(const NativeExpertLayout& L, const void* blob, uint16_t* dst, void* stream);
void fitq_dequant_gu_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                               void* stream);
void fitq_dequant_down_f16_multi(const NativeExpertLayout& L, const void* const* blobs, uint16_t* const* dst, int n,
                                 void* stream);

// ---- Dense FITQ 2.0 projections (types 240..255 with 32-byte FitqMatHeader) ----------------------------------------

/// Bytes of scratch for `fitq_dense_gemm` / `fitq_dense_grouped_gemm` up to `max_k` (total input width) and `max_rows`.
size_t fitq_dense_scratch_bytes(int64_t max_k, int max_rows);

/// Internal dense/expert launchers split across fitq_rows_lo.cu (codes 0..7) and fitq_rows_hi.cu (codes 8..14 + plain8).
struct FitqActBuf {
    int8_t* a;         // [rows][stride_k]
    float* scale;      // [rows][stride_k / 128]
    int32_t* sum_a;    // [rows][stride_k / 128]
};

inline FitqActBuf fitq_act_buf_at(void* scratch, int64_t total_in, int64_t total_blocks, int T) {
    auto al256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    uint8_t* p = reinterpret_cast<uint8_t*>(scratch);
    const size_t rows = (size_t) T;
    FitqActBuf act{};
    act.a = reinterpret_cast<int8_t*>(p);
    p += al256(rows * (size_t) total_in);
    act.scale = reinterpret_cast<float*>(p);
    p += al256(rows * (size_t) total_blocks * sizeof(float));
    act.sum_a = reinterpret_cast<int32_t*>(p);
    return act;
}

/// Quantizes `T` activation rows into `scratch` (sized `fitq_dense_scratch_bytes(n_in, T)`) using `blob`'s `sign_in`.
void fitq_dense_quantize_act(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x,
                             int64_t n_in, int64_t n_out, int T, void* scratch, void* stream);

/// Copies rows `[row0, row0 + n_rows)` of a quantized `FitqActBuf` from `src_scratch` into `dst_scratch`.
void fitq_dense_act_slice(const void* src_scratch, int src_rows, int row0, int n_rows, int64_t n_in,
                          void* dst_scratch, void* stream);

/// y[t * n_out + r] = (W * x[t])_r for `T >= 1` rows (x, y contiguous FP32). Handles rot_in/rot_out in {1, 128}.
/// `hdr` is the host copy of the 32-byte FitqMatHeader at the start of `blob` (device pointer).
void fitq_dense_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                     int64_t n_in, int64_t n_out, int T, void* scratch, void* stream);

/// Block-diagonal grouped dense FITQ 2.0 projection (e.g. n_groups=8, group_in=4096, group_out=1024).
/// `x` is [T][n_groups * group_in], `y` is [T][n_groups * group_out]. `hdr` is host-side.
void fitq_dense_grouped_gemm(int type, const cpu::FitqMatHeader& hdr, const void* blob, const float* x, float* y,
                             int64_t group_in, int64_t group_out, int n_groups, int T, void* scratch, void* stream);

struct FitqExpertRowsArgs {
    const unsigned long long* grp_ptr;
    const int32_t* grp_start;
    const int32_t* n_groups;
    const int32_t* grp_idx;     // may be null (identity)
    const uint32_t* grp_vec_off;
    const uint32_t* grp_mat_off;
    FitqActBuf act;
    float* out;
    size_t mat_off;
    size_t up_off;
    size_t vec_off;
    int n_mats;        // 2 for gate+up, 1 for down
    int n_embd;
    int n_ff;
    int n_in;
    int n_out;         // per matrix
    int64_t cap_entries;
    int n_groups_launch;
};

struct FitqDenseRowsArgs {
    const uint8_t* w;
    const float* s_row;
    float unit;
    FitqActBuf act;
    float* y;          // [T][n_groups * n_out]
    int n_in;
    int n_out;         // per group
    int n_groups;
    int T;
    int act_stride_k;  // n_groups * n_in
};

struct FitqDensePairArgs {
    const uint8_t* w0;
    const uint8_t* w1;
    const float* s_row0;
    const float* s_row1;
    float unit0;
    float unit1;
    FitqActBuf act;
    float* y0;         // [T][n_out]
    float* y1;         // [T][n_out]
    int n_in;
    int n_out;
    int T;
};

/// Paired shared-expert gate+up -> unrotate+SwiGLU+rotate+A8 -> down (single input quantization when `g_hdr` and
/// `u_hdr` share identical `rot_in`/`sign_in`, checked by the caller at load time).
void fitq_dense_pair_swiglu_down(int gu_type, const cpu::FitqMatHeader& g_hdr, const void* g_blob,
                                 const cpu::FitqMatHeader& u_hdr, const void* u_blob,
                                 int dn_type, const cpu::FitqMatHeader& d_hdr, const void* d_blob,
                                 const float* x, float* sh_g, float* sh_u, float* out,
                                 int64_t n_in, int64_t n_ff, int T, float swiglu_limit,
                                 void* act_in_scr, void* act_mid_scr, void* stream);

/// Block-diagonal grouped dense projection `a` followed immediately by dense projection `b`, fusing `a`'s output
/// unrotation with `b`'s input rotation + A8 quantization into a single kernel.
void fitq_dense_grouped_then_dense(int a_type, const cpu::FitqMatHeader& a_hdr, const void* a_blob,
                                   int b_type, const cpu::FitqMatHeader& b_hdr, const void* b_blob,
                                   const float* x, float* mid, float* y,
                                   int64_t group_in, int64_t group_out, int n_groups, int64_t final_out,
                                   int T, void* scratch, void* stream);

/// Deterministic split-K factor (2) for small-band decode dense GEMMs to fill all SMs while preserving IEEE-754
/// commutativity (a + b == b + a) for bitwise decode invariance.
inline int fitq_dense_decode_split_k(int bands, int n_in, int T) {
    return (T <= 8 && bands > 0 && bands <= 160 && (n_in / 128) >= 8) ? 2 : 1;
}

bool fitq_launch_rows_lo(int type, const FitqExpertRowsArgs& a, void* stream);
bool fitq_launch_rows_hi(int type, const FitqExpertRowsArgs& a, void* stream);
bool fitq_launch_dense_lo(int type, const FitqDenseRowsArgs& a, void* stream);
bool fitq_launch_dense_hi(int type, const FitqDenseRowsArgs& a, void* stream);
bool fitq_launch_dense_pair_lo(int type, const FitqDensePairArgs& a, void* stream);
bool fitq_launch_dense_pair_hi(int type, const FitqDensePairArgs& a, void* stream);

}  // namespace basalt::kernels
