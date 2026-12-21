// src/models/mistral5/kernels/sdsa_store_rows.cuh - batched row-table kv_store and idx_prepare kernels.
// Included inside namespace basalt::models::mistral5 in sdsa.cu after kv_store_stage/idx_prepare_stage and helpers.
#pragma once

namespace {
// The two above over a batch window's rows, each row's cache base from a table (row r: row_kv[r], row_ik[r]).
__global__ void kv_store_rows_kernel(const float* __restrict__ k, const float* __restrict__ v, int64_t ld,
                                     const int32_t* __restrict__ pos, const uint8_t* const* __restrict__ row_kv, int64_t cs,
                                     int fmt) {
    bk::pdl_wait();
    kv_store_stage(k, v, ld, pos, const_cast<uint8_t*>(row_kv[blockIdx.x]), cs, fmt);
}

__global__ void idx_prepare_rows_kernel(const float* __restrict__ q, const float* __restrict__ kw, int64_t ld_kw,
                                        const float* __restrict__ kn, const float* __restrict__ kb, float eps,
                                        const int32_t* __restrict__ pos, int heads, float head_scale,
                                        const uint8_t* const* __restrict__ row_ik, int64_t cs, float* __restrict__ qf,
                                        float* __restrict__ qw) {
    bk::pdl_wait();
    idx_prepare_stage(q, kw, ld_kw, kn, kb, eps, pos, heads, head_scale, const_cast<uint8_t*>(row_ik[blockIdx.x]), cs, qf, qw);
}
}  // namespace

void kv_store_rows(const float* k, const float* v, int64_t ld, const int32_t* pos, int rows, const uint8_t* const* row_kv,
                   const SdsaCache& c, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(kv_store_rows_kernel, dim3(rows), dim3(128), 0, (cudaStream_t) stream, k, v, ld, pos, row_kv, kv_stride(c),
                   (int) c.fmt);
    check("kv_store_rows");
}

void idx_prepare_rows(const float* q, const float* kw, int64_t ld_kw, const float* k_norm, const float* k_bias, float eps,
                      const int32_t* pos, int rows, int heads, float head_scale, const uint8_t* const* row_ik,
                      const SdsaCache& c, float* qf, float* qw, void* stream) {
    if (rows <= 0) return;
    if (heads > kIdxMaxHeads) throw std::runtime_error("mistral5 idx_prepare: too many indexer heads");
    bk::launch_pdl(idx_prepare_rows_kernel, dim3(rows), dim3(32 * (heads + 1)), 0, (cudaStream_t) stream, q, kw, ld_kw, k_norm,
                   k_bias, eps, pos, heads, head_scale, row_ik, idx_stride(c), qf, qw);
    check("idx_prepare_rows");
}
