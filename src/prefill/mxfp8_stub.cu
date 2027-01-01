// src/prefill/mxfp8_stub.cu - sm_110 (Thor iGPU main) stand-in for moe_mxfp8.cu + mx8_dense.cu:
// the MXFP8 block-scaled MMA / TMA paths are Blackwell-only. act_bytes and the block plans are
// implemented for real (pure arithmetic / prefix sums); every compute entry point is fatal.
// Q4_K / IQ packs never call these.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <vector>

// Present only so the kernel-stack checker sees a kernel in this library; never launched.
__global__ void mxfp8_stub_dummy_kernel() {}

namespace {
[[noreturn]] void unsupported(const char* what) {
    basalt::log::error("basalt", "MXFP8 prefill (%s) requires an sm_120+ main card; this sm_110 build serves Q4_K / IQ packs only", what);
    std::abort();
}
void d2h(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost); }
void h2d(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice); }
size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }
void plan_into(const int32_t* bounds, int n, int32_t* blk_off, int block_tokens) {
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    std::vector<int32_t> out((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) out[i + 1] = out[i] + (b[i + 1] - b[i] + block_tokens - 1) / block_tokens;
    h2d(blk_off, out.data(), out.size() * sizeof(int32_t));
}
}  // namespace

namespace basalt::prefill::mxfp8 {

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    (void) stream;
    plan_into(bounds, n, blk_off, kBlockTokens);
}
void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    (void) stream;
    plan_into(bounds, n, blk_off, kBlockTokensW4);
}
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, void*) { unsupported("quantize_tokens"); }
void quantize_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, void*) { unsupported("quantize_f16"); }
void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) { unsupported("quantize_rows"); }
void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) {
    unsupported("swiglu_clamped_quantize");
}
void quantize_range(const float*, int64_t, int64_t, void*, int64_t, const int32_t*, const int32_t*, int64_t, void*) {
    unsupported("quantize_range");
}
void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    (void) stream;
    std::vector<unsigned long long> vals((size_t) t.n);
    for (int i = 0; i < t.n; ++i) vals[i] = (unsigned long long) (uintptr_t) t.blob[i];
    h2d(dst, vals.data(), vals.size() * sizeof(unsigned long long));
}
void run(const Product&, void*) { unsupported("run"); }
void dense(const DenseOut*, int, int64_t, const void*, int64_t, bool, void*) { unsupported("dense"); }
bool dense_fits(int64_t, const DenseOut*, int) { return false; }
bool dense_paired_shape_fits(int64_t, int64_t, const void*) { return false; }
bool dense_paired_fits(int64_t, const DenseOut&) { return false; }
void dense_paired(const DenseOut&, int64_t, const void*, int64_t, bool, void*) { unsupported("dense_paired"); }
bool dense_relu2_fits(int64_t, const void*, int64_t, const void*) { return false; }
void dense_relu2_mxfp8(const void*, int64_t, int64_t, const void*, int64_t, float, void*, void*) {
    unsupported("dense_relu2_mxfp8");
}

}  // namespace basalt::prefill::mxfp8
