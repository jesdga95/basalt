// src/prefill/fp4_stub.cu - sm_110 (Thor iGPU main) stand-in for moe_fp4.cu + fp4_dense.cu:
// the NVFP4 block-scaled MMA / TMA prefill paths are Blackwell-only. Planning and byte-size
// functions are implemented for real (pure arithmetic / prefix sums); every compute entry
// point is fatal, because an sm_110 main card cannot serve NVFP4 packs. Q4_K / IQ packs
// never call these.
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <vector>

// Present only so the kernel-stack checker sees a kernel in this library; never launched.
__global__ void fp4_stub_dummy_kernel() {}

namespace {
[[noreturn]] void unsupported(const char* what) {
    basalt::log::error("basalt", "NVFP4 prefill (%s) requires an sm_120+ main card; this sm_110 build serves Q4_K / IQ packs only", what);
    std::abort();
}
void d2h(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost); }
void h2d(void* dst, const void* src, size_t n) { cudaMemcpy(dst, src, n, cudaMemcpyHostToDevice); }
}  // namespace

namespace basalt::prefill::fp4 {

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * (size_t) ((cols + 127) / 128) * 4608;
}
size_t scale_count(int64_t rows, int experts) {
    return (size_t) ((rows + kTileTokens - 1) / kTileTokens + experts) * kTileTokens;
}
size_t token_bytes(int64_t tokens, int64_t cols) { return (size_t) tokens * (size_t) (cols / 2 + cols / 16); }

void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    (void) stream;
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    std::vector<int32_t> out((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) out[i + 1] = out[i] + (b[i + 1] - b[i] + kTileTokens - 1) / kTileTokens;
    h2d(tile_off, out.data(), out.size() * sizeof(int32_t));
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    (void) stream;
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    for (int i = 0; i <= n; ++i) b[i] -= b[0];
    h2d(out, b.data(), b.size() * sizeof(int32_t));
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    (void) stream;
    std::vector<int32_t> b((size_t) n + 1);
    d2h(b.data(), bounds, b.size() * sizeof(int32_t));
    std::vector<int32_t> to((size_t) n + 1, 0), bo((size_t) n + 1, 0);
    for (int i = 0; i < n; ++i) {
        to[i + 1] = to[i] + (b[i + 1] - b[i] + kTileTokens - 1) / kTileTokens;
        bo[i + 1] = bo[i] + (b[i + 1] - b[i] + 2 * kTileTokens - 1) / (2 * kTileTokens);
    }
    h2d(tile_off, to.data(), to.size() * sizeof(int32_t));
    h2d(blk_off, bo.data(), bo.size() * sizeof(int32_t));
    if (blk_gate) h2d(blk_gate, bo.data(), bo.size() * sizeof(int32_t));
}
void quantize(const float*, const int32_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t,
              int64_t, void*, bool) { unsupported("quantize"); }
void quantize_f16(const uint16_t*, const int32_t*, const int32_t*, int, void*, float*, int64_t, int64_t, int64_t,
                  void*) { unsupported("quantize_f16"); }
void quantize_tokens(const float*, int64_t, int64_t, int64_t, void*, float*, void*, bool) { unsupported("quantize_tokens"); }
void quantize_tokens_f16(const uint16_t*, int64_t, int64_t, int64_t, void*, float*, void*) {
    unsupported("quantize_tokens_f16");
}
void run(const Product&, void*) { unsupported("run"); }
void gather_tails(const Product&, size_t, float*, void*) { unsupported("gather_tails"); }
void run_experts(const Group&, int, int, void*) { unsupported("run_experts"); }
int run_length(const Group&, int, int64_t) { return 1; }
int run_group(const Group&, int64_t, void*) { unsupported("run_group"); }
bool tma_fits(int, int) { return false; }
void run_batch(const Batch&, void*) { unsupported("run_batch"); }
void run_batches_tp(const Batch*, int, const TpAmax&, void*) { unsupported("run_batches_tp"); }
void warm() {}

}  // namespace basalt::prefill::fp4

namespace basalt::prefill::fp4_dense {

size_t act_bytes(int64_t rows, int64_t cols) {
    const int64_t padded = (rows + 255) / 256 * 256;
    return (size_t) rows * (size_t) (cols / 2) + (size_t) padded * (size_t) (cols / 16);
}
void quantize(const float*, int64_t, int64_t, int64_t, void*, float*, void*) { unsupported("fp4_dense::quantize"); }
void quantize_static(const float*, int64_t, int64_t, int64_t, const float*, void*, float*, void*) {
    unsupported("fp4_dense::quantize_static");
}
void rms_norm_quantize_static(const float*, const float*, float, int64_t, int64_t, const float*, void*, float*, void*) {
    unsupported("fp4_dense::rms_norm_quantize_static");
}
void quantize_amax(const uint16_t*, const float*, int64_t, int64_t, int64_t, void*, float*, void*) {
    unsupported("fp4_dense::quantize_amax");
}
void rms_norm_quantize(const float*, const float*, float, int64_t, int64_t, void*, float*, float*, void*) {
    unsupported("fp4_dense::rms_norm_quantize");
}
void rms_norm_quantize(const uint16_t*, const float*, float, int64_t, int64_t, void*, float*, uint16_t*, void*) {
    unsupported("fp4_dense::rms_norm_quantize(f16)");
}
void product(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, float*, int64_t, bool,
             void*) { unsupported("fp4_dense::product"); }
void product_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*, int64_t,
                  void*) { unsupported("fp4_dense::product_bf16"); }
void product_add_bf16(const void*, const float*, int64_t, int64_t, const void*, const float*, int64_t, uint16_t*,
                      int64_t, void*) { unsupported("fp4_dense::product_add_bf16"); }
void swiglu(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*, int64_t,
            uint16_t*, int64_t, void*, float*) { unsupported("fp4_dense::swiglu"); }
void swiglu_f32(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*, const float*,
                int64_t, float*, int64_t, void*) { unsupported("fp4_dense::swiglu_f32"); }
void swiglu_quantize_static(const void*, const void*, const float*, const float*, int64_t, int64_t, const void*,
                            const float*, int64_t, const float*, void*, float*, void*) {
    unsupported("fp4_dense::swiglu_quantize_static");
}

}  // namespace basalt::prefill::fp4_dense
