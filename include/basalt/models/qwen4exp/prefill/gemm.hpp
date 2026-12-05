// include/basalt/models/qwen4exp/prefill/gemm.hpp - the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.  On the main
// card each product runs one cublasLt algorithm chosen per weight shape (not per row count) with split-K 1, so a token's
// bits do not depend on how many rows share its launch (#132).  A card other than the main one (a prompt stage, a
// split's later stage) runs the same algorithm under --diag-main-card-bits: a thin product's split of K follows the
// card's SMs, and the stage must then read a prompt with the main card's bits.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::prefill {

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// Creates the current device's cuBLAS handle ahead of the first `init_external` there, which then takes it. A
    /// server calls this before sizing the expert cache so the handle's device memory is already out of the free
    /// figure the cache is sized from.
    static bool prepare_handle(std::string& err);

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f);

    /// `bf16`, or, when W is an 8-bit copy standing for a BF16 matrix that is not
    /// in VRAM (hc_fused.hpp), the same product with W's row slices dequantized to BF16 in the scratch.
    void bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0);

    /// W [N, K] as BF16 rows for a kernel of the caller's own, the values `bf16_w` multiplies by: W itself, or its 8-bit
    /// copy dequantized into the scratch (valid until the next product that uses the scratch).  nullptr: the
    /// scratch cannot hold the N rows at once.
    const uint16_t* bf16_rows(const uint16_t* W, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f);

    /// Y[T, N] (row stride ldy) = X[T, K] (row stride ldx) . W[N, K]^T (row stride ldw), all FP32, FP32 accumulation.
    void f32(const float* X, int64_t ldx, const float* W, int64_t ldw, float* Y, int64_t ldy, int64_t T, int64_t N, int64_t K,
             float beta = 0.0f);

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }

private:
    /// Y = op(W)^T . X in cuBLAS's column-major view, W and X of `type` (CUDA_R_16BF, CUDA_R_16F or CUDA_R_32F), their
    /// rows ldw and ldx elements apart.
    void product(int type, const void* X, int64_t ldx, const void* W, int64_t ldw, float* Y, int64_t T, int64_t N, int64_t K,
                 int64_t ldy, float beta, const char* what);

    void* handle_ = nullptr;
    void* lt_ = nullptr;          ///< off the main card: the cublasLt handle the main card's algorithms run through
    size_t ws_bytes_ = 0;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    bool external_ = false;
    int device_ = -1;
};



}  // namespace basalt::prefill
