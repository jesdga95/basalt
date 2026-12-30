// src/kernels/cuda/engram_mxfp8.cu - see include/basalt/kernels/engram_kernels.hpp: MXFP8 (ggml type 43) Engram rows
// expanded on the card, bit-exact against the artifact's CPU dequantizer (ue8m0_to_fp32 / e4m3_to_fp32 in
// basalt/artifact/dequant.hpp and dequantize_mxfp8_scaled in models/deepseek41/engram_rows.hpp).
#include "basalt/kernels/engram_kernels.hpp"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kEngramMxfp8Type = 43;
constexpr int kRowValues = 256;
constexpr int kBlockValues = 32;
constexpr int kBlockBytes = 33;   // 1 E8M0 scale + 32 E4M3 codes

// ue8m0_to_fp32 verbatim: 0x00 -> 2^-127, 0xFF -> 0.0f, else 2^(x - 127).
__device__ __forceinline__ float mxfp8_scale(uint8_t x) {
    if (x == 0xFFu) return 0.0f;
    const uint32_t bits = x == 0u ? 0x00400000u : ((uint32_t) x << 23);
    return __uint_as_float(bits);
}

// e4m3_to_fp32's table formula verbatim (0x7F and 0xFF are zero; the sign bit makes 0x80 -0.0f).
__device__ __forceinline__ float mxfp8_code(uint8_t b) {
    const int e = (b >> 3) & 0xF, m = b & 0x7;
    if (e == 15 && m == 7) return 0.0f;
    float v;
    if (e == 0) {
        v = __fmul_rn((float) m, 1.0f / 512.0f);
    } else {
        const float base = __fadd_rn(1.0f, __fmul_rn((float) m, 0.125f));
        const int exp = e - 7;
        v = exp >= 0 ? __fmul_rn(base, (float) (1 << exp)) : __fdiv_rn(base, (float) (1 << (-exp)));
    }
    return (b & 0x80) ? -v : v;
}

// One thread per 33-byte block; a row of 256 values is 8 blocks.
__global__ void engram_mxfp8_kernel(const uint8_t* __restrict__ rows, int64_t n_blocks, float* __restrict__ dst) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blocks) return;
    const uint8_t* blk = rows + i * kBlockBytes;
    const float sc = mxfp8_scale(blk[0]);
    float* out = dst + i * kBlockValues;
    for (int j = 0; j < kBlockValues; ++j) out[j] = __fmul_rn(mxfp8_code(blk[1 + j]), sc);
}

}  // namespace

bool engram_mxfp8_supported(int ggml_type) noexcept { return ggml_type == kEngramMxfp8Type; }

void engram_mxfp8_dequant_f32(const void* rows, int64_t n_rows, float* dst, void* stream) {
    if (n_rows < 0 || (n_rows > 0 && (rows == nullptr || dst == nullptr))) {
        basalt::log::error("basalt", "engram_mxfp8_dequant_f32: bad arguments");
        std::exit(1);
    }
    if (n_rows == 0) return;
    cuda_launch::load_module<engram_mxfp8_kernel>();
    const int64_t n_blocks = n_rows * (kRowValues / kBlockValues);
    const unsigned blocks = (unsigned) ((n_blocks + 255) / 256);
    engram_mxfp8_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((const uint8_t*) rows, n_blocks, dst);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "engram_mxfp8_dequant_f32: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
