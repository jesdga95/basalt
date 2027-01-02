// src/kernels/cuda/moe_tile_peer.cu - the peer tier's share of moe_tile.cu: rows_xh and the
// layout predicates. Plain CUDA (f16/bf16 activation rows, no tensor-core or FP4-convert
// instructions), so it builds for peer architectures too; the tensor-core layout kernels stay
// in moe_tile.cu (sm_120a only, gated to CC >= 12 by peer_experts_run's tile_layer).
#include "basalt/kernels/moe_ffn.hpp"

#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"  // NativeExpertLayout
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <cuda_runtime.h>

namespace basalt::kernels::moe {
namespace {

constexpr int kNvfp4 = 40, kMxfp8 = 46;  // expert_tile.cuh (quant type ids)

constexpr int kHidden = 2048, kFf = 512;      // the widths the kernels are built for (Qwen3.6-35B-A3B)
constexpr int kInkWidth = 2304, kInkFf = 1152;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// rows_kernel / rows_bf16_kernel whose blocks past `rblocks` copy `n_words` words from src to dst instead
template<bool BF>
__global__ void rows_xh_copy_kernel(const float* __restrict__ x, int words, unsigned rblocks, const uint32_t* __restrict__ src,
                                    uint32_t* __restrict__ dst, int n_words, uint32_t* __restrict__ xh) {
    if (blockIdx.x >= rblocks) {
        const int w = (int) (blockIdx.x - rblocks) * blockDim.x + threadIdx.x;
        if (w < n_words) dst[w] = src[w];
        return;
    }
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    const int g = i >> 3, j = i & 7;
    uint32_t v;
    if constexpr (BF) {
        const __nv_bfloat162 h = __floats2bfloat162_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __half2 h = __floats2half2_rn(x[(size_t) g * 16 + j], x[(size_t) g * 16 + j + 8]);
        v = *reinterpret_cast<const uint32_t*>(&h);
    }
    xh[i] = v;
}

bool layout_dims_ok(const NativeExpertLayout& L) {
    return (L.n_embd == kHidden && L.n_ff == kFf) || (L.n_embd == kInkWidth && L.n_ff == kInkFf);
}

}  // namespace

bool tile_layout_ok(const NativeExpertLayout& L) {
    if ((L.gu_type != kNvfp4 && L.gu_type != kMxfp8) || L.up_type != L.gu_type || L.d_type != L.gu_type) return false;
    if (!layout_dims_ok(L) || L.gelu) return false;
    const bool mx = L.gu_type == kMxfp8;
    const size_t gu = mx ? (size_t) L.n_embd / 128 * 132 : (size_t) L.n_embd / 64 * 36;
    const size_t d = mx ? (size_t) L.n_ff / 128 * 132 : (size_t) L.n_ff / 64 * 36;
    return L.gu_row == gu && L.up_row == gu && L.d_row == d && L.up_off == (size_t) L.n_ff * gu && L.down_off == 2 * L.up_off;
}

size_t tile_row_bytes(int64_t n_embd) { return (size_t) n_embd * 2; }

void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream) {
    const int words = rows * (int) L.n_embd / 2;
    const unsigned rblocks = (unsigned) ((words + 255) / 256), cblocks = (unsigned) ((n_words + 255) / 256);
    if (rblocks + cblocks == 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (L.gu_type == kMxfp8)
        rows_xh_copy_kernel<true><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                    n_words, reinterpret_cast<uint32_t*>(xh));
    else
        rows_xh_copy_kernel<false><<<rblocks + cblocks, 256, 0, s>>>(x, words, rblocks, (const uint32_t*) src, (uint32_t*) dst,
                                                                     n_words, reinterpret_cast<uint32_t*>(xh));
    check("moe rows_xh");
}

}  // namespace basalt::kernels::moe
