// src/kernels/cuda/gdn_commit.cu - the plain GDN commit: see include/basalt/kernels/gdn_window.hpp.
#include "basalt/kernels/gdn_commit.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

using namespace gdn_dev;

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e)); std::exit(1); }
}

__global__ void gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    gdn_conv_commit_n(hist, qkv, C, *n_keep, blockIdx.x * blockDim.x + threadIdx.x);
}

template <int MAXT>
__global__ void __launch_bounds__(32 * RG) gdn_commit_layers_pipe_kernel(GdnCommitLayers a, int conv_blocks) {
    const int n = min(*a.n_keep, MAXT);
    if (n <= 0) return;
    commit_layers_body<MAXT>(a, n, conv_blocks);
}

// The convolution history needs only the last three rows. Each other CTA owns one
// state item through the whole prefix. Reuse the exact short-window reduction order.
template <int Tile>
__global__ void __launch_bounds__(32 * RG) gdn_commit_linear_kernel(GdnCommitLayers a, int n, int per_layer) {
    const int i = (int) blockIdx.x, l = i / per_layer;
    const int c = i % per_layer - 4 * a.h_v;
    if (c >= 0) {
        gdn_conv_commit_n(a.state + (size_t) l * a.state_stride + (size_t) S * a.h_v * S,
                          a.qkv + (size_t) l * a.h_stride, a.C, n, c * 32 * RG + threadIdx.y * 32 + threadIdx.x);
        return;
    }
    CommitPre item;
    __shared__ CommitSmem<Tile> smem;
    for (int row = 0; row < n; row += Tile) {
        const int count = min(n - row, Tile);
        GdnCommitLayers tile = a;
        tile.h += (size_t) row * a.C;
        tile.gate += (size_t) row * a.h_v;
        tile.beta += (size_t) row * a.h_v;
        commit_pre_load(tile, per_layer, count, i, item, smem, 0, row == 0);
        __syncthreads();
        commit_pre_run(tile, per_layer, count, i, item, smem, 0, row + count == n);
        __syncthreads();   // all warps have consumed the tile before reusing its inputs
    }
}

}  // namespace

void gdn_commit_linear(const GdnCommitLayers& a, int rows, void* stream) {
    if (rows <= 0 || a.n_layers <= 0) return;
    if (rows > 64 || a.conv_only || a.in_place != nullptr) {
        basalt::log::error("basalt", "gdn_commit_linear: unsupported window");
        std::exit(1);
    }
    const int per_layer = a.h_v * (S / 32) + (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (per_layer * a.n_layers)), block(32, RG);
    gdn_commit_linear_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, rows, per_layer);
    check("gdn_commit_linear");
}

void gdn_commit_layers(const GdnCommitLayers& a, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const dim3 grid((unsigned) (blocks > 0 ? blocks : 1)), block(32, RG);
    // three sizes only: the rows a solo verifier can keep, the segmented kernels' rows, and a wide window's
    if (max_n <= 8) gdn_commit_layers_pipe_kernel<8><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else if (max_n <= kSegMaxT) gdn_commit_layers_pipe_kernel<kSegMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    else gdn_commit_layers_pipe_kernel<kRecBlockRows><<<grid, block, 0, (cudaStream_t) stream>>>(a, conv_blocks);
    check("gdn_commit_layers");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

}  // namespace basalt::kernels
