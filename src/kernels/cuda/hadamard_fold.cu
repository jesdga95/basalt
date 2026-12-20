// src/kernels/cuda/hadamard_fold.cu - the prism Hadamard fold's kernels and their launches (hadamard_fold.hpp): the
// elementwise signs and the normalized 1024-block Walsh-Hadamard, and the GDN ssm_out v-perm gather.
#include "basalt/kernels/hadamard_fold.hpp"

#include <cuda_runtime.h>

namespace basalt::kernels {

// One CUDA block per (row, block-sized chunk of a row). sm[block] holds the chunk; a butterfly fast Walsh-Hadamard
// transform, then the 1/sqrt(block) normalization. `inverse` applies the signs after the rotation (the embedding case)
// instead of before it (the folded-linear case). The sign vector is indexed by the element's position in the row.
__global__ void hadamard_fold_kernel(const float* __restrict__ x, const int8_t* __restrict__ sign, int cols, int block,
                                     int inverse, float* __restrict__ out) {
    const int nb = cols / block;
    const int t = blockIdx.x / nb;
    const int b = blockIdx.x - t * nb;
    const float* xr = x + (size_t) t * cols + (size_t) b * block;
    const int8_t* sr = sign + (size_t) b * block;
    float* o = out + (size_t) t * cols + (size_t) b * block;
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    if (inverse) {
        for (int j = tid; j < block; j += blockDim.x) sm[j] = xr[j];
    } else {
        for (int j = tid; j < block; j += blockDim.x) sm[j] = xr[j] * (float) sr[j];
    }
    __syncthreads();
    for (int s = 1; s < block; s <<= 1) {
        for (int i = tid; i < block; i += blockDim.x) {
            if ((i & s) == 0) {
                const float a = sm[i], c = sm[i + s];
                sm[i] = a + c;
                sm[i + s] = a - c;
            }
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float) block);
    if (inverse) {
        for (int j = tid; j < block; j += blockDim.x) o[j] = sm[j] * scale * (float) sr[j];
    } else {
        for (int j = tid; j < block; j += blockDim.x) o[j] = sm[j] * scale;
    }
}

void hadamard_fold(const float* x, const int8_t* sign, int cols, int block, int T, bool inverse, float* out,
                   void* stream) {
    const int nb = cols / block;
    hadamard_fold_kernel<<<T * nb, 256, (size_t) block * sizeof(float), (cudaStream_t) stream>>>(
        x, sign, cols, block, inverse ? 1 : 0, out);
}

// The GDN ssm_out v-perm: tiled [hd, nk, rep] to grouped [hd, rep, nk]; element (h, k, r) sits at h + hd*k + hd*nk*r
// in tiled order and at h + hd*r + hd*rep*k in grouped order. One thread per element.
__global__ void vperm_gather_kernel(const float* __restrict__ in, float* __restrict__ out, int cols, int T, int hd,
                                    int nk, int rep) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = j / cols;
    if (t >= T) return;
    const int c = j - t * cols;
    const int h = c % hd;
    const int r = (c / hd) % rep;
    const int k = c / (hd * rep);
    const int i = h + hd * k + hd * nk * r;
    out[(size_t) t * cols + c] = in[(size_t) t * cols + i];
}

void vperm_gather(const float* in, float* out, int cols, int T, int hd, int nk, int rep, void* stream) {
    const int n = T * cols;
    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;
    vperm_gather_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(in, out, cols, T, hd, nk, rep);
}

// The fold with the v-perm fused: one CUDA block per (row, chunk).  The load gathers the tiled [hd, nk, rep] value
// heads into the grouped [hd, rep, nk] order the fold expects -- the grouped position c takes the tiled element
// (h, k, r) at h + hd*k + hd*nk*r -- and applies the signs; then the butterfly and the 1/sqrt(block) normalization.
// Equivalent to vperm_gather followed by hadamard_fold (forward).
__global__ void hadamard_fold_perm_kernel(const float* __restrict__ x, const int8_t* __restrict__ sign, int cols, int block,
                                          int hd, int nk, int rep, float* __restrict__ out) {
    const int nb = cols / block;
    const int t = blockIdx.x / nb;
    const int b = blockIdx.x - t * nb;
    const float* xrow = x + (size_t) t * cols;
    const int8_t* sr = sign + (size_t) b * block;
    float* o = out + (size_t) t * cols + (size_t) b * block;
    extern __shared__ float sm[];
    const int tid = threadIdx.x;
    for (int j = tid; j < block; j += blockDim.x) {
        const int c = b * block + j;                       // the grouped position in the row
        const int h = c % hd;
        const int r = (c / hd) % rep;
        const int k = c / (hd * rep);
        sm[j] = xrow[h + hd * k + hd * nk * r] * (float) sr[j];
    }
    __syncthreads();
    for (int s = 1; s < block; s <<= 1) {
        for (int i = tid; i < block; i += blockDim.x) {
            if ((i & s) == 0) {
                const float a = sm[i], c = sm[i + s];
                sm[i] = a + c;
                sm[i + s] = a - c;
            }
        }
        __syncthreads();
    }
    const float scale = rsqrtf((float) block);
    for (int j = tid; j < block; j += blockDim.x) o[j] = sm[j] * scale;
}

void hadamard_fold_perm(const float* x, const int8_t* sign, int cols, int block, int T, int hd, int nk, int rep,
                        float* out, void* stream) {
    const int nb = cols / block;
    hadamard_fold_perm_kernel<<<T * nb, 256, (size_t) block * sizeof(float), (cudaStream_t) stream>>>(
        x, sign, cols, block, hd, nk, rep, out);
}

}  // namespace basalt::kernels