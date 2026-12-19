#include "basalt/kernels/taiji_lora.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr int64_t kLoraMaxLayers = 256;
constexpr uint32_t kLoraMaxProjs = 2;
constexpr int64_t kLoraChunkT = 4096;

struct LoraEntry {
    bool active = false;
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    uint32_t rank = 0;
    float scale = 0.0f;
    float* d_A = nullptr;    // [rank, in_dim] FP32
    float* d_B = nullptr;    // [out_dim, rank] FP32
    float* d_tmp = nullptr;  // [kLoraChunkT, rank] FP32 (private per entry -> stream-safe)
};

bool g_enabled = false;
bool g_layer_has[kLoraMaxLayers] = {};
LoraEntry g_entries[kLoraMaxLayers][kLoraMaxProjs] = {};

void clear_all() {
    for (int64_t l = 0; l < kLoraMaxLayers; ++l) {
        g_layer_has[l] = false;
        for (uint32_t p = 0; p < kLoraMaxProjs; ++p) {
            LoraEntry& e = g_entries[l][p];
            if (e.d_A) cudaFree(e.d_A);
            if (e.d_B) cudaFree(e.d_B);
            if (e.d_tmp) cudaFree(e.d_tmp);
            e = LoraEntry{};
        }
    }
    g_enabled = false;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void k_lora_a_f32(const float* __restrict__ x,
                             const float* __restrict__ A,
                             float* __restrict__ tmp,
                             uint32_t in_dim, uint32_t rank, float scale) {
    const uint32_t t = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const float* xr = x + (size_t) t * in_dim;
    const float* ar = A + (size_t) r * in_dim;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < in_dim; i += blockDim.x) {
        sum += xr[i] * ar[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) tmp[(size_t) t * rank + r] = v * scale;
    }
}

__global__ void k_lora_a_f16(const __half* __restrict__ x,
                             const float* __restrict__ A,
                             float* __restrict__ tmp,
                             uint32_t in_dim, uint32_t rank, float scale) {
    const uint32_t t = blockIdx.x;
    const uint32_t r = blockIdx.y;
    const __half* xr = x + (size_t) t * in_dim;
    const float* ar = A + (size_t) r * in_dim;
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < in_dim; i += blockDim.x) {
        sum += __half2float(xr[i]) * ar[i];
    }
    sum = warp_reduce_sum(sum);
    __shared__ float smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) tmp[(size_t) t * rank + r] = v * scale;
    }
}

__global__ void k_lora_b_add_f32(const float* __restrict__ tmp,
                                 const float* __restrict__ B,
                                 float* __restrict__ y,
                                 uint32_t out_dim, uint32_t rank) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (o >= out_dim) return;
    const float* ht = tmp + (size_t) t * rank;
    const float* bo = B + (size_t) o * rank;
    float acc = 0.0f;
    for (uint32_t r = 0; r < rank; ++r) {
        acc += bo[r] * ht[r];
    }
    y[(size_t) t * out_dim + o] += acc;
}

__global__ void k_lora_b_add_bf16(const float* __restrict__ tmp,
                                  const float* __restrict__ B,
                                  __nv_bfloat16* __restrict__ y,
                                  uint32_t out_dim, uint32_t rank) {
    const uint32_t o = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (o >= out_dim) return;
    const float* ht = tmp + (size_t) t * rank;
    const float* bo = B + (size_t) o * rank;
    float acc = 0.0f;
    for (uint32_t r = 0; r < rank; ++r) {
        acc += bo[r] * ht[r];
    }
    const size_t idx = (size_t) t * out_dim + o;
    y[idx] = __float2bfloat16(__bfloat162float(y[idx]) + acc);
}

const LoraEntry* lookup(int64_t layer, uint32_t proj, int64_t in_dim, int64_t out_dim) noexcept {
    if (!g_enabled || layer < 0 || layer >= kLoraMaxLayers || proj >= kLoraMaxProjs) return nullptr;
    const LoraEntry& e = g_entries[layer][proj];
    if (!e.active) return nullptr;
    if ((int64_t) e.in_dim != in_dim || (int64_t) e.out_dim != out_dim) return nullptr;
    return &e;
}

}  // namespace

bool taiji_lora_init_from_env(std::string& err) {
    clear_all();
    const char* path = std::getenv("BASALT_TAIJI_LORA");
    if (path == nullptr || path[0] == '\0') return true;

    float scale_mult = 1.0f;
    if (const char* s = std::getenv("BASALT_TAIJI_LORA_SCALE"); s != nullptr && s[0] != '\0') {
        scale_mult = std::strtof(s, nullptr);
    }

    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) {
        err = std::string("taiji lora: cannot open ") + path;
        return false;
    }

    char magic[8] = {};
    uint32_t ver = 0, n_entries = 0;
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, "TJLORA01", 8) != 0 ||
        std::fread(&ver, 4, 1, fp) != 1 || std::fread(&n_entries, 4, 1, fp) != 1 ||
        ver != 1 || n_entries == 0 || n_entries > 512) {
        std::fclose(fp);
        err = std::string("taiji lora: bad header in ") + path;
        return false;
    }

    std::vector<float> buf;
    size_t loaded = 0;
    size_t total_bytes = 0;
    for (uint32_t i = 0; i < n_entries; ++i) {
        int32_t layer = -1;
        uint32_t proj = 0, in_dim = 0, out_dim = 0, rank = 0;
        float scale = 0.0f;
        if (std::fread(&layer, 4, 1, fp) != 1 ||
            std::fread(&proj, 4, 1, fp) != 1 ||
            std::fread(&in_dim, 4, 1, fp) != 1 ||
            std::fread(&out_dim, 4, 1, fp) != 1 ||
            std::fread(&rank, 4, 1, fp) != 1 ||
            std::fread(&scale, 4, 1, fp) != 1) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: truncated entry header";
            return false;
        }
        if (layer < 0 || layer >= kLoraMaxLayers || proj >= kLoraMaxProjs ||
            rank == 0 || rank > 64 || in_dim == 0 || out_dim == 0) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: invalid entry dimensions";
            return false;
        }
        const size_t nA = (size_t) rank * in_dim;
        const size_t nB = (size_t) out_dim * rank;
        LoraEntry& e = g_entries[layer][proj];
        if (e.active) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: duplicate layer/proj entry";
            return false;
        }

        buf.resize(nA);
        if (std::fread(buf.data(), sizeof(float), nA, fp) != nA) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: truncated A matrix";
            return false;
        }
        if (cudaMalloc(&e.d_A, nA * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(e.d_A, buf.data(), nA * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: cudaMalloc/Memcpy A failed";
            return false;
        }

        buf.resize(nB);
        if (std::fread(buf.data(), sizeof(float), nB, fp) != nB) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: truncated B matrix";
            return false;
        }
        if (cudaMalloc(&e.d_B, nB * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(e.d_B, buf.data(), nB * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: cudaMalloc/Memcpy B failed";
            return false;
        }

        const size_t tmp_bytes = (size_t) kLoraChunkT * rank * sizeof(float);
        if (cudaMalloc(&e.d_tmp, tmp_bytes) != cudaSuccess) {
            std::fclose(fp);
            clear_all();
            err = "taiji lora: cudaMalloc tmp failed";
            return false;
        }

        e.in_dim = in_dim;
        e.out_dim = out_dim;
        e.rank = rank;
        e.scale = scale * scale_mult;
        e.active = true;
        g_layer_has[layer] = true;
        ++loaded;
        total_bytes += (nA + nB) * sizeof(float) + tmp_bytes;
    }
    std::fclose(fp);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        clear_all();
        err = "taiji lora: cudaDeviceSynchronize failed";
        return false;
    }
    g_enabled = (loaded > 0);
    basalt::log::info("basalt taiji",
                      "runtime FP32 LoRA loaded: %zu entries (%.2f KiB VRAM, scale_mult=%.3f) from %s",
                      loaded, (double) total_bytes / 1024.0, (double) scale_mult, path);
    return true;
}

bool taiji_lora_enabled() noexcept { return g_enabled; }

bool taiji_lora_has_layer(int64_t layer) noexcept {
    return g_enabled && layer >= 0 && layer < kLoraMaxLayers && g_layer_has[layer];
}

bool taiji_lora_has(int64_t layer, uint32_t proj) noexcept {
    return g_enabled && layer >= 0 && layer < kLoraMaxLayers && proj < kLoraMaxProjs &&
           g_entries[layer][proj].active;
}

void taiji_lora_apply_f32(int64_t layer, uint32_t proj,
                          const float* x, float* y,
                          int64_t T, int64_t in_dim, int64_t out_dim,
                          void* stream) {
    const LoraEntry* e = lookup(layer, proj, in_dim, out_dim);
    if (!e || T <= 0 || e->scale == 0.0f) return;
    cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t off = 0; off < T; off += kLoraChunkT) {
        const uint32_t ct = (uint32_t) std::min(kLoraChunkT, T - off);
        k_lora_a_f32<<<dim3(ct, e->rank), 256, 0, cs>>>(
            x + (size_t) off * in_dim, e->d_A, e->d_tmp, e->in_dim, e->rank, e->scale);
        k_lora_b_add_f32<<<dim3((e->out_dim + 255u) / 256u, ct), 256, 0, cs>>>(
            e->d_tmp, e->d_B, y + (size_t) off * out_dim, e->out_dim, e->rank);
    }
}

void taiji_lora_apply_f16_to_f32(int64_t layer, uint32_t proj,
                                 const uint16_t* x_f16, float* y_f32,
                                 int64_t T, int64_t in_dim, int64_t out_dim,
                                 void* stream) {
    const LoraEntry* e = lookup(layer, proj, in_dim, out_dim);
    if (!e || T <= 0 || e->scale == 0.0f) return;
    cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t off = 0; off < T; off += kLoraChunkT) {
        const uint32_t ct = (uint32_t) std::min(kLoraChunkT, T - off);
        k_lora_a_f16<<<dim3(ct, e->rank), 256, 0, cs>>>(
            reinterpret_cast<const __half*>(x_f16) + (size_t) off * in_dim,
            e->d_A, e->d_tmp, e->in_dim, e->rank, e->scale);
        k_lora_b_add_f32<<<dim3((e->out_dim + 255u) / 256u, ct), 256, 0, cs>>>(
            e->d_tmp, e->d_B, y_f32 + (size_t) off * out_dim, e->out_dim, e->rank);
    }
}

void taiji_lora_apply_f16_to_bf16(int64_t layer, uint32_t proj,
                                  const uint16_t* x_f16, uint16_t* y_bf16,
                                  int64_t T, int64_t in_dim, int64_t out_dim,
                                  void* stream) {
    const LoraEntry* e = lookup(layer, proj, in_dim, out_dim);
    if (!e || T <= 0 || e->scale == 0.0f) return;
    cudaStream_t cs = (cudaStream_t) stream;
    for (int64_t off = 0; off < T; off += kLoraChunkT) {
        const uint32_t ct = (uint32_t) std::min(kLoraChunkT, T - off);
        k_lora_a_f16<<<dim3(ct, e->rank), 256, 0, cs>>>(
            reinterpret_cast<const __half*>(x_f16) + (size_t) off * in_dim,
            e->d_A, e->d_tmp, e->in_dim, e->rank, e->scale);
        k_lora_b_add_bf16<<<dim3((e->out_dim + 255u) / 256u, ct), 256, 0, cs>>>(
            e->d_tmp, e->d_B,
            reinterpret_cast<__nv_bfloat16*>(y_bf16) + (size_t) off * out_dim,
            e->out_dim, e->rank);
    }
}

}  // namespace basalt::kernels
