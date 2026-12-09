// src/models/qwen4exp/kernels/pilora_l39.cu
#include "basalt/models/qwen4exp/kernels/pilora_l39.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace basalt::kernels {
namespace {

constexpr uint32_t kPiLoraMagic = 0x524C4950u;  // "PILR"
constexpr int64_t kMaxTokens = 65536;
constexpr int64_t kMaxRank = 32;

struct Header {
    uint32_t magic;
    uint32_t layer;
    uint32_t rank;
    uint32_t dim_in;
    uint32_t out_q;
    uint32_t out_v;
    float scale;
    uint32_t reserved;
};

struct PiLoraState {
    std::mutex mu;
    std::string path;
    bool enabled = false;
    bool loaded_gpu = false;
    int64_t layer = -1;
    int64_t rank = 0;
    int64_t dim_in = 0;
    int64_t out_q = 0;
    int64_t out_v = 0;
    float scale = 1.0f;
    float* d_Aq = nullptr;
    float* d_Bq = nullptr;
    float* d_Av = nullptr;
    float* d_Bv = nullptr;
    float* d_hq = nullptr;
    float* d_hv = nullptr;
};

PiLoraState& state() {
    static PiLoraState s;
    return s;
}

template <typename TIn>
__device__ __forceinline__ float load_in(const TIn* p, int64_t idx);

template <>
__device__ __forceinline__ float load_in<float>(const float* p, int64_t idx) {
    return p[idx];
}

template <>
__device__ __forceinline__ float load_in<uint16_t>(const uint16_t* p, int64_t idx) {
    __half h;
    std::memcpy(&h, &p[idx], sizeof(h));
    return __half2float(h);
}

template <typename TIn>
__global__ void pilora_proj_a_kernel(const TIn* __restrict__ x, const float* __restrict__ A,
                                     float* __restrict__ h, int64_t dim_in, int64_t rank, float scale) {
    const int64_t t = (int64_t) blockIdx.x;
    const int64_t k = (int64_t) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const TIn* xt = x + t * dim_in;
    const float* ak = A + k * dim_in;
    float acc = 0.0f;
    for (int64_t j = tid; j < dim_in; j += 256) acc += load_in<TIn>(xt, j) * ak[j];
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float smem[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? smem[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0) h[t * rank + k] = scale * v;
    }
}

__global__ void pilora_add_b_f32_kernel(const float* __restrict__ h, const float* __restrict__ B,
                                        float* __restrict__ y, int64_t out_dim, int64_t rank) {
    const int64_t o = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (o >= out_dim) return;
    const float* ht = h + t * rank;
    const float* bo = B + o * rank;
    float delta = 0.0f;
    for (int64_t k = 0; k < rank; ++k) delta += bo[k] * ht[k];
    y[t * out_dim + o] += delta;
}

__global__ void pilora_add_b_bf16_kernel(const float* __restrict__ h, const float* __restrict__ B,
                                         uint16_t* __restrict__ y, int64_t out_dim, int64_t rank) {
    const int64_t o = (int64_t) blockIdx.x * 256 + (int64_t) threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (o >= out_dim) return;
    const float* ht = h + t * rank;
    const float* bo = B + o * rank;
    float delta = 0.0f;
    for (int64_t k = 0; k < rank; ++k) delta += bo[k] * ht[k];
    __nv_bfloat16 cur;
    std::memcpy(&cur, &y[t * out_dim + o], sizeof(cur));
    const __nv_bfloat16 upd = __float2bfloat16(__bfloat162float(cur) + delta);
    std::memcpy(&y[t * out_dim + o], &upd, sizeof(upd));
}

template <typename TIn, typename TOut>
void launch_pilora(const TIn* x, TOut* y, const float* d_A, const float* d_B, float* d_h,
                   int64_t dim_in, int64_t out_dim, int64_t rank, float scale, int64_t T, cudaStream_t s) {
    if (T <= 0) return;
    // Process in slices of at most kMaxTokens (always 1 slice for decode & normal prefill)
    for (int64_t t0 = 0; t0 < T; t0 += kMaxTokens) {
        const int64_t n = (T - t0) < kMaxTokens ? (T - t0) : kMaxTokens;
        pilora_proj_a_kernel<TIn><<<dim3((unsigned) n, (unsigned) rank, 1), 256, 0, s>>>(
            x + t0 * dim_in, d_A, d_h, dim_in, rank, scale);
        const unsigned blocks_x = (unsigned) ((out_dim + 255) / 256);
        if constexpr (std::is_same_v<TOut, float>) {
            pilora_add_b_f32_kernel<<<dim3(blocks_x, (unsigned) n, 1), 256, 0, s>>>(
                d_h, d_B, y + t0 * out_dim, out_dim, rank);
        } else {
            pilora_add_b_bf16_kernel<<<dim3(blocks_x, (unsigned) n, 1), 256, 0, s>>>(
                d_h, d_B, y + t0 * out_dim, out_dim, rank);
        }
    }
}

}  // namespace

void pilora_l39_set_path(const std::string& path) {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.path = path;
    st.enabled = !path.empty();
}

bool pilora_l39_enabled() {
    return state().enabled;
}

bool pilora_l39_active(int64_t layer) {
    const auto& st = state();
    return st.loaded_gpu && st.layer == layer;
}

bool pilora_l39_ensure_cuda(std::string& err) {
    auto& st = state();
    if (!st.enabled) return true;
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.loaded_gpu) return true;

    FILE* f = std::fopen(st.path.c_str(), "rb");
    if (!f) {
        err = "pilora: cannot open " + st.path;
        return false;
    }
    Header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, f) != 1 || hdr.magic != kPiLoraMagic) {
        std::fclose(f);
        err = "pilora: invalid header in " + st.path;
        return false;
    }
    if (hdr.rank == 0 || hdr.rank > kMaxRank || hdr.dim_in == 0 || hdr.out_q == 0 || hdr.out_v == 0) {
        std::fclose(f);
        err = "pilora: unsupported dimensions in " + st.path;
        return false;
    }
    const size_t nAq = (size_t) hdr.rank * hdr.dim_in;
    const size_t nBq = (size_t) hdr.out_q * hdr.rank;
    const size_t nAv = (size_t) hdr.rank * hdr.dim_in;
    const size_t nBv = (size_t) hdr.out_v * hdr.rank;
    std::vector<float> Aq(nAq), Bq(nBq), Av(nAv), Bv(nBv);
    const bool read_ok = std::fread(Aq.data(), sizeof(float), nAq, f) == nAq &&
                         std::fread(Bq.data(), sizeof(float), nBq, f) == nBq &&
                         std::fread(Av.data(), sizeof(float), nAv, f) == nAv &&
                         std::fread(Bv.data(), sizeof(float), nBv, f) == nBv;
    std::fclose(f);
    if (!read_ok) {
        err = "pilora: truncated weight payload in " + st.path;
        return false;
    }

    auto alloc_upload = [&](const std::vector<float>& host, float** dev) -> bool {
        const size_t bytes = host.size() * sizeof(float);
        if (cudaMalloc((void**) dev, bytes) != cudaSuccess) return false;
        return cudaMemcpy(*dev, host.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess;
    };
    const size_t h_bytes = (size_t) kMaxTokens * hdr.rank * sizeof(float);
    if (!alloc_upload(Aq, &st.d_Aq) || !alloc_upload(Bq, &st.d_Bq) ||
        !alloc_upload(Av, &st.d_Av) || !alloc_upload(Bv, &st.d_Bv) ||
        cudaMalloc((void**) &st.d_hq, h_bytes) != cudaSuccess ||
        cudaMalloc((void**) &st.d_hv, h_bytes) != cudaSuccess) {
        err = "pilora: CUDA allocation/upload failed";
        return false;
    }

    st.layer = (int64_t) hdr.layer;
    st.rank = (int64_t) hdr.rank;
    st.dim_in = (int64_t) hdr.dim_in;
    st.out_q = (int64_t) hdr.out_q;
    st.out_v = (int64_t) hdr.out_v;
    st.scale = hdr.scale;
    st.loaded_gpu = true;
    basalt::log::info("basalt pilora", "loaded runtime FP32 LoRA layer=%lld r=%lld scale=%.3f q=[%lld,%lld] v=[%lld,%lld] from %s",
                      (long long) st.layer, (long long) st.rank, st.scale,
                      (long long) st.out_q, (long long) st.dim_in,
                      (long long) st.out_v, (long long) st.dim_in, st.path.c_str());
    return true;
}

void pilora_l39_apply_q_f32(int64_t layer, const float* x, float* y, int64_t dim_in, int64_t out_dim, int64_t T,
                            cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_q) return;
    launch_pilora<float, float>(x, y, st.d_Aq, st.d_Bq, st.d_hq, dim_in, out_dim, st.rank, st.scale, T, s);
}

void pilora_l39_apply_v_f32(int64_t layer, const float* x, float* y, int64_t dim_in, int64_t out_dim, int64_t T,
                            cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_v) return;
    launch_pilora<float, float>(x, y, st.d_Av, st.d_Bv, st.d_hv, dim_in, out_dim, st.rank, st.scale, T, s);
}

void pilora_l39_apply_q_f16_to_bf16(int64_t layer, const uint16_t* x, uint16_t* y, int64_t dim_in, int64_t out_dim,
                                    int64_t T, cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_q) return;
    launch_pilora<uint16_t, uint16_t>(x, y, st.d_Aq, st.d_Bq, st.d_hq, dim_in, out_dim, st.rank, st.scale, T, s);
}

void pilora_l39_apply_v_f16_to_bf16(int64_t layer, const uint16_t* x, uint16_t* y, int64_t dim_in, int64_t out_dim,
                                    int64_t T, cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_v) return;
    launch_pilora<uint16_t, uint16_t>(x, y, st.d_Av, st.d_Bv, st.d_hv, dim_in, out_dim, st.rank, st.scale, T, s);
}

void pilora_l39_apply_q_f16_to_f32(int64_t layer, const uint16_t* x, float* y, int64_t dim_in, int64_t out_dim,
                                   int64_t T, cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_q) return;
    launch_pilora<uint16_t, float>(x, y, st.d_Aq, st.d_Bq, st.d_hq, dim_in, out_dim, st.rank, st.scale, T, s);
}

void pilora_l39_apply_v_f16_to_f32(int64_t layer, const uint16_t* x, float* y, int64_t dim_in, int64_t out_dim,
                                   int64_t T, cudaStream_t s) {
    const auto& st = state();
    if (!st.loaded_gpu || st.layer != layer || dim_in != st.dim_in || out_dim != st.out_v) return;
    launch_pilora<uint16_t, float>(x, y, st.d_Av, st.d_Bv, st.d_hv, dim_in, out_dim, st.rank, st.scale, T, s);
}

}  // namespace basalt::kernels
