// src/models/qwen4exp/kernels/cvec.cu - see include/basalt/models/qwen4exp/kernels/cvec.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int MAXK = 16;   // n_embd up to 4096, held in registers between the dot and the update

Cvec g_cvec;                 // the description; its device pointers are the uploading device's
bool g_on_host = false;
// the tables on every device that holds them (a layer split applies the vector on several)
constexpr int kDevices = 64;
struct DevTables { float* dir = nullptr; float* s = nullptr; int* on = nullptr; };
DevTables g_dev[kDevices];
std::vector<float> g_dir_host, g_s_host;
int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kDevices) d = 0;
    return d;
}
bool upload_here(std::string& err) {
    DevTables& t = g_dev[cur_device()];
    if (t.dir != nullptr) return true;
    const int flag = g_on_host ? 1 : 0;
    if (cudaMalloc(&t.dir, g_dir_host.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&t.s, g_s_host.size() * sizeof(float)) != cudaSuccess || cudaMalloc(&t.on, sizeof(int)) != cudaSuccess ||
        basalt::core::device_copy(t.dir, g_dir_host.data(), g_dir_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.s, g_s_host.data(), g_s_host.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        basalt::core::device_copy(t.on, &flag, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess) {
        if (t.dir != nullptr) cudaFree(t.dir);
        if (t.s != nullptr) cudaFree(t.s);
        if (t.on != nullptr) cudaFree(t.on);
        err = "control vector: device allocation failed";
        t = DevTables{};
        return false;
    }
    return true;
}

// the fused hyper-connection read's gate (fused_gr.cu), so a write done here is bitwise the one it would have folded
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// The rows are FP32, or BF16 inside a prompt chunk: a BF16 row is read as FP32 and the result rounds to nearest even,
// as the chunk's own narrowing does, so steering the BF16 rows is bitwise widen, steer, narrow.
__device__ __forceinline__ float ld(const float* p) { return *p; }
__device__ __forceinline__ float ld(const uint16_t* p) { return __uint_as_float((uint32_t) *p << 16); }
__device__ __forceinline__ void st(float* p, float x) { *p = x; }
__device__ __forceinline__ void st(uint16_t* p, float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    *p = (uint16_t) (u >> 16);
}

// one block per (token, stream): the pending write, then h . v over the stream, then the update.  The tokens ride the
// grid's x, whose limit is 2^31 - 1: grid y stops at 65535, a prompt chunk of 65536 rows and more.
template <typename E>
__global__ void cvec_kernel(E* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                            const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                            const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                            int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    const int c = blockIdx.y;
    E* r = R + t * r_ld + (int64_t) c * n;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;   // uniform over the block
    if (!steer && !write) return;
    const float* v = dir + layer * n;
    const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float x[MAXK];
    float dot = 0.0f;
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = ld(r + d);
            if (write) xv = fmaf(b[d], w, xv);
            x[k] = xv;
            if (steer && mode == 0) dot = fmaf(xv, v[d], dot);
        }
    }
    if (steer && mode == 0) {
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;   // s (h . v)
    }
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
        const int d = threadIdx.x + k * THREADS;
        if (d < n) {
            float xv = x[k];
            if (steer) xv = mode == 0 ? fmaf(-dot, v[d], xv) : xv + v[d];
            st(r + d, xv);
        }
    }
}

// A joint vector: one block per token over all hc streams (stream c at R + t * r_ld + c * n, direction c * n on), the
// dot product over the whole token, then the update.  The streams do not fit in registers, so the second pass reads
// R again and repeats the pending write with the same arithmetic.
template <typename E>
__global__ void cvec_joint_kernel(E* __restrict__ R, const float* __restrict__ dir, const float* __restrict__ s_l,
                                  const int* __restrict__ on, int mode, int64_t layer, int n, int hc, int64_t r_ld,
                                  const float* __restrict__ bo, int64_t bo_ld, const float* __restrict__ inj,
                                  int64_t inj_ld, int write) {
    const int64_t t = blockIdx.x;
    E* r = R + t * r_ld;
    const float s = s_l[layer];
    const bool steer = *on != 0 && s != 0.0f;
    if (!steer && !write) return;
    const int64_t width = (int64_t) n * hc;
    const float* v = dir + layer * width;
    const float* b = write ? bo + t * bo_ld : nullptr;
    float dot = 0.0f;
    if (steer && mode == 0) {
        for (int c = 0; c < hc; ++c) {
            const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
            for (int d = threadIdx.x; d < n; d += THREADS) {
                float xv = ld(r + (int64_t) c * n + d);
                if (write) xv = fmaf(b[d], w, xv);
                dot = fmaf(xv, v[(int64_t) c * n + d], dot);
            }
        }
        __shared__ float part[THREADS / 32];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < THREADS / 32 ? part[threadIdx.x] : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
        dot = part[0] * s;
    }
    for (int c = 0; c < hc; ++c) {
        const float w = write ? 2.0f * sigmoidf_(inj[t * inj_ld + c] / (float) hc) : 0.0f;
        for (int d = threadIdx.x; d < n; d += THREADS) {
            const int64_t i = (int64_t) c * n + d;
            float xv = ld(r + i);
            if (write) xv = fmaf(b[d], w, xv);
            if (steer) xv = mode == 0 ? fmaf(-dot, v[i], xv) : xv + v[i];
            st(r + i, xv);
        }
    }
}

}  // namespace

const Cvec& cvec() { return g_cvec; }

bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first, int last,
                 int64_t n_embd, int64_t hc, bool joint, std::string& err) {
    if (n_embd < 1 || n_embd > (int64_t) THREADS * MAXK) { err = "control vector: unsupported n_embd"; return false; }
    const int64_t width = joint ? n_embd * hc : n_embd;
    if (s.empty() || dir.size() != s.size() * (size_t) width) { err = "control vector: bad table sizes"; return false; }
    int prev = 0;   // a new vector replaces the old one on every device
    cudaGetDevice(&prev);
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].dir == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();
        cudaFree(g_dev[d].dir);
        cudaFree(g_dev[d].s);
        cudaFree(g_dev[d].on);
        g_dev[d] = DevTables{};
    }
    cudaSetDevice(prev);
    g_cvec = Cvec{};
    g_dir_host = dir;
    g_s_host = s;
    g_on_host = true;
    if (!upload_here(err)) {
        g_dir_host.clear();
        g_s_host.clear();
        g_on_host = false;
        return false;
    }
    const DevTables& t = g_dev[cur_device()];
    g_cvec.dir = t.dir;
    g_cvec.s = t.s;
    g_cvec.on = t.on;
    g_cvec.mode = mode;
    g_cvec.first = first;
    g_cvec.last = last;
    g_cvec.n_embd = n_embd;
    g_cvec.hc = hc;
    g_cvec.joint = joint;
    {   // FNV-1a over everything that decides the steered rows
        uint64_t h = 1469598103934665603ull;
        const auto mix = [&h](const void* p, size_t n) {
            for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const unsigned char*>(p)[i]) * 1099511628211ull;
        };
        const int64_t head[6] = {mode, first, last, n_embd, hc, joint ? 1 : 0};
        mix(head, sizeof head);
        mix(dir.data(), dir.size() * sizeof(float));
        mix(s.data(), s.size() * sizeof(float));
        g_cvec.identity = h;
    }
    g_cvec.steered.assign(s.size(), false);
    for (size_t l = 0; l < s.size(); ++l) g_cvec.steered[l] = s[l] != 0.0f;
    return true;
}

bool cvec_replicate(std::string& err) { return !g_cvec.loaded() || upload_here(err); }

void cvec_set_enabled(bool on) {
    if (!g_cvec.loaded() || on == g_on_host) return;
    int prev = 0;
    cudaGetDevice(&prev);
    const int v = on ? 1 : 0;
    for (int d = 0; d < kDevices; ++d) {
        if (g_dev[d].on == nullptr) continue;
        cudaSetDevice(d);
        cudaDeviceSynchronize();   // nothing in flight may still read the flag
        basalt::core::device_copy(g_dev[d].on, &v, sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaSetDevice(prev);
    g_on_host = on;
}

bool cvec_enabled() { return g_cvec.loaded() && g_on_host; }

namespace {
template <typename E>
void launch(E* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
            int64_t inj_ld, bool write, void* stream) {
    if (!g_cvec.loaded() || T < 1) return;
    const DevTables& t = g_dev[cur_device()];
    if (t.dir == nullptr) throw std::runtime_error("cvec_apply: the control vector is not on this device (cvec_replicate)");
    if (g_cvec.joint) {
        cvec_joint_kernel<E><<<dim3((unsigned) T), THREADS, 0, (cudaStream_t) stream>>>(
            R, t.dir, t.s, t.on, g_cvec.mode, layer, (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld, inj, inj_ld,
            write ? 1 : 0);
    } else {
        const dim3 grid((unsigned) T, (unsigned) g_cvec.hc);
        cvec_kernel<E><<<grid, THREADS, 0, (cudaStream_t) stream>>>(R, t.dir, t.s, t.on, g_cvec.mode, layer,
                                                                   (int) g_cvec.n_embd, (int) g_cvec.hc, r_ld, bo, bo_ld,
                                                                   inj, inj_ld, write ? 1 : 0);
    }
    if (cudaPeekAtLastError() != cudaSuccess) throw std::runtime_error("cvec_apply: launch failed");
}
}  // namespace

void cvec_apply(float* R, int64_t layer, int64_t T, int64_t r_ld, const float* bo, int64_t bo_ld, const float* inj,
                int64_t inj_ld, bool write, void* stream) {
    launch(R, layer, T, r_ld, bo, bo_ld, inj, inj_ld, write, stream);
}

void cvec_apply_bf16(uint16_t* R, int64_t layer, int64_t T, int64_t r_ld, void* stream) {
    launch(R, layer, T, r_ld, nullptr, 0, nullptr, 0, false, stream);
}

}  // namespace basalt::kernels
