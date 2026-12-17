#include "vision.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/platform/cublas_library.hpp"
#include "basalt/vision/preprocess.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::models::nemochonk {
namespace {

using BF = __nv_bfloat16;
namespace bk = kernels::fp8_tma;
constexpr int patch = 14, merge = 2, limit = 1540, patch_dim = 3 * patch * patch;
constexpr int heads = 16, dim = 128, d = heads * dim, hidden = 6144, layers = 30;
constexpr int tile = 128;
constexpr size_t first_weights = d * patch_dim + d;
constexpr size_t layer_weights = 2 * d + 4 * d * d + 3 * hidden * d;
constexpr size_t final_weights = d + 4 * d * d + width * d + width * width;
constexpr char magic[] = "NCPIXTL1";
constexpr size_t tag = sizeof(magic) - 1;
constexpr size_t section_bytes = tag + (first_weights + layers * layer_weights + final_weights) * sizeof(BF);
static_assert(layer_weights >= first_weights && layer_weights >= final_weights);

// INTER_AREA uses box integration when both axes shrink. If either grows, it uses
// two coefficients per axis with the left edge of each output pixel as origin.
struct Footprint {
    int lo, hi;
    float first, middle, last;
    float weight(int at) const { return at == lo ? first : at == hi ? last : middle; }
};

std::vector<Footprint> footprints(int src, int dst, bool shrink) {
    const double scale = double(src) / dst;
    std::vector<Footprint> out(dst);
    for (int i = 0; i < dst; ++i) {
        const double a = i * scale, b = std::min(double(src), (i + 1) * scale);
        const int lo = std::min(int(a), src - 1);
        if (!shrink) {
            double f = (i + 1) - (lo + 1) * (double(dst) / src);
            f = f <= 0 || lo + 1 >= src ? 0 : f - std::floor(f);
            out[i] = {lo, lo + (f > 0), 1.f - float(f), 0.f, float(f)};
        } else {
            const int hi = std::min(src - 1, int(std::ceil(b)) - 1);
            out[i] = {lo, hi, lo == hi ? 1.f : float((lo + 1 - a) / scale),
                      float(1.0 / scale), float((b - hi) / scale)};
        }
    }
    return out;
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS error " + std::to_string(int(s)));
}

__device__ float total(float x) {
    __shared__ float sums[8], sum;
    x = bk::block_reduce_sum<256>(x, sums);
    if (!threadIdx.x) sum = x;
    __syncthreads();
    return sum;
}

__device__ void normalize(int row, int tid, const BF* x, const BF* norm, BF* out) {
    float v[d / 256], sq = 0.f;
#pragma unroll
    for (int i = 0; i < d / 256; ++i) {
        v[i] = __bfloat162float(x[row * d + i * 256 + tid]);
        sq += v[i] * v[i];
    }
    const float inv = rsqrtf(total(sq) / d + 1.e-5f);
#pragma unroll
    for (int i = 0; i < d / 256; ++i) {
        const int j = i * 256 + tid;
        out[row * d + j] = __float2bfloat16_rn(v[i] * inv * __bfloat162float(norm[j]));
    }
}
__global__ void norm_kernel(const BF* x, const BF* norm, BF* out) {
    normalize(blockIdx.x, threadIdx.x, x, norm, out);
}

__device__ void rotate_pair(__nv_bfloat162* p, float c, float s) {
    const float2 a = __bfloat1622float2(*p);
    *p = __floats2bfloat162_rn(a.x * c - a.y * s, a.x * s + a.y * c);
}

// Even frequency indices rotate the first half of each head by y, odd ones the second half by x.
__device__ void rotate(int i, int nx, BF* q, BF* k) {
    const int pair = i % (dim / 2), t = i / (d / 2);
    const bool horizontal = pair >= dim / 4;
    const int f = 2 * (pair % (dim / 4)) + int(horizontal);
    const int pos = horizontal ? t % nx : t / nx;
    const float angle = pos * powf(10000.f, -2.f * f / dim);
    float s, c;
    sincosf(angle, &s, &c);
    rotate_pair(reinterpret_cast<__nv_bfloat162*>(q) + i, c, s);
    rotate_pair(reinterpret_cast<__nv_bfloat162*>(k) + i, c, s);
}
__global__ void rope_kernel(int nx, BF* q, BF* k) {
    rotate(blockIdx.x * 256 + threadIdx.x, nx, q, k);
}

__device__ void probabilities(int tid, int n, float* scores, BF* out) {
    float peak = -CUDART_INF_F;
    for (int j = tid; j < n; j += 256) peak = fmaxf(peak, scores[j]);
    peak = bk::block_max_broadcast<256>(peak);
    float sum = 0.f;
    for (int j = tid; j < n; j += 256) {
        const float u = expf(scores[j] - peak);
        scores[j] = u;
        sum += u;
    }
    const float inv = 1.f / total(sum);
    for (int j = tid; j < n; j += 256) out[j] = __float2bfloat16_rn(scores[j] * inv);
}
__global__ void softmax_kernel(int n, float* scores, BF* out) {
    probabilities(threadIdx.x, n, scores + blockIdx.x * n, out + blockIdx.x * n);
}

__global__ void residual_kernel(BF* x, const BF* update) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(update[i]));
}
__global__ void swiglu_kernel(BF* gate, const BF* up) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float x = __bfloat162float(gate[i]);
    gate[i] = __float2bfloat16_rn(bk::silu(x) * __bfloat162float(up[i]));
}

// Flatten [channel, dy, dx] within each 2x2 cell, as in an NCHW unfold.
__global__ void merge_kernel(const BF* x, int nx, BF* merged) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int cell = i / d, ch = i % d;
    const int src = 2 * (cell / (nx / 2)) * nx + 2 * (cell % (nx / 2));
    for (int j = 0; j < 4; ++j) merged[4 * i + j] = x[(src + j / 2 * nx + j % 2) * d + ch];
}
__global__ void gelu_kernel(BF* x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const float u = __bfloat162float(x[i]);
    x[i] = __float2bfloat16_rn(.5f * u * (1.f + tanhf(.7978845608028654f * u * (1.f + .044715f * u * u))));
}
__global__ void rows_kernel(const BF* x, const BF* newline, int cols, float* out) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = i / width, j = i % width;
    const int y = t / (cols + 1), col = t % (cols + 1);
    out[i] = __bfloat162float(col == cols ? newline[j] : x[(y * cols + col) * width + j]);
}

struct Workspace {
    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    BF* arena = nullptr;
    const uint8_t* source = nullptr;
    size_t cursor = tag;

    ~Workspace() {
        if (stream) cudaStreamSynchronize(stream);
        if (handle) cublasDestroy(handle);
        if (arena) cudaFree(arena);
        if (stream) cudaStreamDestroy(stream);
    }

    const BF* upload(size_t elements) {
        check(cudaMemcpyAsync(arena, source + cursor, elements * sizeof(BF), cudaMemcpyHostToDevice, stream));
        cursor += elements * sizeof(BF);
        return arena;
    }

    void linear(const BF* x, const BF* w, BF* out, int n, int in, int channels) const {
        const float one = 1.f, zero = 0.f;
        check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, channels, n, in, &one,
                           w, CUDA_R_16BF, in, x, CUDA_R_16BF, in, &zero, out, CUDA_R_16BF, channels,
                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    // All keys are visible to each query. Tile the query axis to bound temporary storage.
    void attend(int n, BF* q, BF* k, BF* v, BF* out) const {
        auto* scores = reinterpret_cast<float*>(out + n * d);
        auto* prob = reinterpret_cast<BF*>(scores + heads * tile * n);
        const float scale = 1.f / std::sqrt(float(dim)), one = 1.f, zero = 0.f;
        for (int start = 0; start < n; start += tile) {
            const int m = std::min(tile, n - start);
            check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, m, dim, &scale,
                       k, CUDA_R_16BF, d, dim, q + start * d, CUDA_R_16BF, d, dim, &zero,
                       scores, CUDA_R_32F, n, n * m, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            softmax_kernel<<<heads * m, 256, 0, stream>>>(n, scores, prob);
            check(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, dim, m, n, &one,
                       v, CUDA_R_16BF, d, dim, prob, CUDA_R_16BF, n, n * m, &zero,
                       out + start * d, CUDA_R_16BF, d, dim, heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
    }

    void run(const std::vector<uint8_t>& weights, const std::vector<uint16_t>& patches,
             int nx, int ny, Matrix embedding, std::vector<float>& rows) {
        const int n = nx * ny, size = n * d, cells = n / 4;
        static_assert(hidden == 3 * d && heads * tile == d);
        source = weights.data();
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cublasCreate(&handle));
        check(cublasSetStream(handle, stream));
        // One layer of weights, two state buffers, QKV/gate and attention/up.
        check(cudaMalloc(&arena, sizeof(BF) * (layer_weights + 9 * size)));
        BF* x = arena + layer_weights;
        BF* normed = x + size;
        BF* q = normed + size;
        BF* k = q + size;
        BF* v = k + size;
        BF* attn = v + size;
        check(cudaMemcpyAsync(normed, patches.data(), patches.size() * sizeof(BF), cudaMemcpyHostToDevice, stream));
        const BF* patch_w = upload(first_weights);
        linear(normed, patch_w, x, n, patch_dim, d);
        norm_kernel<<<n, 256, 0, stream>>>(x, patch_w + d * patch_dim, x);
        for (int l = 0; l < layers; ++l) {
            const BF* a = upload(layer_weights);
            norm_kernel<<<n, 256, 0, stream>>>(x, a, normed);
            a += d;
            linear(normed, a, q, n, d, d);
            linear(normed, a + d * d, k, n, d, d);
            linear(normed, a + 2 * d * d, v, n, d, d);
            rope_kernel<<<size / 512, 256, 0, stream>>>(nx, q, k);
            attend(n, q, k, v, attn);
            linear(attn, a + 3 * d * d, q, n, d, d);
            residual_kernel<<<size / 256, 256, 0, stream>>>(x, q);
            const BF* f = a + 4 * d * d;
            norm_kernel<<<n, 256, 0, stream>>>(x, f, normed);
            f += d;
            linear(normed, f, q, n, d, hidden);
            linear(normed, f + hidden * d, attn, n, d, hidden);
            swiglu_kernel<<<n * hidden / 256, 256, 0, stream>>>(q, attn);
            linear(q, f + 2 * hidden * d, normed, n, hidden, d);
            residual_kernel<<<size / 256, 256, 0, stream>>>(x, normed);
            check(cudaGetLastError());
        }
        const BF* p = upload(final_weights);
        norm_kernel<<<n, 256, 0, stream>>>(x, p, normed);
        merge_kernel<<<cells * d / 256, 256, 0, stream>>>(normed, nx, q);
        linear(q, p + d, x, cells, 4 * d, d);
        p += d + 4 * d * d;
        linear(x, p, normed, cells, d, width);
        gelu_kernel<<<cells * width / 256, 256, 0, stream>>>(normed);
        linear(normed, p + width * d, x, cells, width, width);
        auto* fp32 = reinterpret_cast<float*>(q);
        rows.resize(size_t(cells + ny / 2 - 1) * width);
        rows_kernel<<<unsigned(rows.size() / 256), 256, 0, stream>>>(x,
            reinterpret_cast<const BF*>(embedding) + 12 * width, nx / 2, fp32);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(rows.data(), fp32, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    }
};

}  // namespace

bool vision_patches(const uint8_t* data, size_t bytes, std::vector<uint16_t>& patches,
                    int& cols, int& rows, std::string& err) {
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                auto& v = img.rgb[i * 3 + c];
                v = uint8_t((v * alpha[i] + 255 * (255 - alpha[i]) + 127) / 255);
            }
    }
    const double ratio = std::max(1., double(std::max(img.w, img.h)) / limit);
    const auto count = [ratio](int side) {
        return merge * ((std::max(1, int(std::nearbyint(side / ratio))) - 1) / (merge * patch) + 1);
    };
    cols = count(img.w);
    rows = count(img.h);
    const int w = cols * patch, h = rows * patch;
    const bool shrink = w <= img.w && h <= img.h;
    const auto xs = footprints(img.w, w, shrink);
    const auto ys = footprints(img.h, h, shrink);
    patches.resize(size_t(cols) * rows * patch_dim);
    std::vector<float> line(3 * w);
    constexpr float mean[] = {.48145466f, .4578275f, .40821073f};
    constexpr float stddev[] = {.26862954f, .26130258f, .27577711f};
    for (int y = 0; y < h; ++y) {
        std::fill(line.begin(), line.end(), 0.f);
        const auto fy = ys[y];
        for (int sy = fy.lo; sy <= fy.hi; ++sy) {
            const auto* src = img.rgb.data() + size_t(sy) * img.w * 3;
            for (int x = 0; x < w; ++x) {
                const auto fx = xs[x];
                float v[3] = {};
                for (int sx = fx.lo; sx <= fx.hi; ++sx)
                    for (int c = 0; c < 3; ++c) v[c] += fx.weight(sx) * src[3 * sx + c];
                for (int c = 0; c < 3; ++c) line[3 * x + c] += v[c] * fy.weight(sy);
            }
        }
        for (int x = 0; x < w; ++x) {
            const int at = ((y / patch) * cols + x / patch) * patch_dim + (y % patch) * patch + x % patch;
            for (int c = 0; c < 3; ++c)
                patches[at + c * patch * patch] =
                    kernels::bf16_from_f32((line[3 * x + c] / 255.f - mean[c]) / stddev[c]);
        }
    }
    return true;
}

bool Vision::stage(const core::FileRange& section, std::string& err) try {
    if (section.empty() || section.size() != section_bytes) {
        err = "expected the Nano vision/mmproj section";
        return false;
    }
    const auto& lib = platform::cublas_library();
    if (!lib.loaded) { err = platform::cublas_missing_line(lib); return false; }
    std::vector<uint8_t> weights;
    if (!core::read_range(section, weights, err)) return false;
    if (std::memcmp(weights.data(), magic, tag)) {
        err = "unknown Nano vision/mmproj layout";
        return false;
    }
    weights_.swap(weights);
    return true;
} catch (const std::bad_alloc&) {
    err = "insufficient host memory for Nano vision weights";
    return false;
}

model::Result Vision::encode(const uint8_t* data, size_t bytes, Matrix embedding, std::vector<float>& rows,
                             int& n_rows, model::ImageGrid& grid) const try {
    n_rows = 0;
    grid = {};
    rows.clear();
    if (!staged() || !embedding) return {model::Status::NotImplemented, "nemochonk: started without vision"};
    std::vector<uint16_t> patches;
    std::string err;
    int nx = 0, ny = 0;
    if (!vision_patches(data, bytes, patches, nx, ny, err)) return {model::Status::Error, "nemochonk: " + err};
    Workspace work;
    work.run(weights_, patches, nx, ny, embedding, rows);
    n_rows = int(rows.size() / width);
    return {};
} catch (const std::exception& e) {
    return {model::Status::Error, std::string("nemochonk vision: ") + e.what()};
}

}  // namespace basalt::models::nemochonk
