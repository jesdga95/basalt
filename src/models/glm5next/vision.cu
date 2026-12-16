// src/models/glm5next/vision.cu - GLM-5.3-Flash (glm5v/glm5next) vision preprocessor and CUDA encoder.
#include "basalt/core/device_copy.hpp"
#include "models/glm5next/vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::glm5next {

namespace {

constexpr int E = 1024, F = 4096, H = 16, D = 64, QKV = 3 * E;
constexpr float kSwigluLimit = 10.0f;
constexpr float kLayerNormEps = 1e-5f;
constexpr int kAttnChunk = 512;

int align_up(int v, int a) { return (v + a - 1) / a * a; }

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            int shift = 0;
            while ((mant & 0x400u) == 0) { mant <<= 1; ++shift; }
            mant &= 0x3FFu;
            f = sign | ((uint32_t) (127 - 15 - shift + 1) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &f, 4);
    return out;
}

float bf16_to_f32(uint16_t b) {
    uint32_t f = (uint32_t) b << 16;
    float out = 0.f;
    std::memcpy(&out, &f, 4);
    return out;
}

uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

bool to_f32_host(const basalt::vision::TensorRef* t, std::vector<float>& out, std::string& err, const char* name) {
    if (!t) { err = std::string("the projector has no tensor ") + name; return false; }
    const int64_t n = t->elems();
    out.resize((size_t) n);
    if (t->type == 0) {
        std::memcpy(out.data(), t->data, (size_t) n * sizeof(float));
        return true;
    }
    if (t->type == 30) {
        const auto* src = (const uint16_t*) t->data;
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] = bf16_to_f32(src[i]);
        return true;
    }
    if (t->type == 1) {
        const auto* src = (const uint16_t*) t->data;
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] = f16_to_f32(src[i]);
        return true;
    }
    err = std::string("tensor ") + name + " has unsupported type " + std::to_string(t->type);
    return false;
}

bool to_bf16_host(const basalt::vision::TensorRef* t, std::vector<__nv_bfloat16>& out, std::string& err, const char* name) {
    if (!t) { err = std::string("the projector has no tensor ") + name; return false; }
    const int64_t n = t->elems();
    out.resize((size_t) n);
    if (t->type == 30) {
        std::memcpy(out.data(), t->data, (size_t) n * sizeof(__nv_bfloat16));
        return true;
    }
    if (t->type == 0) {
        const auto* src = (const float*) t->data;
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t b = f32_to_bf16_rn(src[i]);
            std::memcpy(&out[(size_t) i], &b, 2);
        }
        return true;
    }
    if (t->type == 1) {
        const auto* src = (const uint16_t*) t->data;
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t b = f32_to_bf16_rn(f16_to_f32(src[i]));
            std::memcpy(&out[(size_t) i], &b, 2);
        }
        return true;
    }
    err = std::string("tensor ") + name + " has unsupported type " + std::to_string(t->type);
    return false;
}

__global__ void k_bias_add(float* x, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % cols];
}

__global__ void k_rmsnorm(const float* x, const float* w, __nv_bfloat16* ob, float* of, int cols, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * cols;
    float s = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) s += r[i] * r[i];
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / (float) cols + eps);
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float v = r[i] * inv * w[i];
        if (ob) ob[(size_t) blockIdx.x * cols + i] = __float2bfloat16(v);
        if (of) of[(size_t) blockIdx.x * cols + i] = v;
    }
}

// One warp (32 threads) per (token t, head h): adds qkv bias, applies per-head RMSNorm to Q and K,
// and applies axial 2D RoPE to Q and K in block-major patch order (oy, ox, ky, kx).
__global__ void k_qkv_norm_rope(const float* g, const float* bias, const float* qn, const float* kn,
                                float* q, float* k, float* v, int n, int lw, float eps, float theta) {
    const int warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (warp >= n * H) return;
    const int t = warp / H;
    const int h = warp % H;
    const int blk = t >> 2, sub = t & 3;
    const int oy = blk / lw, ox = blk % lw;
    const int py = oy * 2 + (sub >> 1);
    const int px = ox * 2 + (sub & 1);

    const float* row = g + (size_t) t * QKV;
    const int h0 = h * D;
    float q0 = row[h0 + lane] + bias[h0 + lane];
    float q1 = row[h0 + lane + 32] + bias[h0 + lane + 32];
    float k0 = row[E + h0 + lane] + bias[E + h0 + lane];
    float k1 = row[E + h0 + lane + 32] + bias[E + h0 + lane + 32];
    const float v0 = row[2 * E + h0 + lane] + bias[2 * E + h0 + lane];
    const float v1 = row[2 * E + h0 + lane + 32] + bias[2 * E + h0 + lane + 32];

    float sq = q0 * q0 + q1 * q1;
    float sk = k0 * k0 + k1 * k1;
    for (int m = 16; m; m >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, m);
        sk += __shfl_xor_sync(0xffffffffu, sk, m);
    }
    const float iq = rsqrtf(sq / (float) D + eps);
    const float ik = rsqrtf(sk / (float) D + eps);
    q0 *= iq * qn[lane];
    q1 *= iq * qn[lane + 32];
    k0 *= ik * kn[lane];
    k1 *= ik * kn[lane + 32];

    const int e = lane & 15;
    const float pos = (float) (lane < 16 ? py : px);
    const float ang = pos * powf(theta, -(float) (2 * e) / 32.f);
    float sn, cs;
    sincosf(ang, &sn, &cs);

    const size_t out_off = (size_t) t * E + h0;
    q[out_off + lane]      = q0 * cs - q1 * sn;
    q[out_off + lane + 32] = q0 * sn + q1 * cs;
    k[out_off + lane]      = k0 * cs - k1 * sn;
    k[out_off + lane + 32] = k0 * sn + k1 * cs;
    v[out_off + lane]      = v0;
    v[out_off + lane + 32] = v1;
}

__global__ void k_softmax(float* s, int n, float scale) {
    __shared__ float red[8];
    float* r = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += 256) m = fmaxf(m, r[i] * scale);
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    m = red[0];
    for (int i = 1; i < 8; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float e = __expf(r[i] * scale - m);
        r[i] = e;
        sum += e;
    }
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = 1.f / tot;
    for (int i = threadIdx.x; i < n; i += 256) r[i] *= inv;
}

__global__ void k_to_bf16(const float* a, __nv_bfloat16* b, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2bfloat16(a[i]);
}

__global__ void k_to_bf16_bias(const float* a, const float* bias, __nv_bfloat16* b, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2bfloat16(a[i] + (bias ? bias[i % cols] : 0.f));
}

__global__ void k_residual(float* x, const float* g, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += g[i] + (bias ? bias[i % cols] : 0.f);
}

__global__ void k_swiglu_clamped(const float* gate, const float* bgate, const float* up, const float* bup,
                                 __nv_bfloat16* y, size_t n, int cols, float limit) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const int c = (int) (i % cols);
        float a = gate[i] + (bgate ? bgate[c] : 0.f);
        float u = up[i] + (bup ? bup[c] : 0.f);
        a = fminf(a, limit);
        u = fmaxf(-limit, fminf(u, limit));
        y[i] = __float2bfloat16(a / (1.f + __expf(-a)) * u);
    }
}

__global__ void k_layernorm_gelu_bf16(const float* x, const float* w, const float* b, __nv_bfloat16* y,
                                      int cols, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * cols;
    float sum = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) sum += r[i];
    for (int m = 16; m; m >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sum;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float mean = tot / (float) cols;
    __syncthreads();   // every warp has read the mean's `red` before the variance overwrites it

    float sq = 0.f;
    for (int i = threadIdx.x; i < cols; i += 256) {
        const float d = r[i] - mean;
        sq += d * d;
    }
    for (int m = 16; m; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sq;
    __syncthreads();
    float sq_tot = 0.f;
    for (int i = 0; i < 8; ++i) sq_tot += red[i];
    const float inv = rsqrtf(sq_tot / (float) cols + eps);

    for (int i = threadIdx.x; i < cols; i += 256) {
        const float v = (r[i] - mean) * inv * w[i] + b[i];
        const float g = 0.5f * v * (1.f + erff(v * 0.70710678118654752f));
        y[(size_t) blockIdx.x * cols + i] = __float2bfloat16(g);
    }
}

int blocks(size_t n) { return (int) ((n + 255) / 256); }

}  // namespace

VisionPlan plan_image(int w, int h, int merge, int min_pixels, int max_tokens) {
    const int m = std::max(merge, 1);
    const int factor = kVisionPatch * m;
    const int64_t temporal_factor = 2;
    const int64_t pixels_per_token = temporal_factor * (int64_t) factor * factor;
    const int64_t min_tok = min_pixels > 0 ? std::max<int64_t>(1, (min_pixels + (int64_t) factor * factor - 1) / ((int64_t) factor * factor)) : 16;
    const int64_t min_px = min_tok * pixels_per_token;
    const int64_t max_tok = std::max(max_tokens, 16);
    const int64_t max_px = max_tok * pixels_per_token;

    w = std::max(w, 1);
    h = std::max(h, 1);
    int ah = align_up(h, factor);
    int aw = align_up(w, factor);
    int64_t budget = temporal_factor * ah * aw;

    if (budget < min_px) {
        const double scale = std::sqrt((double) min_px / ((double) temporal_factor * h * w));
        ah = align_up(std::max(1, (int) std::ceil(h * scale)), factor);
        aw = align_up(std::max(1, (int) std::ceil(w * scale)), factor);
        budget = temporal_factor * ah * aw;
    }
    if (budget > max_px) {
        int low = 1, high = h;
        int best_h = factor, best_w = factor;
        while (low <= high) {
            const int ch = (low + high) / 2;
            const int cw = std::max(1, (int) std::floor((double) w * ch / h));
            const int cand_h = align_up(ch, factor);
            const int cand_w = align_up(cw, factor);
            if (temporal_factor * cand_h * cand_w <= max_px) {
                best_h = cand_h;
                best_w = cand_w;
                low = ch + 1;
            } else {
                high = ch - 1;
            }
        }
        ah = best_h;
        aw = best_w;
    }

    const double raw_scale = std::min((double) ah / h, (double) aw / w);
    const double scale = (temporal_factor * h * w >= min_px) ? std::min(1.0, raw_scale) : raw_scale;
    const int ch = std::max(1, std::min(ah, (int) std::floor(h * scale)));
    const int cw = std::max(1, std::min(aw, (int) std::floor(w * scale)));

    VisionPlan pl;
    pl.width = aw;
    pl.height = ah;
    pl.content_w = cw;
    pl.content_h = ch;
    pl.gx = aw / kVisionPatch;
    pl.gy = ah / kVisionPatch;
    pl.merge = m;
    pl.lw = pl.gx / m;
    pl.lh = pl.gy / m;
    return pl;
}

void image_patches(const basalt::vision::Image& src, const VisionPlan& plan,
                   const float mean[3], const float std[3], std::vector<float>& rows) {
    const basalt::vision::Image resized =
        (plan.content_w == src.w && plan.content_h == src.h)
            ? src
            : basalt::vision::resize_bicubic_to(src, plan.content_w, plan.content_h);
    const size_t n = (size_t) plan.width * plan.height;
    std::vector<float> planar(n * 3);
    for (int y = 0; y < plan.height; ++y) {
        for (int x = 0; x < plan.width; ++x) {
            const size_t dst = (size_t) y * plan.width + x;
            const bool inside = y < plan.content_h && x < plan.content_w;
            const uint8_t* px = inside ? &resized.rgb[((size_t) y * plan.content_w + x) * 3] : nullptr;
            for (int c = 0; c < 3; ++c) {
                const float v = px ? (float) px[c] / 255.0f : 0.0f;
                planar[c * n + dst] = (v - mean[c]) / std[c];
            }
        }
    }
    const basalt::vision::Geometry geo{kVisionPatch, plan.merge, 16, kVisionMaxTokens};
    basalt::vision::patchify(planar, {plan.width, plan.height}, geo, rows);
}

struct VisionBlas::Impl {
    cublasHandle_t blas = nullptr;
    ~Impl() { if (blas) cublasDestroy(blas); }
};

VisionBlas::VisionBlas() : impl_(new Impl) {}
VisionBlas::~VisionBlas() = default;

bool VisionBlas::open(std::string& err) {
    if (impl_->blas) return true;
    if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS) {
        impl_->blas = nullptr;
        err = "cannot create the vision product handle";
        return false;
    }
    constexpr int n = 64;
    void* buf = nullptr;
    bool ok = cudaMalloc(&buf, 3 * (size_t) n * n * sizeof(float)) == cudaSuccess;
    if (ok) {
        float* a = (float*) buf;
        float* b = a + n * n;
        float* c = b + n * n;
        cudaMemset(buf, 0, 3 * (size_t) n * n * sizeof(float));
        const float one = 1.f, zero = 0.f;
        ok = cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_32F, n, b, CUDA_R_32F, n, &zero,
                          c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16BF, n, b, CUDA_R_16BF, n, &zero,
                          c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
        cudaFree(buf);
    }
    if (!ok) {
        cublasDestroy(impl_->blas);
        impl_->blas = nullptr;
        err = "cannot warm up the vision product handle";
    }
    return ok;
}

struct VisionEncoder::Impl {
    int layers = 0, proj = 0, ctx_dim = 0, cap = 0, ng_cap = 0;
    float eps = 1e-5f, theta = 10000.f;
    cublasHandle_t blas = nullptr;

    struct Layer {
        float *ln1, *ln2, *bqkv, *qn, *kn, *bo, *bgate, *bup, *bdown;
        __nv_bfloat16 *wqkv, *wo, *wgate, *wup, *wdown;
    };
    std::vector<Layer> L;
    std::vector<void*> owned, work;

    float *wpatch = nullptr, *bpatch = nullptr, *postw = nullptr;
    float *wds = nullptr, *bds = nullptr, *mnorm_w = nullptr, *mnorm_b = nullptr;
    __nv_bfloat16 *wfc = nullptr, *mgate = nullptr, *mup = nullptr, *mdown = nullptr;

    float *d_rows = nullptr, *x = nullptr, *g = nullptr, *g2 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
    float *ao = nullptr, *S = nullptr, *y = nullptr, *m1 = nullptr, *m2 = nullptr, *dout = nullptr;
    __nv_bfloat16 *act = nullptr, *mact = nullptr, *mact2 = nullptr;

    ~Impl() {
        for (void* p : owned) cudaFree(p);
        for (void* p : work) cudaFree(p);
    }

    template <class T>
    T* upload_vec(const std::vector<T>& v) {
        void* p = nullptr;
        const size_t bytes = v.size() * sizeof(T);
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        owned.push_back(p);
        if (basalt::core::device_copy(p, v.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
        return (T*) p;
    }

    template <class T>
    T* alloc(T*& slot, size_t count) {
        void* p = nullptr;
        if (cudaMalloc(&p, count * sizeof(T)) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        work.push_back(p);
        return slot = (T*) p;
    }

    bool gemm(cudaDataType ta, const void* X, int ldx, const void* W, int ldw, float* Y, int ldy, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, ta, ldw, X, ta, ldx, &zero, Y, CUDA_R_32F,
                            ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    bool load(const basalt::vision::Mmproj& m, std::string& e) {
        using basalt::vision::TensorRef;
        const auto& hp = m.hp();
        if (hp.embd != E || hp.heads != H || hp.ffn != F || hp.patch != kVisionPatch || hp.merge != 2 || hp.layers < 1 ||
            hp.proj <= 0) {
            e = "unexpected glm5next projector hyper-parameters";
            return false;
        }
        layers = hp.layers;
        proj = hp.proj;
        eps = hp.eps > 0.f ? hp.eps : 1e-5f;
        theta = hp.rope_theta > 0.f ? hp.rope_theta : 10000.f;

        const TensorRef* t_mgate = m.find("mm.gate.weight");
        if (!t_mgate || t_mgate->ne.size() != 2 || t_mgate->ne[0] != proj) {
            e = "missing or unexpected mm.gate.weight";
            return false;
        }
        ctx_dim = (int) t_mgate->ne[1];

        // `fast` is the size the contiguous axis (ne[0]) of a matrix must have: the GEMMs read fixed strides, so a
        // transposed export has the same element count and would load silently wrong. Vectors pass -1 (any rank).
        auto f32 = [&](const char* name, int64_t elems, int64_t fast = -1) -> float* {
            const TensorRef* t = m.find(name);
            if (!t || t->elems() != elems) {
                e = std::string("missing or mismatched tensor ") + name;
                return nullptr;
            }
            if (fast >= 0 && (t->ne.size() != 2 || t->ne[0] != fast)) {
                e = std::string("tensor ") + name + " has unexpected axis order";
                return nullptr;
            }
            std::vector<float> tmp;
            if (!to_f32_host(t, tmp, e, name)) return nullptr;
            return upload_vec(tmp);
        };
        auto bf = [&](const char* name, int64_t elems, int64_t fast = -1) -> __nv_bfloat16* {
            const TensorRef* t = m.find(name);
            if (!t || t->elems() != elems) {
                e = std::string("missing or mismatched tensor ") + name;
                return nullptr;
            }
            if (fast >= 0 && (t->ne.size() != 2 || t->ne[0] != fast)) {
                e = std::string("tensor ") + name + " has unexpected axis order";
                return nullptr;
            }
            std::vector<__nv_bfloat16> tmp;
            if (!to_bf16_host(t, tmp, e, name)) return nullptr;
            return upload_vec(tmp);
        };

        // Sum temporal frame weights w0 + w1 into effective [E, 3 * 14 * 14] patch projection.
        {
            const TensorRef* t0 = m.find("v.patch_embd.weight");
            const TensorRef* t1 = m.find("v.patch_embd.weight.1");
            const int64_t elems = (int64_t) E * kVisionPatchValues;
            // The patch values run contiguously inside each embedding row, so the file may spell the patch axis as
            // one dim or as 14 x 14 x 3; what must hold is that E is the last (slowest) axis and the three patch dims
            // keep their channel-major order — a channel-fast {3,14,14,E} reorders every row's values and would embed
            // silently wrong, so it is refused here rather than summed.
            auto spelled = [](const TensorRef* t) {
                const std::vector<int64_t>& ne = t->ne;
                return (ne.size() == 2 && ne[0] == kVisionPatchValues) ||
                       (ne.size() == 4 && ne[0] == kVisionPatch && ne[1] == kVisionPatch && ne[2] == 3);
            };
            if (!t0 || t0->elems() != elems || t0->ne.back() != E || !spelled(t0) ||
                !t1 || t1->elems() != elems || t1->ne.back() != E || !spelled(t1)) {
                e = "missing or mismatched v.patch_embd.weight(.1)";
                return false;
            }
            std::vector<float> v0, v1;
            if (!to_f32_host(t0, v0, e, "v.patch_embd.weight") || !to_f32_host(t1, v1, e, "v.patch_embd.weight.1"))
                return false;
            for (int64_t i = 0; i < elems; ++i) v0[(size_t) i] += v1[(size_t) i];
            wpatch = upload_vec(v0);
        }
        bpatch = f32("v.patch_embd.bias", E);
        postw = f32("v.post_ln.weight", E);

        // Permute mm.patch_merger.weight [proj, C=1024, ky=2, kx=2] -> [proj, ky=2, kx=2, C=1024]
        // so contiguous (ky, kx, c) blocks from patch order multiply directly.
        {
            const TensorRef* tds = m.find("mm.patch_merger.weight");
            const int64_t elems = (int64_t) proj * 4 * E;
            // The permute below indexes raw[((o * E + c) * 2 + ky) * 2 + kx], so the file must store kx fastest,
            // then ky, then C: ne == {2, 2, E, proj}.
            if (!tds || tds->elems() != elems || tds->ne.size() != 4 || tds->ne[0] != 2 || tds->ne[1] != 2 || tds->ne[2] != E) {
                e = "missing or mismatched mm.patch_merger.weight";
                return false;
            }
            std::vector<float> raw, perm((size_t) elems);
            if (!to_f32_host(tds, raw, e, "mm.patch_merger.weight")) return false;
            for (int o = 0; o < proj; ++o)
                for (int c = 0; c < E; ++c)
                    for (int ky = 0; ky < 2; ++ky)
                        for (int kx = 0; kx < 2; ++kx)
                            perm[((size_t) o * 4 + ky * 2 + kx) * E + c] =
                                raw[(((size_t) o * E + c) * 2 + ky) * 2 + kx];
            wds = upload_vec(perm);
        }
        bds = f32("mm.patch_merger.bias", proj);
        wfc = bf("mm.model.fc.weight", (int64_t) proj * proj, proj);
        mnorm_w = f32("mm.post_norm.weight", proj);
        mnorm_b = f32("mm.post_norm.bias", proj);
        mgate = bf("mm.gate.weight", (int64_t) ctx_dim * proj, proj);
        mup = bf("mm.up.weight", (int64_t) ctx_dim * proj, proj);
        mdown = bf("mm.down.weight", (int64_t) proj * ctx_dim, ctx_dim);
        if (!wpatch || !bpatch || !postw || !wds || !bds || !wfc || !mnorm_w || !mnorm_b || !mgate || !mup || !mdown)
            return false;

        L.assign(layers, {});
        for (int i = 0; i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            Layer& ly = L[i];
            ly.ln1 = f32((p + "ln1.weight").c_str(), E);
            ly.ln2 = f32((p + "ln2.weight").c_str(), E);
            ly.bqkv = f32((p + "attn_qkv.bias").c_str(), QKV);
            ly.qn = f32((p + "attn_q_norm.weight").c_str(), D);
            ly.kn = f32((p + "attn_k_norm.weight").c_str(), D);
            ly.bo = f32((p + "attn_out.bias").c_str(), E);
            ly.bgate = f32((p + "ffn_gate.bias").c_str(), F);
            ly.bup = f32((p + "ffn_up.bias").c_str(), F);
            ly.bdown = f32((p + "ffn_down.bias").c_str(), E);
            ly.wqkv = bf((p + "attn_qkv.weight").c_str(), (int64_t) QKV * E, E);
            ly.wo = bf((p + "attn_out.weight").c_str(), (int64_t) E * E, E);
            ly.wgate = bf((p + "ffn_gate.weight").c_str(), (int64_t) F * E, E);
            ly.wup = bf((p + "ffn_up.weight").c_str(), (int64_t) F * E, E);
            ly.wdown = bf((p + "ffn_down.weight").c_str(), (int64_t) E * F, F);
            if (!ly.ln1 || !ly.ln2 || !ly.bqkv || !ly.qn || !ly.kn || !ly.bo || !ly.bgate || !ly.bup || !ly.bdown ||
                !ly.wqkv || !ly.wo || !ly.wgate || !ly.wup || !ly.wdown)
                return false;
        }
        return true;
    }

    void drop_work() {
        for (void* p : work) cudaFree(p);
        work.clear();
        d_rows = x = g = g2 = q = k = v = ao = S = y = m1 = m2 = dout = nullptr;
        act = mact = mact2 = nullptr;
        cap = ng_cap = 0;
    }

    bool ensure(int n, int ng) {
        if (n <= cap && ng <= ng_cap) return true;
        const int want = std::max(n, cap), want_ng = std::max(ng, ng_cap);
        drop_work();
        const size_t N = want, NG = want_ng, S_rows = std::min<size_t>(N, kAttnChunk);
        const bool ok = alloc(d_rows, N * kVisionPatchValues) && alloc(x, N * E) && alloc(g, N * std::max(QKV, F)) && alloc(g2, N * F) &&
                        alloc(q, N * E) && alloc(k, N * E) && alloc(v, N * E) && alloc(ao, N * E) &&
                        alloc(S, S_rows * N) && alloc(y, N * E) && alloc(act, N * F) &&
                        alloc(m1, NG * (size_t) std::max(proj, ctx_dim)) &&
                        alloc(m2, NG * (size_t) ctx_dim) &&
                        alloc(mact, NG * (size_t) std::max(proj, ctx_dim)) &&
                        alloc(mact2, NG * (size_t) proj) &&
                        alloc(dout, NG * (size_t) proj);
        if (!ok) {
            drop_work();
            return false;
        }
        cap = want;
        ng_cap = want_ng;
        return true;
    }

    size_t work_bytes(int n, int ng) const {
        const size_t N = n, NG = ng, S_rows = std::min<size_t>(N, kAttnChunk);
        return N * (kVisionPatchValues + 6 * E + std::max(QKV, F) + F + S_rows) * sizeof(float) +
               N * F * sizeof(__nv_bfloat16) +
               NG * ((size_t) std::max(proj, ctx_dim) + ctx_dim + proj) * sizeof(float) +
               NG * ((size_t) std::max(proj, ctx_dim) + proj) * sizeof(__nv_bfloat16);
    }
};

uint64_t vision_card_bytes(const basalt::vision::Hparams& hp, int ctx_dim) {
    // The uploaded weights: the dequantized copies the card holds — f32 norms/biases and the patch/merger projections,
    // bf16 products — summed over the encoder's own tensor list; the NVFP4 file bytes are not the footprint. E/F/QKV/D
    // are the encoder's own constants, the same ones its work buffers are priced with.
    const int L = hp.layers, P = hp.proj, M = std::max(1, hp.merge);
    uint64_t b = (uint64_t) L * ((3 * E + QKV + 2 * D + 3 * F) * sizeof(float) +
                                 ((size_t) E * QKV + (size_t) E * E + 3 * (size_t) E * F) * sizeof(__nv_bfloat16));
    b += ((size_t) P * 4 * E + 3 * (size_t) P) * sizeof(float);                    // wds, bds, mnorm_w/b
    b += ((size_t) P * P + 3 * (size_t) P * ctx_dim) * sizeof(__nv_bfloat16);      // wfc, mgate, mup, mdown
    b += ((size_t) E * kVisionPatchValues + 2 * (size_t) E) * sizeof(float);       // wpatch, bpatch, postw
    // The work buffers at the token cap: the largest image the plan allows, merge-squared patches to a token.
    const size_t NG = kVisionMaxTokens, N = NG * (size_t) M * M, S_rows = std::min<size_t>(N, kAttnChunk);
    b += N * (kVisionPatchValues + 6 * E + std::max(QKV, F) + F + S_rows) * sizeof(float) +
         N * F * sizeof(__nv_bfloat16) +
         NG * ((size_t) std::max(P, ctx_dim) + ctx_dim + P) * sizeof(float) +
         NG * ((size_t) std::max(P, ctx_dim) + P) * sizeof(__nv_bfloat16);
    return b;
}

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::width() const { return impl_->proj; }

bool VisionEncoder::init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err) {
    if (!blas.open(err)) return false;
    impl_->blas = blas.impl_->blas;
    if (!impl_->load(mp, err)) {
        if (err.empty()) err = "cannot upload the glm5next projector weights";
        return false;
    }
    return true;
}

bool VisionEncoder::reserve(const VisionPlan& pl, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.n_tokens();
    if (s.ensure(n, ng)) return true;
    err = "no device memory for the glm5next vision encoder work buffers (" +
          std::to_string(s.work_bytes(n, ng) >> 20) + " MiB)";
    return false;
}

bool VisionEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, std::vector<float>& out, std::string& err) {
    Impl& s = *impl_;
    const int n = pl.n_patches(), ng = pl.n_tokens();
    if ((size_t) n * kVisionPatchValues != rows.size()) {
        err = "patch rows do not match the vision plan";
        return false;
    }
    if (!reserve(pl, err)) return false;
    if (basalt::core::device_copy(s.d_rows, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cannot copy image patches to device";
        return false;
    }

    bool ok = s.gemm(CUDA_R_32F, s.d_rows, kVisionPatchValues, s.wpatch, kVisionPatchValues, s.x, E, n, E, kVisionPatchValues);
    k_bias_add<<<blocks((size_t) n * E), 256>>>(s.x, s.bpatch, (size_t) n * E, E);

    const float one = 1.f, zero = 0.f;
    for (int l = 0; l < s.layers && ok; ++l) {
        const Impl::Layer& Ly = s.L[l];
        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln1, s.act, nullptr, E, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wqkv, E, s.g, QKV, n, QKV, E);
        k_qkv_norm_rope<<<(n * H + 7) / 8, 256>>>(s.g, Ly.bqkv, Ly.qn, Ly.kn, s.q, s.k, s.v, n, pl.lw, s.eps, s.theta);

        for (int h = 0; h < H && ok; ++h) {
            for (int q0 = 0; q0 < n && ok; q0 += kAttnChunk) {
                const int qb = std::min(kAttnChunk, n - q0);
                ok &= cublasGemmEx(s.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, qb, D, &one, s.k + h * D, CUDA_R_32F, E,
                                   s.q + (size_t) q0 * E + h * D, CUDA_R_32F, E, &zero, s.S, CUDA_R_32F, n,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
                k_softmax<<<qb, 256>>>(s.S, n, 1.0f / 8.0f);
                ok &= cublasGemmEx(s.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, qb, n, &one, s.v + h * D, CUDA_R_32F, E, s.S,
                                   CUDA_R_32F, n, &zero, s.ao + (size_t) q0 * E + h * D, CUDA_R_32F, E,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
            }
        }
        k_to_bf16<<<blocks((size_t) n * E), 256>>>(s.ao, s.act, (size_t) n * E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wo, E, s.g, E, n, E, E);
        k_residual<<<blocks((size_t) n * E), 256>>>(s.x, s.g, Ly.bo, (size_t) n * E, E);

        k_rmsnorm<<<n, 256>>>(s.x, Ly.ln2, s.act, nullptr, E, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wgate, E, s.g, F, n, F, E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wup, E, s.g2, F, n, F, E);
        k_swiglu_clamped<<<blocks((size_t) n * F), 256>>>(s.g, Ly.bgate, s.g2, Ly.bup, s.act, (size_t) n * F, F, kSwigluLimit);
        ok &= s.gemm(CUDA_R_16BF, s.act, F, Ly.wdown, F, s.g, E, n, E, F);
        k_residual<<<blocks((size_t) n * E), 256>>>(s.x, s.g, Ly.bdown, (size_t) n * E, E);
    }

    // post_layernorm -> 2x2 downsample conv -> merger.proj -> LayerNorm + GELU -> clamped SwiGLU -> merger.down
    k_rmsnorm<<<n, 256>>>(s.x, s.postw, nullptr, s.y, E, s.eps);
    ok &= s.gemm(CUDA_R_32F, s.y, 4 * E, s.wds, 4 * E, s.m1, s.proj, ng, s.proj, 4 * E);
    k_to_bf16_bias<<<blocks((size_t) ng * s.proj), 256>>>(s.m1, s.bds, s.mact2, (size_t) ng * s.proj, s.proj);
    ok &= s.gemm(CUDA_R_16BF, s.mact2, s.proj, s.wfc, s.proj, s.m1, s.proj, ng, s.proj, s.proj);
    k_layernorm_gelu_bf16<<<ng, 256>>>(s.m1, s.mnorm_w, s.mnorm_b, s.mact2, s.proj, kLayerNormEps);
    ok &= s.gemm(CUDA_R_16BF, s.mact2, s.proj, s.mgate, s.proj, s.m1, s.ctx_dim, ng, s.ctx_dim, s.proj);
    ok &= s.gemm(CUDA_R_16BF, s.mact2, s.proj, s.mup, s.proj, s.m2, s.ctx_dim, ng, s.ctx_dim, s.proj);
    k_swiglu_clamped<<<blocks((size_t) ng * s.ctx_dim), 256>>>(s.m1, nullptr, s.m2, nullptr, s.mact,
                                                                (size_t) ng * s.ctx_dim, s.ctx_dim, kSwigluLimit);
    ok &= s.gemm(CUDA_R_16BF, s.mact, s.ctx_dim, s.mdown, s.ctx_dim, s.dout, s.proj, ng, s.proj, s.ctx_dim);

    out.resize((size_t) ng * s.proj);
    const cudaError_t ce = basalt::core::device_copy(out.data(), s.dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    if (!ok || ce != cudaSuccess) {
        err = ok ? std::string("glm5next vision encode failed: ") + cudaGetErrorString(ce) : "a vision product failed";
        return false;
    }
    return true;
}

}  // namespace basalt::models::glm5next
