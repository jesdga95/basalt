// DeepSeek-V4.1 vision encoder on one CUDA device. Weights stay bf16 as stored; the residual stream, attention scores
// and aligner output are fp32; the inputs of the products are bf16. Attention runs one head at a time as two products
// around a row softmax. The graph follows llama.cpp's mtmd deepseek4v encoder (MIT).
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/models/deepseek41/vision.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace basalt::models::deepseek41 {

namespace {

constexpr int E = 1024, F = 2816, H = 16, D = 64, QKV = 3 * E, MERGED = 9 * E;

__global__ void k_rmsnorm(const float* x, const float* w, __nv_bfloat16* ob, float* of, float eps) {
    __shared__ float red[8];
    const float* r = x + (size_t) blockIdx.x * E;
    float s = 0.f;
    for (int i = threadIdx.x; i < E; i += 256) s += r[i] * r[i];
    for (int m = 16; m; m >>= 1) s += __shfl_xor_sync(0xffffffffu, s, m);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < 8; ++i) t += red[i];
    const float inv = rsqrtf(t / E + eps);
    for (int i = threadIdx.x; i < E; i += 256) {
        const float v = r[i] * inv * w[i];
        if (ob) ob[(size_t) blockIdx.x * E + i] = __float2bfloat16(v);
        if (of) of[(size_t) blockIdx.x * E + i] = v;
    }
}

// g [n][3072] + bias -> q, k (rotated), v; all [n][1024] fp32. Pair p of a head turns (x[p], x[p + 32]); pairs 0..15
// use the patch row, 16..31 the patch column, each with frequencies 10000^(-e/16).
__global__ void k_qkv(const float* g, const float* bias, float* q, float* k, float* v, int n, int gx) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) n * E) return;
    const int t = (int) (idx / E), c = (int) (idx % E);
    const int h = c / D, p = c % D;
    const float* row = g + (size_t) t * QKV;
    v[idx] = row[2 * E + c] + bias[2 * E + c];
    if (p >= 32) return;
    const int e = p & 15;
    const float pos = (float) (p < 16 ? t / gx : t % gx);
    const float theta = pos * powf(10000.f, -(float) e / 16.f);
    float sn, cs;
    sincosf(theta, &sn, &cs);
    for (int which = 0; which < 2; ++which) {
        const int base = which * E + h * D;
        const float x0 = row[base + p] + bias[base + p], x1 = row[base + p + 32] + bias[base + p + 32];
        float* o = (which ? k : q) + (size_t) t * E + h * D;
        o[p] = x0 * cs - x1 * sn;
        o[p + 32] = x0 * sn + x1 * cs;
    }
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

// x[t][c] += g[t][c] (+ bias[c])
__global__ void k_residual(float* x, const float* g, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += g[i] + (bias ? bias[i % cols] : 0.f);
}

__global__ void k_bias_add(float* x, const float* bias, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += bias[i % cols];
}

__global__ void k_swiglu(const float* gate, const float* up, __nv_bfloat16* y, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = gate[i];
        y[i] = __float2bfloat16(a / (1.f + __expf(-a)) * up[i]);
    }
}

// merged row (oy, ox), column c * 9 + ky * 3 + kx = the ViT output of patch (oy*3 + ky, ox*3 + kx), zero past the grid
__global__ void k_merge(const float* y, __nv_bfloat16* out, int gx, int gy, int lw, int lh) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) lw * lh * MERGED) return;
    const int col = (int) (i % MERGED);
    const size_t row = i / MERGED;
    const int oy = (int) (row / lw), ox = (int) (row % lw);
    const int c = col / 9, ky = (col % 9) / 3, kx = col % 3;
    const int py = oy * 3 + ky, px = ox * 3 + kx;
    out[i] = __float2bfloat16(py < gy && px < gx ? y[((size_t) py * gx + px) * E + c] : 0.f);
}

// h = bf16(gelu_erf(g + bias))
__global__ void k_gelu(const float* g, const float* bias, __nv_bfloat16* y, size_t n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = g[i] + bias[i % cols];
        y[i] = __float2bfloat16(0.5f * a * (1.f + erff(a * 0.70710678118654752f)));
    }
}

// block rows: START, then lh rows of (lw merged rows, NEWLINE), END
__global__ void k_assemble(const float* aligned, const float* start, const float* end, const float* nl, float* out,
                           int lw, int lh, int width) {
    const int r = blockIdx.x;
    const float* src;
    if (r == 0) src = start;
    else if (r == lh * (lw + 1) + 1) src = end;
    else {
        const int j = r - 1, row = j / (lw + 1), col = j % (lw + 1);
        src = col == lw ? nl : aligned + ((size_t) row * lw + col) * width;
    }
    for (int i = threadIdx.x; i < width; i += blockDim.x) out[(size_t) r * width + i] = src[i];
}

}  // namespace

struct VisionEncoder::Impl {
    static constexpr size_t kAlign = 256;
    static size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

    int layers = 0, proj = 0, cap = 0, ng_cap = 0, tok_cap = 0;
    float eps = 1e-6f;
    int device = -1;
    cublasHandle_t blas = nullptr;   // borrowed from the VisionBlas
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    struct LayerOff {
        size_t ln1, ln2, bqkv, bo, wqkv, wo, wgate, wup, wdown;
    };
    struct Layer {
        float *ln1, *ln2, *bqkv, *bo;
        __nv_bfloat16 *wqkv, *wo, *wgate, *wup, *wdown;
    };
    std::vector<LayerOff> LO;
    std::vector<Layer> L;
    uint8_t* host_image = nullptr;
    bool host_pinned = false;
    WeightTestMode weight_test_mode = WeightTestMode::Normal;
    bool layerwise = false;
    size_t o_layers = 0, layer_bytes = 0, wbytes = 0;
    uint8_t* d_weights = nullptr;
    size_t d_weight_bytes = 0;
    float *wpatch = nullptr, *bpatch = nullptr, *postw = nullptr, *b1 = nullptr, *b2 = nullptr, *start = nullptr, *endv = nullptr, *nl = nullptr;
    __nv_bfloat16 *w1 = nullptr, *w2 = nullptr;
    std::vector<void*> work;
    float *d_rows = nullptr, *x = nullptr, *g = nullptr, *g2 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *ao = nullptr, *S = nullptr,
          *y = nullptr, *aout = nullptr, *dout = nullptr;
    __nv_bfloat16 *act = nullptr, *mrg = nullptr, *h1 = nullptr;
    std::string err;

    ~Impl() {
        const basalt::core::OnDevice on(device);
        if (device >= 0 && !on.ok()) {
            (void) cudaGetLastError();
            basalt::log::error("basalt deepseek41", "cannot select CUDA%d to destroy image encoder", device);
            if (host_image && !host_pinned) std::free(host_image);
            host_image = nullptr;
            return;
        }
        if (stream) (void) cudaStreamSynchronize(stream);
        if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        release_weights();
        drop_work();
        destroy_streams();
    }

    void release_host_image() {
        if (!host_image) return;
        if (host_pinned) (void) cudaFreeHost(host_image);
        else std::free(host_image);
        host_image = nullptr;
        host_pinned = false;
    }

    void release_weights() {
        if (d_weights) {
            (void) cudaFree(d_weights);
            d_weights = nullptr;
        }
        d_weight_bytes = 0;
        release_host_image();
        L.clear();
        LO.clear();
        layerwise = false;
        o_layers = layer_bytes = wbytes = 0;
        wpatch = bpatch = postw = b1 = b2 = start = endv = nl = nullptr;
        w1 = w2 = nullptr;
    }

    void destroy_streams() {
        if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
        if (copy_stream) { (void) cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        for (cudaEvent_t* ev : {&copied[0], &copied[1], &done[0], &done[1]})
            if (*ev) { (void) cudaEventDestroy(*ev); *ev = nullptr; }
    }

    bool ensure_streams(std::string& e) {
        if (stream && copy_stream) return true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) != cudaSuccess) {
            destroy_streams();
            (void) cudaGetLastError();
            e = "cannot create the image encoder's streams";
            return false;
        }
        return true;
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

    // Y[M][N] = X[M][K] . W[N][K]^T with arbitrary row strides
    bool gemm(cudaDataType ta, const void* X, int ldx, const void* W, int ldw, float* Y, int ldy, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        return cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, ta, ldw, X, ta, ldx, &zero, Y, CUDA_R_32F, ldy,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
    }

    bool load(const basalt::vision::Mmproj& m, std::string& e) {
        using basalt::vision::TensorRef;
        if (device >= 0) {
            const basalt::core::OnDevice prev_on(device);
            if (!prev_on.ok()) {
                (void) cudaGetLastError();
                e = "cannot select the image encoder's previous CUDA device";
                return false;
            }
            if (stream) (void) cudaStreamSynchronize(stream);
            if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
            release_weights();
            drop_work();
            destroy_streams();
            device = -1;
        } else {
            release_weights();
            drop_work();
        }
        const auto& hp = m.hp();
        if (hp.embd != E || hp.heads != H || hp.ffn != F || hp.patch != kVisionPatch || hp.merge != 3 || hp.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "cannot query the image encoder's CUDA device";
            return false;
        }
        device = cur_dev;
        layers = hp.layers;
        proj = hp.proj;
        eps = hp.eps;

        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        const size_t o_wpatch = take((size_t) E * kVisionPatchValues * sizeof(float));
        const size_t o_bpatch = take((size_t) E * sizeof(float));
        const size_t o_postw = take((size_t) E * sizeof(float));
        const size_t o_w1 = take((size_t) MERGED * proj * sizeof(__nv_bfloat16));
        const size_t o_b1 = take((size_t) proj * sizeof(float));
        const size_t o_w2 = take((size_t) proj * proj * sizeof(__nv_bfloat16));
        const size_t o_b2 = take((size_t) proj * sizeof(float));
        const size_t o_start = take((size_t) proj * sizeof(float));
        const size_t o_endv = take((size_t) proj * sizeof(float));
        const size_t o_nl = take((size_t) proj * sizeof(float));
        o_layers = cur;
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1 = take((size_t) E * sizeof(float));
            y.ln2 = take((size_t) E * sizeof(float));
            y.bqkv = take((size_t) QKV * sizeof(float));
            y.bo = take((size_t) E * sizeof(float));
            y.wqkv = take((size_t) QKV * E * sizeof(__nv_bfloat16));
            y.wo = take((size_t) E * E * sizeof(__nv_bfloat16));
            y.wgate = take((size_t) F * E * sizeof(__nv_bfloat16));
            y.wup = take((size_t) F * E * sizeof(__nv_bfloat16));
            y.wdown = take((size_t) E * F * sizeof(__nv_bfloat16));
        }
        layer_bytes = (cur - o_layers) / (size_t) layers;
        wbytes = cur;

        // The room calculation budgets two device layers even when pinning fails. Pageable transfers can
        // block the host, but still use the same copy stream and slot fences.
        layerwise = layers > 2 && weight_test_mode != WeightTestMode::Resident;
        if (layerwise) {
            void* hbuf = nullptr;
            const cudaError_t pin_err = weight_test_mode == WeightTestMode::Pageable
                                            ? cudaErrorMemoryAllocation
                                            : cudaHostAlloc(&hbuf, wbytes, cudaHostAllocDefault);
            if (pin_err == cudaSuccess) {
                host_image = static_cast<uint8_t*>(hbuf);
                host_pinned = true;
            } else {
                (void) cudaGetLastError();
                basalt::log::warn("basalt deepseek41",
                                  "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                                  (double) wbytes / 1048576.0, cudaGetErrorString(pin_err));
                host_image = static_cast<uint8_t*>(std::malloc(wbytes));
                host_pinned = false;
            }
        } else {
            host_image = static_cast<uint8_t*>(std::malloc(wbytes));
            host_pinned = false;
        }
        if (!host_image) {
            e = "out of host memory for the image encoder weights";
            release_weights();
            return false;
        }
        std::memset(host_image, 0, wbytes);

        auto copy_t = [&](size_t off, const std::string& n, uint32_t type, int64_t elems, size_t esize) -> bool {
            const TensorRef* t = m.need(n, type, elems, e);
            if (!t) return false;
            std::memcpy(host_image + off, t->data, (size_t) elems * esize);
            return true;
        };
        auto f32 = [&](size_t off, const std::string& n, int64_t elems) { return copy_t(off, n, 0, elems, 4); };
        auto bf = [&](size_t off, const std::string& n, int64_t elems) { return copy_t(off, n, 30, elems, 2); };

        bool ok = f32(o_wpatch, "v.patch_embd.weight", (int64_t) E * kVisionPatchValues) &&
                  f32(o_bpatch, "v.patch_embd.bias", E) &&
                  f32(o_postw, "v.post_ln.weight", E) &&
                  bf(o_w1, "mm.1.weight", (int64_t) MERGED * proj) &&
                  f32(o_b1, "mm.1.bias", proj) &&
                  bf(o_w2, "mm.2.weight", (int64_t) proj * proj) &&
                  f32(o_b2, "mm.2.bias", proj) &&
                  f32(o_start, "v.token_embd.img_start", proj) &&
                  f32(o_endv, "v.token_embd.img_end", proj) &&
                  f32(o_nl, "v.image_newline", proj);
        for (int i = 0; ok && i < layers; ++i) {
            const std::string p = "v.blk." + std::to_string(i) + ".";
            const LayerOff& y = LO[i];
            ok = f32(y.ln1, p + "ln1.weight", E) &&
                 f32(y.ln2, p + "ln2.weight", E) &&
                 f32(y.bqkv, p + "attn_qkv.bias", QKV) &&
                 f32(y.bo, p + "attn_out.bias", E) &&
                 bf(y.wqkv, p + "attn_qkv.weight", (int64_t) QKV * E) &&
                 bf(y.wo, p + "attn_out.weight", (int64_t) E * E) &&
                 bf(y.wgate, p + "ffn_gate.weight", (int64_t) F * E) &&
                 bf(y.wup, p + "ffn_up.weight", (int64_t) F * E) &&
                 bf(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        }
        if (!ok) {
            release_weights();
            return false;
        }
        if (!ensure_streams(e)) {
            release_weights();
            return false;
        }

        const size_t dev_bytes = layerwise ? (o_layers + 2 * layer_bytes) : wbytes;
        void* dbuf = nullptr;
        if (cudaMalloc(&dbuf, dev_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release_weights();
            return false;
        }
        d_weights = static_cast<uint8_t*>(dbuf);
        d_weight_bytes = dev_bytes;

        const size_t upload_bytes = layerwise ? o_layers : wbytes;
        if (cudaMemcpyAsync(d_weights, host_image, upload_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            (void) cudaGetLastError();
            release_weights();
            return false;
        }

        auto at = [&](size_t off) { return d_weights + off; };
        wpatch = (float*) at(o_wpatch);
        bpatch = (float*) at(o_bpatch);
        postw = (float*) at(o_postw);
        w1 = (__nv_bfloat16*) at(o_w1);
        b1 = (float*) at(o_b1);
        w2 = (__nv_bfloat16*) at(o_w2);
        b2 = (float*) at(o_b2);
        start = (float*) at(o_start);
        endv = (float*) at(o_endv);
        nl = (float*) at(o_nl);
        L.resize(layerwise ? 2 : layers);
        for (int i = 0; i < (int) L.size(); ++i) {
            LayerOff o = LO[layerwise ? 0 : i];
            if (layerwise) {
                for (size_t* f : {&o.ln1, &o.ln2, &o.bqkv, &o.bo, &o.wqkv, &o.wo, &o.wgate, &o.wup, &o.wdown})
                    *f += (size_t) i * layer_bytes;
            }
            Layer& y = L[i];
            y.ln1 = (float*) at(o.ln1);
            y.ln2 = (float*) at(o.ln2);
            y.bqkv = (float*) at(o.bqkv);
            y.bo = (float*) at(o.bo);
            y.wqkv = (__nv_bfloat16*) at(o.wqkv);
            y.wo = (__nv_bfloat16*) at(o.wo);
            y.wgate = (__nv_bfloat16*) at(o.wgate);
            y.wup = (__nv_bfloat16*) at(o.wup);
            y.wdown = (__nv_bfloat16*) at(o.wdown);
        }
        if (!layerwise) release_host_image();
        return true;
    }

    void drop_work() {
        for (void* p : work) cudaFree(p);
        work.clear();
        d_rows = x = g = g2 = q = k = v = ao = S = y = aout = dout = nullptr;
        act = mrg = h1 = nullptr;
        cap = ng_cap = tok_cap = 0;
    }

    // Grows the work buffers to hold n patches, ng merged cells and ntok block rows; on failure none are held, so a retry
    // after the caller made room allocates them all again.
    bool ensure(int n, int ng, int ntok) {
        if (n <= cap && ng <= ng_cap && ntok <= tok_cap) return true;
        const int want = std::max(n, cap), want_ng = std::max(ng, ng_cap), want_tok = std::max(ntok, tok_cap);
        drop_work();
        const size_t N = want;
        const bool ok = alloc(d_rows, N * kVisionPatchValues) && alloc(x, N * E) && alloc(g, N * QKV) && alloc(g2, N * F) &&
                        alloc(q, N * E) && alloc(k, N * E) && alloc(v, N * E) && alloc(ao, N * E) && alloc(S, N * N) &&
                        alloc(y, N * E) && alloc(act, N * F) && alloc(aout, (size_t) want_ng * proj) &&
                        alloc(mrg, (size_t) want_ng * MERGED) && alloc(h1, (size_t) want_ng * proj) &&
                        alloc(dout, (size_t) want_tok * proj);
        if (!ok) {
            drop_work();
            return false;
        }
        cap = want;
        ng_cap = want_ng;
        tok_cap = want_tok;
        return true;
    }

    // The bytes ensure(n, ng, ntok) holds.
    size_t work_bytes(int n, int ng, int ntok) const {
        const size_t N = n;
        return N * kVisionPatchValues * sizeof(float) + N * (6 * E + QKV + F + N) * sizeof(float) + N * F * sizeof(__nv_bfloat16) +
               (size_t) ng * proj * sizeof(float) + (size_t) ng * (MERGED + proj) * sizeof(__nv_bfloat16) +
               (size_t) ntok * proj * sizeof(float);
    }
};

VisionEncoder::VisionEncoder() : impl_(new Impl) {}
VisionEncoder::~VisionEncoder() = default;
int VisionEncoder::width() const { return impl_->proj; }
bool VisionEncoder::layers_streamed() const { return impl_->layerwise; }
size_t VisionEncoder::device_weight_bytes() const { return impl_->d_weight_bytes; }
void VisionEncoder::set_weight_test_mode(WeightTestMode mode) { impl_->weight_test_mode = mode; }

struct VisionBlas::Impl {
    cublasHandle_t blas = nullptr;
    ~Impl() {
        if (blas) cublasDestroy(blas);
    }
};

VisionBlas::VisionBlas() : impl_(new Impl) {}
VisionBlas::~VisionBlas() = default;

bool VisionBlas::open(std::string& err) {
    if (impl_->blas) return true;
    if (cublasCreate(&impl_->blas) != CUBLAS_STATUS_SUCCESS) {
        impl_->blas = nullptr;
        err = "cannot create the product handle";
        return false;
    }
    // the first product of each kind loads its kernels; the encoder runs an fp32 and a bf16 kind
    constexpr int n = 64;
    void* buf = nullptr;
    bool ok = cudaMalloc(&buf, 3 * (size_t) n * n * sizeof(float)) == cudaSuccess;
    if (ok) {
        float* a = (float*) buf;
        float* b = a + n * n;
        float* c = b + n * n;
        cudaMemset(buf, 0, 3 * (size_t) n * n * sizeof(float));
        const float one = 1.f, zero = 0.f;
        ok = cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_32F, n, b, CUDA_R_32F, n, &zero, c,
                          CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cublasGemmEx(impl_->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, n, &one, a, CUDA_R_16BF, n, b, CUDA_R_16BF, n, &zero, c,
                          CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS &&
             cudaStreamSynchronize(nullptr) == cudaSuccess;
        cudaFree(buf);
    }
    if (!ok) {
        cublasDestroy(impl_->blas);
        impl_->blas = nullptr;
        err = "cannot run the first products of the image encoder";
    }
    return ok;
}

bool VisionEncoder::init(const basalt::vision::Mmproj& mp, VisionBlas& blas, std::string& err) {
    if (!blas.open(err)) return false;
    impl_->blas = blas.impl_->blas;
    if (!impl_->load(mp, err)) {
        if (err.empty()) err = "cannot upload the projector weights";
        return false;
    }
    return true;
}

bool VisionEncoder::reserve(const VisionPlan& pl, std::string& err) {
    Impl& s = *impl_;
    if (!s.d_weights) {
        err = "image encoder is not initialized";
        return false;
    }
    const basalt::core::OnDevice on(s.device);
    if (!on.ok()) {
        (void) cudaGetLastError();
        err = "cannot select the image encoder's CUDA device";
        return false;
    }
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if (s.ensure(n, ng, ntok)) return true;
    err = "no device memory for the image encoder's work buffers (" + std::to_string(s.work_bytes(n, ng, ntok) >> 20) + " MiB)";
    return false;
}

static int blocks(size_t n) { return (int) ((n + 255) / 256); }

bool VisionEncoder::encode(const std::vector<float>& rows, const VisionPlan& pl, std::vector<float>& out, std::string& err) {
    Impl& s = *impl_;
    if (!s.d_weights || !s.blas || !s.stream) {
        err = "image encoder is not initialized";
        return false;
    }
    const int n = pl.n_patches(), ng = pl.lw * pl.lh, ntok = pl.n_tokens();
    if ((size_t) n * kVisionPatchValues != rows.size()) {
        err = "patch rows do not match the plan";
        return false;
    }
    if (!reserve(pl, err)) return false;
    const basalt::core::OnDevice on(s.device);
    if (!on.ok()) {
        (void) cudaGetLastError();
        err = "cannot select the image encoder's CUDA device";
        return false;
    }
    struct EncodeGuard {
        Impl& s;
        bool stream_bound = false;
        bool ok = false;
        ~EncodeGuard() {
            if (!ok) {
                if (s.stream) (void) cudaStreamSynchronize(s.stream);
                if (s.copy_stream) (void) cudaStreamSynchronize(s.copy_stream);
                (void) cudaGetLastError();
            }
            if (stream_bound && s.blas) (void) cublasSetStream(s.blas, nullptr);
        }
    } guard{s};
    if (cublasSetStream(s.blas, s.stream) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot bind the image encoder's product stream";
        return false;
    }
    guard.stream_bound = true;
    const cudaError_t copy_err = cudaMemcpyAsync(s.d_rows, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, s.stream);
    if (copy_err != cudaSuccess) {
        err = std::string("encode failed: ") + cudaGetErrorString(copy_err);
        return false;
    }
    // patch embedding (fp32 product) + bias
    bool ok = s.gemm(CUDA_R_32F, s.d_rows, kVisionPatchValues, s.wpatch, kVisionPatchValues, s.x, E, n, E, kVisionPatchValues);
    k_bias_add<<<blocks((size_t) n * E), 256, 0, s.stream>>>(s.x, s.bpatch, (size_t) n * E, E);
    auto issue = [&](int l) -> bool {
        const int sl = l & 1;
        return cudaStreamWaitEvent(s.copy_stream, s.done[sl], 0) == cudaSuccess &&
               cudaMemcpyAsync(s.d_weights + s.o_layers + (size_t) sl * s.layer_bytes,
                               s.host_image + s.o_layers + (size_t) l * s.layer_bytes, s.layer_bytes,
                               cudaMemcpyHostToDevice, s.copy_stream) == cudaSuccess &&
               cudaEventRecord(s.copied[sl], s.copy_stream) == cudaSuccess;
    };
    if (s.layerwise)
        for (int l = 0; l < std::min(s.layers, 2) && ok; ++l)
            ok &= issue(l);
    for (int l = 0; l < s.layers && ok; ++l) {
        basalt::core::progress_beat();
        if (s.layerwise && cudaStreamWaitEvent(s.stream, s.copied[l & 1], 0) != cudaSuccess) {
            ok = false;
            break;
        }
        const Impl::Layer& Ly = s.L[s.layerwise ? (l & 1) : l];
        k_rmsnorm<<<n, 256, 0, s.stream>>>(s.x, Ly.ln1, s.act, nullptr, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wqkv, E, s.g, QKV, n, QKV, E);
        k_qkv<<<blocks((size_t) n * E), 256, 0, s.stream>>>(s.g, Ly.bqkv, s.q, s.k, s.v, n, pl.gx);
        const float one = 1.f, zero = 0.f;
        for (int h = 0; h < H && ok; ++h) {
            // scores S[i][j] = q_i . k_j, row softmax, then out_i = sum_j S[i][j] v_j (column-major views of row-major data)
            ok &= cublasGemmEx(s.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, n, D, &one, s.k + h * D, CUDA_R_32F, E, s.q + h * D, CUDA_R_32F, E,
                               &zero, s.S, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
            k_softmax<<<n, 256, 0, s.stream>>>(s.S, n, 1.0f / 8.0f);
            ok &= cublasGemmEx(s.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, n, n, &one, s.v + h * D, CUDA_R_32F, E, s.S, CUDA_R_32F, n, &zero,
                               s.ao + h * D, CUDA_R_32F, E, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS;
        }
        k_to_bf16<<<blocks((size_t) n * E), 256, 0, s.stream>>>(s.ao, s.act, (size_t) n * E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wo, E, s.g, E, n, E, E);
        k_residual<<<blocks((size_t) n * E), 256, 0, s.stream>>>(s.x, s.g, Ly.bo, (size_t) n * E, E);
        k_rmsnorm<<<n, 256, 0, s.stream>>>(s.x, Ly.ln2, s.act, nullptr, s.eps);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wgate, E, s.g, F, n, F, E);
        ok &= s.gemm(CUDA_R_16BF, s.act, E, Ly.wup, E, s.g2, F, n, F, E);
        k_swiglu<<<blocks((size_t) n * F), 256, 0, s.stream>>>(s.g, s.g2, s.act, (size_t) n * F);
        ok &= s.gemm(CUDA_R_16BF, s.act, F, Ly.wdown, F, s.g, E, n, E, F);
        k_residual<<<blocks((size_t) n * E), 256, 0, s.stream>>>(s.x, s.g, nullptr, (size_t) n * E, E);
        if (s.layerwise) {
            if (cudaEventRecord(s.done[l & 1], s.stream) != cudaSuccess) ok = false;
            if (ok && l + 2 < s.layers && !issue(l + 2)) ok = false;
        }
    }
    if (!ok) {
        err = "a product or layer copy failed";
        return false;
    }
    k_rmsnorm<<<n, 256, 0, s.stream>>>(s.x, s.postw, nullptr, s.y, s.eps);
    k_merge<<<blocks((size_t) ng * MERGED), 256, 0, s.stream>>>(s.y, s.mrg, pl.gx, pl.gy, pl.lw, pl.lh);
    ok &= s.gemm(CUDA_R_16BF, s.mrg, MERGED, s.w1, MERGED, s.aout, s.proj, ng, s.proj, MERGED);
    k_gelu<<<blocks((size_t) ng * s.proj), 256, 0, s.stream>>>(s.aout, s.b1, s.h1, (size_t) ng * s.proj, s.proj);
    ok &= s.gemm(CUDA_R_16BF, s.h1, s.proj, s.w2, s.proj, s.aout, s.proj, ng, s.proj, s.proj);
    k_bias_add<<<blocks((size_t) ng * s.proj), 256, 0, s.stream>>>(s.aout, s.b2, (size_t) ng * s.proj, s.proj);
    k_assemble<<<ntok, 256, 0, s.stream>>>(s.aout, s.start, s.endv, s.nl, s.dout, pl.lw, pl.lh, s.proj);
    out.resize((size_t) ntok * s.proj);
    cudaError_t ce = cudaMemcpyAsync(out.data(), s.dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost, s.stream);
    if (ce == cudaSuccess) ce = cudaStreamSynchronize(s.stream);
    if (ce == cudaSuccess) ce = cudaGetLastError();
    if (!ok || ce != cudaSuccess) {
        err = ok ? std::string("encode failed: ") + cudaGetErrorString(ce) : "a product failed";
        return false;
    }
    guard.ok = true;
    return true;
}

}  // namespace basalt::models::deepseek41
