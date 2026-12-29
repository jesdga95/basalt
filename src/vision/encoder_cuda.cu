// src/vision/encoder_cuda.cu - see basalt/vision/encoder_cuda.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"
#include "basalt/vision/encoder_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "basalt/vision/preprocess.hpp"
#include "encoder_weights.hpp"
#include "hy4_weights.hpp"
#include "vision_kernels.cuh"

namespace basalt::vision {

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) { fail(std::string(#x) + ": " + cudaGetErrorString(e_)); return false; } \
    } while (0)
#define CB(x)                                                                                    \
    do {                                                                                         \
        cublasStatus_t s_ = (x);                                                                 \
        if (s_ != CUBLAS_STATUS_SUCCESS) { fail(std::string(#x) + " failed: " + std::to_string((int) s_)); return false; } \
    } while (0)

namespace {
__global__ void probe_kernel(int*) {}
}  // namespace

bool probe_device(std::string& err) {
    probe_kernel<<<1, 1>>>(nullptr);
    const cudaError_t launched = cudaGetLastError();     // a cubin this card lacks is reported by the launch
    const cudaError_t e = launched == cudaSuccess ? cudaDeviceSynchronize() : launched;
    if (e != cudaSuccess) {
        err = cudaGetErrorString(e);
        (void) cudaGetLastError();                       // leave the error state clean for whatever tries next
        return false;
    }
    return true;
}

void* current_context() {
    // the runtime makes its context current on first use; the driver's own call through the runtime's entry
    // points, so nothing links the driver library
    if (cudaFree(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* fn = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
    const cudaError_t e = cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &fn, 12000, cudaEnableDefault, &q);
#else
    const cudaError_t e = cudaGetDriverEntryPoint("cuCtxGetCurrent", &fn, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || fn == nullptr || q != cudaDriverEntryPointSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    void* ctx = nullptr;
    return reinterpret_cast<int (*)(void**)>(fn)(&ctx) == 0 ? ctx : nullptr;
}

namespace {
constexpr int H = 16;   // heads, every tower

constexpr size_t kAlign = 256;
// the product library's scratch: a fixed size, so the algorithm choice never depends on where the arena sits
constexpr size_t kBlasWorkspace = 32u << 20;
// merged rows of room beyond a picture's tokens for the newline rows of its lines (a picture 200 times as wide as it is tall
// at most, 4096 merged tokens: 905 lines)
constexpr size_t kNewlineRows = 1024;
// rows of one product of the class-token tower: its work buffers hold a chunk of rows, not the whole sequence
constexpr int kChunkRows = 8192;
// rows of one product of the 1152-wide Qwen/Hy4 towers (multiple of 4 patches per merged token)
constexpr int kQwenChunkRows = 2048;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

}  // namespace

struct CudaEncoder::Impl {
    // byte offsets of the tensors inside the weight image (host copy and device region share the layout)
    struct LayerOff {
        size_t ln1w, ln1b, ln2w, ln2b, bqkv, bo, bup, bdown, wqkv, wo, wup, wdown, ls1, ls2, apost, fpost, qn, kn;
    };
    struct Layer {
        float *ln1w, *ln1b, *ln2w, *ln2b, *bqkv, *bo, *bup, *bdown, *ls1, *ls2, *apost, *fpost, *qn, *kn;
        __nv_bfloat16 *wqkv, *wo, *wup, *wdown;
    };
    int layers = 0, proj = 0, nmax = 0;
    float eps = 1e-6f;
    // the tower's width, MLP width, head width and its padded row in q, k and v, and the values of a patch row
    int E = 1152, F = 4304, D = 72, DP = 80, PV = 768;
    // A SigLIP2-derived tower (projector hy_v4_flash): one patch tap, an edge x edge position table resampled per grid, no rotation,
    // an RMS norm then a 2x2 merge product with an erf GELU, and a newline row after each merged row
    bool hy4 = false;
    int edge = 48;
    // The class-token tower (a file with v.class_embd): 20-pixel patches of a picture on whole cells of patch x merge pixels (the
    // encoder pads and normalises it), a class token in front, a pre-norm, 2D rotary positions on interleaved pairs, layer
    // scale, no post-norm, and the merged rows through two products without bias
    bool cls = false;
    int patch = 16;
    PixelNorm norm{};
    // The pooled tower (a file with mm.input_projection.weight): a picture on whole cells of k x k patches, column and row
    // position tables, RMS norms around attention and a gated MLP, q, k and v normed per head, 2D rotary positions, each cell
    // pooled to one row, standardised, then one product into the text model's width. Its layers stay in page-locked RAM and
    // stream through two device slots, each copied in while the layer before it runs: the region holds the weights before the
    // layers, two layers and the work buffers
    bool pool = false;
    bool streamable = false;   // staging can use either resident weights or two streamed slots
    bool layerwise = false;    // the current attachment selected the streamed layout
    size_t o_layers = 0, layer_bytes = 0;      // the layers' first byte in the image, one layer's bytes
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};  // a slot's layer is in; the layer in a slot is spent
    int K = 2;             // patches a merged (pooled) token's side
    int tables = 0;        // rows of each position table
    float theta = 0.f;     // the rotary base
    size_t o_stdb = 0, o_stds = 0;
    float *stdb = nullptr, *stds = nullptr;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    int device = -1;
    std::string err;
    // weight image
    std::shared_ptr<uint8_t> image_owner;
    uint8_t* image = nullptr;
    bool image_pinned = false;
    bool fail_pinned_weights = false;   // test hook: the driver refuses page-locked memory
    size_t wbytes = 0;
    size_t o_wpatch = 0, o_wpatch2 = 0, o_bpatch = 0, o_pos = 0, o_postw = 0, o_postb = 0, o_bm0 = 0, o_bm2 = 0, o_wm0 = 0, o_wm2 = 0, o_newline = 0;
    size_t o_wpatch16 = 0, o_cls = 0;
    std::vector<LayerOff> LO;
    // placement
    uint8_t* arena = nullptr;
    size_t arena_size = 0;
    std::vector<Layer> L;
    float *wpatch = nullptr, *wpatch2 = nullptr, *bpatch = nullptr, *pos = nullptr, *postw = nullptr, *postb = nullptr, *bm0 = nullptr, *bm2 = nullptr, *newline = nullptr;
    float* clsrow = nullptr;
    __nv_bfloat16 *wm0 = nullptr, *wm2 = nullptr, *wpatch16 = nullptr;
    // work buffers (nmax patches; the class-token tower's products a chunk of rows at a time); d_patches holds the picture's
    // bytes for the class-token tower
    float *d_patches = nullptr, *x = nullptr, *g = nullptr, *rope = nullptr, *d_out = nullptr;
    __nv_bfloat16* act = nullptr;
    __half *qh = nullptr, *kh = nullptr, *vh = nullptr;

    struct StreamSyncOnFail {
        cudaStream_t s;
        cudaStream_t copy = nullptr;
        bool ok = false;
        ~StreamSyncOnFail() {
            if (!ok) {
                if (s) (void) cudaStreamSynchronize(s);
                if (copy) (void) cudaStreamSynchronize(copy);
                (void) cudaGetLastError();
            }
        }
    };

    void fail(const std::string& s) { err = s; }
    ~Impl() {
        const basalt::core::OnDevice od(device);
        if (device >= 0 && !od.ok()) {
            (void) cudaGetLastError();
            basalt::log::error("basalt vision", "cannot select CUDA%d to destroy an image encoder", device);
            release_image();
            return;
        }
        if (stream) (void) cudaStreamSynchronize(stream);
        if (own) {
            cudaFree(own);
            own = nullptr;
        }
        release_image();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        for (cudaEvent_t ev : {copied[0], copied[1], done[0], done[1]})
            if (ev) cudaEventDestroy(ev);
    }
    size_t streamed_weights() const { return o_layers + 2 * layer_bytes; }
    size_t minimum_weights() const { return (pool || streamable) ? streamed_weights() : wbytes; }
    size_t resident_weights() const { return pool ? streamed_weights() : wbytes; }
    size_t placed_weights() const { return (pool || layerwise) ? streamed_weights() : wbytes; }
    void release_image() {
        if (!image) return;
        image = nullptr;
        image_owner.reset();
        image_pinned = false;
    }
    bool alloc_image(bool pinned, std::string& e) {
        release_image();
        image_owner = allocate_encoder_weights(wbytes, pinned, fail_pinned_weights, image_pinned, e);
        image = image_owner.get();
        return image != nullptr;
    }

    bool share_stage(const Impl& source, std::string& e) {
        if (!source.image || !source.image_owner || source.wbytes == 0) { e = "the source encoder has no staged weights"; return false; }
        if (image || stream || arena) { e = "the destination encoder is already initialized"; return false; }
        layers = source.layers; proj = source.proj; eps = source.eps;
        E = source.E; F = source.F; D = source.D; DP = source.DP; PV = source.PV;
        hy4 = source.hy4; edge = source.edge; cls = source.cls; patch = source.patch; norm = source.norm;
        pool = source.pool; o_layers = source.o_layers; layer_bytes = source.layer_bytes;
        K = source.K; tables = source.tables; theta = source.theta; o_stdb = source.o_stdb; o_stds = source.o_stds;
        wbytes = source.wbytes;
        o_wpatch = source.o_wpatch; o_wpatch2 = source.o_wpatch2; o_bpatch = source.o_bpatch; o_pos = source.o_pos;
        o_postw = source.o_postw; o_postb = source.o_postb; o_bm0 = source.o_bm0; o_bm2 = source.o_bm2;
        o_wm0 = source.o_wm0; o_wm2 = source.o_wm2; o_newline = source.o_newline;
        o_wpatch16 = source.o_wpatch16; o_cls = source.o_cls;
        try {
            LO = source.LO;
        } catch (...) {
            e = "out of memory while sharing staged encoder weights";
            return false;
        }
        image_owner = source.image_owner;
        image = image_owner.get();
        image_pinned = source.image_pinned;
        return true;
    }

    // the work buffers' sizes for `patches` patches, in placement order
    struct Work {
        size_t patches, x, g, act, rope, q, k, v, out, blas;
        size_t total() const { return patches + x + g + act + rope + q + k + v + out + blas; }
    };
    Work work(size_t N) const {
        if (pool) {   // the picture's bytes, the patches' rows, the gate and up products side by side
            const size_t gcols = std::max({(size_t) 3 * E, (size_t) 2 * F}), acols = std::max({(size_t) E, (size_t) F, (size_t) PV});
            return {up(N * (size_t) PV), up(N * E * 4), up(N * gcols * 4), up(N * acols * 2), up(N * 36 * 2 * 4),
                    up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2),
                    up(N / ((size_t) K * K) * (size_t) proj * 4), kBlasWorkspace};
        }
        if (cls) {   // the picture's bytes, the sequence (class token first), a chunk's products
            const size_t T = N + 1, C = std::min<size_t>(T, kChunkRows);
            const size_t gcols = std::max<size_t>({(size_t) 3 * E, (size_t) F, (size_t) 4 * E}), acols = std::max<size_t>(gcols, (size_t) PV);
            return {up(N * (size_t) patch * patch * 3), up(T * E * 4), up(C * gcols * 4), up(C * acols * 2), up(T * 32 * 2 * 4),
                    up((size_t) H * T * DP * 2), up((size_t) H * T * DP * 2), up((size_t) H * T * DP * 2),
                    up(N / 4 * (size_t) proj * 4), kBlasWorkspace};
        }
        // On the same stream the patch product finishes before g is needed, and each chunk's post-norm consumes x
        // before its merged rows are written (with proj <= 4 * E, writes never overtake unread patch rows). Keep
        // separate storage for the tower with extra newline rows.
        const size_t C = std::min<size_t>(N, kQwenChunkRows);
        const size_t gcols = std::max<size_t>({(size_t) 3 * E, (size_t) F, ((size_t) proj + 3) / 4});
        const size_t acols = std::max<size_t>((size_t) E, (size_t) F);
        const size_t act_elems = std::max<size_t>(C * acols, N * (size_t) E);
        const bool reuse = !hy4 && F >= 1536 && proj <= 4 * E;
        return {reuse ? 0 : up(C * 768 * 4), up(N * E * 4), up(C * gcols * 4), up(act_elems * 2), up(N * 36 * 2 * 4),
                up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2), up((size_t) H * N * DP * 2),
                reuse ? 0 : up((N / 4 + (hy4 ? kNewlineRows : 0)) * (size_t) proj * 4), kBlasWorkspace};
    }

    // Y[M][N] = X[M][K] . W[N][K]^T
    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }
    bool gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &zero, Y,
                        CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        return true;
    }

    bool create(std::string& e) {
        if (stream && blas) return true;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "cannot query the encoder's CUDA device";
            return false;
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess || cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS ||
            cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS ||
            cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&copied[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming) != cudaSuccess) {
            if (blas) { cublasDestroy(blas); blas = nullptr; }
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
            if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
            for (cudaEvent_t* ev : {&copied[0], &copied[1], &done[0], &done[1]})
                if (*ev) { cudaEventDestroy(*ev); *ev = nullptr; }
            (void) cudaGetLastError();
            e = "cannot create the encoder's stream and product handle";
            return false;
        }
        device = dev;
        return true;
    }

    bool stage(const Mmproj& m, bool pinned, std::string& e, bool stream_layers = false);
    bool stage_cls(const Mmproj& m, bool pinned, std::string& e);
    bool stage_pool(const Mmproj& m, bool pinned, std::string& e);

    size_t arena_bytes(int max_tokens) const {
        return max_tokens > 0 && max_tokens <= INT_MAX / (K * K)
                   ? minimum_weights() + work((size_t) max_tokens * K * K).total()
                   : 0;
    }

    size_t resident_arena_bytes(int max_tokens) const {
        return max_tokens > 0 && max_tokens <= INT_MAX / (K * K)
                   ? resident_weights() + work((size_t) max_tokens * K * K).total()
                   : 0;
    }

    bool attach(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (!image) { e = "the encoder weights are not staged"; return false; }
        if (max_tokens <= 0 || max_tokens > INT_MAX / (K * K)) { e = "invalid max_tokens"; return false; }
        if (!create(e)) return false;
        const int new_nmax = max_tokens * K * K;
        const Work w = work((size_t) new_nmax);
        const size_t minimum = minimum_weights() + w.total();
        const size_t resident = resident_weights() + w.total();
        if (bytes < minimum) { e = "the encoder's device region is too small"; return false; }
        layerwise = streamable && bytes < resident;
        const basalt::core::OnDevice od(device);
        struct AttachGuard {
            Impl* self;
            bool ok = false;
            ~AttachGuard() {
                if (!ok) {
                    if (self->stream) {
                        (void) cudaStreamSynchronize(self->stream);
                        (void) cudaGetLastError();
                    }
                    self->arena = nullptr;
                    self->arena_size = 0;
                    self->nmax = 0;
                    self->layerwise = false;
                }
            }
        } guard{this};
        arena = (uint8_t*) base;
        arena_size = bytes;
        nmax = new_nmax;
        auto at = [&](size_t off) { return arena + off; };
        wpatch = (float*) at(o_wpatch); wpatch2 = (float*) at(o_wpatch2); bpatch = (float*) at(o_bpatch); pos = (float*) at(o_pos);
        postw = (float*) at(o_postw); postb = (float*) at(o_postb); newline = (float*) at(o_newline); bm0 = (float*) at(o_bm0); bm2 = (float*) at(o_bm2);
        wm0 = (__nv_bfloat16*) at(o_wm0); wm2 = (__nv_bfloat16*) at(o_wm2);
        wpatch16 = (__nv_bfloat16*) at(o_wpatch16); clsrow = (float*) at(o_cls);
        stdb = (float*) at(o_stdb); stds = (float*) at(o_stds);
        L.resize((pool || layerwise) ? 2 : layers);
        for (int l = 0; l < (int) L.size(); ++l) {
            LayerOff o = LO[(pool || layerwise) ? 0 : l];
            if (pool || layerwise)
                for (size_t* f : {&o.ln1w, &o.ln1b, &o.ln2w, &o.ln2b, &o.bqkv, &o.bo, &o.bup, &o.bdown,
                                  &o.wqkv, &o.wo, &o.wup, &o.wdown, &o.ls1, &o.ls2, &o.apost, &o.fpost, &o.qn, &o.kn})
                    *f += (size_t) l * layer_bytes;
            Layer& y = L[l];
            y.ln1w = (float*) at(o.ln1w); y.ln1b = (float*) at(o.ln1b); y.ln2w = (float*) at(o.ln2w); y.ln2b = (float*) at(o.ln2b);
            y.bqkv = (float*) at(o.bqkv); y.bo = (float*) at(o.bo); y.bup = (float*) at(o.bup); y.bdown = (float*) at(o.bdown);
            y.wqkv = (__nv_bfloat16*) at(o.wqkv); y.wo = (__nv_bfloat16*) at(o.wo);
            y.wup = (__nv_bfloat16*) at(o.wup); y.wdown = (__nv_bfloat16*) at(o.wdown);
            y.ls1 = (float*) at(o.ls1); y.ls2 = (float*) at(o.ls2);
            y.apost = (float*) at(o.apost); y.fpost = (float*) at(o.fpost); y.qn = (float*) at(o.qn); y.kn = (float*) at(o.kn);
        }
        size_t cur = placed_weights();
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_patches = w.patches ? (float*) next(w.patches) : nullptr;
        x = (float*) next(w.x); g = (float*) next(w.g);
        if (!w.patches) d_patches = g;
        act = (__nv_bfloat16*) next(w.act); rope = (float*) next(w.rope);
        qh = (__half*) next(w.q); kh = (__half*) next(w.k); vh = (__half*) next(w.v);
        d_out = w.out ? (float*) next(w.out) : x;
        uint8_t* ws = next(w.blas);
        CB(cublasSetWorkspace(blas, ws, w.blas));
        CK(cudaMemcpyAsync(arena, image, (pool || layerwise) ? o_layers : wbytes, cudaMemcpyHostToDevice, stream));
        // the padding columns of q, k, v stay zero for good: the kernels write columns 0..71 only
        if (DP != D) {
            CK(cudaMemsetAsync(qh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(kh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(vh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
        }
        CK(cudaStreamSynchronize(stream));
        guard.ok = true;
        return true;
    }

    void detach() {
        const basalt::core::OnDevice od(device);
        if (stream) cudaStreamSynchronize(stream);
        arena = nullptr;
        arena_size = 0;
        nmax = 0;
        layerwise = false;
    }

    bool init(const Mmproj& m, int max_tokens, std::string& e) {
        if (max_tokens <= 0 || max_tokens > INT_MAX / (K * K)) { e = "invalid max_tokens"; return false; }
        if (own) {
            const basalt::core::OnDevice od(device);
            detach();
            cudaFree(own);
            own = nullptr;
        }
        if (!stage(m, false, e)) return false;
        if (!create(e)) { release_image(); return false; }
        const basalt::core::OnDevice od(device);
        void* base = nullptr;
        const size_t bytes = arena_bytes(max_tokens);
        if (cudaMalloc(&base, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            release_image();
            e = "out of device memory";
            return false;
        }
        if (!attach(base, bytes, max_tokens, e)) {
            cudaFree(base);
            release_image();
            if (e.empty()) e = err;
            return false;
        }
        own = base;
        if (!pool) release_image();   // the weights are on the device (the pooled tower's layers stream from the image)
        return true;
    }
    void* own = nullptr;   // the arena `init` allocated

    bool run(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
        if (cls || pool) { fail("this projector reads a picture, not patch rows"); return false; }
        if (!arena || nmax <= 0 || canvas.w <= 0 || canvas.h <= 0) {
            fail("image outside the sized range");
            return false;
        }
        const int gx = canvas.w / 16, gy = canvas.h / 16;
        const int64_t n64 = (int64_t) gx * (int64_t) gy;
        if (gx <= 0 || gy <= 0 || (gx & 1) != 0 || (gy & 1) != 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int n = (int) n64, m = n / 4, ow = gx / 2;
        const bool pair = !hy4 && (int64_t) patches.size() == (int64_t) n * 1536;   // a video group: the two taps apart
        const int out_rows = hy4 ? m + m / ow : m;
        if ((!pair && (int64_t) patches.size() != (int64_t) n * 768) || (hy4 && out_rows > nmax / 4 + (int) kNewlineRows)) {
            fail("image outside the sized range");
            return false;
        }
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream, layerwise ? copy_stream : nullptr};
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> h(count);
            if (!bf) CK(basalt::core::device_copy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            else {
                std::vector<__nv_bfloat16> b(count);
                CK(basalt::core::device_copy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i) h[i] = __bfloat162float(b[i]);
            }
            tap(name, h.data(), count);
            return true;
        };
        // a video group's rows are twice as wide: they go to the FFN buffer, which is free until the first layer
        float* in = pair ? g : d_patches;
        const int patch_cols = pair ? 1536 : 768;
        for (int r0 = 0; r0 < n; r0 += kQwenChunkRows) {
            const int c = std::min(kQwenChunkRows, n - r0);
            CK(cudaMemcpyAsync(in, patches.data() + (size_t) r0 * patch_cols, (size_t) c * patch_cols * 4,
                               cudaMemcpyHostToDevice, stream));
            if (!gemm_f32(in, pair ? wpatch2 : wpatch, x + (size_t) r0 * E, c, E, patch_cols)) return false;
        }
        if (hy4) launch_embed_finish_interp(x, bpatch, pos, n, gx, gy, edge, stream);
        else launch_embed_finish(x, bpatch, pos, n, gx, gy, stream);
        if (!hy4) launch_rope_table(rope, n, gx, stream);
        if (!host_tap("embed", x, (size_t) n * E, false)) return false;
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        auto issue = [&](int l) {
            const int sl = l & 1;
            CK(cudaStreamWaitEvent(copy_stream, done[sl], 0));
            CK(cudaMemcpyAsync(arena + o_layers + (size_t) sl * layer_bytes,
                               image + o_layers + (size_t) l * layer_bytes, layer_bytes,
                               cudaMemcpyHostToDevice, copy_stream));
            CK(cudaEventRecord(copied[sl], copy_stream));
            return true;
        };
        if (layerwise)
            for (int l = 0; l < std::min(layers, 2); ++l)
                if (!issue(l)) return false;
        for (int l = 0; l < layers; ++l) {
            basalt::core::progress_beat();
            if (layerwise) CK(cudaStreamWaitEvent(stream, copied[l & 1], 0));
            const Layer& y = L[layerwise ? (l & 1) : l];
            for (int r0 = 0; r0 < n; r0 += kQwenChunkRows) {
                const int c = std::min(kQwenChunkRows, n - r0);
                launch_layernorm(x + (size_t) r0 * E, y.ln1w, y.ln1b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wqkv, g, c, 3 * E, E)) return false;
                if (hy4) launch_qkv_plain(g, y.bqkv, qh, kh, vh, n, r0, c, stream);
                else launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, r0, c, stream);
            }
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            for (int r0 = 0; r0 < n; r0 += kQwenChunkRows) {
                const int c = std::min(kQwenChunkRows, n - r0);
                if (!gemm_bf16(act + (size_t) r0 * E, y.wo, g, c, E, E)) return false;
                launch_bias_residual(x + (size_t) r0 * E, g, y.bo, c, E, stream);
            }
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            for (int r0 = 0; r0 < n; r0 += kQwenChunkRows) {
                const int c = std::min(kQwenChunkRows, n - r0);
                float* xr = x + (size_t) r0 * E;
                launch_layernorm(xr, y.ln2w, y.ln2b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wup, g, c, F, E)) return false;
                launch_bias_gelu(g, y.bup, act, c, F, stream);
                if (!gemm_bf16(act, y.wdown, g, c, E, F)) return false;
                launch_bias_residual(xr, g, y.bdown, c, E, stream);
            }
            if (layerwise) {
                CK(cudaEventRecord(done[l & 1], stream));
                if (l + 2 < layers && !issue(l + 2)) return false;
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        constexpr int m_chunk = kQwenChunkRows / 4;
        std::vector<float> post_ln_tap;
        if (tap) post_ln_tap.reserve((size_t) n * E);
        for (int c0 = 0; c0 < m; c0 += m_chunk) {
            const int cm = std::min(m_chunk, m - c0);
            const int cp = cm * 4;
            const float* xr = x + (size_t) c0 * 4 * E;
            if (hy4) launch_rmsnorm(xr, postw, act, cp, eps, stream);
            else launch_layernorm(xr, postw, postb, act, cp, E, eps, stream);
            if (tap) {
                CK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> b((size_t) cp * E);
                CK(basalt::core::device_copy(b.data(), act, b.size() * 2, cudaMemcpyDeviceToHost));
                for (__nv_bfloat16 v : b) post_ln_tap.push_back(__bfloat162float(v));
            }
            if (!gemm_bf16(act, wm0, g, cm, 4 * E, 4 * E)) return false;
            if (hy4) launch_bias_gelu_erf(g, bm0, act, cm, 4 * E, stream);
            else launch_bias_gelu(g, bm0, act, cm, 4 * E, stream);
            if (!gemm_bf16(act, wm2, g, cm, proj, 4 * E)) return false;
            if (hy4) launch_bias_copy_lines(g, bm2, newline, d_out, c0, cm, proj, ow, stream);
            else launch_bias_copy(g, bm2, d_out + (size_t) c0 * proj, cm, proj, stream);
        }
        if (tap) tap("post_ln", post_ln_tap.data(), post_ln_tap.size());
        out.resize((size_t) out_rows * proj);
        CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
    // The class-token tower on a picture at its own size: its bytes go to the device, which cuts them into normalised bf16
    // patch rows; the sequence is the class token and the patches in merge order; every product runs a chunk of rows.
    bool run_cls(const Image& img, std::vector<float>& out, const TapFn& tap) {
        if (!arena || nmax <= 0 || img.w <= 0 || img.h <= 0 ||
            img.rgb.size() != (size_t) img.w * (size_t) img.h * 3) {
            fail("image outside the sized range");
            return false;
        }
        const int cell = 2 * patch;
        const int64_t cols64 = ((int64_t) img.w + cell - 1) / cell;
        const int64_t rows64 = ((int64_t) img.h + cell - 1) / cell;
        const int64_t n64 = (2 * cols64) * (2 * rows64);
        if (n64 <= 0 || n64 > nmax) {
            fail("image outside the sized range");
            return false;
        }
        const int cols = (int) cols64, rows = (int) rows64;
        const int gx = 2 * cols, gy = 2 * rows, n = (int) n64, T = n + 1, m = cols * rows;
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};
        auto host_tap = [&](const std::string& name, const float* dev, size_t count) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> hbuf(count);
            CK(basalt::core::device_copy(hbuf.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            tap(name, hbuf.data(), count);
            return true;
        };
        const uint8_t* d_img = (const uint8_t*) d_patches;
        CK(cudaMemcpyAsync(d_patches, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, stream));
        for (int r0 = 0; r0 < n; r0 += kChunkRows) {
            const int c = std::min(kChunkRows, n - r0);
            launch_patch_rows(d_img, img.w, img.h, gx, patch, norm, act, r0, c, stream);
            if (!gemm_bf16(act, wpatch16, x + (size_t) (1 + r0) * E, c, E, PV)) return false;
        }
        launch_embed_cls(x, clsrow, pos, gx, gy, edge, E, stream);
        if (!host_tap("embed", x, (size_t) T * E)) return false;
        launch_layernorm_inplace(x, postw, postb, T, eps, stream);
        if (!host_tap("pre_ln", x, (size_t) T * E)) return false;
        launch_rope_axial(rope, T, gx, stream);
        const float scale_log2 = (1.0f / sqrtf((float) D)) * 1.4426950408889634f;
        for (int l = 0; l < layers; ++l) {
            basalt::core::progress_beat();
            const Layer& y = L[l];
            for (int r0 = 0; r0 < T; r0 += kChunkRows) {   // q, k and v of every row before any row's attention
                const int c = std::min(kChunkRows, T - r0);
                launch_layernorm(x + (size_t) r0 * E, y.ln1w, y.ln1b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wqkv, g, c, 3 * E, E)) return false;
                launch_qkv_axial(g, y.bqkv, rope, qh, kh, vh, T, r0, c, stream);
            }
            for (int r0 = 0; r0 < T; r0 += kChunkRows) {
                const int c = std::min(kChunkRows, T - r0);
                float* xr = x + (size_t) r0 * E;
                launch_attention(qh, kh, vh, act, T, r0, r0 + c, D, scale_log2, stream);
                if (!gemm_bf16(act, y.wo, g, c, E, E)) return false;
                launch_bias_scale_residual(xr, g, y.bo, y.ls1, c, E, stream);
                launch_layernorm(xr, y.ln2w, y.ln2b, act, c, E, eps, stream);
                if (!gemm_bf16(act, y.wup, g, c, F, E)) return false;
                launch_bias_gelu_erf(g, y.bup, act, c, F, stream);
                if (!gemm_bf16(act, y.wdown, g, c, E, F)) return false;
                launch_bias_scale_residual(xr, g, y.bdown, y.ls2, c, E, stream);
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) T * E)) return false;
        }
        // a cell's four patch rows follow each other: the patches' rows are the merge products' [m][4E] input
        for (int c0 = 0; c0 < m; c0 += kChunkRows) {
            const int c = std::min(kChunkRows, m - c0);
            launch_to_bf16(x + (size_t) (1 + 4 * c0) * E, act, (size_t) c * 4 * E, stream);
            if (!gemm_bf16(act, wm0, g, c, 4 * E, 4 * E)) return false;
            launch_bias_gelu_erf(g, bm0, act, c, 4 * E, stream);
            if (!gemm_bf16(act, wm2, d_out + (size_t) c0 * proj, c, proj, 4 * E)) return false;
        }
        out.resize((size_t) m * proj);
        CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
    // The pooled tower on a picture of whole cells: its bytes go to the device, which cuts them into bf16 patch rows in pool
    // order; after the layers each cell's k * k rows (consecutive) become one.
    bool run_pool(const Image& img, std::vector<float>& out, const TapFn& tap) {
        const int cell = patch * K, gx = img.w / patch, gy = img.h / patch, n = gx * gy, m = n / (K * K);
        if (img.w <= 0 || img.h <= 0 || img.w % cell || img.h % cell || img.rgb.size() != (size_t) img.w * img.h * 3 || n > nmax ||
            gx > tables || gy > tables) {
            fail("image outside the sized range");
            return false;
        }
        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream, copy_stream};
        auto host_tap = [&](const std::string& name, const void* dev, size_t count, bool bf) -> bool {
            if (!tap) return true;
            CK(cudaStreamSynchronize(stream));
            std::vector<float> hbuf(count);
            if (!bf) CK(basalt::core::device_copy(hbuf.data(), dev, count * 4, cudaMemcpyDeviceToHost));
            else {
                std::vector<__nv_bfloat16> b(count);
                CK(basalt::core::device_copy(b.data(), dev, count * 2, cudaMemcpyDeviceToHost));
                for (size_t i = 0; i < count; ++i) hbuf[i] = __bfloat162float(b[i]);
            }
            tap(name, hbuf.data(), count);
            return true;
        };
        const uint8_t* d_img = (const uint8_t*) d_patches;
        CK(cudaMemcpyAsync(d_patches, img.rgb.data(), img.rgb.size(), cudaMemcpyHostToDevice, stream));
        launch_pool_patch_rows(d_img, img.w, gx, K, act, n, stream);
        if (!gemm_bf16(act, wpatch16, x, n, E, PV)) return false;
        launch_pool_embed(x, pos, n, gx, K, tables, stream);
        if (!host_tap("embed", x, (size_t) n * E, false)) return false;
        launch_rope_pool(rope, n, gx, K, theta, stream);
        const float scale_log2 = 1.4426950408889634f;   // unscaled scores
        // layer l into slot l % 2 once the layer before it there is spent
        auto issue = [&](int l) {
            const int sl = l & 1;
            CK(cudaStreamWaitEvent(copy_stream, done[sl], 0));
            CK(cudaMemcpyAsync(L[sl].ln1w, image + o_layers + (size_t) l * layer_bytes, layer_bytes, cudaMemcpyHostToDevice, copy_stream));
            CK(cudaEventRecord(copied[sl], copy_stream));
            return true;
        };
        for (int l = 0; l < std::min(layers, 2); ++l)
            if (!issue(l)) return false;
        for (int l = 0; l < layers; ++l) {
            basalt::core::progress_beat();
            const Layer& y = L[l & 1];
            CK(cudaStreamWaitEvent(stream, copied[l & 1], 0));
            launch_rmsnorm(x, y.ln1w, act, n, eps, stream);
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            launch_qkv_normed(g, y.qn, y.kn, rope, qh, kh, vh, n, eps, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
            launch_norm_residual(x, g, y.apost, n, eps, stream);
            launch_rmsnorm(x, y.ln2w, act, n, eps, stream);
            if (!gemm_bf16(act, y.wup, g, n, 2 * F, E)) return false;
            launch_gelu_gate(g, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
            launch_norm_residual(x, g, y.fpost, n, eps, stream);
            CK(cudaEventRecord(done[l & 1], stream));
            if (l + 2 < layers && !issue(l + 2)) return false;
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        launch_pool_finish(x, stdb, stds, act, m, K, eps, stream);
        if (!host_tap("pooled", act, (size_t) m * E, true)) return false;
        if (!gemm_bf16(act, wm2, d_out, m, proj, E)) return false;
        out.resize((size_t) m * proj);
        CK(cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGetLastError());
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
};

#include "encoder_stage.cuh"

CudaEncoder::CudaEncoder() : impl_(new Impl) {}
CudaEncoder::~CudaEncoder() = default;

bool CudaEncoder::share_stage(const CudaEncoder& source, std::string& err) { return impl_->share_stage(*source.impl_, err); }
bool CudaEncoder::shares_stage_with(const CudaEncoder& source) const {
    return impl_->image_owner && impl_->image_owner == source.impl_->image_owner;
}
bool CudaEncoder::device_created() const { return impl_->stream != nullptr && impl_->blas != nullptr; }

bool CudaEncoder::init(const Mmproj& mp, int max_tokens, std::string& err) {
    if (impl_->init(mp, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}

bool CudaEncoder::encode(const std::vector<float>& patches, Size canvas, std::vector<float>& out, const TapFn& tap) {
    return impl_->run(patches, canvas, out, tap);
}

bool CudaEncoder::encode_padded(const Image& img, std::vector<float>& out, const TapFn& tap) {
    if (impl_->pool) return impl_->run_pool(img, out, tap);
    if (!impl_->cls) {
        impl_->fail("this projector reads patch rows, not a picture");
        return false;
    }
    return impl_->run_cls(img, out, tap);
}

bool CudaEncoder::stage(const Mmproj& mp, bool pinned, std::string& err, bool stream_layers) {
    return impl_->stage(mp, pinned, err, stream_layers);
}
bool CudaEncoder::create(std::string& err) { return impl_->create(err); }
size_t CudaEncoder::weights_bytes() const { return impl_->wbytes; }
bool CudaEncoder::weights_pinned() const { return impl_->image_pinned; }
void CudaEncoder::set_fail_pinned_weights(bool fail) { impl_->fail_pinned_weights = fail; }
size_t CudaEncoder::arena_bytes(int max_tokens) const { return impl_->arena_bytes(max_tokens); }
size_t CudaEncoder::resident_arena_bytes(int max_tokens) const { return impl_->resident_arena_bytes(max_tokens); }
bool CudaEncoder::attach(void* arena, size_t bytes, int max_tokens, std::string& err) {
    if (impl_->attach(arena, bytes, max_tokens, err)) return true;
    if (err.empty()) err = impl_->err;
    return false;
}
void CudaEncoder::detach() { impl_->detach(); }
bool CudaEncoder::layers_streamed() const { return impl_->layerwise; }
size_t CudaEncoder::device_bytes() const { return impl_->arena_size; }
std::string CudaEncoder::last_error() const { return impl_->err; }

}  // namespace basalt::vision
