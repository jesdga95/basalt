// src/vision/encoder_cuda.cu - see basalt/vision/encoder_cuda.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/vision/encoder_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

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
    mutable bool image_shared_ = false;   // an auxiliary encoder (share_stage) holds a reference to image_owner
    bool fail_pinned_weights = false;   // test hook: the driver refuses page-locked memory
    size_t wbytes = 0;
    // residency: Disk keeps no image; the mapped source stays alive and each chunk is gathered per attach
    VisionResidency residency_ = VisionResidency::Ram;
    // the requested --vision-cache mode's movement logs; `residency_` alone cannot tell auto from ram
    bool movement_logs_ = false;
    std::unique_ptr<Mmproj> source_;
    uint8_t* slabs[2] = {};   // two pinned staging slabs for the disk gather (attach head / pool layer stream)
    bool slab_pinned[2] = {};   // per slab: page-locked (cudaHostAlloc) or plain malloc
    size_t slab_bytes = 0;
    // dynamic residency: the disk staging at load; each attach() builds or drops the resident image as live host
    // RAM allows (mistral5's rule), with a cooldown after a drop so a boundary does not flap
    bool dynamic_ = false;
    // builds wait for the engine's own allocations (KV pool, expert complement, weight shares) to land: the
    // staging probe's attach/encode/detach runs while the engine is still pinning them, so a build there would
    // claim RAM the plan was about to spend. The engine calls note_engine_ready() once they are in place.
    bool engine_ready_ = false;
    bool stream_layers_req_ = false;
    std::chrono::steady_clock::time_point last_transition{};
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
        free_slabs();
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        if (copy_stream) cudaStreamDestroy(copy_stream);
        for (cudaEvent_t ev : {copied[0], copied[1], done[0], done[1]})
            if (ev) cudaEventDestroy(ev);
    }
    size_t streamed_weights() const { return o_layers + 2 * layer_bytes; }
    // a dropped image streams nothing: the two-slot layout needs a resident image to copy from
    size_t minimum_weights() const { return (pool || (streamable && image)) ? streamed_weights() : wbytes; }
    size_t resident_weights() const { return pool ? streamed_weights() : wbytes; }
    size_t placed_weights() const { return (pool || layerwise) ? streamed_weights() : wbytes; }
    void release_image() {
        if (!image) return;
        image = nullptr;
        image_owner.reset();
        image_pinned = false;
        streamable = false;   // build_image re-derives it when a new image lands
    }
    void free_slabs() {
        if (!slabs[0] && !slabs[1]) return;
        const basalt::core::OnDevice od(device >= 0 ? device : -1);
        for (int i = 0; i < 2; ++i) {
            if (!slabs[i]) continue;
            if (slab_pinned[i]) cudaFreeHost(slabs[i]);
            else std::free(slabs[i]);
            slabs[i] = nullptr;
            slab_pinned[i] = false;
        }
        slab_bytes = 0;
    }
    // first byte of the layers' region in the image (the globals head ends here); also o_layers for the pool tower
    size_t first_layer_off() const { return LO.empty() ? wbytes : LO[0].ln1w; }
    // [start, end) of layer l's bytes in the image layout (LO is sequential in layer order)
    std::pair<size_t, size_t> layer_span(int l) const {
        const size_t start = LO[(size_t) l].ln1w;
        return {start, l + 1 < (int) LO.size() ? LO[(size_t) l + 1].ln1w : wbytes};
    }
    // a fill destination: `base` holds image bytes [chunk_start, chunk_start + len); at(off) maps an absolute
    // image offset into it. RAM fills use chunk_start 0 over the whole image; disk fills use a slab per chunk.
    struct Writer {
        uint8_t* base;
        size_t chunk_start;
        uint8_t* at(size_t off) const { return base + (off - chunk_start); }
    };
    // the weight image's host memory: page-locked when `pinned` and the driver allows it, else pageable host memory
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
        source.image_shared_ = true;   // the source's dynamic_tick must not drop or re-tier an image we still read
        residency_ = source.residency_;
        movement_logs_ = source.movement_logs_;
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
        // On the same stream the patch product finishes before g is needed, and the last norm consumes x
        // before the merged rows are written. Keep separate storage for the tower with extra newline rows.
        const bool reuse = !hy4 && F >= 1536 && proj <= 4 * E;
        return {reuse ? 0 : up(N * 768 * 4), up(N * E * 4), up(N * F * 4), up(N * F * 2), up(N * 36 * 2 * 4),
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

    // Tower detection shared by the stage forms: which tower, its fixed widths, and the header checks.
    bool detect(const Mmproj& m, std::string& e) {
        const Hparams& h = m.hp();
        cls = m.find("v.class_embd") != nullptr;
        pool = m.find("mm.input_projection.weight") != nullptr;
        K = pool ? h.merge : 2;
        if (pool && (K < 2 || h.rope_theta <= 0.f)) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        if (cls) {
            E = 1024; F = 4096; D = 64; DP = 64; patch = 20; PV = 3 * 20 * 20;
            for (int c = 0; c < 3; ++c) {
                norm.clip_mean[c] = vision::kClipMean[c];
                norm.clip_std[c] = vision::kClipStd[c];
                norm.mean[c] = h.mean[c];
                norm.std[c] = h.std[c];
            }
        }
        if (h.embd != E || h.heads != H || h.ffn != F || h.patch != patch || h.merge != K || h.layers < 1) {
            e = "unexpected projector hyper-parameters";
            return false;
        }
        return true;
    }
    void reset_stage() {
        release_image();
        free_slabs();
        source_.reset();
        LO.clear();
        residency_ = VisionResidency::Ram;
        movement_logs_ = false;
        streamable = false;
        layerwise = false;
        dynamic_ = false;
        engine_ready_ = false;
        image_shared_ = false;
        stream_layers_req_ = false;
        last_transition = {};
    }

    // The generic (Qwen3-VL / SigLIP-hy4) tower's layout: offsets only, no host image yet.
    bool layout_generic(const Mmproj& m, std::string& e) {
        const Hparams& h = m.hp();
        hy4 = m.projector() == "hy_v4_flash";
        if (hy4) {
            const TensorRef* pt = m.find("v.position_embd.weight");
            const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
            edge = (int) std::lround(std::sqrt((double) rows));
            if (edge < 2 || (int64_t) edge * edge != rows) {
                e = "the position table of the projector is not a square grid";
                return false;
            }
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch = take((size_t) E * 768 * 4);
        o_wpatch2 = take(hy4 ? 0 : (size_t) E * 1536 * 4);
        o_bpatch = take((size_t) E * 4);
        o_pos = take((size_t) E * (hy4 ? (size_t) edge * edge : 2304) * 4);
        o_postw = take((size_t) E * 4);
        o_postb = take(hy4 ? 0 : (size_t) E * 4);
        o_newline = take(hy4 ? (size_t) proj * 4 : 0);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        o_layers = cur;
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        layer_bytes = (cur - o_layers) / (size_t) layers;
        wbytes = cur;
        return true;
    }

    // The class-token tower's layout: offsets only.
    bool layout_cls(const Mmproj& m, std::string& e) {
        const Hparams& h = m.hp();
        const TensorRef* pt = m.find("v.position_embd.weight");
        const int64_t rows = pt && pt->ne.size() == 2 && pt->ne[0] == E ? pt->ne[1] : 0;
        edge = (int) std::lround(std::sqrt((double) rows));
        if (edge < 2 || (int64_t) edge * edge != rows) {
            e = "the position table of the projector is not a square grid";
            return false;
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch16 = take((size_t) E * PV * 2);
        o_pos = take((size_t) E * edge * edge * 4);
        o_cls = take((size_t) E * 4);
        o_postw = take((size_t) E * 4);   // the pre-norm
        o_postb = take((size_t) E * 4);
        o_bm0 = take((size_t) 4 * E * 4);
        o_bm2 = take((size_t) proj * 4);
        o_wm0 = take((size_t) 4 * E * 4 * E * 2);
        o_wm2 = take((size_t) 4 * E * proj * 2);
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.ln1b = take(E * 4); y.ln2w = take(E * 4); y.ln2b = take(E * 4);
            y.ls1 = take(E * 4); y.ls2 = take(E * 4);
            y.bqkv = take(3 * E * 4); y.bo = take(E * 4); y.bup = take((size_t) F * 4); y.bdown = take(E * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        wbytes = cur;
        return true;
    }

    // The pooled tower's layout: offsets only. Its layers stream from the host image at run time.
    bool layout_pool(const Mmproj& m, std::string& e) {
        const Hparams& h = m.hp();
        const TensorRef* pt = m.find("v.position_embd.weight");
        tables = pt && pt->ne.size() == 3 && pt->ne[0] == E && pt->ne[2] == 2 ? (int) pt->ne[1] : 0;
        if (tables < 1) {
            e = "the position tables of the projector are not two tables of its width";
            return false;
        }
        layers = h.layers;
        proj = h.proj;
        eps = h.eps;
        theta = h.rope_theta;
        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_wpatch16 = take((size_t) E * PV * 2);
        o_pos = take((size_t) 2 * tables * E * 4);
        o_stdb = take((size_t) E * 4);
        o_stds = take((size_t) E * 4);
        o_wm2 = take((size_t) E * proj * 2);
        o_layers = cur;
        LO.assign(layers, {});
        for (LayerOff& y : LO) {
            y.ln1w = take(E * 4); y.apost = take(E * 4); y.ln2w = take(E * 4); y.fpost = take(E * 4);
            y.qn = take(D * 4); y.kn = take(D * 4);
            y.wqkv = take((size_t) 3 * E * E * 2); y.wo = take((size_t) E * E * 2);
            y.wup = take((size_t) 2 * F * E * 2); y.wdown = take((size_t) E * F * 2);
        }
        layer_bytes = (cur - o_layers) / (size_t) layers;
        wbytes = cur;
        return true;
    }

    // Fill helpers over a Writer: put copies a tensor, f32/b16 check type and count through need().
    struct FillCtx {
        const Mmproj& m;
        Writer w;
        std::string er;
        bool ok = true;
        void put(size_t off, const std::string& n, uint32_t type, int64_t count, size_t esize) {
            const auto* t = m.need(n, type, count, er);
            if (!t) { ok = false; return; }
            std::memcpy(w.at(off), t->data, (size_t) count * esize);
        }
        void f32(size_t off, const std::string& n, int64_t c) { put(off, n, 0, c, 4); }
        void b16(size_t off, const std::string& n, int64_t c) { put(off, n, 30, c, 2); }
    };

    bool fill_globals_generic(FillCtx& c) {
        FillCtx& ctx = c;
        if (hy4) {
            ctx.f32(o_wpatch, "v.patch_embd.weight", (int64_t) E * 768);
            ctx.f32(o_newline, "v.image_newline", proj);
        } else {
            const auto* w0 = ctx.m.need("v.patch_embd.weight", 0, (int64_t) E * 768, ctx.er);
            const auto* w1 = ctx.m.need("v.patch_embd.weight.1", 0, (int64_t) E * 768, ctx.er);
            if (w0 && w1) {
                float* w = (float*) ctx.w.at(o_wpatch);
                for (size_t i = 0; i < (size_t) E * 768; ++i) w[i] = ((const float*) w0->data)[i] + ((const float*) w1->data)[i];
                // a video group's taps apart: per channel, tap 0's 256 weights then tap 1's
                float* w2 = (float*) ctx.w.at(o_wpatch2);
                for (size_t e = 0; e < (size_t) E; ++e)
                    for (size_t ch = 0; ch < 3; ++ch) {
                        std::memcpy(w2 + e * 1536 + ch * 512, (const float*) w0->data + e * 768 + ch * 256, 256 * sizeof(float));
                        std::memcpy(w2 + e * 1536 + ch * 512 + 256, (const float*) w1->data + e * 768 + ch * 256, 256 * sizeof(float));
                    }
            } else ctx.ok = false;
        }
        ctx.f32(o_bpatch, "v.patch_embd.bias", E);
        ctx.f32(o_pos, "v.position_embd.weight", hy4 ? (int64_t) E * edge * edge : (int64_t) E * 2304);
        if (hy4) {
            ctx.f32(o_postw, "mm.pre_norm.weight", E);
        } else {
            ctx.f32(o_postw, "v.post_ln.weight", E);
            ctx.f32(o_postb, "v.post_ln.bias", E);
        }
        ctx.f32(o_bm0, "mm.0.bias", 4 * E);
        ctx.f32(o_bm2, "mm.2.bias", proj);
        if (hy4) {   // F32 convolutions in the file: the merge product's columns in merge order, bf16
            if (!hy4::merge_matrix(ctx.m, E, (uint16_t*) ctx.w.at(o_wm0), ctx.er) ||
                !hy4::out_matrix(ctx.m, E, proj, (uint16_t*) ctx.w.at(o_wm2), ctx.er)) ctx.ok = false;
        } else {
            ctx.b16(o_wm0, "mm.0.weight", (int64_t) 4 * E * 4 * E);
            ctx.b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        }
        return ctx.ok;
    }

    bool fill_layer_generic(FillCtx& c, int l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[(size_t) l];
        c.f32(y.ln1w, p + "ln1.weight", E); c.f32(y.ln1b, p + "ln1.bias", E);
        c.f32(y.ln2w, p + "ln2.weight", E); c.f32(y.ln2b, p + "ln2.bias", E);
        c.f32(y.bo, p + "attn_out.bias", E);
        c.f32(y.bup, p + "ffn_up.bias", F); c.f32(y.bdown, p + "ffn_down.bias", E);
        if (hy4) {   // q, k and v are three tensors in the file, one product here
            static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
            for (int i = 0; i < 3; ++i) {
                c.f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
                c.b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
            }
        } else {
            c.f32(y.bqkv, p + "attn_qkv.bias", 3 * E);
            c.b16(y.wqkv, p + "attn_qkv.weight", (int64_t) 3 * E * E);
        }
        c.b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        c.b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); c.b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        return c.ok;
    }

    bool fill_globals_cls(FillCtx& c) {
        if (const auto* w = c.m.need("v.patch_embd.weight", 0, (int64_t) E * PV, c.er)) {   // [E][3][patch][patch]: channel, row, column
            uint16_t* d = (uint16_t*) c.w.at(o_wpatch16);
            for (int64_t i = 0; i < (int64_t) E * PV; ++i) d[i] = hy4::bf16_of(((const float*) w->data)[i]);
        } else c.ok = false;
        c.f32(o_pos, "v.position_embd.weight", (int64_t) E * edge * edge);
        {
            const auto* a = c.m.need("v.class_embd", 0, E, c.er);
            const auto* b = c.m.need("v.class_position_embd.weight", 0, E, c.er);
            if (a && b) {
                float* d = (float*) c.w.at(o_cls);
                for (int i = 0; i < E; ++i) d[i] = ((const float*) a->data)[i] + ((const float*) b->data)[i];
            } else c.ok = false;
        }
        c.f32(o_postw, "v.pre_ln.weight", E);
        c.f32(o_postb, "v.pre_ln.bias", E);
        c.b16(o_wm0, "mm.1.weight", (int64_t) 4 * E * 4 * E);
        c.b16(o_wm2, "mm.2.weight", (int64_t) 4 * E * proj);
        // the merge products' biases (o_bm0/o_bm2) stay zero: the caller zeroed the chunk
        return c.ok;
    }

    bool fill_layer_cls(FillCtx& c, int l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[(size_t) l];
        c.f32(y.ln1w, p + "ln1.weight", E); c.f32(y.ln1b, p + "ln1.bias", E);
        c.f32(y.ln2w, p + "ln2.weight", E); c.f32(y.ln2b, p + "ln2.bias", E);
        c.f32(y.ls1, p + "ls1.weight", E); c.f32(y.ls2, p + "ls2.weight", E);
        static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
        for (int i = 0; i < 3; ++i) {
            c.f32(y.bqkv + (size_t) i * E * 4, p + qkv[i] + ".bias", E);
            c.b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
        }
        c.f32(y.bo, p + "attn_out.bias", E);
        c.b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        c.f32(y.bup, p + "ffn_up.bias", F); c.f32(y.bdown, p + "ffn_down.bias", E);
        c.b16(y.wup, p + "ffn_up.weight", (int64_t) F * E); c.b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        return c.ok;
    }

    bool fill_globals_pool(FillCtx& c) {
        if (const auto* w = c.m.need("v.patch_embd.weight", 0, (int64_t) E * PV, c.er)) {   // [E][3][patch][patch]: channel, row, column
            uint16_t* d = (uint16_t*) c.w.at(o_wpatch16);
            for (int64_t i = 0; i < (int64_t) E * PV; ++i) d[i] = hy4::bf16_of(((const float*) w->data)[i]);
        } else c.ok = false;
        c.f32(o_pos, "v.position_embd.weight", (int64_t) 2 * tables * E);
        c.f32(o_stdb, "v.std_bias", E);
        c.f32(o_stds, "v.std_scale", E);
        c.b16(o_wm2, "mm.input_projection.weight", (int64_t) E * proj);
        return c.ok;
    }

    bool fill_layer_pool(FillCtx& c, int l) {
        const std::string p = "v.blk." + std::to_string(l) + ".";
        const LayerOff& y = LO[(size_t) l];
        c.f32(y.ln1w, p + "ln1.weight", E); c.f32(y.apost, p + "attn_post_norm.weight", E);
        c.f32(y.ln2w, p + "ln2.weight", E); c.f32(y.fpost, p + "ffn_post_norm.weight", E);
        c.f32(y.qn, p + "attn_q_norm.weight", D); c.f32(y.kn, p + "attn_k_norm.weight", D);
        static const char* const qkv[3] = {"attn_q", "attn_k", "attn_v"};
        for (int i = 0; i < 3; ++i) c.b16(y.wqkv + (size_t) i * E * E * 2, p + qkv[i] + ".weight", (int64_t) E * E);
        c.b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
        c.b16(y.wup, p + "ffn_gate.weight", (int64_t) F * E);
        c.b16(y.wup + (size_t) F * E * 2, p + "ffn_up.weight", (int64_t) F * E);
        c.b16(y.wdown, p + "ffn_down.weight", (int64_t) E * F);
        return c.ok;
    }

    bool fill_globals(const Mmproj& m, Writer w, std::string& e) {
        FillCtx c{m, w};
        if (cls) fill_globals_cls(c);
        else if (pool) fill_globals_pool(c);
        else fill_globals_generic(c);
        if (!c.ok) e = c.er;
        return c.ok;
    }
    bool fill_layer(const Mmproj& m, int l, Writer w, std::string& e) {
        FillCtx c{m, w};
        if (cls) fill_layer_cls(c, l);
        else if (pool) fill_layer_pool(c, l);
        else fill_layer_generic(c, l);
        if (!c.ok) e = c.er;
        return c.ok;
    }
    // Upstream's staged forms (encoder_stage.cuh): the RAM residency delegates to these so the pooled tower's
    // streamable two-slot layout and share_stage keep working; the disk residency uses the layout/fill helpers above.
    bool stage(const Mmproj& m, bool pinned, std::string& e, bool stream_layers = false);
    bool stage_cls(const Mmproj& m, bool pinned, std::string& e);
    bool stage_pool(const Mmproj& m, bool pinned, std::string& e);

    // The two disk-gather staging slabs, (re)created on demand: page-locked when the driver allows, plain malloc
    // next. The invariant they serve: no resident image means the slabs must be there for the next attach's gather.
    // build_image frees them beside a resident image; the drop path asks for them back before releasing it.
    bool ensure_slabs(std::string& e) {
        if (slabs[0] && slabs[1]) return true;
        free_slabs();   // the slabs are all-or-nothing; never leak a lone one into a second allocation
        size_t need = first_layer_off();
        for (int l = 0; l < layers; ++l) {
            const auto [s, en] = layer_span(l);
            need = std::max(need, en - s);
        }
        slab_bytes = need;
        int dev = -1;
        const bool have_dev = cudaGetDevice(&dev) == cudaSuccess;
        if (!have_dev) (void) cudaGetLastError();
        for (int i = 0; i < 2; ++i) {
            if (have_dev && cudaHostAlloc((void**) &slabs[i], slab_bytes, cudaHostAllocDefault) == cudaSuccess) {
                slab_pinned[i] = true;
            } else {
                (void) cudaGetLastError();
                slabs[i] = (uint8_t*) std::malloc(slab_bytes);
                if (!slabs[i]) { e = "out of memory"; free_slabs(); return false; }
                slab_pinned[i] = false;
            }
        }
        return true;
    }

    // The disk form after layout: no host weight image; two staging slabs and the mapped source kept alive.
    bool stage_disk(std::unique_ptr<Mmproj> mp, std::string& e) {
        if (!ensure_slabs(e)) return false;
        source_ = std::move(mp);
        residency_ = VisionResidency::Disk;
        return true;
    }

    // Fill the resident image from the kept mapped source: the same chunk writers the disk gather uses, over the
    // whole image at once (chunk_start 0 makes Writer::at an absolute image offset). A failed fill releases the
    // image, leaving the disk staging intact.
    bool build_image(bool pinned, std::string& e) {
        if (!source_) { e = "no vision/mmproj source"; return false; }
        if (!alloc_image(pinned, e)) return false;
        std::memset(image, 0, wbytes);
        bool ok = fill_globals(*source_, Writer{image, 0}, e);
        for (int l = 0; ok && l < layers; ++l) ok = fill_layer(*source_, l, Writer{image, 0}, e);
        if (!ok) { release_image(); return false; }
        // the generic tower's streamed two-slot layout, as stage() sets it (cls/pool never streamable)
        streamable = !cls && !pool && stream_layers_req_ && image_pinned && !hy4 && layers > 2;
        return true;
    }

    // LOCAL FEATURE (LOCAL-FEATURES.md section 2, vision room demand side): `dynamic` residency -- build/drop the
    // resident encoder image per attach as live host RAM allows. `dynamic`'s per-attach residency decision: build the resident image when the free RAM above the margin holds
    // it (page-locked preferred, pageable next), keep it while the free RAM still covers the margin, drop it to the
    // disk gather when it does not, and step a pinned copy down to pageable when the pinned pool cannot keep the
    // margin. Readings add a resident copy back so it is never counted against itself. Failures leave the disk
    // staging, which is always correct.
    void dynamic_tick() {
        // a shared image is never re-tiered here: the auxiliary encoder holds a reference and reads it.
        // Once the last sharer lets go the count falls back to this encoder alone and ticking resumes.
        if (image_shared_ && image_owner.use_count() > 1) return;
        // the cooldown gates builds and re-tiers only: dropping the image frees RAM, so it is always allowed --
        // the cooldown exists to keep a build/drop boundary from flapping, and a build still waits it out.
        const bool cooled = last_transition.time_since_epoch().count() != 0 &&
            std::chrono::steady_clock::now() - last_transition < std::chrono::seconds(30);
        // the engine's own allocations must have landed before a build: the staging probe's ticks run while the
        // engine is still pinning its KV and sizing the expert complement, so a build there would claim RAM the
        // plan was about to spend. Drops stay ungated -- releasing RAM is always safe.
        basalt::platform::HostMemory hm;
        if (!basalt::platform::host_available_memory(hm)) return;
        const uint64_t reserve = basalt::platform::ram_reserve();
        const uint64_t margin = reserve + (256ull << 20);   // reserve plus headroom; the post-plan cushion already exists by tick time
        // raw pinned room with the current image added back: the readings already count its pages (a pageable
        // image's wbytes are committed and resident like a pinned one's), so without the add-back the keep and
        // re-tier checks would demand the image's size twice -- and a pageable image could never earn the pin back
        const uint64_t room_pin = basalt::platform::ram_usable(hm, 0, true) + (image ? wbytes : 0);
        // pageable room the same way, but only for an image that is not already pinned: for a pinned image the
        // step-down check must see the room the pin itself occupies as spent, not released
        const uint64_t room_page = basalt::core::ram_tier_room(hm, margin, false) + (image && !image_pinned ? wbytes : 0);
        const uint64_t free_ram = basalt::platform::ram_usable(hm, 0, false);
        auto change = [&](bool pin) {
            std::string be;
            if (!build_image(pin, be)) {
                // alloc_image released the old image before the fill failed: the disk staging must be whole again
                std::string se;
                (void) ensure_slabs(se);
                return false;
            }
            free_slabs();   // the gather's staging is dead pinned weight beside a resident image
            last_transition = std::chrono::steady_clock::now();
            // LOCAL FEATURE (LOCAL-FEATURES.md section 2): residency transitions are logged -- the encoder's
            // weights now come from this RAM image (pinned or pageable) instead of the disk gather.
            basalt::log::info("basalt vision", "encoder weights resident in RAM (%.2f GiB, %s)",
                              (double) wbytes / 1073741824.0, pin ? "page-locked" : "pageable");
            return true;
        };
        if (!image) {
            if (!engine_ready_ || cooled) return;
            if (room_pin >= wbytes + margin) { change(true); return; }
            if (room_page >= wbytes) change(false);
            return;
        }
        if (free_ram < margin) {
            // the slabs come back before the image goes: a staging allocation that fails keeps the image,
            // which is always correct, rather than leaving the next attach without its disk gather.
            std::string se;
            if (!ensure_slabs(se)) return;
            release_image();
            last_transition = std::chrono::steady_clock::now();
            // LOCAL FEATURE (LOCAL-FEATURES.md section 2): the drop is logged -- encodes gather the weights a
            // layer at a time from the mapped source again until headroom returns.
            basalt::log::info("basalt vision", "encoder weights dropped to the disk gather (%.2f GiB, RAM under the margin)",
                              (double) wbytes / 1073741824.0);
        } else if (engine_ready_ && !cooled) {
            if (image_pinned) {
                if (room_pin < margin + wbytes && room_page >= wbytes) change(false);
            } else if (room_pin >= wbytes + margin) {
                change(true);
            }
        }
    }

    bool layout_for(const Mmproj& m, std::string& e) {
        if (cls) return layout_cls(m, e);
        if (pool) return layout_pool(m, e);
        return layout_generic(m, e);
    }

    bool stage(std::unique_ptr<Mmproj> mp, VisionResidency req, bool pinned, std::string& e,
               bool stream_layers = false, bool logs = false) {
        if (!mp) { e = "no vision/mmproj source"; return false; }
        if (pinned) { e = "--vision-cache pinned is mistral5-only"; return false; }
        reset_stage();
        movement_logs_ = logs;   // --vision-cache passed for the model, any mode; defaulted auto stays silent
        if (!detect(*mp, e)) return false;
        if (!layout_for(*mp, e)) return false;
        if (req == VisionResidency::Disk) return stage_disk(std::move(mp), e);
        if (req == VisionResidency::Dynamic) {
            // mistral5's dynamic: the minimal disk staging at load (mapped source plus the pinned slabs); each
            // attach() then builds or drops the resident image as live host RAM allows
            if (!stage_disk(std::move(mp), e)) return false;
            residency_ = VisionResidency::Dynamic;
            dynamic_ = true;
            stream_layers_req_ = stream_layers;
            return true;
        }
        // auto is the upstream staging: the resident image, page-locked preferred with a pageable fallback; ram asks
        // for the pageable image only
        if (!stage(*mp, req == VisionResidency::Auto, e, stream_layers)) return false;
        residency_ = VisionResidency::Ram;
        return true;
    }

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

    // Disk gather for one chunk into a staging slab: zero it (padding and derived zeros stay zero, as in the RAM
    // fill), then fill the globals head or one layer from the mapped source with the shared fill functions.
    bool fill_slab(int sl, size_t chunk_start, size_t len, std::string& e) {
        std::memset(slabs[sl], 0, len);
        if (chunk_start == 0) return fill_globals(*source_, Writer{slabs[sl], 0}, e);
        for (int l = 0; l < layers; ++l)
            if (LO[(size_t) l].ln1w == chunk_start) return fill_layer(*source_, l, Writer{slabs[sl], chunk_start}, e);
        e = "disk gather: chunk start matches no layer";
        return false;
    }
    // Disk attach upload: globals head plus (non-pooled) every layer, per chunk through alternating slabs on
    // copy_stream; a slab is refilled only after its previous copy is recorded done. The pooled tower uploads
    // only its head here -- its layers stream per layer from run_pool.
    bool upload_disk(uint8_t* arena, std::string& e) {
        std::vector<std::pair<size_t, size_t>> chunks;
        chunks.push_back({0, first_layer_off()});
        if (!pool)
            for (int l = 0; l < layers; ++l) {
                const auto [s, en] = layer_span(l);
                chunks.push_back({s, en - s});
            }
        for (size_t i = 0; i < chunks.size(); ++i) {
            const int sl = (int) (i & 1);
            if (i >= 2 && cudaEventSynchronize(copied[sl]) != cudaSuccess) {
                fail(std::string("disk gather: ") + cudaGetErrorString(cudaGetLastError()));
                return false;
            }
            std::string fe;
            if (!fill_slab(sl, chunks[i].first, chunks[i].second, fe)) { fail(fe); return false; }
            const cudaError_t ce = cudaMemcpyAsync(arena + chunks[i].first, slabs[sl], chunks[i].second,
                                                   cudaMemcpyHostToDevice, copy_stream);
            if (ce != cudaSuccess) { fail(std::string("disk gather: ") + cudaGetErrorString(ce)); return false; }
            if (cudaEventRecord(copied[sl], copy_stream) != cudaSuccess) {
                fail(std::string("disk gather: ") + cudaGetErrorString(cudaGetLastError()));
                return false;
            }
        }
        if (cudaStreamSynchronize(copy_stream) != cudaSuccess) {
            fail(std::string("disk gather: ") + cudaGetErrorString(cudaGetLastError()));
            return false;
        }
        return true;
    }

    bool attach(void* base, size_t bytes, int max_tokens, std::string& e) {
        if (dynamic_) dynamic_tick();
        // a resident image serves the attach; without one the disk staging (mapped source plus slabs) must be there
        if (!image && (!source_ || !slabs[0] || !slabs[1])) {
            e = "the encoder weights are not staged";
            return false;
        }
        if (max_tokens <= 0 || max_tokens > INT_MAX / (K * K)) { e = "invalid max_tokens"; return false; }
        if (!create(e)) return false;
        const int new_nmax = max_tokens * K * K;
        const Work w = work((size_t) new_nmax);
        const size_t minimum = minimum_weights() + w.total();
        const size_t resident = resident_weights() + w.total();
        if (bytes < minimum) { e = "the encoder's device region is too small"; return false; }
        layerwise = streamable && image != nullptr && bytes < resident;   // no image: the full gather, not two slots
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
        if (!image) {
            if (!upload_disk(arena, e)) return false;
        } else {
            CK(cudaMemcpyAsync(arena, image, (pool || layerwise) ? o_layers : wbytes, cudaMemcpyHostToDevice, stream));
        }
        // the padding columns of q, k, v stay zero for good: the kernels write columns 0..71 only
        if (DP != D) {
            CK(cudaMemsetAsync(qh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(kh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
            CK(cudaMemsetAsync(vh, 0, (size_t) H * nmax * DP * sizeof(__half), stream));
        }
        CK(cudaStreamSynchronize(stream));
        guard.ok = true;
        // LOCAL FEATURE (LOCAL-FEATURES.md section 2, vision room): the attach is logged -- the weights' move onto
        // the card and their source, the resident image or the disk gather.
        if (movement_logs_)
            basalt::log::info("basalt vision", "encoder weights to the card: %.2f GiB from %s%s",
                              (double) ((pool || layerwise) ? o_layers : wbytes) / 1073741824.0,
                              image ? (image_pinned ? "the page-locked image" : "the pageable image") : "the mapped pack",
                              layerwise ? ", a layer at a time through two slots"
                                        : pool ? ", the layers stream from the image while it reads" : "");
        return true;
    }

    void detach() {
        const basalt::core::OnDevice od(device);
        if (stream) cudaStreamSynchronize(stream);
        // dynamic residency is also judged here: at detach the request's own allocations (KV cells, borrowed
        // expert-cache room, prompt buffers) are all live, so the reading sees the pressure an attach-time
        // tick cannot -- the load probe attaches before the engine has pinned its share.
        if (dynamic_) dynamic_tick();
        // LOCAL FEATURE (LOCAL-FEATURES.md section 2, vision room): the detach is logged -- the weights stay where
        // they were staged, the resident image or the disk gather, until the next attach.
        if (arena && movement_logs_)
            basalt::log::info("basalt vision", "encoder detached; its weights stay %s",
                              image ? (image_pinned ? "the page-locked image" : "the pageable image") : "the disk gather");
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
        free_slabs();
        source_.reset();
        movement_logs_ = false;   // init has no --vision-cache mode
        if (!stage(m, false, e)) return false;
        residency_ = VisionResidency::Ram;   // the plain stage always fills the resident image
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
        CK(cudaMemcpyAsync(in, patches.data(), patches.size() * 4, cudaMemcpyHostToDevice, stream));
        if (!gemm_f32(in, pair ? wpatch2 : wpatch, x, n, E, pair ? 1536 : 768)) return false;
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
            launch_layernorm(x, y.ln1w, y.ln1b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wqkv, g, n, 3 * E, E)) return false;
            if (hy4) launch_qkv_plain(g, y.bqkv, qh, kh, vh, n, stream);
            else launch_qkv_epilogue(g, y.bqkv, rope, qh, kh, vh, n, stream);
            launch_attention(qh, kh, vh, act, n, 0, n, D, scale_log2, stream);
            if (!gemm_bf16(act, y.wo, g, n, E, E)) return false;
            launch_bias_residual(x, g, y.bo, n, E, stream);
            if (!host_tap("ffn_inp." + std::to_string(l), x, (size_t) n * E, false)) return false;
            launch_layernorm(x, y.ln2w, y.ln2b, act, n, E, eps, stream);
            if (!gemm_bf16(act, y.wup, g, n, F, E)) return false;
            launch_bias_gelu(g, y.bup, act, n, F, stream);
            if (!gemm_bf16(act, y.wdown, g, n, E, F)) return false;
            launch_bias_residual(x, g, y.bdown, n, E, stream);
            if (layerwise) {
                CK(cudaEventRecord(done[l & 1], stream));
                if (l + 2 < layers && !issue(l + 2)) return false;
            }
            if (!host_tap("layer_out." + std::to_string(l), x, (size_t) n * E, false)) return false;
        }
        if (hy4) launch_rmsnorm(x, postw, act, n, eps, stream);
        else launch_layernorm(x, postw, postb, act, n, E, eps, stream);
        if (!host_tap("post_ln", act, (size_t) n * E, true)) return false;
        if (!gemm_bf16(act, wm0, g, m, 4 * E, 4 * E)) return false;
        if (hy4) launch_bias_gelu_erf(g, bm0, act, m, 4 * E, stream);
        else launch_bias_gelu(g, bm0, act, m, 4 * E, stream);
        if (!gemm_bf16(act, wm2, g, m, proj, 4 * E)) return false;
        if (hy4) launch_bias_copy_lines(g, bm2, newline, d_out, m, proj, ow, stream);
        else launch_bias_copy(g, bm2, d_out, m, proj, stream);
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
            if (!image) {
                // fill this slot's slab from the mapped source first (the previous copy out of it is spent),
                // then stream the slab in once the slot's previous layer is done
                CK(cudaStreamSynchronize(copy_stream));
                std::string fe;
                if (!fill_slab(sl, o_layers + (size_t) l * layer_bytes, layer_bytes, fe)) { fail(fe); return false; }
                CK(cudaStreamWaitEvent(copy_stream, done[sl], 0));
                CK(cudaMemcpyAsync(L[sl].ln1w, slabs[sl], layer_bytes, cudaMemcpyHostToDevice, copy_stream));
                CK(cudaEventRecord(copied[sl], copy_stream));
                return true;
            }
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

bool CudaEncoder::share_stage(const CudaEncoder& source, std::string& err) {
    // a dynamic source that has not built its image yet gets one chance to before the share needs it
    if (source.impl_->dynamic_ && !source.impl_->image) source.impl_->dynamic_tick();
    // a disk source (or a dynamic one still under the margin) has no resident image to share: serial encoding only
    if (!source.impl_->image) { err = "the source encoder has no staged weights"; return false; }
    return impl_->share_stage(*source.impl_, err);
}
void CudaEncoder::note_engine_ready() {
    impl_->engine_ready_ = true;
}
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

bool parse_vision_residency(const std::string& value, VisionResidency& out, std::string& err) {
    if (value == "auto") { out = VisionResidency::Auto; return true; }
    if (value == "ram") { out = VisionResidency::Ram; return true; }
    if (value == "disk") { out = VisionResidency::Disk; return true; }
    if (value == "dynamic") { out = VisionResidency::Dynamic; return true; }
    err = "unknown --vision-cache value: " + value;
    return false;
}

const char* vision_residency_name(VisionResidency residency) {
    switch (residency) {
        case VisionResidency::Auto: return "auto";
        case VisionResidency::Ram: return "ram";
        case VisionResidency::Disk: return "disk";
        case VisionResidency::Dynamic: return "dynamic";
    }
    return "auto";
}

bool CudaEncoder::stage(const Mmproj& mp, bool pinned, std::string& err, bool stream_layers) {
    impl_->movement_logs_ = false;   // the old signature never logs movement, success or refusal
    if (!impl_->stage(mp, pinned, err, stream_layers)) return false;
    impl_->residency_ = VisionResidency::Ram;
    return true;
}
bool CudaEncoder::stage(std::unique_ptr<Mmproj> mp, VisionResidency residency, bool pinned, std::string& err,
                        bool stream_layers, bool logs) {
    if (!impl_->stage(std::move(mp), residency, pinned, err, stream_layers, logs)) {
        impl_->movement_logs_ = false;   // a refused stage earns no logs
        return false;
    }
    return true;
}
VisionResidency CudaEncoder::residency() const {
    // dynamic reports what it currently is: the resident image when built, the disk gather otherwise
    return impl_->residency_ == VisionResidency::Dynamic
               ? (impl_->image ? VisionResidency::Ram : VisionResidency::Disk)
               : impl_->residency_;
}
bool CudaEncoder::movement_logs() const { return impl_->movement_logs_; }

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
