// src/models/museglimmer/vision/encoder_impl.hpp - ImageEncoder::Impl and staging/execution helpers for encoder.cpp.
#pragma once

namespace {

constexpr int kTypeF32 = 0, kTypeBF16 = 30, kTypeNvfp4 = 45, kTypeMxfp8 = 46;
constexpr int kPatchRow = 2 * 3 * 14 * 14;
constexpr int kChunk = 2048;                    // rows of a product's chunk
constexpr int kTurnLayers = 10;                  // layers between two turns of the other sessions
constexpr int kMaxBatch = 32;                     // pictures or frame pairs in one pass of the tower
constexpr int kWindow = 32;                      // patches a window side
constexpr uint64_t kCublasWorkspace = 32ull << 20;

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }
uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (K / 128) * 132; }
uint64_t planes_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * K / 2 + (uint64_t) rows * K / 16; }

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

bool is_pin_refusal(cudaError_t status) {
    return status == cudaErrorMemoryAllocation || status == cudaErrorOperatingSystem ||
           status == cudaErrorNotSupported;
}

float bf16f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

// a layer's slices in the staged image and in a device layer buffer
struct Slices {
    uint64_t ln1w, ln1b, ln2w, ln2b, qkv, qkv_b, out, out_b, up, up_b, down, down_b, bytes;
};

struct ImageEncoder::Impl {
    Geometry g;
    Slices ls{};
    // the globals' offsets
    uint64_t g_patch = 0, g_pos = 0, g_pre_w = 0, g_pre_b = 0, g_post_w = 0, g_post_b = 0, g_fc1 = 0, g_fc2 = 0, g_proj = 0,
             g_bytes = 0;              // the ones a picture needs before its last layer; the adapter's follow them
    uint64_t g_tail = 0;           // the adapter's bytes (g_fc1, g_fc2 and g_proj count from their start)
    std::vector<float> up_scale;   // each layer's fc1 tensor scale
    uint8_t* host = nullptr;       // staged host image: globals, the adapter, then every layer
    uint64_t host_bytes = 0;
    bool weights_pinned = false;
    bool owns_host = true;
    int device = -1;
    float inv_freq[24] = {};

    basalt::vision::RegionLender lender;
    std::span<uint8_t> scratch;
    std::function<bool()> turn;
    bool lent = false;
    bool reuse_logged = false;
    uint8_t* base = nullptr;       // the open region
    uint8_t* owned = nullptr;      // only a separate allocation goes back to the driver
    int region_patches = 0;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t start = nullptr, ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = nullptr;

    struct Region {
        uint8_t *globals, *layer[2];
        uint8_t* tail;           // the adapter's weights, over the layers' buffers once the last layer is done
        uint16_t* fc1w;          // [F][W] bf16
        float* x;                // [n][W]
        uint8_t* big1;           // q, k, v fp16 [3][n][W]; the patch rows; the shuffled rows; the projection
        uint8_t* big2;           // the attention's rows fp32 [n][W]; the raster embedding; the adapter's products
        float* cbuf;             // [kChunk][max(3W, F)]
        uint8_t* act;            // MXFP8 planes [kChunk][max(W, F)]
        uint16_t* hb;            // [kChunk][W] bf16
        uint8_t* rgb;            // two frames, over fc1w: read before the first layer
        int32_t* order;          // [n] the window order's raster patches
        int32_t* at;             // [n] each raster patch's place in it
        AttnBlock* blocks;       // window blocks, then frame blocks
        float* inv;              // [24]
        int32_t* bounds;         // [2]
        int32_t* blk_off;        // [2]
        void* ws;
        uint64_t bytes;
        uint64_t big1_bytes, big2_bytes;
    };
    static int max_blocks(int n) { return n / 64 + 2 * (n / (kWindow * kWindow) + 2) + n / kWindow + 64; }
    Region carve(uint8_t* at, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = at ? at + o : nullptr;
            o += align(b);
            return p;
        };
        const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, m = n / 4;
        r.globals = take(g_bytes);
        const int wide = std::max(3 * W, F);
        const uint64_t rgb = (uint64_t) 2 * n * 14 * 14 * 3, layers_at = o;
        r.tail = r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.fc1w = (uint16_t*) take(std::max((uint64_t) F * W * 2, rgb));
        r.rgb = (uint8_t*) r.fc1w;
        r.cbuf = (float*) take((uint64_t) kChunk * wide * 4);
        r.act = take(mx::act_bytes(kChunk, std::max(W, F)));
        r.hb = (uint16_t*) take((uint64_t) kChunk * W * 2);
        o = std::max(o, layers_at + align(g_tail));
        r.x = (float*) take((uint64_t) n * W * 4);
        r.big1_bytes = std::max({(uint64_t) 3 * n * W * 2, (uint64_t) n * kPatchRow * 4, (uint64_t) m * E * 4,
                                 (uint64_t) m * 4 * W * 2});
        r.big1 = take(r.big1_bytes);
        r.big2_bytes = std::max({(uint64_t) n * W * 4, (uint64_t) m * P * 4});
        r.big2 = take(r.big2_bytes);
        r.order = (int32_t*) take((uint64_t) n * 4);
        r.at = (int32_t*) take((uint64_t) n * 4);
        r.blocks = (AttnBlock*) take((uint64_t) 2 * max_blocks(n) * sizeof(AttnBlock));
        r.inv = (float*) take(24 * 4);
        r.bounds = (int32_t*) take(8);
        r.blk_off = (int32_t*) take(8);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }

    ~Impl() {
        drop();
        const core::OnDevice on(device);
        if (blas) cublasDestroy(blas);
        if (start) cudaEventDestroy(start);
        for (int i = 0; i < 2; ++i) {
            if (ready[i]) cudaEventDestroy(ready[i]);
            if (freed[i]) cudaEventDestroy(freed[i]);
        }
        if (s) cudaStreamDestroy(s);
        if (cs) cudaStreamDestroy(cs);
        if (host && owns_host) (void) free_staged_weights(host, weights_pinned);
    }
    void drop() {
        if (!base) return;
        const core::OnDevice on(device);
        if (s) cudaStreamSynchronize(s);
        if (cs) cudaStreamSynchronize(cs);
        if (owned) cudaFree(owned);
        owned = nullptr;
        base = nullptr;
        region_patches = 0;
    }
    ImageEncoder::ResourceResult open(int n, std::string& err) {
        const core::OnDevice on(device);
        if (!on.ok()) {
            err = "selecting the encoder's device";
            return ImageEncoder::ResourceResult::Error;
        }
        if (base && region_patches >= n) return ImageEncoder::ResourceResult::Ready;
        drop();
        const uint64_t bytes = carve(nullptr, n).bytes;
        if (bytes <= scratch.size()) {
            lent = true;
            base = scratch.data();
            if (!reuse_logged) {
                basalt::log::info("basalt museglimmer", "image encoder reuses %llu MiB of %llu MiB of prompt scratch",
                                  (unsigned long long) (bytes >> 20), (unsigned long long) (scratch.size() >> 20));
                reuse_logged = true;
            }
        } else {
            scratch = {};   // making room can free the prompt allocation
            if (lender.room) {
                lent = true;
                if (!lender.room(bytes, err)) return ImageEncoder::ResourceResult::NoRoom;
            }
            const cudaError_t alloc = cudaMalloc((void**) &owned, bytes);
            if (alloc != cudaSuccess) {
                (void) cudaGetLastError();
                owned = nullptr;
                err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) + " MiB)";
                return alloc == cudaErrorMemoryAllocation ? ImageEncoder::ResourceResult::NoRoom
                                                          : ImageEncoder::ResourceResult::Error;
            }
            base = owned;
        }
        region_patches = n;
        const Region r = carve(base, n);
        const bool ok = cuda_ok(cudaMemcpyAsync(r.globals, host, g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err) &&
                        cuda_ok(cudaMemcpyAsync(r.inv, inv_freq, sizeof inv_freq, cudaMemcpyHostToDevice, s),
                                "the encoder's tables", err) &&
                        cuda_ok(cudaStreamSynchronize(s), "the encoder's weights", err);
        return ok ? ImageEncoder::ResourceResult::Ready : ImageEncoder::ResourceResult::Error;
    }
};

static ImageEncoder::ResourceResult init_execution(ImageEncoder::Impl& m, int device, std::string& err) {
    m.device = device;
    const core::OnDevice on(device);
    if (!on.ok()) {
        err = "selecting the encoder's device";
        return ImageEncoder::ResourceResult::Error;
    }
    const auto setup = [&](cudaError_t e, const char* what) {
        if (e == cudaSuccess) return ImageEncoder::ResourceResult::Ready;
        err = std::string(what) + ": " + cudaGetErrorString(e);
        return e == cudaErrorMemoryAllocation ? ImageEncoder::ResourceResult::NoRoom : ImageEncoder::ResourceResult::Error;
    };
    ImageEncoder::ResourceResult result = setup(cudaStreamCreateWithFlags(&m.s, cudaStreamNonBlocking), "stream");
    if (result == ImageEncoder::ResourceResult::Ready)
        result = setup(cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking), "stream");
    if (result == ImageEncoder::ResourceResult::Ready)
        result = setup(cudaEventCreateWithFlags(&m.start, cudaEventDisableTiming), "event");
    for (int i = 0; result == ImageEncoder::ResourceResult::Ready && i < 2; ++i) {
        result = setup(cudaEventCreateWithFlags(&m.ready[i], cudaEventDisableTiming), "event");
        if (result == ImageEncoder::ResourceResult::Ready)
            result = setup(cudaEventCreateWithFlags(&m.freed[i], cudaEventDisableTiming), "event");
    }
    if (result == ImageEncoder::ResourceResult::Ready) {
        const cublasStatus_t s = cublasCreate(&m.blas);
        if (s != CUBLAS_STATUS_SUCCESS) {
            err = "cublasCreate: cuBLAS status " + std::to_string((int) s);
            result = s == CUBLAS_STATUS_ALLOC_FAILED ? ImageEncoder::ResourceResult::NoRoom
                                                     : ImageEncoder::ResourceResult::Error;
        }
    }
    const auto blas_setup = [&](cublasStatus_t s, const char* what) {
        if (s == CUBLAS_STATUS_SUCCESS) return ImageEncoder::ResourceResult::Ready;
        err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
        return s == CUBLAS_STATUS_ALLOC_FAILED ? ImageEncoder::ResourceResult::NoRoom : ImageEncoder::ResourceResult::Error;
    };
    if (result == ImageEncoder::ResourceResult::Ready) result = blas_setup(cublasSetStream(m.blas, m.s), "cublasSetStream");
    if (result == ImageEncoder::ResourceResult::Ready)
        result = blas_setup(cublasSetMathMode(m.blas, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (result == ImageEncoder::ResourceResult::NoRoom) {
        const cudaError_t last = cudaGetLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
            err = std::string("initializing the image encoder: ") + cudaGetErrorString(last);
            return ImageEncoder::ResourceResult::Error;
        }
    }
    return result;
}

bool alloc_staged_weights(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error) {
    ptr = nullptr;
    pinned = false;
    if (bytes == 0) {
        err = "staging the encoder's weights: empty allocation";
        return false;
    }
    void* raw = nullptr;
    const cudaError_t status = simulated_pin_error != 0
                                   ? static_cast<cudaError_t>(simulated_pin_error)
                                   : cudaHostAlloc(&raw, (size_t) bytes, cudaHostAllocPortable);
    if (status == cudaSuccess) {
        ptr = static_cast<uint8_t*>(raw);
        pinned = true;
        return true;
    }
    if (!is_pin_refusal(status)) {
        err = "pinning the encoder's weights: " + core::cuda_error_text(status);
        return false;
    }
    if (simulated_pin_error == 0) (void) cudaGetLastError();
    ptr = static_cast<uint8_t*>(platform::alloc_aligned((size_t) bytes, 4096));
    if (ptr == nullptr) {
        err = "staging the encoder's weights: " + core::cuda_error_text(status) +
              " (pageable fallback failed)" + platform::commit_headroom_note();
        return false;
    }
    basalt::log::warn("basalt museglimmer",
                      "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                      (double) bytes / 1048576.0, core::cuda_error_text(status).c_str());
    return true;
}

int free_staged_weights(uint8_t*& ptr, bool& pinned) {
    if (ptr == nullptr) {
        pinned = false;
        return (int) cudaSuccess;
    }
    const cudaError_t status = pinned ? cudaFreeHost(ptr) : (platform::free_aligned(ptr), cudaSuccess);
    ptr = nullptr;
    pinned = false;
    return (int) status;
}

