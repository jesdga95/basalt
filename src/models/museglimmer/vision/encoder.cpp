// src/models/museglimmer/vision/encoder.cpp - see encoder.hpp.
#include "models/museglimmer/vision/encoder.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/vision/preprocess.hpp"
#include "models/museglimmer/vision/kernels.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <future>
#include <iterator>

namespace basalt::models::museglimmer::vision {

namespace mx = basalt::prefill::mxfp8;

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
    uint8_t* host = nullptr;       // staged host image: globals, the adapter, then every layer (null when resident)
    uint8_t* dev = nullptr;        // optional: the same layout resident in VRAM on `device`
    uint16_t* fc1_w = nullptr;     // resident only: [layers][ff][width] BF16 widened once at stage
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
    bool keep_region = false;      // an offloaded resident encoder keeps its region between pictures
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
        if (fc1_w) cudaFree(fc1_w);
        if (dev) cudaFree(dev);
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
        const bool ok = (dev ? true : cuda_ok(cudaMemcpyAsync(r.globals, host, g_bytes, cudaMemcpyHostToDevice, s),
                                              "the encoder's weights", err)) &&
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

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

bool ImageEncoder::weights_pinned() const { return impl_ && impl_->weights_pinned; }
void ImageEncoder::set_fail_pinned_weights(bool fail) { fail_pinned_weights_ = fail; }

const Geometry& ImageEncoder::geometry() const { return impl_->g; }
void ImageEncoder::set_lender(basalt::vision::RegionLender lender, std::span<uint8_t> scratch) {
    if (!impl_) return;
    impl_->lender = std::move(lender);
    impl_->scratch = scratch;
}
void ImageEncoder::set_turn(std::function<bool()> turn) {
    if (impl_) impl_->turn = std::move(turn);
}
uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }
bool ImageEncoder::weights_on_device() const { return impl_ && impl_->dev != nullptr; }
uint64_t ImageEncoder::region_bytes(int cells) const { return impl_ ? vision::region_bytes(impl_->g, cells) : 0; }

void ImageEncoder::release() {
    if (!impl_) return;
    if (impl_->keep_region && impl_->base) return;
    impl_->drop();
    impl_->scratch = {};
    if (impl_->lent) {
        impl_->lent = false;
        if (impl_->lender.give_back) impl_->lender.give_back();
    }
}

namespace {
struct Want {
    std::string name;
    int type;
    uint64_t bytes;   // as stored
    uint64_t ImageEncoder::Impl::*at;
    bool widen;
};
}  // namespace

// The globals' offsets in the staged image (the patch embedding, the position table and the norms widened to fp32: the
// pixels and the stream are fp32), the adapter and projection after them (BF16 as stored), and a layer's slices.
static std::vector<Want> lay_out(ImageEncoder::Impl& m) {
    const Geometry& g = m.g;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, G = g.grid;
    using I = ImageEncoder::Impl;
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * kPatchRow * 2, &I::g_patch, true},
        {"v.position_embd", kTypeBF16, (uint64_t) G * G * W * 2, &I::g_pos, true},
        {"v.ln_pre.weight", kTypeBF16, (uint64_t) W * 2, &I::g_pre_w, true},
        {"v.ln_pre.bias", kTypeBF16, (uint64_t) W * 2, &I::g_pre_b, true},
        {"v.ln_post.weight", kTypeBF16, (uint64_t) W * 2, &I::g_post_w, true},
        {"v.ln_post.bias", kTypeBF16, (uint64_t) W * 2, &I::g_post_b, true},
        {"v.adapter_fc1", kTypeBF16, (uint64_t) P * 4 * W * 2, &I::g_fc1, false},
        {"v.adapter_fc2", kTypeBF16, (uint64_t) P * P * 2, &I::g_fc2, false},
        {"v.projection", kTypeBF16, (uint64_t) E * P * 2, &I::g_proj, false},
    };
    m.g_bytes = m.g_tail = 0;
    for (Want& w : globals) {
        uint64_t& part = w.widen ? m.g_bytes : m.g_tail;
        m.*w.at = part;
        part += align(w.widen ? w.bytes * 2 : w.bytes);
    }
    Slices& ls = m.ls;
    uint64_t o = 0;
    auto slice = [&](uint64_t b) {
        const uint64_t at = o;
        o += align(b);
        return at;
    };
    ls.ln1w = slice((uint64_t) W * 4);
    ls.ln1b = slice((uint64_t) W * 4);
    ls.ln2w = slice((uint64_t) W * 4);
    ls.ln2b = slice((uint64_t) W * 4);
    ls.qkv = slice(mx8_bytes(3 * W, W));
    ls.qkv_b = slice((uint64_t) 3 * W * 4);
    ls.out = slice(mx8_bytes(W, W));
    ls.out_b = slice((uint64_t) W * 4);
    ls.up = slice(planes_bytes(F, W));
    ls.up_b = slice((uint64_t) F * 4);
    ls.down = slice(mx8_bytes(W, F));
    ls.down_b = slice((uint64_t) W * 4);
    ls.bytes = o;
    return globals;
}

uint64_t region_bytes(const Geometry& g, int cells) {
    ImageEncoder::Impl m;
    m.g = g;
    lay_out(m);
    return m.carve(nullptr, cells > 0 ? 4 * cells : g.max_patches()).bytes;
}

uint64_t weights_bytes(const Geometry& g) {
    ImageEncoder::Impl m;
    m.g = g;
    lay_out(m);
    return m.g_bytes + m.g_tail + (uint64_t) g.layers * m.ls.bytes;
}

uint64_t resident_bytes(const Geometry& g) {
    const uint64_t weights = weights_bytes(g);
    const uint64_t fc1 = (uint64_t) g.layers * (uint64_t) g.ff * (uint64_t) g.width * 2;
    return weights + fc1 + region_bytes(g) + (4ull << 20);
}

static bool read_weights(ImageEncoder::Impl* m, int fd, const TensorFind& find,
                         const std::vector<Want>& globals, std::string& err) {
    const Geometry& g = m->g;
    const Slices& ls = m->ls;
    const int W = g.width, F = g.ff;
    std::vector<uint16_t> tmp;
    auto read = [&](const std::string& name, int type, uint64_t bytes, uint8_t* dst, bool widen) {
        int t = 0;
        uint64_t off = 0, n = 0;
        if (!find(name, t, off, n) || t != type || n != bytes) {
            err = name + ": missing or not of the tower's shape";
            return false;
        }
        uint8_t* into = dst;
        if (widen) {
            tmp.resize(bytes / 2);
            into = (uint8_t*) tmp.data();
        }
        if (!platform::pread_all(fd, into, bytes, off)) {
            err = "reading " + name + " failed";
            return false;
        }
        if (widen) {
            float* f = (float*) dst;
            for (size_t i = 0; i < tmp.size(); ++i) f[i] = bf16f(tmp[i]);
        }
        return true;
    };
    for (const Want& w : globals)
        if (!read(w.name, w.type, w.bytes, m->host + (w.widen ? 0 : m->g_bytes) + (*m).*w.at, w.widen)) return false;
    m->up_scale.resize((size_t) g.layers);
    for (int l = 0; l < g.layers; ++l) {
        uint8_t* b = m->host + m->g_bytes + m->g_tail + (uint64_t) l * ls.bytes;
        const std::string p = "v.blk." + std::to_string(l) + ".";
        float s2 = 0.f;
        if (!read(p + "ln1.weight", kTypeBF16, (uint64_t) W * 2, b + ls.ln1w, true) ||
            !read(p + "ln1.bias", kTypeBF16, (uint64_t) W * 2, b + ls.ln1b, true) ||
            !read(p + "ln2.weight", kTypeBF16, (uint64_t) W * 2, b + ls.ln2w, true) ||
            !read(p + "ln2.bias", kTypeBF16, (uint64_t) W * 2, b + ls.ln2b, true) ||
            !read(p + "attn_qkv.weight", kTypeMxfp8, mx8_bytes(3 * W, W), b + ls.qkv, false) ||
            !read(p + "attn_qkv.bias", kTypeBF16, (uint64_t) 3 * W * 2, b + ls.qkv_b, true) ||
            !read(p + "attn_out.weight", kTypeMxfp8, mx8_bytes(W, W), b + ls.out, false) ||
            !read(p + "attn_out.bias", kTypeBF16, (uint64_t) W * 2, b + ls.out_b, true) ||
            !read(p + "ffn_up.weight", kTypeNvfp4, planes_bytes(F, W), b + ls.up, false) ||
            !read(p + "ffn_up.scale", kTypeF32, 4, (uint8_t*) &s2, false) ||
            !read(p + "ffn_up.bias", kTypeBF16, (uint64_t) F * 2, b + ls.up_b, true) ||
            !read(p + "ffn_down.weight", kTypeMxfp8, mx8_bytes(W, F), b + ls.down, false) ||
            !read(p + "ffn_down.bias", kTypeBF16, (uint64_t) W * 2, b + ls.down_b, true))
            return false;
        if (!std::isfinite(s2) || s2 <= 0.f) {
            err = p + "ffn_up.scale is not a positive number";
            return false;
        }
        m->up_scale[(size_t) l] = s2;
    }
    return true;
}

bool ImageEncoder::stage(const Geometry& g, int fd, const TensorFind& find, std::string& err, int device, bool resident) {
    auto m = std::make_unique<Impl>();
    if (device < 0 && cudaGetDevice(&device) != cudaSuccess) {
        err = "cannot read the current CUDA device";
        return false;
    }
    m->device = device;
    const core::OnDevice on(device);
    m->g = g;
    const std::vector<Want> globals = lay_out(*m);
    const Slices& ls = m->ls;
    m->host_bytes = m->g_bytes + m->g_tail + (uint64_t) g.layers * ls.bytes;
    if (!alloc_staged_weights(m->host, m->weights_pinned, m->host_bytes, err,
                              fail_pinned_weights_ ? (int) cudaErrorMemoryAllocation : 0))
        return false;
    // Only the caller touches CUDA. The CPU reader owns the staged payload and scales
    // until get() joins it, including when stream or cuBLAS setup fails.
    auto weights = std::async(std::launch::async | std::launch::deferred, [&] {
        return read_weights(m.get(), fd, find, globals, err);
    });
    // the rotary frequencies as the reference makes them in float: 1 / theta^(2j / 48)
    for (int j = 0; j < 24; ++j) m->inv_freq[j] = 1.0f / std::pow(g.theta, (float) (2 * j) / 48.0f);
    std::string init_error;
    const ResourceResult initialized = init_execution(*m, device, init_error);
    if (!weights.get()) return false;
    if (initialized != ResourceResult::Ready) {
        err = init_error;
        return false;
    }
    if (resident) {
        if (cudaMalloc((void**) &m->dev, m->host_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "no device memory for the image encoder's weights (" +
                  std::to_string((unsigned long long) (m->host_bytes >> 20)) + " MiB)";
            return false;
        }
        if (cudaMemcpy(m->dev, m->host, m->host_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "the image encoder's weights cannot be copied to the device";
            return false;
        }
        // Widen every layer's NVFP4 fc1 weights to BF16 once into VRAM, so an encode does not rewrite them per layer.
        // Failed allocation falls back to the per-encode widening in the region.
        const size_t fc1_layer = (size_t) g.ff * (size_t) g.width;
        if (cudaMalloc((void**) &m->fc1_w, (size_t) g.layers * fc1_layer * 2) != cudaSuccess) {
            (void) cudaGetLastError();
            m->fc1_w = nullptr;
        } else {
            for (int l = 0; l < g.layers; ++l)
                launch_nvfp4_bf16(m->dev + m->g_bytes + m->g_tail + (uint64_t) l * ls.bytes + ls.up, g.ff, g.width,
                                  m->fc1_w + (size_t) l * fc1_layer, m->s);
            if (cudaStreamSynchronize(m->s) != cudaSuccess) {
                (void) cudaGetLastError();
                cudaFree(m->fc1_w);
                m->fc1_w = nullptr;
            }
        }
        (void) free_staged_weights(m->host, m->weights_pinned);
        m->host = nullptr;
        m->keep_region = true;
    }
    impl_ = std::move(m);
    {
        // Load the card's cuBLAS and encoder kernels before the first picture: a cold first encode pays driver and
        // kernel setup that does not belong on a request. The resident region stays open; the host-staged path gives
        // its transient region back.
        Rgb pic;
        pic.w = pic.h = 448;
        pic.px.assign((size_t) pic.w * pic.h * 3, 127);
        std::vector<float> rows;
        std::string werr;
        if (!run(pic, nullptr, 1, rows, werr))
            basalt::log::warn("basalt museglimmer", "image encoder warmup failed: %s", werr.c_str());
        if (!resident) release();
    }
    return true;
}

ImageEncoder::ResourceResult ImageEncoder::stage_shared(const ImageEncoder& source, int device, std::string& err) {
    if (impl_) {
        if (!impl_->owns_host && source.impl_ && source.impl_->owns_host && impl_->host == source.impl_->host &&
            impl_->device == device)
            return ResourceResult::Ready;
        err = "a shared image encoder requires the same staged weights and device";
        return ResourceResult::Error;
    }
    if (!source.impl_ || !source.impl_->owns_host || device < 0) {
        err = "a primary staged image encoder is required for sharing";
        return ResourceResult::Error;
    }
    auto m = std::make_unique<Impl>();
    m->g = source.impl_->g;
    m->ls = source.impl_->ls;
    m->g_patch = source.impl_->g_patch;
    m->g_pos = source.impl_->g_pos;
    m->g_pre_w = source.impl_->g_pre_w;
    m->g_pre_b = source.impl_->g_pre_b;
    m->g_post_w = source.impl_->g_post_w;
    m->g_post_b = source.impl_->g_post_b;
    m->g_fc1 = source.impl_->g_fc1;
    m->g_fc2 = source.impl_->g_fc2;
    m->g_proj = source.impl_->g_proj;
    m->g_bytes = source.impl_->g_bytes;
    m->g_tail = source.impl_->g_tail;
    m->up_scale = source.impl_->up_scale;
    m->host = source.impl_->host;
    m->host_bytes = source.impl_->host_bytes;
    m->weights_pinned = source.impl_->weights_pinned;
    m->owns_host = false;
    std::copy(std::begin(source.impl_->inv_freq), std::end(source.impl_->inv_freq), std::begin(m->inv_freq));
    const ResourceResult initialized = init_execution(*m, device, err);
    if (initialized != ResourceResult::Ready) return initialized;
    impl_ = std::move(m);
    return ResourceResult::Ready;
}

void ImageEncoder::clear_shared() {
    if (impl_ && !impl_->owns_host) impl_.reset();
}

bool ImageEncoder::region_open() const { return impl_ && impl_->base; }
int ImageEncoder::max_patches() const { return impl_ ? impl_->g.max_patches() : 0; }

static bool read_picture(const uint8_t* data, size_t bytes, int max_cells, Rgb& pic, ImagePlan& p, std::string& err) {
    basalt::vision::Image img;
    std::vector<uint8_t> alpha;
    if (!basalt::vision::decode_image(data, bytes, img, err, basalt::vision::kMaxImagePixels, &alpha)) return false;
    Rgb src;
    src.w = img.w;
    src.h = img.h;
    src.px = std::move(img.rgb);
    composite_white(src, alpha);
    p = plan_image(src.w, src.h, max_cells);
    pic = resize_lanczos(src, p.w(), p.h());
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, int& w, int& h, std::string& err) {
    if (!impl_) {
        err = "started without --vision";
        return false;
    }
    Rgb pic;
    ImagePlan p;
    if (!read_picture(data, bytes, impl_->g.max_image_tokens, pic, p, err) || !run(pic, nullptr, 1, rows, err)) return false;
    w = p.w();
    h = p.h();
    n_rows = p.cells();
    return true;
}

bool ImageEncoder::prepare(const uint8_t* data, size_t bytes, Prepared& image, std::string& err) const {
    if (!impl_) {
        err = "started without --vision";
        return false;
    }
    return read_picture(data, bytes, impl_->g.max_image_tokens, image.picture, image.plan, err);
}

ImageEncoder::ResourceResult ImageEncoder::reserve(const Prepared& image, std::string& err) {
    if (!impl_ || image.plan.patches() < 1) {
        err = "an image encoder or picture is not prepared";
        return ResourceResult::Error;
    }
    return impl_->open(image.plan.patches(), err);
}

int ImageEncoder::batch_patches() const {
    return batch_patches_for(impl_ ? impl_->scratch.size() : 0);
}

int ImageEncoder::batch_patches_for(uint64_t scratch_bytes) const {
    if (!impl_) return 0;
    if (impl_->carve(nullptr, 4).bytes > scratch_bytes) return impl_->g.max_patches();   // the room kept for one picture
    int lo = 1, hi = impl_->g.max_patches() / 4;   // cells of 2 x 2 patches
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (impl_->carve(nullptr, 4 * mid).bytes <= scratch_bytes) lo = mid;
        else hi = mid - 1;
    }
    return 4 * lo;
}

bool ImageEncoder::encode_images(std::span<const std::vector<uint8_t>> files,
                                 const std::function<bool(size_t, std::vector<float>&&, int, int, int)>& done, std::string& err) {
    if (!impl_) {
        err = "started without --vision";
        return false;
    }
    const int most = batch_patches();
    std::vector<Rgb> pics;
    std::vector<ImagePlan> plans;
    std::vector<std::vector<float>> rows;
    int held = 0;
    size_t first = 0;
    auto flush = [&] {
        std::vector<Frame> frames;
        for (const Rgb& p : pics) frames.push_back({&p, nullptr});
        if (!run_batch(frames, 1, rows, err)) return false;
        bool on = true;
        for (size_t i = 0; i < pics.size(); ++i) on = done(first + i, std::move(rows[i]), plans[i].cells(), plans[i].w(), plans[i].h()) && on;
        if (!on) {
            err = "stopped after a picture's rows";
            return false;
        }
        first += pics.size();
        pics.clear();
        plans.clear();
        held = 0;
        return true;
    };
    for (const std::vector<uint8_t>& f : files) {
        Rgb pic;
        ImagePlan p;
        if (!read_picture(f.data(), f.size(), impl_->g.max_image_tokens, pic, p, err)) {
            const std::string why = err;
            if (!pics.empty() && !flush()) return false;   // the pictures before it are given first
            err = why;
            return false;
        }
        if (!pics.empty() && ((int) pics.size() == kMaxBatch || held + p.patches() > most) && !flush()) return false;
        held += p.patches();
        pics.push_back(std::move(pic));
        plans.push_back(p);
    }
    return pics.empty() || flush();
}

bool ImageEncoder::encode_frames(const std::vector<uint8_t>& frames, int n, int w, int h, int from,
                                 const std::function<bool(const std::vector<float>&, int)>& group, int& per_group, std::string& err) {
    if (!impl_) {
        err = "started without --vision";
        return false;
    }
    const size_t bytes = (size_t) w * h * 3;
    if (n < 1 || frames.size() < bytes * (size_t) n) {
        err = "a video of no frames";
        return false;
    }
    const Geometry& g = impl_->g;
    per_group = (w / g.video_cell()) * (h / g.video_cell());
    auto frame = [&](int i) {
        Rgb f;
        f.w = w;
        f.h = h;
        f.px.assign(frames.begin() + (ptrdiff_t) (bytes * i), frames.begin() + (ptrdiff_t) (bytes * (i + 1)));
        return f;
    };
    std::vector<std::vector<float>> rows;
    const int pairs = std::clamp(batch_patches() / std::max(1, (w / 14) * (h / 14)), 1, kMaxBatch);
    for (int i = 2 * from; i < n; i += 2 * pairs) {
        std::vector<Rgb> held;
        for (int j = i; j < std::min(i + 2 * pairs, n + n % 2); ++j) held.push_back(frame(std::min(j, n - 1)));
        std::vector<Frame> batch;
        for (size_t j = 0; j < held.size(); j += 2) batch.push_back({&held[j], &held[j + 1]});
        if (!run_batch(batch, g.video_pool, rows, err)) return false;
        bool on = true;
        for (size_t j = 0; j < batch.size(); ++j) on = group(rows[j], per_group) && on;
        if (!on && i + 2 * pairs < n) {
            err = "stopped after a group's rows";
            return false;
        }
    }
    return true;
}

bool ImageEncoder::run(const Rgb& a, const Rgb* b, int pool, std::vector<float>& out, std::string& err, std::vector<float>* shuffled) {
    const Frame f{&a, b};
    std::vector<std::vector<float>> rows;
    if (!run_batch({&f, 1}, pool, rows, err, shuffled)) return false;
    out = std::move(rows[0]);
    return true;
}

bool ImageEncoder::run_batch(std::span<const Frame> frames, int pool, std::vector<std::vector<float>>& out, std::string& err,
                             std::vector<float>* shuffled) {
    if (!impl_) {
        err = "started without --vision";
        return false;
    }
    Impl& m = *impl_;
    const core::OnDevice on(m.device);
    if (!on.ok()) {
        err = "selecting the encoder's device";
        return false;
    }
    const Geometry& g = m.g;
    const int W = g.width, F = g.ff, P = g.proj_hidden, E = g.text_width, H = g.heads;
    const int cell = 28 * pool;
    // a picture's patches are rows [at, at + n) of every buffer of the batch
    struct Pic {
        int gh, gw, at, n, nm;
    };
    std::vector<Pic> pics;
    int n = 0;
    for (const Frame& f : frames) {
        const Rgb& a = *f.a;
        if (pool < 1 || a.w % cell || a.h % cell || a.w < cell || a.h < cell || (f.b && (f.b->w != a.w || f.b->h != a.h))) {
            err = "a frame of whole " + std::to_string(cell) + "-pixel cells, both frames of one size";
            return false;
        }
        const int gh = a.h / 14, gw = a.w / 14;
        if ((int64_t) n + (int64_t) gh * gw > g.max_patches()) {
            err = "a picture past the encoder's largest";
            return false;
        }
        pics.push_back({gh, gw, n, gh * gw, gh * gw / (4 * pool * pool)});
        n += gh * gw;
    }
    if (pics.empty()) return true;
    if (m.open(n, err) != ResourceResult::Ready) {
        if (frames.size() == 1) return false;
        out.resize(frames.size());   // no room for all of them: one at a time
        for (size_t i = 0; i < frames.size(); ++i) {
            std::vector<std::vector<float>> one;
            if (!run_batch(frames.subspan(i, 1), pool, one, err, shuffled)) return false;
            out[i] = std::move(one[0]);
        }
        err.clear();
        return true;
    }
    const Impl::Region r = m.carve(m.base, m.region_patches);
    cudaStream_t s = m.s;
    bool ok = true;

    // the window order and the attention's blocks: each window's queries over its keys, then each frame's
    std::vector<int32_t> order, place((size_t) n);   // a picture's raster patches; each raster patch's place in its window order
    std::vector<AttnBlock> tab, full;
    for (const Pic& p : pics) {
        std::vector<int32_t> o;
        std::vector<int> wins;
        window_order(p.gh, p.gw, kWindow, o, wins);
        int at = p.at;
        for (int len : wins) {
            for (int q = 0; q < len; q += 64) tab.push_back({at + q, at + std::min(q + 64, len), at, at + len});
            at += len;
        }
        for (int q = 0; q < p.n; q += 64) full.push_back({p.at + q, p.at + std::min(q + 64, p.n), p.at, p.at + p.n});
        for (int i = 0; i < p.n; ++i) place[(size_t) (p.at + o[(size_t) i])] = i;
        order.insert(order.end(), o.begin(), o.end());
    }
    const int n_win = (int) tab.size(), n_full = (int) full.size();
    tab.insert(tab.end(), full.begin(), full.end());
    if ((int) tab.size() > 2 * Impl::max_blocks(m.region_patches)) {
        err = "the encoder's attention table";
        return false;
    }
    // the products' chunks: whole pieces of at most kChunk rows of a picture, as many as fit. cuBLAS runs a piece at a
    // time, the rows a picture has alone, so its kernel and its rounding are the same in any batch.
    struct Piece {
        int pic, r0, rows;
    };
    struct Chunk {
        int r0 = 0, rows = 0;
        std::vector<Piece> pieces;
    };
    std::vector<Chunk> chunks;
    for (int i = 0; i < (int) pics.size(); ++i)
        for (int r0 = 0; r0 < pics[(size_t) i].n; r0 += kChunk) {
            const int rc = std::min(kChunk, pics[(size_t) i].n - r0), at = pics[(size_t) i].at + r0;
            if (chunks.empty() || chunks.back().rows + rc > kChunk) chunks.push_back({at, 0, {}});
            chunks.back().pieces.push_back({i, at, rc});
            chunks.back().rows += rc;
        }
    constexpr size_t kPatchBytes = 14 * 14 * 3;
    ok = cuda_ok(cudaMemcpyAsync(r.order, order.data(), order.size() * 4, cudaMemcpyHostToDevice, s), "the window order", err) &&
         cuda_ok(cudaMemcpyAsync(r.at, place.data(), place.size() * 4, cudaMemcpyHostToDevice, s), "the window order", err) &&
         cuda_ok(cudaMemcpyAsync(r.blocks, tab.data(), tab.size() * sizeof(AttnBlock), cudaMemcpyHostToDevice, s), "the blocks", err);
    for (size_t i = 0; ok && i < pics.size(); ++i) {
        const size_t frame = (size_t) pics[i].n * kPatchBytes;
        uint8_t* to = r.rgb + (size_t) 2 * pics[i].at * kPatchBytes;
        ok = cuda_ok(cudaMemcpyAsync(to, frames[i].a->px.data(), frame, cudaMemcpyHostToDevice, s), "the picture", err) &&
             (!frames[i].b ||
              cuda_ok(cudaMemcpyAsync(to + frame, frames[i].b->px.data(), frame, cudaMemcpyHostToDevice, s), "the picture", err));
    }
    if (!ok) return false;

    const float one = 1.f, zero = 0.f;
    cublasSetWorkspace(m.blas, r.ws, kCublasWorkspace);
    // Y[rows][outn] = alpha X[rows][in] . Wt[outn][in]^T
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows, int in, int outn, cudaDataType in_t, cudaDataType w_t,
                      float alpha) {
        return ok && blas_ok(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows, in, &alpha, Wt, w_t, in, X, in_t, in,
                                          &zero, Y, CUDA_R_32F, outn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                             "an encoder product", err);
    };
    int planned = -1;
    auto plan_rows = [&](int rows) {
        if (rows == planned) return;
        const int32_t bnd[2] = {0, rows};
        cudaMemcpyAsync(r.bounds, bnd, 8, cudaMemcpyHostToDevice, s);   // pageable: copied before the call returns
        mx::plan_blocks(r.bounds, 1, r.blk_off, s);
        planned = rows;
    };
    // dst[rows][w_rows] = the MXFP8 matrix w [w_rows][K] against the planes r.act of `rows` rows
    auto mx8 = [&](const uint8_t* w, int w_rows, int K, int rows, float* dst) {
        plan_rows(rows);
        mx::Product p;
        p.base = w;
        p.w_rows = w_rows;
        p.w_cols = K;
        p.n = 1;
        p.act = r.act;
        p.act_rows = rows;
        p.bounds = r.bounds;
        p.blk_off = r.blk_off;
        p.blocks = mx::max_blocks(rows, 1);
        p.dst = dst;
        p.ld_dst = w_rows;
        mx::run(p, s);
    };

    const bool resident = m.dev != nullptr;
    const uint8_t* host_layers = m.host ? m.host + m.g_bytes + m.g_tail : nullptr;
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int bi = l & 1;
        if (l >= 2) cudaStreamWaitEvent(m.cs, m.freed[bi], 0);
        ok = ok && cuda_ok(cudaMemcpyAsync(r.layer[bi], host_layers + (uint64_t) l * m.ls.bytes, m.ls.bytes, cudaMemcpyHostToDevice,
                                           m.cs), "streaming a layer", err);
        cudaEventRecord(m.ready[bi], m.cs);
    };
    // the copies wait for what the stream queued so far (the region's globals)
    if (!resident) {
        if (ok) {
            ok = cuda_ok(cudaEventRecord(m.start, s), "recording the globals", err) &&
                 cuda_ok(cudaStreamWaitEvent(m.cs, m.start, 0), "waiting for the globals", err);
        }
        if (ok && g.layers > 0) fetch(0);
        if (ok && g.layers > 1) fetch(1);
    }

    // the patch rows, their embedding (fp32), the position table and ln_pre into window order
    const uint8_t* G0 = resident ? m.dev : r.globals;
    for (size_t i = 0; ok && i < pics.size(); ++i) {
        const Pic& p = pics[i];
        const uint8_t* rgb = r.rgb + (size_t) 2 * p.at * kPatchBytes;
        float* rows = (float*) r.big1 + (size_t) p.at * kPatchRow;
        float* emb = (float*) r.big2 + (size_t) p.at * W;
        launch_patch_rows(rgb, frames[i].b ? rgb + (size_t) p.n * kPatchBytes : rgb, p.gw, p.n, rows, s);
        ok = blas_ok(cublasGemmEx(m.blas, CUBLAS_OP_T, CUBLAS_OP_N, W, p.n, kPatchRow, &one, G0 + m.g_patch, CUDA_R_32F, kPatchRow,
                                  rows, CUDA_R_32F, kPatchRow, &zero, emb, CUDA_R_32F, W, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                     "the patch embedding", err);
        if (ok)
            launch_embed(emb, r.order + p.at, (const float*) (G0 + m.g_pos), g.grid, (const float*) (G0 + m.g_pre_w),
                         (const float*) (G0 + m.g_pre_b), r.x + (size_t) p.at * W, p.n, W, p.gh, p.gw, g.eps, s);
    }

    uint16_t* q = (uint16_t*) r.big1;
    uint16_t* k = q + (size_t) n * W;
    uint16_t* v = k + (size_t) n * W;
    float* att = (float*) r.big2;
    for (int l = 0; ok && l < g.layers; ++l) {
        const int bi = l & 1;
        if (!resident) cudaStreamWaitEvent(s, m.ready[bi], 0);
        const uint8_t* L = resident ? m.dev + m.g_bytes + m.g_tail + (uint64_t) l * m.ls.bytes : r.layer[bi];
        auto F32 = [&](uint64_t off) { return (const float*) (L + off); };
        // attention: q, k, v a chunk of rows at a time, then the window's or frame's attention, then proj
        for (const Chunk& c : chunks) {
            const int r0 = c.r0, rc = c.rows;
            launch_ln_mx8(r.x + (size_t) r0 * W, F32(m.ls.ln1w), F32(m.ls.ln1b), rc, W, g.eps, r.act, s);
            mx8(L + m.ls.qkv, 3 * W, W, rc, r.cbuf);
            for (const Piece& p : c.pieces)
                launch_qkv(r.cbuf + (size_t) (p.r0 - r0) * 3 * W, F32(m.ls.qkv_b), r.order, r.inv, pics[(size_t) p.pic].gw, p.r0,
                           p.rows, n, H, q, k, v, s);
        }
        if (g.full[(size_t) l]) launch_attention(q, k, v, r.blocks + n_win, n_full, n, H, att, s);
        else launch_attention(q, k, v, r.blocks, n_win, n, H, att, s);
        for (const Chunk& c : chunks) {
            const int r0 = c.r0, rc = c.rows;
            launch_mx8(att + (size_t) r0 * W, nullptr, false, rc, W, W, r.act, s);
            mx8(L + m.ls.out, W, W, rc, r.cbuf);
            launch_bias_residual(r.x + (size_t) r0 * W, r.cbuf, F32(m.ls.out_b), rc, W, s);
        }
        // the MLP: fc1's codes widened to BF16 once (exact), BF16 rows; GELU into MXFP8 rows for fc2.
        // A resident encoder keeps each layer's widened fc1 weights in VRAM (built once at stage); otherwise widen
        // this layer's codes into the region now.
        const uint16_t* fc1_w = r.fc1w;
        if (resident && m.fc1_w) fc1_w = m.fc1_w + (size_t) l * F * W;
        else launch_nvfp4_bf16(L + m.ls.up, F, W, r.fc1w, s);
        for (const Chunk& c : chunks) {
            const int r0 = c.r0, rc = c.rows;
            launch_ln_bf16(r.x + (size_t) r0 * W, F32(m.ls.ln2w), F32(m.ls.ln2b), rc, W, g.eps, r.hb, s);
            for (const Piece& p : c.pieces)
                linear(r.hb + (size_t) (p.r0 - r0) * W, fc1_w, r.cbuf + (size_t) (p.r0 - r0) * F, p.rows, W, F, CUDA_R_16BF,
                       CUDA_R_16BF, m.up_scale[(size_t) l]);
            if (!ok) break;
            launch_mx8(r.cbuf, F32(m.ls.up_b), true, rc, F, F, r.act, s);
            mx8(L + m.ls.down, W, F, rc, r.cbuf);
            launch_bias_residual(r.x + (size_t) r0 * W, r.cbuf, F32(m.ls.down_b), rc, W, s);
        }
        if (!resident) {
            cudaEventRecord(m.freed[bi], s);
            if (ok && l + 2 < g.layers) fetch(l + 2);
        }
        if (ok && m.turn && (l + 1) % kTurnLayers == 0) {
            ok = cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
            if (ok && !m.turn()) {
                err = "stopped";
                ok = false;
            }
        }
    }
    // The last layer has consumed both staging buffers on s. Reuse them for one adapter upload per batch.
    const uint8_t* tail = resident ? m.dev + m.g_bytes : r.tail;
    if (!resident)
        ok = ok && cuda_ok(cudaMemcpyAsync(r.tail, m.host + m.g_bytes, m.g_tail, cudaMemcpyHostToDevice, s), "the adapter's weights", err);
    // ln_post, the pool x pool average and the 2 x 2 shuffle (raster order again), then gelu(fc2(gelu(fc1 x))), the projection,
    // its RMS norm: a picture at a time, each in its own part of the buffers
    out.resize(pics.size());
    for (size_t i = 0; ok && i < pics.size(); ++i) {
        const Pic& p = pics[i];
        const int nm = p.nm;
        float* x = r.x + (size_t) p.at * W;
        uint8_t* big1 = r.big1 + (size_t) p.at * 3 * W * 2;
        uint16_t* sh = (uint16_t*) big1;
        launch_post_pool_shuffle(x, r.at + p.at, (const float*) (G0 + m.g_post_w), (const float*) (G0 + m.g_post_b), p.gh, p.gw,
                                 pool, W, g.eps, sh, s);
        if (shuffled) {
            std::vector<uint16_t> hb((size_t) nm * 4 * W);
            ok = ok && cuda_ok(cudaMemcpyAsync(hb.data(), sh, hb.size() * 2, cudaMemcpyDeviceToHost, s), "the shuffled rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the shuffled rows", err);
            shuffled->resize(hb.size());
            for (size_t j = 0; j < hb.size(); ++j) {
                const uint32_t u = (uint32_t) hb[j] << 16;
                std::memcpy(&(*shuffled)[j], &u, 4);
            }
        }
        float* a1 = (float*) r.big2 + (size_t) p.at * W;
        uint16_t* h1 = (uint16_t*) x;
        linear(sh, tail + m.g_fc1, a1, nm, 4 * W, P, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_gelu_bf16(a1, h1, (int64_t) nm * P, s);
        linear(h1, tail + m.g_fc2, a1, nm, P, P, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_gelu_bf16(a1, h1, (int64_t) nm * P, s);
        float* y = (float*) big1;
        linear(h1, tail + m.g_proj, y, nm, P, E, CUDA_R_16BF, CUDA_R_16BF, 1.f);
        if (ok) launch_rms(y, nm, E, g.text_eps, s);
        out[i].resize((size_t) nm * E);
        ok = ok && cuda_ok(cudaMemcpyAsync(out[i].data(), y, out[i].size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err);
    }
    ok = cuda_ok(cudaStreamSynchronize(s), "the encoder", err) && ok;
    if (!resident) cudaStreamSynchronize(m.cs);
    if (ok) ok = cuda_ok(cudaGetLastError(), "the encoder's kernels", err);
    return ok;
}

}  // namespace basalt::models::museglimmer::vision
