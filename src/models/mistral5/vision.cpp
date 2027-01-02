// src/models/mistral5/vision.cpp - Mistral 5 image input: the release's preprocessing (mistral_common's image encoder)
// and the image encoder on the card, its products on cuBLAS (FP16 in, FP32 accumulation), its weights streamed a layer at a time
// from page-locked RAM.
#include "models/mistral5/vision.hpp"

#include "basalt/core/cuda_error.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <future>

namespace basalt::models::mistral5 {

namespace {

constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr uint64_t kCublasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + core::cuda_error_text(e);
    return false;
}

bool is_pin_refusal(cudaError_t e) { return e == cudaErrorMemoryAllocation || e == cudaErrorOperatingSystem || e == cudaErrorNotSupported; }

bool blas_ok(cublasStatus_t s, const char* what, std::string& err) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": cuBLAS status " + std::to_string((int) s);
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= kMean[c];
                n /= kStd[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct Want {
    std::string name;
    int type;
    uint64_t bytes;
    uint64_t* at;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    LayerSlices ls;
    float adapter_scale = 1.f;
    std::vector<float> layer_scale;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    uint8_t* host = nullptr;   // page-locked: globals plus either all layers (pinned_all) or 2 streaming staging buffers
    uint64_t host_bytes = 0;
    bool pinned_all = false;
    bool weights_pinned = false;
    bool full_pin_refused = false;
    int fd = -1;
    std::vector<std::array<uint64_t, 6>> layer_off;   // pack file offsets of each layer's 6 slices (when !pinned_all)
    // Opened at staging, before the expert tier fills the card: cublasCreate takes device memory outside the encode's
    // region, which a full card cannot give while a picture is read.
    cublasHandle_t blas = nullptr;

    ~Impl() {
        if (blas) cublasDestroy(blas);
        if (host) (void) free_staged_weights(host, weights_pinned);
    }
    bool init(const Geometry& g, std::string& err) {
        W = g.v_width;
        F = g.v_ff;
        heads = g.v_heads;
        patch = g.v_patch;
        image = g.v_image;
        layers = g.v_layers;
        E = g.n_embd;
        theta = g.v_theta;
        text_eps = g.rms_eps;
        const int pp = 3 * patch * patch;
        if (patch * g.v_merge != kCell || W != heads * kVisionHeadDim) {
            err = "an image encoder of another patch or head size";
            return false;
        }
        std::vector<Want> globals = {
            {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &g_patch},
            {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &g_ln_pre},
            {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &g_pre_proj},
            {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &g_merger},
            {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &g_ad_in},
            {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &g_ad_out},
        };
        // the patch embedding widened to fp32 (the pixels stay fp32), the rest as stored
        uint64_t o = 0;
        for (Want& w : globals) {
            *w.at = o;
            o += align(w.name == "v.patch_embd" ? w.bytes * 2 : w.bytes);
        }
        g_bytes = o;
        o = 0;
        auto slice = [&](uint64_t b) {
            const uint64_t at = o;
            o += align(b);
            return at;
        };
        ls.qkv = slice((uint64_t) 3 * W * W * 2);
        ls.out = slice((uint64_t) W * W * 2);
        ls.gate_up = slice((uint64_t) 2 * F * W * 2);
        ls.down = slice((uint64_t) W * F * 2);
        ls.attn_norm = slice((uint64_t) W * 4);
        ls.ffn_norm = slice((uint64_t) W * 4);
        ls.bytes = o;
        host_bytes = g_bytes + (uint64_t) layers * ls.bytes;
        return true;
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take((uint64_t) n * W * 2);
        r.big_bytes = (uint64_t) n * 3 * W * 4;
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.ws = take(kCublasWorkspace);
        r.bytes = o;
        return r;
    }
};

bool alloc_staged_weights(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error) {
    ptr = nullptr;
    pinned = false;
    if (bytes == 0) {
        err = "staging the encoder's weights: empty allocation";
        return false;
    }
    void* raw = nullptr;
    const cudaError_t status = simulated_pin_error ? static_cast<cudaError_t>(simulated_pin_error)
                                                   : cudaHostAlloc(&raw, (size_t) bytes, cudaHostAllocPortable);
    if (status == cudaSuccess) {
        ptr = static_cast<uint8_t*>(raw);
        pinned = true;
        return true;
    }
    if (!is_pin_refusal(status)) return cuda_ok(status, "pinning the encoder's staging", err);
    if (simulated_pin_error == 0) (void) cudaGetLastError();
    ptr = static_cast<uint8_t*>(platform::alloc_aligned((size_t) bytes, 4096));
    if (ptr == nullptr) {
        err = "staging the encoder's weights: " + core::cuda_error_text(status) +
              " (pageable fallback failed)" + platform::commit_headroom_note();
        return false;
    }
    basalt::log::warn("basalt mistral5", "cannot pin %.0f MiB for the image encoder weights (%s), falling back to pageable memory",
                      (double) bytes / 1048576.0, core::cuda_error_text(status).c_str());
    return true;
}

int free_staged_weights(uint8_t*& ptr, bool& pinned) {
    if (ptr == nullptr) { pinned = false; return (int) cudaSuccess; }
    const cudaError_t status = pinned ? cudaFreeHost(ptr) : (platform::free_aligned(ptr), cudaSuccess);
    ptr = nullptr;
    pinned = false;
    return (int) status;
}

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

bool ImageEncoder::weights_pinned() const { return impl_ && impl_->weights_pinned; }
bool ImageEncoder::full_pin_refused() const { return impl_ && impl_->full_pin_refused; }
void ImageEncoder::set_fail_pinned_weights(bool fail) { fail_pinned_weights_ = fail; }
uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes(const Geometry& g, int cols, int rows) {
    Impl m;
    std::string err;
    if (!m.init(g, err)) return 0;
    return m.carve(nullptr, cols > 0 && rows > 0 ? 4 * cols * rows : m.max_patches()).bytes;
}

uint64_t ImageEncoder::staged_bytes(const Geometry& g) { return staged_bytes_ring(g); }

// A single power of two fills the FP16 exponent range for the matrices streamed together. Undo it in the
// FP32 product, before adding the residual. Only subnormals need rounding: FP16 has three more mantissa bits.
bool stage_vision_weights(uint16_t* w, size_t count, float& scale) {
    uint16_t peak = 0;
    for (size_t i = 0; i < count; ++i) peak = std::max(peak, (uint16_t) (w[i] & 0x7fff));
    if (peak >= 0x7f80) return false;
    const int shift = std::min(24, 15 - ((int) (peak >> 7) - 127));
    const unsigned bias = (127 - 15 - shift) << 7;
    scale = std::ldexp(1.f, -shift);
    const float up = std::ldexp(1.f, shift);
    // Check the low end a block at a time so the common, exact conversion vectorizes.
    constexpr size_t block = 1024;
    for (size_t b = 0; b < count; b += block) {
        const size_t end = std::min(b + block, count);
        uint16_t low = 0x7fff;
        for (size_t i = b; i < end; ++i) low = std::min(low, (uint16_t) (w[i] & 0x7fff));
        if (low >= bias + 128) {
            for (size_t i = b; i < end; ++i)
                w[i] = (uint16_t) ((w[i] & 0x8000u) | (((w[i] & 0x7fffu) - bias) << 3));
        } else {
            for (size_t i = b; i < end; ++i) {
                const float x = std::bit_cast<float>((uint32_t) w[i] << 16);
                const __half_raw h = __float2half_rn(x * up);
                w[i] = h.x;
            }
        }
    }
    return true;
}

bool ImageEncoder::stage(const Pack& pack, int fd, std::string& err, uint64_t ram_reserve,
                         const platform::HostMemory* hm_override) {
    const Geometry& g = pack.geo;
    auto m = std::make_unique<Impl>();
    if (!m->init(g, err)) return false;
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    LayerSlices& ls = m->ls;
    std::vector<Want> globals = {
        {"v.patch_embd", kTypeBF16, (uint64_t) W * pp * 2, &m->g_patch},
        {"v.ln_pre", kTypeF32, (uint64_t) W * 4, &m->g_ln_pre},
        {"v.pre_proj_norm", kTypeF32, (uint64_t) W * 4, &m->g_pre_proj},
        {"v.merger", kTypeBF16, (uint64_t) W * W * 4 * 2, &m->g_merger},
        {"v.adapter_in", kTypeBF16, (uint64_t) E * W * 2, &m->g_ad_in},
        {"v.adapter_out", kTypeBF16, (uint64_t) E * E * 2, &m->g_ad_out},
    };
    const uint64_t buffers = m->layers > 0 ? std::min<uint64_t>(2, (uint64_t) m->layers) * ls.bytes : 0;
    const uint64_t ring_bytes = m->g_bytes + buffers;
    const uint64_t full_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    m->fd = fd;
    if (ring_bytes != staged_bytes_ring(g) || full_bytes != staged_bytes_full(g)) {
        err = "the encoder's staged size differs from its plan";
        return false;
    }
    platform::HostMemory hm;
    const bool have_hm = hm_override ? (hm = *hm_override, true) : platform::host_available_memory(hm);
    const bool try_full = have_hm && can_pin_all(g, hm, ram_reserve);
    if (try_full && !fail_pinned_weights_) {
        void* raw = nullptr;
        const cudaError_t status = cudaHostAlloc(&raw, (size_t) full_bytes, cudaHostAllocPortable);
        if (status == cudaSuccess) {
            m->host = static_cast<uint8_t*>(raw);
            m->pinned_all = m->weights_pinned = true;
            m->host_bytes = full_bytes;
        } else {
            if (!is_pin_refusal(status)) return cuda_ok(status, "pinning the encoder's staging", err);
            m->full_pin_refused = true;
            (void) cudaGetLastError();   // clear failed full-pin attempt before ring fallback
        }
    }
    if (!m->host) {
        m->pinned_all = false;
        m->host_bytes = ring_bytes;
        if (!alloc_staged_weights(m->host, m->weights_pinned, m->host_bytes, err,
                                  fail_pinned_weights_ ? (int) cudaErrorMemoryAllocation : 0))
            return false;
    }
    auto read = [&](const std::string& name, int type, uint64_t bytes, uint8_t* dst) {
        const TensorRef* t = pack.find(name);
        if (!t || t->type != type || t->bytes != bytes) {
            err = name + ": missing or not of the encoder's shape";
            return false;
        }
        if (!platform::pread_all(fd, dst, bytes, t->offset)) {
            err = "reading " + name + " failed";
            return false;
        }
        return true;
    };
    for (const Want& w : globals) {
        uint8_t* dst = m->host + *w.at;
        if (!read(w.name, w.type, w.bytes, dst)) return false;
        if (w.name == "v.patch_embd") {   // widen in place, from the end
            const uint64_t n = w.bytes / 2;
            const uint16_t* s = (const uint16_t*) dst;
            float* d = (float*) dst;
            for (uint64_t i = n; i-- > 0;) {
                const uint32_t u = (uint32_t) s[i] << 16;
                std::memcpy(d + i, &u, 4);
            }
        }
    }
    auto stage_matrices = [&](uint8_t* data, uint64_t bytes, float& scale) {
        if (stage_vision_weights((uint16_t*) data, bytes / 2, scale)) return true;
        err = "non-finite encoder weights";
        return false;
    };
    if (!m->pinned_all && !stage_matrices(m->host + m->g_merger, m->g_bytes - m->g_merger, m->adapter_scale)) return false;
    if (m->pinned_all) {
        m->layer_scale.resize(m->layers);
        // The matrices read so far are converted beside the next layers' reads.
        std::array<std::future<bool>, 4> converting;
        auto convert = [&](size_t at, uint8_t* data, uint64_t bytes, float& scale) {
            std::future<bool>& f = converting[at % converting.size()];
            if (f.valid() && !f.get()) {
                err = "non-finite encoder weights";
                return false;
            }
            // Permit deferred execution when no worker thread is available.
            f = std::async([data, bytes, &scale] { return stage_vision_weights((uint16_t*) data, bytes / 2, scale); });
            return true;
        };
        if (!convert(0, m->host + m->g_merger, m->g_bytes - m->g_merger, m->adapter_scale)) return false;
        for (int l = 0; l < m->layers; ++l) {
            uint8_t* base = m->host + m->g_bytes + (uint64_t) l * ls.bytes;
            const std::string b = "v.blk." + std::to_string(l) + ".";
            if (!read(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, base + ls.qkv) ||
                !read(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, base + ls.out) ||
                !read(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, base + ls.gate_up) ||
                !read(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, base + ls.down) ||
                !read(b + "attn_norm", kTypeF32, (uint64_t) W * 4, base + ls.attn_norm) ||
                !read(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, base + ls.ffn_norm) ||
                !convert((size_t) l + 1, base, ls.attn_norm, m->layer_scale[l]))
                return false;
        }
        for (std::future<bool>& f : converting)
            if (f.valid() && !f.get()) {
                err = "non-finite encoder weights";
                return false;
            }
    } else {
        m->layer_off.resize((size_t) m->layers);
        auto locate = [&](const std::string& name, int type, uint64_t bytes, uint64_t& off) {
            const TensorRef* t = pack.find(name);
            if (!t || t->type != type || t->bytes != bytes) {
                err = name + ": missing or not of the encoder's shape";
                return false;
            }
            off = t->offset;
            return true;
        };
        for (int l = 0; l < m->layers; ++l) {
            const std::string b = "v.blk." + std::to_string(l) + ".";
            std::array<uint64_t, 6>& off = m->layer_off[(size_t) l];
            if (!locate(b + "attn_qkv", kTypeBF16, (uint64_t) 3 * W * W * 2, off[0]) ||
                !locate(b + "attn_out", kTypeBF16, (uint64_t) W * W * 2, off[1]) ||
                !locate(b + "ffn_gate_up", kTypeBF16, (uint64_t) 2 * F * W * 2, off[2]) ||
                !locate(b + "ffn_down", kTypeBF16, (uint64_t) W * F * 2, off[3]) ||
                !locate(b + "attn_norm", kTypeF32, (uint64_t) W * 4, off[4]) ||
                !locate(b + "ffn_norm", kTypeF32, (uint64_t) W * 4, off[5]))
                return false;
        }
    }
    if (!blas_ok(cublasCreate(&m->blas), "cublasCreate", err)) return false;
    cublasSetMathMode(m->blas, CUBLAS_DEFAULT_MATH);
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::prepare(const uint8_t* data, size_t bytes, Picture& pic, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, pic.img, err, vision::kMaxImagePixels, &alpha)) return false;
    vision::over_white(pic.img, alpha);
    pic.plan = plan_image(pic.img.w, pic.img.h, impl_->image);
    return true;
}

bool ImageEncoder::encode(const Picture& pic, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                          int& w, int& h, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    const ImagePlan p = pic.plan;
    std::vector<float> planar;
    preprocess(pic.img, p, planar);
    std::vector<float> cells;
    if (!run(planar, p, cells, err)) return false;
    const int E = impl_->E;
    w = p.w();
    h = p.h();
    n_rows = p.block_rows();
    rows.resize((size_t) n_rows * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        std::memcpy(o, cells.data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
        o += (size_t) p.cols * E;
        std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
        o += E;
    }
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& out, std::string& err) {
    const Impl& m = *impl_;
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() || planar.size() != (size_t) 3 * p.w() * p.h()) {
        err = "a picture outside the encoder's plan";
        return false;
    }
    Impl::Region r = m.carve(nullptr, n);
    uint8_t* base = nullptr;
    cudaStream_t s = nullptr, cs = nullptr;
    cudaEvent_t ready[2] = {}, freed[2] = {};
    cublasHandle_t blas = m.blas;
    bool ok = cuda_ok(cudaMalloc((void**) &base, r.bytes), "the encoder's buffers", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream", err) &&
              cuda_ok(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = cuda_ok(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming), "event", err) &&
             cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "event", err);
    if (ok) {
        r = m.carve(base, n);
        // The merger writes FP16. A split-K product must reduce in FP32 before applying its scale.
        ok = blas_ok(cublasSetStream(blas, s), "encoder stream", err) &&
             blas_ok(cublasSetWorkspace(blas, r.ws, kCublasWorkspace), "encoder workspace", err) &&
             blas_ok(cublasSetMathMode(blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "encoder math", err);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= scale * X[rows][in] . Wt[out][in]^T
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, float scale,
                      cudaDataType out_t, bool accumulate) {
        ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, outn, rows_, in, &scale, Wt, CUDA_R_16F, in,
                                         X, CUDA_R_16F, in, accumulate ? &one : &zero, Y, out_t, outn, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT), "an encoder product", err);
        return ok;
    };
    float ring_scale[2]{};
    uint8_t* stage_base = m.host + m.g_bytes;
    auto fetch = [&](int l) {   // DMA layer l from pinned RAM when pinned_all, else stream through pinned stage[l % 2]
        if (!ok) return;
        const int b = l & 1;
        if (m.pinned_all) {
            if (l >= 2 && !cuda_ok(cudaStreamWaitEvent(cs, freed[b], 0), "waiting for an encoder layer buffer", err)) {
                ok = false;
                return;
            }
            const uint8_t* src = stage_base + (uint64_t) l * m.ls.bytes;
            ok = cuda_ok(cudaMemcpyAsync(r.layer[b], src, m.ls.bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err) &&
                 cuda_ok(cudaEventRecord(ready[b], cs), "recording an encoder layer transfer", err);
            return;
        }
        if (l >= 2) {
            if (!cuda_ok(cudaEventSynchronize(freed[b]), "waiting for an encoder staging buffer", err) ||
                !cuda_ok(cudaStreamWaitEvent(cs, freed[b], 0), "waiting for an encoder layer buffer", err)) {
                ok = false;
                return;
            }
        }
        uint8_t* dst = stage_base + (uint64_t) b * m.ls.bytes;
        const std::array<uint64_t, 6>& off = m.layer_off[(size_t) l];
        const bool read_ok =
            platform::pread_all(m.fd, dst + m.ls.qkv, (uint64_t) 3 * W * W * 2, off[0]) &&
            platform::pread_all(m.fd, dst + m.ls.out, (uint64_t) W * W * 2, off[1]) &&
            platform::pread_all(m.fd, dst + m.ls.gate_up, (uint64_t) 2 * F * W * 2, off[2]) &&
            platform::pread_all(m.fd, dst + m.ls.down, (uint64_t) W * F * 2, off[3]) &&
            platform::pread_all(m.fd, dst + m.ls.attn_norm, (uint64_t) W * 4, off[4]) &&
            platform::pread_all(m.fd, dst + m.ls.ffn_norm, (uint64_t) W * 4, off[5]);
        if (!read_ok) {
            err = "reading encoder layer " + std::to_string(l) + " failed";
            ok = false;
            return;
        }
        // A refill overwrites the previous layer's converted matrices. Keep its scale with the same slot.
        if (!stage_vision_weights((uint16_t*) dst, m.ls.attn_norm / 2, ring_scale[b])) {
            err = "non-finite encoder weights";
            ok = false;
            return;
        }
        ok = cuda_ok(cudaMemcpyAsync(r.layer[b], dst, m.ls.bytes, cudaMemcpyHostToDevice, cs), "streaming a layer", err) &&
             cuda_ok(cudaEventRecord(ready[b], cs), "recording an encoder layer transfer", err);
    };
    try {
        if (ok) {
            ok = cuda_ok(cudaMemcpyAsync(r.globals, m.host, m.g_bytes, cudaMemcpyHostToDevice, s), "the encoder's weights", err);
            if (m.layers > 0) fetch(0);
            if (m.layers > 1) fetch(1);
            // the patches: planar in the big buffer's second half, its rows in the first
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            ok = ok && cuda_ok(cudaMemcpyAsync(pl, planar.data(), planar.size() * 4, cudaMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            ok = ok && blas_ok(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, CUDA_R_32F, pp,
                                            rowsf, CUDA_R_32F, pp, &zero, pl, CUDA_R_32F, W, CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), r.x, n, W, m.eps, s);
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            if (!cuda_ok(cudaStreamWaitEvent(s, ready[b], 0), "waiting for an encoder layer transfer", err)) {
                ok = false;
                break;
            }
            const uint8_t* L = r.layer[b];
            const float scale = m.pinned_all ? m.layer_scale[l] : ring_scale[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            float* qkv = (float*) r.big;
            v_rms_f16(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, scale, CUDA_R_32F, false)) break;
            v_qkv_rope(qkv, n, gx, H, m.theta, r.q, r.k, r.v, s);
            v_attention(r.q, r.k, r.v, r.h, n, H, 0, n, s);
            if (!linear(r.h, L + m.ls.out, r.x, n, W, W, scale, CUDA_R_32F, true)) break;
            v_rms_f16(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
            // the MLP a chunk of rows at a time: gate|up fp32, then the gated product FP16 after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 10)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gu = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, scale, CUDA_R_32F, false)) break;
                v_swiglu(gu, rc, F, act, s);
                if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W,
                            scale * kVisionSwiGluDivisor, CUDA_R_32F, true)) break;
            }
            if (ok && !cuda_ok(cudaEventRecord(freed[b], s), "recording encoder layer completion", err)) {
                ok = false;
                break;
            }
            if (ok && l + 2 < m.layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_f16(r.x, (const float*) (r.globals + m.g_pre_proj), n, W, m.text_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, m.adapter_scale, CUDA_R_16F, false);
            float* a = (float*) r.big;
            linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, m.adapter_scale, CUDA_R_32F, false);
            if (ok) v_gelu_f16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, m.adapter_scale, CUDA_R_32F, false);
            out.resize((size_t) nm * E);
            ok = ok && cuda_ok(cudaMemcpyAsync(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost, s), "the rows", err) &&
                 cuda_ok(cudaStreamSynchronize(s), "the encoder", err);
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s) cudaStreamSynchronize(s);
    if (cs) cudaStreamSynchronize(cs);
    // back on the default stream and workspace: the stream and the region are freed below
    cublasSetStream(blas, nullptr);
    for (int i = 0; i < 2; ++i) {
        if (ready[i]) cudaEventDestroy(ready[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
    }
    if (s) cudaStreamDestroy(s);
    if (cs) cudaStreamDestroy(cs);
    if (base) cudaFree(base);
    if (ok && !std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); })) {
        err = "non-finite encoder output";
        return false;
    }
    return ok;
}

}  // namespace basalt::models::mistral5
