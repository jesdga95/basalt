// src/audio/encoder_cuda.cu - see basalt/audio/encoder_cuda.hpp.
#include "basalt/audio/encoder_cuda.hpp"

#include "audio_kernels.cuh"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::audio {

namespace {

constexpr size_t kAlign = 256;
constexpr size_t kBlasWorkspace = 16u << 20;

size_t up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// conv 1's [32 outputs][128 inputs][9 taps] weights into the kernel's [9 taps][128 inputs][32 outputs]
void conv1_by_tap(const float* src, float* dst) {
    for (int co = 0; co < 32; ++co)
        for (int ci = 0; ci < 128; ++ci)
            for (int k = 0; k < 9; ++k) dst[((size_t) k * 128 + ci) * 32 + co] = src[((size_t) co * 128 + ci) * 9 + k];
}

struct StreamSyncOnFail {
    cudaStream_t s = nullptr;
    bool ok = false;
    ~StreamSyncOnFail() { if (!ok && s) (void) cudaStreamSynchronize(s); }
};

}  // namespace

struct CudaAudioEncoder::Impl {
    struct LayerOff {
        size_t ff1_pre, ff1_post, attn_pre, attn_post, pds, conv_pre, conv_dw, conv_norm, ff2_pre, ff2_post, ln_out;
        size_t ff1_up, ff1_down, wqkv, wo, wk_rel, conv_pw1, conv_pw2, ff2_up, ff2_down;
    };
    struct Layer {
        float *ff1_pre, *ff1_post, *attn_pre, *attn_post, *pds, *conv_pre, *conv_dw, *conv_norm, *ff2_pre, *ff2_post, *ln_out;
        __nv_bfloat16 *ff1_up, *ff1_down, *wqkv, *wo, *wk_rel, *conv_pw1, *conv_pw2, *ff2_up, *ff2_down;
    };
    struct LayerClamps {
        ClampRange ff1_up_in, ff1_up_out, ff1_down_in, ff1_down_out;
        ClampRange qkv_in, q_out, k_out, v_out, o_in, o_out;
        ClampRange pw1_in, pw1_out, pw2_in, pw2_out;
        ClampRange ff2_up_in, ff2_up_out, ff2_down_in, ff2_down_out;
    };

    AudioHparams hp{};
    int E = 0, F = 0, H = 0, D = 0, K = 0, R = 0, O = 0, P = 0;
    int max_f = 0, max_t = 0;

    // Host weight image (global weights + 12 layers streamed through 2 device slots)
    uint8_t* image = nullptr;
    size_t wbytes = 0, o_layers = 0, layer_bytes = 0;
    bool image_pinned = false;
    size_t o_c0w = 0, o_c0n = 0, o_c1w = 0, o_c1n = 0, o_inp = 0, o_outw = 0, o_outb = 0, o_mm = 0, o_pos = 0;
    std::vector<LayerOff> LO;
    std::vector<LayerClamps> clamps;

    // Device handles & arena pointers
    int device = -1;
    cudaStream_t stream = nullptr, copy_stream = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    cublasHandle_t blas = nullptr;
    void* own = nullptr;
    uint8_t* arena = nullptr;

    float *c0w = nullptr, *c0n = nullptr, *c1w = nullptr, *c1n = nullptr, *outb = nullptr;
    __nv_bfloat16 *winp = nullptr, *wout = nullptr, *wmm = nullptr, *pos_emb = nullptr;
    Layer L[2] = {};

    // Work buffers inside arena
    float *d_mel = nullptr, *d_c0 = nullptr, *d_x = nullptr, *d_g = nullptr, *d_rel = nullptr, *d_glu = nullptr, *d_out = nullptr;
    __nv_bfloat16* d_act = nullptr;

    std::string err;

    ~Impl() { destroy(); }

    void fail(const std::string& m) { err = m; }

    void release_image() {
        if (!image) return;
        if (image_pinned) (void) cudaFreeHost(image);
        else std::free(image);
        image = nullptr;
        image_pinned = false;
        wbytes = 0;
    }

    void detach() {
        if (device >= 0) {
            const basalt::core::OnDevice od(device);
            if (stream) (void) cudaStreamSynchronize(stream);
            if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        }
        arena = nullptr;
        max_f = 0;
        max_t = 0;
    }

    void destroy() {
        detach();
        if (device >= 0) {
            const basalt::core::OnDevice od(device);
            if (own) { (void) cudaFree(own); own = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (copied[i]) { (void) cudaEventDestroy(copied[i]); copied[i] = nullptr; }
                if (done[i]) { (void) cudaEventDestroy(done[i]); done[i] = nullptr; }
            }
            if (blas) { (void) cublasDestroy(blas); blas = nullptr; }
            if (copy_stream) { (void) cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
            if (stream) { (void) cudaStreamDestroy(stream); stream = nullptr; }
        }
        release_image();
        device = -1;
    }

    size_t dev_weights() const {
        return o_layers + (size_t) std::min(hp.layers, 2) * layer_bytes;
    }

    struct Work {
        size_t mel, c0, x, g, rel, glu, act, out, blas;
        size_t total() const { return mel + c0 + x + g + rel + glu + act + out + blas; }
    };

    Work work(int mf) const {
        const size_t F0 = (size_t) mf;
        const size_t F1 = (F0 + 1) / 2;
        const size_t T = (F1 + 1) / 2;
        const size_t gcols = (size_t) std::max({3 * E, F, O});
        const size_t acols = (size_t) std::max({E, F, O});
        return {
            up(F0 * (size_t) hp.n_mel * 4),
            up(F1 * 64 * 128 * 4),
            up(T * (size_t) E * 4),
            up(T * gcols * 4),
            up((size_t) R * (size_t) E * 4),
            up(T * (size_t) E * 4),
            up(T * acols * 2),
            up(T * (size_t) P * 4),
            kBlasWorkspace,
        };
    }

    size_t arena_bytes(int mf) const {
        return mf > 0 && wbytes > 0 ? dev_weights() + work(mf).total() : 0;
    }

    bool stage(const AudioProjector& ap, bool pinned, std::string& e) {
        release_image();
        hp = ap.hp();
        if (hp.embd != 1024 || hp.heads != 8 || hp.ffn != 4096 || hp.out_dims != 1536 || hp.n_mel != 128 ||
            hp.conv_ch[0] != 128 || hp.conv_ch[1] != 32 || hp.conv_kernel != 5 || hp.context_left < 1 ||
            hp.context_left > 16 || hp.context_right != 0 || hp.layers < 1 || hp.proj < 1) {
            e = "unsupported Gemma 4 audio tower geometry";
            return false;
        }
        E = hp.embd; F = hp.ffn; H = hp.heads; D = E / H; K = hp.conv_kernel;
        R = hp.context_left; O = hp.out_dims; P = hp.proj;

        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += up(bytes); return o; };
        o_c0w = take((size_t) 128 * 1 * 9 * 4);
        o_c0n = take((size_t) 128 * 4);
        o_c1w = take((size_t) 32 * 128 * 9 * 4);
        o_c1n = take((size_t) 32 * 4);
        o_inp = take((size_t) E * E * 2);
        o_outw = take((size_t) O * E * 2);
        o_outb = take((size_t) O * 4);
        o_mm = take((size_t) P * O * 2);
        o_pos = take((size_t) R * E * 2);
        o_layers = cur;

        LO.assign(hp.layers, {});
        for (LayerOff& y : LO) {
            y.ff1_pre = take((size_t) E * 4);
            y.ff1_post = take((size_t) E * 4);
            y.attn_pre = take((size_t) E * 4);
            y.attn_post = take((size_t) E * 4);
            y.pds = take((size_t) D * 4);
            y.conv_pre = take((size_t) E * 4);
            y.conv_dw = take((size_t) E * K * 4);
            y.conv_norm = take((size_t) E * 4);
            y.ff2_pre = take((size_t) E * 4);
            y.ff2_post = take((size_t) E * 4);
            y.ln_out = take((size_t) E * 4);
            y.ff1_up = take((size_t) F * E * 2);
            y.ff1_down = take((size_t) E * F * 2);
            y.wqkv = take((size_t) 3 * E * E * 2);
            y.wo = take((size_t) E * E * 2);
            y.wk_rel = take((size_t) E * E * 2);
            y.conv_pw1 = take((size_t) 2 * E * E * 2);
            y.conv_pw2 = take((size_t) E * E * 2);
            y.ff2_up = take((size_t) F * E * 2);
            y.ff2_down = take((size_t) E * F * 2);
        }
        layer_bytes = (cur - o_layers) / (size_t) hp.layers;
        wbytes = cur;

        if (pinned && cudaMallocHost((void**) &image, wbytes) == cudaSuccess) {
            image_pinned = true;
        } else {
            (void) cudaGetLastError();
            image = (uint8_t*) std::malloc(wbytes);
            image_pinned = false;
            if (!image) { e = "out of host memory staging audio encoder"; return false; }
        }
        std::memset(image, 0, wbytes);

        std::string er;
        bool ok = true;
        auto put = [&](size_t off, const std::string& name, uint32_t type, int64_t elems, size_t esz) {
            if (!ok) return;
            const auto* t = ap.need(name, type, elems, er);
            if (!t) { ok = false; return; }
            std::memcpy(image + off, t->data, (size_t) elems * esz);
        };
        auto f32 = [&](size_t off, const std::string& name, int64_t n) { put(off, name, 0, n, 4); };
        auto b16 = [&](size_t off, const std::string& name, int64_t n) { put(off, name, 30, n, 2); };

        f32(o_c0w, "a.conv1d.0.weight", 128 * 9);
        f32(o_c0n, "a.conv1d.0.norm.weight", 128);
        if (const auto* t = ok ? ap.need("a.conv1d.1.weight", 0, 32 * 128 * 9, er) : nullptr)
            conv1_by_tap((const float*) t->data, (float*) (image + o_c1w));
        else
            ok = false;
        f32(o_c1n, "a.conv1d.1.norm.weight", 32);
        b16(o_inp, "a.input_projection.weight", (int64_t) E * E);
        b16(o_outw, "a.pre_encode.out.weight", (int64_t) O * E);
        f32(o_outb, "a.pre_encode.out.bias", O);
        b16(o_mm, "mm.a.input_projection.weight", (int64_t) P * O);

        // Precompute sinusoidal relative position embeddings [R][E] in BF16 (position_ids = R-1, ..., 0)
        {
            const int half = E / 2;
            const double log_inc = std::log(10000.0) / (double) (half - 1);
            uint16_t* dst = (uint16_t*) (image + o_pos);
            for (int r = 0; r < R; ++r) {
                const double pos = (double) (R - 1 - r);
                for (int i = 0; i < half; ++i) {
                    const double ang = pos * std::exp(-(double) i * log_inc);
                    dst[(size_t) r * E + i] = f32_to_bf16((float) std::sin(ang));
                    dst[(size_t) r * E + half + i] = f32_to_bf16((float) std::cos(ang));
                }
            }
        }

        clamps.assign(hp.layers, {});
        auto read_cl = [&](const std::string& base, ClampRange& ic, ClampRange& oc, bool& pres) -> bool {
            const TensorRef* il = ap.find(base + ".input_min");
            const TensorRef* ih = ap.find(base + ".input_max");
            const TensorRef* ol = ap.find(base + ".output_min");
            const TensorRef* oh = ap.find(base + ".output_max");
            const int cnt = (il != nullptr) + (ih != nullptr) + (ol != nullptr) + (oh != nullptr);
            if (cnt == 0) { pres = false; return true; }
            if (cnt != 4) { er = "incomplete audio clamp scalars for " + base; return false; }
            for (const TensorRef* t : {il, ih, ol, oh}) {
                if (t->type != 0 || t->elems() != 1) { er = "invalid audio clamp scalar " + t->name; return false; }
            }
            ic = {*(const float*) il->data, *(const float*) ih->data};
            oc = {*(const float*) ol->data, *(const float*) oh->data};
            if (!std::isfinite(ic.lo) || !std::isfinite(ic.hi) || ic.lo > ic.hi ||
                !std::isfinite(oc.lo) || !std::isfinite(oc.hi) || oc.lo > oc.hi) {
                er = "invalid audio clamp range for " + base;
                return false;
            }
            pres = true;
            return true;
        };
        auto same = [](ClampRange a, ClampRange b) { return a.lo == b.lo && a.hi == b.hi; };

        for (int l = 0; ok && l < hp.layers; ++l) {
            const std::string p = "a.blk." + std::to_string(l) + ".";
            const LayerOff& y = LO[l];
            f32(y.ff1_pre, p + "ffn_norm.weight", E);
            f32(y.ff1_post, p + "ffn_post_norm.weight", E);
            f32(y.attn_pre, p + "attn_pre_norm.weight", E);
            f32(y.attn_post, p + "attn_post_norm.weight", E);
            f32(y.pds, p + "per_dim_scale.weight", D);
            // Note: llama.cpp gemma4a naming swaps conv_norm (pre_layer_norm) and norm_conv (post-dw conv_norm)
            f32(y.conv_pre, p + "conv_norm.weight", E);
            f32(y.conv_dw, p + "conv_dw.weight", (int64_t) E * K);
            f32(y.conv_norm, p + "norm_conv.weight", E);
            f32(y.ff2_pre, p + "ffn_norm_1.weight", E);
            f32(y.ff2_post, p + "ffn_post_norm_1.weight", E);
            f32(y.ln_out, p + "ln2.weight", E);

            b16(y.ff1_up, p + "ffn_up.weight", (int64_t) F * E);
            b16(y.ff1_down, p + "ffn_down.weight", (int64_t) E * F);
            b16(y.wqkv, p + "attn_q.weight", (int64_t) E * E);
            b16(y.wqkv + (size_t) E * E * 2, p + "attn_k.weight", (int64_t) E * E);
            b16(y.wqkv + (size_t) 2 * E * E * 2, p + "attn_v.weight", (int64_t) E * E);
            b16(y.wo, p + "attn_out.weight", (int64_t) E * E);
            b16(y.wk_rel, p + "attn_k_rel.weight", (int64_t) E * E);
            b16(y.conv_pw1, p + "conv_pw1.weight", (int64_t) 2 * E * E);
            b16(y.conv_pw2, p + "conv_pw2.weight", (int64_t) E * E);
            b16(y.ff2_up, p + "ffn_up_1.weight", (int64_t) F * E);
            b16(y.ff2_down, p + "ffn_down_1.weight", (int64_t) E * F);

            LayerClamps& lc = clamps[l];
            ClampRange qi, ki, vi;
            bool p0 = false, p1 = false, pq = false, pk = false, pv = false, po = false, pw1 = false, pw2 = false, p3 = false, p4 = false;
            ok = ok && read_cl(p + "ffn_up", lc.ff1_up_in, lc.ff1_up_out, p0) &&
                 read_cl(p + "ffn_down", lc.ff1_down_in, lc.ff1_down_out, p1) &&
                 read_cl(p + "attn_q", qi, lc.q_out, pq) &&
                 read_cl(p + "attn_k", ki, lc.k_out, pk) &&
                 read_cl(p + "attn_v", vi, lc.v_out, pv) &&
                 read_cl(p + "attn_out", lc.o_in, lc.o_out, po) &&
                 read_cl(p + "conv_pw1", lc.pw1_in, lc.pw1_out, pw1) &&
                 read_cl(p + "conv_pw2", lc.pw2_in, lc.pw2_out, pw2) &&
                 read_cl(p + "ffn_up_1", lc.ff2_up_in, lc.ff2_up_out, p3) &&
                 read_cl(p + "ffn_down_1", lc.ff2_down_in, lc.ff2_down_out, p4);
            const int ncl = (int) p0 + p1 + pq + pk + pv + po + pw1 + pw2 + p3 + p4;
            if (ok && ncl != 0 && ncl != 10) { er = "partial audio clamp set in " + p; ok = false; }
            if (ok && ncl == 10) {
                if (!same(qi, ki) || !same(qi, vi)) { er = "mismatched audio q/k/v input clamps in " + p; ok = false; }
                lc.qkv_in = qi;
            }
        }
        if (!ok) { e = er; release_image(); return false; }
        return true;
    }

    bool create(std::string& e) {
        if (cudaGetDevice(&device) != cudaSuccess) { e = "no CUDA device"; return false; }
        const basalt::core::OnDevice od(device);
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            e = "cannot create CUDA streams for audio encoder";
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess) {
                e = "cannot create CUDA events for audio encoder";
                return false;
            }
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            e = "cannot create cuBLAS handle for audio encoder";
            return false;
        }
        return true;
    }

    bool attach(void* base, size_t bytes, int mf, std::string& e) {
        if (!image || !stream || !blas) { e = "audio encoder not staged/created"; return false; }
        const Work w = work(mf);
        const size_t need = dev_weights() + w.total();
        if (!base || bytes < need) { e = "audio encoder arena too small"; return false; }
        const basalt::core::OnDevice od(device);
        arena = (uint8_t*) base;
        max_f = mf;
        max_t = ((mf + 1) / 2 + 1) / 2;

        auto at = [&](size_t off) { return arena + off; };
        c0w = (float*) at(o_c0w);
        c0n = (float*) at(o_c0n);
        c1w = (float*) at(o_c1w);
        c1n = (float*) at(o_c1n);
        winp = (__nv_bfloat16*) at(o_inp);
        wout = (__nv_bfloat16*) at(o_outw);
        outb = (float*) at(o_outb);
        wmm = (__nv_bfloat16*) at(o_mm);
        pos_emb = (__nv_bfloat16*) at(o_pos);

        for (int sl = 0; sl < std::min(hp.layers, 2); ++sl) {
            LayerOff o = LO[0];
            const size_t shift = (size_t) sl * layer_bytes;
            auto ptr = [&](size_t off) { return arena + off + shift; };
            Layer& y = L[sl];
            y.ff1_pre = (float*) ptr(o.ff1_pre); y.ff1_post = (float*) ptr(o.ff1_post);
            y.attn_pre = (float*) ptr(o.attn_pre); y.attn_post = (float*) ptr(o.attn_post);
            y.pds = (float*) ptr(o.pds); y.conv_pre = (float*) ptr(o.conv_pre);
            y.conv_dw = (float*) ptr(o.conv_dw); y.conv_norm = (float*) ptr(o.conv_norm);
            y.ff2_pre = (float*) ptr(o.ff2_pre); y.ff2_post = (float*) ptr(o.ff2_post);
            y.ln_out = (float*) ptr(o.ln_out);
            y.ff1_up = (__nv_bfloat16*) ptr(o.ff1_up); y.ff1_down = (__nv_bfloat16*) ptr(o.ff1_down);
            y.wqkv = (__nv_bfloat16*) ptr(o.wqkv); y.wo = (__nv_bfloat16*) ptr(o.wo);
            y.wk_rel = (__nv_bfloat16*) ptr(o.wk_rel); y.conv_pw1 = (__nv_bfloat16*) ptr(o.conv_pw1);
            y.conv_pw2 = (__nv_bfloat16*) ptr(o.conv_pw2); y.ff2_up = (__nv_bfloat16*) ptr(o.ff2_up);
            y.ff2_down = (__nv_bfloat16*) ptr(o.ff2_down);
        }

        size_t cur = dev_weights();
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_mel = (float*) next(w.mel);
        d_c0 = (float*) next(w.c0);
        d_x = (float*) next(w.x);
        d_g = (float*) next(w.g);
        d_rel = (float*) next(w.rel);
        d_glu = (float*) next(w.glu);
        d_act = (__nv_bfloat16*) next(w.act);
        d_out = (float*) next(w.out);
        uint8_t* ws = next(w.blas);
        if (cublasSetWorkspace(blas, ws, w.blas) != CUBLAS_STATUS_SUCCESS) {
            detach();
            e = "cublasSetWorkspace failed";
            return false;
        }
        if (cudaMemcpyAsync(arena, image, o_layers, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            detach();
            e = "failed copying audio global weights to device";
            return false;
        }
        return true;
    }

    bool init(const AudioProjector& ap, int mf, std::string& e) {
        destroy();
        if (!stage(ap, true, e)) return false;
        if (!create(e)) { release_image(); return false; }
        const basalt::core::OnDevice od(device);
        const size_t bytes = arena_bytes(mf);
        if (cudaMalloc(&own, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            e = "out of device memory for audio encoder";
            return false;
        }
        if (!attach(own, bytes, mf, e)) {
            (void) cudaFree(own);
            own = nullptr;
            return false;
        }
        return true;
    }

    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int KK) {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, KK, &one, W, CUDA_R_16BF, KK, X, CUDA_R_16BF, KK, &zero, Y,
                         CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            fail("audio cublasGemmEx failed");
            return false;
        }
        return true;
    }

    bool encode_mel(const float* mel, int n_frames, std::vector<float>& out, int& n_tokens, const TapFn& tap) {
        if (!arena || n_frames < 1 || n_frames > max_f) {
            fail("audio mel frames outside encoder range");
            return false;
        }
        const int F1 = (n_frames + 1) / 2;
        const int T = (F1 + 1) / 2;
        if (T < 1 || T > max_t) { fail("invalid subsampled audio token count"); return false; }

        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};

        auto host_tap = [&](const std::string& name, const float* dev, size_t count) -> bool {
            if (!tap) return true;
            if (cudaStreamSynchronize(stream) != cudaSuccess) { fail("cudaStreamSynchronize failed"); return false; }
            std::vector<float> h(count);
            if (basalt::core::device_copy(h.data(), dev, count * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                fail("device_copy failed");
                return false;
            }
            tap(name, h.data(), count);
            return true;
        };

        auto issue = [&](int l) -> bool {
            const int sl = l & 1;
            if (cudaStreamWaitEvent(copy_stream, done[sl], 0) != cudaSuccess ||
                cudaMemcpyAsync(L[sl].ff1_pre, image + o_layers + (size_t) l * layer_bytes, layer_bytes, cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
                cudaEventRecord(copied[sl], copy_stream) != cudaSuccess) {
                fail("audio layer streaming copy failed");
                return false;
            }
            return true;
        };

        // 1. Copy mel + SSCP Conv2d 0 & 1 + input_proj_linear
        if (cudaMemcpyAsync(d_mel, mel, (size_t) n_frames * (size_t) hp.n_mel * 4, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            fail("audio mel H2D copy failed");
            return false;
        }
        for (int l = 0; l < std::min(hp.layers, 2); ++l)
            if (!issue(l)) return false;

        launch_sscp_conv0(d_mel, c0w, c0n, d_c0, n_frames, F1, hp.eps, stream);
        launch_sscp_conv1(d_c0, c1w, c1n, d_act, F1, T, hp.eps, stream);
        if (!gemm_bf16(d_act, winp, d_x, T, E, E)) return false;
        if (!host_tap("subsample", d_x, (size_t) T * E)) return false;

        // 2. 12 Conformer Layers
        for (int l = 0; l < hp.layers; ++l) {
            const Layer& y = L[l & 1];
            const LayerClamps& c = clamps[l];
            if (cudaStreamWaitEvent(stream, copied[l & 1], 0) != cudaSuccess) {
                fail("audio stream wait failed");
                return false;
            }

            // FFN 1 (half-step)
            launch_audio_rmsnorm_bf16(d_x, y.ff1_pre, d_act, T, hp.eps, c.ff1_up_in, stream);
            if (!gemm_bf16(d_act, y.ff1_up, d_g, T, F, E)) return false;
            launch_audio_silu_clamp(d_g, d_act, (size_t) T * F, c.ff1_up_out, c.ff1_down_in, stream);
            if (!gemm_bf16(d_act, y.ff1_down, d_g, T, E, F)) return false;
            launch_audio_norm_res(d_x, d_g, y.ff1_post, T, hp.eps, hp.residual_weight, c.ff1_down_out, stream);

            // Local Self-Attention with relative position bias + softcap
            launch_audio_rmsnorm_bf16(d_x, y.attn_pre, d_act, T, hp.eps, c.qkv_in, stream);
            if (!gemm_bf16(d_act, y.wqkv, d_g, T, 3 * E, E)) return false;
            if (!gemm_bf16(pos_emb, y.wk_rel, d_rel, R, E, E)) return false;
            launch_audio_local_attn(d_g, d_rel, y.pds, d_act, T, R, hp.logit_cap, c.q_out, c.k_out, c.v_out, c.o_in, stream);
            if (!gemm_bf16(d_act, y.wo, d_g, T, E, E)) return false;
            launch_audio_norm_res(d_x, d_g, y.attn_post, T, hp.eps, 1.0f, c.o_out, stream);

            // Light Conv1d (GLU -> causal depthwise k=5 -> conv_norm -> SiLU -> pw2 + residual)
            launch_audio_rmsnorm_bf16(d_x, y.conv_pre, d_act, T, hp.eps, c.pw1_in, stream);
            if (!gemm_bf16(d_act, y.conv_pw1, d_g, T, 2 * E, E)) return false;
            launch_audio_glu(d_g, d_glu, T, E, c.pw1_out, stream);
            launch_audio_dwconv_norm_silu(d_glu, y.conv_dw, y.conv_norm, d_act, T, K, hp.eps, c.pw2_in, stream);
            if (!gemm_bf16(d_act, y.conv_pw2, d_g, T, E, E)) return false;
            launch_audio_clamp_add(d_x, d_g, (size_t) T * E, c.pw2_out, stream);

            // FFN 2 (half-step)
            launch_audio_rmsnorm_bf16(d_x, y.ff2_pre, d_act, T, hp.eps, c.ff2_up_in, stream);
            if (!gemm_bf16(d_act, y.ff2_up, d_g, T, F, E)) return false;
            launch_audio_silu_clamp(d_g, d_act, (size_t) T * F, c.ff2_up_out, c.ff2_down_in, stream);
            if (!gemm_bf16(d_act, y.ff2_down, d_g, T, E, F)) return false;
            launch_audio_norm_res(d_x, d_g, y.ff2_post, T, hp.eps, hp.residual_weight, c.ff2_down_out, stream);

            // Layer output RMSNorm
            launch_audio_rmsnorm_inplace(d_x, y.ln_out, T, hp.eps, stream);

            if (cudaEventRecord(done[l & 1], stream) != cudaSuccess) { fail("audio event record failed"); return false; }
            if (l + 2 < hp.layers && !issue(l + 2)) return false;
            if (!host_tap("layer_out." + std::to_string(l), d_x, (size_t) T * E)) return false;
        }

        // 3. Output projection (E -> O + bias) + embed_audio (unweighted RMSNorm + O -> P)
        launch_audio_to_bf16(d_x, d_act, (size_t) T * E, stream);
        if (!gemm_bf16(d_act, wout, d_g, T, O, E)) return false;
        launch_audio_bias_rmsnorm_1536(d_g, outb, d_act, T, hp.eps, stream);
        if (!gemm_bf16(d_act, wmm, d_out, T, P, O)) return false;

        n_tokens = T;
        out.resize((size_t) T * P);
        if (cudaMemcpyAsync(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            fail("audio output D2H copy failed");
            return false;
        }
        guard.ok = true;
        if (tap) tap("out", out.data(), out.size());
        return true;
    }
};

CudaAudioEncoder::CudaAudioEncoder() : impl_(new Impl) {}
CudaAudioEncoder::~CudaAudioEncoder() = default;

bool CudaAudioEncoder::stage(const AudioProjector& ap, bool pinned, std::string& err) { return impl_->stage(ap, pinned, err); }
bool CudaAudioEncoder::create(std::string& err) { return impl_->create(err); }
size_t CudaAudioEncoder::weights_bytes() const { return impl_->wbytes; }
size_t CudaAudioEncoder::arena_bytes(int max_frames) const { return impl_->arena_bytes(max_frames); }
bool CudaAudioEncoder::attach(void* base, size_t bytes, int max_frames, std::string& err) {
    return impl_->attach(base, bytes, max_frames, err);
}
void CudaAudioEncoder::detach() { impl_->detach(); }
bool CudaAudioEncoder::init(const AudioProjector& ap, int max_frames, std::string& err) {
    return impl_->init(ap, max_frames, err);
}
bool CudaAudioEncoder::encode_mel(const float* mel, int n_frames, std::vector<float>& out, int& n_tokens, const TapFn& tap) {
    return impl_->encode_mel(mel, n_frames, out, n_tokens, tap);
}
const AudioHparams& CudaAudioEncoder::hp() const { return impl_->hp; }
const std::string& CudaAudioEncoder::last_error() const { return impl_->err; }

}  // namespace basalt::audio
