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

size_t align_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

uint16_t f32_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, 4);
    return (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// conv 1's [32 outputs][128 inputs][9 taps] weights into the kernel's [9 taps][128 inputs][32 outputs]
void conv1_by_tap(const float* src, float* dst) {
    for (int out_ch = 0; out_ch < 32; ++out_ch)
        for (int in_ch = 0; in_ch < 128; ++in_ch)
            for (int tap = 0; tap < 9; ++tap)
                dst[((size_t) tap * 128 + in_ch) * 32 + out_ch] = src[((size_t) out_ch * 128 + in_ch) * 9 + tap];
}

struct StreamSyncOnFail {
    cudaStream_t s = nullptr;
    bool ok = false;
    ~StreamSyncOnFail() { if (!ok && s) (void) cudaStreamSynchronize(s); }
};

}  // namespace

struct CudaAudioEncoder::Impl {
    struct LayerOffsets {
        size_t ff1_pre, ff1_post, attn_pre, attn_post, per_dim_scale, conv_pre, conv_dw, conv_norm, ff2_pre, ff2_post, out_norm;
        size_t ff1_up, ff1_down, qkv, attn_out, rel_key, conv_pw1, conv_pw2, ff2_up, ff2_down;
    };
    struct Layer {
        float *ff1_pre, *ff1_post, *attn_pre, *attn_post, *per_dim_scale, *conv_pre, *conv_dw, *conv_norm, *ff2_pre, *ff2_post, *out_norm;
        __nv_bfloat16 *ff1_up, *ff1_down, *qkv, *attn_out, *rel_key, *conv_pw1, *conv_pw2, *ff2_up, *ff2_down;
    };
    struct LayerClamps {
        ClampRange ff1_up_in, ff1_up_out, ff1_down_in, ff1_down_out;
        ClampRange qkv_in, q_out, k_out, v_out, o_in, o_out;
        ClampRange pw1_in, pw1_out, pw2_in, pw2_out;
        ClampRange ff2_up_in, ff2_up_out, ff2_down_in, ff2_down_out;
    };

    AudioHparams hp{};
    int embd = 0, ffn = 0, heads = 0, head_dim = 0, conv_kernel = 0, context_left = 0, out_dims = 0, proj = 0;
    int max_frames = 0, max_tokens = 0;

    // Host weight image (global weights + 12 layers streamed through 2 device slots)
    uint8_t* image = nullptr;
    size_t weight_bytes = 0, off_layers = 0, layer_bytes = 0;
    bool image_pinned = false;
    size_t off_conv0_weight = 0, off_conv0_norm = 0, off_conv1_weight = 0, off_conv1_norm = 0;
    size_t off_input_proj = 0, off_output_weight = 0, off_output_bias = 0, off_embed_proj = 0, off_pos_emb = 0;
    std::vector<LayerOffsets> layer_offsets;
    std::vector<LayerClamps> clamps;

    // Device handles & arena pointers
    int device = -1;
    cudaStream_t stream = nullptr, copy_stream = nullptr;
    cudaEvent_t copied[2] = {}, done[2] = {};
    cublasHandle_t blas = nullptr;
    void* owned_arena = nullptr;
    uint8_t* arena = nullptr;

    float *conv0_weight = nullptr, *conv0_norm = nullptr, *conv1_weight = nullptr, *conv1_norm = nullptr, *output_bias = nullptr;
    __nv_bfloat16 *input_proj = nullptr, *output_weight = nullptr, *embed_proj = nullptr, *pos_emb = nullptr;
    Layer layers[2] = {};

    // Work buffers inside arena
    float *d_mel = nullptr, *d_conv0 = nullptr, *d_hidden = nullptr, *d_linear = nullptr, *d_rel = nullptr, *d_glu = nullptr, *d_out = nullptr;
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
        weight_bytes = 0;
    }

    void detach() {
        if (device >= 0) {
            const basalt::core::OnDevice od(device);
            if (stream) (void) cudaStreamSynchronize(stream);
            if (copy_stream) (void) cudaStreamSynchronize(copy_stream);
        }
        arena = nullptr;
        max_frames = 0;
        max_tokens = 0;
    }

    void destroy() {
        detach();
        if (device >= 0) {
            const basalt::core::OnDevice od(device);
            if (owned_arena) { (void) cudaFree(owned_arena); owned_arena = nullptr; }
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
        return off_layers + (size_t) std::min(hp.layers, 2) * layer_bytes;
    }

    struct Work {
        size_t mel, conv0, hidden, linear, rel, glu, act, out, blas;
        size_t total() const { return mel + conv0 + hidden + linear + rel + glu + act + out + blas; }
    };

    Work work(int frames) const {
        const size_t F0 = (size_t) frames;
        const size_t F1 = (F0 + 1) / 2;
        const size_t T = (F1 + 1) / 2;
        const size_t linear_cols = (size_t) std::max({3 * embd, ffn, out_dims});
        const size_t act_cols = (size_t) std::max({embd, ffn, out_dims});
        return {
            align_up(F0 * (size_t) hp.n_mel * 4),
            align_up(F1 * 64 * 128 * 4),
            align_up(T * (size_t) embd * 4),
            align_up(T * linear_cols * 4),
            align_up((size_t) context_left * (size_t) embd * 4),
            align_up(T * (size_t) embd * 4),
            align_up(T * act_cols * 2),
            align_up(T * (size_t) proj * 4),
            kBlasWorkspace,
        };
    }

    size_t arena_bytes(int frames) const {
        return frames > 0 && weight_bytes > 0 ? dev_weights() + work(frames).total() : 0;
    }

    bool stage(const AudioProjector& ap, bool pinned, std::string& error) {
        release_image();
        hp = ap.hp();
        if (hp.embd != 1024 || hp.heads != 8 || hp.ffn != 4096 || hp.out_dims != 1536 || hp.n_mel != 128 ||
            hp.conv_ch[0] != 128 || hp.conv_ch[1] != 32 || hp.conv_kernel != 5 || hp.context_left < 1 ||
            hp.context_left > 16 || hp.context_right != 0 || hp.layers < 1 || hp.proj < 1) {
            error = "unsupported Gemma 4 audio tower geometry";
            return false;
        }
        embd = hp.embd; ffn = hp.ffn; heads = hp.heads; head_dim = embd / heads; conv_kernel = hp.conv_kernel;
        context_left = hp.context_left; out_dims = hp.out_dims; proj = hp.proj;

        size_t cur = 0;
        auto take = [&](size_t bytes) { const size_t o = cur; cur += align_up(bytes); return o; };
        off_conv0_weight = take((size_t) 128 * 1 * 9 * 4);
        off_conv0_norm = take((size_t) 128 * 4);
        off_conv1_weight = take((size_t) 32 * 128 * 9 * 4);
        off_conv1_norm = take((size_t) 32 * 4);
        off_input_proj = take((size_t) embd * embd * 2);
        off_output_weight = take((size_t) out_dims * embd * 2);
        off_output_bias = take((size_t) out_dims * 4);
        off_embed_proj = take((size_t) proj * out_dims * 2);
        off_pos_emb = take((size_t) context_left * embd * 2);
        off_layers = cur;

        layer_offsets.assign(hp.layers, {});
        for (LayerOffsets& offsets : layer_offsets) {
            offsets.ff1_pre = take((size_t) embd * 4);
            offsets.ff1_post = take((size_t) embd * 4);
            offsets.attn_pre = take((size_t) embd * 4);
            offsets.attn_post = take((size_t) embd * 4);
            offsets.per_dim_scale = take((size_t) head_dim * 4);
            offsets.conv_pre = take((size_t) embd * 4);
            offsets.conv_dw = take((size_t) embd * conv_kernel * 4);
            offsets.conv_norm = take((size_t) embd * 4);
            offsets.ff2_pre = take((size_t) embd * 4);
            offsets.ff2_post = take((size_t) embd * 4);
            offsets.out_norm = take((size_t) embd * 4);
            offsets.ff1_up = take((size_t) ffn * embd * 2);
            offsets.ff1_down = take((size_t) embd * ffn * 2);
            offsets.qkv = take((size_t) 3 * embd * embd * 2);
            offsets.attn_out = take((size_t) embd * embd * 2);
            offsets.rel_key = take((size_t) embd * embd * 2);
            offsets.conv_pw1 = take((size_t) 2 * embd * embd * 2);
            offsets.conv_pw2 = take((size_t) embd * embd * 2);
            offsets.ff2_up = take((size_t) ffn * embd * 2);
            offsets.ff2_down = take((size_t) embd * ffn * 2);
        }
        layer_bytes = (cur - off_layers) / (size_t) hp.layers;
        weight_bytes = cur;

        if (pinned && cudaMallocHost((void**) &image, weight_bytes) == cudaSuccess) {
            image_pinned = true;
        } else {
            (void) cudaGetLastError();
            image = (uint8_t*) std::malloc(weight_bytes);
            image_pinned = false;
            if (!image) { error = "out of host memory staging audio encoder"; return false; }
        }
        std::memset(image, 0, weight_bytes);

        std::string tensor_err;
        bool ok = true;
        auto put = [&](size_t offset, const std::string& name, uint32_t type, int64_t elems, size_t elem_size) {
            if (!ok) return;
            const auto* t = ap.need(name, type, elems, tensor_err);
            if (!t) { ok = false; return; }
            std::memcpy(image + offset, t->data, (size_t) elems * elem_size);
        };
        auto f32 = [&](size_t off, const std::string& name, int64_t n) { put(off, name, 0, n, 4); };
        auto b16 = [&](size_t off, const std::string& name, int64_t n) { put(off, name, 30, n, 2); };

        f32(off_conv0_weight, "a.conv1d.0.weight", 128 * 9);
        f32(off_conv0_norm, "a.conv1d.0.norm.weight", 128);
        if (const auto* t = ok ? ap.need("a.conv1d.1.weight", 0, 32 * 128 * 9, tensor_err) : nullptr)
            conv1_by_tap((const float*) t->data, (float*) (image + off_conv1_weight));
        else
            ok = false;
        f32(off_conv1_norm, "a.conv1d.1.norm.weight", 32);
        b16(off_input_proj, "a.input_projection.weight", (int64_t) embd * embd);
        b16(off_output_weight, "a.pre_encode.out.weight", (int64_t) out_dims * embd);
        f32(off_output_bias, "a.pre_encode.out.bias", out_dims);
        b16(off_embed_proj, "mm.a.input_projection.weight", (int64_t) proj * out_dims);

        // Precompute sinusoidal relative position embeddings [context_left][embd] in BF16 (position_ids = context_left-1, ..., 0)
        {
            const int half = embd / 2;
            const double log_inc = std::log(10000.0) / (double) (half - 1);
            uint16_t* dst = (uint16_t*) (image + off_pos_emb);
            for (int r = 0; r < context_left; ++r) {
                const double pos = (double) (context_left - 1 - r);
                for (int i = 0; i < half; ++i) {
                    const double angle = pos * std::exp(-(double) i * log_inc);
                    dst[(size_t) r * embd + i] = f32_to_bf16((float) std::sin(angle));
                    dst[(size_t) r * embd + half + i] = f32_to_bf16((float) std::cos(angle));
                }
            }
        }

        clamps.assign(hp.layers, {});
        auto read_clamps = [&](const std::string& base, ClampRange& in_clamp, ClampRange& out_clamp, bool& present) -> bool {
            const TensorRef* in_min = ap.find(base + ".input_min");
            const TensorRef* in_max = ap.find(base + ".input_max");
            const TensorRef* out_min = ap.find(base + ".output_min");
            const TensorRef* out_max = ap.find(base + ".output_max");
            const int count = (in_min != nullptr) + (in_max != nullptr) + (out_min != nullptr) + (out_max != nullptr);
            if (count == 0) { present = false; return true; }
            if (count != 4) { tensor_err = "incomplete audio clamp scalars for " + base; return false; }
            for (const TensorRef* t : {in_min, in_max, out_min, out_max}) {
                if (t->type != 0 || t->elems() != 1) { tensor_err = "invalid audio clamp scalar " + t->name; return false; }
            }
            in_clamp = {*(const float*) in_min->data, *(const float*) in_max->data};
            out_clamp = {*(const float*) out_min->data, *(const float*) out_max->data};
            if (!std::isfinite(in_clamp.lo) || !std::isfinite(in_clamp.hi) || in_clamp.lo > in_clamp.hi ||
                !std::isfinite(out_clamp.lo) || !std::isfinite(out_clamp.hi) || out_clamp.lo > out_clamp.hi) {
                tensor_err = "invalid audio clamp range for " + base;
                return false;
            }
            present = true;
            return true;
        };
        auto same = [](ClampRange a, ClampRange b) { return a.lo == b.lo && a.hi == b.hi; };

        for (int l = 0; ok && l < hp.layers; ++l) {
            const std::string prefix = "a.blk." + std::to_string(l) + ".";
            const LayerOffsets& offsets = layer_offsets[l];
            f32(offsets.ff1_pre, prefix + "ffn_norm.weight", embd);
            f32(offsets.ff1_post, prefix + "ffn_post_norm.weight", embd);
            f32(offsets.attn_pre, prefix + "attn_pre_norm.weight", embd);
            f32(offsets.attn_post, prefix + "attn_post_norm.weight", embd);
            f32(offsets.per_dim_scale, prefix + "per_dim_scale.weight", head_dim);
            // Note: llama.cpp gemma4a naming swaps conv_norm (pre_layer_norm) and norm_conv (post-dw conv_norm)
            f32(offsets.conv_pre, prefix + "conv_norm.weight", embd);
            f32(offsets.conv_dw, prefix + "conv_dw.weight", (int64_t) embd * conv_kernel);
            f32(offsets.conv_norm, prefix + "norm_conv.weight", embd);
            f32(offsets.ff2_pre, prefix + "ffn_norm_1.weight", embd);
            f32(offsets.ff2_post, prefix + "ffn_post_norm_1.weight", embd);
            f32(offsets.out_norm, prefix + "ln2.weight", embd);

            b16(offsets.ff1_up, prefix + "ffn_up.weight", (int64_t) ffn * embd);
            b16(offsets.ff1_down, prefix + "ffn_down.weight", (int64_t) embd * ffn);
            b16(offsets.qkv, prefix + "attn_q.weight", (int64_t) embd * embd);
            b16(offsets.qkv + (size_t) embd * embd * 2, prefix + "attn_k.weight", (int64_t) embd * embd);
            b16(offsets.qkv + (size_t) 2 * embd * embd * 2, prefix + "attn_v.weight", (int64_t) embd * embd);
            b16(offsets.attn_out, prefix + "attn_out.weight", (int64_t) embd * embd);
            b16(offsets.rel_key, prefix + "attn_k_rel.weight", (int64_t) embd * embd);
            b16(offsets.conv_pw1, prefix + "conv_pw1.weight", (int64_t) 2 * embd * embd);
            b16(offsets.conv_pw2, prefix + "conv_pw2.weight", (int64_t) embd * embd);
            b16(offsets.ff2_up, prefix + "ffn_up_1.weight", (int64_t) ffn * embd);
            b16(offsets.ff2_down, prefix + "ffn_down_1.weight", (int64_t) embd * ffn);

            LayerClamps& layer_clamps = clamps[l];
            ClampRange q_in, k_in, v_in;
            bool has_ff1_up = false, has_ff1_down = false, has_q = false, has_k = false, has_v = false, has_out = false;
            bool has_pw1 = false, has_pw2 = false, has_ff2_up = false, has_ff2_down = false;
            ok = ok && read_clamps(prefix + "ffn_up", layer_clamps.ff1_up_in, layer_clamps.ff1_up_out, has_ff1_up) &&
                 read_clamps(prefix + "ffn_down", layer_clamps.ff1_down_in, layer_clamps.ff1_down_out, has_ff1_down) &&
                 read_clamps(prefix + "attn_q", q_in, layer_clamps.q_out, has_q) &&
                 read_clamps(prefix + "attn_k", k_in, layer_clamps.k_out, has_k) &&
                 read_clamps(prefix + "attn_v", v_in, layer_clamps.v_out, has_v) &&
                 read_clamps(prefix + "attn_out", layer_clamps.o_in, layer_clamps.o_out, has_out) &&
                 read_clamps(prefix + "conv_pw1", layer_clamps.pw1_in, layer_clamps.pw1_out, has_pw1) &&
                 read_clamps(prefix + "conv_pw2", layer_clamps.pw2_in, layer_clamps.pw2_out, has_pw2) &&
                 read_clamps(prefix + "ffn_up_1", layer_clamps.ff2_up_in, layer_clamps.ff2_up_out, has_ff2_up) &&
                 read_clamps(prefix + "ffn_down_1", layer_clamps.ff2_down_in, layer_clamps.ff2_down_out, has_ff2_down);
            const int clamp_sets = (int) has_ff1_up + has_ff1_down + has_q + has_k + has_v + has_out + has_pw1 + has_pw2 +
                                   has_ff2_up + has_ff2_down;
            if (ok && clamp_sets != 0 && clamp_sets != 10) { tensor_err = "partial audio clamp set in " + prefix; ok = false; }
            if (ok && clamp_sets == 10) {
                if (!same(q_in, k_in) || !same(q_in, v_in)) {
                    tensor_err = "mismatched audio q/k/v input clamps in " + prefix;
                    ok = false;
                }
                layer_clamps.qkv_in = q_in;
            }
        }
        if (!ok) { error = tensor_err; release_image(); return false; }
        return true;
    }

    bool create(std::string& error) {
        if (cudaGetDevice(&device) != cudaSuccess) { error = "no CUDA device"; return false; }
        const basalt::core::OnDevice od(device);
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking) != cudaSuccess) {
            error = "cannot create CUDA streams for audio encoder";
            return false;
        }
        for (int i = 0; i < 2; ++i) {
            if (cudaEventCreateWithFlags(&copied[i], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming) != cudaSuccess) {
                error = "cannot create CUDA events for audio encoder";
                return false;
            }
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS) {
            error = "cannot create cuBLAS handle for audio encoder";
            return false;
        }
        return true;
    }

    bool attach(void* base, size_t bytes, int frames, std::string& error) {
        if (!image || !stream || !blas) { error = "audio encoder not staged/created"; return false; }
        const Work w = work(frames);
        const size_t need = dev_weights() + w.total();
        if (!base || bytes < need) { error = "audio encoder arena too small"; return false; }
        const basalt::core::OnDevice od(device);
        arena = (uint8_t*) base;
        max_frames = frames;
        max_tokens = ((frames + 1) / 2 + 1) / 2;

        auto at = [&](size_t off) { return arena + off; };
        conv0_weight = (float*) at(off_conv0_weight);
        conv0_norm = (float*) at(off_conv0_norm);
        conv1_weight = (float*) at(off_conv1_weight);
        conv1_norm = (float*) at(off_conv1_norm);
        input_proj = (__nv_bfloat16*) at(off_input_proj);
        output_weight = (__nv_bfloat16*) at(off_output_weight);
        output_bias = (float*) at(off_output_bias);
        embed_proj = (__nv_bfloat16*) at(off_embed_proj);
        pos_emb = (__nv_bfloat16*) at(off_pos_emb);

        for (int slot = 0; slot < std::min(hp.layers, 2); ++slot) {
            LayerOffsets offsets = layer_offsets[0];
            const size_t shift = (size_t) slot * layer_bytes;
            auto ptr = [&](size_t off) { return arena + off + shift; };
            Layer& layer = layers[slot];
            layer.ff1_pre = (float*) ptr(offsets.ff1_pre); layer.ff1_post = (float*) ptr(offsets.ff1_post);
            layer.attn_pre = (float*) ptr(offsets.attn_pre); layer.attn_post = (float*) ptr(offsets.attn_post);
            layer.per_dim_scale = (float*) ptr(offsets.per_dim_scale); layer.conv_pre = (float*) ptr(offsets.conv_pre);
            layer.conv_dw = (float*) ptr(offsets.conv_dw); layer.conv_norm = (float*) ptr(offsets.conv_norm);
            layer.ff2_pre = (float*) ptr(offsets.ff2_pre); layer.ff2_post = (float*) ptr(offsets.ff2_post);
            layer.out_norm = (float*) ptr(offsets.out_norm);
            layer.ff1_up = (__nv_bfloat16*) ptr(offsets.ff1_up); layer.ff1_down = (__nv_bfloat16*) ptr(offsets.ff1_down);
            layer.qkv = (__nv_bfloat16*) ptr(offsets.qkv); layer.attn_out = (__nv_bfloat16*) ptr(offsets.attn_out);
            layer.rel_key = (__nv_bfloat16*) ptr(offsets.rel_key); layer.conv_pw1 = (__nv_bfloat16*) ptr(offsets.conv_pw1);
            layer.conv_pw2 = (__nv_bfloat16*) ptr(offsets.conv_pw2); layer.ff2_up = (__nv_bfloat16*) ptr(offsets.ff2_up);
            layer.ff2_down = (__nv_bfloat16*) ptr(offsets.ff2_down);
        }

        size_t cur = dev_weights();
        auto next = [&](size_t n) { uint8_t* p = at(cur); cur += n; return p; };
        d_mel = (float*) next(w.mel);
        d_conv0 = (float*) next(w.conv0);
        d_hidden = (float*) next(w.hidden);
        d_linear = (float*) next(w.linear);
        d_rel = (float*) next(w.rel);
        d_glu = (float*) next(w.glu);
        d_act = (__nv_bfloat16*) next(w.act);
        d_out = (float*) next(w.out);
        uint8_t* workspace = next(w.blas);
        if (cublasSetWorkspace(blas, workspace, w.blas) != CUBLAS_STATUS_SUCCESS) {
            detach();
            error = "cublasSetWorkspace failed";
            return false;
        }
        if (cudaMemcpyAsync(arena, image, off_layers, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            detach();
            error = "failed copying audio global weights to device";
            return false;
        }
        return true;
    }

    bool init(const AudioProjector& ap, int frames, std::string& error) {
        destroy();
        if (!stage(ap, true, error)) return false;
        if (!create(error)) { release_image(); return false; }
        const basalt::core::OnDevice od(device);
        const size_t bytes = arena_bytes(frames);
        if (cudaMalloc(&owned_arena, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            error = "out of device memory for audio encoder";
            return false;
        }
        if (!attach(owned_arena, bytes, frames, error)) {
            (void) cudaFree(owned_arena);
            owned_arena = nullptr;
            return false;
        }
        return true;
    }

    bool gemm_bf16(const __nv_bfloat16* X, const __nv_bfloat16* W, float* Y, int M, int N, int K) {
        const float one = 1.f, zero = 0.f;
        if (cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16BF, K, X, CUDA_R_16BF, K, &zero, Y,
                         CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            fail("audio cublasGemmEx failed");
            return false;
        }
        return true;
    }

    bool encode_mel(const float* mel, int n_frames, std::vector<float>& out, int& n_tokens, const TapFn& tap) {
        if (!arena || n_frames < 1 || n_frames > max_frames) {
            fail("audio mel frames outside encoder range");
            return false;
        }
        const int F1 = (n_frames + 1) / 2;
        const int T = (F1 + 1) / 2;
        if (T < 1 || T > max_tokens) { fail("invalid subsampled audio token count"); return false; }

        const basalt::core::OnDevice od(device);
        StreamSyncOnFail guard{stream};

        auto host_tap = [&](const std::string& name, const float* device_data, size_t count) -> bool {
            if (!tap) return true;
            if (cudaStreamSynchronize(stream) != cudaSuccess) { fail("cudaStreamSynchronize failed"); return false; }
            std::vector<float> host(count);
            if (basalt::core::device_copy(host.data(), device_data, count * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
                fail("device_copy failed");
                return false;
            }
            tap(name, host.data(), count);
            return true;
        };

        auto issue = [&](int l) -> bool {
            const int slot = l & 1;
            if (cudaStreamWaitEvent(copy_stream, done[slot], 0) != cudaSuccess ||
                cudaMemcpyAsync(layers[slot].ff1_pre, image + off_layers + (size_t) l * layer_bytes, layer_bytes,
                                cudaMemcpyHostToDevice, copy_stream) != cudaSuccess ||
                cudaEventRecord(copied[slot], copy_stream) != cudaSuccess) {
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

        launch_sscp_conv0(d_mel, conv0_weight, conv0_norm, d_conv0, n_frames, F1, hp.eps, stream);
        launch_sscp_conv1(d_conv0, conv1_weight, conv1_norm, d_act, F1, T, hp.eps, stream);
        if (!gemm_bf16(d_act, input_proj, d_hidden, T, embd, embd)) return false;
        if (!host_tap("subsample", d_hidden, (size_t) T * embd)) return false;

        // 2. 12 Conformer Layers
        for (int l = 0; l < hp.layers; ++l) {
            const Layer& layer = layers[l & 1];
            const LayerClamps& clamp = clamps[l];
            if (cudaStreamWaitEvent(stream, copied[l & 1], 0) != cudaSuccess) {
                fail("audio stream wait failed");
                return false;
            }

            // FFN 1 (half-step)
            launch_audio_rmsnorm_bf16(d_hidden, layer.ff1_pre, d_act, T, hp.eps, clamp.ff1_up_in, stream);
            if (!gemm_bf16(d_act, layer.ff1_up, d_linear, T, ffn, embd)) return false;
            launch_audio_silu_clamp(d_linear, d_act, (size_t) T * ffn, clamp.ff1_up_out, clamp.ff1_down_in, stream);
            if (!gemm_bf16(d_act, layer.ff1_down, d_linear, T, embd, ffn)) return false;
            launch_audio_norm_res(d_hidden, d_linear, layer.ff1_post, T, hp.eps, hp.residual_weight,
                                  clamp.ff1_down_out, stream);

            // Local Self-Attention with relative position bias + softcap
            launch_audio_rmsnorm_bf16(d_hidden, layer.attn_pre, d_act, T, hp.eps, clamp.qkv_in, stream);
            if (!gemm_bf16(d_act, layer.qkv, d_linear, T, 3 * embd, embd)) return false;
            if (!gemm_bf16(pos_emb, layer.rel_key, d_rel, context_left, embd, embd)) return false;
            launch_audio_local_attn(d_linear, d_rel, layer.per_dim_scale, d_act, T, context_left, hp.logit_cap, clamp.q_out,
                                    clamp.k_out, clamp.v_out, clamp.o_in, stream);
            if (!gemm_bf16(d_act, layer.attn_out, d_linear, T, embd, embd)) return false;
            launch_audio_norm_res(d_hidden, d_linear, layer.attn_post, T, hp.eps, 1.0f, clamp.o_out, stream);

            // Light Conv1d (GLU -> causal depthwise k=5 -> conv_norm -> SiLU -> pw2 + residual)
            launch_audio_rmsnorm_bf16(d_hidden, layer.conv_pre, d_act, T, hp.eps, clamp.pw1_in, stream);
            if (!gemm_bf16(d_act, layer.conv_pw1, d_linear, T, 2 * embd, embd)) return false;
            launch_audio_glu(d_linear, d_glu, T, embd, clamp.pw1_out, stream);
            launch_audio_dwconv_norm_silu(d_glu, layer.conv_dw, layer.conv_norm, d_act, T, conv_kernel, hp.eps, clamp.pw2_in, stream);
            if (!gemm_bf16(d_act, layer.conv_pw2, d_linear, T, embd, embd)) return false;
            launch_audio_clamp_add(d_hidden, d_linear, (size_t) T * embd, clamp.pw2_out, stream);

            // FFN 2 (half-step)
            launch_audio_rmsnorm_bf16(d_hidden, layer.ff2_pre, d_act, T, hp.eps, clamp.ff2_up_in, stream);
            if (!gemm_bf16(d_act, layer.ff2_up, d_linear, T, ffn, embd)) return false;
            launch_audio_silu_clamp(d_linear, d_act, (size_t) T * ffn, clamp.ff2_up_out, clamp.ff2_down_in, stream);
            if (!gemm_bf16(d_act, layer.ff2_down, d_linear, T, embd, ffn)) return false;
            launch_audio_norm_res(d_hidden, d_linear, layer.ff2_post, T, hp.eps, hp.residual_weight,
                                  clamp.ff2_down_out, stream);

            // Layer output RMSNorm
            launch_audio_rmsnorm_inplace(d_hidden, layer.out_norm, T, hp.eps, stream);

            if (cudaEventRecord(done[l & 1], stream) != cudaSuccess) { fail("audio event record failed"); return false; }
            if (l + 2 < hp.layers && !issue(l + 2)) return false;
            if (!host_tap("layer_out." + std::to_string(l), d_hidden, (size_t) T * embd)) return false;
        }

        // 3. Output projection (embd -> out_dims + bias) + embed_audio (unweighted RMSNorm + out_dims -> proj)
        launch_audio_to_bf16(d_hidden, d_act, (size_t) T * embd, stream);
        if (!gemm_bf16(d_act, output_weight, d_linear, T, out_dims, embd)) return false;
        launch_audio_bias_rmsnorm_1536(d_linear, output_bias, d_act, T, hp.eps, stream);
        if (!gemm_bf16(d_act, embed_proj, d_out, T, proj, out_dims)) return false;

        n_tokens = T;
        out.resize((size_t) T * proj);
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
size_t CudaAudioEncoder::weights_bytes() const { return impl_->weight_bytes; }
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
