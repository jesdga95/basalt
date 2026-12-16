// src/models/deepseek41/prefill_ffn.hpp - the routed and shared experts over a chunk of prompt tokens.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::prefill {
class PeerShare;
struct ShareRates;
}  // namespace basalt::prefill

namespace basalt::models::deepseek41 {

class DsModel;
class LayerOps;
class StqPeerPrefill;

/// NVFP4 experts carry their matrices' FP32 scales in a 16-byte tail {s_gate, s_up, s_down, 0}: expert q of a launch at
/// blobs + q * stride + tail_off (device, 4-byte aligned), its rows [bounds[q], bounds[q + 1]) of the launch (device,
/// n + 1 entries).
struct ExpertTails {
    const uint8_t* blobs = nullptr;
    size_t stride = 0, tail_off = 0;
    const int32_t* bounds = nullptr;
    int n = 0;
};

/// h[r][k] = silu(min(gate, limit)) * clamp(up, -limit, limit) over gu[r][2 n_ff] (gate rows, then up rows). With
/// `tails`, gate and up are row r's expert's s_gate and s_up times the products first, and h is times its s_down, so the
/// down product's output carries s_down.
void swiglu_split_clamped(const float* gu, float* h, int64_t rows, int n_ff, float limit, void* stream,
                          const ExpertTails* tails = nullptr);

/// out[t][i] = (extra ? extra[t][i] : 0) + sum_{k: map[t][k] >= 0} w[t][k] * rows[map[t][k]][i], summed in k order.
void weighted_sum_tokens(const float* rows, const int32_t* map, const float* w, int n_tokens, int n_rows, int n, float* out,
                         void* stream, const float* extra = nullptr);

/// dst[r][c] = fp16(x[tok[r]][c]) for r < rows, c < n (row-major FP16 bits for STQ/EXL3 prefill GEMM).
void gather_f32_to_f16(const float* x, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream);

/// dst[i] = fp16(x[i]) for i < total (round-to-nearest-even, bitwise identical to gather_f32_to_f16).
void cast_f32_to_f16(const float* x, uint16_t* dst, int64_t total, void* stream);

/// dst[r][c] = x_f16[tok[r]][c] for r < rows, c < n (row-major FP16 gather).
void gather_f16(const uint16_t* x_f16, const int32_t* tok, uint16_t* dst, int64_t rows, int n, void* stream);

/// h[r][k] = fp16(silu(min(g, limit)) * clamp(u, -limit, limit)) over interleaved gu[r][2*k] = g, gu[r][2*k+1] = u
/// (the layout exl3_dequant_gu_f16 produces). When limit <= 0, plain SwiGLU.
void swiglu_interleaved_clamped_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float limit, void* stream);

class PrefillFfn {
public:
    virtual ~PrefillFfn() = default;
    /// Starts async D2H of router `ids` on a side stream right after the router kernel on `stream`, and primes the
    /// ahead-prefetch stream on layer 0 of a long chunk so `shared()` executes while `ids` transfers.
    virtual void prepare_routed(int layer, int n_tokens, const int32_t* ids, void* stream,
                                const float* x = nullptr) = 0;
    /// out[t] = sum_k weights[t][k] * expert(ids[t][k])(x[t]) for T tokens (x, out: [T][n_embd] device; ids, weights:
    /// [T][k] device). Each expert the chunk routes to is staged once, from the ops' expert tier when it has one.
    virtual bool routed(int layer, int n_tokens, const float* x, const int32_t* ids, const float* weights, float* out,
                        void* stream, std::string& err) = 0;
    /// The layers with routed experts in the chunk about to start, 0.. in order: the tokens each one takes. With a layer
    /// split, the card's own layers, in its order (the first is the model's layer tier_lo(card)).
    virtual void chunk_layers(const std::vector<int>& tokens) = 0;
    /// The shared expert over T tokens.
    virtual bool shared(int layer, int n_tokens, const float* x, float* out, void* stream, std::string& err) = 0;
    /// Attaches an optional temporary split-mode PeerShare borrowing the idle partner GPU during --gpu-mode split
    /// prompts. Pass nullptr to detach; the share must outlive any routed() calls while attached.
    virtual void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) {
        (void) share;
        (void) rates;
    }
    /// Attaches an optional temporary split-mode StqPeerPrefill borrowing the idle partner GPU during --gpu-mode split
    /// STQ/EXL3 prompts. Pass nullptr to detach; the helper must outlive any routed() calls while attached.
    virtual void set_split_stq(StqPeerPrefill* peer, const prefill::ShareRates& rates) {
        (void) peer;
        (void) rates;
    }
    /// out[t] = W x[t] for T tokens (x: [T][cols], out: [T][rows] device) through the MMQ tiles, a GEMM per sub-chunk
    /// instead of a matrix-vector product per 8 tokens. False, with nothing done, when MMQ does not cover W's format.
    virtual bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int n_tokens, float* out,
                            void* stream) = 0;

    /// Two interleaved sub-chunks over the first `layers` layers of a long chunk of `n_tokens` (BASALT_EXP_PIPE): the
    /// second card computes one sub-chunk's experts while the main card reads the other's attention. Rows [0, r) are
    /// sub-chunk 0, [r, n_tokens) sub-chunk 1. Per layer: pipe_ids + pipe_route for each sub-chunk once its routing is
    /// on the device, pipe_products once both are routed (each staged group of experts serves both), then pipe_finish
    /// for each. Every pointer is the chunk's own base ([n_tokens] rows); `sub`'s rows are found from `r`. True when the
    /// chunk runs this way (the read-ahead started over); false, with nothing changed, when it cannot.
    virtual bool pipe_open(int n_tokens, int r, int layers) {
        (void) n_tokens; (void) r; (void) layers;
        return false;
    }
    /// Later layers of the same chunk run pipelined over rows [c0, n_tokens) only, split at c0 + r (the read-ahead
    /// goes on). False, with nothing changed, unless pipe_open took this chunk.
    virtual bool pipe_rows(int c0, int r) {
        (void) c0; (void) r;
        return false;
    }
    virtual void pipe_ids(int sub, const int32_t* ids, void* stream) { (void) sub; (void) ids; (void) stream; }
    virtual bool pipe_route(int layer, int sub, const float* x, const float* w, void* stream, std::string& err) {
        (void) layer; (void) sub; (void) x; (void) w; (void) stream; (void) err;
        return false;
    }
    virtual bool pipe_products(int layer, const float* x, void* stream, std::string& err) {
        (void) layer; (void) x; (void) stream; (void) err;
        return false;
    }
    virtual bool pipe_finish(int layer, int sub, const float* w, float* out, void* stream, std::string& err) {
        (void) layer; (void) sub; (void) w; (void) out; (void) stream; (void) err;
        return false;
    }
    /// Device scratch of 5 n_embd floats per row of `sub`, free from its pipe_finish to its next pipe_route.
    virtual float* pipe_scratch(int sub) { (void) sub; return nullptr; }
};

/// FFN built over `ops`' expert tier (layer_ops.hpp). With gpu-mode split, `card` says which card's layers it runs: its
/// buffers live on that card's device and it stages experts from that card's tier. Default 0: every layer, the way a
/// single card runs them.
std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card = 0);

}  // namespace basalt::models::deepseek41
