// src/models/deepseek41/prefill_ffn.hpp - the routed and shared experts over a chunk of prompt tokens.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
}  // namespace basalt::core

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
    const uint8_t* const* ptrs = nullptr;
    const uint8_t* blobs = nullptr;
    size_t stride = 0, tail_off = 0;
    const int32_t* bounds = nullptr;
    int n = 0;
    bool scale_down = true;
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

/// lab: out[e] (mapped, [n_expert]) = the sum over T rows of the part expert e gets of the row's weight, for the k experts each row would choose (sqrt(softplus) of its
/// logits, chosen with `bias`); then out[n_expert] = seq. `sums`: device scratch [n_expert].
void prompt_votes(const float* logits, const float* bias, int n_tokens, int n_expert, int k, float* sums, float* out, uint32_t seq, void* stream);

/// h[r][k] = fp16(silu(min(g, limit)) * clamp(u, -limit, limit)) over interleaved gu[r][2*k] = g, gu[r][2*k+1] = u
/// (the layout exl3_dequant_gu_f16 produces). When limit <= 0, plain SwiGLU.
void swiglu_interleaved_clamped_f16(const float* gu, uint16_t* h, int64_t rows, int n_ff, float limit, void* stream);

class PrefillFfn {
public:
    virtual ~PrefillFfn() = default;
    // Scratch is valid only on the layer stream before prepare_routed and after join.
    virtual void* attention_loan() const { return nullptr; }
    /// Start a bounded set of file reads while the layer computes attention.
    virtual bool prime_files(int layer, int rows, std::string& err) = 0;
    /// Starts async D2H of router `ids` on a side stream right after the router kernel on `stream`, and primes the
    /// ahead-prefetch stream on layer 0 of a long chunk so `shared()` executes while `ids` transfers.
    /// lab: `w`, the ids' weights, comes along where the host reads them too (LAB_PROMPT_SKIP).
    virtual bool prepare_routed(int layer, int n_tokens, const int32_t* ids, void* stream, const float* x,
                                std::string& err, const float* w = nullptr) = 0;
    /// out[t] = sum_k weights[t][k] * expert(ids[t][k])(x[t]) for T tokens (x, out: [T][n_embd] device; ids, weights:
    /// [T][k] device). The router selects the experts. An early weight copy is usable only for its matching expert.
    virtual bool routed(int layer, int n_tokens, const float* x, const int32_t* ids, const float* weights, float* out,
                        void* stream, std::string& err) = 0;
    /// The layers with routed experts in the chunk about to start, 0.. in order: the tokens each one takes. With a layer
    /// split, the card's own layers, in its order (the first is the model's layer tier_lo(card)).
    virtual void chunk_layers(const std::vector<int>& tokens) = 0;
    /// lab: the words of the chunk about to start, for the prompt shortcut (LAB_PROMPT_SKIP): marks and first words lose nothing.
    /// `more`: the rows of a further conversation behind those of the last call (a chunk that several share).
    virtual void lab_rows(const int32_t* tokens, int n_tokens, int64_t pos0, bool more = false) {
        (void) tokens;
        (void) n_tokens;
        (void) pos0;
        (void) more;
    }
    /// lab: LAB_PROMPT_VOTES: layer `layer`'s router looks at the rows of the layer before it (x: [T][n_embd]) and says which experts will probably matter there: the drive reads the
    /// missing ones among them while this layer is computed. A guess decides nothing: the layer's own router does. `logits`: scratch [T][n_expert].
    virtual void votes(int layer, int n_tokens, const float* x, float* logits, void* stream) {
        (void) layer, (void) n_tokens, (void) x, (void) logits, (void) stream;
    }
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
    /// Detaches from the current session's LayerOps, stopping prefetch and draining internal streams.
    virtual void detach() = 0;
    /// Rebinds to another session's LayerOps without reallocating GPU workspaces.
    virtual bool rebind(LayerOps& ops, std::string& err) = 0;
    /// Allocates the second-chunk buffers (and primes ahead_pool_) for dual-chunk layer-major prefill.
    virtual bool enable_dual(std::string& err) { (void) err; return false; }
    virtual void disable_dual() {}
    virtual bool dual_enabled() const { return false; }
    /// True when this FFN's geometry and placement can run dual-chunk read-ahead for a leading chunk of T0 tokens.
    virtual bool can_dual_ahead(int T0) const { (void) T0; return false; }
    /// Quantizes a dual chunk's normed FFN input into slot 0 or 1 so the caller's normed buffer can be reused.
    virtual bool quantize_routed_input(int layer, int n_tokens, const float* x, int slot, void* stream,
                                       std::string& err) {
        (void) layer; (void) n_tokens; (void) x; (void) slot; (void) stream; (void) err; return false;
    }
    /// Starts async D2H of router ids for slot 0 (also starting ahead_ at tier_lo_) or slot 1.
    virtual bool prepare_routed_slot(int layer, int n_tokens, const int32_t* ids, int slot, void* stream,
                                     std::string& err) {
        (void) layer; (void) n_tokens; (void) ids; (void) slot; (void) stream; (void) err; return false;
    }
    /// Runs routed experts for both dual chunks sharing one read-ahead H2D pass of the layer's experts.
    virtual bool routed_dual(int layer, int T0, int T1, void* stream, std::string& err) {
        (void) layer; (void) T0; (void) T1; (void) stream; (void) err; return false;
    }
    /// Weighted sum of slot 0 or 1's routed expert outputs into `out`.
    virtual void finish_dual_slot(int slot, int n_tokens, const float* weights, float* out, void* stream) {
        (void) slot; (void) n_tokens; (void) weights; (void) out; (void) stream;
    }
};

/// FFN built over `ops`' expert tier (layer_ops.hpp). With gpu-mode split, `card` says which card's layers it runs: its
/// buffers live on that card's device and it stages experts from that card's tier. Default 0: every layer, the way a
/// single card runs them.
std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card = 0, bool peer_windows = false);

/// Pre-calibrates per-format CPU prefill rates during model attach so the first eligible prompt request incurs zero
/// calibration latency. No-op when adaptive CPU prefill is not eligible (peer/split/STQ/reproducible/single-worker/
/// integrated GPU/insufficient RAM experts).
void warm_cpu_prefill_rates(const DsModel& model, core::ExpertTier& tier, int device, int tier_lo, int run_layers);

}  // namespace basalt::models::deepseek41
