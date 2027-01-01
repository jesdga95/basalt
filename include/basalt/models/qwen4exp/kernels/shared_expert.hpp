// include/basalt/models/qwen4exp/kernels/shared_expert.hpp - the shared expert, host-callable.
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU ON GATE
//     h = h @ down_shexp.T
//     g = sigmoid(x @ gate_inp_shexp)                     one SCALAR per token
//     return h * g[:, None]
//
// The result is ADDED to the routed output, not weighted against it.  Shape note: `n_ff` for the shared expert
// matches the routed experts' width (640) in this artifact.
//
// The SForm arguments describe canonical planes for the three expert projections and their historical
// CPU-derived activation images (Q8_0 or Q8_K). The default scalar gate separately consumes BF16 activations.
// The opt-in native BF16 gate instead consumes the original F32 activation and uses the pinned CUDA MMVF
// contract. Optional native projection weights select the pinned CUDA Q8_1 MMVQ contract independently.
#pragma once

#include <cstdint>

#include "basalt/model/loop/kernels.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"

namespace basalt::kernels {

/// The looped adapter's shared-expert LoRAs; `tmp` holds n_tok * the adapter's max_rank() floats.
struct LoopSharedLora {
    const LoopLora* gate = nullptr;
    const LoopLora* up = nullptr;
    const LoopLora* down = nullptr;
    float* tmp = nullptr;
};

/// Optional native GGUF projections. Each supported type with nonnull data
/// replaces only that canonical projection; absent or unsupported entries fall
/// back independently. Any active entry selects pinned FP32 SwiGLU arithmetic.
/// Caller owns device weights and Q8_1 scratch for the largest active input
/// (n_embd for gate/up, n_ff for down), sized by native_q8_1_bytes. All storage
/// must survive graph execution; use one ordered nonnull stream with no overlap.
struct NativeSharedWeights {
    int gate_type = -1, up_type = -1, down_type = -1;
    const void* gate_data = nullptr;
    const void* up_data = nullptr;
    const void* down_data = nullptr;
    void* q8_1 = nullptr;
    /// What an adapter does to rows t0 .. t0 + n - 1 of shared_expert_multi(_rows): after gate and up (stage 0), and after
    /// down (stage 1, with `step_down` only), when `up` holds down's FP32 input. Null: nothing.
    void (*step)(void* ctx, int stage, int t0, int n) = nullptr;
    void* step_ctx = nullptr;
    bool step_down = false;
    int step_t0 = 0;
};

/// Bytes of caller-owned scratch `shared_expert` needs.  **THE KERNEL ALLOCATES NOTHING**:
/// `cudaMalloc` is ILLEGAL INSIDE A CAPTURE, and the token path must make no allocations.
uint64_t shared_expert_scratch_bytes(int64_t n_ff);

/// `x_q8_0` and `x_q8k` are the TWO QUANTIZED IMAGES of the same activation, and which one a projection uses is
/// decided per weight by its `SForm::act_kind`.  There is no fp16 activation here any more.
///
/// **THE ACTIVATION IS NOT FP16.**  `ffn_down_shexp` is IQ4_NL/Q4_0/Q5_0/Q8_0/Q2_0 in every layer - **no K-quant at all** - so its contract is
/// Q8_0; and its `n_in` is 640, which is not a multiple of 256, so **Q8_K is structurally impossible for it**.
/// The gate/up weights are Q2_0 on 21 and 13 layers (Q8_0 again) and K-quants on the rest.
///
/// x_f32 is required (the gate and the native gate/up projections read it).
/// Native down reads the unrounded F32 SwiGLU intermediate directly. No allocation occurs.
///
/// `s_gemv_q8_0_split` serves the Q8_0 half and `s2_gemv_q8` the Q2_0 half.
void shared_expert(const uint8_t* x_q8_0, const uint8_t* x_q8k, const SForm& gate_form,
                   const uint8_t* gate_codes, const float* gate_scales, const float* gate_off,
                   const SForm& up_form, const uint8_t* up_codes, const float* up_scales, const float* up_off,
                   const SForm& down_form, const uint8_t* down_codes, const float* down_scales,
                   const float* down_off, const uint16_t* gate_inp_bf16, float* scratch, float* out,
                   int64_t n_embd, int64_t n_ff, int tpr, void* stream, const float* x_f32 = nullptr,
                   const NativeSharedWeights* native = nullptr);

/// The widest window one `shared_expert_multi` / `shared_expert_multi_rows` call runs at once; a wider
/// window splits itself into calls of this many rows. Exported here because `prefill/layout.cpp` has to
/// reserve the q8_1 plane for exactly this width: `native_q8_1_bytes` throws above 320 columns, and the
/// split calls reuse the plane from its start. The kernels used to keep this number to themselves, which
/// is how `layout.cpp` came to reserve `min(T, kLoopRows = 256)` rows and overrun at a 321-row chunk.
constexpr int kSharedMultiRows = 320;

/// The shared expert for `n_tok` <= 8 tokens (a verify window) with all three projections native:
/// multi-column MMVQ, so the weights are read once; every token is bitwise `shared_expert` on that token.
/// `x` (n_tok, n_embd) f32, `gate`/`up`
/// (n_tok, n_ff) scratch, `g` n_tok floats, `out` (n_tok, n_embd).  `nw.q8_1` must hold
/// `min(n_tok, kSharedMultiRows)` columns of n_embd: `shared_expert_multi` splits a wider window into
/// calls of `kSharedMultiRows` rows that all reuse the plane from its start (its rows are scratch,
/// written and read back inside the same call); `gate`/`up`/`g`/`out` are what carry the row offsets.
/// `shared_expert_multi_rows` is the exception: it runs gate and up on two streams, so its chunks keep
/// their own slices and its plane is `native_q8_1_bytes(n_embd, 320) * ceil(n_tok / 320)`.
/// A null `gate_inp_bf16`: `g` already holds the per-token gate inputs (bf16_gemv_fp32_mmvf's, as from the router's
/// bf16_gemv_fp32_mmvf_pair launch), ready once `g_ready` (an event, optional) is: the stream waits for it before the
/// gate is applied.  When `xq_ready` is true, `nw.q8_1` already holds `native_quantize_q8_1(x, ...)` for `n_tok` rows.
/// When `apply_gate` is false (with null `gate_inp_bf16`), the final sigmoid scale is skipped so the caller's combine
/// kernel can fuse it.  Not with native_shexp_q6k_ok's one-token path, whose kernel dots the gate itself.
void shared_expert_multi(int n_tok, const float* x, const NativeSharedWeights& nw,
                         const uint16_t* gate_inp_bf16, float* gate, float* up, float* g, float* out, int64_t n_embd,
                         int64_t n_ff, void* stream, void* g_ready = nullptr, bool xq_ready = false,
                         bool apply_gate = true, const LoopSharedLora* lora = nullptr);

/// shared_expert_multi's projections alone, for a caller that has x's q8_1 rows (native_quantize_q8_1's) in
/// `nw.q8_1` and applies the per-token gate itself: `out` = down(swiglu(gate, up)), bitwise shared_expert_multi's
/// before its gate.  With `stream2` (and `join`, an event) the up projection runs there beside the gate projection;
/// stream2 must already follow everything `nw.q8_1`'s rows wait for.
void shared_expert_multi_rows(int n_tok, const NativeSharedWeights& nw, float* gate, float* up, float* out,
                              int64_t n_embd, int64_t n_ff, void* stream, void* stream2 = nullptr,
                              void* join = nullptr);

/// The shared expert's final gate, for a caller whose projections ran elsewhere (the dense STQ path): the same
/// arithmetic shared_expert_multi's gate step is - with `gate_inp_bf16` the per-token gate is dotted here
/// (bf16_gemv_fp32_mmvf), null when `g` already holds it and `g_ready` (an event, optional) says when; then
/// out[t][i] *= sigmoid(g[t]).  Bitwise shared_expert_multi's gate.
void shared_expert_apply_gate(const float* x, const uint16_t* gate_inp_bf16, float* g, float* out, int64_t n_embd,
                              int n_tok, void* stream, void* g_ready = nullptr);

/// The MoE block's final combination:
///
///     y = sum over the k routed experts of  w[k] * parts[k]  +  shared
///
/// `parts` is (k, n_embd) contiguous - one row per SELECTED expert, in the router's own order - and `shared`
/// may be null for a layer with no shared expert.
///
/// TWO THINGS A READER GETS WRONG HERE, and they are why this is not inlined at the call site:
///
///   * The ROUTED outputs are router-WEIGHTED; the SHARED output is ADDED PLAIN.  Not renormalised against it; weighting the shared term too is a
///     one-line change that produces a plausible number.
///   * The weights come from `router_top10` ALREADY renormalised (they sum to 1 over the selected experts).
///     Normalising again here would be a second, different normalisation, and it is invisible whenever the
///     router's weights happen to sum near 1 anyway.
///
/// One thread per output element, k accumulations each; k is 10 at the real geometry.  This is where the CPU
/// expert pool's outputs are summed: `ExpertPool` carries a `weight` per job and deliberately does NOT apply
/// it, because the sum has to happen once over all k and not once per worker.
void moe_combine(const float* parts, const float* weights, const float* shared, float* y, int64_t n_embd,
                 int64_t k, void* stream);

}  // namespace basalt::kernels
