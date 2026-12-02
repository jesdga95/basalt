// include/basalt/models/qwen4exp/kernels/loop_adapter.hpp - a recurrent-depth loop adapter for Qwen3.8-Flash-Next
// (Looped Qwen3.8-Flash-Next: jasontitus/loopedqwen-next, alesha-pro/Looped-Qwen3.8-Flash-Next, MIT).
//
// With T passes over the core layers [core_start, core_end) (16..31 of the 48), on the four-stream hyper-connection
// stack R (hc streams of n_embd, `hc_dim` = hc * n_embd values a token):
//
//   prelude  layers 0..core_start-1 leave the anchor stack `a`; core pass 0 runs unchanged and leaves m_0
//   pass p   (1..T-1) enters with
//              x = a + tanh(g_s) (n_s(m_{p-1}) rms(a) - a) + g_m B_e (A_e [n_s(m_{p-1}); n_a(a)])
//            (RMS norms and rms(a) per stream, A_e/B_e rank 128 over the whole stack); before each core layer
//              x <- x + dk x + g B_m (A_m n_m(m_{p-1}))                 (rank 128)
//            and inside each core layer rank-16 updates (alpha 32), gated by 1 + pass[p-1] + rem[T-1-p], add to the
//            GDN qkv / z / a / b / out projections, the QSA q (with its gate) / k / v / o projections, the router's
//            logits (before the softmax) and the shared expert's gate / up / down.  The routed experts take none.
//   LoopCD   (opt-in) before the coda: h = m + omega (m - ref), RMS-matched to m over the whole stack
//   coda     layers core_end.. ; with T > 1 the first `coda_layers` of them add the same updates, ungated.
//
// Every gate and weight is a function of the pass index and the passes remaining, so it is folded into the stored
// tensors at load time (one table per extra pass).  T = 1 is the base model.  The adapter's tensors stay FP32 and the
// low-rank products accumulate in FP32.  The transcription follows iamwavecut/ninfer-all's FP64 reference,
// tools/reference/qwen4_exp_loop.py (version-3 checkpoints: mixer source = the previous pass's core exit, s_hat =
// n_s(m) * rms(a), LoopCD RMS-matched over the whole stack, reference = the pass before the last).
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::kernels {

enum class LoopTarget : int {
    GdnQkv = 0, GdnZ, GdnA, GdnB, GdnOut,
    QsaQ, QsaK, QsaV, QsaO,
    Router, ShGate, ShUp, ShDown,
    Count
};

/// One low-rank update y += B (A x): A [rank][in], B [out][rank] on the device, B already scaled by alpha / rank and
/// by the pass gate.
struct LoopLora {
    const float* a = nullptr;
    const float* b = nullptr;
    int in = 0, out = 0, rank = 0;
    bool valid() const { return a != nullptr && b != nullptr && rank > 0; }
};

/// The entry's and one mixer's per-pass tables (device, hc_dim each).
struct LoopEntryPass { const float* tanh_gs = nullptr; const float* gm = nullptr; };
struct LoopMixerPass { const float* g = nullptr; const float* dk = nullptr; };

struct LoopAdapter {
    int passes = 1;                 ///< T; 1 = the base model (nothing of the adapter runs)
    int core_start = 16, core_end = 32;
    int coda_layers = 0;            ///< layers [core_end, core_end + coda_layers) take ungated updates when T > 1
    float cd_omega = 0.0f;          ///< LoopCD-Hidden weight on the last pass; 0 = off
    bool cd_ref_first = false;      ///< LoopCD reference: m_0 (true) or the pass before the last (false)
    int64_t n_embd = 0, hc = 0, hc_dim = 0;
    int entry_rank = 0, mixer_rank = 0;

    // device tensors
    const float* entry_norm_s = nullptr;   ///< hc_dim
    const float* entry_norm_a = nullptr;   ///< hc_dim
    const float* entry_a = nullptr;        ///< entry_rank x 2 hc_dim
    const float* entry_b = nullptr;        ///< hc_dim x entry_rank
    std::vector<LoopEntryPass> entry_pass; ///< [T - 1]
    struct Mixer {
        const float* norm = nullptr;       ///< hc_dim; nullptr = no mixer before this core layer
        const float* a = nullptr;          ///< mixer_rank x hc_dim
        const float* b = nullptr;          ///< hc_dim x mixer_rank
        std::vector<LoopMixerPass> pass;   ///< [T - 1]
    };
    std::vector<Mixer> mixers;             ///< [core_end - core_start]
    std::vector<LoopLora> core;            ///< [(T - 1) * core_len * Count]
    std::vector<LoopLora> coda;            ///< [coda_layers * Count]

    // device scratch, sized for `chunk` tokens a launch (callers loop over larger row counts)
    int chunk = 0;
    float* tmp = nullptr;      ///< chunk x 128: the rank-r products of the main stream
    float* tmp_side = nullptr; ///< chunk x 128: the same for the shared expert's side stream
    float* ws_s = nullptr;     ///< chunk x hc_dim: n_s(m) / n_m(m)
    float* ws_a = nullptr;     ///< chunk x hc_dim: n_a(a)
    float* ws_rms = nullptr;   ///< chunk x hc: rms(a) per stream

    bool on() const { return passes >= 2; }
    int core_len() const { return core_end - core_start; }
    bool in_core(int64_t l) const { return l >= core_start && l < core_end; }
    /// The update of `target` on layer `layer` at pass `pass` (0 outside the core = the coda's ungated one), or
    /// nullptr when there is none (a GDN layer has no QSA updates and the other way round).
    const LoopLora* lora(int pass, int64_t layer, LoopTarget target) const;
    bool has_any(int pass, int64_t layer, LoopTarget first, LoopTarget last) const;
    bool has_mixer(int core_step) const {
        return core_step >= 0 && core_step < (int) mixers.size() && mixers[(size_t) core_step].norm != nullptr;
    }
};

/// The loaded adapter (passes == 1 when none: every query below is then a no-op).
const LoopAdapter& loop_adapter();
/// Installs a loaded adapter (the loader in decode/loop_adapter.cpp builds it); `passes` < 2 clears it.
void loop_adapter_install(const LoopAdapter& a);

/// The workspace entry of pass `pass` (1..T-1): `out` = the formula above over n rows of hc_dim (`anchor`,
/// `state` = m_{p-1}; `out` may alias `state`, not `anchor`).
void loop_entry(const float* anchor, const float* state, float* out, int pass, int n, void* stream);
/// The cross-pass mixer before core step `core_step` of pass `pass`: `x` <- x + dk x + g B (A n(src)) in place.
void loop_mixer(float* x, const float* src, int pass, int core_step, int n, void* stream);
/// y[t][0..out) += B (A x[t]) for n rows (row strides x_ld / y_ld).  No-op for a null or invalid update.
void loop_lora_add(const float* x, int64_t x_ld, float* y, int64_t y_ld, const LoopLora* lora, int n, bool side,
                   void* stream);
/// LoopCD-Hidden over n rows of hc_dim: out = m + omega (m - ref), scaled to m's RMS over the whole row.
void loop_cd(const float* m, const float* ref, float* out, float omega, int n, void* stream);
/// The GDN gates from raw alpha / beta rows (n x hv): gate = softplus(alpha + dt) * ssm_a, beta = sigmoid(beta).
void loop_gdn_ab(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate,
                 float* beta_out, int hv, int n, void* stream);

/// The extra GDN and QSA state slots T passes need for the layers [lo, hi) (QSA layers are l % interval ==
/// interval - 1): (T - 1) per core layer of each kind inside the range; 0 without an adapter.
int64_t loop_extra_gdn_slots(int64_t lo, int64_t hi, int64_t qsa_interval);
int64_t loop_extra_qsa_slots(int64_t lo, int64_t hi, int64_t qsa_interval);

/// One visit of a layer in the looped order.
struct LoopStep {
    int64_t layer = 0;
    int pass = 0;            ///< 0 for the prelude, core pass 0 and the coda
    int core_step = -1;      ///< 0..core_len-1 on passes >= 1
    int64_t gdn_slot = -1;   ///< the GDN state ordinal (base ordinals first, then the extra passes')
    int64_t qsa_slot = -1;   ///< the QSA state ordinal
    bool entry_before = false;      ///< the workspace entry runs before this visit (core step 0, pass >= 1)
    bool mixer_before = false;      ///< a cross-pass mixer runs before this visit
    bool save_anchor_after = false; ///< the residual after this visit is the anchor (layer core_start - 1)
    bool save_exit_after = false;   ///< the residual after this visit is a pass's core exit (layer core_end - 1)
    bool cd_after = false;          ///< LoopCD applies after this visit (the last pass's exit, omega != 0)
    bool materialize_after = false; ///< the FFN write lands in R after this visit (not folded into the next read)
};

/// The visits of the layers [lo, hi) of an n_layers model.  Without an adapter: one visit a layer, pass 0, the
/// base state ordinals.  With one, [lo, hi) must hold the whole core or none of it.
std::vector<LoopStep> loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t lo, int64_t hi);

}  // namespace basalt::kernels
