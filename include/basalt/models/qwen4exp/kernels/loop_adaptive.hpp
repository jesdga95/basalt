// include/basalt/models/qwen4exp/kernels/loop_adaptive.hpp - Qwen4's adaptive gear for the shared looped adapter:
// the per-token Hyper-Connection syndrome and pass pick, and the 1x cache's snapshot of the core state slots.
//
// The gate reads the 4-stream Hyper-Connection residual R after pass 0 and pass 1 and writes the pass a token takes;
// the pick replaces the final pass's rows with the kept pass's rows for the tokens that exit early.  The 1x cache
// snapshots the core GDN/QSA state before and after pass 0, restores the before image before every extra pass and the
// after image once the last one ends, so the state the sequence keeps is pass 0's.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {
struct ModelGeometry;
struct SessionState;
}  // namespace basalt::core

namespace basalt::model::loop {
struct Config;
}  // namespace basalt::model::loop

namespace basalt::kernels {

/// The 4-stream Hyper-Connection unit-residual syndrome of `h` ([n_tok, hc * n_embd] rows, range [0, hc]), per token.
void loop_gate_syndrome(const float* h, float* syn, int n_tok, int n_embd, int hc, void* stream);

/// Pick each token's final residual by the gate: a token whose first syndrome is at most `tau1` takes the pass-0 rows,
/// one whose second is at most `tau2` takes the pass-1 rows, the rest keep R (the last pass's).  `syn` holds the first
/// syndromes in [0, n_tok) and the second in [n_tok, 2 * n_tok).  With `passes` below 3 the second half is ignored.
void loop_gate_select(float* R, const float* R_p0, const float* R_p1, const float* syn, float tau1, float tau2,
                      int n_tok, int hc_dim, int passes, void* stream);

/// Count a window's gate decisions from `syn`, and append them to `--loop-cal-dump` / `--loop-stats` when set.
/// Synchronous; call it after the stream that wrote `syn` was synchronised.
void loop_gate_observe(const basalt::model::loop::Config& c, const float* syn, int n_tok);
/// Forgets the collected statistics and syndrome dump (a new run or a new model).
void loop_gate_reset();

/// Bytes of one snapshot of the core state slots in [layer_lo, layer_hi): GDN state rows and the QSA image (the touched
/// blocks, the indexer tail and pooled rows) that `cache_1x` saves and restores.
struct LoopStateImage {
    uint64_t gdn = 0;   ///< the core GDN recurrence + conv rows
    uint64_t qsa = 0;   ///< every core QSA layer's image
};
LoopStateImage loop_state_image_bytes(const core::ModelGeometry& g, const core::SessionState& ss,
                                      const basalt::model::loop::Config& c, int64_t layer_lo, int64_t layer_hi,
                                      int64_t max_tok);

/// Snapshot / restore the core slots' state for the tokens at `cell0 .. cell0 + n_tok - 1` - or, with `steps` set,
/// each row at its own position (`steps[row * step_stride + kStepPos]`).  Capturable (kernels and async copies only).
/// `qsa_img` holds `LoopStateImage::qsa` bytes.  Only the adapter's core layers are touched.
bool loop_state_capture(const core::SessionState& ss, const core::ModelGeometry& g, const basalt::model::loop::Config& c,
                        int64_t layer_lo, int64_t layer_hi, int64_t cell0, const int32_t* steps, int step_stride,
                        int n_tok, int64_t max_tok, void* gdn_img, void* qsa_img, void* stream, std::string& err);
bool loop_state_restore(const core::SessionState& ss, const core::ModelGeometry& g, const basalt::model::loop::Config& c,
                        int64_t layer_lo, int64_t layer_hi, int64_t cell0, const int32_t* steps, int step_stride,
                        int n_tok, int64_t max_tok, const void* gdn_img, const void* qsa_img, void* stream,
                        std::string& err);

}  // namespace basalt::kernels
