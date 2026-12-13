// src/models/deepseek41/loop_adapter.hpp - DeepSeek-V4.1-Flash recurrent-depth loop adapter (`sushi-dsv41-loop-v1`)
// and LoopCD-Hidden.
//
// Opt-in (`--loop-adapter DIR [--loop-passes N] [--loop-cd-omega F]`).  When no directory is given nothing here is
// loaded and the model runs the stock path unchanged.  When loaded, T passes run over the core layers
// [core_start, core_end) with, between passes, an anchor-grounded 4-stream HCWorkspaceEntry (FP32 per-stream RMSNorm,
// RMS-matched interpolation and a low-rank gate), and the per-layer LoRAs added to the eight attention / shared-expert
// projections; the last pass may push its core output further from the previous pass's with ratio-preserving
// LoopCD-Hidden.  All activations are FP32.
//
// The FP32 math mirrors the exported reference (entry_apply, loop_cd, lora_delta, grouped_wo_a_lora_delta); the
// device bundle is loaded from a `sushi-dsv41-loop-v1` export directory (format & reference math attribution: see
// THIRD_PARTY_LICENSES).  The loader (host, `loop_adapter.cpp`) is free of CUDA so a CPU test can drive it; the CUDA
// kernels and the device upload live in `loop_adapter.cu`.
#pragma once

#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {

/// The epsilon every RMS mean in the loop math carries.
inline constexpr float kLoopEntryEps = 1e-6f;

// ---- host bundle (loader output, CUDA-free) ---------------------------------------------------------------------

/// One WorkspaceEntry: the per-(stream, dim) gates `gs`, `gm` (raw; the kernel takes tanh of `gs`) and the low-rank
/// projection `a` [2*hidden, entry_rank] and `b` [entry_rank, hidden], row-major.  `is_zero` short-circuits the entry
/// to a plain anchor copy.
struct DsEntryHost {
    std::vector<float> gs, gm;   ///< [hc_mult * hidden]
    std::vector<float> a;        ///< [2 * hidden * rank]
    std::vector<float> b;        ///< [rank * hidden]
    int rank = 0;
    bool is_zero = false;
};

/// A standard LoRA in the trainer layout: `a` [in_dim, rank] and `b` [rank, out_dim], row-major, `b` not yet scaled.
struct DsLoRAPairHost {
    bool present = false;
    std::vector<float> a, b;
    int in_dim = 0, out_dim = 0, rank = 0;
};

/// The grouped `wo_a` LoRA: `n_groups` stacked pairs over the local attention head groups, `a` [G, group_in, rank]
/// and `b` [G, rank, group_out], row-major.
struct DsGroupLoRAHost {
    bool present = false;
    std::vector<float> a, b;
    int n_groups = 0, group_in = 0, group_out = 0, rank = 0;
};

/// The eight LoRA targets of one layer, in trainer layout (`b` not yet scaled).
struct DsLayerLoRAHost {
    DsLoRAPairHost wq_a, wq_b, wkv, wo_b;
    DsGroupLoRAHost wo_a;
    DsLoRAPairHost sh_w1, sh_w3, sh_w2;
};

/// A parsed, host-resident loop adapter bundle: what the loader reads and validates before anything reaches the GPU.
struct DsLoopBundleHost {
    int core_start = 0, core_end = 0;   ///< the core is [core_start, core_end)
    int passes = 1;                     ///< trained pass count; entries are 1 .. passes-1
    int hidden = 0, hc_mult = 4;
    int entry_rank = 0, lora_rank = 0;
    float lora_scale = 1.0f;
    bool control = false;
    std::map<int, DsEntryHost> entries;         ///< key: pass q in [1, passes-1]
    std::map<int, DsLayerLoRAHost> core_lora;   ///< key: layer id in [core_start, core_end)
    std::map<int, DsLayerLoRAHost> coda_lora;   ///< key: layer id in [core_end, n_layers)
    uint64_t fingerprint = 0;                   ///< canonical content hash over all parsed weights & metadata
};

struct DsLoopRuntimeCfg;

/// Reads a `sushi-dsv41-loop-v1` export directory (`loop.json`, `entry.safetensors`, `core/`, `coda/`) into `out`,
/// validating every expected LoRA target strictly.  `expected_n_layers` (<= 0: unchecked) bounds the coda layers.
/// False with `err` when the bundle is absent, malformed, or drops a target.  Host only: no CUDA.
bool ds41_loop_parse_host(const std::string& dir, int expected_n_layers, DsLoopBundleHost& out, std::string& err);

/// Exact device weight bytes `DsLoopAdapter::upload` will allocate for `h` (used before `split_open()` to budget VRAM).
uint64_t ds41_loop_host_weight_bytes(const DsLoopBundleHost& h);

/// Deterministic state identity string for `ModelDesc::state_identity` (empty when `run_passes < 2 && !h.control`,
/// matching stock so non-looped runs share the stock conversation cache).  Host only: no CUDA.
std::string ds41_loop_state_identity(const DsLoopBundleHost& h, int run_passes, const DsLoopRuntimeCfg& cfg);

// ---- device bundle (owned by DsModel) ---------------------------------------------------------------------------

/// One WorkspaceEntry on the device, FP32 (`gs`, `gm` [hc_mult * hidden]; `a` [2*hidden, rank]; `b` [rank, hidden]).
/// `hidden` / `hc` record the geometry the weights were built for; the caller must match them against the model before
/// calling `ds41_entry_apply` (whose `gs[h * hidden + j]` indexing is only in-bounds for that geometry).
struct DsEntryWeights {
    float* gs = nullptr;
    float* gm = nullptr;
    float* a = nullptr;
    float* b = nullptr;
    int rank = 0;
    int hidden = 0, hc = 0;
    bool is_zero = false;
};

/// A standard LoRA on the device: `a` [in_dim, rank] and `b_eff` [rank, out_dim] with `lora_scale` pre-folded, FP32.
struct DsLoRAPair {
    float* a = nullptr;
    float* b_eff = nullptr;
    int in_dim = 0, out_dim = 0, rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
};

/// The grouped `wo_a` LoRA on the device, FP32: `a` [G, group_in, rank], `b_eff` [G, rank, group_out].
struct DsGroupLoRA {
    float* a = nullptr;
    float* b_eff = nullptr;
    int n_groups = 0, group_in = 0, group_out = 0, rank = 0;
    bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0 && n_groups > 0; }
};

/// One layer's device LoRAs; absent targets are invalid.
struct DsLayerLoRA {
    DsLoRAPair wq_a, wq_b, wkv, wo_b;
    DsGroupLoRA wo_a;
    DsLoRAPair sh_w1, sh_w3, sh_w2;
    bool any_attention() const {
        return wq_a.valid() || wq_b.valid() || wkv.valid() || wo_a.valid() || wo_b.valid();
    }
    bool any_shared() const { return sh_w1.valid() || sh_w3.valid() || sh_w2.valid(); }
    bool any() const { return any_attention() || any_shared(); }
};

/// Runtime LoopCD schedule and LoRA scaling configuration.
struct DsLoopRuntimeCfg {
    float cd_omega = 0.0f;
    int cd_decay_start = 0;
    int cd_decay_end = 0;
    float cd_min_omega = 0.0f;
    float cd_answer_omega = NAN;   ///< NaN = follow schedule; finite = override once </think> is generated
    float lora_scale_mult = 1.0f;  ///< multiplier folded onto adapter's lora_scale at upload
    int32_t think_end_id = -1;     ///< token id of "</think>" (-1 = unavailable)
};

/// A device-resident loop adapter bundle.  DsModel owns one; null when the run has none.
class DsLoopAdapter {
public:
    DsLoopAdapter() = default;
    ~DsLoopAdapter();
    DsLoopAdapter(const DsLoopAdapter&) = delete;
    DsLoopAdapter& operator=(const DsLoopAdapter&) = delete;

    /// Parses `dir` and uploads every weight as FP32 to the current CUDA device, folding `lora_scale` into each
    /// LoRA `b`.  False with `err` when the bundle is invalid or the device is short.
    bool load(const std::string& dir, int expected_n_layers, std::string& summary, std::string& err);

    /// Uploads a pre-parsed host bundle onto the current CUDA device with runtime `run_passes` and `cfg`.
    bool upload(const DsLoopBundleHost& h, int run_passes, const DsLoopRuntimeCfg& cfg, int expected_n_layers,
                std::string& summary, std::string& err);
    bool upload(const DsLoopBundleHost& h, int run_passes, float cd_omega, int expected_n_layers,
                std::string& summary, std::string& err) {
        DsLoopRuntimeCfg cfg;
        cfg.cd_omega = cd_omega;
        return upload(h, run_passes, cfg, expected_n_layers, summary, err);
    }

    /// Frees the device allocations.
    void free();

    bool is_loaded() const { return loaded_; }
    /// Looped only when there are extra passes or a control signal is wired (the LoRA / gate weights then matter).
    bool active() const { return loaded_ && (run_passes_ >= 2 || control_); }
    /// True if any phase (thinking, decayed, or answer) can request a non-zero LoopCD omega.
    bool cd_active() const {
        if (!loaded_ || run_passes_ < 2) return false;
        if (cd_omega_ != 0.0f) return true;
        if (cd_decay_end_ > cd_decay_start_ && cd_min_omega_ != 0.0f) return true;
        if (std::isfinite(cd_answer_omega_) && cd_answer_omega_ != 0.0f) return true;
        return false;
    }
    /// Effective LoopCD omega at `gen_tokens` generated tokens (0 during prefill) and `after_think_end`.
    float effective_cd_omega(int64_t gen_tokens, bool after_think_end) const {
        if (after_think_end && std::isfinite(cd_answer_omega_)) return cd_answer_omega_;
        if (cd_decay_end_ <= cd_decay_start_ || cd_decay_end_ <= 0) return cd_omega_;
        if (gen_tokens <= cd_decay_start_) return cd_omega_;
        if (gen_tokens >= cd_decay_end_) return cd_min_omega_;
        const float t = (float) (gen_tokens - cd_decay_start_) / (float) (cd_decay_end_ - cd_decay_start_);
        return cd_omega_ + t * (cd_min_omega_ - cd_omega_);
    }

    int core_start() const { return core_start_; }
    int core_end() const { return core_end_; }
    int core_len() const { return core_end_ - core_start_; }
    int passes() const { return run_passes_; }
    int trained_passes() const { return trained_passes_; }
    float cd_omega() const { return cd_omega_; }
    int cd_decay_start() const { return cd_decay_start_; }
    int cd_decay_end() const { return cd_decay_end_; }
    float cd_min_omega() const { return cd_min_omega_; }
    float cd_answer_omega() const { return cd_answer_omega_; }
    int32_t think_end_id() const { return think_end_id_; }
    int hidden() const { return hidden_; }
    int hc_mult() const { return hc_mult_; }
    int entry_rank() const { return entry_rank_; }
    int lora_rank() const { return lora_rank_; }
    bool control() const { return control_; }
    uint64_t weight_bytes() const { return weight_bytes_; }

    /// The entry for pass `pass` (`1 <= pass < trained_passes_`); null when absent or out of range (no clamping).
    /// A zero entry (a plain anchor copy) is present with `is_zero` set and null weight pointers.
    const DsEntryWeights* entry_for_pass(int pass) const {
        if (!loaded_ || pass < 1 || pass >= trained_passes_ || pass >= (int) entries_.size()) return nullptr;
        const DsEntryWeights& e = entries_[(size_t) pass];
        return (e.is_zero || e.gs != nullptr) ? &e : nullptr;
    }

    /// The layer's device LoRAs, or null when the layer carries none.
    const DsLayerLoRA* lora_for(int layer) const {
        if (!loaded_ || layer < 0 || layer >= (int) loras_.size()) return nullptr;
        const DsLayerLoRA& l = loras_[(size_t) layer];
        return l.any() ? &l : nullptr;
    }

    // Internal: used by the loader in `loop_adapter.cu` to place device allocations.
    void* dev_alloc(size_t bytes, std::string& err);

private:
    bool loaded_ = false;
    int core_start_ = 0, core_end_ = 0, trained_passes_ = 1, run_passes_ = 1, hidden_ = 0, hc_mult_ = 4;
    int entry_rank_ = 0, lora_rank_ = 0;
    float lora_scale_ = 1.0f, cd_omega_ = 0.0f;
    int cd_decay_start_ = 0, cd_decay_end_ = 0;
    float cd_min_omega_ = 0.0f, cd_answer_omega_ = NAN;
    int32_t think_end_id_ = -1;
    bool control_ = false;
    uint64_t weight_bytes_ = 0;
    int device_ = -1;
    std::vector<DsEntryWeights> entries_;   ///< indexed by pass slot (index 0 unused)
    std::vector<DsLayerLoRA> loras_;         ///< indexed by global layer id
    std::vector<void*> dev_allocs_;
};

// ---- CUDA kernels (device pointers, FP32) -----------------------------------------------------------------------

/// HCWorkspaceEntry for one pass.  `anchor`, `s`, `out`: [T, hc, hidden] contiguous FP32 device (`out` may alias `s`).
/// `gs`, `gm`: [hc, hidden]; `a`: [2*hidden, rank]; `b`: [rank, hidden].  When `is_zero`, `out` is a copy of `anchor`.
/// `scratch`: at least 3 * T * hc * hidden + T * hc + T * hc * rank floats (null allocates on `stream`).  False when
/// the scratch could not be obtained or a launch failed.
bool ds41_entry_apply(const float* anchor, const float* s, const float* gs, const float* gm, const float* a,
                      const float* b, int rank, bool is_zero, int T, int hc, int hidden, float* out, float* scratch,
                      void* stream);

/// Ratio-preserving LoopCD-Hidden.  `final`, `ref`, `out`: [T, hc, hidden] contiguous FP32 device (`out` may alias
/// `final`).  When `omega == 0.0f`, `out` is a copy of `final`.  False when a launch failed.
bool ds41_loop_cd(const float* final_in, const float* ref, float omega, int T, int hc, int hidden, float* out,
                  void* stream);

/// Adds a LoRA delta to `y`: `y[t, o] += sum_r (sum_in x[t, in] * a[in, r]) * b_eff[r, o]` in FP32.
/// `x`: [T, x_ld]; `y`: [T, y_ld]; `a`: [in_dim, rank]; `b_eff`: [rank, out_dim].  `scratch`: at least T * rank floats.
/// False when the scratch could not be obtained or a launch failed.
bool ds41_lora_add(const float* x, int x_ld, float* y, int y_ld, const float* a, const float* b_eff, int in_dim,
                   int out_dim, int rank, int T, float* scratch, void* stream);

/// The grouped `wo_a` LoRA: for `g` in [0, n_groups): `oa[t, g, o] += sum_r (sum_in attn[t, g, i] * a[g, i, r]) *
/// b_eff[g, r, o]` in FP32.  `attn`: [T, n_groups, group_in]; `oa`: [T, n_groups, group_out].  `scratch`: at least
/// T * n_groups * rank floats.  False when the scratch could not be obtained or a launch failed.
bool ds41_grouped_wo_a_lora_add(const float* attn, float* oa, const float* a, const float* b_eff, int n_groups,
                                int group_in, int group_out, int rank, int T, float* scratch, void* stream);

}  // namespace basalt::models::deepseek41
