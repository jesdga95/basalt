// include/basalt/models/qwen4exp/kernels/loop_adapter.hpp
// Opt-in Looped-Qwen4-35B-A3B sidecar adapter state, virtual layer schedule, and CUDA kernels.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

struct LoopStep {
    int64_t phys_layer = 0;
    int pass = 0;
    int64_t gdn_slot = -1;
    int64_t qsa_slot = -1;
    bool has_mixer = false;
    bool is_prelude_end = false;
    bool is_core_start = false;
    bool is_core_end = false;
    bool is_final_pass = true;
};

class LoopAdapter {
public:
    LoopAdapter() = default;
    ~LoopAdapter();
    LoopAdapter(const LoopAdapter&) = delete;
    LoopAdapter& operator=(const LoopAdapter&) = delete;

    bool loaded() const { return loaded_; }
    int64_t core_start() const { return core_start_; }
    int64_t core_end() const { return core_end_; }
    int num_passes() const { return num_passes_; }
    int64_t hc() const { return hc_; }
    int64_t hidden_size() const { return hidden_size_; }
    int64_t rank() const { return rank_; }
    bool delta_rms_match() const { return delta_rms_match_; }
    bool sushi_compat() const { return sushi_compat_; }
    float loopcd_omega() const { return loopcd_omega_; }
    bool loopcd_ref_penult() const { return loopcd_ref_penult_; }
    float loopcd_outlier_thresh() const { return loopcd_outlier_thresh_; }
    uint64_t digest() const { return digest_; }

    int64_t n_steps() const { return (int64_t) steps_.size(); }
    int64_t n_gdn_virt() const { return n_gdn_virt_; }
    int64_t n_qsa_virt() const { return n_qsa_virt_; }
    const std::vector<LoopStep>& steps() const { return steps_; }
    const LoopStep& step(int64_t s) const { return steps_[(size_t) s]; }
    const std::vector<int64_t>& mixer_layers() const { return mixer_layers_; }
    int mixer_index(int64_t phys_layer) const;

    static bool build_schedule(int64_t n_layers, int64_t qsa_interval, int64_t core_start, int64_t core_end,
                               int num_passes, const std::vector<int64_t>& mixer_layers,
                               std::vector<LoopStep>& out_steps, int64_t& out_gdn, int64_t& out_qsa,
                               std::string& err);

    void reset();

    // Populated by load_loop_adapter(); owned device buffers freed by reset() / destructor.
    bool loaded_ = false;
    int64_t core_start_ = 0;
    int64_t core_end_ = 0;
    int num_passes_ = 1;
    int64_t hc_ = 4;
    int64_t hidden_size_ = 2048;
    int64_t rank_ = 128;
    bool delta_rms_match_ = true;
    bool sushi_compat_ = false;
    float loopcd_omega_ = 0.0f;
    bool loopcd_ref_penult_ = false;
    float loopcd_outlier_thresh_ = 8.0f;
    uint64_t digest_ = 0;
    int64_t n_gdn_virt_ = 0;
    int64_t n_qsa_virt_ = 0;
    std::vector<int64_t> mixer_layers_;
    std::vector<int> mixer_map_;   // indexed by phys_layer -> mixer_index or -1
    std::vector<LoopStep> steps_;

    float* d_entry_norm_a = nullptr;    // [hc, hidden]
    float* d_entry_norm_s = nullptr;    // [hc, hidden]
    uint16_t* d_entry_a = nullptr;      // BF16 [rank, 2 * hc * hidden]
    uint16_t* d_entry_b = nullptr;      // BF16 [hc * hidden, rank]
    std::vector<float*> d_entry_gs_tanh;
    std::vector<float*> d_entry_gm_eff;

    std::vector<float*> d_mix_norm;     // [M] -> F32 [hc, hidden]
    std::vector<uint16_t*> d_mix_a;     // [M] -> BF16 [rank, hc * hidden]
    std::vector<uint16_t*> d_mix_b;     // [M] -> BF16 [hc * hidden, rank]
    std::vector<std::vector<float*>> d_mix_gamma_eff;             // [pass][mi]
    std::vector<std::vector<float*>> d_mix_one_plus_dkappa_eff;   // [pass][mi]
};

LoopAdapter& loop_adapter();

/// Flush pending HC write: R[t,h,d] += bo[t,d] * (2 * sigmoid(inj[t,h] / hc)).
void loop_hc_flush(float* R, const float* bo, const float* inj, int64_t hc, int64_t N, int64_t T, void* stream);

void loop_entry_prep_f32(const float* anchor, const float* m_prev, const float* norm_a, const float* norm_s,
                         float* cat_f32, float* rms_a, float* rms_s, int64_t hc, int64_t N, int64_t T, float eps,
                         void* stream);

void loop_entry_prep_bf16(const float* anchor, const float* m_prev, const float* norm_a, const float* norm_s,
                          uint16_t* cat_bf16, float* rms_a, float* rms_s, int64_t hc, int64_t N, int64_t T, float eps,
                          void* stream);

void loop_entry_finish(const float* anchor, const float* m_prev, const float* norm_s, const float* rms_a,
                       const float* rms_s, const float* delta, const float* gs_tanh, const float* gm_eff,
                       float* R_out, int64_t hc, int64_t N, int64_t T, bool delta_rms_match, float eps, void* stream);

void loop_mixer_prep_f32(const float* m_prev, const float* norm_w, float* u_f32, int64_t hc, int64_t N, int64_t T,
                         float eps, void* stream);

void loop_mixer_prep_bf16(const float* m_prev, const float* norm_w, uint16_t* u_bf16, int64_t hc, int64_t N, int64_t T,
                          float eps, void* stream);

void loop_mixer_finish(const float* x, const float* delta, const float* one_plus_dkappa, const float* gamma,
                       float* R_out, int64_t hc, int64_t N, int64_t T, bool delta_rms_match, float eps, void* stream);

void loop_cd_hidden(const float* m_prev, const float* m_ref, float* R_out, int64_t hc, int64_t N, int64_t T,
                    float omega, bool rms_match, float outlier_rms_thresh, float eps, void* stream);

void loop_f32_to_bf16(const float* src, uint16_t* dst, int64_t count, void* stream);

/// Decode composite helpers (T in 1..8, CUDA-graph capture safe).
void loop_apply_workspace_entry_decode(const LoopAdapter& la, int pass, const float* anchor, const float* m_prev,
                                       float* R_out, float* cat_f32, float* mid_f32, float* delta_f32, float* rms_buf,
                                       int T, void* stream);

void loop_apply_mixer_decode(const LoopAdapter& la, int pass, int mixer_idx, const float* x, const float* m_prev,
                             float* R_out, float* u_f32, float* mid_f32, float* delta_f32, int T, void* stream);

}  // namespace basalt::kernels
