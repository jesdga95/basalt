#pragma once

#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include <initializer_list>
#include "basalt/models/qwen4exp/loop_hooks.hpp"
#include <string>
#include <vector>

namespace basalt::kernels {
struct Exl3ExpertDesc;
}

namespace basalt::core {

struct Verifier::WindowRecorder {
    WindowRecorder(Verifier& v, int T, cudaStream_t cs, std::string& err) : v_(v), T(T), cs(cs), err(err) {}

    bool run();
    bool inputs();
    bool ple_fork();
    bool pre(size_t k);
    bool gdn(int64_t l, const LayerView& v, bool read_q8, bool gs_split);
    bool qsa(int64_t l, const LayerView& v, bool read_q8);
    bool post(size_t k);
    bool dense_ffn(int64_t l, const LayerView& v);   // a dense model's feed-forward in place of the router, the experts and the combine
    bool layer_tail(int64_t l);
    bool has_lora() const {
        for (int target = 0; target < kLoopTargets; ++target)
            if (loop_lora(v_.lp_, *cur, target)) return true;
        return false;
    }
    bool head();
    /// An adapted window's step at layer l: `x`, `in` wide, through the factors of each place onto its output rows. The places
    /// share x and are launched as one; without factors at any of them nothing is. `region`: the stream's scratch.
    struct AdStep { basalt::models::qwen4exp::Proj at; float* y; int64_t ld; };
    void adapt(int64_t l, std::initializer_list<AdStep> places, const float* x, int64_t in, int region, cudaStream_t on, int t0 = 0,
               int rows = 0);
    bool touched(int64_t l, basalt::models::qwen4exp::Proj at) const;
    bool touched_gdn(int64_t l) const;   // one of the DeltaNet's projections
    // The solo FP16 writer has no streamed or ring host copy.
    bool solo_fp16(const QsaState& st) const {
        return !v_.batch_rec_ && st.kv_mode == 0 && !st.kv_int8 && !st.kv_k8v5 && !st.kv_rot && !st.kv_hybrid && !st.kv_q4;
    }
    /// The residual streams change after layer l (a vector's layer), so its write is not left to the next read.
    bool steered(int64_t l) const { return touched(l, basalt::models::qwen4exp::Proj::Stream); }
    /// What changes them; `write`: the layer's own write first.
    void steer(int64_t l, bool write);
    bool touched_place(int place) const;
    void adapt_embedding();   // emb_ [T][N]
    void adapt_head();        // head_logits_ from head_mixed_
    /// The routed experts of one launch: the plan it ran and the scratch and rows it wrote. `tile`: the tile kernels' type, 0 the
    /// grouped ones, whose layout is `L` (and whose group blobs are `grp_ptr` for EXL3/STQ layers).
    void adapt_experts(int64_t l, int tile, const kernels::NativeExpertLayout& L, const int32_t* start, const int32_t* groups,
                       const int32_t* dst, void* scratch, float* down, const unsigned long long* grp_ptr = nullptr);
    /// Same for a per-expert STQ-PAIR1 v8 device-planned launch (`exl3_expert_grouped_v8_dev`).
    void adapt_experts_v8_dev(int64_t l, int64_t n_embd, int64_t n_ff, const kernels::Exl3ExpertDesc* descs,
                              const unsigned long long* grp_ptr, const int32_t* start, const int32_t* groups,
                              const int32_t* dst, void* scratch, float* down);
    /// The same around the shared expert's (a dense model's feed-forward's) products, given to `nw`, which `step` outlives.
    struct AdShared { WindowRecorder* r; int64_t l; const float* x; float *gate, *up, *out; cudaStream_t on; };
    void adapt_shared(AdShared& step, kernels::NativeSharedWeights& nw);
    float* Rt(int t) const { return v_.R_ + (size_t) t * HC * N; }
    void stamp(int64_t l, int i) const {
        if (v_.prof_on_) kernels::gpu_stamp(v_.prof_, (int) (l * kProfPer + i), cs);
    }
    bool lazy_layer(int64_t l) const { return lazy && l < v_.le_ && gdn_idx[(size_t) l] > gdn_first; }
    // the looped adapter: the visit's LoRA for `target`, if it has one, added to y (each target its own scratch); false
    // (err set) when it fails
    bool lora(int target, const float* x, int64_t ldx, float* y, int64_t ldy) const {
        const kernels::LoopLora* w = loop_lora(v_.lp_, *cur, target);
        if (w == nullptr) return true;
        std::string ke;
        if (kernels::loop_lora_rows(*w, x, ldx, y, ldy, T, lora_tmp(target), cs, ke)) return true;
        err = std::string("verify loop: the ") + kLoopTargetNames[target] + " LoRA: " + ke;
        return false;
    }
    float* lora_tmp(int target) const { return v_.lora_tmp_ + (size_t) target * MT * v_.lora_rank_; }

    Verifier& v_;
    int T;
    cudaStream_t cs;
    std::string& err;
    const ModelGeometry& g = *v_.g_;
    const WeightTable& wt = *v_.wt_;
    SessionState& ss = *v_.ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = v_.max_t_;
    const kernels::QsaShapes s = verify_detail::shapes_of(g);
    const kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) kernels::NG_HIST * kernels::ple_hc_dim();
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && v_.ple_stage();
    const bool dm = v_.batch_rec_ ? v_.batch_tail(T) : v_.tail_on() && T <= v_.dm_rows_;   // the device-planned tail (one group; a window wider than the tail holds plans on the host)
    // each hyper-connection read (and the FFN read's router) as one kernel; the next read's w_norm is prefetched into
    // L2 at its end
    // (the fused read is built for Flash-Next's widths only)
    // the fused read: Flash-Next's widths, and the 2048-wide shape's build of it (no router there)
    const bool dec_hc = kernels::hc_fused_supported() && !g.dense() &&
                        (basalt::models::qwen4exp::shape_is_flash() ||
                         basalt::models::qwen4exp::shape_index() == basalt::models::qwen4exp::kA3bShape);
    // the dense chain's kernels (pdl.hpp) may start during the previous kernel's tail.  Only where that previous kernel
    // is one of them or another plain kernel; never with the profile's stamps.
    const bool pdl = v_.pdl_rec_ && !v_.prof_on_;
    const bool adapted = v_.batch_rec_ ? v_.adapted_ : ss.adapter >= 0;
    // the chain's kernels let their dependents in early (pdl.hpp), which stage their weights
    const bool pdl2 = pdl && kernels::pdl2_requested();

    bool ple_side = false;
    bool ple_open = false;   // the PLE side branch is forked and not joined yet
    const int32_t* pos_k = nullptr;
    const int32_t* pos_i = nullptr;
    std::vector<int64_t> gdn_idx, qsa_idx;
    const std::vector<LoopStep>& steps = v_.steps_;   // the window's layer visits (loop_hooks.hpp): each layer once without the looped adapter
    const LoopStep* cur = nullptr;   // the step pre/post record
    int64_t gdn_first = -1;
    bool lazy = false;
    kernels::GdnCommitLayers lazy_args{};
    bool lz_open = false;   // a lazy launch not joined yet
    bool ring_fork = false;   // the group's ring stream is joined in post
    int mid_ord = 0;   // the mid chain's launches so far in this graph
    bool glue_on = false;   // post's gate/up launch plans the group's VRAM share
    bool comb_def = false;   // post left the routed experts' combine to the next layer's first read (or flush_comb)
    void flush_comb();
    int comb_columns(int64_t l) const;
    bool packed_xh = false;   // the paired router packed the expert input this layer
    bool dm_fused = false;   // the paired router built this layer's single-GPU DmPlan
    bool sh_read = false;   // the FFN read gave the shared expert its gate and q8_1 rows; post's combine gates it
    bool sh_gate_late = false;   // post's one-launch combine applies the shared expert's gate (sh_g_, the router's extra row)
    bool comb_next(int64_t l) const;   // the next layer's first read forms layer l's combine
    bool pf_open = false;   // an async disk prefetch for the next QSA layer is live on qs_[2]
    kernels::DmRouteArgs glue_ring;   // the ring's work for post's gate/up launch

    bool fuse_head_gr = false;
};

}  // namespace basalt::core
