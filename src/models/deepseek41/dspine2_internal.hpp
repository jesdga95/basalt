// src/models/deepseek41/dspine2_internal.hpp - the DSpine2 drafter (see dspine2.hpp): its file contract, what it
// knows of each session window, and Dspine2Drafter::Impl.  The stages reuse the DeepSeek decode kernels as DSpark does.
#pragma once

#include "models/deepseek41/dspine2.hpp"
#include "models/deepseek41/dspine2_kernels.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/deepseek41/attn.hpp"
#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_runtime.h>

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::deepseek41 {
namespace dspine2_detail {

constexpr int kStages = 3;
constexpr int kN = kDspine2N;
constexpr int kUsed = 3;
constexpr int kFF = 2304;
constexpr int kMaxExperts = 128;
constexpr int kAuxRank = 1024;
constexpr int kAuxLayers = 4;
constexpr int kMaskSlots = kDspine2Block - 1;
constexpr int kCommitRows = 16;             // rows of one commit pass
constexpr float kEps = 1e-20f;
constexpr float kBridgeEps = 1e-6f;         // the tail's norms
constexpr float kExpertClamp = 10.f;
constexpr float kExpertWeightScale = 1.5f;
constexpr int kBf16 = 30;
constexpr int kQ6k = 14;
constexpr int kMxfp8 = 46;
constexpr int kMinBlock = 5;                // of a file, and of a pass over several sessions (fewer graphs)
constexpr const char* kShortlist = "shortlist.weight";   // the output matrix again, quantized: the first pass reads it

/// What a file says beside its tensors.
struct Meta {
    int experts = 0, block = 0;
    int32_t mask_id = 0;
    float tail_scale = 0.0f;
};

enum class Kind { F32, Dense, Expert };
struct Want {
    std::string name;
    std::vector<uint64_t> shape;
    Kind kind;
};
/// Every tensor a file with `experts` experts per stage holds (kShortlist is optional beside them).
std::vector<Want> wanted_tensors(int experts);
/// Why this build cannot run the file beside a model of `n_vocab` tokens, empty when it can; `out` then holds its numbers.
std::string file_problem(const std::map<std::string, MetaValue>& meta, const std::vector<TensorInfo>& tensors,
                         uint64_t data_bytes, int n_vocab, Meta& out);

/// Which positions the card's per-window rows belong to.
struct WindowState {
    std::array<int64_t, kDspine2Ring> own_pos;   ///< of each own-latent slot, -1: none
    int64_t prev_pos = -1;                       ///< of the kept fused row
    int64_t union_pos = -1;                      ///< the row whose selections the union holds

    WindowState() { own_pos.fill(-1); }
    void reset() { *this = WindowState(); }
    void forget_from(int64_t pos);
    /// Rows pos0 .. pos0 + n - 1 were committed; whatever was known at or after pos0 is gone.
    void commit(int64_t pos0, int n, bool with_union);
    /// Bit r: the own latents of position start + r are there.
    void own_mask(int64_t start, int n, uint32_t out[4]) const;
};

struct W {
    void* p = nullptr;
    int type = 0;
};
struct Stage {
    W wq_a, wq_b, wkv, wo_a, wo_b, sh_gate, sh_up, sh_down, swa_wkv;
    void* experts = nullptr;                // each [gate | up | down], expert_stride bytes apart
    size_t expert_stride = 0;
    kernels::NativeExpertLayout layout;
    float *router = nullptr, *router_bias = nullptr;
    float *attn_norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr, *sinks = nullptr, *ffn_norm = nullptr,
          *hc_attn_fn = nullptr, *hc_attn_scale = nullptr, *hc_attn_base = nullptr, *hc_ffn_fn = nullptr,
          *hc_ffn_scale = nullptr, *hc_ffn_base = nullptr, *swa_in_norm = nullptr, *swa_kv_norm = nullptr,
          *swa_gate = nullptr;
};

/// What a block sends the host, in one piece: the [S][kDspine2Tok] tokens, then for each row its confidence, its
/// proposal's ids and their probabilities.
struct Draws {
    int32_t* tok;
    float* conf;
    int32_t* q_ids;
    float* q_p;
    Draws(int32_t* base, int S, int rows)
        : tok(base), conf(reinterpret_cast<float*>(tok + S * kDspine2Tok)), q_ids(reinterpret_cast<int32_t*>(conf + rows)),
          q_p(reinterpret_cast<float*>(q_ids + rows * kDsparkQMax)) {}
    static size_t words(size_t S, size_t rows) { return S * kDspine2Tok + rows * (1 + 2 * kDsparkQMax); }
};

/// What the drafter reads of the target.
struct Source {
    int n_vocab = 0;
    const void* head = nullptr;         ///< the output matrix, on the drafter's card
    int head_type = kBf16;              ///< its ggml type: BF16 or Q6_K
    core::FileRange tokens;             ///< the BF16 token table; empty: load() fills one from embedding_row
    std::function<bool(int32_t, float*, std::string&)> embedding_row;
    core::LoadPlan* plan = nullptr;     ///< the start's reads; null: the files are read at once (tests)
};

}  // namespace dspine2_detail

struct Dspine2Drafter::Impl {
    using W = dspine2_detail::W;

    dspine2_detail::Source src;
    int device = 0;
    cudaStream_t st = nullptr, br_st = nullptr;
    cudaEvent_t ev_t[4] = {}, ev_br[2] = {}, ev_in = nullptr;   // ev_t: start, stages, shortlist and tail done
    std::vector<void*> allocs, host_allocs;

    // weights
    dspine2_detail::Meta meta;
    dspine2_detail::Stage stage[dspine2_detail::kStages];
    W aux_down, aux_gate, aux_up, eh_proj, slot_down, slot_up, gate_h, gate_e, up_h, up_e, tail_down, shortlist;
    size_t slot_up_bytes = 0;               // of one of the seven matrices behind slot_up.p
    float *aux_norm = nullptr, *l40_norm = nullptr, *aux_bias = nullptr, *e_norm = nullptr, *h_norm = nullptr,
          *entry_gate = nullptr, *slot_embed = nullptr, *slot_e_norm = nullptr, *slot_h_norm = nullptr, *out_norm = nullptr,
          *tail_h_norm = nullptr, *tail_e_norm = nullptr, *mask_emb = nullptr;
    const uint16_t* tokens = nullptr;       // the token table in pinned host memory, as the card reads it
    RopeTable rope;
    uint64_t bytes_taken = 0;

    // per window
    std::vector<dspine2_detail::WindowState> win;
    int opened = 0;
    uint16_t* own = nullptr;                // [window][stage][kDspine2Ring][512] bf16
    float* prev = nullptr;                  // [window][n]
    int32_t* unions = nullptr;              // [window][kDspine2Union]

    // scratch: commits
    float *c_norm = nullptr, *c_a = nullptr, *c_g = nullptr, *c_up = nullptr, *c_fused = nullptr;
    // scratch: `rows_cap` block rows of `slots_cap` sessions
    int slots_cap = 1, rows_cap = kDspine2Block;
    Dspine2Inputs in{};
    float *eh1 = nullptr, *eh2 = nullptr, *rms_raw = nullptr, *rms_fused = nullptr, *eh = nullptr, *down7 = nullptr,
          *lat = nullptr, *ups = nullptr, *cur = nullptr, *x = nullptr, *x2 = nullptr, *normed = nullptr,
          *coef_a = nullptr, *coef_f[2] = {}, *hc_ws = nullptr, *kvraw = nullptr, *qr = nullptr, *q = nullptr,
          *attn = nullptr, *mws = nullptr, *oa = nullptr, *attn_o = nullptr, *rlogits = nullptr, *rw = nullptr,
          *moe_d = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_h = nullptr, *sh_out = nullptr, *ffn_sum = nullptr,
          *hcout = nullptr, *h_base = nullptr, *logits = nullptr, *hn = nullptr, *gh = nullptr, *uh = nullptr,
          *ge = nullptr, *ue = nullptr, *td = nullptr, *h_tail = nullptr, *score = nullptr;
    uint16_t *win_keys = nullptr, *comp_keys = nullptr;
    int32_t *ids = nullptr, *cand = nullptr;
    void *xq = nullptr, *xq2 = nullptr, *sh_q1 = nullptr, *sh_q2 = nullptr, *moe_scratch = nullptr,
         *topk_ws = nullptr;
    Dspine2Groups groups;
    DsparkDrawMeta* draw = nullptr;         // [slot]

    // host staging: mapped (_dev: as the card reads it) or copied
    Dspine2SlotMeta *h_meta = nullptr, *h_meta_dev = nullptr;
    float *h_emb = nullptr, *h_emb_dev = nullptr;
    DsparkDrawMeta* h_draw = nullptr;
    int32_t* h_tok = nullptr;               // Draws, as at in.tok

    // graphs by sessions and rows
    struct Graphs {
        cudaGraphExec_t stages = nullptr, shortlist = nullptr, tail = nullptr;
    };
    Graphs graphs[kDspine2Slots + 1][kDspine2Block + 1];

    // the block in flight
    int live_slots = 0, live_rows = 0;
    DsparkBatchItem live[kDspine2Slots] = {};
    bool live_drawn[kDspine2Slots] = {};
    int64_t blocks = 0;
    double ms_stages = 0, ms_shortlist = 0, ms_tail = 0;

    // dspine2_load.cpp
    ~Impl();
    bool alloc(void** p, size_t bytes);
    template <class T>
    bool buf(T*& p, size_t count) {
        return alloc((void**) &p, count * sizeof(T));
    }
    template <class T>
    bool pinned(T*& p, size_t count, T** mapped = nullptr);
    /// Weights, streams and scratch on the current device.
    bool load(const core::FileRange& section, int windows, std::string& err);
    bool load_weights(const core::FileRange& section, std::string& err);
    bool make_scratch(int windows);

    // dspine2_run.cpp
    static void after(cudaStream_t from, cudaStream_t to, cudaEvent_t ev);
    void commit(const Dspine2StepInput& in);
    void run_entry(int S, int n);
    void run_moe(int l, int rows);
    void run_stage(int l, int S, int n);
    void run_stages(int S, int n);
    void run_shortlist(int S, int n);
    void run_tail(int S, int n);
    template <class F>
    bool launch(cudaGraphExec_t& exec, F&& body, std::string& err);
    bool start(const DsparkBatchItem* items, const Dspine2DraftContext* ctxs, int S, std::string& err);
    bool finish(DsparkDraft* out, std::string& err);
};

}  // namespace basalt::models::deepseek41
