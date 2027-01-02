// Muse-Glimmer 1.5 TP2 engine (2 x sm_75 Turing): tensor-parallel dense text model, DFlash 2 drafter.
#pragma once
#include "gguf.hpp"
#include "kernels.hpp"

#include <atomic>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace basalt::program::grammar { class Guard; }

namespace gl {

struct Sampling {
    float temperature = 0.f, top_p = 1.f, min_p = 0.f;
    int top_k = 0;
    float rep = 1.f, freq = 0.f, pres = 0.f;
    int penalty_last_n = 64;
    bool has_seed = false;
    uint64_t seed = 0;
};

// One forward chunk's attention split plan. The eager and CUDA-graph paths must launch the same partitions in the
// same order, so both take this host-computed plan (and graph replay is keyed on it).
struct AttnPlan {
    int nparts = 1;
    bool split = false;
    bool tc = false;        // 64-key RPC=4/8 tensor-core FlashDecoding path
    unsigned pair_ok = 0;   // full attention: bit i set when rows 2i and 2i+1 share the same split chunk
};

struct GenOut {
    long long generated = 0;
    std::string finish = "length";
    unsigned accepted = 0, offered = 0;
    long long prompt_tokens = 0;
    long long reused = 0;      // prompt tokens whose K/V (and drafter state) came from the previous request
};

struct LayerDev {
    QWeight q, gate, k, v, o, ffn_gate, ffn_up, ffn_down;
    const float *q_norm = nullptr, *k_norm = nullptr;
    const float *attn_norm = nullptr, *post_attn = nullptr, *ffn_norm = nullptr, *post_ffw = nullptr;
    bool sliding = false;
};

// Pinned staging for drafter compute_head_topk: one stream-ordered async D2H copy per rank.
struct TopkPin {
    int ids[kMaxT * 256];
    float vals[kMaxT * 256];
    float logz[kMaxT];
};

struct ArgmaxPin {
    int ids[kMaxT];
    float vals[kMaxT];
};

struct Scratch {
    float *x = nullptr, *act = nullptr, *o = nullptr;
    float *q = nullptr, *gate = nullptr, *k = nullptr, *v = nullptr;
    float *mg = nullptr, *mu = nullptr, *mh = nullptr, *xn = nullptr;
    float *attn_o = nullptr, *scores_chunk = nullptr, *o_chunk = nullptr;
    float *part_o = nullptr, *part_ml = nullptr;
    float *attn_mx = nullptr, *attn_l = nullptr, *attn_scale = nullptr;
    __half *q_half = nullptr, *k_half = nullptr, *v_half = nullptr, *p_half = nullptr;
    void *q8 = nullptr;
    void *tap_q8 = nullptr;
    float *logits = nullptr;
    int *ids = nullptr;
    uint32_t *uids_pin = nullptr;
    float *tmp_embed = nullptr;
};

struct DrafLayer {
    QWeight q, k, v, o, gate, up, down, conv_a, conv_f;
    QWeight gate_h1, up_h1, down_h1; // peer-rank halves when drafter MLP is split across TP2
    Q4S qs_q, qs_k, qs_v, qs_o, qs_gate, qs_up, qs_down, qs_conv_a, qs_conv_f;
    const float *q_norm = nullptr, *k_norm = nullptr, *attn_norm = nullptr, *ffn_norm = nullptr;
    const float *base_a = nullptr, *base_f = nullptr;
};

// Host-side K/V snapshots for the conversation cache. One vector per (rank, layer) for keys and values; only the
// layers a snapshot needs have bytes (full-attention layers in a base image, sliding layers in a checkpoint's ring).
struct HostKv {
    std::vector<std::vector<uint8_t>> k, v;
    size_t bytes() const {
        size_t n = 0;
        for (const auto& x : k) n += x.size();
        for (const auto& x : v) n += x.size();
        return n;
    }
    void clear() {
        for (auto& x : k) x.clear();
        for (auto& x : v) x.clear();
    }
};

struct CacheCheckpoint {
    std::vector<uint32_t> ids;     // tokens of this prefix (prefix length = ids.size())
    std::vector<uint64_t> img;     // each token's picture content fingerprint (0 for text)
    HostKv ring;                   // sliding-window ring rows of positions [pos - min(pos, window), pos)
    int kind = 0;                  // 0 turn/prompt end, 1 root, 2 periodic
    uint64_t stamp = 0;
    size_t bytes() const { return ids.size() * sizeof(uint32_t) + img.size() * sizeof(uint64_t) + ring.bytes(); }
};

// A conversation the engine has seen. `full` and `live_ring` are the positional and sliding state of its parked
// live end ([0, live_len)); while the conversation is the live one on the device those images are dropped
// (`parked=false`) and only its checkpoints remain, re-prefillable from the live state when it is parked again.
struct CacheEntry {
    uint64_t uid = 0;
    bool parked = false;
    std::vector<uint32_t> live_ids;
    std::vector<uint64_t> live_img;
    size_t live_len = 0;
    HostKv full;
    HostKv live_ring;
    std::vector<CacheCheckpoint> ckpts;
    uint64_t stamp = 0;
    size_t base_bytes() const { return full.bytes() + live_ring.bytes(); }
    size_t ckpt_bytes() const {
        size_t n = 0;
        for (const auto& c : ckpts) n += c.bytes();
        return n;
    }
};

struct CacheOptions {
    size_t ram_bytes = 0;                  // --conversation-cache-mib
    size_t disk_bytes = 0;                 // --conversation-cache-disk-mib
    size_t slots = 4;                      // --conversation-cache-slots (parked conversations)
    size_t checkpoint_bytes = 4096ull << 20; // --checkpoint-pool-mib
    int prompt_cache = 6;                  // --prompt-cache (checkpoints a conversation keeps)
    int prompt_every = 0;                  // --prompt-cache-every (0: off)
    int prompt_root = 2048;                // --prompt-cache-root (0: never)
    int min_tokens = 0;                    // --conversation-cache-min-tokens
    int disk_min_tokens = 8192;            // --conversation-cache-disk-min-tokens
    std::string disk_dir;
    bool disk_enabled() const { return disk_bytes > 0; }
};

struct CacheStats {
    size_t parked = 0, evictions = 0, dropped = 0, refused = 0, restored = 0;
    size_t ram_bytes = 0, retained_bytes = 0;
    size_t disk_conversations = 0, disk_bytes = 0;
};

// Metadata index of one conversation file on disk (its K/V payload stays in the file until restored).
struct DiskEntry {
    std::string path;
    size_t file_bytes = 0;
    std::vector<uint32_t> live_ids;
    std::vector<uint64_t> live_img;
    size_t live_len = 0;
    struct Ck {
        std::vector<uint32_t> ids;
        std::vector<uint64_t> img;
        int kind = 0;
        uint64_t stamp = 0;
    };
    std::vector<Ck> ckpts;
    uint64_t stamp = 0;
};

// Pinned staging for collect_cands: one stream-ordered async D2H copy per rank replaces the old ~20 synchronous
// pageable transfers of the head's candidate output.
struct SampPin {
    int cnt[kMaxT];
    float mx[kMaxT], sm[kMaxT];
    int ids[kMaxT * kMaxCand];
    float vals[kMaxT * kMaxCand];
};

class Engine {
public:
    Engine(const std::string& gguf_path, const std::string& dflash_path, int max_ctx, int spec);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    int context() const { return ctx_; }
    int vocab() const { return vocab_; }
    int pad_token() const { return pad_id_; }
    bool has_drafter() const { return has_draft_; }
    uint32_t eos_token() const { return eos_id_; }
    uint32_t eot_token() const { return eot_id_; }
    int embd() const { return E_; }
    const std::vector<std::string>& tokens() const { return main_->tokens(); }
    const std::vector<int64_t>& token_types() const { return main_->token_types(); }

    void set_cache_options(const CacheOptions& o);
    void set_lookup(int ngram, int max_drafts = 0) { lookup_ngram_ = ngram; lookup_drafts_ = max_drafts; }
    void set_draft_min_joint_p(float p) { draft_min_joint_p_ = p; }
    CacheStats cache_stats() const;
    void clear_conversation_cache();
    std::string cache_conv_line() const;

    GenOut generate(const std::vector<uint32_t>& prompt,
                    const std::vector<int>& img_row_of_pos, const std::vector<float>& img_emb,
                    int max_new, const Sampling& samp,
                    const std::function<bool(uint32_t)>& emit, std::atomic<bool>* cancel,
                    basalt::program::grammar::Guard* grammar = nullptr,
                    const std::vector<uint64_t>* img_fp = nullptr,
                    const std::function<void(long long)>& on_reused = {});

private:
    void load_main();
    void load_drafter(const std::string& path);
    void alloc_dev(int dev, size_t bytes, void** out);
    void upload(int dev, const void* host, size_t bytes, void** out);
    void free_dev(int dev, void* ptr);
    void convert_q4ks(int dev, QWeight& w);
    void convert_iq4s(int dev, QWeight& w);
    void convert_q8s(int dev, QWeight& w);
    void convert_q6s(int dev, QWeight& w);
    /// The output head's matvec for `rows` normalized rows: the head GEMV, then the packed vocabulary's padded tail
    /// masked out of the sample.
    void head_logits_mm(int rank, int rows, cudaStream_t s);
    void upload_vec(const Tensor& t, int dev, float** out, bool centered = false);
    QWeight row_split(const Tensor& t, int dev, int rank, int rows_total, int ncols);
    QWeight col_split(const Tensor& t, int dev, int rank, int ncols_local, int rows_total);
    QWeight vocab_split(const Tensor& t, int dev, int rank);
    void allreduce2(float* b0, float* b1, size_t nfloats);
    void allreduce2_f16(__half* b0, __half* b1, size_t nhalves);
    void allreduce2_streams(float* b0, float* b1, size_t nfloats, cudaStream_t s0, cudaStream_t s1);
    struct CandDist {
        std::vector<std::pair<uint32_t, float>> probs;
        bool overflow = false;
    };
    void forward_layers(int rows, int pos0, const int* pos0p0, const int* pos0p1, bool compute_head_flag,
                        bool want_taps, int head_mode, float inv_t, const AttnPlan& full_plan,
                        const AttnPlan& slide_plan, cudaStream_t s0, cudaStream_t s1, bool peer_flags = false);
    void gemm_row(int dev, bool transA, bool transB, int M, int N, int K,
                  const float* A, int lda, const float* B, int ldb, float* C, int ldc);
    void gemm_qk_half(int dev, int M, int N, int K, const __half* A, const __half* B, float* C);
    void gemm_qk_half_f16acc(int dev, int M, int N, int K, const __half* A, const __half* B, __half* C);
    void gemm_i8_f16(int dev, int M, int N, int K, const int8_t* W, const int8_t* X, const float* wscale,
                     const float* ascale, int groups, __half* C);
    void gemm_pv_half(int dev, int M, int K, int N, const __half* P, const __half* V, float* O);
    void embed_text(const uint32_t* ids, const float* const* img_rows, int rows, bool raw);
    void embed_prefill(const uint32_t* ids, const float* const* img_rows, int rows);
    void prefill_chunk(const uint32_t* ids, const float* const* img_rows, int rows, int pos0, bool want_taps,
                       bool last_chunk, std::vector<float>& logits_out, std::vector<uint32_t>* argmax_out = nullptr);
    void commit_dacc_prefill(int pos0, int rows);
    void forward_chunk(const uint32_t* ids, const float* const* img_rows, int rows, int pos0,
                       bool compute_head, bool want_taps, std::vector<float>& logits_out,
                       std::vector<uint32_t>* argmax_out = nullptr, std::vector<CandDist>* cands_out = nullptr,
                       const Sampling* samp_for_cand = nullptr);
    void compute_head(const float xn0[], const float xn1[], int rows, std::vector<float>& logits_out);
    void compute_head_argmax(const float* xn0, const float* xn1, int rows, std::vector<uint32_t>& picks_out);
    bool collect_cands(int rows, const Sampling& sp, std::vector<CandDist>& out);
    void compute_head_topk(const float* xn0, const float* xn1, int rows, int topk,
                           std::vector<int>& out_ids, std::vector<float>& out_lps);
    uint32_t sample_row(const float* raw_logits, const std::vector<uint32_t>& seq, const Sampling& s,
                        std::mt19937_64& rng, std::vector<float>& work,
                        const uint32_t* allow_mask = nullptr, size_t allow_words = 0, bool* found = nullptr);
    uint32_t argmax_row(const float* raw_logits);
    unsigned drafter_commit(int pos, int rows);
    int drafter_draft(uint32_t anchor, int pos, uint32_t* drafts, int max_drafts, float min_joint_p = 0.f);
    void drafter_embed_raw(const uint32_t* ids, int rows);
    void drafter_gather(const float* ring, int cap, int start, int n, int row_floats, float* dst);
    void drafter_pack_q(const float* q, int rows, int nhead, int group, int kh, float* dst);
    void drafter_unpack_q(const float* src, int rows, int nhead, int group, int kh, float* q);

    std::unique_ptr<Gguf> main_;
    std::unique_ptr<Gguf> draft_gguf_;

    int ctx_ = 0, spec_ = 0;
    int E_ = 0, F_ = 0, NL_ = 0, NH_ = 0, NKV_ = 0, HD_ = 0, QD_ = 0, KD_ = 0, FF_ = 0, nsliding_ = 0;
    int vocab_ = 0, local_vocab_ = 0;   // vocab_: the embedding's rows (a pack pads to whole 128-row tiles)
    int vocab_real_ = 0;                // the vocabulary's real token count; head logits past it are masked
    float rms_eps_ = 1e-5f, post_eps_ = 1e-8f, rope_base_ = 500000.f, out_mult_ = 0.19611613f, softcap_ = 20.f;
    float q_scale_ = 1.f;   // the learned query constant; a pack holds no query norm, so it fills one in
    std::vector<int> sliding_;
    int pad_id_ = 200092;
    uint32_t eos_id_ = 200001, eot_id_ = 200008;

    // Retained conversation: the K/V rows of positions [0, cache_len_) are resident and valid for cache_ids_
    // (cache_img_ holds each token's image content fingerprint, 0 for text). cache_draft_ says the drafter's K/V
    // covers the same positions. The engine serves one request at a time, so the previous request's K/V is still
    // in place; a prompt that continues it reads only its suffix, as the server sends the whole prompt every turn.
    std::vector<uint32_t> cache_ids_;
    std::vector<uint64_t> cache_img_;
    size_t cache_len_ = 0;
    bool cache_draft_ = false;
    void drop_prefix_cache();

    // Conversation cache (RAM tier; a disk tier is added by cache.cpp/model.cpp's cache helpers).
    CacheOptions cache_opt_;
    std::vector<std::unique_ptr<CacheEntry>> cache_entries_;
    uint64_t cache_next_uid_ = 1;
    uint64_t live_uid_ = 0;        // the cache entry whose checkpoints belong to the live conversation, 0 none
    uint64_t cache_clock_ = 0;
    CacheStats cache_stats_;
    std::vector<DiskEntry> cache_disk_;
    size_t cache_disk_bytes_ = 0;
    bool cache_disk_ready_ = false;
    uint64_t cache_disk_seq_ = 0;
    uint32_t start_id_ = 200022, msg_id_ = 200023, eom_id_ = 200007;
    bool cache_active() const;
    CacheEntry* cache_entry(uint64_t uid);
    CacheEntry* cache_new_entry();
    void cache_reset_live();
    void cache_park_live();
    size_t live_prefix_reuse(const std::vector<uint32_t>& prompt, const std::vector<uint64_t>* img_fp,
                             size_t* match_out) const;
    void cache_prepare(const std::vector<uint32_t>& prompt, const std::vector<uint64_t>* img_fp,
                       size_t live_reuse, size_t live_match);
    void cache_finish(std::vector<CacheCheckpoint>& news);
    void cache_prune_entry(CacheEntry& e);
    void cache_enforce_limits();
    void cache_save_ring(int64_t pos, HostKv& out);
    void cache_restore_ring(int64_t pos, const HostKv& in);
    void cache_save_full(int64_t len, HostKv& out);
    void cache_restore_full(int64_t len, const HostKv& in);
    uint64_t cache_geom_hash() const;
    void cache_disk_scan();
    bool cache_disk_write(const CacheEntry& e);
    bool cache_disk_load(size_t index, CacheEntry*& out);
    void cache_disk_evict_to(size_t incoming);
    void cache_disk_clear();

    std::vector<LayerDev> layers_[2];
    QWeight emb_[2], head_[2];
    float* onorm_[2] = {nullptr, nullptr};
    float* inv_freq_[2] = {nullptr, nullptr};
    Scratch sc_[2];
    std::vector<KvQ8*> kv_k_[2], kv_v_[2];
    std::vector<int> kv_cap_;
    float *pf_x_[2] = {}, *pf_o_[2] = {}, *pf_q_[2] = {}, *pf_gate_[2] = {};
    float *pf_mg_[2] = {}, *pf_mu_[2] = {}, *pf_k_[2] = {}, *pf_v_[2] = {};
    float *pf_dacc_ = nullptr, *pf_fctmp_ = nullptr;
    __half *pf_xh_[2] = {}, *pf_hh_[2] = {}, *pf_wh_[2] = {}, *pf_wh2_[2] = {}, *pf_out_h_[2] = {};
    cudaStream_t pf_deq_st_[2] = {nullptr, nullptr};
    cudaEvent_t pf_deq_ev_[2] = {nullptr, nullptr}, pf_gemm_ev_[2] = {nullptr, nullptr};
    // INT8 prefill async dequant: ping-pong slabs (per rank, per buffer) each holding one layer's int8 weights --
    // stacked qgkv | o | gate+up | down -- plus one float scale slot per stage. pf_wn_ev_[r][0/1] signal a slab
    // ready; pf_wn_ev_[r][2] signals that the layer two-deep consumed its slab (its down GEMM is done).
    int8_t *pf_wn_[2][2] = {};
    cudaEvent_t pf_wn_ev_[2][3] = {};
    __half *pf_qh_[2] = {}, *pf_kh_[2] = {}, *pf_vh_[2] = {}, *pf_p_[2] = {};
    // FA2 prompt attention: F16 K/V staging for the full-attention prefix + the Q conversion scratch.
    __half *pf_stage_k_[2] = {}, *pf_stage_v_[2] = {}, *pf_qhalf_[2] = {};
    int *am_ids_[2] = {};
    float *am_vals_[2] = {};
    int *cand_ids_[2] = {}, *cand_cnt_[2] = {};
    float *cand_vals_[2] = {}, *cand_max_[2] = {}, *cand_sum_[2] = {};
    float *pf_scores_[2] = {}, *pf_oacc_[2] = {}, *pf_ochunk_[2] = {};
    float *pf_mx_[2] = {}, *pf_l_[2] = {}, *pf_scale_[2] = {};
    uint32_t *pf_ids_[2] = {};
    QWeight dfc_contig_[5];
    QWeight dfc_tp2_[5][2];  // Optional TP2 output-row slices of dfc_ (rank 0 rows [0, E/2), rank 1 rows [E/2, E))
    Q4S dfc_q4s_[5];
    Q4S sel_q4s_;
    cublasHandle_t blas_[2] = {nullptr, nullptr};
    float *pin_[2] = {nullptr, nullptr};
    std::vector<float> host_logits_;
    std::vector<std::pair<int, void*>> allocs_;
    bool p2p_ = false;
    cudaEvent_t peer_ev_[2] = {nullptr, nullptr};
    cudaStream_t st_[2] = {nullptr, nullptr};
    int* d_pos0_[2] = {nullptr, nullptr};
    uint32_t* d_ep_[2] = {nullptr, nullptr};
    uint32_t* d_flags_[2] = {nullptr, nullptr};
    uint32_t peer_ep_ = 0;
    struct GraphEntry {
        int rows = 0;
        bool head = false, taps = false;
        int head_mode = 0, inv_t_bits = 0;
        AttnPlan full, slide;
        cudaGraphExec_t exec = nullptr;
        cudaGraphExec_t exec1 = nullptr; // optional second-rank graph when captured with device-side peer flags
    };
    std::vector<GraphEntry> graphs_;
    std::vector<float*> extra_dev_;

    bool has_draft_ = false;
    int d_nlayer_ = 0, d_nhead_ = 0, d_nkv_ = 0, d_hd_ = 0, d_ff_ = 0, d_block_ = 16;
    int d_group_ = 16, d_rank_ = 256, d_topk_ = 16, d_window_ = 2048, d_cap_ = 0;
    int d_mask_id_ = 201818;
    std::vector<int> d_targets_;
    std::vector<DrafLayer> dl_;
    QWeight dfc_[5];
    QWeight d_sel_hidden_;
    float *d_hidden_norm_ = nullptr, *d_output_norm_ = nullptr;
    float *d_inv_freq_ = nullptr;
    float *d_kv_k_ = nullptr, *d_kv_v_ = nullptr;
    float *d_x_ = nullptr, *d_xn_ = nullptr, *d_dyn_ = nullptr, *d_xt_ = nullptr, *d_mask_emb_ = nullptr;
    float *d_q_ = nullptr, *d_k_ = nullptr, *d_v_ = nullptr, *d_o_ = nullptr, *d_tmp_ = nullptr;
    float *d_gate_ = nullptr, *d_up_ = nullptr, *d_h_ = nullptr, *d_q_scratch_ = nullptr;
    float *d_gate1_ = nullptr, *d_up1_ = nullptr, *d_tmp1_ = nullptr;
    float *d_r_ = nullptr, *d_hsel_ = nullptr;
    float *d_hsel_pin_ = nullptr;
    bool d_mlp_tp2_ = false;
    void *d_q8_peer_ = nullptr;
    float *d_dacc_ = nullptr, *d_fc_tmp_ = nullptr;
    float *d_kv_scratch_k_ = nullptr, *d_kv_scratch_v_ = nullptr;
    float *d_qpack_ = nullptr, *d_scores_ = nullptr, *d_attn_o_ = nullptr;
    float *d_part_o_ = nullptr, *d_part_ml_ = nullptr;
    cudaGraphExec_t draft_graphs_[16] = {};
    int *d_tk_ids_[2] = {nullptr, nullptr};
    float *d_tk_vals_[2] = {nullptr, nullptr}, *d_tk_logz_[2] = {nullptr, nullptr};
    TopkScratch* d_tk_scr_[2] = {nullptr, nullptr};
    TopkPin* tk_pin_[2] = {nullptr, nullptr};
    ArgmaxPin* am_pin_[2] = {nullptr, nullptr};
    SampleScratch* d_smp_scr_[2] = {nullptr, nullptr};
    SampPin* smp_pin_[2] = {nullptr, nullptr};
    std::vector<int> tk_ids_buf_;
    std::vector<float> tk_lps_buf_, d_pred_buf_, d_succ_buf_;
    void *d_q8_ = nullptr;
    float d_eps_ = 1e-5f;
    const Tensor* d_pred_t_ = nullptr;
    const Tensor* d_succ_t_ = nullptr;
    int d_groups_ = 0;
    int lookup_ngram_ = 0;
    int lookup_drafts_ = 0;
    float draft_min_joint_p_ = 0.25f;
    std::string debug_dir_;
    void dump_dev(const std::string& name, const float* dev, size_t n);
    void dump_hidden_step(int rows, int pos0, int head_mode);

    void* dbuf(size_t bytes, bool zero = true);
};

}  // namespace gl
