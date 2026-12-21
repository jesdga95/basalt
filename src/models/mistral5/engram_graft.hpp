// src/models/mistral5/engram_graft.hpp - cross-tokenizer, cross-architecture sidecar Engram conditional-memory graft for
// Mistral 5. Reads a donor Engram table (Q8_0/IQ4_NL/MXFP4/MXFP8/Q5_K/Q6_K) through ngram::PleReader, bridges trailing
// UTF-8 bytes from the recipient Tekken history into donor BPE ids, hashes 24 4-gram heads, projects through Q8_0
// adapter weights on the GPU, and injects into mHC residual streams with post-sigmoid masking and hard threshold gating.
#pragma once

#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/program/tokenizer.hpp"
#include "models/mistral5/pack.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

constexpr int kEngramMaxSlots = 2;        ///< donor Engram insertion slots (e.g. blk.1, blk.14)
constexpr int kEngramPromptTile = 256;    ///< rows per tile during prompt prefill (keeps scratch ~20 MiB)

enum class EngramGraftMode : int { TrueHash = 0, ShuffledHash = 1 };

/// Parsed configuration for --engram-graft (manifest JSON or adapter directory).
struct EngramGraftSpec {
    std::string engram_file;
    std::string donor_vocab;       ///< donor GGUF file OR directory holding vocab.json / merges.txt / token_type.json
    std::string meta_json;
    std::string token_map;
    std::string kv_bin[kEngramMaxSlots];
    std::string gate_bin[kEngramMaxSlots];
    float alpha[kEngramMaxSlots] = {0.80f, 0.0f};
    float tau[kEngramMaxSlots] = {0.05f, 0.0f};
    float stream_mask[kStreams] = {0.0f, 0.0f, 1.0f};
    int window_tokens = 8;
    bool prefill_only = false;
    EngramGraftMode mode = EngramGraftMode::TrueHash;
    uint64_t shuffle_seed = 20260405ull;
    bool ram_table = false;        ///< false: O_DIRECT PleReader + row cache; true: load whole table into RAM
    uint64_t cache_rows = 1ull << 20;
};

/// Donor Engram hash geometry loaded from meta_json + token_map.
struct EngramGraftMeta {
    int n_slots = 0;
    int ple_layers[kEngramMaxSlots] = {-1, -1};
    int n_gram = 4;
    int heads_per_ngram = 8;
    int head_dim = 256;
    int ggml_type = 8;             ///< default Q8_0 (8)
    uint32_t row_bytes = 272;
    uint64_t data_offset = 0;
    uint64_t n_rows = 0;
    int32_t pad_mapped_id = 2;
    std::vector<uint64_t> mult;    ///< [n_slots * n_gram]
    std::vector<uint32_t> offsets; ///< [n_slots * n_cols]
    std::vector<uint32_t> primes;  ///< [n_slots * n_cols]
    std::vector<int32_t> token_map;

    int n_cols() const { return (n_gram - 1) * heads_per_ngram; }
    int row_dim() const { return n_cols() * head_dim; }
};

/// Deterministic SplitMix64 within-bucket row scrambler for the SHUFFLED_HASH causal negative control.
inline int32_t engram_shuffle_in_bucket(int32_t row_id, uint32_t offset, uint32_t prime, uint64_t seed, int slot, int col) {
    if (prime <= 1u) return row_id;
    const uint64_t r = (uint64_t) ((uint32_t) row_id - offset);
    uint64_t x = r + 0x9E3779B97F4A7C15ull * (seed * 64ull + (uint64_t) (uint32_t) slot * 24ull + (uint64_t) (uint32_t) col + 1ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (int32_t) (offset + (uint32_t) (x % (uint64_t) prime));
}

/// Computes the `n_cols` Engram table row ids for slot `slot` from the trailing donor token ids `ds_ids[0..n_ds)`.
void engram_hash_donor_ids(const EngramGraftMeta& meta, int slot, const int32_t* ds_ids, int n_ds, EngramGraftMode mode,
                           uint64_t shuffle_seed, int32_t* out_rows);

/// Parses a manifest JSON file or adapter directory into `spec`. False with `err` on invalid input.
bool parse_engram_graft_spec(const std::string& path, EngramGraftSpec& spec, std::string& err);

/// Parses donor Engram geometry JSON + binary int32 token map into `meta`.
bool load_engram_graft_meta(const std::string& meta_json_path, const std::string& token_map_path, EngramGraftMeta& meta,
                            std::string& err);

/// Loads a donor byte-level BPE Tokenizer from a GGUF file (reading full tokenizer.ggml.* arrays) or from a directory
/// holding vocab.json / merges.txt / token_type.json. Sets the joyai-llm (Left3Resplit) pre-tokenizer automatically.
bool load_donor_tokenizer(const std::string& path, program::Tokenizer& tok, std::string& err);

/// Loads the recipient Tekken Tokenizer from a Mistral 5 pack's embedded tokenizer sections.
bool load_recipient_tokenizer(const core::ModelFile& mf, program::Tokenizer& tok, std::string& err);

/// Estimates device VRAM bytes needed by `--engram-graft path` (for memory_plan dry runs before loading).
bool estimate_engram_graft_vram(const std::string& path, int n_embd, uint64_t& dev_bytes, uint64_t& host_bytes,
                                std::string& err);

/// Quantizes `n_elems` FP16 weights (multiple of 32) into ggml Q8_0 blocks (34 bytes per 32 elements).
void quantize_f16_to_q8_0(const uint16_t* src_f16, uint8_t* dst_q8, size_t n_elems);

/// Dequantizes one Engram table row of `n_vals` values of `ggml_type` into `dst`.
bool dequant_engram_row(int ggml_type, int n_vals, const uint8_t* raw, float* dst);

/// Per-segment description for staging a decode, batch, or prompt slice.
/// `tokens` starts at sequence position `pos0`; `tok_offset` selects the first token inside `tokens` belonging to this
/// slice (allowing prompt chunks and tiles to look back across earlier tokens in the same pass before `hist` updates).
struct EngramSeg {
    const int32_t* hist = nullptr;
    int64_t hist_len = 0;
    const int32_t* tokens = nullptr;   ///< null for image embeddings (marks rows dead)
    int64_t pos0 = 0;                  ///< sequence position of `tokens[0]`
    int tok_offset = 0;                ///< index in `tokens` of the first row of this slice
    int row0 = 0;                      ///< output row offset in staging buffer
    int rows = 0;                      ///< number of rows in this slice
};

/// Fixed device scratch buffers for one window (solo or batch) and prompt tiling.
struct EngramWork {
    int cap_rows = 0;
    float* rows[kEngramMaxSlots] = {};  ///< device [cap_rows][row_dim]
    float* keep = nullptr;              ///< device [cap_rows]
    void* q8_1 = nullptr;               ///< device q8_1 activation scratch [cap_rows][row_dim]
    float* kv = nullptr;                ///< device [cap_rows][(kStreams + 1) * n_embd]
};

/// Loaded sidecar Engram graft owned by Mistral5Model (shared read-only across sessions; staging serializes through mu_).
class EngramGraft {
public:
    EngramGraft() = default;
    ~EngramGraft();
    EngramGraft(const EngramGraft&) = delete;
    EngramGraft& operator=(const EngramGraft&) = delete;

    /// Loads manifest, tokenizers, PleReader, and adapter GPU weights onto the current CUDA device.
    bool init(const std::string& path, const Pack& pack, int max_batch_rows, std::string& err);

    /// Slot index (0 or 1) for sublayer `b.layer`, or -1 when this sublayer has no active graft slot.
    int slot_for_layer(int layer) const;
    bool slot_active(int slot) const { return slot >= 0 && slot < kEngramMaxSlots && slot_[slot].loaded; }
    int row_dim() const { return meta_.row_dim(); }
    int n_embd() const { return n_embd_; }
    uint64_t device_bytes() const { return dev_bytes_; }
    uint64_t host_bytes() const { return host_bytes_; }
    const EngramGraftSpec& spec() const { return spec_; }
    const EngramGraftMeta& meta() const { return meta_; }

    /// Allocates fixed device work buffers for `cap_rows` rows (solo window or batch window).
    bool alloc_work(EngramWork& w, int cap_rows, std::vector<void*>& bufs, std::string& err) const;

    /// Stages Engram rows and keep masks for a decode or batch window into fixed device buffers `w` BEFORE CUDA graph launch.
    bool stage_window(EngramWork& w, const EngramSeg* segs, int n_segs, int total_rows, bool is_single_decode,
                      void* stream, std::string& err);

    /// Applies one graft slot inside a decode or batch window (CUDA-graph safe; reads only fixed device buffers in `w`).
    void apply_window(const EngramWork& w, int slot, int rows, float rms_eps, float* streams, void* stream) const;

    /// Runs one graft slot over a prompt chunk of `rows` rows in tiles of kEngramPromptTile, using INT8 tensor cores
    /// (`prefill::q8::gemm`) and fixed prompt scratch.
    bool apply_prompt_chunk(int slot, const EngramSeg& seg, float rms_eps, float* streams, void* stream, std::string& err);

    /// Pure-CPU causal UTF-8 bridge + hash helper (exposed for unit tests without GPU).
    bool bridge_token_rows(const int32_t* hist, int64_t hist_len, const int32_t* cur_tokens, int cur_idx, int64_t pos0,
                           int slot, int32_t* out_rows, bool& is_dead, std::string& err);

private:
    struct SlotWeights {
        bool loaded = false;
        void* w_kv_q8 = nullptr;           ///< device Q8_0 blocks [(kStreams+1)*E, row_dim] for decode MMVQ
        int8_t* w_kv_codes = nullptr;      ///< device int8 codes [(kStreams+1)*E, row_dim] for prefill::q8::gemm
        uint16_t* w_kv_scales_t = nullptr; ///< device transposed fp16 scales for prefill::q8::gemm
        float* w_gate = nullptr;           ///< device FP32 [kStreams, E]
        float alpha = 0.f;
        float tau = 0.f;
    };

    bool fetch_rows_to_host(const EngramSeg* segs, int n_segs, int total_rows, bool skip_all, int only_slot,
                            float* h_rows[kEngramMaxSlots], float* h_keep, std::string& err);

    EngramGraftSpec spec_;
    EngramGraftMeta meta_;
    int n_embd_ = 0;
    int img_token_ = -1;
    program::Tokenizer nano_tok_;
    program::Tokenizer donor_tok_;
    ngram::PleReader reader_;
    std::vector<uint8_t> ram_table_;
    SlotWeights slot_[kEngramMaxSlots];

    // Ring-buffered pinned host staging for window/batch calls (no host stall between frames)
    static constexpr int kRing = 3;
    int ring_cap_ = 0;
    float* h_rows_[kRing][kEngramMaxSlots] = {};
    float* h_keep_[kRing] = {};
    void* ring_ev_[kRing] = {};
    uint64_t ring_n_ = 0;

    // Prompt tile scratch (host pinned + device fixed buffers for kEngramPromptTile rows)
    float* hp_rows_ = nullptr;
    float* hp_keep_ = nullptr;
    float* dp_rows_ = nullptr;
    float* dp_keep_ = nullptr;
    void* dp_act_ = nullptr;
    float* dp_kv_ = nullptr;

    // Reusable CPU scratch guarded by mu_
    std::mutex mu_;
    std::string utf8_scr_;
    std::vector<int32_t> ds_ids_scr_;
    std::vector<int32_t> rids_scr_;
    std::vector<uint32_t> req_rows_scr_;
    std::vector<uint8_t> raw_scr_;

    std::vector<void*> dev_bufs_;
    std::vector<void*> host_pinned_;
    uint64_t dev_bytes_ = 0;
    uint64_t host_bytes_ = 0;
};

}  // namespace basalt::models::mistral5
