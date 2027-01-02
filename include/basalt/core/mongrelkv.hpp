// include/basalt/core/mongrelkv.hpp - Engine-level MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2)
// security enforcement, two-phase staged loading, RoPE rebasing, prefix-cache isolation salting,
// and model-specific layout converters. Consumes canonical <mongrelkv.h> directly (zero duplicated codec).
#pragma once

#include <mongrelkv.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr size_t kMongrelKvMaxPageBytes = MK_MAX_PAGE_BYTES;           // 1 GiB default (canonical mongrelkv.h)
inline constexpr size_t kMongrelKvMaxManifestBytes = 4u * 1024u * 1024u;      // 4 MiB
inline constexpr size_t kMongrelKvDefaultMaxInlineBytes = 32u * 1024u * 1024u;

/// Server/engine security policy for MongrelKV loading. Disk loading is disabled unless allowed_dirs is non-empty.
struct MongrelKvConfig {
    std::vector<std::string> allowed_dirs;   ///< --enable-mongrel-kv-dir allowlist (empty = disk loading disabled)
    std::string hmac_key_file;               ///< optional secret HMAC key file (empty key fails closed)
    std::string hmac_key_raw;                ///< optional in-memory HMAC key (tests / loaded from hmac_key_file)
    std::string base_fingerprint_file;       ///< optional companion mindfall_base_fingerprint.json
    bool allow_inline = false;               ///< --mongrel-kv-allow-inline (default false)
    size_t max_inline_bytes = kMongrelKvDefaultMaxInlineBytes;
    bool require_system_prompt_sha256 = false;
    std::string expected_system_prompt_sha256;
    bool require_base_fingerprint = false;
    std::string expected_vo_basis_sha256;
    std::optional<bool> expected_is_oscar_rv_folded;
};

/// Parsed companion mindfall_base_fingerprint.json (schema v1 or v2).
struct MongrelKvBaseFingerprint {
    std::string schema;
    std::string vo_basis_sha256;
    bool is_oscar_rv_folded = false;
};

/// Parsed sidecar manifest metadata verified under spec/SECURITY.md.
struct MongrelKvManifest {
    std::string content_hash;
    std::string checksum;
    std::string payload_reference;
    std::string system_prompt_sha256;
    std::string vo_basis_sha256;
    std::optional<bool> is_oscar_rv_folded;
    int64_t captured_token_origin = 0;
    bool enable_thinking = false;
    std::string manifest_hmac_hex;
    bool has_base_fingerprint = false;
};

/// Per-request MongrelKV parameters arriving from the server or CLI.
struct MongrelKvRequest {
    std::string page_path;                   ///< disk path (must confine inside allowed_dirs)
    std::string inline_b64;                  ///< opt-in base64 page bytes
    std::string manifest_path;               ///< optional explicit sidecar manifest path
    int64_t pos_offset = 0;                  ///< logical injection position (>= 0)
    std::string tenant_id;                   ///< tenant scope for prefix-cache isolation
    std::optional<uint32_t> expected_crc32;  ///< scheduler-pinned CRC32 for TOCTOU re-verification
    std::string expected_sha256_hex;         ///< scheduler-pinned SHA-256 for TOCTOU re-verification
    std::string expected_system_prompt_sha256;
    std::string expected_base_fingerprint_hex;
    std::optional<bool> expected_is_oscar_rv_folded;
    std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_model_fp;
    std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_tokenizer_fp;
    std::optional<std::array<uint8_t, MK_FINGERPRINT_BYTES>> expected_adapter_fp;
    std::vector<int32_t> prefix_tokens;      ///< optional prefix tokens to check hybrid prefix_token_sha256

    bool active() const { return !page_path.empty() || !inline_b64.empty(); }
};

/// Staged MKKV v1/v2 layer. When loaded from wire via mongrelkv_load_and_stage(), holds zero-copy byte spans
/// into StagedMkkvPage::raw_wire (avoiding eager 256 MiB FP32 expansion); callers/tests may alternatively populate
/// k_f32/v_f32 ([n_tokens, n_kv_heads, head_dim]) directly.
struct StagedMkkvLayer {
    uint16_t layer_id = 0;
    uint16_t head_dim = 0;
    bool is_global = false;
    bool is_mla = false;
    mk_mkkv_quant_t quant = MK_MKKV_QUANT_BF16;
    size_t k_data_off = 0;
    size_t k_data_len = 0;
    size_t v_data_off = 0;
    size_t v_data_len = 0;
    size_t k_scales_off = 0;
    size_t k_scales_len = 0;
    size_t v_scales_off = 0;
    size_t v_scales_len = 0;
    std::vector<float> k_f32;
    std::vector<float> v_f32;

    bool has_wire() const { return k_data_len > 0u && (is_mla ? v_data_len == 0u : v_data_len > 0u); }
};

struct StagedMkkvPage {
    uint16_t version = 0;
    mk_mkkv_scope_t scope = MK_SCOPE_FA_5_11_17_23;
    uint16_t n_kv_heads = 0;
    uint32_t n_tokens = 0;
    int64_t captured_token_origin = 0;
    bool has_local_swa_layers = false;
    bool is_sparse_global_only = false;
    bool is_mla = false;
    std::vector<uint8_t> raw_wire;
    std::vector<StagedMkkvLayer> layers;
};

struct StagedMhspLayer {
    mk_mhsp_layer_row_t row{};
    std::vector<uint8_t> k_bytes;
    std::vector<uint8_t> v_bytes;
    std::vector<float> indexer_ring;         ///< [64 * idx_hd]
    std::vector<float> indexer_pooled_keys;  ///< [n_pool * idx_hd]
    std::vector<float> gdn_conv_state;       ///< [(gdn_dconv-1) * gdn_c]
    std::vector<float> gdn_state;            ///< [gdn_nv * gdn_dv * gdn_dk] canonical FP32 restored
};

struct StagedMhspPage {
    mk_hybrid_envelope_t envelope{};
    mk_mhsp_header_t header{};
    std::vector<StagedMhspLayer> layers;
    std::vector<float> ple_conv;
    std::vector<int32_t> tok_hist;
    std::vector<float> last_h_nextn;
};

/// Result of Phase-1 validation & staging (zero GPU mutations performed yet).
struct StagedMongrelKv {
    mk_format_t format = MK_FORMAT_UNKNOWN;
    int64_t pos_offset = 0;
    uint32_t crc32 = 0;
    std::string page_sha256_hex;
    std::string cache_salt;                  ///< normative spec/SECURITY.md §5 salt ("mongrelkv:<hex>")
    std::optional<MongrelKvManifest> manifest;
    StagedMkkvPage mkkv;
    StagedMhspPage mhsp;
};

/// Fast runtime-dispatched hardware SHA-256 (delegated to canonical <mongrelkv.h> SHA-NI / ARM64 SHA2).
struct MongrelKvSha256Ctx {
    mk_sha256_ctx_t inner{};
};

void mongrelkv_sha256_init(MongrelKvSha256Ctx& ctx);
void mongrelkv_sha256_update(MongrelKvSha256Ctx& ctx, const uint8_t* data, size_t len);
void mongrelkv_sha256_final(MongrelKvSha256Ctx& ctx, uint8_t out_digest[MK_SHA256_BYTES]);
void mongrelkv_sha256(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]);
/// Portable scalar SHA-256 exposed for hardware-vs-scalar parity tests.
void mongrelkv_sha256_scalar(const uint8_t* data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]);
/// Returns true if runtime CPU feature detection enables hardware SHA-256 (x86_64 SHA-NI or ARM64 SHA2).
bool mongrelkv_has_hw_sha256();

/// Table-driven slicing-by-8 IEEE 802.3 CRC32 matching mk_crc32 / zlib.crc32 bit-for-bit.
uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t* data, size_t len);
uint32_t mongrelkv_crc32(const uint8_t* data, size_t len);

/// Confined file read across an allowlist of root directories via mk_read_file_confined().
/// Rejects empty allowlists, NUL bytes, traversal, symlinks on any hop, FIFOs, devices, and files > max_bytes.
bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs, const std::string& req_path,
                                   size_t max_bytes, std::vector<uint8_t>& out, std::string& err,
                                   std::string* matched_dir = nullptr);

/// Strict RFC 4648 base64 decoder bounded by max_out_bytes.
bool mongrelkv_decode_base64(const std::string& b64, size_t max_out_bytes, std::vector<uint8_t>& out,
                             std::string& err);

/// Parse companion mindfall_base_fingerprint.json with strict boolean checking.
bool mongrelkv_parse_base_fingerprint_json(const std::string& json_text, MongrelKvBaseFingerprint& out,
                                           std::string& err);

/// Parse and validate a sidecar manifest JSON with strict typing (enable_thinking, is_oscar_rv_folded, etc.).
bool mongrelkv_parse_manifest_json(const std::string& json_text, MongrelKvManifest& out, std::string& err);

/// Normative spec/SECURITY.md §5 multi-tenant prefix-cache isolation salt:
///   mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" ||
///                     system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>
std::string mongrelkv_compute_cache_salt(const std::string& tenant_id, uint32_t pos_offset,
                                         const std::string& system_prompt_sha256,
                                         const std::string& base_fingerprint,
                                         const std::vector<std::string>& page_sha256s);

/// Escape caller-supplied cache_salt on standard (non-MongrelKV) requests per spec/SECURITY.md §5:
/// any salt starting with "mongrelkv:" is rewritten to "standard:" + caller_salt.
std::string mongrelkv_escape_standard_cache_salt(const std::string& caller_salt);

/// Phase-1 fail-closed load, security/provenance/HMAC/TOCTOU verification, and host staging.
/// CHSP pages are decoded/validated then rejected as unsupported architecture on Basalt.
bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg, const MongrelKvRequest& req,
                              StagedMongrelKv& out, std::string& err);

/// Materializes FP32 k_f32/v_f32 on wire-backed layers in parallel when needed by FP32-only callers.
bool mongrelkv_materialize_mkkv_f32(StagedMkkvPage& page, std::string& err);

/// Validates spec/MKKV-v2.md §6 RoPE rebasing preconditions without mutating `page`.
bool mongrelkv_validate_mkkv_rope_contract(const StagedMkkvPage& page, int64_t pos_offset,
                                           bool has_k_norm_after_rope, double yarn_ext_factor,
                                           std::string& err);

/// Apply FP64 RoPE position rebasing to staged MKKV keys using mk_rope_rebase_keys_f32().
/// Enforces spec/MKKV-v2.md §6 fail-closed rules (forbids non-zero delta on local SWA, post-RoPE K-norm, YaRN).
bool mongrelkv_rebase_mkkv_rope(StagedMkkvPage& page, int64_t pos_offset, mk_rope_style_t style,
                                size_t rope_dim, double rope_base, double freq_scale,
                                bool has_k_norm_after_rope, double yarn_ext_factor, std::string& err);

/// Encode a staged MKKV page to canonical MKKV v1 or v2 wire bytes via mk_mkkv_encode_v1/v2().
bool mongrelkv_encode_mkkv_page(const StagedMkkvPage& page, bool version2_mixed, mk_mkkv_quant_t v1_quant,
                                bool strict_bolt_geometry, std::vector<uint8_t>& out_bytes, std::string& err);

/// Encode a staged MHSP page to canonical MHSP v1/v2 wire bytes via mk_mhsp_encode() (FP32 / Int8Group32 / Bf16).
bool mongrelkv_encode_mhsp_page(const StagedMhspPage& page, mk_hybrid_recurrent_quant_t rec_quant,
                                std::vector<uint8_t>& out_bytes, std::string& err);

// ---- Model layout converters (pure host arithmetic, unit-tested directly) ----

/// Gemma 4 KV format IDs matching basalt::models::gemma4::KvType (F16=0, F8=1, F4=2).
enum class Gemma4KvPacking : int { F16 = 0, F8 = 1, F4 = 2 };

/// Packs one finite FP32 head vector [hd] into Gemma 4's exact KV cache cell layout (matching attn.cu store_cell):
/// F16 (IEEE binary16), F8 (unit-scale E4M3), or F4 (per-16 E2M1 codes + E4M3 scales; applies normalized
/// 256-point Walsh-Hadamard when `apply_hadamard256` is true for hd==256 K rows).
bool mongrelkv_pack_gemma4_head(const float* src, int hd, Gemma4KvPacking fmt, bool apply_hadamard256,
                                uint8_t* dst, std::string& err);

/// On-the-fly FP64 RoPE rebasing parameters for direct wire/FP32 -> Gemma 4 KV packing (zero 256 MiB deep copy).
struct Gemma4RopeRebaseConfig {
    int64_t delta_pos = 0;
    mk_rope_style_t style = MK_ROPE_PROPORTIONAL;
    size_t rope_dim = 0;
    double rope_base = 1000000.0;
    double freq_scale = 1.0;
};

struct Gemma4PackedLayerDst {
    size_t layer_idx = 0;
    bool apply_hadamard256_k = false;
    uint8_t* k_out = nullptr;
    uint8_t* v_out = nullptr;
};

/// Directly packs a staged MKKV layer (wire-backed BF16/INT8_G32/INT4_G32 or FP32-backed) into Gemma 4's
/// packed KV cache layout (F16/F8/NVFP4) with optional on-the-fly FP64 RoPE rebasing, parallelized across
/// token chunks (eliminating full-page FP32 intermediate buffers and deep copies).
bool mongrelkv_pack_gemma4_mkkv_layer(const StagedMkkvPage& page, size_t layer_idx, Gemma4KvPacking fmt,
                                      bool apply_hadamard256_k, const Gemma4RopeRebaseConfig* rope_cfg,
                                      uint8_t* k_out, uint8_t* v_out, std::string& err);

/// Parallel direct packing of multiple Gemma 4 MKKV layers into caller-provided packed buffers.
bool mongrelkv_pack_gemma4_mkkv_layers(const StagedMkkvPage& page, Gemma4KvPacking fmt,
                                       const Gemma4RopeRebaseConfig* rope_cfg,
                                       const Gemma4PackedLayerDst* dsts, size_t n_dsts, std::string& err);

/// Direct F16 -> F16 QSA paged scatter [n_pos, nh, hd] -> [page][nh][page_size][hd] with inline finiteness
/// checking and zero FP32 roundtrip. Zeroes trailing slots [n_pos, cells) of the final partial page.
bool mongrelkv_scatter_qsa_f16_paged(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size,
                                     uint16_t* k_paged, uint16_t* v_paged, std::string& err);

/// Direct wire (F16 or Q8_0) -> QSA paged cache (F16 or per-group INT8) packing without allocating full-layer
/// FP32 staging arrays. Zeroes trailing slots [n_pos, cells) of the final partial page.
bool mongrelkv_pack_qsa_kv_from_wire(const uint8_t* k_wire, size_t k_wire_len,
                                     const uint8_t* v_wire, size_t v_wire_len,
                                     uint8_t wire_kv_type, bool dst_int8,
                                     int64_t n_pos, int64_t nh, int64_t hd, int64_t page_size, int64_t q8_group,
                                     uint8_t* k_out, uint8_t* v_out, uint16_t* ks_out, uint16_t* vs_out,
                                     std::string& err);

/// Transposes & permutes Qwen4 MHSP canonical GDN state [NV_hf, DV, DK] (HF-grouped V-heads) ->
/// Basalt GGUF-tiled runtime layout [DK, NV_gguf, DV] where gguf_h = r * nk + qh pairs with key head gguf_h % nk.
bool mongrelkv_mhsp_gdn_state_to_basalt(const float* src_nv_dv_dk, size_t nk, size_t nv, size_t dv, size_t dk,
                                        float* dst_dk_nv_dv, std::string& err);

/// Inverse transpose & permutation: Basalt GGUF-tiled [DK, NV_gguf, DV] -> canonical HF-grouped [NV_hf, DV, DK].
bool mongrelkv_basalt_gdn_state_to_canonical(const float* src_dk_nv_dv, size_t nk, size_t nv, size_t dv, size_t dk,
                                             float* dst_nv_dv_dk, std::string& err);

/// Transposes & permutes Qwen4 MHSP canonical GDN conv_state [d_conv-1, Q | K | V_hf] (tap-outer, HF-grouped V) ->
/// Basalt runtime layout [Q | K | V_gguf, d_conv-1] (tap-fastest, GGUF-tiled V heads matching gdn_conv_kernel).
bool mongrelkv_mhsp_gdn_conv_to_basalt(const float* src_taps_ch, size_t dconv_m1, size_t nk, size_t dk,
                                       size_t nv, size_t dv, float* dst_ch_taps, std::string& err);

/// Per-component TP sharding of MHSP GDN conv_state [d_conv-1, Q | K | V] per spec/MHSP-v2.md §6:
/// slices Q (nk*dk), K (nk*dk), and V (nv*dv) independently per rank, never contiguous channel slicing.
bool mongrelkv_mhsp_gdn_conv_shard_tp(const float* src, size_t dconv_m1, size_t nk, size_t dk, size_t nv, size_t dv,
                                      size_t tp_rank, size_t tp_size, std::vector<float>& dst, std::string& err);

/// Transposes MHSP PLE conv state [ple_conv_k-1, channels] -> Basalt row-fastest ple_hist[row + NG_HIST * ch].
bool mongrelkv_mhsp_ple_conv_to_basalt(const float* src, size_t rows, size_t channels, float* dst, std::string& err);

/// Computes Qwen4 QSA spare/dead indexer key matching indexer_key_append_kernel (qsa.cu:175-205):
/// - n_pos < 64: exact FP64 rms_norm(ring[0], w_k_norm, eps) * (d < n_rot ? mscale : 1.0f).
/// - n_pos >= 64: validates and copies normalized, weighted, pos-0-rotated pooled[0] (never raw ring[0]).
bool mongrelkv_resolve_qsa_idx_dead(int64_t n_pos, size_t idx_hd, size_t n_rot, float eps, float mscale,
                                    const float* ring, size_t ring_elems, const float* pooled, size_t pooled_elems,
                                    const float* w_k_norm, float* dead_out, std::string& err);

/// Per-slot Gemma 4 sparse-SWA skip state for batched CUDA Graph key disambiguation.
struct SwaSkipKeySlot {
    int32_t lo = 0;
    int32_t hi = 0;
    uint64_t mask_hash = 0;
};

/// FNV-1a 64-bit hash of the per-layer SWA skip bitmask (returns 0 when no layer is skipped).
inline uint64_t mongrelkv_hash_swa_skip_mask(const uint8_t* skip_flags, size_t n_layers) {
    bool any = false;
    uint64_t h = 14695981039346656037ull;
    for (size_t l = 0; l < n_layers; ++l) {
        const uint8_t bit = skip_flags[l] ? 1u : 0u;
        any = any || (bit != 0u);
        h ^= bit;
        h *= 1099511628211ull;
    }
    return any ? h : 0ull;
}

/// Encodes per-slot Gemma 4 sparse-SWA skip spans AND per-layer skip masks into a batched CUDA Graph cache key.
/// Pushes nothing when every slot in the batch is dense (zero overhead); when any slot has hi > lo, pushes a
/// domain tag followed by (span, mask_hash) per slot i in 0..n so swapped compositions or distinct covered SWA
/// layer subsets (e.g. fa_5_11_17_23 vs fa_plus_22) never collide.
template <typename KeyVec>
inline void mongrelkv_append_batch_swa_skip_key(const SwaSkipKeySlot* slots, int n, KeyVec& key) {
    bool any_sparse = false;
    for (int i = 0; i < n; ++i) {
        if (slots[i].hi > slots[i].lo) {
            any_sparse = true;
            break;
        }
    }
    if (!any_sparse) return;
    key.push_back(0x4D4B535741534B50ull);  // "MKSWASKP"
    for (int i = 0; i < n; ++i) {
        const bool sparse = slots[i].hi > slots[i].lo;
        const uint64_t w = sparse
                               ? ((static_cast<uint64_t>(static_cast<uint32_t>(slots[i].lo)) << 32) |
                                  static_cast<uint32_t>(slots[i].hi))
                               : 0ull;
        key.push_back(w);
        key.push_back(sparse ? slots[i].mask_hash : 0ull);
    }
}

template <typename KeyVec>
inline void mongrelkv_append_batch_swa_skip_key(const std::pair<int32_t, int32_t>* spans, int n, KeyVec& key) {
    std::vector<SwaSkipKeySlot> slots((size_t) (n > 0 ? n : 0));
    for (int i = 0; i < n; ++i) slots[(size_t) i] = {spans[i].first, spans[i].second, 0ull};
    mongrelkv_append_batch_swa_skip_key(slots.data(), n, key);
}

}  // namespace basalt::core
