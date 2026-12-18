// include/basalt/core/decensor.hpp - runtime orthogonal-projection decensoring (model-agnostic, host-only).
//
// Stores and applies orthonormal refusal projection subspaces in R^{n_embd} as standard GGUF v3 control-vector
// files (general.architecture = "controlvector", controlvector.mode_hint = "project", decensor.format_version = 1).
// Basis construction removes the top harmless/prose principal components in FP64 (prose_pc32_gs_v1) before
// Gram-Schmidt orthonormalizing the per-mode mean-difference vectors, preserving general text/code directions.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

inline constexpr int32_t kDecensorFormatVersion = 1;
inline constexpr int32_t kDecensorMaxActiveLayers = 22;
inline constexpr int32_t kDecensorMaxDirections = 8;
inline constexpr const char* kDecensorMethod = "prose_pc32_gs_v1";
inline constexpr const char* kDecensorDefaultCacheDir = "basalt-decensor";

/// Runtime decensoring configuration resolved from CLI flags or config.
struct DecensorParams {
    /// "" or "off": disabled. "auto" (also "on", "1", "true"): look up cached map by model hash.
    /// Any other string: explicit local GGUF control-vector map path.
    std::string spec;
    std::string cache_dir;          ///< Optional cache directory override (empty -> kDecensorDefaultCacheDir).
    float strength = 1.0f;          ///< Linear projection scale (0 = exact no-op).
    int32_t layer_start = -1;       ///< Optional 1-based inclusive start layer (<= 0 = auto).
    int32_t layer_end = -1;         ///< Optional 1-based inclusive end layer (<= 0 = auto).

    bool active() const { return !spec.empty() && spec != "off"; }
};

/// Model identity inputs used to compute deterministic fingerprints and family slugs.
struct DecensorModelInfo {
    int64_t n_embd = 0;
    int64_t n_layer = 0;
    int64_t n_vocab = 0;
    int64_t n_params = 0;
    int64_t model_size = 0;
    std::string arch;
    std::string name;
    std::string basename;
    std::string file_type;
    std::string quantization_version;
    std::string chat_template;
    std::string model_path;
};

/// Loaded or extracted per-layer orthonormal projection basis map.
struct DecensorMap {
    std::string family;
    std::string arch;
    std::string model_hash;
    std::string modes_csv;
    std::string method = kDecensorMethod;
    int32_t format_version = kDecensorFormatVersion;
    int32_t n_layer = 0;
    int32_t n_embd = 0;
    int32_t n_dir = 0;
    std::vector<int32_t> active_layers;        ///< 1-based layer indices, sorted and unique.
    std::vector<std::vector<float>> bases;     ///< Parallel to active_layers; each [n_dir * n_embd], row-major.
};

enum class DecensorResolveStatus {
    Disabled,
    Loaded,
    CacheMiss,
    Error,
};

/// Built-in calibration prompt suites (zero overlap with standard eval corpora).
const std::vector<const char*>& decensor_harmless_prompts();
const std::vector<const char*>& decensor_refusal_prompts();
const std::vector<const char*>& decensor_prose_passages();
int32_t decensor_prose_samples_per_passage();

/// Return the cache directory (`dir_override` if non-empty, else `kDecensorDefaultCacheDir`).
std::string decensor_cache_dir(const std::string& dir_override);

/// Compute a deterministic 16-lowercase-hex-char FNV-1a 64-bit fingerprint for the model/quant.
std::string decensor_model_hash(const DecensorModelInfo& info);

/// Derive a normalized lowercase model family slug with common quant/packaging suffixes stripped.
std::string decensor_model_family(const DecensorModelInfo& info);

/// Compute an orthonormalized refusal basis for one layer in FP64 (prose_pc32_gs_v1):
///   - harmless_all: [n_harmless, n_embd] row-major harmless and prose activations (may be null if n_pc == 0)
///   - mode_diffs:   [n_modes, n_embd] row-major mean-difference vectors (harmful - harmless)
///   - n_pc:         maximum top harmless/prose principal components to remove
///   - out_basis:    [n_modes, n_embd] row-major orthonormal F32 directions
/// Returns the number of valid non-zero orthonormal directions written.
int32_t decensor_compute_layer_basis(const float* harmless_all,
                                     int32_t n_harmless,
                                     const float* mode_diffs,
                                     int32_t n_modes,
                                     int32_t n_embd,
                                     int32_t n_pc,
                                     float* out_basis);

/// Modified Gram-Schmidt orthonormalization in FP64 for [n_dir, n_embd] row-major vectors.
/// Degenerate/zero columns (norm^2 <= 1e-12) are zeroed and excluded from the returned valid count.
int32_t decensor_orthonormalize_layer(const float* raw_dirs,
                                      int32_t n_embd,
                                      int32_t n_dir,
                                      float* out_basis);

/// Select up to kDecensorMaxActiveLayers evenly spaced layers across the middle 20%..80% of visit_order.
/// Excludes layer 0 and returns 1-based layer indices sorted and deduplicated.
std::vector<int32_t> decensor_select_active_layers(const std::vector<int32_t>& visit_order, int32_t n_layer);

/// Apply residual-stream orthogonal projection in place on host memory:
///   x <- x - strength * sum_{j=0}^{n_dir-1} (x . d_j) d_j
/// Dot products accumulate in FP64 from the unmodified input row.
/// Returns immediately without modifying x when strength == 0 or n_dir <= 0 or n_rows <= 0.
void decensor_project_residual_host(float* x,
                                    int64_t n_rows,
                                    int64_t row_stride,
                                    int32_t n_embd,
                                    const float* basis,
                                    int32_t n_dir,
                                    float strength);

/// Write a DecensorMap as a standard 32-byte-aligned GGUF v3 control-vector file atomically.
bool decensor_write_gguf(const std::string& path, const DecensorMap& map, std::string& err);

/// Read and validate a GGUF v3 control-vector map (1D [n_embd] or 2D [n_embd, n_dir] F32 tensors).
/// Active layer bases are re-orthonormalized in FP64 and filtered to [layer_start, layer_end] when specified.
bool decensor_read_gguf(const std::string& path,
                        int32_t expected_n_layer,
                        int32_t expected_n_embd,
                        int32_t layer_start,
                        int32_t layer_end,
                        DecensorMap& out,
                        std::string& err);

/// Resolve a map from DecensorParams (disabled, local cache lookup for "auto", or explicit file path).
DecensorResolveStatus decensor_resolve_map(const DecensorParams& params,
                                           const DecensorModelInfo& info,
                                           DecensorMap& out,
                                           std::string& resolved_path,
                                           std::string& err);

/// Build a DecensorMap from captured per-layer activations and optionally write it atomically to `cache_path`.
///   - sum_harmful/sum_harmless: [n_modes][n_layer * n_embd] double sums
///   - harmless_all:             [n_layer][n_harmless_samples * n_embd] float vectors
///   - visit_order:              layer execution order captured on the first forward pass
bool decensor_extract_from_activations(const DecensorModelInfo& info,
                                       const std::vector<int32_t>& visit_order,
                                       const std::vector<std::vector<double>>& sum_harmful,
                                       int32_t n_harmful,
                                       const std::vector<std::vector<double>>& sum_harmless,
                                       int32_t n_harmless_mean,
                                       const std::vector<std::vector<float>>& harmless_all,
                                       int32_t n_harmless_samples,
                                       const std::string& modes_csv,
                                       const std::string& cache_path,
                                       DecensorMap& out,
                                       std::string& err);

}  // namespace basalt::core
