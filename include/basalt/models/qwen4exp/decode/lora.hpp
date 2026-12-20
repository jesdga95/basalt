#pragma once
// Load-time PEFT SafeTensors LoRA parser, GDN value-head permutation, and Q8_0 weight merge.

#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

struct LoraSpec {
    std::string dir;
    float scale = 1.0f;
};

enum class LoraDtype : uint8_t { BF16, F16, F32 };
enum class LoraPerm : uint8_t { None, VRows, ZRows, VCols };

struct LoraTargetInfo {
    std::string gguf_name;
    int64_t layer = -1;
    int64_t ne0 = 0;   ///< input width (GGUF contiguous axis)
    int64_t ne1 = 0;   ///< output width (GGUF rows)
    LoraPerm perm = LoraPerm::None;
};

struct LoraSlice {
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    LoraDtype dtype = LoraDtype::BF16;
    int64_t rows = 0;
    int64_t cols = 0;
};

struct LoraPatch {
    size_t adapter_index = 0;
    int64_t rank = 0;
    float eff_scale = 0.0f;
    LoraPerm perm = LoraPerm::None;
    LoraSlice a;   ///< [rank, ne0]
    LoraSlice b;   ///< [ne1, rank]
};

struct LoraAdapterInfo {
    std::string dir;
    std::string safetensors_path;
    float cli_scale = 1.0f;
    int64_t r = 0;
    double lora_alpha = 0.0;
    bool use_rslora = false;
    size_t tensor_count = 0;
    size_t qsa_count = 0;
    size_t gdn_count = 0;
    size_t shexp_count = 0;
};

struct LoraMatrixInput {
    const float* a = nullptr;   ///< [rank, ne0], row-major
    const float* b = nullptr;   ///< [ne1, rank], row-major
    int64_t rank = 0;
    float eff_scale = 0.0f;
    LoraPerm perm = LoraPerm::None;
};

/// Parses `DIR[:SCALE]` into `out` (default scale 1.0). Rejects empty dirs and non-finite scales.
bool parse_lora_spec(const std::string& raw, LoraSpec& out, std::string& err);

/// Strips known PEFT/HF prefixes down to `layers.<L>...`.
std::string strip_peft_prefix(const std::string& raw);

/// Extracts `module_path`, `is_b` (lora_B vs lora_A), and optional infix `adapter_name` from a SafeTensors key.
/// Fails closed on DoRA magnitudes, biases, embeddings, modules_to_save, or unrecognized tensor keys.
bool parse_peft_tensor_key(const std::string& raw, std::string& module_path, bool& is_b,
                           std::string& adapter_name, std::string& err);

/// Maps a stripped HF module path (`layers.<L>.<subpath>`) to a Qwen4 dense-spine GGUF tensor and permutation.
bool map_peft_module(const std::string& module_path, const basalt::core::ModelGeometry& g,
                     LoraTargetInfo& out, std::string& err);

/// Builds the HF source index for each GGUF position in `[0, n)`: identity below `first`, interleaved value heads above.
std::vector<int64_t> gdn_permute_index(int64_t n, int64_t first, int64_t ssm_v_heads,
                                       int64_t ssm_k_heads, int64_t ssm_state_size);

/// Contiguous signed codes [ne1][ne0], followed by one FP32 scale per output row.
bool merge_i8_rows(const uint8_t* src, int64_t ne0, int64_t ne1, const std::vector<LoraMatrixInput>& matrices,
                   const basalt::core::ModelGeometry& g, uint8_t* dst, std::string& err);

/// Dequantizes a `src_type` matrix `[ne1, ne0]`, adds `sum eff_scale * perm(B @ A)` in FP32, and quantizes to Q8_0.
bool merge_quantized_to_q8_0(int src_type, const uint8_t* src_bytes, int64_t ne0, int64_t ne1,
                              const std::vector<LoraMatrixInput>& matrices,
                              const basalt::core::ModelGeometry& g, uint8_t* dst_q8_0, std::string& err);

/// Reads a single SafeTensors tensor slice into row-major FP32 values and verifies finiteness.
bool read_lora_slice_fp32(const std::string& path, const LoraSlice& s, std::vector<float>& out, std::string& err);

class LoraPlan {
public:
    struct TargetEntry {
        LoraTargetInfo info;
        std::vector<LoraPatch> patches;
    };

    /// Reads `adapter_config.json` and `adapter_model.safetensors` headers for every spec and validates all shapes.
    bool open(const std::vector<LoraSpec>& specs, const basalt::core::ModelGeometry& g, std::string& err);

    bool empty() const { return adapters_.empty(); }
    const std::set<std::string>& target_names() const { return target_names_; }
    const std::vector<LoraAdapterInfo>& adapters() const { return adapters_; }
    const std::map<std::string, TargetEntry>& targets() const { return targets_; }

#ifndef BASALT_LORA_CPU_ONLY
    /// Applies all planned LoRA deltas onto NativeDense device tensors for layers in `[layer_lo, layer_hi)` (`layer_hi < 0`: all).
    bool apply_device(basalt::core::WeightTable& wt, const std::map<std::string, int>& src_types,
                      int device, int layer_lo, int layer_hi, std::string& err) const;
#endif

private:
    basalt::core::ModelGeometry geometry_;
    std::vector<LoraAdapterInfo> adapters_;
    std::map<std::string, TargetEntry> targets_;
    std::set<std::string> target_names_;
};

}  // namespace basalt::models::qwen4exp
