// include/basalt/models/qwen4exp/kernels/lora.hpp - one LoRA adapter's factors, the engine's side of llama.cpp's
// `llama_adapter_lora` for the qwen4exp targets.
//
// An adapter is `y += scale * B (A x)` on a module's output, scale = adapter.lora.alpha / rank times the file's
// own scale (per factor, since fused targets such as attn_qkv_gate stack two factors and double their rank).
// Factors are stored per (layer, module) as the adapter GGUF names them (`layer = -1` for global `output.weight`);
// slicing a fused weight's rows onto separate engine buffers is the apply step's business.
//
// Any target outside the supported set is refused at load time with its own error, never applied silently to a
// subset of the adapter.
//
// Off unless an adapter is loaded (--lora); a loaded one is switched per request through a device flag, so the
// captured graphs are the same either way.  One adapter is active per run: no per-request stacks.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels {

/// The modules an adapter may target; also the stored order of one layer's factors.
enum LoraModule : int {
    kLoraAttnQ = 0,
    kLoraAttnK = 1,
    kLoraAttnV = 2,
    kLoraAttnOutput = 3,
    kLoraSsmOut = 4,
    kLoraAttnQkvGate = 5,
    kLoraSsmBetaAlpha = 6,
    kLoraFfnGateShexp = 7,
    kLoraFfnUpShexp = 8,
    kLoraFfnDownShexp = 9,
    kLoraOutput = 10,
    kLoraModules = 11,   ///< not a module: the count
};

/// The GGUF module token ("attn_q", ...) of `module`; empty for anything else.
inline const char* lora_module_name(int module) {
    switch (module) {
    case kLoraAttnQ: return "attn_q";
    case kLoraAttnK: return "attn_k";
    case kLoraAttnV: return "attn_v";
    case kLoraAttnOutput: return "attn_output";
    case kLoraSsmOut: return "ssm_out";
    case kLoraAttnQkvGate: return "attn_qkv_gate";
    case kLoraSsmBetaAlpha: return "ssm_beta_alpha";
    case kLoraFfnGateShexp: return "ffn_gate_shexp";
    case kLoraFfnUpShexp: return "ffn_up_shexp";
    case kLoraFfnDownShexp: return "ffn_down_shexp";
    case kLoraOutput: return "output";
    default: return "";
    }
}
/// The module a GGUF tensor's module token names, or -1 when unsupported (the caller reports it).
inline int lora_module_from_token(const std::string& token) {
    for (int m = 0; m < kLoraModules; ++m)
        if (token == lora_module_name(m)) return m;
    return -1;
}

/// One module's factors as the loader builds them (host, __nv_bfloat16 bits): `a` is rank * in (one row per rank
/// index, `in` cells), `b` is out * rank (one row per output index, `rank` cells).
struct LoraItem {
    int64_t layer = -1;
    int module = -1;
    int64_t in = 0, out = 0, rank = 0;
    float scale = 1.0f;            ///< per-item factor scale (alpha / rank); multiplied by upload's flag scale
    std::vector<uint16_t> a, b;
};

/// One module's factors on the device the caller runs on, as `lora_lookup` reports them.
struct LoraFactor {
    const uint16_t* a = nullptr;   ///< device, rank * in
    const uint16_t* b = nullptr;   ///< device, out * rank
    int64_t in = 0, out = 0, rank = 0;
    float scale = 1.0f;
    int module = -1;
};

/// Upload the loader's factors (takes them; BF16 on the device) and the flag's scale.  Starts ON.  Replaces any
/// adapter already loaded, on every device that holds one.
bool lora_upload(std::vector<LoraItem> items, float scale, std::string& err);

/// A layer's module's factors on the CURRENT device; false when the adapter has none there.
bool lora_lookup(int64_t layer, int module, LoraFactor& out);

/// The flag's scale (items carry their own alpha / rank); 1 otherwise.
float lora_scale();
bool lora_loaded();
bool lora_has_module(int module);
inline bool lora_has_shexp() {
    return lora_has_module(kLoraFfnGateShexp) || lora_has_module(kLoraFfnUpShexp) ||
           lora_has_module(kLoraFfnDownShexp);
}

/// Put the loaded factors on the CURRENT device too (a split applies them on several cards).  No-op without an
/// adapter or when this device has them already.
bool lora_replicate(std::string& err);

enum LoraDType : int {
    kLoraF32 = 0,
    kLoraF16 = 1,
    kLoraBf16 = 2,
};

/// Apply a slice `[row_off, row_off + row_count)` (`row_count < 0`: full output) of one module's factor to its
/// projection's output: `dst[row * dst_ld + o] += scale * (B[row_off + o, :] (A x))[o]`, `n_rows` rows.
/// `x` is FP32, FP16, or BF16 (`x_type`), with `x_ld` elements a row; `dst` is FP32 or BF16 (`dst_type`) with
/// `dst_ld` elements a row.  CAPTURE-SAFE: no allocation, no synchronization, and the on/off switch is read on device.
bool lora_apply_range_typed(int64_t layer, int module, int64_t row_off, int64_t row_count, const void* x,
                            LoraDType x_type, int64_t x_ld, void* dst, LoraDType dst_type, int64_t dst_ld,
                            int64_t n_rows, void* stream, std::string& err);

/// Apply one module's full factor with typed source and destination element formats.
bool lora_apply_typed(int64_t layer, int module, const void* x, LoraDType x_type, int64_t x_ld, void* dst,
                      LoraDType dst_type, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err);

/// FP32-destination wrapper for `[row_off, row_off + row_count)` (`x` FP32 or FP16).
bool lora_apply_range(int64_t layer, int module, int64_t row_off, int64_t row_count, const void* x, bool x_f16,
                      int64_t x_ld, float* dst, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err);

/// Apply one module's full factor to its FP32 projection output.
bool lora_apply(int64_t layer, int module, const void* x, bool x_f16, int64_t x_ld,
                float* dst, int64_t dst_ld, int64_t n_rows, void* stream, std::string& err);

/// The per-request switch, on every device that holds the factors.  Synchronizes them when it changes, so call it
/// between requests.  False when a device did not take the new value (the host's `lora_enabled()` then still reports
/// the old one).
bool lora_set_enabled(bool on);
bool lora_enabled();

}  // namespace basalt::kernels
