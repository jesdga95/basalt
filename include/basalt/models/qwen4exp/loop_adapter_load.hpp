// include/basalt/models/qwen4exp/loop_adapter_load.hpp - reading a Looped Qwen3.8-Flash-Next checkpoint
// (`ckpt_final.safetensors` and its `ckpt_final.json`) into the engine's loop adapter (kernels/loop_adapter.hpp).
#pragma once

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp {

struct LoopLoadOptions {
    std::string path;          ///< the .safetensors; its metadata is the .json of the same name
    int passes = 0;            ///< T; 0 = the checkpoint's num_passes
    float cd_omega = -1.0f;    ///< < 0 = the checkpoint's loop_cd_omega
    int cd_ref = -1;           ///< -1 = the checkpoint's, 0 = prev, 1 = first
    int chunk = 256;           ///< rows a launch of the adapter's kernels takes
};

/// Reads the checkpoint, folds every per-pass gate for `passes`, uploads the tensors to the current device and
/// installs the adapter.  `summary` is one line for the log.  The model's geometry checks the widths.
bool loop_adapter_load(const LoopLoadOptions& o, int64_t n_layers, int64_t n_embd, int64_t hc, std::string& summary,
                       std::string& err);

}  // namespace basalt::models::qwen4exp
