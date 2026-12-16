// include/basalt/model/loop/checkpoint.hpp - --loop-adapter: reads a looped adapter's checkpoint into host tables
// (no device), checked against what the model describes, with the passes folded.  See schedule.hpp for the math.
//
// A checkpoint is a `.safetensors` file with its `.json` beside it, or a directory with one `.json` and any number of
// `.safetensors` files.  Tensors are F32, BF16 or F16.  Each published schema has a named reader; an unknown version or
// an unsupported term is refused with a message naming it.  Shapes, finiteness and pass limits are checked here.  An
// exact no-op (a LoRA with B = 0) is skipped; anything else is implemented exactly or refused.
#pragma once

#include "basalt/model/loop/schedule.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::model::loop {

/// A projection a LoRA may target: the checkpoint's module name (after "<group>.<i>.[layer.]") and its widths.
struct LoraTarget {
    std::string name;
    int64_t in = 0, out = 0;
};

/// What the model tells the reader.
struct ModelSpec {
    int64_t n_layers = 0;
    int64_t n_embd = 0;              ///< a stream's width
    int64_t hc = 1;                  ///< residual streams
    int64_t min_core_lb = 0;         ///< the core may start no earlier
    int64_t max_core_le = 0;         ///< and end no later (0: n_layers)
    std::vector<LoraTarget> targets;
    /// Whether layer `layer` has target `target` (null: every layer has every target).
    std::function<bool(int64_t layer, int target)> target_at;
    bool nonzero_lora = false;       ///< the model's hooks apply LoRAs; without them a nonzero one is refused
};

/// One LoRA set's pair of one target, folded for its pass.
struct HostLora {
    int set = 0;                     ///< see Visit::lora
    int target = 0;                  ///< an index of ModelSpec::targets
    int rank = 0;
    std::vector<float> a;            ///< [rank, in]
    std::vector<float> b;            ///< [out, rank], gates and alpha / rank folded
};

struct HostMixer {
    int64_t core = 0;                ///< the core visit it runs before
    std::vector<float> norm, a, b;   ///< norm empty: unweighted
    std::vector<std::vector<float>> g, dk;   ///< [pass - 1]
};

struct Checkpoint {
    Config cfg;
    std::string schema;              ///< the reader that took it
    int entry_rank = 0, mixer_rank = 0;
    bool delta_rms_match = true;
    std::vector<float> norm_s, norm_a, entry_a, entry_b;   ///< every pass's; an empty norm is unweighted
    std::vector<std::vector<float>> gs, gm;                ///< [pass - 1]
    std::vector<HostMixer> mixers;
    std::vector<HostLora> loras;
    int zero_loras = 0;              ///< validated B = 0 pairs, skipped
    int max_rank() const;
    std::string summary() const;
};

bool read_checkpoint(const std::string& path, int passes, const ModelSpec& spec, Checkpoint& out, std::string& err);

}  // namespace basalt::model::loop
