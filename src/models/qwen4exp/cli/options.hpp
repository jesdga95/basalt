#pragma once

#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/options.hpp"
#include <optional>
#include <string>
#include <vector>

namespace basalt::core { struct Json; struct ModelSources; }
namespace basalt::models::qwen4exp { struct Options; }
namespace basalt::kernels { struct RopeScaling; struct SamplerParams; }

namespace basalt::models::qwen4exp::cli {

// The name of the engine's expert profile for a model (data/profiles/<key>.prof): "<architecture>-<block_count>x
// <expert_count>" from meta.gguf_kv; empty when the metadata does not say.
std::string profile_key(const basalt::core::Json& meta);

// The file names under data/profiles the engine ships for the pack `key` names; empty for any other pack.
std::vector<std::string> shipped_profiles(const std::string& key);

// Select the pack's drafter for both the start and --gpu-plan. Returns a refusal for an unavailable explicit choice.
std::string resolve_drafter(Options& o, const core::ModelSources& srcs);

// Resolve defaults after the model's sections and GPU roles are known.
std::optional<int> resolve_model_options(Options& o, bool multi_gpu);

// Supply the server's seed prompt and check the token input, PLE options and KV format.
std::optional<int> prepare_input_options(Options& o);

// The planner probes alternative formats without logging a CLI error for each one.
const char* kv_streaming_error(const std::string& kv, int64_t resident);
std::optional<int> validate_kv_streaming(const Options& o);
const char* kv_disk_error(const Options& o, bool split_mode);
std::optional<int> validate_kv_disk(const Options& o, bool split_mode);

// The verifier width when prompt lookup gives the MTP its own cap.
std::optional<int> lookup_window(const CommonOptions& o);

// The rows of the widest window one resolve runs for: the normalized width (lookup's bonus included) - a slot
// run's windows are segments, a solo run's the whole width (kernels::solo_window_rows). The streamed KV's
// resident minimum and --kv-disk's staging are sized from it.
int kv_stream_window_rows(const CommonOptions& o);

// --spec beyond the verify window's rows: no fused verify path can fill them. The CLI's rejection and the
// --gpu-plan planner's reason both state exactly this.
const char* spec_window_error(const CommonOptions& o);

// A start that turned its batch slots off after the sessions' streamed KV was sized: the page tables resolve the
// rows they were sized for, so --spec comes back to that width - never wider, for the tables are not rebuilt.
void narrow_kv_window_to_sessions(Options& o);

// Normalize the draft window options; returns whether serving uses one-token windows.
bool normalize_speculation_options(Options& o);

// Check CLI ranges and conflicts before allocating weights; seed the RoPE type for model resolution.
std::optional<int> validate_generation_options(const Options& o, bool multi_gpu);
basalt::kernels::SamplerParams sampling_options(const Options& o);

}  // namespace basalt::models::qwen4exp::cli
