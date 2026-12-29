#include "basalt/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::qwen4exp::cli {

std::string profile_key(const basalt::core::Json& meta) {
    using T = basalt::core::Json::Type;
    const basalt::core::Json* kv = meta.get("gguf_kv");
    const basalt::core::Json* arch = kv ? kv->get("general.architecture") : nullptr;
    if (arch == nullptr || !arch->is_string() || arch->s.empty()) return {};
    const basalt::core::Json* nl = kv->get(arch->s + ".block_count");
    const basalt::core::Json* ne = kv->get(arch->s + ".expert_count");
    if (nl == nullptr || ne == nullptr || nl->type != T::Int || ne->type != T::Int || nl->neg || ne->neg) return {};
    uint64_t n_layers = nl->u64();
    const basalt::core::Json* nn = kv->get(arch->s + ".nextn_predict_layers");
    if (nn != nullptr && nn->type == T::Int && !nn->neg) {
        const uint64_t nextn = nn->u64();
        const basalt::core::Json* iv = kv->get(arch->s + ".full_attention_interval");
        uint64_t interval = arch->s == "qwen4exp" ? 4 : 0;
        if (iv != nullptr && iv->type == T::Int && !iv->neg) interval = iv->u64();
        if (nextn > 0 && n_layers > nextn && (interval == 0 || (n_layers - nextn) % interval == 0))
            n_layers -= nextn;
    }
    return arch->s + "-" + std::to_string(n_layers) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
    if (o.diag_tier_frozen || o.diag_tier_vram >= 0 || o.diag_tier_ram >= 0) {
        const char* flag = o.diag_tier_frozen ? "--diag-tier-frozen" : o.diag_tier_vram >= 0 ? "--diag-tier-vram" : "--diag-tier-ram";
        basalt::log::error("basalt generate", "%s does not apply to this expert cache; --expert-cache sets a total slot count, "
                          "not a per-layer limit", flag);
        return 2;
    }
    // Built-in defaults for what is given nowhere: the fastest settings that need no knowledge of the machine.
    // Speculation needs the pack's drafter; prompt chunks are sized from what the expert cache can lend; the experts
    // the GPU does not hold go to page-locked RAM when they fit (a plain file mapping when not); the adaptive tier
    // of a server on one card runs a round every window.  An explicit flag always wins.
    if (!o.spec_given && (!o.mtp.empty() || !o.dflash2.empty())) o.spec = 8;
    if (!o.prefill_given) {
        o.prefill_auto = o.prefill_auto_fit = true;
        o.prefill_auto_max = 65536;
        o.prefill_chunk = o.prefill_auto_max;
    }
    if (!o.mmap_experts && !o.resident_cpu_experts && o.shared_expert_arena.empty() && !o.expert_profile.empty()) {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    if (!o.adapt_every_given && o.serve && !multi_gpu) o.adapt_every = 1;
    if (o.mmap_experts && !o.shared_expert_arena.empty()) {
        basalt::log::error("basalt generate", "--shared-expert-arena backs the resident arena and cannot be used with --mmap-experts");
        return 2;
    }
    if (o.resident_cpu_experts && !o.mmap_experts) {
        basalt::log::error("basalt generate", "--resident-cpu-experts requires --mmap-experts");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> prepare_input_options(Options& o) {
    bool have_tokens = !o.tokens.empty();
    if (o.prefill_auto && o.expert_profile.empty()) {
        o.prefill_auto = false;       // nothing to lend from: the buffers are reserved for the session, so keep them small
        o.prefill_chunk = 2048;
    }
    if (!have_tokens && o.serve) {   // requests bring their own tokens
        o.tokens = {o.turn_token};
        o.max_new = 1;
        have_tokens = true;
        o.stop_eos = true;
    }
    if (!have_tokens) {
        basalt::log::error("basalt generate", "--tokens is required (this build has no tokenizer; see the "
                             "header of src/program/generate.cpp)");
        usage();
        return 2;
    }

    if ((o.ple_io != "direct" && o.ple_io != "ram") || o.ple_row_cache < 0 || o.ple_inflight < 1 ||
        o.ple_inflight > 1024 || !(o.ple_delay_us >= 0)) {
        basalt::log::error("basalt generate", "invalid --ple-io/--ple-row-cache/--ple-inflight/--ple-delay-us");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu) {
    // positions, cells and pooled-block indices are cast to int32 on the device path.
    if (o.max_context > 2147483647LL - 8) {
        basalt::log::error("basalt generate", "--max-context must be below 2^31");
        return 2;
    }
    if (o.max_new <= 0 || o.max_context <= 0 || o.max_new > o.max_context ||
        o.tokens.size() > (size_t) (o.max_context - o.max_new)) {
        basalt::log::error("basalt generate", "positive --max-new and --max-context must fit the prompt and generation");
        return 2;
    }
    if (o.spec > basalt::kernels::kVerifySegMaxT) {
        basalt::log::error("basalt generate", "--spec: the verify window holds at most %d rows",
                           basalt::kernels::kVerifySegMaxT);
        return 2;
    }
    if (const auto code = basalt::model::check_rope_flags(o.rope, "basalt generate")) return code;
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !std::isfinite(o.top_p) ||
        o.top_p <= 0 || o.top_p > 1 || o.top_k < 0 || o.expert_cache < -1 ||
        o.pool_workers < 0) {
        basalt::log::error("basalt generate", "invalid sampling or resource parameter");
        return 2;
    }
    if (!(o.prefill_cpu_share >= 0.0 && o.prefill_cpu_share <= 1.0)) {
        basalt::log::error("basalt generate", "--prefill-cpu-share must be a number from 0 to 1");
        return 2;
    }
    if (o.peer_exclusive && (o.peer_device < 1 || !o.resident_cpu_experts || !o.serve)) {
        basalt::log::error("basalt generate", "--peer-exclusive needs a second GPU (--gpu 0,1 --gpu-mode peer), --resident-experts and --serve");
        return 2;
    }
    if (o.peer_exclusive && o.peer_devices.size() > 1) {
        basalt::log::error("basalt generate", "--peer-exclusive runs with one peer card (--gpu 0,1 --gpu-mode peer)");
        return 2;
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        basalt::log::error("basalt generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }
    if (!o.loop_path.empty()) {
        if (o.loopcd_ref != "first" && o.loopcd_ref != "penult") {
            basalt::log::error("basalt generate", "--loopcd-ref must be 'first' or 'penult', got '%s'",
                               o.loopcd_ref.c_str());
            return 2;
        }
        if (!std::isfinite(o.loopcd_omega)) {
            basalt::log::error("basalt generate", "--loopcd-omega must be finite");
            return 2;
        }
        if (!std::isfinite(o.loopcd_outlier_thresh) || o.loopcd_outlier_thresh < 0.0f) {
            basalt::log::error("basalt generate", "--loopcd-outlier-thresh must be finite and >= 0");
            return 2;
        }
        if (o.loop_depth != 0 && o.loop_depth < 2) {
            basalt::log::error("basalt generate", "--loop-depth must be >= 2 (or 0 for adapter default)");
            return 2;
        }
        if (multi_gpu || o.gpus.cards.size() > 1 || o.gpus.mode == basalt::program::GpuMode::Split ||
            o.gpus.mode == basalt::program::GpuMode::Tensor || o.gpus.diag_same) {
            basalt::log::error("basalt generate", "--loop currently requires single-GPU execution without layer split or tensor mode");
            return 2;
        }
        if (o.batch > 1) {
            basalt::log::error("basalt generate", "--loop requires --max-running 1");
            return 2;
        }
        if (o.kv_resident != 0 || !o.kv_disk.empty() || o.conversation_cache_disk_mib > 0) {
            basalt::log::error("basalt generate", "--loop requires resident KV and no disk KV or conversation cache");
            return 2;
        }
        if (o.lptune) {   // its edit counts the model's recurrent layers; a loop's states are counted by step
            basalt::log::error("basalt generate", "--loop does not support --lptune");
            return 2;
        }
        if (o.no_capture || o.gpu_only_full || o.gpu_stages || o.stage_timing || o.graph_only || o.no_pool) {
            basalt::log::error("basalt generate", "--loop does not support --no-capture, --gpu-only-full, "
                               "--gpu-stages, --stage-timing, --graph-only, or --no-pool");
            return 2;
        }
        if (!o.serve && o.prefill_chunk <= 0 && o.tokens.size() > 1) {
            basalt::log::error("basalt generate", "--loop with multi-token CLI prompt requires batched --prefill");
            return 2;
        }
    }

    return std::nullopt;
}

const char* kv_streaming_error(const std::string&, int64_t resident) {
    if (resident < 0) return "--kv-resident must be >= 0";
    return nullptr;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (const char* reason = kv_streaming_error(o.kv, o.kv_resident)) {
        basalt::log::error("basalt generate", "%s", reason);
        return 2;
    }
    return std::nullopt;
}

const char* kv_disk_error(const Options& o, bool split_mode) {
    if (o.kv_disk.empty()) return nullptr;
    if (o.kv != "int8" && o.kv != "fp16")
        return "--kv-disk requires --kv int8 or fp16";
    // The floor is the run's own window: the normalized width's resolves (whole top-k selections per query,
    // kv_stream.hpp) must fit resident at once. 8-row windows - main's widest - keep the old 20,480 cells.
    const int64_t min_cells = basalt::core::qsa_kv_resident_min_for_rows(kv_stream_window_rows(o));
    static std::string min_err;   // the CLI reads one reason at a time, on one thread
    if (o.kv_resident <= 0) {
        min_err = "--kv-disk requires an explicit positive --kv-resident value (minimum " + std::to_string(min_cells) + ")";
        return min_err.c_str();
    }
    if (o.kv_resident < min_cells) {
        min_err = "--kv-disk requires --kv-resident >= " + std::to_string(min_cells) +
                  " for this run's verify windows";
        return min_err.c_str();
    }
    if (o.max_running > 1 || o.batch > 1)
        return "--kv-disk currently supports only a single active conversation (--max-running 1)";
    if (o.conversation_cache_mib > 0 || o.conversation_cache_disk_mib > 0)
        return "--kv-disk does not support conversation parking/restoration (--conversation-cache-mib / --conversation-cache-disk-mib)";
    if (split_mode || o.diag_gpu_same) return "--kv-disk does not support --gpu-mode split";
    if (o.gpus.mode == basalt::program::GpuMode::Peer && o.gpus.cards.size() > 1 && !o.no_prompt_split)
        return "--kv-disk with --gpu-mode peer requires --no-prompt-split";
    return nullptr;
}

std::optional<int> validate_kv_disk(const Options& o, bool split_mode) {
    if (const char* reason = kv_disk_error(o, split_mode)) {
        basalt::log::error("basalt generate", "%s", reason);
        return 2;
    }
    return std::nullopt;
}

std::optional<int> lookup_window(const CommonOptions& o) {
    if (o.suffix_draft <= 0 || o.spec < 2 || o.mtp_max_t != 0) return std::nullopt;
    return std::min(o.spec + 2, o.spec > basalt::kernels::kGlueMaxT ? basalt::kernels::kVerifySegMaxT
                                                                    : basalt::kernels::kGlueMaxT);
}

int kv_stream_window_rows(const CommonOptions& o) {
    // the width normalize_speculation_options will land on: lookup's bonus when the flags leave it on
    const auto width = lookup_window(o);
    return basalt::kernels::solo_window_rows(o.batch, width ? *width : o.spec);
}

const char* spec_window_error(const CommonOptions& o) {
    if (o.spec <= (int) basalt::kernels::kVerifySegMaxT) return nullptr;
    static const std::string msg = "--spec: the verify window holds at most " +
                                   std::to_string((int) basalt::kernels::kVerifySegMaxT) + " rows";
    return msg.c_str();
}

void narrow_kv_window_to_sessions(Options& o) {
    // a whole-cache run resolves every block of the context: its windows need no width kept
    if (o.kv_resident <= 0 || (int64_t) o.kv_resident >= (int64_t) o.max_context) return;
    const int want = basalt::kernels::solo_window_rows(o.batch, o.spec);
    const int sized = basalt::core::qsa_kv_window_rows();
    if (want <= sized) return;
    basalt::log::warn("basalt generate", "the verify windows keep %d rows: the streamed KV's page tables were sized "
                                         "for that width, not --spec %d", sized, o.spec);
    o.spec = sized > 1 ? sized : 2;
}

bool normalize_speculation_options(Options& o) {
    // --serve (or --loop) with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and
    // every step is a one-token window through the verify path.
    const bool no_spec = (o.serve || !o.loop_path.empty()) && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
        o.dflash2.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (basalt/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (const auto width = lookup_window(o)) {
        o.mtp_max_t = o.spec;
        o.spec = *width;
    }
    return no_spec;
}

basalt::kernels::SamplerParams sampling_options(const Options& o) {
    basalt::kernels::SamplerParams sp;
    sp.greedy = o.greedy;
    sp.seed = o.seed;
    sp.top_k = o.top_k;
    sp.top_p = o.top_p;
    sp.temperature = o.temperature;
    // what this run actually samples with (the speculative loop below gets the same parameters); serve samples
    // per request instead
    if (!o.serve) {
        if (sp.greedy || sp.temperature <= 0.0f)
            basalt::log::info("basalt generate", "sampling greedy");
        else
            basalt::log::info("basalt generate", "sampling temperature=%g top_k=%d top_p=%g seed=%llu",
                         (double) sp.temperature, sp.top_k > 0 && sp.top_k < 64 ? sp.top_k : 64, (double) sp.top_p,
                         (unsigned long long) sp.seed);
    }


    return sp;
}

}  // namespace basalt::models::qwen4exp::cli
