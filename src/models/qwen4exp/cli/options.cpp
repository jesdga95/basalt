#include "basalt/models/qwen4exp/shared_names.hpp"
#include "options.hpp"
#include "../../../program/cli/help.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/loop/flags.hpp"
#include "basalt/model/rope_flags.hpp"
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
    return arch->s + "-" + std::to_string(nl->u64()) + "x" + std::to_string(ne->u64());
}

std::vector<std::string> shipped_profiles(const std::string& key) {
    if (key != "qwen4exp-48x512") return {};
    return {key + ".prof"};
}

std::optional<int> resolve_model_options(Options& o, bool multi_gpu) {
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
    if (o.kv.empty()) o.kv = "fp16";
    if (o.kv == "q4") o.kv = "q4_0";
    if (o.kv != "fp16" && o.kv != "int8" && o.kv != "q4_0" && o.kv != "nvfp4" && o.kv != "k8v4" && o.kv != "k8v5") {
        basalt::log::error("basalt generate", "--kv must be fp16, int8, q4_0, nvfp4, k8v4 or k8v5");
        return 2;
    }
    return std::nullopt;
}

std::optional<int> validate_generation_options(const Options& o, bool multi_gpu, int min_vram_reserve_mib) {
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
    if (o.vram_reserve_given && o.vram_reserve_mib < min_vram_reserve_mib) {
        basalt::log::error("basalt", "--vram-reserve-mib %d leaves less VRAM free than the engine needs once "
                             "everything is loaded; the smallest safe value is %d", o.vram_reserve_mib, min_vram_reserve_mib);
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

    if (std::string le; !model::loop::check_loop_flags(o.loop, le)) {
        basalt::log::error("basalt generate", "%s", le.c_str());
        return 2;
    }
    if (o.loop.given() && o.loop.passes != 1) {
        // the loop runs in the verify windows and the batched prompt path of one whole-model stage
        const char* why = nullptr;
        if (o.gpus.mode == program::GpuMode::Split || o.gpus.mode == program::GpuMode::Tensor)
            why = "--loop-adapter does not run with gpu-mode split; use gpu-mode peer or one card";
        else if (o.batch > 1)
            why = "--loop-adapter runs one slot; leave --max-running unset or 1";
        else if (!o.cvec_files.empty())
            why = "--loop-adapter and --control-vector cannot be combined";
        else if (basalt::core::diagnostics().profile)
            why = "--loop-adapter does not run with --profile";
        else if ((!o.serve && (o.spec < 2 || !o.prefill_given)) || o.no_capture || o.graph_only || o.gpu_stages ||
                 o.gpu_only_full || o.prefill_until > 0)
            why = "--loop-adapter decodes through the verify windows: pass --spec N and --prefill, or --serve";
        if (why != nullptr) {
            basalt::log::error("basalt generate", "%s", why);
            return 2;
        }
    }

    // The whole-model graph measurements replay every layer through CUDA0's session, which a layer split carves to
    // CUDA0's own range - the answer would read another stage's state.  Refused here rather than at the call, so
    // the reason is visible before the model is loaded.
    if (multi_gpu && (o.gpu_only_full || o.gpu_stages)) {
        basalt::log::error("basalt generate", "--gpu-only-full and --gpu-stages replay the whole model through one "
                             "session, which a layer split does not have; run them on one GPU (--gpu 0)");
        return 2;
    }

    return std::nullopt;
}

std::optional<int> validate_kv_streaming(const Options& o) {
    if (o.kv_resident < 0) {
        basalt::log::error("basalt generate", "--kv-resident must be >= 0");
        return 2;
    }
    if (o.kv == "k8v4" && o.kv_resident > 0) {
        basalt::log::error("basalt generate", "--kv %s does not support --kv-resident streaming (yet)", o.kv.c_str());
        return 2;
    }
    return std::nullopt;
}

bool normalize_speculation_options(Options& o) {
    // --serve with --spec 0 or 1: no speculation.  The drafter is not loaded, prompt lookup is off, and every step
    // is a one-token window through the verify path.
    const bool no_spec = o.serve && o.spec < 2;
    if (no_spec) {
        o.spec = 1;   // one-token windows; the verifier is still sized for 2 or more tokens
        o.suffix_draft = 0;
        o.mtp.clear();
        o.dflash2.clear();
    }
    // Prompt lookup (the suffix drafter, on by default): the MTP keeps its --spec windows and a lookup window may be
    // up to 2 tokens longer (at most the verifier width); the draft policy (basalt/spec/draft_policy.hpp) takes one only where it pays.
    // --suffix-draft 0 turns it off.
    if (o.suffix_draft > 0 && o.spec >= 2 && o.mtp_max_t == 0) {
        o.mtp_max_t = o.spec;
        o.spec = std::min(o.spec + 2, 8);   // kVerifySegMaxT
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
