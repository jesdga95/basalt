// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "basalt/core/diag_names.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flag_table.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>

namespace basalt::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kTopK = 10;                // the routed experts per token when no pack says (Flash-Next's)
constexpr float kRoutePriorBare = 0.5f;  // --route-prior alone: on the log probability

// The routed experts per token of the model o names: 10 on Flash-Next, 8 on Qwen4-35B-A3B.
int routed_top_k(const Options& o) {
    core::ModelFile file;
    std::string err;   // a pack that does not open is refused by the start, with its reason
    const core::Json* kv = !o.model.empty() && file.open(o.model, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
    const core::Json* used = kv ? kv->get("qwen4exp.expert_used_count") : nullptr;
    return used ? (int) used->num() : kTopK;
}
}  // namespace

bool apply_flag(const model::FlagRow& row, const model::FlagValue& value, model::FlagArgs& args, Options& o, int& code) {
    using model::Flag;
    basalt::core::Diag& diag = basalt::core::diagnostics();
    const std::string text = value.text != nullptr ? value.text : "";
    switch (row.id) {
    case Flag::dump_residual: o.dump_residual = text; break;
    case Flag::dump_mixed: o.dump_mixed = text; break;
    case Flag::dump_routing: o.dump_routing = text; break;
    case Flag::ple_row_cache: o.ple_row_cache = value.number; break;
    case Flag::ple_inflight: o.ple_inflight = (int) value.number; break;
    case Flag::ple_delay_us: o.ple_delay_us = value.real; break;
    case Flag::no_capture: o.no_capture = true; break;
    case Flag::no_pool: o.no_pool = true; break;
    case Flag::diag_main_card_bits: diag.main_card_bits = true; break;
    case Flag::diag_fixed_experts: o.diag_fixed_experts = true; break;
    case Flag::stage_timing: o.stage_timing = true; break;
    case Flag::graph_only: o.graph_only = true; o.generates = false; break;
    case Flag::gpu_only_full: o.gpu_only_full = true; break;
    case Flag::prefill: {
        const std::string v = args.next(row.name);
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        model::FlagValue n;   // auto:N or N: an integer
        if (v != "auto" && !model::read_number(row.name, v.c_str() + (o.prefill_auto ? 5 : 0), model::FlagKind::I64, n, code)) return true;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? n.number : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : n.number;
        break;
    }
    case Flag::vram_elastic: o.vram_elastic = true; break;
    case Flag::vram_segment_mib: o.vram_segment_mib = value.number; break;
    case Flag::prefill_until: o.prefill_until = value.number; break;
    case Flag::dump_final_r: o.dump_final_r = text; break;
    case Flag::spec_corrupt: o.spec_corrupt = (int) value.number; break;
    case Flag::mtp_window: o.mtp_window = value.number; break;
    case Flag::adapt_every: o.adapt_every = (int) value.number; o.adapt_every_given = true; break;
    case Flag::adapt_decay: o.adapt_decay = (float) value.real; o.adapt_decay_set = true; break;
    case Flag::prefill_cpu_share: o.prefill_cpu_share = value.real; break;
    case Flag::relaxed_drafting:   // the value is optional: a number in (0, 1] when one follows
        o.relaxed_drafting = kRelaxedDraftingDefault;
        if (args.peek() != nullptr) {
            char* e = nullptr;
            const float v = std::strtof(args.peek(), &e);
            if (e != args.peek() && *e == '\0') {
                args.take();
                if (!(v > 0.0f && v <= 1.0f)) { basalt::log::error("basalt", "--relaxed-drafting: P must be in (0, 1]"); { code = 2; return true; } }
                o.relaxed_drafting = v;
            }
        }
        break;
    case Flag::short_read: o.short_read = value.number; break;
    case Flag::drafter: o.drafter = text; break;
    case Flag::dmtp_weights: o.dmtp_weights = text; break;
    case Flag::draft_vocab: o.draft_vocab = text; break;
    case Flag::diag_tensor_link: o.tensor_link = text; break;
    case Flag::mtp_max_t: o.mtp_max_t = (int) value.number; break;
    case Flag::adapt_swaps: o.adapt_swaps = (int) value.number; o.adapt_swaps_given = true; break;
    case Flag::peer_exclusive: o.peer_exclusive = true; o.peer_exclusive_given = true; break;
    case Flag::no_prompt_split: o.no_prompt_split = true; break;
    case Flag::peer_adapt_swaps: o.peer_adapt_swaps = (int) value.number; break;
    case Flag::gpu_stages: o.gpu_stages = true; break;
    case Flag::kv_disk: o.kv_disk = text; break;
    case Flag::shared_expert_arena: o.shared_expert_arena = text; break;
    case Flag::resident_cpu_experts: o.resident_cpu_experts = o.resident_cpu_explicit = true; break;
    case Flag::resident_experts:
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
        break;
    case Flag::stats: o.stats = true; break;
    case Flag::profile: diag.profile = true; break;
    case Flag::wait_stats: diag.wait_stats = true; break;
    case Flag::force_zero_doorbell: diag.zero_doorbell = true; break;
    case Flag::decode_timing: diag.decode_timing = true; break;
    case Flag::exp: {
        const std::string list = args.next(row.name);   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { basalt::log::error("basalt generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            if (kv.substr(0, eq) == "dmtp_case") basalt::core::diagnostic_names().exp_case = kv.substr(eq + 1);   // a path, not a number
            else basalt::core::diagnostic_names().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
        break;
    }
    default: return false;
    }
    return true;
}

const model::KvFormats& kv_formats() {
    static const model::KvFormats formats = {{"fp16"}, {"int8"}, {"nvfp4"}, {"k8v4"}, {"k8v5", true}};
    return formats;
}

std::optional<int> finish_flags(Options& o) {
    if (o.ple_io != "direct" && o.ple_io != "buffered" && o.ple_io != "ram") {
        basalt::log::error("basalt qwen4exp", "--ple-io %s: direct (the default), buffered or ram", o.ple_io.c_str());
        return 2;
    }
    if (o.ple_row_cache < 0 || o.ple_row_cache > UINT32_MAX) {
        basalt::log::error("basalt qwen4exp", "--ple-row-cache must fit an unsigned 32-bit row count");
        return 2;
    }
    if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt generate")) return code;
    if (o.kv.empty()) o.kv = model::kv_default(kv_formats());
    if (o.diag_gpu_check) {
        basalt::log::error("basalt generate", "--diag-gpu-check does not run in Qwen3.8-Flash-Next's serving engine; tools/gpu_identity.py compares its greedy tokens");
        return 2;
    }
    if (o.diag_batch_check) o.serve = true;   // the batch slots exist in the serving engine, which runs the check
    // every request is served in a slot; a K/V whose attention has no batch kernels (rotated 4-bit and K8Vx formats) runs
    // each slot's window on the verifier's solo path, the slots taking turns
    if (o.serve) o.batch = std::max(o.batch, 1);
    if (o.resident_budget_given) {   // the resident mode with a RAM budget
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = true;
        o.resident_headroom = 0;
    }
    char effect[128];
    if (o.relaxed_drafting > 0.0f) {
        std::snprintf(effect, sizeof effect, "--relaxed-drafting %g accepts draft tokens the model would not pick", (double) o.relaxed_drafting);
        o.lossy.push_back({"--relaxed-drafting", effect});
    }
    return model::finish_route_flags(o, o.route.tail_skip != 0 ? routed_top_k(o) : kTopK, kRoutePriorBare, "basalt");
}

}  // namespace basalt::models::qwen4exp
