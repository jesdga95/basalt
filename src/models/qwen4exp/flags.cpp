// The flags Flash-Next takes on top of the common ones.
#include "models/qwen4exp/adapter.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>

namespace basalt::models::qwen4exp {
namespace {
constexpr float kRelaxedDraftingDefault = 0.5f;
constexpr int kTopK = 10;                // the routed experts per token
constexpr float kRoutePriorBare = 0.5f;  // --route-prior alone: on the log probability
constexpr basalt::kernels::CoPruneSpec kCoPruneSafe{4, 0.16f, 2};
constexpr basalt::kernels::CoPruneSpec kCoPruneBalanced{3, 0.19f, 1};
constexpr basalt::kernels::CoPruneSpec kCoPruneTurbo{2, 0.22f, 1};
constexpr int kCoPruneMaxProtect = 16;

bool parse_coprune_spec(const char* s, basalt::kernels::CoPruneSpec& out) {
    if (std::strcmp(s, "safe") == 0) { out = kCoPruneSafe; return true; }
    if (std::strcmp(s, "balanced") == 0) { out = kCoPruneBalanced; return true; }
    if (std::strcmp(s, "turbo") == 0) { out = kCoPruneTurbo; return true; }
    char* e1 = nullptr;
    const long km = std::strtol(s, &e1, 10);
    if (e1 == s || *e1 != ':' || km < 1 || km >= kTopK) return false;
    char* e2 = nullptr;
    const float wm = std::strtof(e1 + 1, &e2);
    if (e2 == e1 + 1 || !(wm > 0.0f && wm <= 1.0f)) return false;
    long prot = kCoPruneSafe.protect;
    if (*e2 == ':') {
        char* e3 = nullptr;
        prot = std::strtol(e2 + 1, &e3, 10);
        if (e3 == e2 + 1 || *e3 != '\0' || prot < 0 || prot > kCoPruneMaxProtect) return false;
    } else if (*e2 != '\0') {
        return false;
    }
    out = {(int) km, wm, (int) prot};
    return true;
}
}  // namespace

bool parse_flag(const std::string& a, model::FlagArgs& args, Options& o, int& code) {
    if (model::parse_rope_flag(a, args, o.rope)) {}
    else if (model::parse_route_flag(a, args, o.route, code)) {}
    else if (a == "--prompt-cache-every") o.prompt_cache_every = std::max(0LL, std::atoll(args.next("--prompt-cache-every")));
    else if (a == "--dump-residual") o.dump_residual = args.next("--dump-residual");
    else if (a == "--dump-mixed") o.dump_mixed = args.next("--dump-mixed");
    else if (a == "--dump-routing") o.dump_routing = args.next("--dump-routing");
    else if (a == "--ple-io") o.ple_io = args.next("--ple-io");
    else if (a == "--ple-row-cache") o.ple_row_cache = std::atoll(args.next("--ple-row-cache"));
    else if (a == "--ple-inflight") o.ple_inflight = std::atoi(args.next("--ple-inflight"));
    else if (a == "--ple-delay-us") o.ple_delay_us = std::atof(args.next("--ple-delay-us"));
    else if (a == "--kv") o.kv = args.next("--kv");
    else if (a == "--kv-resident") o.kv_resident = std::atoll(args.next("--kv-resident"));
    else if (a == "--no-capture") o.no_capture = true;
    else if (a == "--no-pool") o.no_pool = true;
    else if (a == "--diag-main-card-bits") basalt::core::diagnostics().main_card_bits = true;
    else if (a == "--diag-fixed-experts") o.diag_fixed_experts = true;
    else if (a == "--stage-timing") o.stage_timing = true;
    else if (a == "--graph-only") { o.graph_only = true; o.generates = false; }
    else if (a == "--gpu-only-full") o.gpu_only_full = true;
    else if (a == "--prefill") {
        const std::string v = args.next("--prefill");
        o.prefill_given = true;
        o.prefill_auto = v == "auto" || v.rfind("auto:", 0) == 0;
        // auto:N (N = 16384, 32768, or 65536) lets auto take chunks above 8192
        const long long want_max = v.rfind("auto:", 0) == 0 ? std::atoll(v.c_str() + 5) : 8192;
        o.prefill_auto_fit = v == "auto";
        o.prefill_auto_max = o.prefill_auto_fit || want_max >= 65536 ? 65536
                             : want_max >= 32768                     ? 32768
                             : want_max >= 16384                     ? 16384
                                                                     : 8192;
        o.prefill_chunk = o.prefill_auto ? o.prefill_auto_max : std::atoll(v.c_str());
    }
    else if (a == "--vram-elastic") o.vram_elastic = true;
    else if (a == "--vram-segment-mib") o.vram_segment_mib = std::atoll(args.next("--vram-segment-mib"));
    else if (a == "--prefill-until") o.prefill_until = std::atoll(args.next("--prefill-until"));
    else if (a == "--dump-final-r") o.dump_final_r = args.next("--dump-final-r");
    else if (a == "--spec") { o.spec = std::atoi(args.next("--spec")); o.spec_given = true; }
    else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
    else if (a == "--spec-corrupt") o.spec_corrupt = std::atoi(args.next("--spec-corrupt"));
    else if (a == "--mtp-window") o.mtp_window = std::atoll(args.next("--mtp-window"));
    else if (a == "--adapt-every") { o.adapt_every = std::atoi(args.next("--adapt-every")); o.adapt_every_given = true; }
    else if (a == "--adapt-decay") { o.adapt_decay = (float) std::atof(args.next("--adapt-decay")); o.adapt_decay_set = true; }
    else if (a == "--prefill-cpu-share") o.prefill_cpu_share = std::atof(args.next("--prefill-cpu-share"));
    else if (a == "--route-coprune") {   // optional preset (safe|balanced|turbo) or K:W[:P]
        o.route_coprune = kCoPruneSafe;
        if (const char* p = args.peek(); p != nullptr && p[0] != '\0') {
            const bool is_preset = std::strcmp(p, "safe") == 0 || std::strcmp(p, "balanced") == 0 ||
                                   std::strcmp(p, "turbo") == 0;
            const bool is_numeric = p[0] >= '0' && p[0] <= '9';
            if (is_preset || is_numeric) {
                args.take();
                if (!parse_coprune_spec(p, o.route_coprune)) {
                    basalt::log::error("basalt",
                                       "--route-coprune: expected safe|balanced|turbo or K:W[:P] (K in 1..%d, W in (0, 1], P in 0..%d)",
                                       kTopK - 1, kCoPruneMaxProtect);
                    code = 2;
                    return true;
                }
            }
        }
    }
    else if (a == "--relaxed-drafting") {   // the value is optional: a number in (0, 1] when one follows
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
    }
    else if (a == "--short-read") o.short_read = std::max(0LL, std::atoll(args.next("--short-read")));
    else if (a == "--suffix-draft") o.suffix_draft = std::max(0, std::atoi(args.next("--suffix-draft")));
    else if (a == "--drafter") {
        o.drafter = args.next("--drafter");
        if (o.drafter != "mtp" && o.drafter != "dflash2" && o.drafter != "dmtp") {
            basalt::log::error("basalt", "--drafter: mtp, dflash2 or dmtp"); { code = 2; return true; }
        }
    }
    else if (a == "--dmtp-weights") {
        o.dmtp_weights = args.next("--dmtp-weights");
        if (o.dmtp_weights != "bf16" && o.dmtp_weights != "nvfp4") {
            basalt::log::error("basalt", "--dmtp-weights: bf16 or nvfp4");
            { code = 2; return true; }
        }
    }
    else if (a == "--mtp-max-t") o.mtp_max_t = std::max(0, std::atoi(args.next("--mtp-max-t")));
    else if (a == "--control-vector") o.cvec_files.push_back({args.next("--control-vector"), 1.0f});
    else if (a == "--control-vector-scaled") {
        // FILE:SCALE, comma-separated; the LAST colon splits
        std::stringstream list(args.next("--control-vector-scaled"));
        std::string item;
        while (std::getline(list, item, ',')) {
            const size_t colon = item.rfind(':');
            char* end = nullptr;
            const float sc = colon == std::string::npos ? 0.0f : std::strtof(item.c_str() + colon + 1, &end);
            if (colon == std::string::npos || colon == 0 || end == item.c_str() + colon + 1 || *end != '\0') {
                basalt::log::error("basalt", "--control-vector-scaled: expected FILE:SCALE, got '%s'", item.c_str());
                { code = 2; return true; }
            }
            o.cvec_files.push_back({item.substr(0, colon), sc});
        }
    }
    else if (a == "--control-vector-layer-range") {
        o.cvec_first = std::atoi(args.next("--control-vector-layer-range"));
        o.cvec_last = std::atoi(args.next("--control-vector-layer-range"));
    }
    else if (a == "--cvec-mode") {
        const std::string m = args.next("--cvec-mode");
        if (m == "project") o.cvec_mode = 0;
        else if (m == "add") o.cvec_mode = 1;
        else { basalt::log::error("basalt", "--cvec-mode: add or project, got '%s'", m.c_str()); { code = 2; return true; } }
    }
    else if (a == "--cvec-dir") {
        const std::string d = args.next("--cvec-dir");
        if (d == "per-layer") o.cvec_single = -1;
        else if (d.rfind("single:", 0) == 0) o.cvec_single = std::atoi(d.c_str() + 7);
        else { basalt::log::error("basalt", "--cvec-dir: per-layer or single:L, got '%s'", d.c_str()); { code = 2; return true; } }
    }
    else if (a == "--adapt-swaps") { o.adapt_swaps = std::atoi(args.next("--adapt-swaps")); o.adapt_swaps_given = true; }
    else if (a == "--peer-exclusive") { o.peer_exclusive = true; o.peer_exclusive_given = true; }
    else if (a == "--peer-adapt-swaps") o.peer_adapt_swaps = std::atoi(args.next("--peer-adapt-swaps"));
    else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
    else if (a == "--expert-profile-save-every")
        o.expert_profile_save_min = std::atof(args.next("--expert-profile-save-every"));
    else if (a == "--gpu-stages") o.gpu_stages = true;
    else if (a == "--mmap-experts") o.mmap_experts = true;
    else if (a == "--shared-expert-arena") o.shared_expert_arena = args.next("--shared-expert-arena");
    else if (a == "--resident-cpu-experts") o.resident_cpu_experts = o.resident_cpu_explicit = true;
    else if (a == "--resident-experts") {
        o.mmap_experts = o.resident_cpu_experts = o.resident_pin = o.resident_soft = true;
        o.resident_headroom = 0;
    }
    else if (a == "--stats") o.stats = true;
    else if (a == "--profile") basalt::core::diagnostics().profile = true;
    else if (a == "--wait-stats") basalt::core::diagnostics().wait_stats = true;
    else if (a == "--force-zero-doorbell") basalt::core::diagnostics().zero_doorbell = true;
    else if (a == "--decode-timing") basalt::core::diagnostics().decode_timing = true;
    else if (a == "--draft-log") basalt::core::diagnostics().draft_log = args.next("--draft-log");
    else if (a == "--exp") {
        const std::string list = args.next("--exp");   // NAME=VALUE[,NAME=VALUE...]
        for (size_t at = 0; at < list.size();) {
            size_t end = list.find(',', at);
            if (end == std::string::npos) end = list.size();
            const std::string kv = list.substr(at, end - at);
            at = end + 1;
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) { basalt::log::error("basalt generate", "--exp needs NAME=VALUE"); { code = 2; return true; } }
            if (kv.substr(0, eq) == "dmtp_case") basalt::core::diagnostics().exp_case = kv.substr(eq + 1);   // a path, not a number
            else basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
    }
    else return false;
    return true;
}

std::optional<int> finish_flags(Options& o) {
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
    if (o.route_coprune.k_min > 0) {
        std::snprintf(effect, sizeof effect, "--route-coprune %d:%g:%d prunes low-utility window experts",
                      o.route_coprune.k_min, (double) o.route_coprune.w_min, o.route_coprune.protect);
        o.lossy.push_back({"--route-coprune", effect});
    }
    return model::finish_route_flags(o, kTopK, kRoutePriorBare, "basalt");
}

}  // namespace basalt::models::qwen4exp
