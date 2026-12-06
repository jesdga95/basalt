#include "arguments.hpp"
#include "help.hpp"
#include "tokens.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/core/vram_budget.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>

namespace basalt::program::cli {
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter) {
    bool have_tokens = false;
    const bool batches = adapter == nullptr || adapter->max_slots() > 1;   // a one-slot model has no slot flags
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* what) -> const char* {
            if (i + 1 >= argc) { basalt::log::error("basalt", "%s needs a value", what); std::exit(2); }
            return argv[++i];
        };
        bool parsed = true;
        if (a == "--help" || a == "-h") { usage(); return 0; }
        else if (a == "--model") o.model = next("--model");
        else if (a == "--tokens") {
            if (have_tokens) { basalt::log::error("basalt", "supply one token input only"); return 2; }
            std::string e;
            if (!parse_i64_list(next("--tokens"), o.tokens, e)) { basalt::log::error("basalt", "%s", e.c_str()); return 2; }
            have_tokens = true;
        }
        else if (a == "--tokens-file") {
            if (have_tokens) { basalt::log::error("basalt", "supply one token input only"); return 2; }
            if (const auto code = load_tokens_file(next("--tokens-file"), o.tokens)) return *code;
            have_tokens = true;
        }
        else if (a == "--max-new") o.max_new = std::atoll(next("--max-new"));
        else if (a == "--max-context") { o.max_context = std::atoll(next("--max-context")); }
        else if (a == "--diag-dump") o.diag_dump = next("--diag-dump");
        else if (a == "--diag-tier-ram") o.diag_tier_ram = std::atoi(next("--diag-tier-ram"));
        else if (a == "--diag-tier-vram") o.diag_tier_vram = std::atoi(next("--diag-tier-vram"));
        else if (a == "--diag-tier-frozen") o.diag_tier_frozen = true;
        else if (a == "--diag-serial-prompt") o.diag_serial_prompt = true;
        else if (a == "--diag-logits") o.diag_logits = next("--diag-logits");
        else if (a == "--diag-batch-check") o.diag_batch_check = true;
        else if (a == "--diag-gpu-check") o.diag_gpu_check = true;
        else if (a == "--diag-gpu-same") o.diag_gpu_same = true;
        else if (a == "--diag-gpu-trace") o.diag_gpu_trace = next("--diag-gpu-trace");
        else if (a == "--diag-gpu-ref") o.diag_gpu_ref = next("--diag-gpu-ref");
        else if (a == "--image") o.images.push_back(next("--image"));
        else if (a == "--image-at") o.image_at.push_back(std::atoll(next("--image-at")));
        else if (a == "--image-pad-id") { o.image_pad_id = std::atoll(next("--image-pad-id")); o.image_pad_given = true; }
        else if (a == "--greedy") o.greedy = true;
        else if (a == "--seed") {
            const std::string value = next("--seed");
            uint64_t s = 0;
            const auto res = std::from_chars(value.data(), value.data() + value.size(), s);
            if (res.ec != std::errc{} || res.ptr != value.data() + value.size()) {
                basalt::log::error("basalt", "--seed needs an unsigned 64-bit integer");
                return 2;
            }
            o.seed = s;
            o.greedy = false;
        }
        else if (a == "--top-k") o.top_k = std::atoi(next("--top-k"));
        else if (a == "--top-p") {
            const char* raw = next("--top-p");
            char* end = nullptr;
            const float v = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(v) || !(v > 0.0f && v <= 1.0f)) {
                basalt::log::error("basalt", "--top-p needs a finite number in (0, 1]");
                return 2;
            }
            o.top_p = v;
        }
        else if (a == "--temperature") {
            const char* raw = next("--temperature");
            char* end = nullptr;
            const float v = std::strtof(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(v) || v < 0.0f) {
                basalt::log::error("basalt", "--temperature needs a finite number >= 0");
                return 2;
            }
            o.temperature = v;
        }
        else if (a == "--pool-workers") { o.pool_workers = std::atoi(next("--pool-workers")); o.pool_workers_given = true; }
        else if (a == "--pool-affinity") {
            const std::string v = next("--pool-affinity");
            o.pool_affinity_given = true;
            if (v == "auto") o.pool_affinity = basalt::kernels::cpu::PoolAffinity::Auto;
            else if (v == "p-cores" || v == "pcores") o.pool_affinity = basalt::kernels::cpu::PoolAffinity::PCores;
            else if (v == "all") o.pool_affinity = basalt::kernels::cpu::PoolAffinity::All;
            else {
                basalt::log::error("basalt generate", "unknown --pool-affinity value '%s' (expected auto, p-cores, or all)", v.c_str());
                return 2;
            }
        }
        else parsed = false;
        // The chain continues in a second statement: the compiler limits how deeply `else if` blocks may nest.
        if (!parsed) {
        if (a == "--expert-cache") {
            const std::string v = next("--expert-cache");
            o.expert_cache = (v == "auto") ? -1 : std::atoi(v.c_str());
        }
        else if (a == "--gpu") o.gpu = next("--gpu");
        else if (a == "--gpu-mode") o.gpu_mode = next("--gpu-mode");
        else if (a == "--gpu-share") o.gpu_share = next("--gpu-share");
        else if (a == "--gpu-plan") o.gpu_plan = true;
        else if (a == "--diag-gpu-cut") o.diag_gpu_cut = std::atoi(next("--diag-gpu-cut"));
        else if (a == "--ppl-base") o.ppl_base = next("--ppl-base");
        else if (a == "--ppl-out") o.ppl_out = next("--ppl-out");
        else if (a == "--vram-reserve-mib") { o.vram_reserve_mib = std::atoi(next("--vram-reserve-mib")); o.vram_reserve_given = true; }
        else if (a == "--max-running" && batches) o.max_running = std::max(std::atoi(next("--max-running")), 0);
        else if (a == "--grammar") {
            const std::string v = next("--grammar");
            if (v != "on" && v != "off") { basalt::log::error("basalt", "--grammar: on or off"); return 2; }
            o.grammar = v == "on";
        }
        else if (a == "--more-samplers") {
            const std::string v = next("--more-samplers");
            if (v != "on" && v != "off") { basalt::log::error("basalt", "--more-samplers: on or off"); return 2; }
            o.more_samplers = v == "on";
        }
        else if (a == "--kv-pool") {
            const std::string v = next("--kv-pool");
            if (v != "on" && v != "off") { basalt::log::error("basalt", "--kv-pool: on or off"); return 2; }
            o.kv_pool = v == "on";
        }
        else if (a == "--gap-warnings" || a.rfind("--gap-warnings=", 0) == 0) {
            basalt::core::Diag& d = basalt::core::diagnostics();
            d.gap_warnings = true;
            const bool eq = a.size() > 14 && a[14] == '=';   // the value after the =
            std::string v = eq ? a.substr(15) : std::string();
            if (!eq && i + 1 < argc) {   // the server splits --flag=VALUE into two words: consume the next only when it is a value
                const std::string nx = argv[i + 1];
                char* e = nullptr;
                std::strtod(nx.c_str(), &e);   // whatever its value: a number is this flag's word, judged below
                if (nx == "all" || (e != nx.c_str() && *e == '\0')) { v = nx; ++i; }
            }
            if (eq && v.empty()) { basalt::log::error("basalt", "--gap-warnings: N > 0 or all"); return 2; }
            if (!v.empty()) {   // all: no per-slot limit; N: the bar in ms, a finite number > 0
                if (v == "all") d.gap_warnings_all = true;
                else {
                    char* end = nullptr;
                    const double bar = std::strtod(v.c_str(), &end);
                    if (!(end != v.c_str() && *end == '\0' && std::isfinite(bar) && bar > 0.0)) {
                        basalt::log::error("basalt", "--gap-warnings: N > 0 or all");
                        return 2;
                    }
                    d.gap_warnings_bar_ms = bar;
                }
            }
        }
        else if (a == "--trace-ring" || a.rfind("--trace-ring=", 0) == 0) {
            const bool eq = a.size() > 12 && a[12] == '=';   // the value after the =
            std::string v = eq ? a.substr(13) : std::string("10");   // bare --trace-ring: 10 s of history
            if (!eq && i + 1 < argc) {   // the server splits --flag=VALUE into two words: consume the next only when it is a number
                const std::string nx = argv[i + 1];
                char* e = nullptr;
                std::strtod(nx.c_str(), &e);   // a number is this flag's word, judged below
                if (e != nx.c_str() && *e == '\0') { v = nx; ++i; }
            }
            char* end = nullptr;
            const double s = std::strtod(v.c_str(), &end);   // --trace-ring= with nothing after the = fails here
            if (!(end != v.c_str() && *end == '\0' && std::isfinite(s) && s > 0.0 && s <= 60.0)) {
                basalt::log::error("basalt", "--trace-ring: SECONDS in (0, 60]");
                return 2;
            }
            basalt::core::diagnostics().trace_ring_s = s;
        }
        else if (a == "--trace-gap-ms" || a.rfind("--trace-gap-ms=", 0) == 0) {
            const bool eq = a.size() > 14 && a[14] == '=';   // the value after the =
            std::string v;   // a value is required: --trace-gap-ms=MS or --trace-gap-ms MS
            if (eq) v = a.substr(15);
            else if (i + 1 < argc) { v = argv[i + 1]; ++i; }
            char* end = nullptr;
            const double ms = std::strtod(v.c_str(), &end);   // --trace-gap-ms with no value fails here
            if (!(end != v.c_str() && *end == '\0' && std::isfinite(ms) && ms > 0.0)) {
                basalt::log::error("basalt", "--trace-gap-ms: MS is a finite number > 0");
                return 2;
            }
            basalt::core::diagnostics().trace_gap_ms = ms;
        }
        else if (a == "--trace-dir") basalt::core::diagnostics().trace_dir = next("--trace-dir");
        else if (a == "--stop-eos") o.stop_eos = true;
        else if (a == "--serve") o.serve = true;
        else if (a == "--reproducible") o.reproducible = true;
        else if (a == "--vision") { o.vision = true; o.vision_in_engine = true; }
        else if (a == "--vision-external") o.vision = true;
        else if (a == "--prompt-cache") o.prompt_cache = std::max(0, std::atoi(next("--prompt-cache")));
        else if (a == "--conversation-cache-dir") o.conversation_cache_dir = next("--conversation-cache-dir");
        else if (a == "--conversation-cache-mib" || a == "--conversation-cache-slots" ||
                 a == "--conversation-cache-min-free-mib" || a == "--conversation-cache-disk-mib" ||
                 a == "--conversation-cache-min-tokens" || a == "--conversation-cache-disk-min-tokens" ||
                 a == "--conversation-cache-disk-queue-mib" || a == "--ram-reserve-mib" ||
                 a == "--checkpoint-pool-mib" || a == "--vram-budget-mib" || a == "--ram-budget-mib") {
            const std::string value = next(a.c_str());
            int64_t number = 0;
            const auto result = std::from_chars(value.data(), value.data() + value.size(), number);
            const int64_t limit = a == "--conversation-cache-slots" || a == "--conversation-cache-min-tokens" ||
                                  a == "--conversation-cache-disk-min-tokens"
                                  ? INT32_MAX : INT64_MAX / (1024 * 1024);
            if (result.ec != std::errc{} || result.ptr != value.data() + value.size() || number < 0 || number > limit) {
                basalt::log::error("basalt", "%s needs a nonnegative integer within range", a.c_str());
                return 2;
            }
            if (a == "--conversation-cache-mib") o.conversation_cache_mib = number;
            else if (a == "--conversation-cache-min-free-mib") o.conversation_cache_min_free_mib = number;
            else if (a == "--conversation-cache-disk-mib") o.conversation_cache_disk_mib = number;
            else if (a == "--conversation-cache-disk-queue-mib") o.conversation_cache_disk_queue_mib = number;
            else if (a == "--conversation-cache-min-tokens") o.conversation_cache_min_tokens = (int) number;
            else if (a == "--conversation-cache-disk-min-tokens") o.conversation_cache_disk_min_tokens = (int) number;
            else if (a == "--ram-reserve-mib") o.ram_reserve_mib = number;
            else if (a == "--vram-budget-mib") o.vram_budget_mib = number;
            else if (a == "--ram-budget-mib") o.ram_budget_mib = number;
            else if (a == "--checkpoint-pool-mib") o.checkpoint_pool_mib = number;
            else o.conversation_cache_slots = (int) number;
        }
        else if (a == "--conversation-cache-eviction") {
            const std::string v = next("--conversation-cache-eviction");
            if (v != "lru" && v != "value") { basalt::log::error("basalt", "--conversation-cache-eviction: lru or value"); return 2; }
            o.conversation_cache_eviction = v == "lru" ? CommonOptions::ConversationEviction::Lru
                                                       : CommonOptions::ConversationEviction::Value;
        }
        else if (a == "--prompt-cache-root") o.prompt_cache_root = std::max(0LL, std::atoll(next("--prompt-cache-root")));
        else if (a == "--stall-seconds") o.stall_seconds = std::atoi(next("--stall-seconds"));
        else if (a == "--turn-token") { o.turn_token = std::atoll(next("--turn-token")); o.turn_token_given = true; }
        else if (a == "--tail-role-token") o.tail_role_token = std::atoll(next("--tail-role-token"));
        else if (a == "--eos-ids") {
            std::string e;
            if (!parse_i64_list(next("--eos-ids"), o.eos_ids, e)) { basalt::log::error("basalt", "--eos-ids: %s", e.c_str()); return 2; }
            o.stop_eos = true;
        }
        else if (a == "--peer-reserve-mib") o.peer_reserve_mib = std::atoi(next("--peer-reserve-mib"));
        else if (a == "--expert-profile") o.expert_profile = next("--expert-profile");
        else if (a == "--resident-budget-gib") {
            const char* raw = next("--resident-budget-gib");
            char* end = nullptr;
            const double gib = std::strtod(raw, &end);
            if (end == raw || *end != '\0' || !std::isfinite(gib) || !(gib > 0.0) || gib > (double) (UINT64_MAX >> 30)) {
                basalt::log::error("basalt generate", "--resident-budget-gib needs a finite number > 0");
                return 2;
            }
            o.resident_budget = (uint64_t) (gib * 1073741824.0);
            o.resident_budget_given = true;
        }
        else {
            // An unknown flag is an ERROR and not a warning: a typo'd `--max-neww` that silently generated 16
            // tokens would look like a working run.  A flag another model takes is unknown to this one.
            int code = 0;
            model::FlagArgs args(argc, argv, i);
            if (adapter == nullptr || !adapter->parse_flag(a, args, o, code)) {
                basalt::log::error("basalt", "unknown argument: %s", a.c_str());
                usage();
                return 2;
            }
            if (code != 0) return code;
        }
        }
    }
    basalt::platform::set_ram_reserve((uint64_t) o.ram_reserve_mib << 20);
    if (o.vram_budget_mib > 0) {
        // a reserve larger than the budget leaves no room on the primary card: the engine could never take anything
        if (o.vram_reserve_mib > o.vram_budget_mib) {
            basalt::log::error("basalt", "--vram-reserve-mib %lld is more than the whole --vram-budget-mib %lld, leaving no "
                                      "room on the primary card: refusing to start; lower --vram-reserve-mib",
                               (long long) o.vram_reserve_mib, (long long) o.vram_budget_mib);
            return 2;
        }
        basalt::core::set_vram_budget((uint64_t) o.vram_budget_mib << 20);
    }
    if (o.ram_budget_mib > 0) {
        const uint64_t budget_bytes = (uint64_t) o.ram_budget_mib << 20;
        // fail-closed: with a budget set the engine plans from it, and a budget it cannot measure cannot be honoured
        if (basalt::platform::process_memory().rss_mib == 0) {
            basalt::log::error("basalt", "--ram-budget-mib %lld: the process's RAM usage cannot be read, so the budget "
                                      "cannot be honoured: refusing to start",
                               (long long) o.ram_budget_mib);
            return 2;
        }
        // a budget above the machine's effective RAM can never bind: the kernel's OOM killer would fire first
        basalt::platform::HostMemory hm;
        uint64_t ceiling = 0;
        if (basalt::platform::host_available_memory(hm) && hm.cgroup_limit != ~uint64_t{0})
            ceiling = hm.cgroup_limit;   // a container's limit is the ceiling
        else
            ceiling = basalt::platform::total_physical_memory();
        if (ceiling > 0 && budget_bytes > ceiling) {
            // the check is budget_bytes > ceiling, so a budget of exactly the ceiling passes: the advice is the
            // inclusive ceiling in MiB
            basalt::log::error("basalt", "--ram-budget-mib %lld exceeds this machine's %llu MiB of RAM%s: refusing to "
                                      "start; the largest safe value is %lld",
                               (long long) o.ram_budget_mib, (unsigned long long) (ceiling >> 20),
                               ceiling != basalt::platform::total_physical_memory() ? " (the container's limit)" : "",
                               (long long) (ceiling >> 20));
            return 2;
        }
        // a reserve larger than the budget leaves no room: the engine could never take anything of it
        if (o.ram_reserve_mib > o.ram_budget_mib) {
            basalt::log::error("basalt", "--ram-reserve-mib %lld is more than the whole --ram-budget-mib %lld, leaving no "
                                      "room: refusing to start; lower --ram-reserve-mib",
                               (long long) o.ram_reserve_mib, (long long) o.ram_budget_mib);
            return 2;
        }
        basalt::platform::set_ram_budget(budget_bytes);
    }
    if (o.serve && o.ram_reserve_mib == 0 && !o.gpu_plan)
        basalt::log::warn("basalt", "RAM guard off (--ram-reserve-mib 0): low RAM can stop the engine or the machine");
    // a served start runs --max-running slots; 1 given is the same as unset (flag_rules.hpp): a pooled start runs one slot
    // over the KV pool, any other its solo session; a model of one slot has no slot flags
    if (adapter != nullptr && adapter->max_slots() > 1)
        o.batch = resolve_batch_slots(o.max_running, o.serve, adapter->pooled_slots(o));
    if (adapter != nullptr)
        if (const std::optional<int> code = adapter->finish_flags(o)) return code;
    if (adapter != nullptr && o.batch > adapter->max_slots()) {
        basalt::log::error("basalt", "--max-running %d: %s batches at most %d slots", o.batch, adapter->arch(), adapter->max_slots());
        return 2;
    }
    if (o.stall_seconds < 0) {
        basalt::log::error("basalt", "--stall-seconds %d: a count of seconds, 0 = never", o.stall_seconds);
        return 2;
    }
    if (!o.kv_pool && o.batch <= 1) {
        basalt::log::error("basalt", "--kv-pool off takes --max-running 2 or more; with one slot leave it out (the default pool "
                                     "backs the slot's KV as its conversation grows)");
        return 2;
    }
    if (!o.lossy.empty()) {
        basalt::log::warn("basalt", "lossy flags enabled, these flags will affect the accuracy of the served model");
        for (const auto& f : o.lossy) basalt::log::warn("basalt", "%s", f.effect.c_str());
    }
    return std::nullopt;
}

}  // namespace basalt::program::cli
